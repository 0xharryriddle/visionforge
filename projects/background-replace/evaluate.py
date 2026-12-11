"""Measure the matte against ground truth: green-screen people put on real backgrounds.

    python projects/background-replace/evaluate.py \
        --clip greenscreen_a.mp4:20:60 --clip greenscreen_b.mp4:20:60      # PATH:LOW:HIGH

Each ``--clip`` is a green-screen video and the two greenness thresholds of its key (see
``groundtruth.chroma_key``; check the key by eye with ``--save-key``). The person is keyed,
despilled and composited onto each ``--background`` (an image, or a video's middle frame;
default: two people-free frames from other samples of this repository). The keyed alpha is then
the exact matte of the composite, and the pipeline only ever sees the composite.

For every model (default n, s, m) the subject mask of the pipeline is computed once with held
objects and once without, and the matte steps are switched on one at a time:

* ``hard``          - the model's mask as it is;
* ``edge``          - eroded 1 px and feathered (sigma 1.2 px);
* ``temporal``      - motion-gated running average only;
* ``edge+temporal`` - the default;
* ``no held``       - the default without the held-object step.

Metrics per frame, averaged: mask IoU, boundary IoU (5 px bands), mean alpha error in the
10 px band around the true outline, mean outline distance (px), and flicker (``logic.flicker_px``)
of the prediction and of the ground truth itself. Results go to ``--output-dir``
(default ``outputs/background-replace-eval``): ``eval_summary.json``, ``eval_frames.csv`` and
a zoomed edge comparison ``eval_edges.png``.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import groundtruth as gt
import numpy as np
from logic import MatteFilter, cover_fit, flicker_px, static_pixels
from pipeline import BackgroundReplaceConfig, BackgroundReplacePipeline

from core.config import load_config
from core.paths import REPO_ROOT
from core.runner import write_table
from core.video import VideoInfo

HERE = Path(__file__).resolve().parent
DEFAULT_BACKGROUNDS = [REPO_ROOT / "assets/wildlife-monitor/sample.mp4",
                       REPO_ROOT / "assets/text-reading/sample.mp4"]
VARIANTS = {  # name: (held objects, temporal, erode_px, feather_sigma)
    "hard": (True, 0.0, 0, 0.0),
    "edge": (True, 0.0, 1, 1.2),
    "temporal": (True, 0.6, 0, 0.0),
    "edge+temporal": (True, 0.6, 1, 1.2),
    "no held": (False, 0.6, 1, 1.2),
}


@dataclass
class Clip:
    path: Path
    low: float
    high: float


def parse_clip(text: str) -> Clip:
    """``PATH:LOW:HIGH`` (split from the right, so ``C:/clips/a.mp4:20:60`` works)."""
    parts = text.rsplit(":", 2)
    if len(parts) != 3 or not parts[0]:
        raise argparse.ArgumentTypeError("--clip expects PATH:LOW:HIGH")
    return Clip(Path(parts[0]).expanduser().resolve(), float(parts[1]), float(parts[2]))


def load_background(path: Path, size_wh: tuple[int, int]) -> np.ndarray:
    image = cv2.imread(str(path))
    if image is None:  # a video: its middle frame
        capture = cv2.VideoCapture(str(path))
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) // 2)
        ok, image = capture.read()
        capture.release()
        if not ok:
            raise FileNotFoundError(f"cannot read a background from {path}")
    return cover_fit(image, size_wh)


def read_clip(clip: Clip, frames: int, fps: float) -> tuple[list[np.ndarray], float]:
    """Up to ``frames`` frames of the clip, sub-sampled to about ``fps``."""
    capture = cv2.VideoCapture(str(clip.path))
    source_fps = capture.get(cv2.CAP_PROP_FPS) or fps
    step = max(1, round(source_fps / fps))
    out, index = [], 0
    while len(out) < frames:
        ok, frame = capture.read()
        if not ok:
            break
        if index % step == 0:
            out.append(frame)
        index += 1
    capture.release()
    return out, source_fps / step


def metrics(gt_alpha: np.ndarray, alpha: np.ndarray, margin: int = 16) -> dict[str, float]:
    """The four edge metrics, computed on the box around both mattes (plus ``margin`` px,
    more than the widest band) to save time; the result is the same as on the whole frame."""
    ys, xs = np.nonzero((gt_alpha > 0) | (alpha > 0))
    if ys.size:
        height, width = alpha.shape
        y0, y1 = max(0, ys.min() - margin), min(height, ys.max() + margin + 1)
        x0, x1 = max(0, xs.min() - margin), min(width, xs.max() + margin + 1)
        gt_alpha, alpha = gt_alpha[y0:y1, x0:x1], alpha[y0:y1, x0:x1]
    true, pred = gt_alpha >= 0.5, alpha >= 0.5
    return {
        "iou": gt.iou(true, pred),
        "boundary_iou": gt.boundary_iou(true, pred, 5),
        "band_error": gt.band_error(gt_alpha, alpha, 10),
        "edge_px": gt.edge_distance(true, pred),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--clip", type=parse_clip, action="append", required=True,
                        metavar="PATH:LOW:HIGH")
    parser.add_argument("--background", type=Path, action="append")
    parser.add_argument("--models", nargs="+",
                        default=["yolo26n-seg.pt", "yolo26s-seg.pt", "yolo26m-seg.pt"])
    parser.add_argument("--imgsz", type=int)
    parser.add_argument("--frames", type=int, default=150, help="frames per clip")
    parser.add_argument("--fps", type=float, default=30.0, help="sub-sample clips to this")
    parser.add_argument("--device", default=None)
    parser.add_argument("--output-dir", type=Path,
                        default=REPO_ROOT / "outputs/background-replace-eval")
    parser.add_argument("--save-key", action="store_true",
                        help="also save one keyed frame per clip to check the key by eye")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    backgrounds = args.background or DEFAULT_BACKGROUNDS

    # Build the test sequences: (name, composite frames, ground-truth alphas, fps).
    sequences = []
    for clip in args.clip:
        frames, fps = read_clip(clip, args.frames, args.fps)
        if not frames:
            raise SystemExit(f"no frames in {clip.path}")
        height, width = frames[0].shape[:2]
        alphas = [gt.chroma_key(f, clip.low, clip.high) for f in frames]
        clean = [gt.despill(f) for f in frames]
        if args.save_key:
            check = gt.compose(clean[len(frames) // 2], alphas[len(frames) // 2],
                               np.full_like(frames[0], (200, 60, 200)))
            cv2.imwrite(str(args.output_dir / f"key_{clip.path.stem}.png"), check)
        for bg_path in backgrounds:
            bg = load_background(bg_path, (width, height))
            composites = [gt.compose(f, a, bg) for f, a in zip(clean, alphas, strict=True)]
            # alphas are kept as uint8 (0-255): a few hundred float frames would take gigabytes
            sequences.append((f"{clip.path.stem}@{bg_path.parent.name or bg_path.stem}",
                              composites, [np.round(a * 255).astype(np.uint8) for a in alphas],
                              fps))
    print(f"{len(sequences)} sequences, {sum(len(s[1]) for s in sequences)} frames")

    rows: list[dict] = []
    summary: dict[str, dict] = {}
    edge_samples: dict[str, np.ndarray] = {}
    for weights in args.models:
        for held in (True, False):
            overrides = {"model.weights": weights, "held.enabled": held,
                         "output.matte_video": False}
            if args.imgsz:
                overrides["model.imgsz"] = args.imgsz
            if args.device:
                overrides["model.device"] = args.device
            config = load_config(HERE / "config.yaml", BackgroundReplaceConfig, overrides)
            pipeline = BackgroundReplacePipeline(config)
            variants = {k: v for k, v in VARIANTS.items() if v[0] == held}
            seconds, count = 0.0, 0
            for name, composites, alphas, fps in sequences:
                height, width = composites[0].shape[:2]
                pipeline.start(VideoInfo(width=width, height=height, fps=fps,
                                         total_frames=len(composites)))
                filters = {k: MatteFilter(temporal=v[1], erode_px=v[2], feather_sigma=v[3],
                                          static_threshold=config.matte.static_threshold,
                                          edge_band_px=config.matte.edge_band_px)
                           for k, v in variants.items()}
                previous = {k: None for k in variants}
                previous_gray, previous_gt = None, None
                for index, (frame, gt_u8) in enumerate(zip(composites, alphas, strict=True)):
                    gt_alpha = gt_u8.astype(np.float32) / 255
                    started = time.perf_counter()
                    hard, _, _, _ = pipeline.subject_mask(frame, index)
                    seconds += time.perf_counter() - started
                    count += 1
                    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    static = static_pixels(gray, previous_gray, config.matte.static_threshold)
                    gt_flicker = flicker_px(previous_gt, gt_alpha, static)
                    for variant, matte in filters.items():
                        alpha = matte.update(gray, hard)
                        row = {"model": weights, "variant": variant, "sequence": name,
                               "frame": index, **metrics(gt_alpha, alpha),
                               "flicker_px": flicker_px(previous[variant], alpha, static),
                               "gt_flicker_px": gt_flicker}
                        rows.append(row)
                        previous[variant] = alpha
                        if index == len(composites) // 2 and variant in ("hard",
                                                                         "edge+temporal"):
                            edge_samples[f"{weights}|{variant}|{name}"] = alpha
                    previous_gray, previous_gt = gray, gt_alpha
            for variant in variants:
                summary[f"{weights} | {variant}"] = _aggregate(
                    [r for r in rows if r["model"] == weights and r["variant"] == variant])
            summary[f"{weights} | {'held' if held else 'no held'} | ms_per_frame"] = {
                "subject_mask_ms": round(1000 * seconds / max(count, 1), 1),
                "device": pipeline.segmenter.device}
            print(f"{weights} held={held}: {1000 * seconds / max(count, 1):.1f} ms/frame")

    write_table(args.output_dir / "eval_frames.csv",
                [{k: ("" if v is None else (round(v, 4) if isinstance(v, float) else v))
                  for k, v in r.items()} for r in rows])
    (args.output_dir / "eval_summary.json").write_text(json.dumps(
        {"clips": [str(c.path.name) for c in args.clip],
         "backgrounds": [str(b) for b in backgrounds], "frames_per_clip": args.frames,
         "results": summary}, indent=2), encoding="utf-8")
    _print_table(summary)
    _edge_figure(sequences, edge_samples, args.models, args.output_dir / "eval_edges.png")


def _aggregate(rows: list[dict]) -> dict[str, float]:
    out = {}
    for key in ("iou", "boundary_iou", "band_error", "edge_px", "flicker_px", "gt_flicker_px"):
        values = [r[key] for r in rows if r[key] is not None and not np.isnan(r[key])]
        out[key] = round(float(np.mean(values)), 4) if values else None
    out["frames"] = len(rows)
    out["frames_iou_below_0.9"] = sum(1 for r in rows if r["iou"] < 0.9)
    return out


def _print_table(summary: dict[str, dict]) -> None:
    print(f"\n{'model | variant':38s} {'IoU':>6} {'bIoU':>6} {'band err':>8} "
          f"{'edge px':>8} {'flicker':>8} {'gt flick':>8}")
    for key, value in summary.items():
        if "iou" not in value:
            continue
        print(f"{key:38s} {value['iou']:6.3f} {value['boundary_iou']:6.3f} "
              f"{value['band_error']:8.3f} {value['edge_px']:8.2f} "
              f"{value['flicker_px']:8.3f} {value['gt_flicker_px']:8.3f}")


def _edge_figure(sequences, samples: dict[str, np.ndarray], models: list[str],
                 path: Path) -> None:
    """For the first sequence's middle frame: the composite, then each model's hard mask and
    default matte on magenta, cropped around the head and shoulders and enlarged 2x."""
    name, composites, alphas, _ = sequences[0]
    frame = composites[len(composites) // 2]
    true = alphas[len(composites) // 2] >= 128
    ys, xs = np.nonzero(true)
    if ys.size == 0:
        return
    top, cx = int(ys.min()), int(xs[ys < ys.min() + 40].mean())
    y0, x0 = max(0, top - 30), max(0, cx - 160)
    crop = (slice(y0, y0 + 240), slice(x0, x0 + 320))
    magenta = np.full_like(frame, (255, 0, 255))
    tiles = [frame[crop]]
    labels = ["input"]
    for weights in models:
        for variant in ("hard", "edge+temporal"):
            alpha = samples.get(f"{weights}|{variant}|{name}")
            if alpha is None:
                continue
            tiles.append(gt.compose(frame, alpha, magenta)[crop])
            labels.append(f"{weights.split('-')[0]} {variant}")
    tiles = [cv2.resize(t, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST) for t in tiles]
    for tile, label in zip(tiles, labels, strict=True):
        cv2.putText(tile, label, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
        cv2.putText(tile, label, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    blank = np.zeros_like(tiles[0])
    rows = [tiles[0:3]] + [[blank, *tiles[k:k + 2]] for k in range(3, len(tiles), 2)]
    rows = [r + [blank] * (3 - len(r)) for r in rows]
    cv2.imwrite(str(path), np.vstack([np.hstack(r) for r in rows]))


if __name__ == "__main__":
    main()
