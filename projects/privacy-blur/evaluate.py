"""Measure what survives anonymisation, with a much larger model as the referee.

    python projects/privacy-blur/evaluate.py                       # sample video, every 5th frame
    python projects/privacy-blur/evaluate.py --every 3 --sheet outputs/privacy-blur/leaks

On every sampled frame the referee (``yolo26x-seg.pt`` at 1280 px, confidence 0.25) segments
the people of the ORIGINAL frame, and ``yolo26n-pose.pt`` finds their faces (nose, eyes and
ears). Then each variant below runs the real pipeline over the whole video (the temporal hold
needs every frame) and, on the sampled frames, reports:

* ``uncovered_px``  - share of the referee's person pixels the pipeline left untouched;
* ``missed``        - referee people with more than half of their mask uncovered, split by
  height (``small`` < 80 px, ``medium`` < 200 px, ``large``);
* ``faces_exposed`` - faces (>= 2 face keypoints seen) with most of their keypoints uncovered;
* ``redetected``    - original people the referee still finds in the ANONYMISED frame (box
  IoU >= 0.5). Not a leak by itself: a blurred or flat-coloured figure is still a person.

Frames are measured before H.264 encoding (encoding can only remove detail).
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import yaml
from logic import Region, box_iou, region_from_mask
from pipeline import PrivacyBlurConfig, PrivacyBlurPipeline

from core.cli import format_table
from core.config import NULL, ModelConfig, load_config
from core.models import KEYPOINTS, Segmenter, build_segmenter
from core.video import read_frames, video_info

HERE = Path(__file__).resolve().parent
FACE_JOINTS = [0, 1, 2, 3, 4]  # nose, eyes, ears (COCO order)
SIZES = {"small": 80, "medium": 200, "large": float("inf")}

VARIANTS: dict[str, dict] = {
    "blur body": {"privacy.mode": "blur"},
    "pixelate body": {"privacy.mode": "pixelate"},
    "silhouette body": {"privacy.mode": "silhouette"},
    "blur head": {"privacy.mode": "blur", "privacy.region": "head"},
    # Ablations: switch the fail-safe mechanisms off one at a time, then all together.
    "no margin": {"privacy.margin": 0, "privacy.min_margin_px": 0},
    "no hold": {"privacy.hold_frames": 0},
    "tracked only": {"privacy.cover_untracked": False},
    "no fail-safe": {"privacy.margin": 0, "privacy.min_margin_px": 0,
                     "privacy.hold_frames": 0, "privacy.cover_untracked": False},
    # What a naive implementation does: a usual confidence threshold and none of the above.
    "naive (conf 0.3)": {"model.confidence": 0.3, "privacy.margin": 0,
                         "privacy.min_margin_px": 0, "privacy.hold_frames": 0,
                         "privacy.cover_untracked": False},
}


@dataclass
class Person:
    region: Region
    box: tuple[float, float, float, float]

    @property
    def size(self) -> str:
        height = self.box[3] - self.box[1]
        return next(name for name, limit in SIZES.items() if height < limit)


@dataclass
class Reference:
    """What the referee sees in one original frame."""

    people: list[Person]
    faces: list[np.ndarray]  # (K, 2) visible face keypoints per person


def referee_people(referee: Segmenter, frame: np.ndarray) -> list[Person]:
    detections = referee.predict(frame)
    if len(detections) == 0 or detections.mask is None:
        return []
    people = []
    for index in range(len(detections)):
        box = tuple(float(v) for v in detections.xyxy[index])
        people.append(Person(region_from_mask(detections.mask[index], box), box))
    return people


def referee_faces(pose: Segmenter, frame: np.ndarray, min_confidence: float) -> list[np.ndarray]:
    detections = pose.predict(frame)
    faces = []
    for joints in detections.data.get(KEYPOINTS, np.zeros((0, 17, 3))):
        face = joints[FACE_JOINTS]
        seen = face[face[:, 2] >= min_confidence, :2]
        if len(seen) >= 2:
            faces.append(seen)
    return faces


def uncovered_share(region: Region, covered: np.ndarray) -> tuple[int, int]:
    """(uncovered pixels, total pixels) of ``region`` given the frame's covered mask."""
    x0, y0, x1, y1 = region.bbox
    inside = covered[y0:y1, x0:x1]
    total = region.area
    return int(np.count_nonzero(region.mask & ~inside)), total


def face_exposed(points: np.ndarray, covered: np.ndarray) -> bool:
    height, width = covered.shape
    xs = np.clip(np.rint(points[:, 0]).astype(int), 0, width - 1)
    ys = np.clip(np.rint(points[:, 1]).astype(int), 0, height - 1)
    return int(np.count_nonzero(~covered[ys, xs])) * 2 > len(points)


def evaluate_variant(name: str, config: PrivacyBlurConfig, segmenter: Segmenter,
                     referee: Segmenter, references: dict[int, Reference], originals: dict,
                     sheet: list | None) -> dict:
    pipeline = PrivacyBlurPipeline(config, segmenter=segmenter)
    pipeline.start(video_info(config.source))
    totals = Counter()
    for index, frame in enumerate(read_frames(config.source, config.max_frames)):
        scene = pipeline.process(frame, index)
        reference = references.get(index)
        if reference is None:
            continue
        covered = pipeline.last_mask
        for person in reference.people:
            uncovered, area = uncovered_share(person.region, covered)
            totals["people"] += 1
            totals[f"people_{person.size}"] += 1
            totals["person_px"] += area
            totals["uncovered_px"] += uncovered
            if area and uncovered * 2 > area:
                totals["missed"] += 1
                totals[f"missed_{person.size}"] += 1
                if sheet is not None:
                    sheet.append((uncovered, index, person.box, originals[index], scene.copy()))
        totals["faces"] += len(reference.faces)
        totals["faces_exposed"] += sum(face_exposed(face, covered) for face in reference.faces)
        found = [person.box for person in referee_people(referee, scene)]
        totals["redetected"] += sum(
            any(box_iou(person.box, box) >= 0.5 for box in found) for person in reference.people
        )
    summary = pipeline.summary()

    def pct(part: str, whole: str) -> float:
        return round(100 * totals[part] / totals[whole], 1) if totals[whole] else 0.0

    return {
        "variant": name,
        "uncovered_px_pct": pct("uncovered_px", "person_px"),
        "missed": f"{totals['missed']}/{totals['people']}",
        "missed_small": f"{totals['missed_small']}/{totals['people_small']}",
        "missed_medium": f"{totals['missed_medium']}/{totals['people_medium']}",
        "missed_large": f"{totals['missed_large']}/{totals['people_large']}",
        "faces_exposed": f"{totals['faces_exposed']}/{totals['faces']}",
        "redetected_pct": pct("redetected", "people"),
        "frame_anonymised_pct": round(100 * summary["anonymised_share"]["mean"], 1),
        "held_pct": round(100 * summary["regions"]["held_share"], 1),
    }


def save_sheet(entries: list, path: Path, count: int = 12) -> Path:
    """The worst misses side by side: original crop | anonymised crop, largest first."""
    tiles = []
    for _, index, box, original, scene in sorted(entries, key=lambda e: -e[0])[:count]:
        height, width = original.shape[:2]
        pad = 0.15 * (box[3] - box[1])
        x0, y0 = max(0, int(box[0] - pad)), max(0, int(box[1] - pad))
        x1, y1 = min(width, int(box[2] + pad)), min(height, int(box[3] + pad))
        pair = np.hstack([original[y0:y1, x0:x1], scene[y0:y1, x0:x1]])
        scale = 220 / pair.shape[0]
        pair = cv2.resize(pair, (max(1, round(pair.shape[1] * scale)), 220))
        cv2.putText(pair, f"f{index}", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        tiles.append(pair)
    if not tiles:
        return path
    width = max(tile.shape[1] for tile in tiles)
    rows = [cv2.copyMakeBorder(t, 2, 2, 0, width - t.shape[1], cv2.BORDER_CONSTANT) for t in tiles]
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.vstack(rows))
    return path


def base_overrides(args: argparse.Namespace) -> dict:
    """Config overrides shared by every variant: ``--source``, ``--device`` and ``--set``.

    Like ``core.cli.overrides_from_args`` (which expects the full set of ``core.cli`` flags):
    flags not given are ``None`` and ignored, ``--set key=null`` sets the key to null.
    """
    base: dict = {"source": str(args.source.resolve()) if args.source else None,
                  "model.device": args.device}
    for assignment in args.assignments:
        key, separator, raw = assignment.partition("=")
        if not separator or not key:
            raise SystemExit(f"--set expects KEY=VALUE, got {assignment!r}")
        value = yaml.safe_load(raw)
        base[key.strip()] = NULL if value is None else value
    return base


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=HERE / "config.yaml")
    parser.add_argument("--source", type=Path, help="input video (default: the config's)")
    parser.add_argument("--every", type=int, default=5, help="measure every N-th frame")
    parser.add_argument("--referee", default="yolo26x-seg.pt")
    parser.add_argument("--referee-imgsz", type=int, default=1280)
    parser.add_argument("--referee-conf", type=float, default=0.25)
    parser.add_argument("--pose", default="yolo26n-pose.pt")
    parser.add_argument("--variants", nargs="+", choices=list(VARIANTS), default=list(VARIANTS),
                        help="what to measure (default: all; the last five are ablations "
                             "of the blur-body default)")
    parser.add_argument("--device", default=None)
    parser.add_argument("--set", dest="assignments", action="append", default=[],
                        metavar="KEY=VALUE", help="config override applied to every variant")
    parser.add_argument("--sheet", type=Path,
                        help="folder for contact sheets of the worst misses, per variant")
    parser.add_argument("--output", type=Path, help="JSON results (default: <output_dir>/"
                                                    "<stem>_leaks.json)")
    args = parser.parse_args()

    base = base_overrides(args)
    config = load_config(args.config, PrivacyBlurConfig, base)
    device = config.model.device
    referee = build_segmenter(ModelConfig(weights=args.referee, imgsz=args.referee_imgsz,
                                          confidence=args.referee_conf, classes=["person"],
                                          device=device))
    pose = build_segmenter(ModelConfig(backend="yolo-pose", weights=args.pose,
                                       imgsz=args.referee_imgsz, confidence=args.referee_conf,
                                       classes=["person"], device=device))

    started = time.perf_counter()
    references: dict[int, Reference] = {}
    originals: dict[int, np.ndarray] = {}
    for index, frame in enumerate(read_frames(config.source, config.max_frames)):
        if index % args.every == 0:
            references[index] = Reference(referee_people(referee, frame),
                                          referee_faces(pose, frame, 0.5))
            originals[index] = frame
    people = sum(len(r.people) for r in references.values())
    print(f"referee {args.referee} @ {args.referee_imgsz}: {people} people on "
          f"{len(references)} frames ({time.perf_counter() - started:.0f} s)")

    segmenters: dict[str, Segmenter] = {}
    rows = []
    for name in args.variants:
        variant = load_config(args.config, PrivacyBlurConfig, {**base, **VARIANTS[name]})
        key = variant.model.model_dump_json()
        if key not in segmenters:
            segmenters[key] = build_segmenter(variant.model)
        sheet: list | None = [] if args.sheet else None
        rows.append(evaluate_variant(name, variant, segmenters[key], referee, references,
                                     originals, sheet))
        print(f"{name}: done ({time.perf_counter() - started:.0f} s)")
        if sheet is not None:
            path = save_sheet(sheet, args.sheet / f"misses_{name.replace(' ', '_')}.jpg")
            print(f"  worst misses -> {path}")

    print()
    print(format_table(rows))
    output = args.output or config.output_dir / f"{config.source.stem}_leaks.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({
        "source": config.source.name,
        "sampled_frames": len(references),
        "every": args.every,
        "referee": {"weights": args.referee, "imgsz": args.referee_imgsz,
                    "confidence": args.referee_conf, "people": people,
                    "faces": sum(len(r.faces) for r in references.values())},
        "variants": rows,
    }, indent=2), encoding="utf-8")
    print(f"\nresults  {output}")


if __name__ == "__main__":
    main()
