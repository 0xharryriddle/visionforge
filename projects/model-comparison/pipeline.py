"""Model comparison: decode each frame once -> run every checkpoint on it -> give each model its
own tracker and counter, built from the same settings -> compare the counts, the detections and
the cost.

Only the checkpoint changes between the tiles: the detection thresholds, the input size, the
tracker settings and the counting rule are the source project's, for every model. The numbers
are decided in ``logic.py``; this file wires the blocks together, times the model calls and
draws the side-by-side grid.
"""

from __future__ import annotations

import copy
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import supervision as sv
from logic import (
    CountKeeper,
    DetectionStats,
    Gates,
    TurningCounter,
    compare_events,
    comparison_rows,
    format_truth,
    model_label,
    paired_ratio,
    probable_breaks,
    sized_checkpoint,
    timing_stats,
    track_ends,
    truth_error,
)
from pydantic import Field, model_validator

from core.annotate import BLACK, FONT, WHITE
from core.config import (
    AnchorName,
    LineConfig,
    ModelConfig,
    PolygonConfig,
    ProjectConfig,
    StrictModel,
)
from core.models import Segmenter, build_segmenter
from core.models.yolo_seg import YoloSegmenter
from core.paths import resolve_weights
from core.runner import write_table
from core.tracking import Tracker
from core.video import VideoInfo

GOOD, NEAR, BAD = (90, 200, 90), (40, 190, 250), (80, 80, 235)  # BGR: in range, off by 1, off
LINE_COLOUR = (0, 220, 255)
EVENT_COLUMNS = ["model", "status", "direction", "time_s", "frame_index", "tracker_id",
                 "reference_id", "reference_frame"]


# -- configuration -------------------------------------------------------------------------


class TurningSettings(StrictModel):
    """turning-counts' rules for gate visits and id linking (its ``turning`` section)."""

    anchor: AnchorName = "bottom_center"
    min_frames: int = Field(3, ge=1)
    merge_seconds: float = Field(1.0, ge=0.0)
    uturn_distance: float = Field(0.08, gt=0.0)
    """Fraction of the frame width."""
    link_seconds: float = Field(1.5, ge=0.0)
    link_distance: float = Field(0.1, ge=0.0)
    """Fraction of the frame width."""
    min_track_seconds: float = Field(0.3, ge=0.0)
    end_seconds: float = Field(0.5, ge=0.0)


class CountConfig(StrictModel):
    """What is counted: crossings of a line, or movements between gates."""

    line: LineConfig | None = None
    gates: list[PolygonConfig] | None = None
    turning: TurningSettings = Field(default_factory=TurningSettings)

    @property
    def kind(self) -> str:
        return "line" if self.line is not None else "turning"

    @model_validator(mode="after")
    def _one_rule(self) -> CountConfig:
        if self.line is None and not self.gates:
            raise ValueError("count needs a line or at least two gates")
        if self.line is not None and self.gates:
            raise ValueError("count takes a line or gates, not both")
        if self.gates is not None and len(self.gates) < 2:
            raise ValueError("a turning count needs at least two gates")
        return self


class TruthConfig(StrictModel):
    """The count made by eye, as a range, and where it comes from."""

    count: tuple[int, int]
    directions: dict[str, tuple[int, int]] | None = None
    """By-eye ranges per direction (``in`` / ``out``, or ``origin->destination``)."""
    source: str = ""


class MeasureConfig(StrictModel):
    """Settings of the track measures (tracker-comparison's)."""

    border_margin: float = Field(0.03, ge=0.0, le=0.5)
    entry_zones: list[PolygonConfig] = Field(default_factory=list)
    break_gap_seconds: float = Field(1.0, gt=0)
    break_distance: float = Field(1.0, gt=0)
    short_track_seconds: float = Field(0.5, ge=0)
    event_tolerance_seconds: float = Field(1.0, gt=0)
    """Two models' counting events this close in time (same direction) are the same event."""


def _deep_merge(base: dict, top: dict) -> dict:
    merged = copy.deepcopy(base)
    for key, value in top.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _count_rule(data: dict) -> tuple:
    """Where the counting happens (line ends, or gates), comparable across a merge."""
    count = data.get("count") or {}
    line = count.get("line")
    if isinstance(line, dict):
        line = tuple(repr(line.get(key)) for key in ("start", "end", "units"))
    return repr(line), repr(count.get("gates") or None)


def truth_dropped(clip: dict, merged: dict, top: dict) -> str | None:
    """Why the clip's count by eye does not apply to this run, or ``None`` when it does: another
    video, only part of the clip, or another line / other gates than the clip's (copied from
    tracker-comparison)."""
    if "source" in top:
        return "another video (--source)"
    if top.get("max_frames") is not None:
        return "only part of the clip is processed (--max-frames)"
    if _count_rule(clip) != _count_rule(merged):
        return "the counting line or gates differ from the clip's"
    return None


class ModelComparisonConfig(ProjectConfig):
    """``config.yaml`` schema.

    ``clips`` holds one entry per sample video (source, model, tracker, count, truth ...);
    ``clip`` picks the one to run and its entry is merged under the top-level keys (as in
    tracker-comparison). ``model`` is the source project's model: its checkpoint is the
    reference, and ``models`` lists the sizes to compare (letters of the same family, or
    checkpoint files). The clip's count by eye is dropped (``truth_note`` says why) for another
    ``source``, with ``max_frames``, or with another line or gates.
    """

    clip: str | None = None
    clips: dict[str, dict[str, Any]] = Field(default_factory=dict)
    truth_note: str | None = None
    """Why the clip's count by eye was dropped (set by the clip merge)."""
    from_project: str | None = None
    models: list[str] = Field(default_factory=lambda: ["n", "s"], min_length=1, max_length=6)
    count: CountConfig | None = None
    truth: TruthConfig | None = None
    measures: MeasureConfig = Field(default_factory=MeasureConfig)
    max_box_area: float | None = Field(None, gt=0.0, le=1.0)
    """Drop detections larger than this fraction of the frame (conveyor: the belt)."""
    tile_scale: float = Field(0.5, gt=0.05, le=1.0)
    warmup: int = Field(3, ge=0)
    """Calls of every model on a blank frame before the clock starts."""

    @model_validator(mode="before")
    @classmethod
    def _apply_clip(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        name = data.get("clip")
        clips = data.get("clips") or {}
        if name is None:
            return data
        if name not in clips:
            raise ValueError(f"unknown clip {name!r}; choose from {sorted(clips)}")
        merged = _deep_merge(clips[name], {k: v for k, v in data.items()})
        reason = truth_dropped(clips[name], merged, data)
        if reason and "truth" not in data and merged.get("truth") is not None:
            merged["truth"] = None  # the clip's count by eye does not apply to this run
            merged["truth_note"] = f"count by eye of {name} not compared: {reason}"
        return merged

    @model_validator(mode="after")
    def _check(self) -> ModelComparisonConfig:
        if self.count is None:
            raise ValueError("no count rule: pick a clip or give count.line / count.gates")
        checkpoints = self.checkpoints
        if len(set(checkpoints)) != len(checkpoints):
            raise ValueError(f"models listed twice: {checkpoints}")
        return self

    @property
    def checkpoints(self) -> list[str]:
        """The checkpoint of every model, in order; the first is the reference."""
        return [sized_checkpoint(self.model.weights, size) for size in self.models]


def drop_oversized(detections: sv.Detections, resolution_wh: tuple[int, int],
                   max_fraction: float | None) -> sv.Detections:
    """Remove detections whose box covers more than ``max_fraction`` of the frame
    (conveyor-counting's filter, copied)."""
    if max_fraction is None or len(detections) == 0:
        return detections
    width, height = resolution_wh
    return detections[detections.box_area <= max_fraction * width * height]


# -- models --------------------------------------------------------------------------------


class TimedYoloSegmenter(YoloSegmenter):
    """``core``'s YOLO-seg backend, unchanged, that also keeps Ultralytics' own per-stage times
    of the last call (``last_speed``: preprocess, inference, postprocess in ms)."""

    last_speed: dict[str, float] | None = None

    def _infer(self, frame: np.ndarray):
        result = super()._infer(frame)
        self.last_speed = dict(result.speed or {})
        return result


def build_model(config: ModelConfig) -> Segmenter:
    """The ``yolo-seg`` backend with stage times; any other backend from the registry."""
    if config.backend == "yolo-seg":
        return TimedYoloSegmenter(config)
    return build_segmenter(config)


def weights_megabytes(weights: str) -> float | None:
    path = resolve_weights(weights)
    return round(path.stat().st_size / 1e6, 1) if path.is_file() else None


class Run:
    """One model: its tracker, its count, its detections and its times."""

    def __init__(self, weights: str, segmenter: Segmenter) -> None:
        self.weights = weights
        self.label = model_label(weights)
        self.segmenter = segmenter
        self.tracker: Tracker | None = None
        self.keeper: CountKeeper | None = None
        self.stats = DetectionStats()
        self.model_ms: list[float] = []
        self.network_ms: list[float] = []
        self.track_ms: list[float] = []
        self.latest = sv.Detections.empty()


class ModelComparisonPipeline:
    """Implements ``core.runner.FramePipeline`` (with the optional ``finish`` hook).

    ``segmenters`` maps checkpoint names to ready models (tests inject fakes; the app keeps
    loaded models between runs); missing ones are built with ``factory``.
    """

    def __init__(self, config: ModelComparisonConfig,
                 segmenters: Mapping[str, Segmenter] | None = None,
                 factory: Callable[[ModelConfig], Segmenter] = build_model) -> None:
        self.config = config
        self.runs: list[Run] = []
        for weights in config.checkpoints:
            segmenter = (segmenters or {}).get(weights)
            if segmenter is None:
                segmenter = factory(config.model.model_copy(update={"weights": weights}))
            self.runs.append(Run(weights, segmenter))
        self.reference = self.runs[0]
        self.class_names = self.reference.segmenter.class_names

    @property
    def device(self) -> str:
        return self.reference.segmenter.device

    # -- FramePipeline -------------------------------------------------------------------

    def start(self, info: VideoInfo) -> None:
        self.info = info
        self.frames = 0
        width, height = info.resolution_wh
        count = self.config.count
        self.line = count.line.to_pixels(width, height) if count.line is not None else None
        self.gate_names = [gate.name for gate in count.gates or []]
        self.gates = [gate.to_pixels(width, height) for gate in count.gates or []]
        blank = np.full((height, width, 3), 114, dtype=np.uint8)
        for run in self.runs:
            run.tracker = Tracker(info.fps, self.config.tracker)
            run.keeper = self._keeper()
            run.stats = DetectionStats()
            run.model_ms, run.network_ms, run.track_ms = [], [], []
            run.latest = sv.Detections.empty()
            for _ in range(self.config.warmup):
                run.segmenter.predict(blank)
        self.columns = 2 if len(self.runs) in (2, 4) else min(3, len(self.runs))
        self.rows = -(-len(self.runs) // self.columns)
        scale = self.config.tile_scale
        self.tile_wh = (round(width * scale) // 2 * 2, round(height * scale) // 2 * 2)
        self.scale = (self.tile_wh[0] / width, self.tile_wh[1] / height)

    def _keeper(self) -> CountKeeper:
        count = self.config.count
        if count.kind == "line":
            return CountKeeper("line", line=self.line, line_anchor=count.line.anchor,
                               line_min_frames=count.line.min_frames)
        turning = count.turning
        width, fps = self.info.width, self.info.fps
        counter = TurningCounter(
            Gates(self.gate_names, self.gates), fps, min_frames=turning.min_frames,
            merge_seconds=turning.merge_seconds, uturn_distance=turning.uturn_distance * width,
            link_seconds=turning.link_seconds, link_distance=turning.link_distance * width,
            min_track_frames=max(1, round(turning.min_track_seconds * fps)))
        return CountKeeper("turning", turning=counter, gate_anchor=turning.anchor,
                           end_tolerance=round(turning.end_seconds * fps))

    def process(self, frame: np.ndarray, index: int) -> np.ndarray:
        # Interleaved: every model sees this frame now, in an order that rotates from frame to
        # frame, so a load that slows the machine for a while slows all models alike.
        shift = index % len(self.runs)
        for run in self.runs[shift:] + self.runs[:shift]:
            started = time.perf_counter()
            detections = run.segmenter.predict(frame)
            run.model_ms.append((time.perf_counter() - started) * 1000)
            speed = getattr(run.segmenter, "last_speed", None)
            if speed:
                run.network_ms.append(float(speed.get("inference", 0.0)))
            started = time.perf_counter()
            detections = drop_oversized(detections, self.info.resolution_wh,
                                        self.config.max_box_area)
            # Nothing downstream uses the masks: drop them before the tracker selects rows.
            detections = sv.Detections(xyxy=detections.xyxy, confidence=detections.confidence,
                                       class_id=detections.class_id)
            run.latest = run.tracker.update(detections)
            run.keeper.update(run.latest, index)
            run.track_ms.append((time.perf_counter() - started) * 1000)
            run.stats.add(detections.confidence)
        self.frames = index + 1
        return self._draw_grid(frame)

    # -- drawing -------------------------------------------------------------------------

    def _draw_grid(self, frame: np.ndarray) -> np.ndarray:
        tile_w, tile_h = self.tile_wh
        small = cv2.resize(frame, self.tile_wh, interpolation=cv2.INTER_AREA)
        canvas = np.zeros((tile_h * self.rows, tile_w * self.columns, 3), dtype=np.uint8)
        for position, run in enumerate(self.runs):
            row, column = divmod(position, self.columns)
            canvas[row * tile_h:(row + 1) * tile_h, column * tile_w:(column + 1) * tile_w] = \
                self._draw_tile(small.copy(), run)
        return canvas

    def _draw_tile(self, tile: np.ndarray, run: Run) -> np.ndarray:
        sx, sy = self.scale
        if self.line is not None:
            (x1, y1), (x2, y2) = self.line
            start, end = (round(x1 * sx), round(y1 * sy)), (round(x2 * sx), round(y2 * sy))
            cv2.line(tile, start, end, BLACK, 4, cv2.LINE_AA)
            cv2.line(tile, start, end, LINE_COLOUR, 2, cv2.LINE_AA)
        for gate in self.gates:
            points = np.rint(gate * np.array([sx, sy])).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(tile, [points], True, LINE_COLOUR, 2, cv2.LINE_AA)
        counted = run.keeper.counted_ids()
        palette = sv.ColorPalette.DEFAULT
        tracked = run.latest
        ids = tracked.tracker_id if len(tracked) else []
        for box, tracker_id in zip(tracked.xyxy, ids, strict=True):
            x1, y1, x2, y2 = (round(box[0] * sx), round(box[1] * sy), round(box[2] * sx),
                              round(box[3] * sy))
            colour = palette.by_idx(int(tracker_id)).as_bgr()
            cv2.rectangle(tile, (x1, y1), (x2, y2), colour, 3 if tracker_id in counted else 1,
                          cv2.LINE_AA)
            label = f"{int(tracker_id)}"
            (w, h), _ = cv2.getTextSize(label, FONT, 0.4, 1)
            cv2.rectangle(tile, (x1, y1 - h - 4), (x1 + w + 4, y1), colour, -1)
            cv2.putText(tile, label, (x1 + 2, y1 - 3), FONT, 0.4, BLACK, 1, cv2.LINE_AA)
        self._draw_header(tile, run)
        return tile

    def _draw_header(self, tile: np.ndarray, run: Run) -> None:
        truth = self.config.truth
        total = run.keeper.total
        error = truth_error(total, truth.count) if truth else None
        colour = WHITE if error is None else GOOD if error == 0 else NEAR if abs(error) == 1 \
            else BAD
        bar_h = 46
        region = tile[:bar_h]
        cv2.addWeighted(np.zeros_like(region), 0.65, region, 0.35, 0, dst=region)
        cv2.putText(tile, run.label, (8, 19), FONT, 0.6, WHITE, 2, cv2.LINE_AA)
        noun = "crossed" if run.keeper.kind == "line" else "movements"
        text = f"{noun} {total}"
        if run.keeper.kind == "line":
            directions = run.keeper.directions()
            text += f" ({directions['in']} in / {directions['out']} out)"
        if truth is not None:
            text += f"  by eye {format_truth(truth.count)}"
        cv2.putText(tile, text, (8, 39), FONT, 0.5, colour, 1, cv2.LINE_AA)
        median_ms = float(np.median(run.model_ms)) if run.model_ms else 0.0
        right = f"{median_ms:.0f} ms/frame"
        (w, _), _ = cv2.getTextSize(right, FONT, 0.5, 1)
        cv2.putText(tile, right, (tile.shape[1] - w - 8, 19), FONT, 0.5, WHITE, 1, cv2.LINE_AA)
        right = f"ids {len(run.keeper.table)}  det {len(run.latest)}"
        (w, _), _ = cv2.getTextSize(right, FONT, 0.5, 1)
        cv2.putText(tile, right, (tile.shape[1] - w - 8, 39), FONT, 0.5, WHITE, 1, cv2.LINE_AA)

    # -- results -------------------------------------------------------------------------

    def _measures(self, run: Run) -> dict:
        width, height = self.info.resolution_wh
        fps = self.info.fps
        measures = self.config.measures
        table = run.keeper.table
        ends = track_ends(table, width, height, last_frame=self.frames - 1,
                          margin=measures.border_margin,
                          entry_zones=[zone.to_pixels(width, height)
                                       for zone in measures.entry_zones])
        breaks = probable_breaks(table, ends,
                                 max_gap_frames=max(1, round(measures.break_gap_seconds * fps)),
                                 max_distance=measures.break_distance)
        short = sum(end.frames / fps < measures.short_track_seconds for end in ends)
        return {"ids": len(table), "short_ids": int(short),
                "mid_starts": sum(end.mid_start for end in ends), "breaks": breaks}

    def _results(self) -> list[dict]:
        if getattr(self, "_cache", (None,))[0] == self.frames:
            return self._cache[1]
        fps = self.info.fps
        tolerance = max(1, round(self.config.measures.event_tolerance_seconds * fps))
        reference_events = self.reference.keeper.events()
        high = self.config.tracker.high_conf_det_threshold
        results = []
        for run in self.runs:
            measured = self._measures(run)
            events = run.keeper.events()
            is_reference = run is self.reference
            results.append({
                "run": run,
                "weights": run.weights,
                "label": run.label,
                "weights_mb": weights_megabytes(run.weights),
                "count": len(events),
                "directions": run.keeper.directions(),
                "events": events,
                "vs_reference": None if is_reference else compare_events(
                    reference_events, events, tolerance, fps),
                "detections": run.stats.summary(high=high),
                "ids": measured["ids"],
                "short_ids": measured["short_ids"],
                "mid_starts": measured["mid_starts"],
                "breaks": len(measured["breaks"]),
                "probable_breaks": [vars(item) for item in measured["breaks"]],
                "timing": {
                    "model": timing_stats(run.model_ms),
                    "network": timing_stats(run.network_ms),
                    "track_and_count": timing_stats(run.track_ms),
                    "ratio": paired_ratio(run.model_ms, self.reference.model_ms),
                },
            })
        self._cache = (self.frames, results)
        return results

    def table(self) -> list[dict]:
        """One row per model (see ``logic.comparison_rows``)."""
        truth = self.config.truth
        return comparison_rows(self._results(), None if truth is None else truth.model_dump(),
                               kind=self.config.count.kind)

    def summary(self) -> dict:
        config = self.config
        truth = config.truth
        models = []
        for result in self._results():
            models.append({key: value for key, value in result.items() if key != "run"})
        return {
            "clip": config.clip,
            "from_project": config.from_project,
            "device": self.device,
            "reference": self.reference.weights,
            "source_settings": {
                "model": config.model.model_dump(exclude={"weights", "device"}),
                "tracker": config.tracker.model_dump(),
                "max_box_area": config.max_box_area,
                "count": config.count.model_dump(),
            },
            "classes": list(self.class_names.values()),
            "truth": None if truth is None else truth.model_dump(),
            "truth_note": config.truth_note,
            "warmup_calls": config.warmup,
            "timing_note": ("model = the whole segmenter.predict call (Ultralytics preprocess, "
                            "network, NMS, masks, conversion), after the warm-up; network = "
                            "Ultralytics' own inference stage; ratio = median over frames of "
                            "this model's time / the reference's on the same frame"),
            "models": models,
        }

    def event_rows(self) -> list[dict]:
        """Every counting event of every model, with how it relates to the reference's."""
        rows = []
        fps = self.info.fps
        for result in self._results():
            vs = result["vs_reference"]
            if vs is None:
                for event in result["events"]:
                    rows.append({"model": result["label"], "status": "reference",
                                 "direction": event["direction"],
                                 "time_s": round(event["frame_index"] / fps, 2),
                                 "frame_index": event["frame_index"],
                                 "tracker_id": event["tracker_id"],
                                 "reference_id": "", "reference_frame": ""})
                continue
            for pair in vs["matched"]:
                rows.append({"model": result["label"], "status": "matched",
                             "direction": pair["direction"],
                             "time_s": round(pair["frame_index"] / fps, 2),
                             "frame_index": pair["frame_index"],
                             "tracker_id": pair["tracker_id"],
                             "reference_id": pair["reference_id"],
                             "reference_frame": pair["reference_frame"]})
            for status in ("added", "lost"):
                for event in vs[status]:
                    own = status == "added"
                    rows.append({"model": result["label"], "status": status,
                                 "direction": event["direction"], "time_s": event["time_s"],
                                 "frame_index": event["frame_index"] if own else "",
                                 "tracker_id": event["tracker_id"] if own else "",
                                 "reference_id": "" if own else event["tracker_id"],
                                 "reference_frame": "" if own else event["frame_index"]})
        return rows

    def finish(self, output_dir: Path, stem: str) -> dict[str, Path]:
        """``<stem>_events.csv``: every counting event of every model, matched against the
        reference model's (status reference / matched / added / lost)."""
        path = output_dir / f"{stem}_events.csv"
        rows = self.event_rows()
        if rows:
            write_table(path, rows)
        else:
            path.write_text(",".join(EVENT_COLUMNS) + "\n", encoding="utf-8")
        return {"events": path}
