"""Tracker comparison: segment once per frame -> feed the same detections to every tracker ->
compare the counts, the ids and the time each tracker takes.

The detector runs once per frame; each tracker gets the same ``sv.Detections`` (the wrapper in
``zoo.py`` never modifies its input), so any difference in the results comes from the tracker.
The measures are model-free and live in ``logic.py``; this file wires the blocks together and
draws the side-by-side grid.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import supervision as sv
from logic import (
    CountKeeper,
    format_truth,
    length_stats,
    probable_breaks,
    rank_rows,
    timing_stats,
    track_ends,
    truth_error,
    unmatched_events,
)
from pydantic import Field, model_validator
from zoo import KINDS, LABELS, MAPPINGS, ComparedTracker, Settings, TrackerKind

from core.annotate import BLACK, FONT, WHITE
from core.config import AnchorName, LineConfig, PolygonConfig, ProjectConfig, StrictModel
from core.models import Segmenter, build_segmenter
from core.runner import write_table
from core.video import VideoInfo

TRACK_COLUMNS = ["tracker", "settings", "tracker_id", "first_frame", "last_frame", "frames",
                 "first_x", "first_y", "last_x", "last_y", "mid_start", "mid_end"]
GOOD, NEAR, BAD = (90, 200, 90), (40, 190, 250), (80, 80, 235)  # BGR: in range, off by 1, off


class CountConfig(StrictModel):
    """What is counted: a line (crossings), gates (movements) or neither (distinct ids)."""

    line: LineConfig | None = None
    gates: list[PolygonConfig] | None = None
    gate_anchor: AnchorName = "bottom_center"
    gate_min_frames: int = Field(3, ge=1)
    """Frames a track must spend in a gate for the visit to count."""
    distinct_min_frames: int = Field(5, ge=1)
    """Frames an id needs to count as a distinct object (no line, no gates)."""

    @property
    def kind(self) -> str:
        if self.line is not None:
            return "line"
        return "gates" if self.gates else "distinct"


class TruthConfig(StrictModel):
    """The count made by eye, as a range, and where it comes from."""

    count: tuple[int, int]
    """Low and high end of the count by eye (equal when it is exact)."""
    directions: dict[str, tuple[int, int]] | None = None
    """By-eye ranges per direction of a line count (``in`` / ``out``), when known."""
    objects: tuple[int, int] | None = None
    """Distinct objects in the clip, when the source README gives it (for fragmentation)."""
    source: str = ""
    """Where the truth comes from (README and section)."""


class MeasureConfig(StrictModel):
    """Settings of the broken-track measures."""

    border_margin: float = Field(0.03, ge=0.0, le=0.5)
    """A track starting / ending this close to the border (fraction of the shorter side) came
    in / went out of view."""
    entry_zones: list[PolygonConfig] = Field(default_factory=list)
    """Areas where objects legitimately appear or vanish (the far end of a road, a door)."""
    break_gap_seconds: float = Field(1.0, gt=0)
    """A new id can continue a track that ended at most this long before."""
    break_distance: float = Field(1.0, gt=0)
    """... within this many box diagonals of where that track would be by then."""
    short_track_seconds: float = Field(0.5, ge=0)
    """Ids that live less than this are reported as short (fragments, flicker)."""
    event_tolerance_seconds: float = Field(1.0, gt=0)
    """Two trackers' crossings this close in time are the same event."""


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
    video, only part of the clip, or another line / other gates than the clip's."""
    if "source" in top:
        return "another video (--source)"
    if top.get("max_frames") is not None:
        return "only part of the clip is processed (--max-frames)"
    if _count_rule(clip) != _count_rule(merged):
        return "the counting line or gates differ from the clip's"
    return None


class TrackerComparisonConfig(ProjectConfig):
    """``config.yaml`` schema.

    ``clips`` holds one entry per sample video (source, model, tracker, count, truth ...);
    ``clip`` picks the one to run, and its entry is merged under the top-level keys, so
    ``--set model.imgsz=640`` still overrides the clip. The clip's by-eye truth is dropped
    (and ``truth_note`` says why) when the run is not that clip counted with that rule: a
    ``source`` given on top (``--source``), ``max_frames``, or another line or gates.
    """

    clip: str | None = None
    """Name of the entry of ``clips`` to run (``null``: only the top-level keys)."""
    clips: dict[str, dict[str, Any]] = Field(default_factory=dict)
    truth_note: str | None = None
    """Why the clip's count by eye was dropped (set by the clip merge)."""
    from_project: str | None = None
    """The project whose sample, settings and truth this clip uses (for the credit)."""
    trackers: list[TrackerKind] = Field(default_factory=lambda: list(KINDS), min_length=1)
    settings: list[Settings] = Field(default_factory=lambda: ["matched", "defaults"],
                                     min_length=1)
    grid: Settings = "matched"
    """Which settings the side-by-side video shows (the other ones are measured too)."""
    reference: TrackerKind = "bytetrack"
    """Tracker the others' crossings are compared with (the one the repository uses)."""
    count: CountConfig = Field(default_factory=CountConfig)
    truth: TruthConfig | None = None
    measures: MeasureConfig = Field(default_factory=MeasureConfig)
    max_box_area: float | None = Field(None, gt=0.0, le=1.0)
    """Drop detections larger than this fraction of the frame (conveyor: the belt)."""
    tile_scale: float = Field(0.5, gt=0.05, le=1.0)
    """Size of one tile of the grid video, as a fraction of the input frame."""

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
    def _check(self) -> TrackerComparisonConfig:
        if self.grid not in self.settings:
            raise ValueError(f"grid settings {self.grid!r} must be one of settings "
                             f"{self.settings}")
        if len(set(self.trackers)) != len(self.trackers):
            raise ValueError(f"trackers listed twice: {self.trackers}")
        return self


def drop_oversized(detections: sv.Detections, resolution_wh: tuple[int, int],
                   max_fraction: float | None) -> sv.Detections:
    """Remove detections whose box covers more than ``max_fraction`` of the frame."""
    if max_fraction is None or len(detections) == 0:
        return detections
    width, height = resolution_wh
    return detections[detections.box_area <= max_fraction * width * height]


class Run:
    """One tracker with one settings: the tracker, its count and its per-frame times."""

    def __init__(self, kind: str, settings: Settings, tracker: ComparedTracker,
                 keeper: CountKeeper) -> None:
        self.kind = kind
        self.settings = settings
        self.tracker = tracker
        self.keeper = keeper
        self.milliseconds: list[float] = []
        self.latest = sv.Detections.empty()

    @property
    def label(self) -> str:
        return LABELS[self.kind]


class TrackerComparisonPipeline:
    """Implements ``core.runner.FramePipeline`` (with the optional ``finish`` hook)."""

    def __init__(self, config: TrackerComparisonConfig, segmenter: Segmenter | None = None
                 ) -> None:
        self.config = config
        self.segmenter = segmenter or build_segmenter(config.model)
        self.class_names = self.segmenter.class_names
        # The tracker the others' crossings are compared with: ``config.reference``, or the
        # first listed tracker when that one is not run.
        self.reference = config.reference if config.reference in config.trackers \
            else config.trackers[0]
        self.reference_note = None if self.reference == config.reference else (
            f"reference {config.reference} is not among the trackers: the others are compared "
            f"with {self.reference}")

    # -- FramePipeline -------------------------------------------------------------------

    def start(self, info: VideoInfo) -> None:
        self.info = info
        self.frames = 0
        width, height = info.resolution_wh
        count = self.config.count
        self.line = count.line.to_pixels(width, height) if count.line is not None else None
        self.gates = [gate.to_pixels(width, height) for gate in count.gates or []]
        self.runs: list[Run] = []
        for settings in self.config.settings:
            for kind in self.config.trackers:
                tracker = ComparedTracker(kind, info.fps, settings, self.config.tracker,
                                          stabilize_class=self.config.tracker.stabilize_class)
                keeper = CountKeeper(
                    count.kind, line=self.line,
                    line_anchor=count.line.anchor if count.line else "center",
                    line_min_frames=count.line.min_frames if count.line else 1,
                    gates=self.gates, gate_anchor=count.gate_anchor,
                    gate_min_frames=count.gate_min_frames,
                    distinct_min_frames=count.distinct_min_frames)
                self.runs.append(Run(kind, settings, tracker, keeper))
        self.grid_runs = [run for run in self.runs if run.settings == self.config.grid]
        self.columns = min(3, len(self.grid_runs))
        self.rows = -(-len(self.grid_runs) // self.columns)
        scale = self.config.tile_scale
        self.tile_wh = (round(width * scale) // 2 * 2, round(height * scale) // 2 * 2)
        self.scale = (self.tile_wh[0] / width, self.tile_wh[1] / height)

    def process(self, frame: np.ndarray, index: int) -> np.ndarray:
        detections = drop_oversized(self.segmenter.predict(frame), self.info.resolution_wh,
                                    self.config.max_box_area)
        # Nothing here draws or measures masks: without them, selecting each tracker's rows
        # does not copy full-resolution masks a dozen times per frame.
        detections = sv.Detections(xyxy=detections.xyxy, confidence=detections.confidence,
                                   class_id=detections.class_id)
        for run in self.runs:
            run.latest = run.tracker.update(detections, frame)
            run.milliseconds.append(run.tracker.last_ms)
            run.keeper.update(run.latest, index)
        self.frames = index + 1
        return self._draw_grid(frame, index)

    # -- drawing -------------------------------------------------------------------------

    def _draw_grid(self, frame: np.ndarray, index: int) -> np.ndarray:
        tile_w, tile_h = self.tile_wh
        small = cv2.resize(frame, self.tile_wh, interpolation=cv2.INTER_AREA)
        canvas = np.zeros((tile_h * self.rows, tile_w * self.columns, 3), dtype=np.uint8)
        for position, run in enumerate(self.grid_runs):
            row, column = divmod(position, self.columns)
            tile = self._draw_tile(small.copy(), run, index)
            canvas[row * tile_h:(row + 1) * tile_h, column * tile_w:(column + 1) * tile_w] = tile
        return canvas

    def _draw_tile(self, tile: np.ndarray, run: Run, index: int) -> np.ndarray:
        sx, sy = self.scale
        thickness = 2
        if self.line is not None:
            (x1, y1), (x2, y2) = self.line
            start, end = (round(x1 * sx), round(y1 * sy)), (round(x2 * sx), round(y2 * sy))
            cv2.line(tile, start, end, BLACK, thickness + 2, cv2.LINE_AA)
            cv2.line(tile, start, end, (0, 220, 255), thickness, cv2.LINE_AA)
        for gate in self.gates:
            points = np.rint(gate * np.array([sx, sy])).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(tile, [points], True, (0, 220, 255), thickness, cv2.LINE_AA)
        tracked = run.latest
        counted = {event["tracker_id"] for event in run.keeper.events()} \
            if run.keeper.kind == "line" else set()
        palette = sv.ColorPalette.DEFAULT
        for box, tracker_id in zip(tracked.xyxy, tracked.tracker_id, strict=True):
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
        noun = {"line": "crossed", "gates": "movements", "distinct": "distinct"}[run.keeper.kind]
        text = f"{noun} {total}"
        if truth is not None:
            text += f" (by eye {format_truth(truth.count)})"
        cv2.putText(tile, text, (8, 39), FONT, 0.5, colour, 1, cv2.LINE_AA)
        mean_ms = sum(run.milliseconds) / max(1, len(run.milliseconds))
        right = f"ids {len(run.keeper.table)}  {mean_ms:.1f} ms"
        (w, _), _ = cv2.getTextSize(right, FONT, 0.5, 1)
        cv2.putText(tile, right, (tile.shape[1] - w - 8, 19), FONT, 0.5, WHITE, 1, cv2.LINE_AA)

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
        seconds = [end.frames / fps for end in ends]
        return {"ends": ends, "breaks": breaks, "seconds": seconds,
                "short": sum(value < measures.short_track_seconds for value in seconds)}

    def _results(self) -> list[dict]:
        if hasattr(self, "_cache") and self._cache[0] == self.frames:
            return self._cache[1]
        truth = self.config.truth
        results = []
        for run in self.runs:
            measured = self._measures(run)
            total = run.keeper.total
            results.append({
                "run": run,
                "tracker": run.kind,
                "label": run.label,
                "settings": run.settings,
                "count": total,
                "directions": run.keeper.directions,
                "error": truth_error(total, truth.count) if truth else None,
                "ids": len(run.keeper.table),
                "short_ids": measured["short"],
                "track_seconds": length_stats(measured["seconds"]),
                "mid_starts": sum(end.mid_start for end in measured["ends"]),
                "mid_ends": sum(end.mid_end for end in measured["ends"]),
                "breaks": measured["breaks"],
                "ends": measured["ends"],
                "timing": timing_stats(run.milliseconds),
                "events": run.keeper.events(),
            })
        self._cache = (self.frames, results)
        return results

    def table(self) -> list[dict]:
        """One row per tracker and settings, ranked (see ``logic.rank_rows``)."""
        truth = self.config.truth
        rows = []
        for result in self._results():
            directions = result["directions"] or {}
            rows.append({
                "tracker": result["label"],
                "settings": result["settings"],
                "count": result["count"],
                "in": directions.get("in", ""),
                "out": directions.get("out", ""),
                "by_eye": format_truth(truth.count) if truth else "-",
                "error": result["error"],
                "ids": result["ids"],
                "short_ids": result["short_ids"],
                "median_track_s": result["track_seconds"]["median"],
                "mid_starts": result["mid_starts"],
                "breaks": len(result["breaks"]),
                "ms_mean": result["timing"]["mean_ms"],
                "ms_p95": result["timing"]["p95_ms"],
            })
        ranked = rank_rows(rows)
        return [{key: ("" if value is None else value) for key, value in row.items()}
                for row in ranked]

    def disagreements(self) -> dict[str, dict]:
        """For a line count: each tracker's crossings that the reference tracker (same
        settings) does not have, and the reference's that it misses, with the ids. Empty for
        gate and distinct-id counts (they have no crossing events)."""
        if self.config.count.kind != "line":
            return {}
        tolerance = max(1, round(self.config.measures.event_tolerance_seconds * self.info.fps))
        results = {(r["tracker"], r["settings"]): r for r in self._results()}
        report = {}
        for (kind, settings), result in results.items():
            reference = results.get((self.reference, settings))
            if reference is None or kind == self.reference:
                continue
            ref_events, events = reference["events"], result["events"]
            report_key = f"{kind}/{settings}"
            lists = {}
            for direction in ("in", "out"):
                ref = [e for e in ref_events if e["direction"] == direction]
                mine = [e for e in events if e["direction"] == direction]
                missing, extra = unmatched_events(ref, mine, tolerance)
                lists[f"missing_{direction}"] = [_describe(e, self.info.fps) for e in missing]
                lists[f"extra_{direction}"] = [_describe(e, self.info.fps) for e in extra]
            if any(lists.values()):
                report[report_key] = lists
        return report

    def summary(self) -> dict:
        config = self.config
        truth = config.truth
        runs = []
        for result in self._results():
            run: Run = result["run"]
            kind = result["tracker"]
            runs.append({
                "tracker": kind,
                "label": result["label"],
                "settings": result["settings"],
                "parameters": run.tracker.kwargs,
                "no_counterpart": list(MAPPINGS[kind].no_counterpart),
                "uses_frame": run.tracker.uses_frame,
                "count": result["count"],
                "directions": result["directions"],
                "error": result["error"],
                "ids": result["ids"],
                "short_ids": result["short_ids"],
                "track_seconds": result["track_seconds"],
                "mid_starts": result["mid_starts"],
                "mid_ends": result["mid_ends"],
                "probable_breaks": [vars(item) for item in result["breaks"]],
                "timing": result["timing"],
                "events": result["events"],
            })
        return {
            "clip": config.clip,
            "from_project": config.from_project,
            "model": {
                "backend": config.model.backend,
                "weights": config.model.weights,
                "confidence": config.model.confidence,
                "imgsz": config.model.imgsz,
                "classes": list(self.class_names.values()),
                "device": self.segmenter.device,
            },
            "source_tracker_config": config.tracker.model_dump(),
            "count": {"kind": config.count.kind,
                      "line": None if self.line is None else [list(p) for p in self.line],
                      "gates": [gate.tolist() for gate in self.gates]},
            "truth": None if truth is None else truth.model_dump(),
            "truth_note": config.truth_note,
            "grid": config.grid,
            "reference": self.reference,
            "reference_note": self.reference_note,
            "runs": runs,
            "disagreements": self.disagreements(),
        }

    def track_rows(self) -> list[dict]:
        rows = []
        for result in self._results():
            run: Run = result["run"]
            table = run.keeper.table
            for end in result["ends"]:
                track = table.track(end.tracker_id)
                first, last = track[0, 1:5], track[-1, 1:5]
                rows.append({
                    "tracker": result["tracker"], "settings": result["settings"],
                    "tracker_id": end.tracker_id, "first_frame": end.first_frame,
                    "last_frame": end.last_frame, "frames": end.frames,
                    "first_x": round((first[0] + first[2]) / 2, 1),
                    "first_y": round((first[1] + first[3]) / 2, 1),
                    "last_x": round((last[0] + last[2]) / 2, 1),
                    "last_y": round((last[1] + last[3]) / 2, 1),
                    "mid_start": int(end.mid_start), "mid_end": int(end.mid_end),
                })
        return rows

    def finish(self, output_dir: Path, stem: str) -> dict[str, Path]:
        """``<stem>_tracks.csv``: one row per track of every tracker (start, end, length)."""
        path = output_dir / f"{stem}_tracks.csv"
        rows = self.track_rows()
        if rows:
            write_table(path, rows)
        else:
            path.write_text(",".join(TRACK_COLUMNS) + "\n", encoding="utf-8")
        return {"tracks": path}


def _describe(event: dict, fps: float) -> dict:
    frame = event["frame_index"]
    return {"tracker_id": event["tracker_id"], "frame_index": frame,
            "time_s": round(frame / fps, 2)}
