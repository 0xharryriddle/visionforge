"""Conveyor counting: segment items -> track -> count line crossings -> throughput.

Each item is counted once when it crosses the line (``core.counting.LineCounter``); the
crossing times feed the model-free throughput logic in ``logic.py`` (rolling rate, gaps,
stoppages, time bins). This file wires the blocks together and decides what the result
looks like.
"""

from __future__ import annotations

import csv
from pathlib import Path

import cv2
import numpy as np
from logic import (
    ThroughputMeter,
    drop_oversized,
    format_clock,
    stoppages,
    throughput_summary,
    time_bins,
)
from pydantic import Field

from core.annotate import (
    FONT,
    RED,
    YELLOW,
    SceneAnnotator,
    draw_line,
    draw_panel,
    draw_tag,
    text_scale,
    track_labels,
)
from core.config import LineConfig, ProjectConfig, StrictModel
from core.counting import LineCounter
from core.models import Segmenter, build_segmenter
from core.runner import write_table
from core.tracking import Tracker
from core.video import VideoInfo

# Palette index of each item state when ``annotation.palette`` is not set in the config.
TO_COME, COUNTED = 0, 1
DEFAULT_PALETTE = ["#ffb020", "#30c060"]  # amber: still to cross, green: counted
CROSSING_COLUMNS = ["item", "time_s", "frame_index", "tracker_id", "class", "direction", "gap_s"]


class ThroughputConfig(StrictModel):
    """How crossings are turned into throughput numbers."""

    window_seconds: float = Field(30.0, gt=0)
    """Length of the rolling window of the live "items per minute" rate."""
    stop_after_seconds: float = Field(5.0, gt=0)
    """No item for longer than this flags the line as stopped / starved."""
    bin_seconds: float = Field(5.0, gt=0)
    """Length of one row of the per-time-bin table (the main CSV)."""


class ConveyorCountingConfig(ProjectConfig):
    """``config.yaml`` schema: the shared project fields, the counting line and throughput."""

    line: LineConfig
    throughput: ThroughputConfig = Field(default_factory=ThroughputConfig)
    max_box_area: float | None = Field(None, gt=0.0, le=1.0)
    """Ignore detections whose box covers more than this fraction of the frame (the belt
    itself segmented as one big item). ``null`` disables."""
    write_crossings: bool = True
    """Also write ``<stem>_crossings.csv``: one row per counted item."""


class ConveyorCountingPipeline:
    """Implements ``core.runner.FramePipeline`` (with the optional ``finish`` hook)."""

    def __init__(self, config: ConveyorCountingConfig, segmenter: Segmenter | None = None,
                 ) -> None:
        self.config = config
        self.segmenter = segmenter or build_segmenter(config.model)
        self.class_names = self.segmenter.class_names

    # -- FramePipeline -------------------------------------------------------------------

    def start(self, info: VideoInfo) -> None:
        line, flow = self.config.line, self.config.throughput
        start, end = line.to_pixels(info.width, info.height)
        self.fps = info.fps
        self.resolution_wh = info.resolution_wh
        self.frames = 0
        self.tracker = Tracker(info.fps, self.config.tracker)
        self.counter = LineCounter(start, end, anchor=line.anchor, min_frames=line.min_frames)
        self.meter = ThroughputMeter(window=flow.window_seconds,
                                     stop_after=flow.stop_after_seconds)
        annotation = self.config.annotation
        if not annotation.palette:
            annotation = annotation.model_copy(update={"palette": DEFAULT_PALETTE})
        self.annotator = SceneAnnotator.from_config(info.resolution_wh, annotation)
        self.counted: set[int] = set()

    def process(self, frame: np.ndarray, index: int) -> np.ndarray:
        detections = drop_oversized(self.segmenter.predict(frame), self.resolution_wh,
                                    self.config.max_box_area)
        tracked = self.tracker.update(detections)
        for crossing in self.counter.update(tracked, frame_index=index):
            self.counted.add(crossing.tracker_id)
            self.meter.add(crossing.frame_index / self.fps)
        self.frames = index + 1
        state = self.meter.state(index / self.fps)

        # Line first, so masks and id labels are drawn on top of it and stay readable.
        scene = draw_line(frame.copy(), self.counter.start, self.counter.end,
                          color=RED if state.stopped else YELLOW, show_direction=False)
        if len(tracked):
            colours = [COUNTED if int(tid) in self.counted else TO_COME
                       for tid in tracked.tracker_id]
            scene = self.annotator.draw(scene, tracked, track_labels(tracked, self.class_names),
                                        color_index=colours)
        draw_panel(scene, [
            ["items", state.total],
            ["rate /min", f"{state.rate_per_min:.1f}"],
            ["last item", f"{state.since_last_s:.1f}s ago" if state.total else "-"],
            ["status", "STOPPED" if state.stopped else "running"],
        ], title="Throughput", opacity=1.0)  # opaque: no id label shows through
        if state.stopped:
            # Just under the panel, left-aligned, where it hides no item label.
            text = f"LINE STOPPED - no item for {state.since_last_s:.0f}s"
            scale = text_scale(scene)
            (text_w, _), _ = cv2.getTextSize(text, FONT, scale, max(1, round(scale * 1.6)))
            margin = round(12 * scale)
            draw_tag(scene, text, (margin + text_w // 2 + round(5 * scale) + 1,
                                   round(scene.shape[0] * 0.27)), color=RED)
        return scene

    def table(self) -> list[dict]:
        """One row per time bin, then a TOTAL row (the whole run)."""
        rows = [
            {
                "time": f"{format_clock(row['start_s'])}-{format_clock(row['end_s'])}",
                "items": row["items"],
                "rate_per_min": row["rate_per_min"],
                "stopped_s": row["stopped_s"],
            }
            for row in self.bins()
        ]
        headline = self.throughput()
        rows.append({"time": "TOTAL", "items": headline["total"],
                     "rate_per_min": round(headline["mean_rate_per_min"], 1),
                     "stopped_s": headline["stopped_s"]})
        return rows

    def summary(self) -> dict:
        line = self.counter
        return {
            "model": {
                "backend": self.config.model.backend,
                "weights": self.config.model.weights,
                "confidence": self.config.model.confidence,
                "imgsz": self.config.model.imgsz,
                "classes": list(self.class_names.values()),
                "device": self.segmenter.device,
            },
            "line": {"start": list(line.start), "end": list(line.end), "anchor": line.anchor},
            "directions": {"in": line.in_count, "out": line.out_count},
            **self.throughput(),
            "bin_seconds": self.config.throughput.bin_seconds,
            "bins": self.bins(),
            "crossings": self.crossings(),
        }

    def finish(self, output_dir: Path, stem: str) -> dict[str, Path]:
        """Write ``<stem>_crossings.csv`` (one row per counted item) if enabled."""
        if not self.config.write_crossings:
            return {}
        path = output_dir / f"{stem}_crossings.csv"
        rows = self.crossings()
        if rows:
            write_table(path, rows)
        else:  # header only, so the file still says what it would contain
            with path.open("w", newline="", encoding="utf-8") as handle:
                csv.writer(handle).writerow(CROSSING_COLUMNS)
        return {"crossings": path}

    # -- results -------------------------------------------------------------------------

    @property
    def duration(self) -> float:
        """Seconds of video processed so far."""
        return self.frames / self.fps

    def throughput(self) -> dict:
        flow = self.config.throughput
        return throughput_summary(self.meter.times, self.duration, flow.window_seconds,
                                  flow.stop_after_seconds)

    def bins(self) -> list[dict]:
        flow = self.config.throughput
        stops = stoppages(self.meter.times, self.duration, flow.stop_after_seconds)
        return time_bins(self.meter.times, self.duration, flow.bin_seconds, stops)

    def crossings(self) -> list[dict]:
        """Every counted item in time order, with the gap since the previous one."""
        rows, previous = [], None
        for number, event in enumerate(self.counter.events, start=1):
            time_s = event.frame_index / self.fps
            rows.append({
                "item": number,
                "time_s": round(time_s, 2),
                "frame_index": event.frame_index,
                "tracker_id": event.tracker_id,
                "class": self.class_names.get(event.class_id, str(event.class_id)),
                "direction": event.direction,
                "gap_s": None if previous is None else round(time_s - previous, 2),
            })
            previous = time_s
        return rows
