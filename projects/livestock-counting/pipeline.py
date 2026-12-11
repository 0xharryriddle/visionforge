"""Livestock counting: segment -> track -> live count, peak, unique ids, optional line.

The heavy blocks come from ``core``; the numbers are decided by the model-free helpers in
``logic.py``. Every number on screen is computed from the *tracked* detections, which are
also the ones drawn, so what you see is what is counted.
"""

from __future__ import annotations

import numpy as np
import tiled  # noqa: F401  (registers the opt-in "yolo-seg-tiled" backend)
from logic import (
    TOTAL,
    CountSmoother,
    PeakTracker,
    SecondSeries,
    UniqueTracks,
    count_by_class,
    frames_for,
)
from pydantic import Field

from core.annotate import SceneAnnotator, draw_line, draw_panel, track_labels
from core.config import LineConfig, ProjectConfig, StrictModel
from core.counting import LineCounter
from core.models import Segmenter, build_segmenter
from core.tracking import Tracker
from core.video import VideoInfo


class CountingConfig(StrictModel):
    """How the raw per-frame numbers are cleaned up."""

    smoothing_seconds: float = Field(0.5, ge=0.0)
    """Rolling-median window for the live count (0 = no smoothing)."""
    min_track_seconds: float = Field(1.0, ge=0.0)
    """A track id must be seen this long to count as a unique animal."""


class LivestockCountingConfig(ProjectConfig):
    """``config.yaml`` schema: shared project fields, counting settings, optional line."""

    counting: CountingConfig = Field(default_factory=CountingConfig)
    line: LineConfig | None = None
    """Counting line for animals walking through a gate or along a path; ``null`` for a
    static herd (then only the live count, peak and unique ids are reported)."""


class LivestockCountingPipeline:
    """Implements ``core.runner.FramePipeline``."""

    def __init__(self, config: LivestockCountingConfig, segmenter: Segmenter | None = None) -> None:
        self.config = config
        self.segmenter = segmenter or build_segmenter(config.model)
        self.class_names = self.segmenter.class_names

    # -- FramePipeline -------------------------------------------------------------------

    def start(self, info: VideoInfo) -> None:
        counting = self.config.counting
        self.fps = info.fps
        self.tracker = Tracker(info.fps, self.config.tracker)
        self.smoother = CountSmoother(
            frames_for(counting.smoothing_seconds, info.fps, odd=True)
            if counting.smoothing_seconds > 0 else 1
        )
        self.unique = UniqueTracks(frames_for(counting.min_track_seconds, info.fps))
        self.peaks = PeakTracker()
        self.series = SecondSeries(info.fps)
        self.annotator = SceneAnnotator.from_config(info.resolution_wh, self.config.annotation)
        self.counter: LineCounter | None = None
        if self.config.line is not None:
            line = self.config.line
            start, end = line.to_pixels(info.width, info.height)
            self.counter = LineCounter(start, end, anchor=line.anchor, min_frames=line.min_frames)
        self.current = dict.fromkeys([*self.class_names.values(), TOTAL], 0)
        self._sums = dict.fromkeys(self.current, 0)
        self.frames = 0
        self._last_index: int | None = None

    def process(self, frame: np.ndarray, index: int) -> np.ndarray:
        detections = self.segmenter.predict(frame)
        tracked = self.tracker.update(detections)

        # Windows are in video frames: on a live source that skips frames, a processed frame
        # stands for every frame since the previous one.
        step = 1 if self._last_index is None else max(1, index - self._last_index)
        self._last_index = index
        self.current = self.smoother.update(count_by_class(tracked, self.class_names), index)
        self.peaks.update(self.current, index)
        self.series.update(self.current, index)
        self.unique.update(tracked, index, frames=step)
        if self.counter is not None:
            self.counter.update(tracked, frame_index=index)
        for name, value in self.current.items():
            self._sums[name] = self._sums.get(name, 0) + value
        self.frames += 1
        return self.draw(frame, tracked)

    def table(self) -> list[dict]:
        """One row per class plus TOTAL (the TOTAL peak is the peak of the summed count)."""
        unique = self.unique.by_class(self.class_names)
        rows = []
        for name in [*self.class_names.values(), TOTAL]:
            row: dict[str, object] = {
                "class": "TOTAL" if name == TOTAL else name,
                "peak": self.peaks.get(name),
                "average": round(self._sums.get(name, 0) / max(1, self.frames), 1),
                "unique_ids": self.unique.total if name == TOTAL else unique[name],
            }
            if self.counter is not None:
                if name == TOTAL:
                    row |= {"in": self.counter.in_count, "out": self.counter.out_count,
                            "crossed": self.counter.total}
                else:
                    row |= self._line_row(name)
            rows.append(row)
        return rows

    def summary(self) -> dict:
        per_class = {
            row["class"]: {key: value for key, value in row.items() if key != "class"}
            for row in self.table()
        }
        for name, stats in per_class.items():
            key = TOTAL if name == "TOTAL" else name
            if key in self.peaks.frame:
                stats["peak_at_second"] = round(self.peaks.frame[key] / self.fps, 2)
        headline = {
            "crossed_line": None if self.counter is None else self.counter.total,
            "peak_simultaneous": self.peaks.get(TOTAL),
            "unique_ids_estimate": self.unique.total,
            "final_count": self.current.get(TOTAL, 0),
        }
        return {
            "model": {
                "backend": self.config.model.backend,
                "weights": self.config.model.weights,
                "imgsz": self.config.model.imgsz,
                "confidence": self.config.model.confidence,
                "device": self.segmenter.device,
            },
            "counting": {
                "smoothing_window_frames": self.smoother.window,
                "min_track_frames": self.unique.min_frames,
                "short_tracks_ignored": self.unique.rejected,
                "note": "unique_ids is an estimate: an animal the tracker loses and finds "
                        "again under a new id is counted twice.",
            },
            "headline": headline,
            "per_class": per_class,
            "count_per_second": self.series.rows(),
            "line": None if self.counter is None else self.counter.summary(self.class_names),
        }

    # -- drawing -------------------------------------------------------------------------

    def draw(self, frame: np.ndarray, tracked) -> np.ndarray:
        scene = frame.copy()
        if self.counter is not None:
            # Line first, so masks and id labels are drawn on top of it and stay readable.
            draw_line(scene, self.counter.start, self.counter.end)
        scene = self.annotator.draw(scene, tracked, track_labels(tracked, self.class_names))

        header = ["class", "now", "peak"] + (["in", "out"] if self.counter is not None else [])
        rows = []
        for name in [*self.class_names.values(), TOTAL]:
            row = [name, self.current.get(name, 0), self.peaks.get(name)]
            if self.counter is not None:
                counts = (
                    {"in": self.counter.in_count, "out": self.counter.out_count}
                    if name == TOTAL else self._line_row(name)
                )
                row += [counts["in"], counts["out"]]
            rows.append(row)
        title = (f"Crossed: {self.counter.total}" if self.counter is not None
                 else "Livestock count")
        draw_panel(scene, rows, title=title, header=header)
        draw_panel(scene, [[f"unique ids (est.) {self.unique.total}"]], anchor="top-right")
        return scene

    def _line_row(self, name: str) -> dict[str, int]:
        assert self.counter is not None
        class_id = next(cid for cid, cname in self.class_names.items() if cname == name)
        count_in = self.counter.counts["in"][class_id]
        count_out = self.counter.counts["out"][class_id]
        return {"in": count_in, "out": count_out, "crossed": count_in + count_out}
