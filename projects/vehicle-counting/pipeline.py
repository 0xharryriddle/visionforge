"""Vehicle counting: segment -> track -> count line crossings.

Everything heavy lives in ``core``; this file only wires the blocks together and decides
what the result looks like.
"""

from __future__ import annotations

import numpy as np

from core.annotate import SceneAnnotator, draw_line, draw_panel, track_labels
from core.config import LineConfig, ProjectConfig
from core.counting import LineCounter
from core.models import Segmenter, build_segmenter
from core.tracking import Tracker
from core.video import VideoInfo


class VehicleCountingConfig(ProjectConfig):
    """``config.yaml`` schema: the shared project fields plus the counting line."""

    line: LineConfig


class VehicleCountingPipeline:
    """Implements ``core.runner.FramePipeline``."""

    def __init__(self, config: VehicleCountingConfig, segmenter: Segmenter | None = None) -> None:
        self.config = config
        self.segmenter = segmenter or build_segmenter(config.model)
        self.class_names = self.segmenter.class_names

    def start(self, info: VideoInfo) -> None:
        line = self.config.line
        start, end = line.to_pixels(info.width, info.height)
        self.tracker = Tracker(info.fps, self.config.tracker)
        self.counter = LineCounter(start, end, anchor=line.anchor, min_frames=line.min_frames)
        self.annotator = SceneAnnotator.from_config(info.resolution_wh, self.config.annotation)

    def process(self, frame: np.ndarray, index: int) -> np.ndarray:
        detections = self.segmenter.predict(frame)
        tracked = self.tracker.update(detections)
        self.counter.update(tracked, frame_index=index)

        # Line first, so masks and id labels are drawn on top of it and stay readable.
        scene = draw_line(frame.copy(), self.counter.start, self.counter.end)
        scene = self.annotator.draw(scene, tracked, track_labels(tracked, self.class_names))
        rows = [[row["class"], row["in"], row["out"]] for row in self.table()]
        draw_panel(scene, rows, title="Vehicle count", header=["class", "in", "out"])
        return scene

    def table(self) -> list[dict]:
        rows = self.counter.table(self.class_names)
        rows.append(
            {
                "class": "TOTAL",
                "in": self.counter.in_count,
                "out": self.counter.out_count,
                "total": self.counter.total,
            }
        )
        return rows

    def summary(self) -> dict:
        return {
            "model": {
                "backend": self.config.model.backend,
                "weights": self.config.model.weights,
                "confidence": self.config.model.confidence,
                "device": self.segmenter.device,
            },
            **self.counter.summary(self.class_names),
        }
