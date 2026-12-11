"""Fruit counting: open-vocabulary segment -> track -> count.

Two counts, depending on the footage:

* fruit moving past a fixed camera (conveyor, sorting or grading line): set ``line`` and every
  fruit is counted once when it crosses it - the headline number;
* fruit that stays put while the camera moves (a slow pan along a tree row): leave ``line``
  empty and read the number of distinct tracks plus the per-frame count.

The model is the open-vocabulary ``yoloe-seg`` backend of ``core.models`` (it started in this
folder and moved to ``core`` when more projects needed it); everything else comes from ``core``
too.
"""

from __future__ import annotations

import numpy as np
from logic import FruitTally, count_rows, drop_oversized
from pydantic import Field

from core.annotate import SceneAnnotator, draw_line, draw_panel, track_labels
from core.config import LineConfig, ProjectConfig, StrictModel
from core.counting import LineCounter
from core.models import Segmenter, build_segmenter
from core.tracking import Tracker
from core.video import VideoInfo


class CountingConfig(StrictModel):
    """Which detections count, and how the "unique" count is decided."""

    min_track_frames: int = Field(5, ge=1)
    """Frames a track must be seen in before it counts as a distinct fruit."""
    max_box_area: float | None = Field(None, gt=0.0, le=1.0)
    """Ignore detections whose box covers more than this fraction of the frame (a whole bin
    or belt segmented as one "apple"). ``null`` disables."""


class FruitCountingConfig(ProjectConfig):
    """``config.yaml`` schema: the shared project fields, an optional line, count settings."""

    line: LineConfig | None = None
    counting: CountingConfig = Field(default_factory=CountingConfig)


class FruitCountingPipeline:
    """Implements ``core.runner.FramePipeline``."""

    def __init__(self, config: FruitCountingConfig, segmenter: Segmenter | None = None) -> None:
        self.config = config
        self.segmenter = segmenter or build_segmenter(config.model)
        self.class_names = self.segmenter.class_names

    def start(self, info: VideoInfo) -> None:
        self.tracker = Tracker(info.fps, self.config.tracker)
        self.tally = FruitTally(self.config.counting.min_track_frames)
        self.counter: LineCounter | None = None
        if self.config.line is not None:
            line = self.config.line
            start, end = line.to_pixels(info.width, info.height)
            self.counter = LineCounter(start, end, anchor=line.anchor, min_frames=line.min_frames)
        self.annotator = SceneAnnotator.from_config(info.resolution_wh, self.config.annotation)
        self.resolution_wh = info.resolution_wh

    def process(self, frame: np.ndarray, index: int) -> np.ndarray:
        detections = drop_oversized(self.segmenter.predict(frame), self.resolution_wh,
                                    self.config.counting.max_box_area)
        tracked = self.tracker.update(detections)
        self.tally.update(tracked)
        scene = frame.copy()
        if self.counter is not None:
            self.counter.update(tracked, frame_index=index)
            # Line first, so masks and id labels are drawn on top of it and stay readable.
            draw_line(scene, self.counter.start, self.counter.end)
        scene = self.annotator.draw(scene, tracked, track_labels(tracked, self.class_names))

        # Headline column: line crossings when there is a line, distinct tracks otherwise.
        crossed = self.crossed()
        if crossed is not None:
            header = ["fruit", "counted", "in view"]
            headline, headline_total = crossed, sum(crossed.values())
        else:
            header = ["fruit", "seen", "in view"]
            headline, headline_total = self.tally.unique, self.tally.unique_total
        rows = [[name, headline.get(class_id, 0), self.tally.current[class_id]]
                for class_id, name in self.class_names.items()]
        rows.append(["TOTAL", headline_total, self.tally.current_total])
        draw_panel(scene, rows, title="Fruit count", header=header)
        return scene

    def crossed(self) -> dict[int, int] | None:
        """Line crossings per class id (both directions), or ``None`` without a line."""
        if self.counter is None:
            return None
        return {class_id: self.counter.counts["in"][class_id] + self.counter.counts["out"][class_id]
                for class_id in self.class_names}

    def table(self) -> list[dict]:
        return count_rows(self.class_names, self.tally, self.crossed())

    def summary(self) -> dict:
        model = self.config.model
        result = {
            "model": {
                "backend": model.backend,
                "weights": model.weights,
                "prompts": list(self.class_names.values()),
                "options": model.options,
                "confidence": model.confidence,
                "device": self.segmenter.device,
            },
            "headline": "crossed" if self.counter is not None else "unique",
            **self.tally.summary(self.class_names),
        }
        if self.counter is not None:
            result["line_crossings"] = self.counter.summary(self.class_names)
        return result
