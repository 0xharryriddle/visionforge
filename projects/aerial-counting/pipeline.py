"""Aerial counting: oriented boxes from above -> track -> counts, sizes and headings per class.

Which count to read depends on the camera (``counting.camera``):

* ``fixed`` (a hovering drone or a mast camera; the default sample): every object stays in
  view under one tracker id, so the headline is **unique** objects - tracks seen for at least
  ``counting.min_track_frames`` frames. An optional counting ``line`` (off by default) adds
  once-per-id crossings for traffic.
* ``moving`` (a drone flying a survey line): objects leave and re-enter, ids are not reliable
  across that, so the headline is the **median in view** per frame; the unique count is still
  reported but over-counts.

The model is the project's own ``yolo-obb`` backend (``backend.py``); tracking, the line counter,
the panel and the runner come from ``core``; sizes and headings are ``logic.py``.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Literal

import backend  # noqa: F401  (registers the "yolo-obb" backend with core.models)
import cv2
import numpy as np
import supervision as sv
from chart import save_heading_rose
from logic import SurveyTally
from pydantic import Field

from core.annotate import FONT, draw_line, draw_panel, text_scale
from core.config import LineConfig, ProjectConfig, StrictModel
from core.counting import LineCounter
from core.models import Segmenter, build_segmenter
from core.runner import write_table
from core.tracking import Tracker
from core.video import VideoInfo

# One colour per DOTA v1 class id, so a class keeps its colour whatever subset is counted.
CLASS_COLOURS = [
    "#ffffff",  # 0 plane
    "#3d7bff",  # 1 ship
    "#b0b0b0",  # 2 storage tank
    "#8bc34a",  # 3 baseball diamond
    "#4caf50",  # 4 tennis court
    "#009688",  # 5 basketball court
    "#cddc39",  # 6 ground track field
    "#795548",  # 7 harbor
    "#9e9e9e",  # 8 bridge
    "#ff9f1a",  # 9 large vehicle
    "#00e5ff",  # 10 small vehicle
    "#e040fb",  # 11 helicopter
    "#607d8b",  # 12 roundabout
    "#aed581",  # 13 soccer ball field
    "#40c4ff",  # 14 swimming pool
]


PANEL_ANCHOR = "top-right"


def write_csv(path: Path, rows: list[dict], columns: list[str]) -> Path:
    """``core.runner.write_table``, but an empty table still gets its header ``columns``
    (``write_table`` takes the columns from the rows)."""
    if rows:
        return write_table(path, rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        csv.writer(handle).writerow(columns)
    return path


class CountingConfig(StrictModel):
    """How objects are counted (see the module docstring)."""

    camera: Literal["fixed", "moving"] = "fixed"
    """``fixed``: the headline is unique tracked objects; ``moving``: the median per frame."""
    min_track_frames: int = Field(15, ge=1)
    """Frames a track must be seen in before it counts as an object (suppresses flicker)."""


class SurveyConfig(StrictModel):
    """Measurements from the rotated boxes."""

    metres_per_pixel: float | None = Field(None, gt=0)
    """Ground sample distance; when given, sizes are also reported in metres."""
    heading_bins: int = Field(12, ge=1, le=180)
    """Sectors of the 0-180 degree heading histogram (12 = 15 degrees each)."""
    min_aspect: float = Field(1.15, ge=1.0)
    """Boxes less elongated than this (length / width) have no reliable heading."""
    chart: bool = True
    """Also write the heading histogram as a PNG rose."""


class AerialCountingConfig(ProjectConfig):
    """``config.yaml`` schema: shared project fields, optional line, counting, survey."""

    line: LineConfig | None = None
    counting: CountingConfig = Field(default_factory=CountingConfig)
    survey: SurveyConfig = Field(default_factory=SurveyConfig)


def panel_bottom(resolution_wh: tuple[int, int], rows: int, anchor: str) -> int:
    """Lowest pixel row covered by a ``core.annotate.draw_panel`` table of ``rows`` lines
    (header and title included) at this resolution: found by drawing one on a blank frame."""
    width, height = resolution_wh
    probe = np.full((height, width, 3), 255, dtype=np.uint8)
    draw_panel(probe, [["x", 0, 0]] * rows, title="t", header=["a", "b", "c"], anchor=anchor)
    covered = np.flatnonzero((probe < 255).any(axis=(1, 2)))
    return int(covered.max()) if len(covered) else 0


def draw_legend(frame: np.ndarray, items: list[tuple[str, tuple[int, int, int]]],
                top: int = 0) -> np.ndarray:
    """Colour key in the top-right corner, starting at row ``top``, in place: one swatch and
    name per class."""
    if not items:
        return frame
    scale = text_scale(frame) * 0.85
    thickness = max(1, round(scale * 1.6))
    sizes = [cv2.getTextSize(name, FONT, scale, thickness)[0] for name, _ in items]
    line = round(max(h for _, h in sizes) * 2.0)
    swatch = round(line * 0.6)
    pad = round(10 * scale)
    width = swatch + pad * 3 + max(w for w, _ in sizes)
    height = line * len(items) + pad
    frame_h, frame_w = frame.shape[:2]
    margin = round(12 * text_scale(frame))
    x0, y0 = max(0, frame_w - width - margin), min(max(0, top), max(0, frame_h - height))
    region = frame[y0:y0 + height, x0:x0 + width]
    cv2.addWeighted(np.zeros_like(region), 0.65, region, 0.35, 0, dst=region)
    for i, (name, colour) in enumerate(items):
        top = y0 + pad // 2 + i * line + (line - swatch) // 2
        cv2.rectangle(frame, (x0 + pad, top), (x0 + pad + swatch, top + swatch), colour, -1)
        cv2.putText(frame, name, (x0 + 2 * pad + swatch, top + swatch), FONT, scale,
                    (255, 255, 255), thickness, cv2.LINE_AA)
    return frame


class AerialCountingPipeline:
    """Implements ``core.runner.FramePipeline``."""

    def __init__(self, config: AerialCountingConfig, segmenter: Segmenter | None = None) -> None:
        self.config = config
        self.segmenter = segmenter or build_segmenter(config.model)
        self.class_names = self.segmenter.class_names

    def start(self, info: VideoInfo) -> None:
        self.info = info
        self.tracker = Tracker(info.fps, self.config.tracker)
        self.tally = SurveyTally(self.config.counting.min_track_frames,
                                 self.config.survey.min_aspect)
        self.counter: LineCounter | None = None
        if self.config.line is not None:
            line = self.config.line
            start, end = line.to_pixels(info.width, info.height)
            self.counter = LineCounter(start, end, anchor=line.anchor, min_frames=line.min_frames)
        palette = self.config.annotation.palette or CLASS_COLOURS
        self.palette = sv.ColorPalette.from_hex(list(palette))
        thickness = max(2, round(min(info.width, info.height) / 360))
        self.boxes = sv.OrientedBoxAnnotator(color=self.palette, thickness=thickness,
                                             color_lookup=sv.ColorLookup.CLASS)
        self.labels = sv.LabelAnnotator(
            color=self.palette, text_color=sv.Color.BLACK,
            text_scale=max(0.35, min(info.width, info.height) / 720 * 0.4),
            text_thickness=1, text_padding=2, text_position=sv.Position.TOP_CENTER,
            color_lookup=sv.ColorLookup.CLASS, smart_position=self.config.annotation.smart_labels,
        )
        self.legend = [(name, self.palette.by_idx(class_id).as_bgr())
                       for class_id, name in self.class_names.items()]
        # Panel and legend go top-right (rooftops on the sample, not road), legend below it.
        self.legend_top = panel_bottom(info.resolution_wh, len(self.class_names) + 1,
                                       PANEL_ANCHOR) + round(8 * min(info.resolution_wh) / 720)

    def process(self, frame: np.ndarray, index: int) -> np.ndarray:
        tracked = self.tracker.update(self.segmenter.predict(frame))
        self.tally.update(tracked, index, self.info.resolution_wh)
        scene = frame.copy()
        if self.counter is not None:
            self.counter.update(tracked, frame_index=index)
            draw_line(scene, self.counter.start, self.counter.end)
        if len(tracked) > 0:
            scene = self.boxes.annotate(scene, tracked)
            if self.config.annotation.show_labels:
                labels = [f"{int(tracker_id)}" for tracker_id in tracked.tracker_id]
                scene = self.labels.annotate(scene, tracked, labels=labels)

        unique = self.tally.unique
        crossed = self.crossed()
        header = ["class", "seen", "now"] + (["crossed"] if crossed is not None else [])
        rows = []
        for class_id, name in self.class_names.items():
            row = [name, unique[class_id], self.tally.current[class_id]]
            rows.append(row + ([crossed[class_id]] if crossed is not None else []))
        total = ["TOTAL", sum(unique.values()), sum(self.tally.current.values())]
        rows.append(total + ([sum(crossed.values())] if crossed is not None else []))
        title = "Objects seen / in view" if self.config.counting.camera == "fixed" \
            else "In view now (seen over-counts)"
        draw_panel(scene, rows, title=title, header=header, anchor=PANEL_ANCHOR)
        draw_legend(scene, self.legend, top=self.legend_top)
        return scene

    def crossed(self) -> dict[int, int] | None:
        """Line crossings per class id (both directions), or ``None`` without a line."""
        if self.counter is None:
            return None
        return {class_id: self.counter.counts["in"][class_id] + self.counter.counts["out"][class_id]
                for class_id in self.class_names}

    def table(self) -> list[dict]:
        return self.tally.rows(self.class_names, self.config.survey.metres_per_pixel,
                               self.crossed())

    def summary(self) -> dict:
        model, counting, survey = self.config.model, self.config.counting, self.config.survey
        fixed = counting.camera == "fixed"
        result = {
            "model": {
                "backend": model.backend,
                "weights": model.weights,
                "imgsz": model.imgsz,
                "confidence": model.confidence,
                "duplicate_iou": model.duplicate_iou,
                "classes": list(self.class_names.values()),
                "device": self.segmenter.device,
            },
            "settings": {
                "camera": counting.camera,
                "min_track_frames": counting.min_track_frames,
                "metres_per_pixel": survey.metres_per_pixel,
                "heading_bins": survey.heading_bins,
                "min_aspect": survey.min_aspect,
                "line": None if self.counter is None else
                {"start": list(self.counter.start), "end": list(self.counter.end)},
            },
            "headline": "unique" if fixed else "median_in_view",
            "dependable": (
                "unique: the camera is fixed, each object is tracked once while in view"
                if fixed else
                "median_in_view: the camera moves, so tracks break and unique over-counts"
            ),
            **self.tally.summary(self.class_names, survey.heading_bins, survey.metres_per_pixel),
        }
        if self.counter is not None:
            result["line_crossings"] = self.counter.summary(self.class_names)
        return result

    def finish(self, output_dir: Path, stem: str) -> dict[str, Path]:
        fps, mpp = self.info.fps, self.config.survey.metres_per_pixel
        extras = {
            "objects": write_csv(output_dir / f"{stem}_objects.csv",
                                 self.tally.object_rows(self.class_names, fps, mpp),
                                 self.tally.object_columns(mpp)),
            "frames": write_table(output_dir / f"{stem}_frames.csv",
                                  self.tally.frame_rows(self.class_names, fps)),
        }
        if self.config.survey.chart:
            heading = self.tally.summary(self.class_names, self.config.survey.heading_bins)
            count = heading["heading"]["objects_with_heading"]
            extras["headings"] = save_heading_rose(
                heading["heading"]["histogram"], output_dir / f"{stem}_headings.png",
                f"Heading of {count} objects (degrees, mod 180)")
        return extras
