"""Count by example: box one object (or a few) on a reference frame -> YOLOE finds everything
that looks like it on every frame -> track -> count each object once.

No class name and no training: the examples are turned into a visual-prompt embedding once
(``backend.py``), and every frame is then searched for objects that match it.

Two counts are kept, as in the other counting projects:

* with a ``line`` (a flow of objects, the sample's conveyor): each tracked object is counted once
  when it crosses the line - the headline;
* always: **unique** objects - tracks seen for at least ``counting.min_track_frames`` frames -
  and the number in view on each frame.

The model is the project's own ``yoloe-visual`` backend; tracking, the line counter, drawing and
the runner come from ``core``; example boxes, the size check and the tally are ``logic.py``.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Protocol

import backend  # noqa: F401  (registers the "yoloe-visual" backend with core.models)
import cv2
import numpy as np
import supervision as sv
from logic import ObjectTally, boxes_to_pixels, check_example_boxes, example_strip, size_mask
from pydantic import Field, field_validator, model_validator

from core.annotate import FONT, WHITE, SceneAnnotator, draw_line, draw_panel, text_scale
from core.config import ConfigPath, LineConfig, ProjectConfig, StrictModel, Units
from core.counting import LineCounter
from core.models import build_segmenter
from core.runner import write_table
from core.tracking import Tracker
from core.video import LiveSource, VideoInfo, read_frame

PANEL_ANCHOR = "top-left"


def write_csv(path: Path, rows: list[dict], columns: list[str]) -> Path:
    """``core.runner.write_table``, but an empty table still gets its header ``columns``
    (``write_table`` takes the columns from the rows)."""
    if rows:
        return write_table(path, rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        csv.writer(handle).writerow(columns)
    return path


class ExampleSegmenter(Protocol):
    """A ``core.models.Segmenter`` that is prompted with example boxes (``backend.YoloeVisual``)."""

    device: str

    @property
    def class_names(self) -> dict[int, str]: ...

    def set_examples(self, image: np.ndarray, boxes_px: np.ndarray) -> sv.Detections: ...

    def predict(self, frame: np.ndarray) -> sv.Detections: ...


class ExamplesConfig(StrictModel):
    """What to count, shown by example."""

    boxes: list[tuple[float, float, float, float]] = Field(min_length=1)
    """Example boxes ``[x1, y1, x2, y2]`` on the reference image; several boxes describe one kind
    of object (they are merged into one embedding)."""
    units: Units = "relative"
    """``relative``: fractions of the reference image (0-1); ``pixel``: its pixels."""
    reference_frame: int = Field(0, ge=0)
    """Frame of the video the boxes were drawn on (ignored when ``reference_image`` is set)."""
    reference_image: ConfigPath | None = None
    """An image file the boxes were drawn on, instead of a frame of the video."""
    label: str = "object"
    """Name shown on the video and in the outputs. Only a label: it is never given to the model."""
    max_size_ratio: float | None = Field(None, ge=1.0)
    """Drop detections whose box area differs from the examples' median by more than this
    factor (either way); ``null`` keeps every size."""

    @field_validator("label")
    @classmethod
    def _ascii_label(cls, value: str) -> str:
        value = value.strip() or "object"
        if not value.isascii():
            raise ValueError("label must be ASCII (it is drawn with OpenCV fonts)")
        return value

    @model_validator(mode="after")
    def _check_boxes(self) -> ExamplesConfig:
        self.boxes = check_example_boxes(self.boxes, self.units)
        return self


class CountingConfig(StrictModel):
    min_track_frames: int = Field(10, ge=1)
    """Frames a track must be seen on before it counts as a distinct object."""


class CountByExampleConfig(ProjectConfig):
    """``config.yaml`` schema: shared project fields, the examples, an optional line, counting."""

    examples: ExamplesConfig
    line: LineConfig | None = None
    counting: CountingConfig = Field(default_factory=CountingConfig)


def load_reference(config: CountByExampleConfig) -> np.ndarray | None:
    """The image the example boxes were drawn on, as BGR - or ``None`` when it is the first
    frame of the video, which the pipeline then takes as it arrives (works for live sources)."""
    examples = config.examples
    if examples.reference_image is not None:
        image = cv2.imread(str(examples.reference_image), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f"Cannot read reference image {examples.reference_image}")
        return image
    if examples.reference_frame == 0:
        return None
    if isinstance(config.source, LiveSource):
        raise ValueError("On a live source the examples must be drawn on its first frame "
                         "(reference_frame: 0) or on a saved image (reference_image).")
    return read_frame(config.source, examples.reference_frame)


def panel_bottom(resolution_wh: tuple[int, int], rows: int, anchor: str) -> int:
    """Lowest pixel row covered by a ``draw_panel`` table of ``rows`` rows plus a title,
    found by drawing one on a blank frame."""
    width, height = resolution_wh
    probe = np.full((height, width, 3), 255, dtype=np.uint8)
    draw_panel(probe, [["x", 0]] * rows, title="t", anchor=anchor)
    covered = np.flatnonzero((probe < 255).any(axis=(1, 2)))
    return int(covered.max()) if len(covered) else 0


class CountByExamplePipeline:
    """Implements ``core.runner.FramePipeline``.

    ``reference`` (BGR image) overrides where the example boxes come from; the app passes the
    frame the user clicked on. Otherwise it is loaded as the config says (``load_reference``).
    """

    def __init__(self, config: CountByExampleConfig, segmenter: ExampleSegmenter | None = None,
                 reference: np.ndarray | None = None) -> None:
        self.config = config
        self.segmenter = segmenter or build_segmenter(config.model)
        if not callable(getattr(self.segmenter, "set_examples", None)):
            raise TypeError(f"Backend {config.model.backend!r} cannot be prompted with examples; "
                            "use model.backend: yoloe-visual")
        self.reference = reference
        self.label = config.examples.label

    # --- set-up -----------------------------------------------------------------------------

    def start(self, info: VideoInfo) -> None:
        self.info = info
        self.tracker = Tracker(info.fps, self.config.tracker)
        self.tally = ObjectTally(self.config.counting.min_track_frames)
        self.counter: LineCounter | None = None
        if self.config.line is not None:
            line = self.config.line
            start, end = line.to_pixels(info.width, info.height)
            self.counter = LineCounter(start, end, anchor=line.anchor, min_frames=line.min_frames)
        self.annotator = SceneAnnotator.from_config(info.resolution_wh, self.config.annotation)
        self.counted_ids: set[int] = set()
        self.dropped_by_size = 0
        self.reference_image: np.ndarray | None = None
        self.example_px = np.zeros((0, 4), dtype=np.float32)
        self.example_video_px = np.zeros((0, 4), dtype=np.float32)
        self.reference_found = 0
        self.reference_index: int | None = None
        reference = self.reference if self.reference is not None else load_reference(self.config)
        if reference is not None:
            self._prompt(reference)

    def _prompt(self, image: np.ndarray, index: int | None = None) -> None:
        """Turn the example boxes on ``image`` into the model's prompt (once per video)."""
        examples = self.config.examples
        height, width = image.shape[:2]
        self.example_px = boxes_to_pixels(examples.boxes, examples.units, width, height)
        found = self.segmenter.set_examples(image, self.example_px)
        self.reference_found = len(found)
        self.reference_image = image.copy()
        self.reference_index = index
        # The same boxes at the video's resolution, for the size check (the reference image may
        # be a different size).
        scale = np.array([self.info.width / width, self.info.height / height] * 2, dtype=np.float32)
        self.example_video_px = self.example_px * scale
        strip_height = max(24, round(min(self.info.resolution_wh) / 10))
        self.strip = example_strip(image, self.example_px, strip_height,
                                   max_width=self.info.width // 3)
        self.strip_top = panel_bottom(self.info.resolution_wh, 3 if self.counter else 2,
                                      PANEL_ANCHOR) + round(8 * min(self.info.resolution_wh) / 720)

    # --- per frame --------------------------------------------------------------------------

    def process(self, frame: np.ndarray, index: int) -> np.ndarray:
        if self.reference_image is None:  # reference_frame 0: the first frame is the reference
            self._prompt(frame, index)
        detections = self.segmenter.predict(frame)
        keep = size_mask(detections, self.example_video_px, self.config.examples.max_size_ratio)
        if not keep.all():
            self.dropped_by_size += int((~keep).sum())
            detections = detections[keep]
        tracked = self.tracker.update(detections)
        self.tally.update(tracked, index)
        scene = frame.copy()
        if self.counter is not None:
            for crossing in self.counter.update(tracked, frame_index=index):
                self.counted_ids.add(crossing.tracker_id)
            draw_line(scene, self.counter.start, self.counter.end)
        if len(tracked) > 0:
            labels = [f"#{int(tid)}" for tid in tracked.tracker_id]
            colours = None
            if self.counter is not None:  # colour 0: still to cross, colour 1: counted
                colours = [int(int(tid) in self.counted_ids) for tid in tracked.tracker_id]
            scene = self.annotator.draw(scene, tracked, labels, color_index=colours)
        rows = []
        if self.counter is not None:
            rows.append(["crossed the line", self.counter.total])
        rows += [["seen (distinct)", self.tally.unique], ["in view now", len(tracked)]]
        draw_panel(scene, rows, title=f"Counting '{self.label}' by example",
                   anchor=PANEL_ANCHOR)
        self._draw_strip(scene)
        return scene

    def _draw_strip(self, scene: np.ndarray) -> None:
        """The example crops under the panel, captioned, so the video shows what was asked."""
        strip = self.strip
        margin = round(12 * text_scale(scene))
        scale = text_scale(scene) * 0.8
        caption = "example" + ("s" if len(self.example_px) > 1 else "")
        (_, text_h), _ = cv2.getTextSize(caption, FONT, scale, 1)
        top = self.strip_top
        x0 = margin
        height, width = strip.shape[:2]
        frame_h, frame_w = scene.shape[:2]
        if top + text_h + 8 + height > frame_h or x0 + width > frame_w:
            return
        region = scene[top:top + text_h + 12 + height + 4, x0:x0 + max(width, 1) + 8]
        cv2.addWeighted(np.zeros_like(region), 0.7, region, 0.3, 0, dst=region)
        cv2.putText(scene, caption, (x0 + 4, top + text_h + 4), FONT, scale, WHITE, 1, cv2.LINE_AA)
        y0 = top + text_h + 10
        scene[y0:y0 + height, x0 + 4:x0 + 4 + width] = strip

    # --- results ----------------------------------------------------------------------------

    def table(self) -> list[dict]:
        row: dict = {"object": self.label}
        if self.counter is not None:
            row.update({"crossed": self.counter.total, "in": self.counter.in_count,
                        "out": self.counter.out_count})
        row.update({"unique": self.tally.unique, "median_in_view": self.tally.median_in_view(),
                    "peak_in_view": self.tally.peak_in_view()})
        return [row]

    def summary(self) -> dict:
        model, examples = self.config.model, self.config.examples
        reference = (str(examples.reference_image) if examples.reference_image is not None
                     else "provided by the caller" if self.reference is not None
                     else f"frame {examples.reference_frame}")
        result = {
            "model": {
                "backend": model.backend,
                "weights": model.weights,
                "imgsz": model.imgsz,
                "confidence": model.confidence,
                "device": self.segmenter.device,
                "prompt": "visual (example boxes); no text",
            },
            "examples": {
                "label": self.label,
                "reference": reference,
                "boxes": [list(box) for box in examples.boxes],
                "units": examples.units,
                "boxes_px": np.round(self.example_px, 1).tolist(),
                "found_on_reference": self.reference_found,
                "max_size_ratio": examples.max_size_ratio,
                "dropped_by_size": self.dropped_by_size,
            },
            "settings": {
                "min_track_frames": self.config.counting.min_track_frames,
                "line": None if self.counter is None else
                {"start": list(self.counter.start), "end": list(self.counter.end)},
            },
            "headline": "crossed" if self.counter is not None else "unique",
            "counts": {
                "unique": self.tally.unique,
                "median_in_view": self.tally.median_in_view(),
                "peak_in_view": self.tally.peak_in_view(),
                **({"crossed": self.counter.total, "in": self.counter.in_count,
                    "out": self.counter.out_count} if self.counter is not None else {}),
            },
        }
        if self.counter is not None:
            result["line_crossings"] = self.counter.summary({0: self.label})
        return result

    def finish(self, output_dir: Path, stem: str) -> dict[str, Path]:
        fps = self.info.fps
        extras = {
            "objects": write_csv(output_dir / f"{stem}_objects.csv", self.tally.object_rows(fps),
                                 ObjectTally.OBJECT_COLUMNS),
            "frames": write_table(output_dir / f"{stem}_frames.csv",
                                  [{"frame": index, "time_s": round(index / fps, 3),
                                    "in_view": count}
                                   for index, count in self.tally.per_frame]),
        }
        if self.reference_image is not None:
            image = self.reference_image.copy()
            thickness = max(2, round(min(image.shape[:2]) / 360))
            for x1, y1, x2, y2 in np.rint(self.example_px).astype(int):
                cv2.rectangle(image, (x1, y1), (x2, y2), (0, 0, 0), thickness + 2)
                cv2.rectangle(image, (x1, y1), (x2, y2), (0, 220, 255), thickness)
            path = output_dir / f"{stem}_examples.jpg"
            cv2.imwrite(str(path), image)
            extras["examples"] = path
        return extras
