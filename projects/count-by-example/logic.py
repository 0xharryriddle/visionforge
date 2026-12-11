"""Model-free logic of count-by-example: example boxes (parsing, units, two-click drawing), a
size check against the examples, the per-track tally and the example strip drawn on the video.

Everything here works on numpy arrays and ``supervision.Detections`` and is unit-tested without
a model.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import cv2
import numpy as np
import supervision as sv

from core.config import Units, scale_points

Box = tuple[float, float, float, float]


# --- example boxes --------------------------------------------------------------------------


def parse_box(text: str) -> Box:
    """``"x1,y1,x2,y2"`` (the ``--example`` flag) -> a box with its corners in order.

    >>> parse_box("0.5, 0.2, 0.3, 0.4")
    (0.3, 0.2, 0.5, 0.4)
    """
    parts = [part for part in text.replace(";", ",").split(",") if part.strip()]
    if len(parts) != 4:
        raise ValueError(f"An example box is four numbers x1,y1,x2,y2; got {text!r}")
    try:
        x1, y1, x2, y2 = (float(part) for part in parts)
    except ValueError:
        raise ValueError(f"An example box is four numbers x1,y1,x2,y2; got {text!r}") from None
    return order_box((x1, y1, x2, y2))


def order_box(box: Sequence[float]) -> Box:
    """Return the box as (left, top, right, bottom), whichever corners it was given by."""
    x1, y1, x2, y2 = (float(value) for value in box)
    return min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)


def check_example_boxes(boxes: Sequence[Sequence[float]], units: Units) -> list[Box]:
    """Order every box and reject empty ones (and, in relative units, ones outside 0-1)."""
    ordered = [order_box(box) for box in boxes]
    for box in ordered:
        if len(box) != 4:
            raise ValueError(f"An example box is four numbers, got {box}")
        if box[2] <= box[0] or box[3] <= box[1]:
            raise ValueError(f"Example box {box} has no area")
        if units == "relative" and not all(0.0 <= value <= 1.0 for value in box):
            raise ValueError(f"Relative example box {box} must lie within 0-1 "
                             "(set examples.units: pixel to give pixels)")
    return ordered


def boxes_to_pixels(boxes: Sequence[Sequence[float]], units: Units, width: int,
                    height: int) -> np.ndarray:
    """Example boxes as an ``(N, 4)`` float array of pixels on a ``width`` x ``height`` image
    (relative units scale like ``core.config`` lines and zones: 0-1 maps to 0..size-1)."""
    if len(boxes) == 0:
        return np.zeros((0, 4), dtype=np.float32)
    corners = np.asarray(boxes, dtype=float).reshape(-1, 2)
    pixels = scale_points([tuple(point) for point in corners], units, width, height)
    return pixels.reshape(-1, 4).astype(np.float32)


def pixels_to_relative(box_px: Sequence[float], width: int, height: int) -> Box:
    """A pixel box on a ``width`` x ``height`` image -> relative units (inverse of the above)."""
    x1, y1, x2, y2 = order_box(box_px)
    sx, sy = max(1, width - 1), max(1, height - 1)
    return (round(min(max(x1 / sx, 0.0), 1.0), 4), round(min(max(y1 / sy, 0.0), 1.0), 4),
            round(min(max(x2 / sx, 0.0), 1.0), 4), round(min(max(y2 / sy, 0.0), 1.0), 4))


@dataclass
class ClickBoxes:
    """Boxes drawn with two clicks each (the Gradio app): first corner, then opposite corner.

    ``pending`` is the first corner of a box still being drawn. A second click closer than
    ``min_size`` pixels to it in either direction is taken as a new first corner instead.
    """

    boxes: list[Box] = field(default_factory=list)
    pending: tuple[int, int] | None = None
    min_size: int = 4

    def click(self, x: int, y: int) -> bool:
        """Register a click; return True when it completed a box."""
        if self.pending is None:
            self.pending = (int(x), int(y))
            return False
        px, py = self.pending
        if abs(x - px) < self.min_size or abs(y - py) < self.min_size:
            self.pending = (int(x), int(y))
            return False
        self.boxes.append(order_box((px, py, x, y)))
        self.pending = None
        return True

    def undo(self) -> None:
        """Drop the corner being drawn, or else the last box."""
        if self.pending is not None:
            self.pending = None
        elif self.boxes:
            self.boxes.pop()

    def clear(self) -> None:
        self.boxes.clear()
        self.pending = None


# --- size check -------------------------------------------------------------------------------


def box_areas(xyxy: np.ndarray) -> np.ndarray:
    xyxy = np.asarray(xyxy, dtype=float).reshape(-1, 4)
    return (xyxy[:, 2] - xyxy[:, 0]).clip(0) * (xyxy[:, 3] - xyxy[:, 1]).clip(0)


def size_mask(detections: sv.Detections, example_boxes_px: np.ndarray,
              max_ratio: float | None) -> np.ndarray:
    """Which detections have a box area within ``max_ratio`` times (either way) of the
    examples' median box area. ``None`` keeps everything.

    The model is asked "what looks like this", not "what is this big"; on a fixed camera the
    objects of interest have about the size of the examples, and two touching objects found as
    one box (or a whole tray) do not.
    """
    keep = np.ones(len(detections), dtype=bool)
    if max_ratio is None or len(detections) == 0 or len(example_boxes_px) == 0:
        return keep
    if max_ratio < 1:
        raise ValueError("max_ratio must be at least 1")
    reference = float(np.median(box_areas(example_boxes_px)))
    ratio = box_areas(detections.xyxy) / max(reference, 1e-9)
    return (ratio <= max_ratio) & (ratio >= 1.0 / max_ratio)


# --- tally ------------------------------------------------------------------------------------


@dataclass
class TrackRecord:
    first: int
    last: int
    frames: int = 0
    confidence_sum: float = 0.0

    @property
    def mean_confidence(self) -> float:
        return self.confidence_sum / self.frames if self.frames else 0.0


class ObjectTally:
    """Distinct tracked objects and the number in view on every frame.

    A track becomes an *object* once it has been seen on ``min_frames`` frames: shorter tracks
    are usually a look-alike that matched for a moment. ``in_view`` counts the confirmed tracks
    of each frame (tracks not yet ``min_frames`` long included: they are on screen now).
    """

    def __init__(self, min_frames: int = 1) -> None:
        if min_frames < 1:
            raise ValueError("min_frames must be at least 1")
        self.min_frames = min_frames
        self.tracks: dict[int, TrackRecord] = {}
        self.per_frame: list[tuple[int, int]] = []

    def update(self, tracked: sv.Detections, index: int) -> None:
        if len(tracked) > 0 and tracked.tracker_id is None:
            raise ValueError("ObjectTally needs tracked detections (tracker_id)")
        confidence = tracked.confidence if len(tracked) else None
        for i, tracker_id in enumerate([] if len(tracked) == 0 else tracked.tracker_id):
            record = self.tracks.setdefault(int(tracker_id), TrackRecord(index, index))
            record.last = index
            record.frames += 1
            record.confidence_sum += 1.0 if confidence is None else float(confidence[i])
        self.per_frame.append((index, len(tracked)))

    def objects(self) -> dict[int, TrackRecord]:
        return {tid: rec for tid, rec in self.tracks.items() if rec.frames >= self.min_frames}

    @property
    def unique(self) -> int:
        return len(self.objects())

    def in_view(self) -> list[int]:
        return [count for _, count in self.per_frame]

    def median_in_view(self) -> float:
        counts = self.in_view()
        return float(np.median(counts)) if counts else 0.0

    def peak_in_view(self) -> int:
        return max(self.in_view(), default=0)

    OBJECT_COLUMNS = ["id", "first_seen_s", "last_seen_s", "frames", "mean_confidence"]
    """The columns of :meth:`object_rows`, also when no object was found."""

    def object_rows(self, fps: float) -> list[dict]:
        return [{"id": tid, "first_seen_s": round(rec.first / fps, 2),
                 "last_seen_s": round(rec.last / fps, 2), "frames": rec.frames,
                 "mean_confidence": round(rec.mean_confidence, 3)}
                for tid, rec in sorted(self.objects().items())]


def spread(values: Sequence[float]) -> dict:
    """Min, max, median and relative range of counts from different example choices."""
    array = np.asarray(values, dtype=float)
    if len(array) == 0:
        return {"n": 0}
    median = float(np.median(array))
    low, high = float(array.min()), float(array.max())
    return {"n": len(array), "min": low, "max": high, "median": median,
            "range_pct": round(100 * (high - low) / median, 1) if median else None}


# --- drawing ----------------------------------------------------------------------------------


def example_strip(image: np.ndarray, boxes_px: np.ndarray, height: int, gap: int = 4,
                  max_width: int | None = None) -> np.ndarray:
    """The example crops side by side, each scaled to ``height`` pixels, on a dark strip.

    ``max_width`` drops the crops that would not fit (at least one is always kept).
    """
    crops = []
    image_h, image_w = image.shape[:2]
    for x1, y1, x2, y2 in np.asarray(boxes_px, dtype=float).reshape(-1, 4):
        left, top = int(max(0, np.floor(x1))), int(max(0, np.floor(y1)))
        right, bottom = int(min(image_w, np.ceil(x2) + 1)), int(min(image_h, np.ceil(y2) + 1))
        crop = image[top:bottom, left:right]
        if crop.size == 0:
            continue
        width = max(1, round(crop.shape[1] * height / crop.shape[0]))
        crops.append(cv2.resize(crop, (width, height), interpolation=cv2.INTER_AREA))
    if max_width is not None:
        kept, used = [], 0
        for crop in crops:
            if kept and used + gap + crop.shape[1] > max_width:
                break
            kept.append(crop)
            used += crop.shape[1] + (gap if kept else 0)
        crops = kept
    if not crops:
        return np.zeros((height, 1, 3), dtype=np.uint8)
    pieces: list[np.ndarray] = []
    for i, crop in enumerate(crops):
        if i:
            pieces.append(np.zeros((height, gap, 3), dtype=np.uint8))
        pieces.append(crop)
    return np.hstack(pieces)
