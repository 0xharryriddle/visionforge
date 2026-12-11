"""Model-free survey logic for rotated (oriented) boxes seen from above.

Everything here works on the four corners of each box - ``detections.data["xyxyxyxy"]``, an
``(N, 4, 2)`` array in pixels, in any corner order - so it is unit-tested without a model:

* :func:`box_geometry` - length (long side), width (short side) and heading of each box;
* :func:`rotated_iou` / :func:`drop_rotated_duplicates` - one object reported twice (as
  "small vehicle" and "large vehicle") is kept once, judged on the rotated boxes rather than
  their upright envelopes, which overlap a lot for diagonal neighbours;
* :func:`heading_histogram`, :func:`axial_mean`, :func:`size_stats`, :func:`covered_fraction`;
* :class:`SurveyTally` - per-frame counts per class, unique objects through tracking, and one
  record per tracked object (first/last time seen, median size, mean heading).

**Heading** is an axis, not a direction: a box gives no way to tell a car's front from its
back, so headings are reported modulo 180 degrees, measured counter-clockwise on screen from the
image's horizontal axis (0 = lying left-right, 90 = lying up-down, 45 = rising to the right).
A near-square box has no meaningful long side; its heading is ``nan`` (not a random 0 or 90).
Averages of headings use the doubled-angle circular mean, so 178 and 2 degrees average to 0,
not 90.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import cv2
import numpy as np
import supervision as sv
from supervision.config import ORIENTED_BOX_COORDINATES

CORNERS = ORIENTED_BOX_COORDINATES
"""Key of ``sv.Detections.data`` holding the ``(N, 4, 2)`` rotated-box corners."""


# --- geometry of one box ------------------------------------------------------------------


def order_corners(corners: np.ndarray) -> np.ndarray:
    """Corners ``(..., 4, 2)`` sorted counter-clockwise around their centre, so consecutive
    points share a side whatever order they came in."""
    corners = np.asarray(corners, dtype=float)
    centre = corners.mean(axis=-2, keepdims=True)
    angles = np.arctan2(corners[..., 1] - centre[..., 1], corners[..., 0] - centre[..., 0])
    order = np.argsort(angles, axis=-1)
    return np.take_along_axis(corners, order[..., None], axis=-2)


def box_geometry(corners: np.ndarray, min_aspect: float = 1.15
                 ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Length, width and heading of each rotated box.

    Args:
        corners: ``(N, 4, 2)`` (or one ``(4, 2)``) corner coordinates in pixels, any order.
        min_aspect: Boxes with ``length / width`` below this get heading ``nan``: on a
            near-square box the long side flips between two perpendicular edges from one
            frame to the next, and so would the heading.

    Returns:
        ``(length, width, heading_deg)``, each of shape ``(N,)``. Length and width are the
        means of opposite sides; heading is in ``[0, 180)``.
    """
    boxes = order_corners(np.asarray(corners, dtype=float).reshape(-1, 4, 2))
    if len(boxes) == 0:
        empty = np.zeros(0)
        return empty, empty.copy(), empty.copy()
    sides = np.roll(boxes, -1, axis=1) - boxes  # side k goes from corner k to corner k+1
    lengths = np.linalg.norm(sides, axis=-1)
    side_a = (lengths[:, 0] + lengths[:, 2]) / 2
    side_b = (lengths[:, 1] + lengths[:, 3]) / 2
    a_is_long = side_a >= side_b
    length = np.where(a_is_long, side_a, side_b)
    width = np.where(a_is_long, side_b, side_a)
    # Direction of the long side: the mean of its two (opposite, antiparallel) copies.
    long_vec = np.where(a_is_long[:, None], sides[:, 0] - sides[:, 2], sides[:, 1] - sides[:, 3])
    # Image y points down; negate it so the angle is counter-clockwise as seen on screen.
    heading = np.degrees(np.arctan2(-long_vec[:, 1], long_vec[:, 0])) % 180.0
    heading = np.where(np.isclose(heading, 180.0), 0.0, heading)
    elongated = (length >= min_aspect * width) & (length > 0)
    heading = np.where(elongated, heading, np.nan)
    return length, width, heading


def polygon_area(corners: np.ndarray) -> np.ndarray:
    """Area of each box ``(N, 4, 2)`` (shoelace formula on the ordered corners)."""
    boxes = order_corners(np.asarray(corners, dtype=float).reshape(-1, 4, 2))
    x, y = boxes[..., 0], boxes[..., 1]
    return 0.5 * np.abs(np.sum(x * np.roll(y, -1, axis=1) - np.roll(x, -1, axis=1) * y, axis=1))


def rotated_iou(a: np.ndarray, b: np.ndarray) -> float:
    """Intersection over union of two rotated boxes ``(4, 2)``."""
    a = order_corners(a).astype(np.float32)
    b = order_corners(b).astype(np.float32)
    area_a, area_b = float(polygon_area(a)[0]), float(polygon_area(b)[0])
    if area_a <= 0 or area_b <= 0:
        return 0.0
    inter, _ = cv2.intersectConvexConvex(a, b)
    inter = max(0.0, float(inter))
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def drop_rotated_duplicates(detections: sv.Detections, iou_threshold: float) -> sv.Detections:
    """Class-agnostic suppression on rotated boxes: keep the most confident of each group of
    boxes overlapping by more than ``iou_threshold``. Order of survivors is preserved.

    YOLO26 checkpoints are end-to-end (no NMS at inference), and now and then the same vehicle
    comes out twice, once per class. Upright envelopes are no good here: two cars parked
    diagonally side by side have heavily overlapping envelopes but disjoint rotated boxes.
    """
    if len(detections) < 2 or CORNERS not in detections.data:
        return detections
    corners = np.asarray(detections.data[CORNERS], dtype=float)
    confidence = detections.confidence
    order = np.arange(len(detections)) if confidence is None else np.argsort(-confidence)
    # Cheap pre-filter: only boxes whose envelopes touch can overlap.
    envelope_iou = sv.box_iou_batch(detections.xyxy, detections.xyxy)
    kept: list[int] = []
    for index in order:
        if all(envelope_iou[index, other] == 0
               or rotated_iou(corners[index], corners[other]) <= iou_threshold
               for other in kept):
            kept.append(int(index))
    if len(kept) == len(detections):
        return detections
    return detections[np.array(sorted(kept))]


# --- statistics ---------------------------------------------------------------------------


def axial_mean(headings: Sequence[float] | np.ndarray) -> tuple[float, float]:
    """Circular mean of axial angles (degrees, modulo 180), ignoring ``nan``.

    Returns ``(mean_deg, alignment)``. ``alignment`` is the mean resultant length of the
    doubled angles: 1 when every heading is the same axis, near 0 when they are spread evenly
    (or split between two perpendicular axes). ``(nan, 0)`` when nothing is left.
    """
    values = np.asarray(headings, dtype=float)
    values = values[~np.isnan(values)]
    if len(values) == 0:
        return math.nan, 0.0
    doubled = np.radians(values * 2.0)
    c, s = float(np.cos(doubled).mean()), float(np.sin(doubled).mean())
    alignment = math.hypot(c, s)
    if alignment < 1e-9:
        return math.nan, 0.0
    mean = (math.degrees(math.atan2(s, c)) / 2.0) % 180.0
    return (0.0 if math.isclose(mean, 180.0) else mean), alignment


def heading_histogram(headings: Sequence[float] | np.ndarray, bins: int = 12) -> list[dict]:
    """Counts of headings in ``bins`` equal sectors of ``[0, 180)``; ``nan`` is skipped.

    Bin ``k`` covers ``[k*w, (k+1)*w)`` degrees with ``w = 180 / bins``.
    """
    if bins < 1:
        raise ValueError("bins must be at least 1")
    values = np.asarray(headings, dtype=float)
    values = values[~np.isnan(values)] % 180.0
    width = 180.0 / bins
    index = np.minimum((values // width).astype(int), bins - 1)
    counts = np.bincount(index, minlength=bins)
    return [{"from_deg": round(k * width, 2), "to_deg": round((k + 1) * width, 2),
             "count": int(counts[k])} for k in range(bins)]


def size_stats(values: Sequence[float] | np.ndarray, scale: float = 1.0, digits: int = 1
               ) -> dict:
    """Count, mean, median, min, max, 10th and 90th percentile of ``values * scale``."""
    data = np.asarray(values, dtype=float) * scale
    data = data[~np.isnan(data)]
    if len(data) == 0:
        return {"count": 0}
    p10, median, p90 = np.percentile(data, [10, 50, 90])
    return {"count": len(data), "mean": round(float(data.mean()), digits),
            "median": round(float(median), digits), "min": round(float(data.min()), digits),
            "max": round(float(data.max()), digits), "p10": round(float(p10), digits),
            "p90": round(float(p90), digits)}


def covered_fraction(corners: np.ndarray, frame_wh: tuple[int, int]) -> float:
    """Fraction of the frame covered by the union of the rotated boxes (overlaps once)."""
    boxes = np.asarray(corners, dtype=float).reshape(-1, 4, 2)
    width, height = frame_wh
    if len(boxes) == 0 or width <= 0 or height <= 0:
        return 0.0
    canvas = np.zeros((height, width), dtype=np.uint8)
    # One call per box: a single fillPoly with several polygons fills overlaps even-odd,
    # so two overlapping boxes would cancel out where they meet.
    for polygon in np.rint(order_corners(boxes)).astype(np.int32):
        cv2.fillConvexPoly(canvas, polygon, 1)
    return float(canvas.mean())


def median_int(values: Sequence[int]) -> float:
    """Median of a list of counts, as a number with at most one decimal (0 when empty)."""
    return round(float(np.median(values)), 1) if len(values) else 0.0


# --- per-object and per-frame tally -------------------------------------------------------


@dataclass
class TrackRecord:
    """Everything kept about one tracked object."""

    tracker_id: int
    class_id: int
    first_frame: int
    last_frame: int
    frames: int = 0
    lengths: list[float] = field(default_factory=list)
    widths: list[float] = field(default_factory=list)
    headings: list[float] = field(default_factory=list)
    first_centre: tuple[float, float] = (0.0, 0.0)
    last_centre: tuple[float, float] = (0.0, 0.0)

    @property
    def length(self) -> float:
        return float(np.median(self.lengths)) if self.lengths else math.nan

    @property
    def width(self) -> float:
        return float(np.median(self.widths)) if self.widths else math.nan

    @property
    def heading(self) -> float:
        return axial_mean(self.headings)[0]

    @property
    def travelled(self) -> float:
        """Straight-line distance between the first and the last centre, in pixels."""
        return math.dist(self.first_centre, self.last_centre)


class SurveyTally:
    """Counts and per-object measurements from tracked rotated boxes.

    Three numbers per class, and which one to trust depends on the camera:

    * ``unique`` - distinct tracks seen in at least ``min_frames`` frames. Dependable on a
      fixed or hovering camera (the default sample): each object stays in view, under one id.
    * ``median_in_view`` / ``peak_in_view`` - objects on one frame. Dependable on a moving
      drone, where the same object leaves and re-enters and tracks cannot be trusted to count
      it once; ``median`` shrugs off frames where the model blinks.

    Args:
        min_frames: Frames a track needs before it counts as an object (suppresses flicker).
        min_aspect: Passed to :func:`box_geometry`.
    """

    def __init__(self, min_frames: int = 1, min_aspect: float = 1.15) -> None:
        if min_frames < 1:
            raise ValueError("min_frames must be at least 1")
        self.min_frames = min_frames
        self.min_aspect = min_aspect
        self.frames = 0
        self.current: Counter[int] = Counter()
        self.per_frame: list[dict] = []
        self.tracks: dict[int, TrackRecord] = {}

    def update(self, detections: sv.Detections, frame_index: int,
               frame_wh: tuple[int, int]) -> Counter[int]:
        """Feed one frame of tracked detections (with corners); return its count per class."""
        self.frames += 1
        self.current = Counter()
        corners = np.zeros((0, 4, 2))
        if len(detections) > 0:
            if detections.tracker_id is None or detections.class_id is None:
                raise ValueError("SurveyTally needs detections with tracker_id and class_id")
            if CORNERS not in detections.data:
                raise ValueError(f"SurveyTally needs rotated corners in data[{CORNERS!r}]")
            corners = np.asarray(detections.data[CORNERS], dtype=float).reshape(-1, 4, 2)
            length, width, heading = box_geometry(corners, self.min_aspect)
            centres = corners.mean(axis=1)
            for i, (tracker_id, class_id) in enumerate(
                    zip(detections.tracker_id, detections.class_id, strict=True)):
                tracker_id, class_id = int(tracker_id), int(class_id)
                self.current[class_id] += 1
                centre = (float(centres[i, 0]), float(centres[i, 1]))
                record = self.tracks.get(tracker_id)
                if record is None:
                    record = TrackRecord(tracker_id, class_id, frame_index, frame_index,
                                         first_centre=centre)
                    self.tracks[tracker_id] = record
                record.class_id = class_id  # the tracker's voted class: latest is best
                record.last_frame = frame_index
                record.last_centre = centre
                record.frames += 1
                record.lengths.append(float(length[i]))
                record.widths.append(float(width[i]))
                record.headings.append(float(heading[i]))
        self.per_frame.append({"frame": frame_index, "counts": dict(self.current),
                               "covered": covered_fraction(corners, frame_wh)})
        return self.current

    # -- counts --

    @property
    def confirmed(self) -> list[TrackRecord]:
        """Tracks seen in at least ``min_frames`` frames, in order of first appearance."""
        return [record for record in self.tracks.values() if record.frames >= self.min_frames]

    @property
    def unique(self) -> Counter[int]:
        return Counter(record.class_id for record in self.confirmed)

    def in_view(self, class_id: int | None = None) -> list[int]:
        """Per-frame counts of one class, or of all classes with ``None``."""
        if class_id is None:
            return [sum(frame["counts"].values()) for frame in self.per_frame]
        return [frame["counts"].get(class_id, 0) for frame in self.per_frame]

    # -- reports --

    def rows(self, class_names: Mapping[int, str], metres_per_pixel: float | None = None,
             crossed: Mapping[int, int] | None = None) -> list[dict]:
        """One row per class plus TOTAL: counts by each rule and median sizes."""
        unique = self.unique
        rows = []
        groups: list[tuple[str, int | None]] = [(name, cid) for cid, name in class_names.items()]
        groups.append(("TOTAL", None))
        for name, class_id in groups:
            objects = [r for r in self.confirmed if class_id is None or r.class_id == class_id]
            in_view = self.in_view(class_id)
            row: dict = {"class": name}
            if crossed is not None:
                row["crossed"] = int(sum(crossed.values()) if class_id is None
                                     else crossed.get(class_id, 0))
            row["unique"] = len(objects) if class_id is None else unique[class_id]
            row["median_in_view"] = median_int(in_view)
            row["peak_in_view"] = max(in_view, default=0)
            lengths = [r.length for r in objects]
            widths = [r.width for r in objects]
            row["median_length_px"] = size_stats(lengths).get("median", "")
            row["median_width_px"] = size_stats(widths).get("median", "")
            if metres_per_pixel:
                row["median_length_m"] = size_stats(lengths, metres_per_pixel, 2).get("median", "")
                row["median_width_m"] = size_stats(widths, metres_per_pixel, 2).get("median", "")
            rows.append(row)
        return rows

    @staticmethod
    def object_columns(metres_per_pixel: float | None = None) -> list[str]:
        """The columns of :meth:`object_rows`, also when no object was confirmed."""
        metres = ["length_m", "width_m"] if metres_per_pixel else []
        return ["id", "class", "first_seen_s", "last_seen_s", "frames", "length_px", "width_px",
                *metres, "heading_deg", "travelled_px"]

    def object_rows(self, class_names: Mapping[int, str], fps: float,
                    metres_per_pixel: float | None = None) -> list[dict]:
        """One row per confirmed object: id, class, when seen, size, heading."""
        rows = []
        for record in self.confirmed:
            row = {
                "id": record.tracker_id,
                "class": class_names.get(record.class_id, str(record.class_id)),
                "first_seen_s": round(record.first_frame / fps, 2),
                "last_seen_s": round(record.last_frame / fps, 2),
                "frames": record.frames,
                "length_px": round(record.length, 1),
                "width_px": round(record.width, 1),
            }
            if metres_per_pixel:
                row["length_m"] = round(record.length * metres_per_pixel, 2)
                row["width_m"] = round(record.width * metres_per_pixel, 2)
            heading = record.heading
            row["heading_deg"] = "" if math.isnan(heading) else round(heading, 1)
            row["travelled_px"] = round(record.travelled, 1)
            rows.append(row)
        return rows

    def frame_rows(self, class_names: Mapping[int, str], fps: float) -> list[dict]:
        """One row per processed frame: time, count per class, fraction of frame covered."""
        rows = []
        for frame in self.per_frame:
            row = {"frame": frame["frame"], "time_s": round(frame["frame"] / fps, 3)}
            for class_id, name in class_names.items():
                row[name] = frame["counts"].get(class_id, 0)
            row["covered_pct"] = round(100 * frame["covered"], 2)
            rows.append(row)
        return rows

    def summary(self, class_names: Mapping[int, str], bins: int = 12,
                metres_per_pixel: float | None = None) -> dict:
        """JSON-serialisable counts by each rule, heading histogram, size and area figures."""
        objects = self.confirmed
        headings = [r.heading for r in objects]
        mean_heading, alignment = axial_mean(headings)
        covered = [frame["covered"] for frame in self.per_frame]
        per_class = {}
        for class_id, name in class_names.items():
            mine = [r for r in objects if r.class_id == class_id]
            entry = {
                "unique": len(mine),
                "median_in_view": median_int(self.in_view(class_id)),
                "peak_in_view": max(self.in_view(class_id), default=0),
                "length_px": size_stats([r.length for r in mine]),
                "width_px": size_stats([r.width for r in mine]),
                "heading_histogram": heading_histogram([r.heading for r in mine], bins),
            }
            if metres_per_pixel:
                entry["length_m"] = size_stats([r.length for r in mine], metres_per_pixel, 2)
                entry["width_m"] = size_stats([r.width for r in mine], metres_per_pixel, 2)
            per_class[name] = entry
        result = {
            "unique_min_frames": self.min_frames,
            "unique_total": len(objects),
            "median_in_view_total": median_int(self.in_view()),
            "peak_in_view_total": max(self.in_view(), default=0),
            "per_class": per_class,
            "heading": {
                "convention": "degrees modulo 180, counter-clockwise on screen from the "
                              "image's horizontal axis; one heading per object",
                "objects_with_heading": int(np.sum(~np.isnan(np.asarray(headings, float)))),
                "mean_deg": None if math.isnan(mean_heading) else round(mean_heading, 1),
                "alignment": round(alignment, 3),
                "histogram": heading_histogram(headings, bins),
            },
            "size_px": {"length": size_stats([r.length for r in objects]),
                        "width": size_stats([r.width for r in objects])},
            "area_covered": {
                "mean_pct": round(100 * float(np.mean(covered)), 2) if covered else 0.0,
                "peak_pct": round(100 * float(np.max(covered)), 2) if covered else 0.0,
            },
        }
        if metres_per_pixel:
            result["size_m"] = {
                "length": size_stats([r.length for r in objects], metres_per_pixel, 2),
                "width": size_stats([r.width for r in objects], metres_per_pixel, 2),
            }
        return result
