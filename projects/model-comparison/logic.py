"""Model-free logic that compares checkpoints of one model family on the same clip.

Each model gets its own tracker and its own counting object, built from the same settings, so
any difference between two models' results comes from their detections. This module decides
every number the project reports and needs no model:

* **checkpoint names**: the sizes of one family (``yolo26n-seg.pt`` -> ``yolo26s-seg.pt``) and
  their labels (:func:`sized_checkpoint`, :func:`model_label`);
* **the count**: line crossings (``core.counting.LineCounter``, as the line-counting projects)
  or turning movements through gates with id linking (:class:`TurningCounter`, copied from
  ``projects/turning-counts/logic.py``), behind one interface (:class:`CountKeeper`);
* **event by event against the reference model** (nano): which counting events a bigger model
  adds or loses, matched in time (:func:`match_events`, :func:`compare_events`);
* **detection statistics** that explain a difference: detections per frame and their
  confidence distribution (:class:`DetectionStats`), ids, short ids and probable id breaks
  (:class:`TrackTable`, :func:`track_ends`, :func:`probable_breaks`, copied from
  ``projects/tracker-comparison/logic.py``);
* **the cost**: per-frame times and the ratio between two models measured on the same frames
  (:func:`timing_stats`, :func:`paired_ratio`);
* the **table rows** (:func:`comparison_rows`) and the **model x clip benchmark**
  (:func:`benchmark_rows`).
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field

import cv2
import numpy as np
import supervision as sv

from core.counting import LineCounter

_ANCHORS = {position.value.lower(): position for position in sv.Position}

# -- checkpoints ---------------------------------------------------------------------------

SIZES = ("n", "s", "m", "l", "x")
SIZE_NAMES = {"n": "nano", "s": "small", "m": "medium", "l": "large", "x": "extra-large"}
_SIZED = re.compile(r"^(?P<stem>.*?\d+)(?P<size>[nsmlx])(?P<rest>(-[a-z]+)*\.pt)$")


def sized_checkpoint(reference: str, size: str) -> str:
    """The checkpoint of size ``size`` in the family of ``reference``.

    ``size`` is a letter (``n s m l x``: ``yolo26n-seg.pt`` + ``s`` -> ``yolo26s-seg.pt``) or
    a checkpoint file name, which is returned as given."""
    if size.endswith(".pt"):
        return size
    if size not in SIZES:
        raise ValueError(f"model size must be one of {' '.join(SIZES)} or a .pt file, "
                         f"got {size!r}")
    match = _SIZED.match(reference)
    if match is None:
        raise ValueError(f"cannot tell the size letter of {reference!r}; give the checkpoint "
                         "file names instead of size letters")
    return f"{match['stem']}{size}{match['rest']}"


def model_size(weights: str) -> str | None:
    """Size letter of a checkpoint name (``yolo26s-seg.pt`` -> ``s``), or ``None``."""
    match = _SIZED.match(weights.rsplit("/", 1)[-1].rsplit("\\", 1)[-1])
    return None if match is None else match["size"]


def model_label(weights: str) -> str:
    """Short label for tables and tiles: ``yolo26s-seg.pt`` -> ``yolo26s (small)``."""
    name = weights.replace("\\", "/").rsplit("/", 1)[-1]
    stem = name[:-3] if name.endswith(".pt") else name
    stem = stem.replace("-seg", "")
    size = model_size(name)
    return f"{stem} ({SIZE_NAMES[size]})" if size else stem


# -- track table (copied from projects/tracker-comparison/logic.py) ---------------------------


class TrackTable:
    """Every observation of every track id: frame index and box, in the order seen."""

    def __init__(self) -> None:
        self._rows: dict[int, list[tuple[float, ...]]] = {}

    def add(self, frame_index: int, tracker_ids: Iterable[int], xyxy: np.ndarray) -> None:
        for tracker_id, box in zip(tracker_ids, np.asarray(xyxy, dtype=float).reshape(-1, 4),
                                   strict=True):
            self._rows.setdefault(int(tracker_id), []).append((float(frame_index), *box))

    def add_detections(self, frame_index: int, detections: sv.Detections) -> None:
        if len(detections):
            self.add(frame_index, detections.tracker_id, detections.xyxy)

    @property
    def ids(self) -> list[int]:
        return sorted(self._rows)

    def track(self, tracker_id: int) -> np.ndarray:
        """``(n, 5)`` array: frame, x1, y1, x2, y2."""
        return np.asarray(self._rows[tracker_id], dtype=float).reshape(-1, 5)

    def tracks(self) -> dict[int, np.ndarray]:
        return {tracker_id: self.track(tracker_id) for tracker_id in self.ids}

    def __len__(self) -> int:
        return len(self._rows)


def anchor_points(boxes: np.ndarray, anchor: str = "center") -> np.ndarray:
    """The ``anchor`` point (``center``, ``bottom_center`` ...) of ``(n, 4)`` boxes."""
    if anchor not in _ANCHORS:
        raise ValueError(f"Unknown anchor {anchor!r}. Choose from {sorted(_ANCHORS)}")
    boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
    return sv.Detections(xyxy=boxes).get_anchors_coordinates(_ANCHORS[anchor]) if len(boxes) \
        else np.zeros((0, 2))


def in_polygon(point: Sequence[float], polygons: Sequence[np.ndarray]) -> int:
    """Index of the first polygon that contains ``point`` (edge included), or -1."""
    for index, polygon in enumerate(polygons):
        contour = np.asarray(polygon, dtype=np.float32).reshape(-1, 1, 2)
        if cv2.pointPolygonTest(contour, (float(point[0]), float(point[1])), False) >= 0:
            return index
    return -1


def touches_border(box: Sequence[float], width: int, height: int, margin: float) -> bool:
    """Is the box within ``margin`` (fraction of the frame's shorter side) of a border?"""
    pixels = margin * min(width, height)
    x1, y1, x2, y2 = box
    return x1 <= pixels or y1 <= pixels or x2 >= width - 1 - pixels or y2 >= height - 1 - pixels


@dataclass(frozen=True)
class TrackEnds:
    """Where and when one track starts and ends, and whether that happens mid-frame."""

    tracker_id: int
    first_frame: int
    last_frame: int
    frames: int
    mid_start: bool
    mid_end: bool


def track_ends(table: TrackTable, width: int, height: int, *, first_frame: int = 0,
               last_frame: int | None = None, margin: float = 0.03,
               entry_zones: Sequence[np.ndarray] = (), anchor: str = "center",
               grace_frames: int = 3) -> list[TrackEnds]:
    """Start and end of every track. A start is *mid-frame* when it happens after the first
    ``grace_frames`` of the video, away from the border and outside every entry zone (an area
    where objects legitimately appear, such as the far end of a road). An end is mid-frame
    under the same rules, before the last ``grace_frames``."""
    tracks = table.tracks()
    if last_frame is None:
        last_frame = int(max((rows[-1, 0] for rows in tracks.values()), default=first_frame))
    result = []
    for tracker_id, rows in tracks.items():
        start, end = int(rows[0, 0]), int(rows[-1, 0])

        def inside(box: np.ndarray) -> bool:
            point = anchor_points(box, anchor)[0]
            return (touches_border(box, width, height, margin)
                    or in_polygon(point, entry_zones) >= 0)

        result.append(TrackEnds(
            tracker_id=tracker_id, first_frame=start, last_frame=end, frames=len(rows),
            mid_start=start >= first_frame + grace_frames and not inside(rows[0, 1:5]),
            mid_end=end <= last_frame - grace_frames and not inside(rows[-1, 1:5]),
        ))
    return result


@dataclass(frozen=True)
class Break:
    """A track that ended mid-frame and a new id that starts where it would be."""

    old_id: int
    new_id: int
    gap_frames: int
    distance: float
    """Distance from the old track's extrapolated position, in old-box diagonals."""
    frame_index: int
    """First frame of the new id."""


def probable_breaks(table: TrackTable, ends: Sequence[TrackEnds], *, max_gap_frames: int,
                    max_distance: float = 1.0, velocity_frames: int = 5) -> list[Break]:
    """Pair each mid-frame start with a mid-frame end that it plausibly continues.

    The old track's centre is extrapolated over the gap with its velocity over its last
    ``velocity_frames`` observations; a new id starting within ``max_distance`` box diagonals
    of that point, 1 to ``max_gap_frames`` frames later, is a probable break (an id switch or
    a lost and re-found object). Each old track continues at most one new id; closest first.
    """
    by_id = {end.tracker_id: end for end in ends}
    starts = [end for end in ends if end.mid_start]
    finished = [end for end in ends if end.mid_end]
    candidates = []
    for new in starts:
        new_rows = table.track(new.tracker_id)
        new_centre = anchor_points(new_rows[:1, 1:5])[0]
        for old in finished:
            gap = new.first_frame - old.last_frame
            if old.tracker_id == new.tracker_id or not 1 <= gap <= max_gap_frames:
                continue
            rows = table.track(old.tracker_id)
            centres = anchor_points(rows[:, 1:5])
            tail = slice(max(0, len(rows) - velocity_frames), len(rows))
            span = rows[tail, 0][-1] - rows[tail, 0][0]
            velocity = ((centres[tail][-1] - centres[tail][0]) / span) if span > 0 \
                else np.zeros(2)
            predicted = centres[-1] + velocity * gap
            x1, y1, x2, y2 = rows[-1, 1:5]
            diagonal = max(1.0, math.hypot(x2 - x1, y2 - y1))
            distance = float(np.linalg.norm(new_centre - predicted)) / diagonal
            if distance <= max_distance:
                candidates.append((distance, gap, old.tracker_id, new.tracker_id))
    used_old: set[int] = set()
    used_new: set[int] = set()
    result = []
    for distance, gap, old_id, new_id in sorted(candidates):
        if old_id in used_old or new_id in used_new:
            continue
        used_old.add(old_id)
        used_new.add(new_id)
        result.append(Break(old_id, new_id, int(gap), round(distance, 3),
                            by_id[new_id].first_frame))
    return sorted(result, key=lambda item: item.frame_index)


# -- turning movements (copied from projects/turning-counts/logic.py) -------------------------

COMPLETE = "complete"
IN_PROGRESS = "in_progress"
NEVER_LEFT = "never_left"
NEVER_ENTERED = "never_entered"
INSIDE_ONLY = "inside_only"


def seconds_to_frames(seconds: float, fps: float) -> int:
    """A duration as a whole number of frames (rounded, never negative)."""
    return max(0, round(seconds * fps))


class Gates:
    """Named polygons (pixels) and which one a point is in (first gate wins)."""

    def __init__(self, names: Sequence[str], polygons: Sequence[np.ndarray]) -> None:
        if len(names) != len(polygons):
            raise ValueError(f"{len(names)} names but {len(polygons)} polygons")
        if len(set(names)) != len(names):
            raise ValueError(f"gate names must be unique, got {list(names)}")
        if len(names) < 2:
            raise ValueError("a junction needs at least two gates")
        self.names = list(names)
        self.polygons = [np.asarray(p, dtype=np.float32).reshape(-1, 2) for p in polygons]

    def __len__(self) -> int:
        return len(self.names)

    def index_of(self, points: np.ndarray | Sequence[Sequence[float]]) -> np.ndarray:
        """Gate index of each ``(x, y)`` point, ``-1`` if it is in none (first gate wins)."""
        points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
        result = np.full(len(points), -1, dtype=int)
        for gate in reversed(range(len(self.polygons))):
            polygon = self.polygons[gate]
            for row, (x, y) in enumerate(points):
                if cv2.pointPolygonTest(polygon, (float(x), float(y)), False) >= 0:
                    result[row] = gate
        return result


@dataclass(frozen=True)
class Sample:
    """One observation of one vehicle."""

    frame: int
    x: float
    y: float
    gate: int


@dataclass(frozen=True)
class Visit:
    """A stay in one gate: first and last frame inside, and how many samples were inside."""

    gate: int
    first_frame: int
    last_frame: int
    samples: int


def build_route(samples: Sequence[Sample], *, min_frames: int = 3, merge_frames: int = 30,
                uturn_distance: float = 100.0) -> list[Visit]:
    """The gate visits of one vehicle, in time order. Runs shorter than ``min_frames`` samples
    are dropped; two visits of the same gate merge when the vehicle was out at most
    ``merge_frames`` or never got ``uturn_distance`` pixels away (turning-counts' rules)."""
    runs: list[tuple[int, int, int]] = []  # (gate, first sample index, last sample index)
    for index, sample in enumerate(samples):
        if sample.gate < 0:
            continue
        if runs and runs[-1][0] == sample.gate and runs[-1][2] == index - 1:
            runs[-1] = (sample.gate, runs[-1][1], index)
        else:
            runs.append((sample.gate, index, index))
    runs = [run for run in runs if run[2] - run[1] + 1 >= min_frames]

    route: list[Visit] = []
    last_index = -1
    for gate, first, last in runs:
        if route and route[-1].gate == gate:
            previous = route[-1]
            gap = samples[first].frame - previous.last_frame
            leave = samples[last_index]
            excursion = max((np.hypot(s.x - leave.x, s.y - leave.y)
                             for s in samples[last_index + 1:first]), default=0.0)
            if gap <= merge_frames or excursion < uturn_distance:
                route[-1] = Visit(gate, previous.first_frame, samples[last].frame,
                                  previous.samples + last - first + 1)
                last_index = last
                continue
        route.append(Visit(gate, samples[first].frame, samples[last].frame, last - first + 1))
        last_index = last
    return route


@dataclass(frozen=True)
class Movement:
    """What one vehicle did, as far as the video shows."""

    status: str
    origin: int | None = None
    destination: int | None = None
    entry_frame: int | None = None
    exit_frame: int | None = None

    @property
    def complete(self) -> bool:
        return self.status == COMPLETE


def classify(route: Sequence[Visit], first_frame: int, last_frame: int,
             in_progress: bool = False) -> Movement:
    """The movement of a vehicle seen from ``first_frame`` to ``last_frame`` with this route
    (turning-counts' rules: two or more visits = complete; one visit is an entry when it is
    closer to the start of the track than to its end)."""
    if len(route) >= 2:
        origin, destination = route[0], route[-1]
        return Movement(COMPLETE, origin.gate, destination.gate, origin.last_frame,
                        destination.first_frame)
    if not route:
        return Movement(IN_PROGRESS if in_progress else INSIDE_ONLY)
    visit = route[0]
    if visit.first_frame - first_frame <= last_frame - visit.last_frame:
        return Movement(IN_PROGRESS if in_progress else NEVER_LEFT, origin=visit.gate,
                        entry_frame=visit.last_frame)
    if in_progress:
        return Movement(IN_PROGRESS, destination=visit.gate, exit_frame=visit.first_frame)
    return Movement(NEVER_ENTERED, destination=visit.gate, exit_frame=visit.first_frame)


@dataclass
class Vehicle:
    """Everything known about one vehicle: one tracker id, or several linked ones."""

    vehicle_id: int
    tracker_ids: list[int]
    samples: list[Sample] = field(default_factory=list)
    classes: Counter[int] = field(default_factory=Counter)
    last_class: int = -1
    route: list[Visit] = field(default_factory=list)

    @property
    def first_frame(self) -> int:
        return self.samples[0].frame

    @property
    def last_frame(self) -> int:
        return self.samples[-1].frame

    def predicted(self, frame: int, history: int = 5) -> np.ndarray:
        """Where the vehicle would be at ``frame`` if it kept its recent velocity."""
        recent = self.samples[-history:]
        last = np.array([recent[-1].x, recent[-1].y])
        span = recent[-1].frame - recent[0].frame
        if span <= 0:
            return last
        velocity = (last - np.array([recent[0].x, recent[0].y])) / span
        return last + velocity * (frame - recent[-1].frame)


class TurningCounter:
    """Follows tracked vehicles through named gates (turning-counts' ``TurningCounter``):
    visits, routes, and the linking of a vehicle lost inside the junction to a new id."""

    def __init__(self, gates: Gates, fps: float, *, min_frames: int = 3,
                 merge_seconds: float = 1.0, uturn_distance: float = 100.0,
                 link_seconds: float = 1.0, link_distance: float = 80.0,
                 min_track_frames: int = 10) -> None:
        if fps <= 0:
            raise ValueError("fps must be positive")
        self.gates = gates
        self.fps = float(fps)
        self.min_frames = int(min_frames)
        self.merge_frames = seconds_to_frames(merge_seconds, fps)
        self.uturn_distance = float(uturn_distance)
        self.link_frames = seconds_to_frames(link_seconds, fps)
        self.link_distance = float(link_distance)
        self.min_track_frames = int(min_track_frames)
        self.vehicles: dict[int, Vehicle] = {}
        self._by_tracker: dict[int, Vehicle] = {}
        self.links: list[tuple[int, int]] = []

    def update(self, frame: int, tracker_ids: Sequence[int], class_ids: Sequence[int],
               points: np.ndarray | Sequence[Sequence[float]]) -> None:
        """Record one frame: the anchor point of every tracked vehicle, in pixels."""
        points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
        gate_of = self.gates.index_of(points)
        seen_now = {int(t) for t in tracker_ids}
        for row, tracker_id in enumerate(tracker_ids):
            tracker_id = int(tracker_id)
            vehicle = self._by_tracker.get(tracker_id)
            if vehicle is None:
                vehicle = self._link(frame, points[row], int(gate_of[row]), seen_now)
                if vehicle is None:
                    vehicle = Vehicle(tracker_id, [tracker_id])
                    self.vehicles[tracker_id] = vehicle
                else:
                    vehicle.tracker_ids.append(tracker_id)
                    self.links.append((vehicle.vehicle_id, tracker_id))
                self._by_tracker[tracker_id] = vehicle
            if vehicle.samples and vehicle.last_frame >= frame:
                continue  # two linked ids on one frame: keep the first
            class_id = int(class_ids[row])
            vehicle.classes[class_id] += 1
            vehicle.last_class = class_id
            vehicle.samples.append(Sample(int(frame), float(points[row, 0]),
                                          float(points[row, 1]), int(gate_of[row])))
            vehicle.route = build_route(vehicle.samples, min_frames=self.min_frames,
                                        merge_frames=self.merge_frames,
                                        uturn_distance=self.uturn_distance)

    def _link(self, frame: int, point: np.ndarray, gate: int, seen_now: set[int]
              ) -> Vehicle | None:
        if self.link_frames <= 0 or gate >= 0:
            return None
        best, best_distance = None, self.link_distance
        for vehicle in self.vehicles.values():
            gap = frame - vehicle.last_frame
            if not 0 < gap <= self.link_frames:
                continue
            if any(t in seen_now for t in vehicle.tracker_ids):
                continue
            if len(vehicle.route) != 1 or vehicle.samples[-1].gate >= 0:
                continue
            if classify(vehicle.route, vehicle.first_frame, vehicle.last_frame).origin is None:
                continue
            distance = float(np.hypot(*(vehicle.predicted(frame) - point)))
            if distance <= best_distance:
                best, best_distance = vehicle, distance
        return best

    def vehicle_of(self, tracker_id: int) -> Vehicle | None:
        return self._by_tracker.get(int(tracker_id))

    def results(self, end_frame: int | None = None, end_tolerance: int = 0
                ) -> list[tuple[Vehicle, Movement]]:
        """``(vehicle, movement)`` for every vehicle seen on at least ``min_track_frames``
        frames, in order of first appearance. With ``end_frame`` (the last frame of the
        video), a vehicle seen within ``end_tolerance`` frames of it is still in view."""
        vehicles = sorted((v for v in self.vehicles.values()
                           if len(v.samples) >= self.min_track_frames),
                          key=lambda v: (v.first_frame, v.vehicle_id))
        result = []
        for vehicle in vehicles:
            in_progress = end_frame is not None and \
                vehicle.last_frame >= end_frame - end_tolerance
            result.append((vehicle, classify(vehicle.route, vehicle.first_frame,
                                             vehicle.last_frame, in_progress)))
        return result


# -- what is counted -----------------------------------------------------------------------


class CountKeeper:
    """The count one model produces, updated frame by frame.

    ``kind`` is ``line`` (crossings, once per id, ``core.counting.LineCounter``, exactly as
    vehicle-counting, footfall-heatmap, livestock-counting and conveyor-counting count) or
    ``turning`` (complete gate-to-gate movements with turning-counts' id linking). Every
    counting event has a ``direction``: ``in`` / ``out`` for a line, ``origin->destination``
    (gate names) for a movement. It keeps the track table the other measures come from.
    """

    def __init__(self, kind: str, *, line: tuple[tuple[int, int], tuple[int, int]] | None = None,
                 line_anchor: str = "center", line_min_frames: int = 1,
                 turning: TurningCounter | None = None, gate_anchor: str = "bottom_center",
                 end_tolerance: int = 0) -> None:
        if kind not in ("line", "turning"):
            raise ValueError(f"count kind must be line or turning, got {kind!r}")
        if kind == "line" and line is None:
            raise ValueError("a line count needs a line")
        if kind == "turning" and turning is None:
            raise ValueError("a turning count needs a TurningCounter")
        self.kind = kind
        self.counter = (LineCounter(line[0], line[1], anchor=line_anchor,
                                    min_frames=line_min_frames) if kind == "line" else None)
        self.turning = turning
        self.gate_anchor = gate_anchor
        self.end_tolerance = end_tolerance
        self.table = TrackTable()
        self.last_frame = -1

    def update(self, tracked: sv.Detections, frame_index: int) -> None:
        self.table.add_detections(frame_index, tracked)
        self.last_frame = frame_index
        if self.counter is not None:
            self.counter.update(tracked, frame_index=frame_index)
            return
        if len(tracked):
            points = anchor_points(tracked.xyxy, self.gate_anchor)
            self.turning.update(frame_index, tracked.tracker_id, tracked.class_id, points)
        else:
            self.turning.update(frame_index, [], [], np.zeros((0, 2)))

    def _movements(self, final: bool) -> list[tuple[Vehicle, Movement]]:
        if final:
            return self.turning.results(self.last_frame, self.end_tolerance)
        return self.turning.results()

    def events(self, final: bool = True) -> list[dict]:
        """What was counted, in time order: ``tracker_id``, ``frame_index``, ``direction``.
        A movement's frame is when the vehicle reached its destination gate; its id is the
        vehicle's first tracker id (``tracker_ids`` lists the linked ones)."""
        if self.counter is not None:
            return [{"tracker_id": e.tracker_id, "frame_index": e.frame_index,
                     "direction": e.direction} for e in self.counter.events]
        names = self.turning.gates.names
        events = [{"tracker_id": vehicle.vehicle_id, "frame_index": movement.exit_frame,
                   "direction": f"{names[movement.origin]}->{names[movement.destination]}",
                   "tracker_ids": list(vehicle.tracker_ids)}
                  for vehicle, movement in self._movements(final) if movement.complete]
        return sorted(events, key=lambda e: (e["frame_index"], e["tracker_id"]))

    @property
    def total(self) -> int:
        if self.counter is not None:
            return self.counter.total
        return len(self.events(final=False))

    def directions(self, final: bool = True) -> dict[str, int]:
        """Count per direction (``in`` / ``out``, or per movement)."""
        if self.counter is not None:
            return {"in": self.counter.in_count, "out": self.counter.out_count}
        return dict(Counter(event["direction"] for event in self.events(final)))

    def counted_ids(self) -> set[int]:
        """Tracker ids that have been counted so far (for drawing)."""
        if self.counter is not None:
            return {event.tracker_id for event in self.counter.events}
        return {tid for event in self.events(final=False) for tid in event["tracker_ids"]}


# -- detections ----------------------------------------------------------------------------


class DetectionStats:
    """Detections per frame and their confidence scores, accumulated over a run."""

    def __init__(self) -> None:
        self.per_frame: list[int] = []
        self._scores: list[np.ndarray] = []

    def add(self, confidence: np.ndarray | None) -> None:
        scores = np.zeros(0) if confidence is None else np.asarray(confidence, dtype=float)
        self.per_frame.append(int(len(scores)))
        self._scores.append(scores)

    @property
    def scores(self) -> np.ndarray:
        return np.concatenate(self._scores) if self._scores else np.zeros(0)

    def summary(self, high: float | None = None, bins: Sequence[float] = (
            0.0, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0001)) -> dict:
        """Mean / max detections per frame, frames with none, score quantiles, the share of
        scores below ``high`` (the tracker's high threshold: such detections cannot start a
        track and only extend one), and a histogram over ``bins``."""
        per_frame = np.asarray(self.per_frame, dtype=float)
        scores = self.scores
        histogram = np.histogram(scores, bins=np.asarray(bins, dtype=float))[0] \
            if len(scores) else np.zeros(len(bins) - 1, dtype=int)
        labels = [f"{low:.1f}-{min(high_, 1.0):.1f}" for low, high_ in zip(bins[:-1], bins[1:],
                                                                          strict=True)]
        quantiles = np.percentile(scores, [10, 50, 90]) if len(scores) else [None] * 3
        return {
            "frames": int(len(per_frame)),
            "detections": int(per_frame.sum()) if len(per_frame) else 0,
            "per_frame_mean": round(float(per_frame.mean()), 2) if len(per_frame) else None,
            "per_frame_max": int(per_frame.max()) if len(per_frame) else None,
            "frames_without": int((per_frame == 0).sum()),
            "score_p10": None if quantiles[0] is None else round(float(quantiles[0]), 3),
            "score_median": None if quantiles[1] is None else round(float(quantiles[1]), 3),
            "score_p90": None if quantiles[2] is None else round(float(quantiles[2]), 3),
            "below_high_share": (round(float((scores < high).mean()), 3)
                                 if high is not None and len(scores) else None),
            "histogram": dict(zip(labels, (int(n) for n in histogram), strict=True)),
        }


# -- event by event ------------------------------------------------------------------------


def match_events(reference: Sequence[int], other: Sequence[int], tolerance: int
                 ) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    """Match two lists of event frames within ``tolerance`` frames, nearest first
    (``projects/tracker-comparison/logic.py``).

    Returns the matched pairs ``(reference frame, other frame)``, the reference frames with no
    partner (the other model lost them) and the other frames with no partner (added)."""
    pairs = sorted((abs(a - b), i, j) for i, a in enumerate(reference)
                   for j, b in enumerate(other) if abs(a - b) <= tolerance)
    used_a: set[int] = set()
    used_b: set[int] = set()
    matched = []
    for _, i, j in pairs:
        if i in used_a or j in used_b:
            continue
        used_a.add(i)
        used_b.add(j)
        matched.append((int(reference[i]), int(other[j])))
    missing = [int(frame) for i, frame in enumerate(reference) if i not in used_a]
    extra = [int(frame) for j, frame in enumerate(other) if j not in used_b]
    return sorted(matched), missing, extra


def compare_events(reference: Sequence[Mapping], other: Sequence[Mapping], tolerance: int,
                   fps: float) -> dict[str, list[dict]]:
    """A model's counting events against the reference model's, direction by direction.

    Events are dicts with ``tracker_id``, ``frame_index`` and ``direction``; two events match
    when they have the same direction and lie within ``tolerance`` frames. Returns
    ``matched`` (pairs: reference id and frame, this model's id and frame, the shift),
    ``added`` (this model's events with no partner) and ``lost`` (the reference's)."""
    result: dict[str, list[dict]] = {"matched": [], "added": [], "lost": []}
    directions = list(dict.fromkeys([e["direction"] for e in reference]
                                    + [e["direction"] for e in other]))

    def describe(event: Mapping) -> dict:
        return {"tracker_id": int(event["tracker_id"]), "frame_index": int(event["frame_index"]),
                "time_s": round(event["frame_index"] / fps, 2), "direction": event["direction"]}

    for direction in directions:
        ref = [e for e in reference if e["direction"] == direction]
        mine = [e for e in other if e["direction"] == direction]
        pairs, lost, added = match_events([e["frame_index"] for e in ref],
                                          [e["frame_index"] for e in mine], tolerance)
        ref_by_frame = _by_frame(ref)
        mine_by_frame = _by_frame(mine)
        for a, b in pairs:
            first, second = ref_by_frame[a].pop(0), mine_by_frame[b].pop(0)
            result["matched"].append({
                "direction": direction, "reference_id": int(first["tracker_id"]),
                "reference_frame": a, "tracker_id": int(second["tracker_id"]),
                "frame_index": b, "shift_frames": b - a})
        result["lost"] += [describe(ref_by_frame[frame].pop(0)) for frame in lost]
        result["added"] += [describe(mine_by_frame[frame].pop(0)) for frame in added]
    for key in result:
        result[key].sort(key=lambda e: (e.get("frame_index", e.get("reference_frame")),
                                        e["direction"]))
    return result


def _by_frame(events: Sequence[Mapping]) -> dict[int, list[Mapping]]:
    grouped: dict[int, list[Mapping]] = {}
    for event in events:
        grouped.setdefault(int(event["frame_index"]), []).append(event)
    return grouped


# -- cost ----------------------------------------------------------------------------------


def timing_stats(milliseconds: Sequence[float]) -> dict[str, float | None]:
    """Mean, median and 95th percentile of per-frame times."""
    if len(milliseconds) == 0:
        return {"mean_ms": None, "median_ms": None, "p95_ms": None}
    values = np.asarray(milliseconds, dtype=float)
    return {"mean_ms": round(float(values.mean()), 2),
            "median_ms": round(float(np.median(values)), 2),
            "p95_ms": round(float(np.percentile(values, 95)), 2)}


def paired_ratio(times: Sequence[float], reference: Sequence[float]) -> float | None:
    """How many times slower ``times`` is than ``reference``, frame by frame: the median of
    the per-frame ratios. Both lists hold one time per frame, measured on the same frames in
    the same run, so a load that slows the machine for a while slows both alike."""
    if len(times) != len(reference):
        raise ValueError(f"{len(times)} times against {len(reference)} reference times")
    a, b = np.asarray(times, dtype=float), np.asarray(reference, dtype=float)
    keep = b > 0
    if not keep.any():
        return None
    return round(float(np.median(a[keep] / b[keep])), 2)


# -- truth and tables ----------------------------------------------------------------------


def truth_error(count: int, truth: Sequence[int] | None) -> int | None:
    """0 when ``count`` lies in the by-eye range ``(low, high)``, else the signed distance to
    the nearest end of it (negative: too few). ``None`` without a truth."""
    if truth is None:
        return None
    low, high = truth
    if low > high:
        raise ValueError(f"truth range must be (low, high), got {tuple(truth)}")
    if count < low:
        return count - low
    if count > high:
        return count - high
    return 0


def format_truth(truth: Sequence[int] | None) -> str:
    if truth is None:
        return "-"
    low, high = truth
    return str(low) if low == high else f"{low}-{high}"


def rank_rows(rows: list[dict], error_key: str = "error", cost_key: str = "ms_model"
              ) -> list[dict]:
    """Add a ``rank`` (1 = best) to every row: smallest absolute count error first (rows
    without a truth last), then the cheaper model. Equal rows share a rank. Returns the rows
    in their original order."""
    def key(row: dict) -> tuple:
        error = row.get(error_key)
        cost = row.get(cost_key)
        return (error is None or error == "", abs(error) if error not in (None, "") else 0,
                cost if cost not in (None, "") else math.inf)

    order = sorted(range(len(rows)), key=lambda index: key(rows[index]))
    ranks: dict[int, int] = {}
    previous = None
    for position, index in enumerate(order, start=1):
        current = key(rows[index])
        ranks[index] = position if current != previous else ranks[order[position - 2]]
        previous = current
    return [{**row, "rank": ranks[index]} for index, row in enumerate(rows)]


def comparison_rows(results: Sequence[Mapping], truth: Mapping | None = None,
                    kind: str = "line") -> list[dict]:
    """One table row per model, ranked.

    Each result holds ``label``, ``weights_mb``, ``count``, ``directions`` (dict),
    ``vs_reference`` (the :func:`compare_events` dict, or ``None`` for the reference itself),
    ``detections`` (:meth:`DetectionStats.summary`), ``ids``, ``short_ids``, ``breaks`` and
    ``timing`` (``model`` and ``ratio``). ``truth`` holds ``count`` (low, high) and optionally
    ``directions``. A line count has ``in`` / ``out`` columns; a turning count one column per
    movement (those of the truth first, then any other one a model counted)."""
    if kind == "line":
        columns = ["in", "out"]
    else:
        columns = list(dict.fromkeys([*((truth or {}).get("directions") or {}),
                                      *(key for r in results for key in sorted(r["directions"]))]))
    rows = []
    for result in results:
        directions = result["directions"]
        vs = result.get("vs_reference")
        detections = result["detections"]
        timing = result["timing"]
        row: dict = {"model": result["label"], "weights_mb": result["weights_mb"],
                     "count": result["count"]}
        for column in columns:
            row[column] = directions.get(column, 0)
        row["by_eye"] = format_truth(truth["count"]) if truth else "-"
        row["error"] = truth_error(result["count"], truth["count"]) if truth else None
        row["added"] = "" if vs is None else len(vs["added"])
        row["lost"] = "" if vs is None else len(vs["lost"])
        row["det_per_frame"] = detections["per_frame_mean"]
        row["score_median"] = detections["score_median"]
        row["ids"] = result["ids"]
        row["short_ids"] = result["short_ids"]
        row["breaks"] = result["breaks"]
        row["ms_model"] = timing["model"]["median_ms"]
        row["ms_model_p95"] = timing["model"]["p95_ms"]
        row["x_reference"] = timing["ratio"]
        rows.append(row)
    ranked = rank_rows(rows)
    return [{key: ("" if value is None else value) for key, value in row.items()}
            for row in ranked]


def benchmark_rows(results: Mapping[str, Sequence[Mapping]], clips: Sequence[str]
                   ) -> list[dict]:
    """The model x clip table: one row per model, its count and error on every clip, the
    summed absolute error over the clips that have a truth, events added / lost against the
    reference, the median per-frame time ratio to the reference over the clips, and a rank.

    ``results`` maps a clip name to that clip's :func:`comparison_rows`."""
    models: list[str] = []
    for clip in clips:
        for row in results.get(clip, []):
            if row["model"] not in models:
                models.append(row["model"])
    rows = []
    for model in models:
        row: dict = {"model": model}
        total_error, scored, added, lost, ratios, ms = 0, False, 0, 0, [], []
        for clip in clips:
            match = next((r for r in results.get(clip, []) if r["model"] == model), None)
            row[clip] = "" if match is None else match["count"]
            error = None if match is None else match["error"]
            row[f"{clip}_error"] = "" if error in (None, "") else error
            if match is None:
                continue
            if error not in (None, ""):
                total_error += abs(error)
                scored = True
            added += match["added"] or 0
            lost += match["lost"] or 0
            if match["x_reference"] not in (None, ""):
                ratios.append(float(match["x_reference"]))
            if match["ms_model"] not in (None, ""):
                ms.append(float(match["ms_model"]))
        row["abs_error"] = total_error if scored else None
        row["added"] = added
        row["lost"] = lost
        row["x_reference"] = round(float(np.median(ratios)), 2) if ratios else None
        row["ms_model"] = round(float(np.mean(ms)), 2) if ms else None
        rows.append(row)
    ranked = rank_rows(rows, error_key="abs_error")
    return [{key: ("" if value is None else value) for key, value in row.items()}
            for row in ranked]
