"""Turning movements at a junction - copied unchanged from ``projects/turning-counts/logic.py``
(this repository), so that "counted" on the junction clip means exactly what it means there:
a complete origin -> destination movement. Projects do not import each other's folders, so the
file is copied; keep it in step with the original. Its own docstring follows.

Turning movements at a junction - the model-free part that decides the numbers.

Vocabulary:

* **gate** - a named polygon drawn across one arm of the junction, where vehicles come in and
  go out. A vehicle is in a gate when its anchor point (a point of its box) is inside the
  polygon. Gates should not overlap; where they do, the first one in the config wins.
* **sample** - one observation of one vehicle: frame index, anchor position and the gate it is
  in (``-1`` for none: inside the junction, or anywhere else in the picture).
* **visit** - a run of samples in the same gate. A run shorter than ``min_frames`` samples is
  noise (a box grazing a gate corner) and is ignored. Two visits of the same gate are one visit
  when the vehicle was out of the gate only briefly (at most ``merge_frames``) **or** never got
  further than ``uturn_distance`` pixels from where it left the gate: a box wobbling on the
  gate edge, or a car waiting at the give-way line, is not a U-turn.
* **route** - the visits of a vehicle in time order. The first gate is its **origin**, the last
  its **destination**; a route with two or more visits is a completed **movement**. The same
  gate at both ends (after the merging above) is a **U-turn**.
* **entry time** - when the vehicle left its origin gate (it entered the junction); **exit
  time** - when it reached its destination gate. ``seconds inside`` is the difference.
* **incomplete** vehicles have fewer than two visits. Why, in this order of precedence:
  ``in_progress`` (still in view at the end of the video), ``never_left`` (came in through a
  gate, then was lost), ``never_entered`` (first seen inside the junction, left through a
  gate), ``inside_only`` (never in any gate).
* **linking** - a small detector loses a vehicle behind a pole or another vehicle, and the
  tracker then gives it a new id. When a new id appears *inside* the junction (not in a gate)
  close to where a vehicle that came in but has not left yet was lost a moment ago, both ids
  are the same vehicle and its route continues. Vehicles come in through gates, so a new id in
  a gate is always a new vehicle.

Everything here is plain numpy/OpenCV and is unit-tested without a model
(``tests/test_turning_counts.py``, on the original).
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field

import cv2
import numpy as np

COMPLETE = "complete"
IN_PROGRESS = "in_progress"
NEVER_LEFT = "never_left"
NEVER_ENTERED = "never_entered"
INSIDE_ONLY = "inside_only"
INCOMPLETE_REASONS = (NEVER_LEFT, NEVER_ENTERED, INSIDE_ONLY, IN_PROGRESS)
"""Why a vehicle has no movement; see the module docstring."""
REASON_TEXT = {
    NEVER_LEFT: "entered but never seen leaving",
    NEVER_ENTERED: "seen leaving but never entering",
    INSIDE_ONLY: "seen only inside the junction",
    IN_PROGRESS: "still in view at the end of the video",
}


def seconds_to_frames(seconds: float, fps: float) -> int:
    """A duration as a whole number of frames (rounded, never negative)."""
    return max(0, round(seconds * fps))


class Gates:
    """Named polygons (pixels) and which one a point is in."""

    def __init__(self, names: Sequence[str], polygons: Sequence[np.ndarray]) -> None:
        if len(names) != len(polygons):
            raise ValueError(f"{len(names)} names but {len(polygons)} polygons")
        if len(set(names)) != len(names):
            raise ValueError(f"gate names must be unique, got {list(names)}")
        if len(names) < 2:
            raise ValueError("a junction needs at least two gates")
        self.names = list(names)
        self.polygons = [np.asarray(p, dtype=np.float32).reshape(-1, 2) for p in polygons]
        for name, polygon in zip(self.names, self.polygons, strict=True):
            if len(polygon) < 3:
                raise ValueError(f"gate {name!r} needs at least 3 points")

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
    """Gate index, or -1 when the anchor is in no gate."""


@dataclass(frozen=True)
class Visit:
    """A stay in one gate: the first and last frame the anchor was inside, and how many
    samples were inside (fewer than ``last - first + 1`` when visits were merged)."""

    gate: int
    first_frame: int
    last_frame: int
    samples: int


def build_route(samples: Sequence[Sample], *, min_frames: int = 3, merge_frames: int = 30,
                uturn_distance: float = 100.0) -> list[Visit]:
    """The gate visits of one vehicle, in time order (see the module docstring).

    Args:
        samples: The vehicle's observations, in time order.
        min_frames: Shortest run of samples in a gate that counts as a visit.
        merge_frames: A gate re-entered at most this many frames after leaving it continues
            the same visit (a wobble on the edge).
        uturn_distance: A gate re-entered after a longer absence still continues the same
            visit unless the vehicle got at least this far (pixels) from the point where it
            left the gate - otherwise it was waiting or jittering, not turning round.
    """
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
    last_index = -1  # sample index where the current last visit ends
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
    """:data:`COMPLETE` or one of :data:`INCOMPLETE_REASONS`."""
    origin: int | None = None
    destination: int | None = None
    entry_frame: int | None = None
    """Last frame in the origin gate (the vehicle then enters the junction)."""
    exit_frame: int | None = None
    """First frame in the destination gate."""
    via: tuple[int, ...] = ()
    """Gates visited between origin and destination (usually none)."""

    @property
    def complete(self) -> bool:
        return self.status == COMPLETE

    @property
    def u_turn(self) -> bool:
        return self.complete and self.origin == self.destination


def classify(route: Sequence[Visit], first_frame: int, last_frame: int,
             in_progress: bool = False) -> Movement:
    """The movement of a vehicle seen from ``first_frame`` to ``last_frame`` with this route.

    ``in_progress`` means the vehicle is still in view at the end of the video: without a
    destination it is then :data:`IN_PROGRESS`, whatever else is known.

    A single visit is an entry when it is closer in time to the start of the track than to its
    end (the vehicle appeared in the gate and drove into the junction), otherwise an exit.
    """
    if len(route) >= 2:
        origin, destination = route[0], route[-1]
        return Movement(COMPLETE, origin.gate, destination.gate, origin.last_frame,
                        destination.first_frame, tuple(v.gate for v in route[1:-1]))
    if not route:
        return Movement(IN_PROGRESS if in_progress else INSIDE_ONLY)
    visit = route[0]
    entry = visit.first_frame - first_frame <= last_frame - visit.last_frame
    if entry:
        return Movement(IN_PROGRESS if in_progress else NEVER_LEFT, origin=visit.gate,
                        entry_frame=visit.last_frame)
    if in_progress:  # seen leaving and still in view: it is in the exit gate right now
        return Movement(IN_PROGRESS, destination=visit.gate, exit_frame=visit.first_frame)
    return Movement(NEVER_ENTERED, destination=visit.gate, exit_frame=visit.first_frame)


@dataclass
class Vehicle:
    """Everything known about one vehicle: one tracker id, or several linked ones."""

    vehicle_id: int
    """The first tracker id of the vehicle."""
    tracker_ids: list[int]
    samples: list[Sample] = field(default_factory=list)
    classes: Counter[int] = field(default_factory=Counter)
    """Frames seen as each class (the tracker's voted class, per frame)."""
    last_class: int = -1
    route: list[Visit] = field(default_factory=list)

    @property
    def first_frame(self) -> int:
        return self.samples[0].frame

    @property
    def last_frame(self) -> int:
        return self.samples[-1].frame

    @property
    def class_id(self) -> int:
        """The class seen most often (ties: the most recent)."""
        return max(self.classes, key=lambda c: (self.classes[c], self.last_class == c))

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
    """Follows tracked vehicles through named gates and builds the origin-destination matrix.

    Args:
        gates: The junction's gates, in pixels.
        fps: Frame rate (times are ``frame / fps``).
        min_frames: Samples in a gate for a visit to count.
        merge_seconds: A gate re-entered within this long continues the same visit.
        uturn_distance: Pixels a vehicle must get away from a gate before coming back to it
            counts as a U-turn.
        link_seconds: How long after losing a vehicle inside the junction a new id may
            continue it (0 disables linking).
        link_distance: How far (pixels) from the vehicle's predicted position the new id may
            appear.
        min_track_frames: Vehicles seen on fewer frames are noise: not reported.
    """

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
        """``(vehicle_id, new tracker id)`` for every linked fragment."""
        self.last_frame = -1

    def update(self, frame: int, tracker_ids: Sequence[int], class_ids: Sequence[int],
               points: np.ndarray | Sequence[Sequence[float]]) -> list[Vehicle]:
        """Record one frame: the anchor point of every tracked vehicle, in pixels.

        Returns the vehicle of each tracker id, in the same order.
        """
        points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
        gate_of = self.gates.index_of(points)
        self.last_frame = max(self.last_frame, int(frame))
        seen_now = {int(t) for t in tracker_ids}
        result = []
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
                result.append(vehicle)  # two linked ids on one frame: keep the first
                continue
            class_id = int(class_ids[row])
            vehicle.classes[class_id] += 1
            vehicle.last_class = class_id
            vehicle.samples.append(Sample(int(frame), float(points[row, 0]),
                                          float(points[row, 1]), int(gate_of[row])))
            vehicle.route = build_route(vehicle.samples, min_frames=self.min_frames,
                                        merge_frames=self.merge_frames,
                                        uturn_distance=self.uturn_distance)
            result.append(vehicle)
        return result

    def _link(self, frame: int, point: np.ndarray, gate: int, seen_now: set[int]
              ) -> Vehicle | None:
        """The vehicle a new tracker id continues, if any (see the module docstring)."""
        if self.link_frames <= 0 or gate >= 0:
            return None
        best, best_distance = None, self.link_distance
        for vehicle in self.vehicles.values():
            gap = frame - vehicle.last_frame
            if not 0 < gap <= self.link_frames:
                continue
            if any(t in seen_now for t in vehicle.tracker_ids):
                continue  # still tracked under another id: not lost
            if len(vehicle.route) != 1 or vehicle.samples[-1].gate >= 0:
                continue  # not "came in, has not left": lost in a gate, or no entry seen
            if not self._entered(vehicle):
                continue
            distance = float(np.hypot(*(vehicle.predicted(frame) - point)))
            if distance <= best_distance:
                best, best_distance = vehicle, distance
        return best

    def _entered(self, vehicle: Vehicle) -> bool:
        movement = classify(vehicle.route, vehicle.first_frame, vehicle.last_frame)
        return movement.origin is not None

    # ------------------------------------------------------------------ results

    def movement(self, vehicle: Vehicle, end_frame: int | None = None,
                 end_tolerance: int = 0) -> Movement:
        """The vehicle's movement. With ``end_frame`` (the last frame of the video), a vehicle
        seen within ``end_tolerance`` frames of it counts as still in view."""
        in_progress = end_frame is not None and vehicle.last_frame >= end_frame - end_tolerance
        return classify(vehicle.route, vehicle.first_frame, vehicle.last_frame, in_progress)

    def reported(self) -> list[Vehicle]:
        """Vehicles long enough to report, in order of first appearance."""
        return sorted((v for v in self.vehicles.values()
                       if len(v.samples) >= self.min_track_frames),
                      key=lambda v: (v.first_frame, v.vehicle_id))

    def origin_of(self, tracker_id: int) -> int | None:
        """Origin gate of the vehicle a tracker id belongs to, once known (for colouring)."""
        vehicle = self._by_tracker.get(int(tracker_id))
        if vehicle is None:
            return None
        return classify(vehicle.route, vehicle.first_frame, vehicle.last_frame).origin

    def vehicle_of(self, tracker_id: int) -> Vehicle | None:
        return self._by_tracker.get(int(tracker_id))

    def results(self, end_frame: int | None = None, end_tolerance: int = 0
                ) -> list[tuple[Vehicle, Movement]]:
        return [(v, self.movement(v, end_frame, end_tolerance)) for v in self.reported()]


def od_matrix(movements: Sequence[Movement], gate_count: int) -> np.ndarray:
    """``(gates, gates)`` counts of completed movements: rows are origins, columns
    destinations (the diagonal holds U-turns)."""
    matrix = np.zeros((gate_count, gate_count), dtype=int)
    for movement in movements:
        if movement.complete:
            matrix[movement.origin, movement.destination] += 1
    return matrix


def arm_totals(matrix: np.ndarray) -> list[dict[str, int]]:
    """Per gate: vehicles in (row sums: it was their origin) and out (column sums)."""
    matrix = np.asarray(matrix)
    return [{"in": int(matrix[g].sum()), "out": int(matrix[:, g].sum())}
            for g in range(len(matrix))]


def incomplete_counts(movements: Sequence[Movement]) -> dict[str, int]:
    """How many movements are incomplete, by reason (every reason present, zeros included)."""
    counts = Counter(m.status for m in movements if not m.complete)
    return {reason: counts[reason] for reason in INCOMPLETE_REASONS}


def od_rows(matrix: np.ndarray, names: Sequence[str]) -> list[dict]:
    """One row per origin-destination pair (all pairs, zeros included), with the share of all
    completed movements in percent."""
    matrix = np.asarray(matrix)
    total = int(matrix.sum())
    rows = []
    for origin, origin_name in enumerate(names):
        for destination, destination_name in enumerate(names):
            count = int(matrix[origin, destination])
            rows.append({
                "origin": origin_name,
                "destination": destination_name,
                "movement": f"{origin_name} -> {destination_name}",
                "count": count,
                "share_pct": round(100.0 * count / total, 1) if total else 0.0,
            })
    return rows
