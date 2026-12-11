"""Flow, density, speed, headways and the traffic state - the model-free part that decides the
numbers.

Vocabulary:

* **road plane** - metric coordinates on the (assumed flat) road, from a calibration rectangle
  (see :class:`RoadPlane`): ``y`` runs along the road from the rectangle's near end to its far
  end, ``x`` across it. Carriageways and lanes are ranges of ``x``; the measuring line and the
  stretch are values of ``y``.
* **reference point** - the point of a vehicle that is mapped to the road: the lowest point of
  its mask, i.e. the end of the vehicle nearest the camera (the front of a vehicle coming
  towards the camera, the rear of one driving away). Its ``x`` is the mean column of the
  mask's bottom band (:func:`reference_points`), which sits near the middle of the vehicle's
  end; the box's bottom-centre is pulled sideways by the vehicle's visible flank.
* **crossing** - the moment a vehicle's reference point passes the measuring line in its
  carriageway's direction of travel, interpolated between the two frames around it.
* **headway** - the time between two consecutive crossings in the same lane (same reference
  point on both vehicles: front to front for oncoming traffic, rear to rear for receding).
* **flow** ``q`` - crossings per hour; **density** ``k`` - vehicles per km whose reference
  point lies in the stretch, averaged over the frames; **space-mean speed** ``v`` - the mean
  along-road speed of the vehicles in the stretch, over the same frames. ``q`` is measured at
  the line, ``k`` and ``v`` on the stretch, so ``q = k * v`` is a check, not an identity.

Everything here is plain numpy and is unit-tested without a model
(``tests/test_traffic_state.py``). ``RoadPlane`` and its helpers, ``fit_velocity`` and
``touches_border`` are copied from ``projects/speed-estimation/logic.py``.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

KMH_PER_MS = 3.6
STATES = ("free flow", "dense", "queueing")
"""Traffic states, from best to worst (see :func:`classify_state`)."""


# --------------------------------------------------------------------------- road plane
# Copied from projects/speed-estimation/logic.py (projects never import each other).


class RoadPlane:
    """Perspective mapping between image pixels and road-plane metres.

    Args:
        image_points: The four corners of a rectangle lying on the road, in pixels, in order
            around it: the two corners of one end, then the two corners of the other end.
        width_m: Real distance between points 1 and 2 (and between 3 and 4).
        length_m: Real distance between points 2 and 3 (and between 4 and 1).
    """

    def __init__(self, image_points: Sequence[Sequence[float]], width_m: float,
                 length_m: float) -> None:
        points = np.asarray(image_points, dtype=np.float64).reshape(-1, 2)
        if points.shape != (4, 2):
            raise ValueError(f"need exactly 4 image points, got {len(points)}")
        if width_m <= 0 or length_m <= 0:
            raise ValueError("the rectangle's width and length must be positive")
        if not is_convex_quadrilateral(points):
            raise ValueError("the 4 calibration points must form a convex quadrilateral, in "
                             "order around it (no crossing edges, no three points in a line)")
        self.image_points = points
        self.width_m = float(width_m)
        self.length_m = float(length_m)
        self.world_points = np.array(
            [[0.0, 0.0], [width_m, 0.0], [width_m, length_m], [0.0, length_m]]
        )
        self.matrix = perspective_transform(points, self.world_points)
        self.inverse = np.linalg.inv(self.matrix)

    def to_road(self, pixels: np.ndarray | Sequence[Sequence[float]]) -> np.ndarray:
        """Map ``(N, 2)`` image points to ``(N, 2)`` road-plane metres."""
        return _apply(self.matrix, pixels)

    def to_image(self, metres: np.ndarray | Sequence[Sequence[float]]) -> np.ndarray:
        """Map ``(N, 2)`` road-plane metres back to ``(N, 2)`` image pixels."""
        return _apply(self.inverse, metres)

    def visible(self, pixels: np.ndarray | Sequence[Sequence[float]]) -> np.ndarray:
        """Which image points lie below the horizon of the road plane."""
        points = np.asarray(pixels, dtype=np.float64).reshape(-1, 2)
        homogeneous = np.c_[points, np.ones(len(points))] @ self.matrix.T
        reference = np.c_[self.image_points, np.ones(4)] @ self.matrix.T
        return np.sign(homogeneous[:, 2]) == np.sign(reference[0, 2])


def perspective_transform(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """The 3x3 homography taking 4 ``source`` points exactly onto 4 ``target`` points."""
    rows, values = [], []
    for (x, y), (u, v) in zip(np.asarray(source, float), np.asarray(target, float), strict=True):
        rows.append([x, y, 1, 0, 0, 0, -u * x, -u * y])
        rows.append([0, 0, 0, x, y, 1, -v * x, -v * y])
        values += [u, v]
    solution = np.linalg.solve(np.array(rows), np.array(values))
    return np.append(solution, 1.0).reshape(3, 3)


def _apply(matrix: np.ndarray, points: np.ndarray | Sequence[Sequence[float]]) -> np.ndarray:
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if len(points) == 0:
        return np.zeros((0, 2))
    homogeneous = np.c_[points, np.ones(len(points))] @ matrix.T
    return homogeneous[:, :2] / homogeneous[:, 2:3]


def is_convex_quadrilateral(points: np.ndarray) -> bool:
    """True when the 4 points, in the given order, form a convex (non-degenerate) polygon."""
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if len(points) != 4:
        return False
    edges = np.roll(points, -1, axis=0) - points
    following = np.roll(edges, -1, axis=0)
    cross = edges[:, 0] * following[:, 1] - edges[:, 1] * following[:, 0]
    scale = max(1e-12, float(np.abs(edges).max()) ** 2)
    return bool(np.all(cross > 1e-9 * scale) or np.all(cross < -1e-9 * scale))


def fit_velocity(times: np.ndarray, positions: np.ndarray) -> np.ndarray:
    """Least-squares velocity of ``positions`` (``(N, 2)`` or ``(N,)``) over ``times`` (s)."""
    times = np.asarray(times, dtype=np.float64)
    positions = np.asarray(positions, dtype=np.float64)
    centred = times - times.mean()
    denominator = float(centred @ centred)
    if len(times) < 2 or denominator <= 0:
        raise ValueError("need at least two samples at different times")
    return centred @ (positions - positions.mean(axis=0)) / denominator


def touches_border(xyxy: np.ndarray, width: int, height: int, margin: float = 2.0) -> np.ndarray:
    """Which boxes touch the frame edge (their lowest point is then not the vehicle's)."""
    boxes = np.asarray(xyxy, dtype=np.float64).reshape(-1, 4)
    return ((boxes[:, 0] <= margin) | (boxes[:, 1] <= margin)
            | (boxes[:, 2] >= width - 1 - margin) | (boxes[:, 3] >= height - 1 - margin))


# --------------------------------------------------------------------------- reference point


def reference_points(xyxy: np.ndarray, masks: np.ndarray | None, band: float = 0.06
                     ) -> np.ndarray:
    """The pixel each vehicle is located by: ``(N, 2)`` as ``(x, y)``.

    ``y`` is the lower edge of the mask's lowest row; ``x`` the mean column of the mask pixels
    in its bottom ``band`` (a fraction of the mask height, at least 2 rows). Without a mask
    (or an empty one) the box's bottom-centre is used.
    """
    boxes = np.asarray(xyxy, dtype=np.float64).reshape(-1, 4)
    out = np.c_[(boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3]]
    if masks is None:
        return out
    height, width = masks.shape[1:3]
    for index, (x0, y0, x1, y1) in enumerate(boxes):
        left, top = max(0, int(math.floor(x0))), max(0, int(math.floor(y0)))
        right, bottom = min(width, int(math.ceil(x1)) + 1), min(height, int(math.ceil(y1)) + 1)
        crop = masks[index, top:bottom, left:right]
        rows = np.flatnonzero(crop.any(axis=1)) if crop.size else np.zeros(0, dtype=int)
        if len(rows) == 0:
            continue
        lowest = int(rows[-1])
        first = lowest - int(max(2.0, band * (lowest - rows[0])))
        _, columns = np.nonzero(crop[max(0, first + 1):lowest + 1])
        out[index] = (left + float(columns.mean()), top + lowest + 0.5)
    return out


# --------------------------------------------------------------------------- lanes


@dataclass(frozen=True)
class Lane:
    """A lane: a range of road-plane ``x`` within one carriageway."""

    name: str
    carriageway: str
    x_min: float
    x_max: float
    auxiliary: bool = False
    """An auxiliary lane (entry/exit, wide dashes) is counted, but not in "per lane" density."""


def lane_index(x: float, lanes: Sequence[Lane]) -> int:
    """Index of the lane whose ``[x_min, x_max)`` holds ``x``; -1 if none does."""
    for index, lane in enumerate(lanes):
        if lane.x_min <= x < lane.x_max:
            return index
    return -1


def find_crossing(times: Sequence[float], ys: Sequence[float], line_y: float,
                  direction: int) -> tuple[int, float] | None:
    """First time ``ys`` passes ``line_y`` moving in ``direction`` (+1: increasing y, -1:
    decreasing), linearly interpolated between the two samples around it.

    Returns ``(index of the first sample at or past the line, time)``, or ``None``. A track
    that starts already past the line never crosses it; one that moves backwards over it
    (``direction`` wrong) does not count.
    """
    for index in range(1, len(ys)):
        before = direction * (ys[index - 1] - line_y)
        after = direction * (ys[index] - line_y)
        if before < 0 <= after:
            fraction = before / (before - after)
            return index, times[index - 1] + fraction * (times[index] - times[index - 1])
    return None


# --------------------------------------------------------------------------- the monitor


@dataclass
class Crossing:
    """One vehicle passing the measuring line."""

    tracker_id: int
    class_id: int
    lane: int
    time_s: float
    speed_kmh: float | None
    """Along-road speed at the crossing (``None`` if the track was too short to fit one)."""
    merged_ids: list[int] = field(default_factory=list)
    """Later tracker ids found to be the same vehicle (a broken track that restarted)."""
    headway_s: float | None = None
    """Time since the previous crossing in the same lane; ``None`` for the first one."""


@dataclass
class TrackState:
    tracker_id: int
    class_id: int
    first_frame: int
    last_frame: int
    times: list[float] = field(default_factory=list)
    xs: list[float] = field(default_factory=list)
    ys: list[float] = field(default_factory=list)
    speed_kmh: float | None = None
    crossing: Crossing | None = None


class TrafficMonitor:
    """Collects reference points per track and turns them into crossings, per-frame
    occupancy of the stretch and speeds.

    Args:
        plane: Image-to-road mapping.
        lanes: The lanes, each in a carriageway.
        directions: Carriageway name -> +1 (traffic moves to increasing road ``y``) or -1.
        line_y: Road ``y`` of the measuring line.
        stretch: ``(y_start, y_end)`` of the stretch used for density and speed.
        fps: Frame rate (sample time = ``frame / fps``).
        speed_window_s: Speeds are least-squares fits over this long.
        lane_window_s: The lane of a crossing is the lane of the median ``x`` of the track's
            samples in this window before the crossing (and the one after it).
        min_headway_s: Two crossings in one lane closer than this, by tracks that were never
            seen at the same time, are one vehicle whose track broke and restarted.
    """

    def __init__(self, plane: RoadPlane, lanes: Sequence[Lane], directions: dict[str, int],
                 line_y: float, stretch: tuple[float, float], fps: float, *,
                 speed_window_s: float = 1.0, lane_window_s: float = 0.3,
                 min_headway_s: float = 1.0) -> None:
        if fps <= 0:
            raise ValueError("fps must be positive")
        if stretch[1] <= stretch[0]:
            raise ValueError("the stretch must have a positive length")
        unknown = {lane.carriageway for lane in lanes} - set(directions)
        if unknown:
            raise ValueError(f"lanes refer to unknown carriageways {sorted(unknown)}")
        self.plane = plane
        self.lanes = list(lanes)
        self.directions = {name: int(np.sign(value)) for name, value in directions.items()}
        self.line_y = float(line_y)
        self.stretch = (float(stretch[0]), float(stretch[1]))
        self.fps = float(fps)
        self.speed_window = float(speed_window_s)
        self.lane_window = float(lane_window_s)
        self.min_headway = float(min_headway_s)
        self.tracks: dict[int, TrackState] = {}
        self.crossings: list[Crossing] = []
        self.frame_times: list[float] = []
        # Per frame and lane: vehicles in the stretch, sum of their speeds, how many had one.
        self.counts: list[np.ndarray] = []
        self.speed_sums: list[np.ndarray] = []
        self.speed_counts: list[np.ndarray] = []

    @property
    def stretch_length_m(self) -> float:
        return self.stretch[1] - self.stretch[0]

    # ------------------------------------------------------------------ per frame

    def update(self, frame_index: int, tracker_ids: Sequence[int], class_ids: Sequence[int],
               points_px: np.ndarray, usable: Sequence[bool] | np.ndarray) -> list[Crossing]:
        """Record one frame and return the crossings it completed.

        ``points_px`` are the reference points (pixels); ``usable`` says which can be used
        (box clear of the frame border). Call it on every processed frame, with or without
        vehicles, so the density has the right number of frames.
        """
        now = frame_index / self.fps
        points = np.asarray(points_px, dtype=np.float64).reshape(-1, 2)
        usable = np.asarray(usable, dtype=bool).reshape(-1) & self.plane.visible(points)
        road = self.plane.to_road(points)
        lanes = len(self.lanes)
        counts, sums, speed_n = np.zeros(lanes, int), np.zeros(lanes), np.zeros(lanes, int)
        completed = []
        for index, tracker_id in enumerate(tracker_ids):
            tracker_id = int(tracker_id)
            track = self.tracks.get(tracker_id)
            if track is None:
                track = self.tracks[tracker_id] = TrackState(
                    tracker_id, int(class_ids[index]), frame_index, frame_index)
            track.class_id = int(class_ids[index])
            track.last_frame = frame_index
            if not usable[index]:
                continue
            x, y = float(road[index, 0]), float(road[index, 1])
            track.times.append(now)
            track.xs.append(x)
            track.ys.append(y)
            track.speed_kmh = self._speed(track)
            if track.crossing is None:
                crossing = self._check_crossing(track)
                if crossing is not None:
                    completed.append(crossing)
            lane = lane_index(x, self.lanes)
            if lane >= 0 and self.stretch[0] <= y <= self.stretch[1]:
                counts[lane] += 1
                if track.speed_kmh is not None:
                    sums[lane] += track.speed_kmh
                    speed_n[lane] += 1
        self.frame_times.append(now)
        self.counts.append(counts)
        self.speed_sums.append(sums)
        self.speed_counts.append(speed_n)
        return completed

    def _speed(self, track: TrackState) -> float | None:
        """Along-road speed (km/h) fitted over the last ``speed_window`` seconds."""
        now = track.times[-1]
        start = len(track.times) - 1
        while start > 0 and track.times[start - 1] >= now - self.speed_window - 1e-9:
            start -= 1
        times = np.asarray(track.times[start:])
        if len(times) < 3 or now - times[0] < self.speed_window / 2 - 1e-9:
            return None
        return abs(float(fit_velocity(times, np.asarray(track.ys[start:])))) * KMH_PER_MS

    def _check_crossing(self, track: TrackState) -> Crossing | None:
        if len(track.ys) < 2:
            return None
        found = find_crossing(track.times[-2:], track.ys[-2:], self.line_y, +1) or \
            find_crossing(track.times[-2:], track.ys[-2:], self.line_y, -1)
        if found is None:
            return None
        _, time = found
        moving = 1 if track.ys[-1] > track.ys[-2] else -1
        # Lane: median x over the samples just before the crossing and the first one after.
        recent = [x for t, x in zip(track.times, track.xs, strict=True)
                  if t >= time - self.lane_window]
        lane = lane_index(float(np.median(recent)), self.lanes)
        if lane < 0 or self.directions[self.lanes[lane].carriageway] != moving:
            return None  # off the lanes, or moving against the traffic (a jitter backwards)
        for earlier in reversed(self.crossings):
            if time - earlier.time_s >= self.min_headway:
                break
            other = self.tracks[earlier.tracker_id]
            if earlier.lane == lane and other.last_frame < track.first_frame:
                earlier.merged_ids.append(track.tracker_id)   # the same vehicle, new id
                track.crossing = earlier
                return None
        crossing = Crossing(track.tracker_id, track.class_id, lane, time, track.speed_kmh)
        track.crossing = crossing
        self.crossings.append(crossing)
        return crossing

    # ------------------------------------------------------------------ results

    def duration_s(self) -> float:
        """Time covered by the frames seen so far (first to last frame, plus one frame)."""
        if not self.frame_times:
            return 0.0
        return self.frame_times[-1] - self.frame_times[0] + 1.0 / self.fps

    def sorted_crossings(self) -> list[Crossing]:
        """Every crossing in time order, with its headway in its lane filled in."""
        crossings = sorted(self.crossings, key=lambda c: c.time_s)
        assign_headways(crossings)
        return crossings

    def lane_indices(self, carriageway: str | None = None) -> list[int]:
        return [i for i, lane in enumerate(self.lanes)
                if carriageway is None or lane.carriageway == carriageway]

    def stretch_stats(self, lanes: Sequence[int], since_s: float | None = None,
                      until_s: float | None = None) -> tuple[float, float | None, int]:
        """``(density veh/km, space-mean speed km/h or None, frames)`` over the given lanes,
        on the frames with ``since_s <= time < until_s`` (every frame by default)."""
        times = np.asarray(self.frame_times)
        first = 0 if since_s is None else int(np.searchsorted(times, since_s - 1e-9))
        last = len(times) if until_s is None else int(np.searchsorted(times, until_s - 1e-9))
        if last <= first:
            return 0.0, None, 0
        lanes = list(lanes)
        counts = np.asarray(self.counts[first:last])[:, lanes].sum(axis=1)
        sums = np.asarray(self.speed_sums[first:last])[:, lanes].sum()
        speed_n = np.asarray(self.speed_counts[first:last])[:, lanes].sum()
        density = density_per_km(counts, self.stretch_length_m)
        return density, (float(sums / speed_n) if speed_n else None), len(counts)


def assign_headways(crossings: Sequence[Crossing]) -> None:
    """Set ``headway_s`` on time-ordered crossings: the gap to the previous one in its lane."""
    last: dict[int, float] = {}
    for crossing in crossings:
        previous = last.get(crossing.lane)
        crossing.headway_s = None if previous is None else crossing.time_s - previous
        last[crossing.lane] = crossing.time_s


# --------------------------------------------------------------------------- statistics


def density_per_km(counts: Sequence[float], length_m: float) -> float:
    """Mean number of vehicles in a stretch over the frames, per km of its length."""
    counts = np.asarray(counts, dtype=np.float64)
    if length_m <= 0:
        raise ValueError("length must be positive")
    return float(counts.mean() / (length_m / 1000.0)) if len(counts) else 0.0


def flow_per_hour(vehicles: int, seconds: float) -> float:
    """Vehicles counted in ``seconds``, as a rate per hour (an extrapolation)."""
    return vehicles * 3600.0 / seconds if seconds > 0 else 0.0


def flow_bins(times: Sequence[float], duration_s: float, bin_s: float,
              start_s: float = 0.0) -> list[dict[str, float | int]]:
    """Crossings per time bin, from ``start_s`` over ``duration_s``; the last bin may be
    shorter (its ``seconds`` says how long)."""
    if bin_s <= 0:
        raise ValueError("bin length must be positive")
    times = np.asarray(times, dtype=np.float64)
    bins = []
    begin = start_s
    end_of_clip = start_s + duration_s
    while begin < end_of_clip - 1e-9:
        end = min(begin + bin_s, end_of_clip)
        last = end >= end_of_clip - 1e-9
        inside = (times >= begin) & ((times <= end) if last else (times < end))
        bins.append({"from_s": round(begin, 3), "to_s": round(end, 3),
                     "seconds": round(end - begin, 3), "vehicles": int(inside.sum())})
        begin = end
    return bins


def harmonic_mean(values: Sequence[float | None]) -> float | None:
    """Harmonic mean of the positive values (spot speeds -> space-mean speed); ``None`` if
    there are none."""
    kept = np.asarray([v for v in values if v is not None and v > 0], dtype=np.float64)
    return float(len(kept) / np.sum(1.0 / kept)) if len(kept) else None


def headway_stats(headways: Sequence[float], threshold_s: float) -> dict[str, object]:
    """Count, min, median, max and how many headways are below ``threshold_s``."""
    values = np.asarray(list(headways), dtype=np.float64)
    if len(values) == 0:
        return {"headways": 0, "min_s": None, "median_s": None, "max_s": None,
                "below_threshold": 0, "below_share": None}
    below = int((values < threshold_s).sum())
    return {"headways": int(len(values)), "min_s": round(float(values.min()), 1),
            "median_s": round(float(np.median(values)), 1),
            "max_s": round(float(values.max()), 1), "below_threshold": below,
            "below_share": round(below / len(values), 2)}


def round_sig(value: float | None, digits: int = 2) -> float | None:
    """Round to ``digits`` significant digits (an integer result is returned as float)."""
    if value is None or not math.isfinite(value) or value == 0:
        return value
    return float(round(value, digits - 1 - int(math.floor(math.log10(abs(value))))))


# --------------------------------------------------------------------------- traffic state


@dataclass(frozen=True)
class StateThresholds:
    """Demo thresholds: ``queueing`` below ``queue_kmh`` or from ``queue_density`` vehicles
    per km and lane, ``dense`` below ``free_kmh`` or from ``dense_density``, ``free flow``
    otherwise."""

    free_kmh: float = 70.0
    queue_kmh: float = 30.0
    dense_density: float = 20.0
    queue_density: float = 45.0


def state_level(speed_kmh: float | None, density_lane: float, thresholds: StateThresholds,
                relax: float = 0.0) -> int:
    """0 (free flow), 1 (dense) or 2 (queueing). With ``relax`` > 0 every threshold is moved
    by that fraction in favour of the worse state (used to leave a state only clearly)."""
    slow, dense = 1 + relax, 1 - relax
    if (speed_kmh is not None and speed_kmh < thresholds.queue_kmh * slow) or \
            density_lane >= thresholds.queue_density * dense:
        return 2
    if (speed_kmh is not None and speed_kmh < thresholds.free_kmh * slow) or \
            density_lane >= thresholds.dense_density * dense:
        return 1
    return 0


class StateTracker:
    """A traffic state with hysteresis.

    A new state is adopted only after it has been indicated continuously for ``hold_s``
    seconds, and a better (lower) state only if the values clear the thresholds by
    ``margin`` (a fraction). The first indication is adopted at once.
    """

    def __init__(self, thresholds: StateThresholds, hold_s: float = 1.0,
                 margin: float = 0.1) -> None:
        self.thresholds = thresholds
        self.hold = float(hold_s)
        self.margin = float(margin)
        self.level: int | None = None
        self._candidate: int | None = None
        self._since = 0.0
        self.timeline: list[dict[str, object]] = []

    @property
    def state(self) -> str | None:
        return None if self.level is None else STATES[self.level]

    def update(self, time_s: float, speed_kmh: float | None, density_lane: float) -> str:
        raw = state_level(speed_kmh, density_lane, self.thresholds)
        if self.level is not None and raw < self.level:
            # Getting better: only if it also holds with the thresholds moved by the margin.
            raw = max(raw, min(self.level, state_level(speed_kmh, density_lane,
                                                       self.thresholds, self.margin)))
        if self.level is None:
            self._adopt(raw, time_s)
        elif raw == self.level:
            self._candidate = None
        else:
            if raw != self._candidate:
                self._candidate, self._since = raw, time_s
            if time_s - self._since >= self.hold - 1e-9:
                self._adopt(raw, self._since)
        if self.timeline:
            self.timeline[-1]["to_s"] = round(time_s, 3)
        return STATES[self.level]

    def _adopt(self, level: int, time_s: float) -> None:
        self.level, self._candidate = level, None
        if self.timeline:
            self.timeline[-1]["to_s"] = round(time_s, 3)
        self.timeline.append({"state": STATES[level], "from_s": round(time_s, 3),
                              "to_s": round(time_s, 3)})


class RollingWindow:
    """Keeps the last ``seconds`` of per-frame values (sums over a window, cheaply)."""

    def __init__(self, seconds: float) -> None:
        self.seconds = float(seconds)
        self._items: deque[tuple[float, float, float, int]] = deque()

    def add(self, time_s: float, count: float, speed_sum: float, speed_n: int) -> None:
        self._items.append((time_s, count, speed_sum, speed_n))
        while self._items and self._items[0][0] <= time_s - self.seconds + 1e-9:
            self._items.popleft()

    def values(self, length_m: float) -> tuple[float, float | None, float]:
        """``(density veh/km, speed km/h or None, seconds covered)``."""
        if not self._items:
            return 0.0, None, 0.0
        counts = [item[1] for item in self._items]
        speed_sum = sum(item[2] for item in self._items)
        speed_n = sum(item[3] for item in self._items)
        covered = self._items[-1][0] - self._items[0][0]
        return (density_per_km(counts, length_m), speed_sum / speed_n if speed_n else None,
                covered)
