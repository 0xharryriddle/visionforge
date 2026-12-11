"""Routes learned from trajectories, and the trajectories that do not fit them - the model-free
part that decides every number.

Vocabulary:

* **track** - the path of one object's ground point over time, in pixels: frame indices and
  ``(x, y)`` points. Samples where the object's box touches the frame border are left out
  (the ground point of a cut-off object is not where it stands); the track remembers whether
  it began or ended at the border.
* **linking** - a small detector loses an object behind another one and the tracker then gives
  it a new id. A track that ended *away from the border* is continued by one that starts away
  from the border soon after, ahead of it in its direction of travel and no further than its
  speed allows (:func:`link_cost`). A minimal form of the linking rule of
  ``projects/turning-counts/logic.py``: there, a vehicle lost inside the junction (between
  gates) is continued by a new id that appears inside it; here there are no gates, so the
  frame border plays their part, and the direction and speed checks keep a vehicle from being
  linked to one going the other way.
* **path** - a track smoothed and resampled to ``points`` positions equally spaced along its
  length (:func:`resample`), so a slow and a fast object on the same route give the same path.
* **directed distance** ``d(A|B)`` - how far path A lies from path B *travelled in B's
  direction*: for every point of A, the distance to the nearest point of B's polyline plus a
  penalty growing to ``direction_weight`` where A moves the opposite way; then a high quantile
  (0.9) over A's points (:func:`directed_distance`). It is not symmetric on purpose: a track
  that covers only part of a route (detected late, still in view at the end) lies along the
  route, so ``d(part|route)`` is small while ``d(route|part)`` is large; A to B is not B to A
  because of the direction penalty. The quantile, unlike a mean, keeps a track that follows a
  route for half its length and then leaves it far from that route.
* **route** - paths that lie along each other both ways: average-linkage clustering on
  ``max(d(A|B), d(B|A))`` until the closest groups are further apart than ``threshold`` (the
  number of routes is not given). A group whose typical path lies along exactly one longer
  group is then absorbed into it as its partial tracks; one that lies along several (a stretch
  routes share) joins none (:func:`group_paths`). Groups of at least ``min_objects`` tracks are
  routes. A route is its **medoid** (the member the others lie along best), its **spread**
  (root mean square of the members' distances to the medoid, at least ``min_spread``), the
  objects that used it, their median speed in pixels per second (no calibration), its share of
  all usable tracks and, per stretch along it, the share of its objects that stopped there.
* **score** - ``min over routes of d(path|route) / spread(route)``: the distance to the nearest
  route in units of that route's own spread. A path is **on** a route when its score there is
  at most ``unusual``.
* **unusual** - unlike the routes seen in the learning video, for one of three reasons
  (:func:`judge`): ``off_route`` (on no route), ``wrong_way`` (on no route, but its reverse is
  on one) and ``stopped`` (stood still for ``stop_seconds`` or more on a stretch of its route
  where fewer than ``normal_stop_fraction`` of the route's objects stopped). Nothing here knows
  about danger, rules or the people involved.

Everything here is plain numpy and is unit-tested without a model
(``tests/test_path_patterns.py``).
"""

from __future__ import annotations

import string
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field, replace

import numpy as np

OFF_ROUTE = "off_route"
WRONG_WAY = "wrong_way"
STOPPED = "stopped"
FLAG_REASONS = (OFF_ROUTE, WRONG_WAY, STOPPED)
REASON_TEXT = {
    OFF_ROUTE: "far from every learned route",
    WRONG_WAY: "follows a learned route backwards",
    STOPPED: "stood still where the route's traffic normally flows",
}
ROUTES_FORMAT = "visionforge path-patterns routes"
ROUTES_VERSION = 1


# --------------------------------------------------------------------------- paths


def smooth(points: np.ndarray | Sequence[Sequence[float]], window: int) -> np.ndarray:
    """Moving average of ``(N, 2)`` points over ``window`` samples (ends padded by repetition)."""
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    half = int(window) // 2
    if half < 1 or len(points) < 3:
        return points.copy()
    padded = np.pad(points, ((half, half), (0, 0)), mode="edge")
    kernel = np.ones(2 * half + 1) / (2 * half + 1)
    return np.c_[np.convolve(padded[:, 0], kernel, "valid"),
                 np.convolve(padded[:, 1], kernel, "valid")]


def arc_positions(points: np.ndarray | Sequence[Sequence[float]]) -> np.ndarray:
    """Distance along the polyline of every point, from the first one."""
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if len(points) == 0:
        return np.zeros(0)
    return np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]


def path_length(points: np.ndarray | Sequence[Sequence[float]]) -> float:
    """Length of the polyline through ``points``."""
    positions = arc_positions(points)
    return float(positions[-1]) if len(positions) else 0.0


def extent(points: np.ndarray | Sequence[Sequence[float]]) -> float:
    """Diagonal of the bounding box of ``points``: how far an object got around. Unlike the
    path length it does not grow while a standing object's point jitters."""
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if len(points) == 0:
        return 0.0
    return float(np.hypot(*np.ptp(points, axis=0)))


def resample(points: np.ndarray | Sequence[Sequence[float]], count: int) -> np.ndarray:
    """``count`` points equally spaced along the polyline, first and last point included.

    A path of zero length (an object that never moved) gives ``count`` copies of its point.
    """
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if len(points) == 0:
        raise ValueError("cannot resample an empty path")
    if count < 2:
        raise ValueError("resample to at least 2 points")
    positions = arc_positions(points)
    if positions[-1] <= 0:
        return np.repeat(points[:1], count, axis=0)
    keep = np.r_[True, np.diff(positions) > 0]
    positions, points = positions[keep], points[keep]
    target = np.linspace(0.0, positions[-1], count)
    return np.c_[np.interp(target, positions, points[:, 0]),
                 np.interp(target, positions, points[:, 1])]


def tangents(path: np.ndarray) -> np.ndarray:
    """Unit direction of travel at every point of a path (zero where it does not move)."""
    path = np.asarray(path, dtype=np.float64).reshape(-1, 2)
    if len(path) < 2:
        return np.zeros_like(path)
    step = np.gradient(path, axis=0)
    norm = np.linalg.norm(step, axis=1, keepdims=True)
    return np.divide(step, norm, out=np.zeros_like(step), where=norm > 0)


def project(points: np.ndarray, polyline: np.ndarray
            ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Nearest point of ``polyline`` for each of ``points``.

    Returns the distances ``(N,)``, the positions along the polyline as fractional point
    indices ``(N,)`` (0 = its first point, ``len - 1`` = its last) and the polyline's unit
    direction there ``(N, 2)``.
    """
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    polyline = np.asarray(polyline, dtype=np.float64).reshape(-1, 2)
    if len(polyline) == 1:
        polyline = np.repeat(polyline, 2, axis=0)
    start, segment = polyline[:-1][None], np.diff(polyline, axis=0)[None]
    squared = np.broadcast_to((segment ** 2).sum(-1), (len(points), len(polyline) - 1))
    offset = points[:, None, :] - start
    along = np.clip(np.divide((offset * segment).sum(-1), squared, out=np.zeros(squared.shape),
                              where=squared > 0), 0.0, 1.0)
    distance = np.linalg.norm(offset - along[..., None] * segment, axis=-1)
    nearest = distance.argmin(axis=1)
    rows = np.arange(len(points))
    direction = segment[0, nearest]
    norm = np.linalg.norm(direction, axis=1, keepdims=True)
    direction = np.divide(direction, norm, out=np.zeros_like(direction), where=norm > 0)
    return distance[rows, nearest], nearest + along[rows, nearest], direction


def directed_distance(path: np.ndarray, reference: np.ndarray, direction_weight: float,
                      quantile: float = 0.9) -> float:
    """``d(path|reference)`` in pixels: how far ``path`` lies from ``reference`` travelled in
    the reference's direction (see the module docstring)."""
    distance, _, direction = project(path, reference)
    cosine = (tangents(path) * direction).sum(axis=1)
    cost = distance + direction_weight * (1.0 - cosine) / 2.0
    return float(np.quantile(cost, quantile))


def distance_matrix(paths: Sequence[np.ndarray], direction_weight: float,
                    quantile: float = 0.9) -> np.ndarray:
    """``D[i, j] = d(paths[i] | paths[j])`` (zero diagonal)."""
    count = len(paths)
    matrix = np.zeros((count, count))
    for i in range(count):
        for j in range(count):
            if i != j:
                matrix[i, j] = directed_distance(paths[i], paths[j], direction_weight, quantile)
    return matrix


# --------------------------------------------------------------------------- tracks


@dataclass
class Track:
    """One object's ground-point samples (border samples already left out)."""

    track_id: int
    frames: np.ndarray
    points: np.ndarray
    class_id: int = 0
    tracker_ids: list[int] = field(default_factory=list)
    """Every tracker id of the object (more than one after linking)."""
    start_border: bool = False
    """First seen touching the frame border (it came into view there)."""
    end_border: bool = False
    """Last seen touching the frame border (it left the view there)."""

    def __post_init__(self) -> None:
        self.frames = np.asarray(self.frames, dtype=int).reshape(-1)
        self.points = np.asarray(self.points, dtype=np.float64).reshape(-1, 2)
        if len(self.frames) != len(self.points):
            raise ValueError("a track needs one frame index per point")
        if len(self.frames) == 0:
            raise ValueError("a track needs at least one sample")
        if not self.tracker_ids:
            self.tracker_ids = [int(self.track_id)]

    @property
    def first_frame(self) -> int:
        return int(self.frames[0])

    @property
    def last_frame(self) -> int:
        return int(self.frames[-1])

    def until(self, frame: int) -> Track | None:
        """The samples up to and including ``frame`` (what a live system knows by then)."""
        count = int(np.searchsorted(self.frames, frame, side="right"))
        if count == 0:
            return None
        return replace(self, frames=self.frames[:count], points=self.points[:count],
                       end_border=False)


class TrackBuilder:
    """Collects per-frame samples by tracker id and returns them as :class:`Track` objects.

    Samples flagged ``border`` are not added as points; the first and last sample of every
    id (border or not) decide ``start_border`` / ``end_border``.
    """

    def __init__(self) -> None:
        self._frames: dict[int, list[int]] = {}
        self._points: dict[int, list[tuple[float, float]]] = {}
        self._classes: dict[int, Counter[int]] = {}
        self._first: dict[int, tuple[int, bool]] = {}
        self._last: dict[int, tuple[int, bool]] = {}

    def add(self, frame: int, tracker_ids: Sequence[int], class_ids: Sequence[int],
            points: np.ndarray, border: Sequence[bool]) -> None:
        points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
        for row, tracker_id in enumerate(tracker_ids):
            key = int(tracker_id)
            at_border = bool(border[row])
            self._first.setdefault(key, (int(frame), at_border))
            self._last[key] = (int(frame), at_border)
            self._classes.setdefault(key, Counter())[int(class_ids[row])] += 1
            if not at_border:
                self._frames.setdefault(key, []).append(int(frame))
                self._points.setdefault(key, []).append((float(points[row, 0]),
                                                         float(points[row, 1])))

    def __contains__(self, tracker_id: int) -> bool:
        return int(tracker_id) in self._frames

    def track(self, tracker_id: int) -> Track | None:
        key = int(tracker_id)
        if key not in self._frames:
            return None
        return Track(key, np.array(self._frames[key]), np.array(self._points[key]),
                     self._classes[key].most_common(1)[0][0], [key], self._first[key][1],
                     self._last[key][1])

    def tracks(self) -> list[Track]:
        """Every id with at least one sample away from the border, by first frame."""
        result = [self.track(key) for key in self._frames]
        return sorted((t for t in result if t is not None),
                      key=lambda t: (t.first_frame, t.track_id))

    def last_seen(self, tracker_id: int) -> int | None:
        last = self._last.get(int(tracker_id))
        return None if last is None else last[0]


def fit_velocity(frames: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Least-squares velocity (pixels per frame) of ``points`` over ``frames``."""
    frames = np.asarray(frames, dtype=np.float64)
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if len(frames) < 2:
        return np.zeros(2)
    centred = frames - frames.mean()
    denominator = float(centred @ centred)
    if denominator <= 0:
        return np.zeros(2)
    return centred @ (points - points.mean(axis=0)) / denominator


@dataclass(frozen=True)
class LinkSettings:
    """When a new tracker id continues an object that was lost (pixels and frames)."""

    max_gap: int = 45
    """At most this many frames between the end of one track and the start of the next."""
    max_distance: float = 320.0
    """At most this far from the end of one track to the start of the next."""
    velocity_frames: int = 30
    """Samples each velocity is fitted over."""
    min_frames: int = 9
    """Samples a track needs before it can be linked (for a velocity)."""
    min_cosine: float = 0.8
    """The jump must point the way both tracks move (cosine with each velocity)."""
    speed_factor: float = 1.5
    """The jump may be this many times what the faster velocity covers in the gap ..."""
    tolerance: float = 25.0
    """... plus this many pixels."""


def link_cost(a: Track, b: Track, settings: LinkSettings) -> float | None:
    """How well track ``b`` continues track ``a`` (lower is better), ``None`` if it cannot
    (see the module docstring and :class:`LinkSettings`)."""
    if a.end_border or b.start_border:
        return None
    if len(a.frames) < settings.min_frames or len(b.frames) < settings.min_frames:
        return None
    gap = b.first_frame - a.last_frame
    if not 0 < gap <= settings.max_gap:
        return None
    count = settings.velocity_frames
    va = fit_velocity(a.frames[-count:], a.points[-count:])
    vb = fit_velocity(b.frames[:count], b.points[:count])
    jump = b.points[0] - a.points[-1]
    length, speed_a, speed_b = (float(np.linalg.norm(v)) for v in (jump, va, vb))
    if length > settings.max_distance or speed_a == 0 or speed_b == 0:
        return None
    if va @ vb / (speed_a * speed_b) < settings.min_cosine:  # nothing reverses while hidden
        return None
    if length > settings.tolerance and (jump @ va / (length * speed_a) < settings.min_cosine
                                        or jump @ vb / (length * speed_b) < settings.min_cosine):
        return None
    if length > settings.speed_factor * gap * max(speed_a, speed_b) + settings.tolerance:
        return None
    return float(np.linalg.norm(jump - gap * (va + vb) / 2))


def join(chain: Sequence[Track]) -> Track:
    """One track from linked fragments, in order."""
    if len(chain) == 1:
        return chain[0]
    first = chain[0]
    return Track(first.track_id, np.concatenate([t.frames for t in chain]),
                 np.concatenate([t.points for t in chain]), first.class_id,
                 [i for t in chain for i in t.tracker_ids], first.start_border,
                 chain[-1].end_border)


def link_tracks(tracks: Sequence[Track], settings: LinkSettings) -> list[Track]:
    """Join the tracks the tracker broke, after the whole video: candidates are taken best
    first; every track continues at most one and is continued by at most one, so chains of
    fragments are joined. The joined track keeps the first fragment's id and class."""
    by_id = {t.track_id: t for t in tracks}
    candidates = []
    for a in tracks:
        for b in tracks:
            if a is not b:
                cost = link_cost(a, b, settings)
                if cost is not None:
                    candidates.append((cost, a.track_id, b.track_id))
    following: dict[int, int] = {}
    preceding: dict[int, int] = {}
    for _, a, b in sorted(candidates):
        if a not in following and b not in preceding:
            following[a], preceding[b] = b, a
    joined = []
    for track in sorted(tracks, key=lambda t: (t.first_frame, t.track_id)):
        if track.track_id in preceding:
            continue
        chain = [track]
        while chain[-1].track_id in following:
            chain.append(by_id[following[chain[-1].track_id]])
        joined.append(join(chain))
    return joined


class LiveLinker:
    """Linking while the video plays (the deployment mode): a new tracker id is checked against
    the objects lost before it appeared, at every frame from ``min_frames`` samples until it
    has ``velocity_frames`` (by then it sees what :func:`link_tracks` sees); the best object it
    can continue (:func:`link_cost`) becomes its object."""

    def __init__(self, settings: LinkSettings) -> None:
        self.settings = settings
        self.builder = TrackBuilder()
        self.object_of: dict[int, int] = {}
        """Tracker id -> object id (the object's first tracker id)."""
        self.chains: dict[int, list[int]] = {}
        """Object id -> its tracker ids, in order."""
        self._decided: set[int] = set()

    def update(self, frame: int, tracker_ids: Sequence[int], class_ids: Sequence[int],
               points: np.ndarray, border: Sequence[bool]) -> list[int]:
        """Record one frame; returns the object id of every row."""
        self.builder.add(frame, tracker_ids, class_ids, points, border)
        visible = {int(t) for t in tracker_ids}
        result = []
        for tracker_id in (int(t) for t in tracker_ids):
            if tracker_id not in self.object_of:
                self.object_of[tracker_id] = tracker_id
                self.chains[tracker_id] = [tracker_id]
            if tracker_id not in self._decided:
                self._try_link(tracker_id, visible)
            result.append(self.object_of[tracker_id])
        return result

    def _try_link(self, tracker_id: int, visible: set[int]) -> None:
        new = self.builder.track(tracker_id)
        if new is None or len(new.frames) < self.settings.min_frames:
            return
        if (self.chains.get(tracker_id) != [tracker_id]
                or len(new.frames) >= self.settings.velocity_frames):
            self._decided.add(tracker_id)  # last try (or it already continues an object)
            if self.chains.get(tracker_id) != [tracker_id]:
                return
        best, best_cost = None, None
        for object_id, chain in self.chains.items():
            if object_id == tracker_id or chain[-1] in visible:
                continue
            last = self.builder.last_seen(chain[-1])
            if last is None or not 0 < new.first_frame - last <= self.settings.max_gap:
                continue
            lost = self.track_of(object_id)
            if lost is None or lost.last_frame >= new.first_frame:
                continue
            cost = link_cost(lost, new, self.settings)
            if cost is not None and (best_cost is None or cost < best_cost):
                best, best_cost = object_id, cost
        if best is not None:
            self.chains[best].append(tracker_id)
            del self.chains[tracker_id]
            self.object_of[tracker_id] = best
            self._decided.add(tracker_id)

    def track_of(self, object_id: int) -> Track | None:
        """The object's samples so far (its fragments joined)."""
        parts = [t for t in (self.builder.track(i) for i in self.chains.get(object_id, []))
                 if t is not None]
        if not parts:
            return None
        whole = join(parts)
        return replace(whole, track_id=object_id)

    def tracks(self) -> list[Track]:
        result = [self.track_of(object_id) for object_id in self.chains]
        return sorted((t for t in result if t is not None),
                      key=lambda t: (t.first_frame, t.track_id))


# --------------------------------------------------------------------------- clustering


def agglomerate(distance: np.ndarray, threshold: float) -> np.ndarray:
    """Average-linkage agglomerative clustering of a symmetric distance matrix.

    Merges the two closest groups (mean distance between their members) until the closest
    pair is further apart than ``threshold``. Returns a label per item, ``0`` for the largest
    group (ties: the group holding the lowest index).
    """
    count = len(distance)
    if count == 0:
        return np.zeros(0, dtype=int)
    matrix = np.array(distance, dtype=np.float64)
    np.fill_diagonal(matrix, np.inf)
    groups: list[list[int]] = [[i] for i in range(count)]
    sizes = np.ones(count)
    active = np.ones(count, dtype=bool)
    while active.sum() > 1:
        masked = np.where(active[:, None] & active[None, :], matrix, np.inf)
        i, j = np.unravel_index(int(np.argmin(masked)), masked.shape)
        if masked[i, j] > threshold:
            break
        merged = (sizes[i] * matrix[i] + sizes[j] * matrix[j]) / (sizes[i] + sizes[j])
        matrix[i, :], matrix[:, i] = merged, merged
        matrix[i, i] = np.inf
        matrix[j, :], matrix[:, j] = np.inf, np.inf
        sizes[i] += sizes[j]
        active[j] = False
        groups[i] += groups[j]
        groups[j] = []
    ordered = sorted((g for g in groups if g), key=lambda g: (-len(g), min(g)))
    labels = np.empty(count, dtype=int)
    for label, members in enumerate(ordered):
        labels[members] = label
    return labels


def medoid_index(directed: np.ndarray, members: Sequence[int]) -> int:
    """The member the others lie along best: ``argmin_m sum_k d(k|m)``."""
    members = list(members)
    block = np.asarray(directed)[np.ix_(members, members)]
    return members[int(np.argmin(block.sum(axis=0)))]


def group_paths(directed: np.ndarray, lengths: Sequence[float], threshold: float
                ) -> tuple[list[list[int]], list[list[int]]]:
    """Group paths into candidate routes (see the module docstring).

    Returns ``(groups, shared)`` as index lists, largest group first; ``shared`` holds groups
    of partial paths that lie along two or more longer groups (a stretch several routes have
    in common) and therefore belong to none.
    """
    directed = np.asarray(directed, dtype=np.float64)
    labels = agglomerate(np.maximum(directed, directed.T), threshold)
    groups = [list(np.flatnonzero(labels == k)) for k in range(labels.max() + 1)] \
        if len(labels) else []
    medoids = [medoid_index(directed, g) for g in groups]
    alive = set(range(len(groups)))
    shared = []
    for k in sorted(range(len(groups)), key=lambda g: (lengths[medoids[g]], g)):
        containers = [r for r in sorted(alive) if r != k
                      and lengths[medoids[r]] > lengths[medoids[k]]
                      and directed[medoids[k], medoids[r]] <= threshold]
        if len(containers) == 1:
            groups[containers[0]] = groups[containers[0]] + groups[k]
            alive.discard(k)
        elif len(containers) > 1:
            shared.append(sorted(int(i) for i in groups[k]))
            alive.discard(k)
    final = sorted((sorted(int(i) for i in groups[k]) for k in alive),
                   key=lambda g: (-len(g), min(g)))
    return final, shared


# --------------------------------------------------------------------------- routes


@dataclass(frozen=True)
class RouteSettings:
    """How tracks become routes and when a trajectory is unusual. Distances in pixels."""

    points: int = 24
    """Positions each path is resampled to."""
    quantile: float = 0.9
    """Quantile of the point distances that gives ``d(A|B)``."""
    threshold: float = 50.0
    """Paths further apart than this (both ways) are not one route."""
    direction_weight: float = 300.0
    """Penalty for moving the opposite way, added at each point."""
    min_objects: int = 2
    """Objects a group needs to be a route."""
    min_spread: float = 15.0
    """Floor of a route's spread, so a route of near-identical paths is not infinitely strict."""
    unusual: float = 3.0
    """Score (distance to the nearest route / its spread) above which a path is on no route."""
    min_length: float = 70.0
    """Tracks whose extent (bounding-box diagonal) is smaller are not used: detector noise or
    objects that hardly moved."""
    min_assign_length: float = 45.0
    """A path seen so far is matched to the routes from this length on."""
    smooth_window: int = 7
    """Samples of the moving average applied to a track before it becomes a path."""
    stop_seconds: float = 4.0
    """Standing still at least this long is a stop."""
    stop_speed: float = 15.0
    """Pixels per second below which an object stands still."""
    normal_stop_fraction: float = 0.25
    """A stop is unusual on a stretch where fewer than this share of the route's objects stopped."""
    stop_bins: int = 10
    """Stretches along each route over which stops are counted."""

    def scaled(self, factor: float) -> RouteSettings:
        """The same settings for a frame ``factor`` times as large (distances and speeds)."""
        return replace(self, threshold=self.threshold * factor,
                       direction_weight=self.direction_weight * factor,
                       min_spread=self.min_spread * factor, min_length=self.min_length * factor,
                       min_assign_length=self.min_assign_length * factor,
                       stop_speed=self.stop_speed * factor)


@dataclass
class Route:
    """One learned route."""

    name: str
    path: np.ndarray
    """The medoid, ``(points, 2)`` pixels, in the direction of travel."""
    spread: float
    count: int = 0
    """Objects of the learning video on it."""
    speed: float | None = None
    """Median speed of those objects along their path, pixels per second."""
    share: float = 0.0
    """``count`` divided by the usable tracks of the learning video."""
    stop_fraction: np.ndarray = field(default_factory=lambda: np.zeros(0))
    """Per stretch along the route (``stop_bins``), the share of its objects that stopped
    there."""
    members: list[int] = field(default_factory=list)
    """Track ids of those objects."""

    @property
    def length(self) -> float:
        return path_length(self.path)


def route_names(count: int) -> list[str]:
    """A, B, ..., Z, AA, AB, ..."""
    letters = string.ascii_uppercase
    names = []
    for index in range(count):
        name, value = "", index
        while True:
            name = letters[value % 26] + name
            value = value // 26 - 1
            if value < 0:
                break
        names.append(name)
    return names


def find_stops(frames: np.ndarray, points: np.ndarray, fps: float, stop_speed: float,
               stop_seconds: float, window: int = 7) -> list[tuple[int, int, np.ndarray]]:
    """Intervals where the (smoothed) point moved slower than ``stop_speed`` pixels per
    second for at least ``stop_seconds``: ``(first frame, last frame, mean position)``.
    Speed at a sample = displacement over the samples within 0.25 s on either side."""
    frames = np.asarray(frames, dtype=int).reshape(-1)
    if len(frames) < 2 or fps <= 0:
        return []
    points = smooth(points, window)
    half = max(1, int(round(0.25 * fps)))
    index = np.arange(len(frames))
    lo, hi = np.maximum(0, index - half), np.minimum(len(frames) - 1, index + half)
    seconds = (frames[hi] - frames[lo]) / fps
    moved = np.linalg.norm(points[hi] - points[lo], axis=1)
    slow = (seconds > 0) & (moved < stop_speed * np.maximum(seconds, 1e-9))
    stops = []
    start = None
    for i in range(len(frames) + 1):
        if i < len(frames) and slow[i]:
            start = i if start is None else start
            continue
        if start is not None:
            end = i - 1
            if (frames[end] - frames[start]) / fps >= stop_seconds:
                stops.append((int(frames[start]), int(frames[end]),
                              points[start:end + 1].mean(axis=0)))
            start = None
    return stops


def stretch_of(position: np.ndarray, route: Route, bins: int) -> int:
    """The stretch of ``route`` a point is at (0 .. bins-1, by position along the route)."""
    _, along, _ = project(np.asarray(position, dtype=np.float64).reshape(1, 2), route.path)
    fraction = float(along[0]) / max(1, len(route.path) - 1)
    return min(bins - 1, max(0, int(fraction * bins)))


def track_speed(track: Track, fps: float, window: int) -> float | None:
    """Mean speed along the smoothed path, pixels per second (``None`` for one sample)."""
    seconds = (track.last_frame - track.first_frame) / fps
    if seconds <= 0:
        return None
    return path_length(smooth(track.points, window)) / seconds


def track_path(track: Track, settings: RouteSettings) -> np.ndarray:
    """The track as a path: smoothed, then resampled to ``settings.points`` positions."""
    return resample(smooth(track.points, settings.smooth_window), settings.points)


def usable(track: Track, settings: RouteSettings) -> bool:
    """Moved far enough to be a path (and so to learn from or to be judged)."""
    return extent(smooth(track.points, settings.smooth_window)) >= settings.min_length


@dataclass
class Fit:
    """How a path matches the learned routes."""

    route: int | None
    """The route it is on (the best one if several): index into the routes, or ``None``."""
    score: float
    """Distance to the nearest route in units of that route's spread (``inf`` without
    routes)."""
    candidates: list[int] = field(default_factory=list)
    """Every route it is on, best first."""
    reverse_route: int | None = None
    """For a path on no route: the route its reverse is on, if any (wrong way)."""


def fit_path(path: np.ndarray, routes: Sequence[Route], settings: RouteSettings) -> Fit:
    """Score a path against the routes (see the module docstring)."""
    if not routes:
        return Fit(None, float("inf"))
    scores = np.array([directed_distance(path, r.path, settings.direction_weight,
                                         settings.quantile) / r.spread for r in routes])
    order = np.argsort(scores, kind="stable")
    candidates = [int(i) for i in order if scores[i] <= settings.unusual]
    fit = Fit(candidates[0] if candidates else None, float(scores[order[0]]), candidates)
    if not candidates:
        reverse = np.asarray(path)[::-1]
        back = np.array([directed_distance(reverse, r.path, settings.direction_weight,
                                           settings.quantile) / r.spread for r in routes])
        best = int(np.argmin(back))
        if back[best] <= settings.unusual:
            fit.reverse_route = best
    return fit


def live_route(track: Track | None, routes: Sequence[Route], settings: RouteSettings
               ) -> int | None:
    """The route of an object from its samples so far, once exactly one route fits them.
    ``None`` before that: the path is still too short, or on a stretch several routes share,
    or on no route at all."""
    if track is None or not routes:
        return None
    smoothed = smooth(track.points, settings.smooth_window)
    if path_length(smoothed) < settings.min_assign_length:
        return None
    fit = fit_path(resample(smoothed, settings.points), routes, settings)
    return fit.candidates[0] if len(fit.candidates) == 1 else None


@dataclass
class RouteModel:
    """The learned routes, the settings they were learned with and the frame they belong to."""

    routes: list[Route]
    settings: RouteSettings
    width: int
    height: int
    fps: float
    tracks_used: int = 0
    """Usable tracks of the learning video."""
    shared: list[list[int]] = field(default_factory=list)
    """Track ids of partial tracks on a stretch several routes share (in no route)."""
    singles: list[list[int]] = field(default_factory=list)
    """Track ids of groups too small to be a route (fewer than ``min_objects``)."""
    source: str = ""
    """The video the routes were learned on."""


def learn_routes(tracks: Sequence[Track], fps: float, width: int, height: int,
                 settings: RouteSettings, source: str = "") -> RouteModel:
    """Learn routes from (linked) tracks: group them, keep groups of ``min_objects`` or more,
    and describe each route by its medoid, spread, objects, speed, share and stop profile.

    A route's objects are the usable tracks :func:`fit_path` puts on it (the best route
    within ``unusual`` spreads), so partial tracks on a route count for it.
    """
    used = [t for t in tracks if usable(t, settings)]
    paths = [track_path(t, settings) for t in used]
    directed = distance_matrix(paths, settings.direction_weight, settings.quantile)
    groups, shared = group_paths(directed, [path_length(p) for p in paths], settings.threshold)
    kept = [g for g in groups if len(g) >= settings.min_objects]
    routes = []
    for name, members in zip(route_names(len(kept)), kept, strict=True):
        medoid = medoid_index(directed, members)
        others = [m for m in members if m != medoid]
        spread = float(np.sqrt(np.mean(directed[others, medoid] ** 2))) if others else 0.0
        routes.append(Route(name, paths[medoid].copy(), max(settings.min_spread, spread)))
    model = RouteModel(routes, settings, int(width), int(height), float(fps), len(used),
                       [[used[i].track_id for i in g] for g in shared],
                       [[used[i].track_id for i in g] for g in groups
                        if len(g) < settings.min_objects], source)
    on_route: dict[int, list[Track]] = {i: [] for i in range(len(routes))}
    for track, path in zip(used, paths, strict=True):
        fit = fit_path(path, routes, settings)
        if fit.route is not None:
            on_route[fit.route].append(track)
    for index, route in enumerate(routes):
        members = on_route[index]
        route.count = len(members)
        route.members = [t.track_id for t in members]
        route.share = len(members) / len(used) if used else 0.0
        speeds = [s for s in (track_speed(t, fps, settings.smooth_window) for t in members)
                  if s is not None]
        route.speed = float(np.median(speeds)) if speeds else None
        stopped = np.zeros(settings.stop_bins)
        for track in members:
            stretches = {stretch_of(position, route, settings.stop_bins)
                         for _, _, position in find_stops(track.frames, track.points, fps,
                                                          settings.stop_speed,
                                                          settings.stop_seconds,
                                                          settings.smooth_window)}
            for stretch in stretches:
                stopped[stretch] += 1
        route.stop_fraction = stopped / max(1, len(members))
    return model


@dataclass
class Flag:
    """One reason a trajectory is unusual."""

    reason: str
    """One of :data:`FLAG_REASONS`."""
    frame: int
    """When it was raised: the first frame at which the path so far showed it."""
    route: int | None = None
    """The route concerned (followed backwards, or stopped on)."""
    detail: str = ""


@dataclass
class Verdict:
    """One trajectory judged against the routes."""

    track: Track
    fit: Fit
    flags: list[Flag] = field(default_factory=list)
    stops: list[tuple[int, int, np.ndarray]] = field(default_factory=list)

    @property
    def unusual(self) -> bool:
        return bool(self.flags)


def judge(track: Track, model: RouteModel, *, step: int = 5, dated: bool = True) -> Verdict:
    """Judge a trajectory against the routes.

    ``off_route`` / ``wrong_way`` come from the whole path; ``stopped`` from every stop of
    ``stop_seconds`` or more on a stretch of its route where fewer than
    ``normal_stop_fraction`` of the route's objects stopped. With ``dated``, an off-route or
    wrong-way flag is dated at the first sample (checked every ``step`` samples) at which the
    path so far already showed it - when a live system would have raised it; a stop flag at
    the moment the stop reached ``stop_seconds``. Without routes nothing can be judged: no
    flags.
    """
    settings, routes = model.settings, model.routes
    fit = fit_path(track_path(track, settings), routes, settings)
    verdict = Verdict(track, fit)
    verdict.stops = find_stops(track.frames, track.points, model.fps, settings.stop_speed,
                               settings.stop_seconds, settings.smooth_window)
    if not routes:
        return verdict
    if fit.route is None:
        reason = WRONG_WAY if fit.reverse_route is not None else OFF_ROUTE
        frame = track.last_frame
        if dated:
            frame = first_prefix(track, routes, settings, step, lambda f: f.route is None and (
                (f.reverse_route is not None) == (reason == WRONG_WAY)))
        verdict.flags.append(Flag(reason, frame, fit.reverse_route))
        return verdict
    route = routes[fit.route]
    for first, last, position in verdict.stops:
        stretch = stretch_of(position, route, settings.stop_bins)
        if len(route.stop_fraction) == settings.stop_bins and \
                route.stop_fraction[stretch] >= settings.normal_stop_fraction:
            continue
        frame = first + int(round(settings.stop_seconds * model.fps))
        verdict.flags.append(Flag(STOPPED, min(frame, last), fit.route,
                                  f"{(last - first) / model.fps:.1f} s"))
    return verdict


def first_prefix(track: Track, routes: Sequence[Route], settings: RouteSettings, step: int,
                 condition: Callable[[Fit], bool]) -> int:
    """First frame at which the path so far satisfies ``condition``; the track's last frame
    if only the whole path does."""
    for end in range(2, len(track.frames) + 1, max(1, step)):
        smoothed = smooth(track.points[:end], settings.smooth_window)
        if path_length(smoothed) < settings.min_assign_length:
            continue
        if condition(fit_path(resample(smoothed, settings.points), routes, settings)):
            return int(track.frames[end - 1])
    return track.last_frame


def assignment_delay(track: Track, routes: Sequence[Route], settings: RouteSettings,
                     route: int, fps: float) -> tuple[float, float] | None:
    """After how much of its path a track's live route (:func:`live_route`) becomes ``route``
    and stays it to the end: ``(fraction of the path length, seconds)``; ``None`` if it never
    settles on it."""
    live = [live_route(track.until(int(frame)), routes, settings) for frame in track.frames]
    settled = len(live)
    while settled > 0 and live[settled - 1] == route:
        settled -= 1
    if settled == len(live):
        return None
    positions = arc_positions(smooth(track.points, settings.smooth_window))
    total = positions[-1] if positions[-1] > 0 else 1.0
    return (float(positions[settled] / total),
            float((track.frames[settled] - track.frames[0]) / fps))


# --------------------------------------------------------------------------- saving


def model_to_dict(model: RouteModel) -> dict:
    """The routes as JSON-serialisable data (pixels of the learning video's frame)."""
    return {
        "format": ROUTES_FORMAT,
        "version": ROUTES_VERSION,
        "learned_on": model.source,
        "frame": {"width": model.width, "height": model.height, "fps": model.fps},
        "settings": asdict(model.settings),
        "tracks_used": model.tracks_used,
        "routes": [{
            "name": r.name,
            "path": np.round(r.path, 2).tolist(),
            "spread": round(float(r.spread), 3),
            "count": r.count,
            "share": round(float(r.share), 4),
            "speed_px_s": None if r.speed is None else round(float(r.speed), 2),
            "stop_fraction": np.round(r.stop_fraction, 4).tolist(),
        } for r in model.routes],
    }


def model_from_dict(data: dict, width: int | None = None, height: int | None = None,
                    fps: float | None = None) -> RouteModel:
    """Routes saved by :func:`model_to_dict`, scaled to a ``width`` x ``height`` frame if one
    is given (a different aspect ratio is refused: the camera view is not the same)."""
    if not isinstance(data, dict) or data.get("format") != ROUTES_FORMAT:
        raise ValueError(f"not a routes file (expected format {ROUTES_FORMAT!r})")
    if int(data.get("version", 0)) > ROUTES_VERSION:
        raise ValueError(f"routes file version {data.get('version')} is newer than this code")
    frame = data["frame"]
    source_w, source_h = int(frame["width"]), int(frame["height"])
    width, height = width or source_w, height or source_h
    sx, sy = width / source_w, height / source_h
    if abs(sx - sy) > 0.02 * max(sx, sy):
        raise ValueError(f"the routes were learned on a {source_w}x{source_h} view; this video "
                         f"is {width}x{height}, a different shape - not the same camera view")
    settings = RouteSettings(**data["settings"]).scaled((sx + sy) / 2)
    routes = []
    for entry in data["routes"]:
        path = np.asarray(entry["path"], dtype=np.float64).reshape(-1, 2) * [sx, sy]
        routes.append(Route(
            entry["name"], path, float(entry["spread"]) * (sx + sy) / 2,
            int(entry.get("count", 0)),
            None if entry.get("speed_px_s") is None else float(entry["speed_px_s"]) * sx,
            float(entry.get("share", 0.0)),
            np.asarray(entry.get("stop_fraction", []), dtype=np.float64)))
    return RouteModel(routes, settings, int(width), int(height),
                      float(fps or frame.get("fps") or 30.0), int(data.get("tracks_used", 0)),
                      source=str(data.get("learned_on", "")))
