"""Distance from a depth map and instance masks - the model-free part that decides the numbers.

Vocabulary:

* **depth map** - a ``(H, W)`` float array, one depth value per pixel (what the monocular depth
  model returns). Values that are not finite or not positive are invalid and ignored.
* **scale** - metres per model unit. The raw output of a small monocular model is not reliable
  metres on an arbitrary camera (on the sample it is 5-6 times too small), so it is
  multiplied by a scale fitted from reference points whose real distance is known
  (:class:`ScaleFitter`). Without one the numbers stay in raw model units.
* **distance of an object** - a percentile (the median by default) of the depth inside its mask,
  after the mask's edge has been eroded away: the edge pixels mix the object with whatever is
  behind or in front of it, and the depth map is coarser than the frame.
* **smoothed distance** - the median of an object's distances over the last ``window`` seconds.
* **band** - near / mid / far, with hysteresis so an object hovering at a boundary keeps its
  band instead of flickering.
* **alert event** - an object closer than the alert distance, from the moment it comes closer
  until it moves away again (with the same hysteresis) or is lost.

Everything here is plain numpy/OpenCV and is unit-tested without a model
(``tests/test_depth_distance.py``).
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field

import cv2
import numpy as np

NEAR, MID, FAR = 0, 1, 2
BAND_NAMES = ("near", "mid", "far")


# --------------------------------------------------------------------------- one object


def valid_depth(values: np.ndarray) -> np.ndarray:
    """The finite, strictly positive entries of ``values`` (a flat array)."""
    values = np.asarray(values, dtype=np.float64).ravel()
    return values[np.isfinite(values) & (values > 0)]


def erode_mask(mask: np.ndarray, edge_px: int) -> np.ndarray:
    """``mask`` without the ``edge_px`` pixels nearest to its border (a boolean array).

    Works on the mask's bounding box only, so it is cheap for small objects in large frames.
    """
    mask = np.asarray(mask, dtype=bool)
    if edge_px <= 0 or not mask.any():
        return mask.copy()
    ys, xs = np.nonzero(mask)
    y0, y1 = max(0, ys.min() - 1), min(mask.shape[0], ys.max() + 2)
    x0, x1 = max(0, xs.min() - 1), min(mask.shape[1], xs.max() + 2)
    # Pad with "outside" so an object touching the frame edge is eroded from that side too.
    crop = np.pad(mask[y0:y1, x0:x1].astype(np.uint8), edge_px, constant_values=0)
    kernel = np.ones((2 * edge_px + 1, 2 * edge_px + 1), dtype=np.uint8)
    eroded = cv2.erode(crop, kernel)[edge_px:-edge_px, edge_px:-edge_px].astype(bool)
    out = np.zeros_like(mask)
    out[y0:y1, x0:x1] = eroded
    return out


def mask_distance(depth: np.ndarray, mask: np.ndarray, *, edge_px: int = 3,
                  percentile: float = 50.0, min_pixels: int = 20) -> float | None:
    """Robust depth of one object: a percentile of the valid depth inside its eroded mask.

    If erosion leaves fewer than ``min_pixels`` valid pixels (a small or thin object), the
    whole mask is used instead; if even that has fewer, the object has no distance
    (``None``). Returns raw model units - multiply by the scale for metres.
    """
    depth = np.asarray(depth)
    mask = np.asarray(mask, dtype=bool)
    if mask.shape != depth.shape:
        raise ValueError(f"mask {mask.shape} and depth map {depth.shape} differ in size")
    for candidate in (erode_mask(mask, edge_px), mask):
        values = valid_depth(depth[candidate])
        if len(values) >= max(1, min_pixels):
            return float(np.percentile(values, percentile))
    return None


def sample_depth(depth: np.ndarray, point: Sequence[float], radius: int = 3) -> float | None:
    """Median valid depth in a ``(2 r + 1)`` square around an image point ``(x, y)``."""
    height, width = depth.shape[:2]
    x, y = round(float(point[0])), round(float(point[1]))
    if not (0 <= x < width and 0 <= y < height):
        return None
    values = valid_depth(depth[max(0, y - radius):y + radius + 1,
                               max(0, x - radius):x + radius + 1])
    return float(np.median(values)) if len(values) else None


# --------------------------------------------------------------------------- scale


class ScaleFitter:
    """Fits metres-per-model-unit from image points whose real distance is known.

    Every depth map seen while fitting adds one ratio ``distance / depth`` per reference point;
    the scale is the median of all of them, so a vehicle passing over a point or one bad map
    does not move it much. After ``fit_maps`` maps the scale is frozen.
    """

    def __init__(self, points: np.ndarray, distances_m: Sequence[float], fit_maps: int = 10,
                 radius: int = 3) -> None:
        self.points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
        self.distances = np.asarray(distances_m, dtype=np.float64).ravel()
        if len(self.points) == 0 or len(self.points) != len(self.distances):
            raise ValueError("give one known distance per reference point (at least one)")
        if np.any(self.distances <= 0):
            raise ValueError("reference distances must be positive")
        self.fit_maps = max(1, int(fit_maps))
        self.radius = radius
        self.ratios: list[float] = []
        self.maps = 0

    @property
    def done(self) -> bool:
        return self.maps >= self.fit_maps

    def update(self, depth: np.ndarray) -> float | None:
        """Add one depth map (ignored once frozen); return the current scale."""
        if not self.done:
            for point, distance in zip(self.points, self.distances, strict=True):
                value = sample_depth(depth, point, self.radius)
                if value is not None:
                    self.ratios.append(distance / value)
            self.maps += 1
        return self.scale

    @property
    def scale(self) -> float | None:
        return float(np.median(self.ratios)) if self.ratios else None


# --------------------------------------------------------------------------- over time


class TrackSmoother:
    """Per-track running median of distances over the last ``window`` seconds (causal)."""

    def __init__(self, window_seconds: float = 0.5) -> None:
        self.window = float(window_seconds)
        self._samples: dict[int, deque[tuple[float, float]]] = {}

    def update(self, tracker_id: int, time_s: float, distance: float | None) -> float | None:
        """Add a sample (``None`` adds nothing) and return the smoothed distance so far."""
        samples = self._samples.setdefault(int(tracker_id), deque())
        if distance is not None and np.isfinite(distance):
            samples.append((float(time_s), float(distance)))
        while samples and samples[0][0] < time_s - self.window - 1e-9:
            samples.popleft()
        return float(np.median([d for _, d in samples])) if samples else None


def classify_band(distance: float, previous: int | None, near: float, far: float,
                  hysteresis: float = 0.0) -> int:
    """:data:`NEAR` below ``near``, :data:`FAR` from ``far`` on, :data:`MID` in between.

    With a ``previous`` band an object has to pass a boundary by ``hysteresis`` before it
    changes band, so noise around a boundary does not make it flicker.
    """
    if not near <= far:
        raise ValueError("the near boundary must not be beyond the far one")
    low, high = near, far
    if previous is not None:
        low = near + hysteresis if previous == NEAR else near - hysteresis
        high = far - hysteresis if previous == FAR else far + hysteresis
    if distance < low:
        return NEAR
    return FAR if distance >= high else MID


class BandClassifier:
    """Remembers each track's band so :func:`classify_band` can apply hysteresis."""

    def __init__(self, near: float, far: float, hysteresis: float = 0.0) -> None:
        self.near, self.far, self.hysteresis = float(near), float(far), float(hysteresis)
        self.bands: dict[int, int] = {}

    def update(self, tracker_id: int, distance: float | None) -> int | None:
        """The track's band now (``None`` while it has no distance yet)."""
        tracker_id = int(tracker_id)
        if distance is None:
            return self.bands.get(tracker_id)
        band = classify_band(distance, self.bands.get(tracker_id), self.near, self.far,
                             self.hysteresis)
        self.bands[tracker_id] = band
        return band


@dataclass
class AlertEvent:
    """One object closer than the alert distance, from ``start_s`` to ``end_s``."""

    tracker_id: int
    class_id: int
    start_s: float
    end_s: float
    min_distance: float
    min_time_s: float
    open: bool = True


class AlertMonitor:
    """Opens an event when an object comes closer than ``threshold`` and closes it when the
    object is back beyond ``threshold + hysteresis`` or has not been seen for ``max_gap``
    seconds (then the event ends when it was last seen)."""

    def __init__(self, threshold: float, hysteresis: float = 0.0, max_gap: float = 0.5) -> None:
        self.threshold = float(threshold)
        self.hysteresis = float(hysteresis)
        self.max_gap = float(max_gap)
        self.events: list[AlertEvent] = []
        self._open: dict[int, AlertEvent] = {}

    def update(self, time_s: float, distances: Mapping[int, float | None],
               classes: Mapping[int, int] | None = None) -> list[AlertEvent]:
        """Record one frame (``tracker_id -> smoothed distance``); return the open events."""
        classes = classes or {}
        for tracker_id, distance in distances.items():
            tracker_id = int(tracker_id)
            event = self._open.get(tracker_id)
            if distance is None:
                continue
            if event is None:
                if distance < self.threshold:
                    event = AlertEvent(tracker_id, int(classes.get(tracker_id, -1)), time_s,
                                       time_s, distance, time_s)
                    self._open[tracker_id] = event
                    self.events.append(event)
                continue
            if distance > self.threshold + self.hysteresis:
                self._close(tracker_id)
                continue
            event.end_s = time_s
            if tracker_id in classes:
                event.class_id = int(classes[tracker_id])
            if distance < event.min_distance:
                event.min_distance, event.min_time_s = distance, time_s
        for tracker_id, event in list(self._open.items()):
            if time_s - event.end_s > self.max_gap + 1e-9:
                self._close(tracker_id)
        return list(self._open.values())

    def _close(self, tracker_id: int) -> None:
        self._open.pop(tracker_id).open = False

    def close_all(self) -> None:
        """End of the video: close what is still open (``end_s`` is the last time seen)."""
        for tracker_id in list(self._open):
            self._close(tracker_id)

    @property
    def active(self) -> list[AlertEvent]:
        return list(self._open.values())


def nearest(distances: Mapping[int, float | None]) -> tuple[int, float] | None:
    """``(tracker_id, distance)`` of the closest object with a distance, or ``None``.
    Ties go to the lower id, so the choice is deterministic."""
    known = [(d, int(i)) for i, d in distances.items() if d is not None and np.isfinite(d)]
    if not known:
        return None
    distance, tracker_id = min(known)
    return tracker_id, float(distance)


# --------------------------------------------------------------------------- per object


@dataclass
class ObjectRecord:
    """Everything kept about one tracked object."""

    tracker_id: int
    class_id: int
    first_s: float
    last_s: float
    distances: list[float] = field(default_factory=list)
    times: list[float] = field(default_factory=list)
    near_s: float = 0.0
    """Time spent in the near band (each frame counts for the time since the previous
    processed frame: one frame interval for a file, more where a live source skipped frames)."""

    @property
    def min_distance(self) -> float | None:
        return min(self.distances) if self.distances else None

    @property
    def mean_distance(self) -> float | None:
        return float(np.mean(self.distances)) if self.distances else None

    @property
    def closest_time(self) -> float | None:
        if not self.distances:
            return None
        return self.times[int(np.argmin(self.distances))]


class ObjectLog:
    """Per-object history: first/last seen, distances, closest approach, time in the near band."""

    def __init__(self, frame_interval: float) -> None:
        self.frame_interval = float(frame_interval)
        self.objects: dict[int, ObjectRecord] = {}

    def update(self, time_s: float, tracker_id: int, class_id: int, distance: float | None,
               band: int | None, interval: float | None = None) -> None:
        """Record one object on one frame. ``interval`` is the time since the previous
        processed frame (default: one frame interval); it is what a frame in the near band
        adds to ``near_s``."""
        tracker_id = int(tracker_id)
        record = self.objects.get(tracker_id)
        if record is None:
            record = self.objects[tracker_id] = ObjectRecord(tracker_id, int(class_id), time_s,
                                                             time_s)
        record.class_id = int(class_id)  # the tracker's voted class settles over time
        record.last_s = time_s
        if distance is not None:
            record.distances.append(float(distance))
            record.times.append(float(time_s))
        if band == NEAR:
            record.near_s += self.frame_interval if interval is None else float(interval)

    def records(self, min_samples: int = 1) -> list[ObjectRecord]:
        """Objects with at least ``min_samples`` distances, in order of first appearance."""
        kept = [r for r in self.objects.values() if len(r.distances) >= min_samples]
        return sorted(kept, key=lambda r: (r.first_s, r.tracker_id))


def count_by(values: Iterable[str]) -> dict[str, int]:
    """``{"car": 3, "truck": 1}`` from a list of names, sorted by name."""
    counts: dict[str, int] = {}
    for value in values:
        counts[value] = counts.get(value, 0) + 1
    return dict(sorted(counts.items()))
