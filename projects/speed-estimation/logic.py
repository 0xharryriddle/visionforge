"""Image-to-road mapping and speed from tracks - the model-free part that decides the numbers.

Vocabulary:

* **road plane** - metric coordinates on the (assumed flat) road, in metres. The calibration
  rectangle defines them: its first two image points are the corners ``(0, 0)`` and
  ``(width, 0)``, the last two ``(width, length)`` and ``(0, length)``. So ``y`` runs along the
  road (from the first edge of the rectangle to the second) and ``x`` across it.
* **contact point** - the point of a vehicle that is mapped to the road: the bottom-centre of its
  box, which is where the vehicle meets the road (the mapping is only valid for points *on* the
  road plane; see the README for the bias of a point a few decimetres above it).
* **window speed** - the speed at one sample: a least-squares straight-line fit of the road
  position over the last ``window`` seconds (more robust than the distance between two
  samples, because every sample in the window contributes).
* **smoothed speed** - the median of the last ``smoothing`` window speeds.
* A track's first and last ``skip_frames`` samples are ignored (the box is still settling, or
  the vehicle is entering/leaving the picture), and so is every sample whose box touches the
  frame border (the box bottom is then the frame edge, not the vehicle).

Everything here is plain numpy/OpenCV and is unit-tested without a model
(``tests/test_speed_estimation.py``).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

MS_TO_KMH = 3.6
POSITIVE, NEGATIVE = 0, 1
"""Direction indices: along the calibration length (+y) or against it (-y)."""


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
        """Which image points lie below the horizon of the road plane (map to a real point
        in front of the camera). Points above it have no meaningful road position."""
        points = np.asarray(pixels, dtype=np.float64).reshape(-1, 2)
        homogeneous = np.c_[points, np.ones(len(points))] @ self.matrix.T
        # The sign of w is the same for every point on the camera's side of the horizon;
        # the rectangle's own corners tell which sign that is.
        reference = np.c_[self.image_points, np.ones(4)] @ self.matrix.T
        return np.sign(homogeneous[:, 2]) == np.sign(reference[0, 2])


def perspective_transform(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """The 3x3 homography taking 4 ``source`` points exactly onto 4 ``target`` points.

    Same result as ``cv2.getPerspectiveTransform``, solved in float64 (OpenCV's takes float32
    points, which costs precision for no reason here).
    """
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
    """Least-squares velocity ``(vx, vy)`` of ``positions`` (``(N, 2)``) over ``times`` (s).

    Needs at least two distinct times.
    """
    times = np.asarray(times, dtype=np.float64)
    positions = np.asarray(positions, dtype=np.float64).reshape(-1, 2)
    centred = times - times.mean()
    denominator = float(centred @ centred)
    if len(times) < 2 or denominator <= 0:
        raise ValueError("need at least two samples at different times")
    return centred @ (positions - positions.mean(axis=0)) / denominator


def window_speeds(times: np.ndarray, positions: np.ndarray, window: float,
                  min_samples: int = 3) -> np.ndarray:
    """Speed (m/s) at every sample, fitted over the samples of the preceding ``window`` seconds.

    Sample ``i`` uses every sample ``j`` with ``times[i] - window <= times[j] <= times[i]``. It
    is ``nan`` until the window holds ``min_samples`` samples spanning at least half the window
    (gaps in a track are fine: times need not be evenly spaced).
    """
    times = np.asarray(times, dtype=np.float64)
    positions = np.asarray(positions, dtype=np.float64).reshape(-1, 2)
    return np.array([window_speed_at(times, positions, index, window, min_samples)
                     for index in range(len(times))], dtype=np.float64)


def window_speed_at(times: np.ndarray, positions: np.ndarray, index: int, window: float,
                    min_samples: int = 3) -> float:
    """Speed (m/s) at sample ``index`` alone - see :func:`window_speeds`."""
    now = times[index]
    start = index
    while start > 0 and times[start - 1] >= now - window - 1e-9:
        start -= 1
    if index - start + 1 < min_samples or now - times[start] < window / 2 - 1e-9:
        return float("nan")
    velocity = fit_velocity(times[start:index + 1], positions[start:index + 1])
    return float(np.hypot(*velocity))


def running_median(values: np.ndarray, size: int) -> np.ndarray:
    """Median of the last ``size`` non-nan values at each position (``nan`` before the first).

    Causal (uses only past values), so it can be shown live on the video.
    """
    values = np.asarray(values, dtype=np.float64)
    out = np.full(len(values), np.nan)
    kept: list[float] = []
    for index, value in enumerate(values):
        if not np.isnan(value):
            kept.append(float(value))
        if kept:
            out[index] = float(np.median(kept[-max(1, size):]))
    return out


def direction_of(positions: np.ndarray) -> int:
    """:data:`POSITIVE` if the track moved towards +y (along the calibration length),
    :data:`NEGATIVE` otherwise. Uses the first and last positions."""
    positions = np.asarray(positions, dtype=np.float64).reshape(-1, 2)
    return POSITIVE if positions[-1, 1] >= positions[0, 1] else NEGATIVE


def touches_border(xyxy: np.ndarray, width: int, height: int, margin: float = 2.0) -> np.ndarray:
    """Which boxes touch the frame edge (their bottom-centre is then not the vehicle's)."""
    boxes = np.asarray(xyxy, dtype=np.float64).reshape(-1, 4)
    return ((boxes[:, 0] <= margin) | (boxes[:, 1] <= margin)
            | (boxes[:, 2] >= width - 1 - margin) | (boxes[:, 3] >= height - 1 - margin))


@dataclass
class TrackHistory:
    """Every usable road position of one tracked vehicle."""

    tracker_id: int
    class_id: int
    frames: list[int] = field(default_factory=list)
    positions: list[tuple[float, float]] = field(default_factory=list)
    seen: int = 0
    """Frames the track was reported by the tracker, usable or not."""
    smoothed: list[float] = field(default_factory=list)
    """Smoothed speed (m/s, nan while unknown) of every sample after the first ``skip``."""
    _valid: list[float] = field(default_factory=list, repr=False)


@dataclass(frozen=True)
class VehicleSpeed:
    """The speed result for one vehicle (one track)."""

    tracker_id: int
    class_id: int
    direction: int
    mean_kmh: float
    median_kmh: float
    max_kmh: float
    frames_observed: int
    samples_used: int
    first_frame: int
    last_frame: int
    distance_m: float
    over_limit: bool


class SpeedEstimator:
    """Collects road positions per track and turns them into speeds.

    Args:
        plane: The image-to-road mapping.
        fps: Frame rate of the video (sample times are ``frame / fps``).
        window_seconds: Length of the fit window of one speed sample.
        smoothing: Window speeds in the running median.
        skip_frames: Samples ignored at the start and the end of each track.
        min_track_frames: A vehicle is reported only if this many samples remain after
            trimming.
        limit_kmh: Vehicles whose mean speed exceeds it are flagged; ``None`` disables.
    """

    def __init__(self, plane: RoadPlane, fps: float, *, window_seconds: float = 1.0,
                 smoothing: int = 15, skip_frames: int = 5, min_track_frames: int = 15,
                 limit_kmh: float | None = None) -> None:
        if fps <= 0:
            raise ValueError("fps must be positive")
        self.plane = plane
        self.fps = float(fps)
        self.window = float(window_seconds)
        self.smoothing = int(smoothing)
        self.skip = int(skip_frames)
        self.min_track_frames = int(min_track_frames)
        self.limit_kmh = limit_kmh
        self.tracks: dict[int, TrackHistory] = {}

    def update(self, frame_index: int, tracker_ids: Sequence[int], class_ids: Sequence[int],
               contact_points: np.ndarray, usable: Sequence[bool] | np.ndarray) -> None:
        """Record one frame: the contact point (pixels) of every tracked vehicle, and whether
        it can be used (inside the measurement zone, box clear of the frame border)."""
        points = np.asarray(contact_points, dtype=np.float64).reshape(-1, 2)
        usable = np.asarray(usable, dtype=bool) & self.plane.visible(points)
        road = self.plane.to_road(points)
        for index, tracker_id in enumerate(tracker_ids):
            tracker_id = int(tracker_id)
            track = self.tracks.get(tracker_id)
            if track is None:
                track = self.tracks[tracker_id] = TrackHistory(tracker_id, int(class_ids[index]))
            track.class_id = int(class_ids[index])  # the tracker's voted class settles over time
            track.seen += 1
            if usable[index]:
                track.frames.append(int(frame_index))
                track.positions.append((float(road[index, 0]), float(road[index, 1])))
                self._extend(track)

    def _extend(self, track: TrackHistory) -> None:
        """Compute the speed of the newest sample. Window speeds and the running median only
        look back, so trimming the end of a track later just drops its last entries."""
        if len(track.frames) <= self.skip:
            return
        # Samples are at least one frame apart, so the window never needs more than these.
        start = max(self.skip, len(track.frames) - int(np.ceil(self.window * self.fps)) - 2)
        times = np.asarray(track.frames[start:], dtype=np.float64) / self.fps
        positions = np.asarray(track.positions[start:], dtype=np.float64)
        speed = window_speed_at(times, positions, len(times) - 1, self.window)
        if not np.isnan(speed):
            track._valid.append(speed)
        # Median of the last ``smoothing`` valid speeds, exactly like running_median().
        recent = track._valid[-self.smoothing:]
        track.smoothed.append(float(np.median(recent)) if recent else float("nan"))

    def _speeds(self, track: TrackHistory, trim_end: bool) -> tuple[np.ndarray, np.ndarray]:
        """Smoothed speeds (km/h, nan where unknown) of the track's kept samples, and their
        positions."""
        end = len(track.frames) - (self.skip if trim_end else 0)
        positions = np.asarray(track.positions[self.skip:end], dtype=np.float64).reshape(-1, 2)
        speeds = np.asarray(track.smoothed[:len(positions)], dtype=np.float64)
        return speeds * MS_TO_KMH, positions

    def current_speed(self, tracker_id: int) -> float | None:
        """The running mean speed (km/h) of a track so far, for live display; ``None`` while
        it is still unknown."""
        track = self.tracks.get(int(tracker_id))
        if track is None:
            return None
        speeds, _ = self._speeds(track, trim_end=False)
        valid = speeds[~np.isnan(speeds)]
        return float(valid.mean()) if len(valid) else None

    def is_over_limit(self, speed_kmh: float | None) -> bool:
        return (self.limit_kmh is not None and speed_kmh is not None
                and speed_kmh > self.limit_kmh)

    def vehicle(self, track: TrackHistory, final: bool = True) -> VehicleSpeed | None:
        """Result for one track, or ``None`` if it is too short to measure.

        ``final`` drops the track's last ``skip_frames`` samples (do it once the video is over;
        while it plays, the newest samples are kept so the live numbers keep up).
        """
        speeds, positions = self._speeds(track, trim_end=final)
        valid = speeds[~np.isnan(speeds)]
        if len(positions) < self.min_track_frames or len(valid) == 0:
            return None
        mean = float(valid.mean())
        kept = track.frames[self.skip:self.skip + len(positions)]
        return VehicleSpeed(
            tracker_id=track.tracker_id,
            class_id=track.class_id,
            direction=direction_of(positions),
            mean_kmh=mean,
            median_kmh=float(np.median(valid)),
            max_kmh=float(valid.max()),
            frames_observed=track.seen,
            samples_used=len(positions),
            first_frame=kept[0],
            last_frame=kept[-1],
            distance_m=float(np.hypot(*(positions[-1] - positions[0]))),
            over_limit=self.is_over_limit(mean),
        )

    def vehicles(self, final: bool = True) -> list[VehicleSpeed]:
        """Every measured vehicle, in order of first measurement (see :meth:`vehicle`)."""
        results = (self.vehicle(track, final) for track in self.tracks.values())
        return sorted((v for v in results if v is not None), key=lambda v: v.first_frame)


def speed_stats(speeds: Sequence[float]) -> dict[str, float | int | None]:
    """Count, mean, median, min and max of a list of speeds (km/h, rounded to 0.1)."""
    values = np.asarray(list(speeds), dtype=np.float64)
    if len(values) == 0:
        return {"vehicles": 0, "mean_kmh": None, "median_kmh": None, "min_kmh": None,
                "max_kmh": None}
    return {
        "vehicles": int(len(values)),
        "mean_kmh": round(float(values.mean()), 1),
        "median_kmh": round(float(np.median(values)), 1),
        "min_kmh": round(float(values.min()), 1),
        "max_kmh": round(float(values.max()), 1),
    }


def histogram(speeds: Sequence[float], bin_kmh: float = 10.0) -> list[dict[str, float | int]]:
    """Counts per ``bin_kmh`` bin, from the bin holding the slowest to the fastest vehicle."""
    values = np.asarray(list(speeds), dtype=np.float64)
    if len(values) == 0:
        return []
    low = np.floor(values.min() / bin_kmh) * bin_kmh
    high = np.floor(values.max() / bin_kmh) * bin_kmh + bin_kmh
    edges = np.arange(low, high + bin_kmh / 2, bin_kmh)
    counts, _ = np.histogram(values, bins=edges)
    return [{"from_kmh": float(a), "to_kmh": float(b), "vehicles": int(n)}
            for a, b, n in zip(edges[:-1], edges[1:], counts, strict=True)]
