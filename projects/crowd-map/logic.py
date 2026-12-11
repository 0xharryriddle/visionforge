"""Ground-plane mapping, density, distances and walking speeds - the model-free part of the
crowd map that decides the numbers.

Vocabulary:

* **ground plane** - metric coordinates on the (assumed flat) ground, in metres. The
  calibration rectangle defines them: its first two image points are the corners ``(0, 0)``
  and ``(width, 0)``, the last two ``(width, length)`` and ``(0, length)``.
* **reference frame** - the first frame of the video. The calibration is given on it. When the
  camera moves a little (a hand-held or swaying camera), :class:`CameraMotion` registers every
  later frame to it, so the one calibration keeps holding.
* **feet point** - the bottom-centre of a person's box, taken as where they stand.
* **map** - a top-down picture of the ground plane at a fixed number of pixels per metre,
  turned so that it looks the way the camera looks (see :class:`MapView`).
* **density** - people per square metre: every person is a Gaussian of total weight 1
  (standard deviation ``sigma`` metres), summed (a kernel density estimate).

Everything here is plain numpy/OpenCV and is unit-tested without a model
(``tests/test_crowd_map.py``).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import cv2
import numpy as np

# --------------------------------------------------------------------------- homographies
# GroundPlane, perspective_transform, is_convex_quadrilateral and apply_homography are copied
# from projects/speed-estimation/logic.py (RoadPlane and its helpers), renamed for the ground.


def perspective_transform(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """The 3x3 homography taking 4 ``source`` points exactly onto 4 ``target`` points
    (``cv2.getPerspectiveTransform`` in float64)."""
    rows, values = [], []
    for (x, y), (u, v) in zip(np.asarray(source, float), np.asarray(target, float), strict=True):
        rows.append([x, y, 1, 0, 0, 0, -u * x, -u * y])
        rows.append([0, 0, 0, x, y, 1, -v * x, -v * y])
        values += [u, v]
    solution = np.linalg.solve(np.array(rows), np.array(values))
    return np.append(solution, 1.0).reshape(3, 3)


def apply_homography(matrix: np.ndarray, points: np.ndarray | Sequence[Sequence[float]]
                     ) -> np.ndarray:
    """Map ``(N, 2)`` points through a 3x3 homography."""
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if len(points) == 0:
        return np.zeros((0, 2))
    homogeneous = np.c_[points, np.ones(len(points))] @ np.asarray(matrix, np.float64).T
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


class GroundPlane:
    """Perspective mapping between reference-frame pixels and ground-plane metres.

    Args:
        image_points: The four corners of a rectangle lying on the ground, in pixels, in order
            around it.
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

    def to_ground(self, pixels: np.ndarray | Sequence[Sequence[float]]) -> np.ndarray:
        """Map ``(N, 2)`` image points to ``(N, 2)`` ground-plane metres."""
        return apply_homography(self.matrix, pixels)

    def to_image(self, metres: np.ndarray | Sequence[Sequence[float]]) -> np.ndarray:
        """Map ``(N, 2)`` ground-plane metres back to ``(N, 2)`` image pixels."""
        return apply_homography(self.inverse, metres)

    def visible(self, pixels: np.ndarray | Sequence[Sequence[float]]) -> np.ndarray:
        """Which image points lie below the horizon of the ground plane (map to a real point
        in front of the camera). Points above it have no meaningful ground position."""
        points = np.asarray(pixels, dtype=np.float64).reshape(-1, 2)
        homogeneous = np.c_[points, np.ones(len(points))] @ self.matrix.T
        reference = np.c_[self.image_points, np.ones(4)] @ self.matrix.T
        return np.sign(homogeneous[:, 2]) == np.sign(reference[0, 2])

    def metres_per_pixel(self, pixel: Sequence[float]) -> tuple[float, float]:
        """Ground distance covered by one pixel to the right and one pixel down at ``pixel``."""
        x, y = float(pixel[0]), float(pixel[1])
        a, right, down = self.to_ground([[x, y], [x + 1, y], [x, y + 1]])
        return float(np.linalg.norm(right - a)), float(np.linalg.norm(down - a))


def polygon_area(points: np.ndarray | Sequence[Sequence[float]]) -> float:
    """Area of a simple polygon (shoelace formula), in the square of its units."""
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if len(points) < 3:
        return 0.0
    x, y = points[:, 0], points[:, 1]
    return float(abs(x @ np.roll(y, -1) - y @ np.roll(x, -1)) / 2)


def inside_polygon(points: np.ndarray, polygon: np.ndarray | None) -> np.ndarray:
    """Which ``(N, 2)`` points lie inside (or on) ``polygon``; all of them if it is ``None``."""
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if polygon is None:
        return np.ones(len(points), dtype=bool)
    contour = np.asarray(polygon, dtype=np.float32).reshape(-1, 1, 2)
    return np.array([cv2.pointPolygonTest(contour, (float(x), float(y)), False) >= 0
                     for x, y in points], dtype=bool)


# --------------------------------------------------------------------------- feet points


class StatureModel:
    """How tall a fully visible standing person's box is, by image row - learnt from the video.

    In a crowd the legs of someone behind are often hidden by the person in front: the box then
    ends at the hips and its bottom is not the feet. With the typical box height known, such a
    box is recognised by being much shorter, and its feet are put one typical height below its
    top (the head is rarely hidden from a high camera).

    Args:
        height: Frame height in pixels.
        bands: The frame is cut into this many horizontal bands (by box top) and each keeps its
            own heights: people look smaller further away.
        keep: Most recent heights kept per band.
        min_samples: A band with fewer heights uses all bands together.
    """

    def __init__(self, height: int, bands: int = 8, keep: int = 400,
                 min_samples: int = 30) -> None:
        if height <= 0 or bands < 1:
            raise ValueError("height and bands must be positive")
        self.height = int(height)
        self.bands = int(bands)
        self.keep = int(keep)
        self.min_samples = int(min_samples)
        self._heights: list[list[float]] = [[] for _ in range(self.bands)]

    def _band(self, top: float) -> int:
        return int(np.clip(top / self.height * self.bands, 0, self.bands - 1))

    def update(self, xyxy: np.ndarray, complete: np.ndarray) -> None:
        """Learn from the boxes flagged ``complete`` (confident and not cut by an edge)."""
        boxes = np.asarray(xyxy, dtype=np.float64).reshape(-1, 4)
        for top, bottom in boxes[np.asarray(complete, dtype=bool)][:, [1, 3]]:
            heights = self._heights[self._band(top)]
            heights.append(float(bottom - top))
            if len(heights) > self.keep:
                del heights[: len(heights) - self.keep]

    def expected(self, top: float) -> float | None:
        """Median height of complete boxes starting near ``top``; ``None`` while unknown."""
        heights = self._heights[self._band(top)]
        if len(heights) < self.min_samples:
            heights = [h for band in self._heights for h in band]
        return float(np.median(heights)) if len(heights) >= self.min_samples else None


def feet_points(xyxy: np.ndarray, stature: StatureModel | None, ratio: float | None,
                top_margin: float = 3.0) -> tuple[np.ndarray, np.ndarray]:
    """The feet point of every box, and which were estimated from the head.

    Normally the bottom-centre of the box. A box shorter than ``ratio`` times the typical
    height at its top (legs hidden behind someone) and not cut by the top edge gets its feet
    one typical height below its top instead.
    """
    boxes = np.asarray(xyxy, dtype=np.float64).reshape(-1, 4)
    feet = np.c_[(boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3]]
    estimated = np.zeros(len(boxes), dtype=bool)
    if stature is None or ratio is None:
        return feet, estimated
    for index, (_, y0, _, y1) in enumerate(boxes):
        expected = stature.expected(y0)
        if expected is not None and y0 > top_margin and y1 - y0 < ratio * expected:
            feet[index, 1] = y0 + expected
            estimated[index] = True
    return feet, estimated


# --------------------------------------------------------------------------- the map


class MapView:
    """Ground metres <-> pixels of a top-down map, turned to look the way the camera looks.

    The map's "right" is the direction the reference image's x axis points to on the ground at
    ``anchor_px``, and its "up" is the image's up there, so people move across the map the way
    they move across the video. Distances are true: ``pixels_per_m`` in every direction.

    Args:
        plane: The calibration.
        ground_polygon: The region to show, in ground metres; the map covers its bounding box
            in map orientation plus ``margin_m``.
        anchor_px: Reference-image point whose orientation the map copies (the image centre).
        pixels_per_m: Map scale.
        margin_m: Border around the region.
    """

    def __init__(self, plane: GroundPlane, ground_polygon: np.ndarray, anchor_px: Sequence[float],
                 pixels_per_m: float, margin_m: float = 0.5) -> None:
        if pixels_per_m <= 0:
            raise ValueError("pixels_per_m must be positive")
        x, y = float(anchor_px[0]), float(anchor_px[1])
        origin, right, up = plane.to_ground([[x, y], [x + 10, y], [x, y - 10]])
        axis_u = (right - origin) / np.linalg.norm(right - origin)
        axis_v = np.array([-axis_u[1], axis_u[0]])
        if (up - origin) @ axis_v < 0:  # the calibration's ground axes may be mirrored
            axis_v = -axis_v
        self.axes = np.stack([axis_u, axis_v])  # rows: map right, map up (in ground metres)
        polygon = np.asarray(ground_polygon, dtype=np.float64).reshape(-1, 2)
        turned = polygon @ self.axes.T
        self.low = turned.min(axis=0) - margin_m
        self.high = turned.max(axis=0) + margin_m
        self.pixels_per_m = float(pixels_per_m)
        size = (self.high - self.low) * self.pixels_per_m
        self.width, self.height = int(np.ceil(size[0])), int(np.ceil(size[1]))
        s = self.pixels_per_m
        # ground g -> map pixel: u = s * (axes[0] . g - low_u), v = s * (high_v - axes[1] . g)
        self.matrix = np.array([
            [s * self.axes[0, 0], s * self.axes[0, 1], -s * self.low[0]],
            [-s * self.axes[1, 0], -s * self.axes[1, 1], s * self.high[1]],
            [0.0, 0.0, 1.0],
        ])
        self.inverse = np.linalg.inv(self.matrix)

    def to_map(self, metres: np.ndarray | Sequence[Sequence[float]]) -> np.ndarray:
        return apply_homography(self.matrix, metres)

    def to_ground(self, map_pixels: np.ndarray | Sequence[Sequence[float]]) -> np.ndarray:
        return apply_homography(self.inverse, map_pixels)

    def direction_on_map(self, vectors: np.ndarray) -> np.ndarray:
        """Ground vectors ``(N, 2)`` as ``(right, up)`` components on the map."""
        return np.asarray(vectors, dtype=np.float64).reshape(-1, 2) @ self.axes.T

    def cell_centres(self, cell_m: float) -> tuple[np.ndarray, np.ndarray]:
        """Ground coordinates ``(rows, cols, 2)`` of a grid of ``cell_m`` cells covering the map
        (row 0 at the top), and the map pixel size of one cell."""
        columns = max(1, int(np.ceil(self.width / (cell_m * self.pixels_per_m))))
        rows = max(1, int(np.ceil(self.height / (cell_m * self.pixels_per_m))))
        u = (np.arange(columns) + 0.5) * cell_m * self.pixels_per_m
        v = (np.arange(rows) + 0.5) * cell_m * self.pixels_per_m
        grid = np.stack(np.meshgrid(u, v), axis=-1).reshape(-1, 2)
        return self.to_ground(grid).reshape(rows, columns, 2), np.array([columns, rows])


def heading_name(right: float, up: float) -> str:
    """One of 8 directions on the map for a ``(right, up)`` vector: ``up``, ``up-right`` ..."""
    names = ["right", "up-right", "up", "up-left", "left", "down-left", "down", "down-right"]
    angle = np.degrees(np.arctan2(up, right)) % 360
    return names[int(((angle + 22.5) % 360) // 45)]


def map_bearing(right: float, up: float) -> float:
    """Direction of a ``(right, up)`` map vector in degrees, clockwise from map-up (0 = up,
    90 = right), like a compass whose north is the top of the map."""
    return float(np.degrees(np.arctan2(right, up)) % 360)


# --------------------------------------------------------------------------- density, distances


def density_grid(points: np.ndarray, cells: np.ndarray, sigma_m: float) -> np.ndarray:
    """People per square metre at every cell centre (``cells``: ``(..., 2)`` ground metres).

    Each person contributes a 2-D Gaussian of standard deviation ``sigma_m`` that integrates to
    exactly one person, so summing the grid times the cell area counts the people (minus what
    spills over the edges).
    """
    if sigma_m <= 0:
        raise ValueError("sigma_m must be positive")
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    cells = np.asarray(cells, dtype=np.float64)
    flat = cells.reshape(-1, 2)
    if len(points) == 0:
        return np.zeros(cells.shape[:-1])
    squared = ((flat[:, None, :] - points[None, :, :]) ** 2).sum(-1)
    values = np.exp(-squared / (2 * sigma_m**2)).sum(1) / (2 * np.pi * sigma_m**2)
    return values.reshape(cells.shape[:-1])


def local_density(points: np.ndarray, sigma_m: float) -> np.ndarray:
    """The density of :func:`density_grid` at each person's own position (themselves
    included, so one person alone reads ``1 / (2 pi sigma^2)``)."""
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    return density_grid(points, points, sigma_m) if len(points) else np.zeros(0)


def nearest_neighbours(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Distance to, and index of, each point's nearest other point (``inf`` / ``-1`` when
    alone)."""
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if len(points) < 2:
        return np.full(len(points), np.inf), np.full(len(points), -1)
    distances = np.linalg.norm(points[:, None] - points[None], axis=-1)
    np.fill_diagonal(distances, np.inf)
    index = distances.argmin(axis=1)
    return distances[np.arange(len(points)), index], index


def close_pairs(points: np.ndarray, threshold_m: float) -> list[tuple[int, int, float]]:
    """Every pair ``(i, j, distance)`` with ``i < j`` closer than ``threshold_m``."""
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if len(points) < 2:
        return []
    distances = np.linalg.norm(points[:, None] - points[None], axis=-1)
    rows, cols = np.nonzero(np.triu(distances < threshold_m, k=1))
    return [(int(i), int(j), float(distances[i, j])) for i, j in zip(rows, cols, strict=True)]


# --------------------------------------------------------------------------- walking speed


def fit_velocity(times: np.ndarray, positions: np.ndarray) -> np.ndarray:
    """Least-squares velocity ``(vx, vy)`` of ``positions`` (``(N, 2)``) over ``times`` (s).
    (Copied from projects/speed-estimation/logic.py.)"""
    times = np.asarray(times, dtype=np.float64)
    positions = np.asarray(positions, dtype=np.float64).reshape(-1, 2)
    centred = times - times.mean()
    denominator = float(centred @ centred)
    if len(times) < 2 or denominator <= 0:
        raise ValueError("need at least two samples at different times")
    return centred @ (positions - positions.mean(axis=0)) / denominator


@dataclass
class Walker:
    """Everything measured about one tracked person."""

    tracker_id: int
    times: list[float] = field(default_factory=list)
    positions: list[tuple[float, float]] = field(default_factory=list)
    velocities: list[tuple[float, float]] = field(default_factory=list)
    """Window velocity (m/s) at each sample, ``nan`` while the window is too short."""
    nearest: list[float] = field(default_factory=list)
    """Distance to the nearest other mapped person at each sample (``inf`` when alone)."""
    densities: list[float] = field(default_factory=list)
    """Local density (people/m2) at each sample."""


@dataclass(frozen=True)
class WalkerSummary:
    tracker_id: int
    first_time_s: float
    last_time_s: float
    samples: int
    distance_m: float
    """Net displacement from the first to the last mapped position."""
    speed_ms: float | None
    """Mean of the window speeds (``None`` when speeds are off or the track is too short)."""
    heading: str | None
    """Map direction of the net displacement (``None`` when the person hardly moved)."""
    bearing_deg: float | None
    min_distance_m: float | None
    """Smallest distance to the nearest person, after a running median over
    ``CrowdTracks.steady_seconds`` (a one-frame glitch - two boxes on one person, a misplaced
    feet point - does not count)."""
    seconds_within: float
    """Time spent closer than the proximity threshold to someone."""
    mean_density: float


class CrowdTracks:
    """Collects the ground positions of tracked people and turns them into walking speeds,
    headings and proximity statistics.

    Args:
        window_seconds: Each velocity is a least-squares straight-line fit of the position
            over this long (the feet point sways with every step; a fit over about one step
            cycle smooths it).
        min_window_fraction: A velocity needs samples spanning at least this part of the
            window.
        proximity_m: "Close" means nearer than this to someone.
        moving_ms: Below this a person counts as standing (no heading).
        frame_seconds: Duration of one frame, used for the time spent close to someone.
        steady_seconds: The closest distance of a person is taken after a running median
            of their nearest-neighbour distance over this long.
    """

    def __init__(self, *, window_seconds: float = 1.0, min_window_fraction: float = 0.6,
                 proximity_m: float = 1.0, moving_ms: float = 0.3,
                 frame_seconds: float = 0.04, steady_seconds: float = 0.5) -> None:
        if window_seconds <= 0 or frame_seconds <= 0:
            raise ValueError("window_seconds and frame_seconds must be positive")
        self.window = float(window_seconds)
        self.min_span = float(window_seconds) * float(min_window_fraction)
        self.proximity_m = float(proximity_m)
        self.moving_ms = float(moving_ms)
        self.frame_seconds = float(frame_seconds)
        self.steady_samples = max(1, round(steady_seconds / frame_seconds))
        self.walkers: dict[int, Walker] = {}

    def update(self, time_s: float, tracker_ids: Sequence[int], positions: np.ndarray,
               nearest: Sequence[float], densities: Sequence[float]) -> np.ndarray:
        """Record one frame of mapped people; returns their current velocities ``(N, 2)``
        (``nan`` rows while unknown)."""
        positions = np.asarray(positions, dtype=np.float64).reshape(-1, 2)
        velocities = np.full((len(positions), 2), np.nan)
        for index, tracker_id in enumerate(tracker_ids):
            walker = self.walkers.setdefault(int(tracker_id), Walker(int(tracker_id)))
            walker.times.append(float(time_s))
            walker.positions.append((float(positions[index, 0]), float(positions[index, 1])))
            walker.nearest.append(float(nearest[index]))
            walker.densities.append(float(densities[index]))
            velocity = self._window_velocity(walker)
            walker.velocities.append((float(velocity[0]), float(velocity[1])))
            velocities[index] = velocity
        return velocities

    def _window_velocity(self, walker: Walker) -> np.ndarray:
        now = walker.times[-1]
        start = len(walker.times) - 1
        while start > 0 and walker.times[start - 1] >= now - self.window - 1e-9:
            start -= 1
        times = np.asarray(walker.times[start:])
        if len(times) < 3 or now - times[0] < self.min_span - 1e-9:
            return np.full(2, np.nan)
        return fit_velocity(times, np.asarray(walker.positions[start:]))

    def summary(self, walker: Walker, axes: np.ndarray | None = None,
                speeds: bool = True) -> WalkerSummary:
        """Per-person result. ``axes`` (map right/up as ground unit vectors, rows) turns the
        heading into map terms; without it the ground axes are used."""
        positions = np.asarray(walker.positions)
        displacement = positions[-1] - positions[0]
        velocities = np.asarray(walker.velocities)
        valid = velocities[~np.isnan(velocities[:, 0])]
        speed = float(np.linalg.norm(valid, axis=1).mean()) if speeds and len(valid) else None
        heading = bearing = None
        duration = walker.times[-1] - walker.times[0]
        moving = duration > 0 and np.linalg.norm(displacement) / duration >= self.moving_ms
        if speeds and moving:
            right, up = displacement @ (np.eye(2) if axes is None else axes).T
            heading, bearing = heading_name(right, up), map_bearing(right, up)
        nearest = np.asarray(walker.nearest)
        steady = running_median(nearest, self.steady_samples)
        finite = steady[np.isfinite(steady)]
        return WalkerSummary(
            tracker_id=walker.tracker_id,
            first_time_s=walker.times[0],
            last_time_s=walker.times[-1],
            samples=len(walker.times),
            distance_m=float(np.linalg.norm(displacement)),
            speed_ms=speed,
            heading=heading,
            bearing_deg=bearing,
            min_distance_m=float(finite.min()) if len(finite) else None,
            seconds_within=float((nearest < self.proximity_m).sum() * self.frame_seconds),
            mean_density=float(np.mean(walker.densities)),
        )

    def summaries(self, *, min_seconds: float = 0.0, axes: np.ndarray | None = None,
                  speeds: bool = True) -> list[WalkerSummary]:
        """Every person mapped for at least ``min_seconds``, in order of first appearance."""
        kept = [w for w in self.walkers.values()
                if w.times[-1] - w.times[0] >= min_seconds - 1e-9]
        return sorted((self.summary(w, axes, speeds) for w in kept),
                      key=lambda s: (s.first_time_s, s.tracker_id))


def running_median(values: np.ndarray, size: int) -> np.ndarray:
    """Median of every ``size`` consecutive values (``inf`` counts as large); a series
    shorter than ``size`` gives its overall median."""
    values = np.asarray(values, dtype=np.float64)
    if len(values) == 0 or size <= 1:
        return values
    if len(values) < size:
        return np.array([np.median(values)])
    return np.median(np.lib.stride_tricks.sliding_window_view(values, size), axis=1)


def flow_table(people: Sequence[WalkerSummary]) -> list[dict]:
    """People and their mean speed per map direction, most common direction first."""
    groups: dict[str, list[float]] = {}
    for person in people:
        if person.heading is not None and person.speed_ms is not None:
            groups.setdefault(person.heading, []).append(person.speed_ms)
    total = sum(len(v) for v in groups.values())
    rows = [{"direction": name, "people": len(speeds),
             "share": round(len(speeds) / total, 3) if total else 0.0,
             "mean_speed_ms": round(float(np.mean(speeds)), 2),
             "median_speed_ms": round(float(np.median(speeds)), 2)}
            for name, speeds in groups.items()]
    return sorted(rows, key=lambda row: (-row["people"], row["direction"]))


# --------------------------------------------------------------------------- camera motion


class CameraMotion:
    """Registers each frame to the first one (the reference) with a homography, so that a
    camera that drifts or sways a little keeps its calibration.

    Corners are picked once on the reference, away from people; on every frame they are
    followed with pyramidal Lucas-Kanade optical flow straight from the reference (starting
    from where the previous frame's homography puts them), and a homography is fitted to the
    matches with MAGSAC++ (OpenCV's robust successor of RANSAC). Registering to the
    reference, not frame to frame, means errors do not add up over time. Corners covered by
    people who walk over them become outliers.

    Args:
        scale: Work on frames resized by this factor (faster; corners are still sub-pixel).
        max_corners: Corners picked on the reference.
        min_inliers: Below this many inliers the frame keeps the previous homography.
        ransac_px: Inlier threshold, in pixels of the full frame.
    """

    def __init__(self, scale: float = 0.5, max_corners: int = 600, min_inliers: int = 40,
                 ransac_px: float = 2.0) -> None:
        if not 0 < scale <= 1:
            raise ValueError("scale must be in (0, 1]")
        self.scale = float(scale)
        self.max_corners = int(max_corners)
        self.min_inliers = int(min_inliers)
        self.ransac_px = float(ransac_px)
        self.reset()

    def reset(self) -> None:
        self.reference: np.ndarray | None = None
        self.corners: np.ndarray | None = None
        self.matrix = np.eye(3)
        """Current frame -> reference frame, in full-frame pixels."""
        self.inliers = 0
        self.failures = 0

    def _grey(self, frame: np.ndarray) -> np.ndarray:
        grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        if self.scale == 1:
            return grey
        return cv2.resize(grey, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA)

    def _free_mask(self, shape: tuple[int, int], boxes: np.ndarray) -> np.ndarray:
        """255 where corners may be picked: not on (slightly enlarged) people boxes."""
        mask = np.full(shape, 255, np.uint8)
        pad = 4
        for x0, y0, x1, y1 in np.asarray(boxes, dtype=np.float64).reshape(-1, 4) * self.scale:
            cv2.rectangle(mask, (int(x0) - pad, int(y0) - pad), (int(x1) + pad, int(y1) + pad),
                          0, -1)
        return mask

    def update(self, frame: np.ndarray, people_boxes: np.ndarray | None = None) -> np.ndarray:
        """Homography mapping this frame's pixels to the reference frame's pixels."""
        boxes = np.zeros((0, 4)) if people_boxes is None else people_boxes
        grey = self._grey(frame)
        if self.reference is None:
            self.reference = grey
            self.corners = cv2.goodFeaturesToTrack(
                grey, self.max_corners, 0.01, 8, mask=self._free_mask(grey.shape, boxes),
                blockSize=7)
            self.matrix = np.eye(3)
            return self.matrix
        if self.corners is None or len(self.corners) < self.min_inliers:
            self.failures += 1
            return self.matrix
        to_small = np.diag([self.scale, self.scale, 1.0])
        current_to_reference = to_small @ self.matrix @ np.linalg.inv(to_small)
        guess = apply_homography(np.linalg.inv(current_to_reference),
                                 self.corners.reshape(-1, 2)).astype(np.float32).reshape(-1, 1, 2)
        found, status, _ = cv2.calcOpticalFlowPyrLK(
            self.reference, grey, self.corners, guess.copy(), winSize=(15, 15), maxLevel=2,
            flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
        ok = status.ravel() == 1
        if ok.sum() >= self.min_inliers:
            matrix, inliers = cv2.findHomography(found.reshape(-1, 2)[ok],
                                                 self.corners.reshape(-1, 2)[ok],
                                                 cv2.USAC_MAGSAC, self.ransac_px * self.scale)
            count = 0 if inliers is None else int(inliers.sum())
            if matrix is not None and count >= self.min_inliers:
                self.matrix = np.linalg.inv(to_small) @ matrix @ to_small
                self.matrix /= self.matrix[2, 2]
                self.inliers = count
                return self.matrix
        self.failures += 1
        return self.matrix

    def shift_px(self, width: int, height: int) -> float:
        """How far the current frame's centre has moved from the reference, in pixels."""
        centre = np.array([[width / 2, height / 2]])
        return float(np.linalg.norm(apply_homography(self.matrix, centre) - centre))
