"""Crowd map: segment people -> track -> register each frame to the first one (camera motion)
-> map every person's feet to metres on the ground -> density, distances, walking speeds, and a
live top-down map beside the video.

Everything heavy lives in ``core``; the numbers are decided in ``logic.py``. This file wires the
blocks together and decides what the outputs look like.
"""

from __future__ import annotations

import json
from pathlib import Path

import backend  # noqa: F401  (registers the "yolo-seg-boxes" backend with core.models)
import cv2
import numpy as np
from logic import (
    CameraMotion,
    CrowdTracks,
    GroundPlane,
    MapView,
    StatureModel,
    apply_homography,
    close_pairs,
    density_grid,
    feet_points,
    flow_table,
    inside_polygon,
    local_density,
    nearest_neighbours,
    polygon_area,
)
from pydantic import Field, model_validator

from core.annotate import BLACK, FONT, WHITE, YELLOW, PanelAnchor, draw_panel
from core.config import (
    Point2,
    PolygonConfig,
    ProjectConfig,
    StrictModel,
    Units,
    scale_points,
)
from core.models import Segmenter, build_segmenter
from core.runner import write_table
from core.tracking import Tracker
from core.video import VideoInfo

CLOSE_COLOUR = (60, 60, 235)      # BGR red: within the proximity distance of someone
FREE_COLOUR = (90, 220, 90)       # BGR green: nobody that close
UNMAPPED_COLOUR = (170, 170, 170)  # tracked but not mapped (outside the area, at the border)
AREA_COLOUR = (230, 230, 230)
PEOPLE_COLUMNS = ("tracker_id", "first_time_s", "last_time_s", "seconds_mapped", "samples",
                  "distance_m", "speed_ms", "heading", "bearing_deg", "min_distance_m",
                  "seconds_close", "mean_density_pm2")
FRAME_COLUMNS = ("time_s", "people", "visible_area_m2", "density_mean_pm2", "density_peak_pm2",
                 "people_close", "close_pairs", "median_spacing_m", "walking",
                 "median_speed_ms")


class CalibrationConfig(StrictModel):
    """A rectangle on the ground of the first frame: 4 image points and its real size."""

    points: list[Point2] = Field(min_length=4, max_length=4)
    """Corners in order around the rectangle."""
    units: Units = "relative"
    width_m: float = Field(gt=0)
    """Real distance between points 1-2 (and 3-4), in metres."""
    length_m: float = Field(gt=0)
    """Real distance between points 2-3 (and 4-1), in metres."""

    @model_validator(mode="after")
    def _validate(self) -> CalibrationConfig:
        if self.units == "relative":
            for x, y in self.points:
                if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
                    raise ValueError(f"relative calibration points must be within [0, 1], got "
                                     f"({x}, {y}); set units: pixel to use pixels")
        return self

    def to_pixels(self, width: int, height: int) -> np.ndarray:
        return scale_points(self.points, self.units, width, height)

    def plane(self, width: int, height: int) -> GroundPlane:
        return GroundPlane(self.to_pixels(width, height), self.width_m, self.length_m)


class MotionConfig(StrictModel):
    """Camera-motion compensation (see ``logic.CameraMotion``)."""

    compensate: bool = True
    """Register every frame to the first one; turn off for a camera that is bolted down."""
    scale: float = Field(0.5, gt=0, le=1)
    max_corners: int = Field(600, ge=20)
    min_inliers: int = Field(40, ge=8)


class DensityConfig(StrictModel):
    sigma_m: float = Field(0.7, gt=0)
    """Each person is spread as a Gaussian of this standard deviation (metres)."""
    cell_m: float = Field(0.25, gt=0)
    """Grid cell of the density map."""
    scale_max_pm2: float = Field(1.5, gt=0)
    """Top of the colour scale, people per square metre."""


class SpeedConfig(StrictModel):
    enabled: bool = True
    """Walking speeds and flow directions. Only meaningful if the video plays in real time:
    turn it off for a time-lapse or a slow-motion clip."""
    window_seconds: float = Field(1.0, gt=0)
    """Each velocity is a straight-line fit of the position over this long."""
    moving_ms: float = Field(0.3, ge=0)
    """Slower than this (net, over the whole track) = standing: no heading."""
    min_track_seconds: float = Field(1.0, ge=0)
    """People mapped for less than this are left out of the per-person table."""


class MapConfig(StrictModel):
    pixels_per_m: float | None = Field(None, gt=0)
    """Map scale; ``null`` fits the map to the video's height."""
    max_width_ratio: float = Field(1.5, gt=0)
    """The map is at most this many times as wide as the video."""
    grid_m: float = Field(1.0, gt=0)
    show_flow: bool = True
    """Draw each walker's velocity as an arrow (where they will be in one second)."""
    background_every: int = Field(5, ge=1)
    """Update the map's ground picture (people masked out) every this many frames."""


class CrowdMapConfig(ProjectConfig):
    """``config.yaml`` schema: the shared project fields plus calibration and crowd settings."""

    calibration: CalibrationConfig
    area: PolygonConfig | None = None
    """Region of the first frame that is mapped; ``null`` = the whole first frame."""
    border_px: int = Field(3, ge=0)
    """Boxes this close to the left, right or bottom edge are not mapped: their bottom edge is
    the frame's, not the feet."""
    occluded_feet_ratio: float | None = Field(0.75, gt=0, le=1)
    """A box shorter than this part of a typical standing person's box at that spot has its
    legs hidden: its feet are put one typical height below its top. ``null`` = always use the
    box bottom."""
    stature_confidence: float = Field(0.5, ge=0, le=1)
    """Boxes at least this confident (and not cut by an edge) teach the typical height."""
    motion: MotionConfig = Field(default_factory=MotionConfig)
    proximity_m: float = Field(1.0, gt=0)
    """"Close" means nearer than this to someone (feet to feet)."""
    density: DensityConfig = Field(default_factory=DensityConfig)
    speed: SpeedConfig = Field(default_factory=SpeedConfig)
    map: MapConfig = Field(default_factory=MapConfig)
    panel: PanelAnchor = "top-left"


def touches_side_or_bottom(xyxy: np.ndarray, width: int, height: int,
                           margin: float) -> np.ndarray:
    """Boxes cut by the left, right or bottom edge. A box cut at the top (a head outside the
    picture) still shows the feet."""
    boxes = np.asarray(xyxy, dtype=np.float64).reshape(-1, 4)
    return ((boxes[:, 0] <= margin) | (boxes[:, 2] >= width - 1 - margin)
            | (boxes[:, 3] >= height - 1 - margin))


def _convex(polygon: np.ndarray) -> bool:
    return bool(cv2.isContourConvex(np.asarray(polygon, np.float32).reshape(-1, 1, 2)))


class CrowdMapPipeline:
    """Implements ``core.runner.FramePipeline``."""

    def __init__(self, config: CrowdMapConfig, segmenter: Segmenter | None = None) -> None:
        self.config = config
        self.segmenter = segmenter or build_segmenter(config.model)

    # ------------------------------------------------------------------ set-up

    def start(self, info: VideoInfo) -> None:
        self.info = info
        width, height = info.width, info.height
        config = self.config
        self.plane = config.calibration.plane(width, height)
        frame_polygon = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1],
                                  [0, height - 1]], dtype=np.float64)
        self.area_px = (frame_polygon if config.area is None
                        else config.area.to_pixels(width, height, exact=True))
        if not self.plane.visible(self.area_px).all():
            raise ValueError("part of the mapped area lies above the horizon of the calibrated "
                             "ground plane; draw the area on the ground only")
        self.area_ground = self.plane.to_ground(self.area_px)
        self.area_m2 = polygon_area(self.area_ground)
        self.motion = (CameraMotion(config.motion.scale, config.motion.max_corners,
                                    config.motion.min_inliers)
                       if config.motion.compensate else None)
        self.tracker = Tracker(info.fps, config.tracker)
        self.stature = StatureModel(height)
        self.estimated_feet = 0
        self.mapped_positions = 0
        self.tracks = CrowdTracks(window_seconds=config.speed.window_seconds,
                                  proximity_m=config.proximity_m,
                                  moving_ms=config.speed.moving_ms, frame_seconds=1 / info.fps)
        self._set_up_map(width, height)
        self.frames: list[dict] = []
        self.max_shift_px = 0.0
        self.dot = max(3, round(min(width, height) / 180))
        self.text_scale = max(0.4, min(width, height) / 720 * 0.6)  # core.annotate.text_scale

    def _set_up_map(self, width: int, height: int) -> None:
        settings = self.config.map
        probe = MapView(self.plane, self.area_ground, (width / 2, height / 2), 1.0)
        extent = probe.high - probe.low  # metres, map orientation
        ppm = settings.pixels_per_m or height / extent[1]
        ppm = min(ppm, settings.max_width_ratio * width / extent[0])
        self.map = MapView(self.plane, self.area_ground, (width / 2, height / 2), ppm)
        self.map_height = max(height, self.map.height)
        self.cells, cell_count = self.map.cell_centres(self.config.density.cell_m)
        self.cell_count = cell_count  # (columns, rows)
        self.density_sum = np.zeros(self.cells.shape[:2])
        self.density_seen = np.zeros(self.cells.shape[:2])
        self.background_sum = np.zeros((self.map.height, self.map.width, 3), np.float32)
        self.background_weight = np.zeros((self.map.height, self.map.width), np.float32)
        self.background_painted = False
        self._background: np.ndarray | None = None  # cached map_background(), dimmed
        self.ground_to_map_px = self.map.matrix @ self.plane.matrix  # reference px -> map px

    # ------------------------------------------------------------------ per frame

    def process(self, frame: np.ndarray, index: int) -> np.ndarray:
        config = self.config
        height, width = frame.shape[:2]
        time_s = index / self.info.fps
        detections = self.segmenter.predict(frame)
        tracked = self.tracker.update(detections)
        to_reference = (self.motion.update(frame, detections.xyxy) if self.motion is not None
                        else np.eye(3))
        if self.motion is not None:
            self.max_shift_px = max(self.max_shift_px, self.motion.shift_px(width, height))
        visible = self._visible_polygon(to_reference, width, height)

        if len(detections):
            complete = ((detections.confidence >= config.stature_confidence)
                        & ~touches_side_or_bottom(detections.xyxy, width, height,
                                                  config.border_px)
                        & (detections.xyxy[:, 1] > config.border_px))
            self.stature.update(detections.xyxy, complete)
        feet, estimated = feet_points(tracked.xyxy if len(tracked) else np.zeros((0, 4)),
                                      self.stature, config.occluded_feet_ratio,
                                      config.border_px)
        reference = apply_homography(to_reference, feet)
        mapped = ~touches_side_or_bottom(tracked.xyxy, width, height, config.border_px) \
            if len(tracked) else np.zeros(0, dtype=bool)
        if len(tracked):
            mapped &= inside_polygon(reference, visible) & self.plane.visible(reference)
        ids = tracked.tracker_id[mapped] if len(tracked) else np.zeros(0, dtype=int)
        ground = self.plane.to_ground(reference[mapped])
        self.mapped_positions += int(mapped.sum())
        self.estimated_feet += int((estimated & mapped).sum())

        spacing, _ = nearest_neighbours(ground)
        densities = local_density(ground, config.density.sigma_m)
        velocities = self.tracks.update(time_s, ids, ground, spacing, densities)
        if not config.speed.enabled:
            velocities[:] = np.nan
        pairs = close_pairs(ground, config.proximity_m)
        grid = density_grid(ground, self.cells, config.density.sigma_m)
        in_view = self._cells_in_view(visible)
        self.density_sum += grid * in_view
        self.density_seen += in_view
        self._record(time_s, ground, spacing, pairs, grid, in_view, visible, velocities)
        if index % self.config.map.background_every == 0 or not self.background_painted:
            self._update_background(frame, detections.xyxy, to_reference)

        close = spacing < config.proximity_m
        scene = self._draw_video(frame.copy(), to_reference, feet, mapped, estimated, close,
                                 pairs)
        self._draw_panel(scene, time_s)
        board = self._draw_map(ground, close, pairs, velocities, grid, in_view)
        return self._side_by_side(scene, board)

    def _visible_polygon(self, to_reference: np.ndarray, width: int, height: int) -> np.ndarray:
        """The mapped area, cut to what the current frame shows (reference pixels)."""
        if self.motion is None:
            return self.area_px
        margin = self.config.border_px
        corners = np.array([[margin, 0], [width - 1 - margin, 0],
                            [width - 1 - margin, height - 1 - margin],
                            [margin, height - 1 - margin]], dtype=np.float64)
        view = apply_homography(to_reference, corners)
        if not (_convex(view) and _convex(self.area_px)):
            return self.area_px
        area, polygon = cv2.intersectConvexConvex(self.area_px.astype(np.float32),
                                                  view.astype(np.float32))
        if polygon is None or area <= 0:
            return self.area_px[:0]
        return polygon.reshape(-1, 2).astype(np.float64)

    def _cells_in_view(self, visible: np.ndarray) -> np.ndarray:
        """Which density cells lie in the visible part of the area (rasterised in cell units)."""
        columns, rows = self.cell_count
        mask = np.zeros((rows, columns), np.uint8)
        if len(visible) >= 3:
            on_map = apply_homography(self.ground_to_map_px, visible)
            cell_px = self.config.density.cell_m * self.map.pixels_per_m
            cv2.fillPoly(mask, [np.rint(on_map / cell_px - 0.5).astype(np.int32)], 1)
        return mask.astype(bool)

    def _record(self, time_s: float, ground: np.ndarray, spacing: np.ndarray, pairs: list,
                grid: np.ndarray, in_view: np.ndarray, visible: np.ndarray,
                velocities: np.ndarray) -> None:
        visible_m2 = (polygon_area(self.plane.to_ground(visible)) if len(visible) >= 3
                      else 0.0)
        speeds = np.linalg.norm(velocities, axis=1) if len(velocities) else np.zeros(0)
        speeds = speeds[~np.isnan(speeds)]
        walking = speeds[speeds >= self.config.speed.moving_ms]
        finite = spacing[np.isfinite(spacing)]
        self.frames.append({
            "time_s": round(time_s, 3),
            "people": int(len(ground)),
            "visible_area_m2": round(visible_m2, 1),
            "density_mean_pm2": round(len(ground) / visible_m2, 3) if visible_m2 > 0 else None,
            "density_peak_pm2": round(float(grid[in_view].max()), 3) if in_view.any() else 0.0,
            "people_close": int((spacing < self.config.proximity_m).sum()),
            "close_pairs": len(pairs),
            "median_spacing_m": round(float(np.median(finite)), 2) if len(finite) else None,
            "walking": int(len(walking)) if self.config.speed.enabled else None,
            "median_speed_ms": (round(float(np.median(walking)), 2)
                                if self.config.speed.enabled and len(walking) else None),
        })

    def _update_background(self, frame: np.ndarray, boxes: np.ndarray,
                           to_reference: np.ndarray) -> None:
        """Paint the ground into the map picture, leaving out the people."""
        matrix = self.ground_to_map_px @ to_reference
        size = (self.map.width, self.map.height)
        warped = cv2.warpPerspective(frame, matrix, size, flags=cv2.INTER_LINEAR)
        self.background_painted = True
        free = np.full(frame.shape[:2], 255, np.uint8)
        for x0, y0, x1, y1 in np.asarray(boxes, dtype=np.float64).reshape(-1, 4):
            cv2.rectangle(free, (int(x0) - 2, int(y0) - 2), (int(x1) + 2, int(y1) + 2), 0, -1)
        weight = cv2.warpPerspective(free, matrix, size, flags=cv2.INTER_NEAREST) > 0
        self.background_sum[weight] += warped[weight]
        self.background_weight[weight] += 1
        self._background = None

    # ------------------------------------------------------------------ drawing: video

    def _draw_video(self, scene: np.ndarray, to_reference: np.ndarray, feet: np.ndarray,
                    mapped: np.ndarray, estimated: np.ndarray, close: np.ndarray,
                    pairs: list) -> np.ndarray:
        """Area, calibration rectangle, close pairs and a dot on every feet point (a ring
        where the feet were estimated from the head)."""
        from_reference = np.linalg.inv(to_reference)
        thickness = max(1, round(min(scene.shape[:2]) / 480))
        if self.config.area is not None:
            area = np.rint(apply_homography(from_reference, self.area_px)).astype(np.int32)
            cv2.polylines(scene, [area], True, AREA_COLOUR, thickness + 1, cv2.LINE_AA)
        quad = np.rint(apply_homography(from_reference, self.plane.image_points)).astype(np.int32)
        cv2.polylines(scene, [quad], True, YELLOW, thickness + 1, cv2.LINE_AA)
        points = feet[mapped]
        for i, j, _ in pairs:
            a = tuple(int(v) for v in np.rint(points[i]))
            b = tuple(int(v) for v in np.rint(points[j]))
            cv2.line(scene, a, b, CLOSE_COLOUR, thickness + 1, cv2.LINE_AA)
        for point in feet[~mapped]:
            cv2.circle(scene, tuple(int(v) for v in np.rint(point)), self.dot - 1,
                       UNMAPPED_COLOUR, -1, cv2.LINE_AA)
        for point, is_close, guessed in zip(points, close, estimated[mapped], strict=True):
            centre = tuple(int(v) for v in np.rint(point))
            colour = CLOSE_COLOUR if is_close else FREE_COLOUR
            cv2.circle(scene, centre, self.dot + 2, BLACK, -1, cv2.LINE_AA)
            if guessed:
                cv2.circle(scene, centre, self.dot, colour, 2, cv2.LINE_AA)
            else:
                cv2.circle(scene, centre, self.dot, colour, -1, cv2.LINE_AA)
        return scene

    def _draw_panel(self, scene: np.ndarray, time_s: float) -> None:
        row = self.frames[-1]
        people = row["people"]
        rows = [
            ["people mapped", people],
            ["density, mean", "-" if row["density_mean_pm2"] is None
             else f"{row['density_mean_pm2']:.2f} /m2"],
            ["density, peak", f"{row['density_peak_pm2']:.2f} /m2"],
            [f"within {self.config.proximity_m:g} m", f"{row['people_close']}"
             + (f" ({100 * row['people_close'] / people:.0f}%)" if people else "")],
            ["median spacing", "-" if row["median_spacing_m"] is None
             else f"{row['median_spacing_m']:.2f} m"],
        ]
        if self.config.speed.enabled:
            rows.append(["walking speed", "-" if row["median_speed_ms"] is None
                         else f"{row['median_speed_ms']:.2f} m/s"])
        draw_panel(scene, rows, title=f"Crowd   t = {time_s:.1f} s", anchor=self.config.panel)

    # ------------------------------------------------------------------ drawing: map

    def map_background(self) -> np.ndarray:
        """The ground seen from above with the people left out: the mean of the frames
        painted so far where nobody stood, and where somebody always stood, filled in from
        around (inpainting, at half resolution)."""
        known = self.background_weight > 0
        picture = np.zeros((self.map.height, self.map.width, 3), np.uint8)
        picture[known] = (self.background_sum[known]
                          / self.background_weight[known][:, None]).astype(np.uint8)
        area = np.rint(self.map.to_map(self.area_ground)).astype(np.int32)
        inside = np.zeros(picture.shape[:2], np.uint8)
        cv2.fillPoly(inside, [area], 255)
        holes = ((inside > 0) & ~known).astype(np.uint8) * 255
        if holes.any() and known.any():
            small = cv2.resize(picture, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
            small_holes = cv2.resize(holes, (small.shape[1], small.shape[0]),
                                     interpolation=cv2.INTER_NEAREST)
            filled = cv2.resize(cv2.inpaint(small, small_holes, 5, cv2.INPAINT_TELEA),
                                (picture.shape[1], picture.shape[0]),
                                interpolation=cv2.INTER_LINEAR)
            picture[holes > 0] = filled[holes > 0]
        picture[inside == 0] = 0
        return picture

    def _density_overlay(self, board: np.ndarray, grid: np.ndarray, in_view: np.ndarray,
                         max_opacity: float = 0.65) -> None:
        """Blend the density grid over the map, in place: opacity grows with the density, and
        cells with (almost) nobody stay untouched."""
        values = (np.clip(grid / self.config.density.scale_max_pm2, 0, 1) * in_view)
        if not (values > 0.02).any():
            return
        cell_px = self.config.density.cell_m * self.map.pixels_per_m
        full = (round(self.cell_count[0] * cell_px), round(self.cell_count[1] * cell_px))
        values = cv2.resize(values.astype(np.float32), full, interpolation=cv2.INTER_LINEAR)
        padded = np.zeros(board.shape[:2], np.float32)
        rows, cols = min(values.shape[0], padded.shape[0]), min(values.shape[1], padded.shape[1])
        padded[:rows, :cols] = values[:rows, :cols]
        alpha = np.where(padded > 0.02, padded * max_opacity + 0.15, 0).astype(np.float32)
        colours = cv2.applyColorMap(np.rint(padded * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
        alpha = cv2.merge([alpha, alpha, alpha])
        blended = cv2.add(cv2.multiply(board.astype(np.float32), 1 - alpha),
                          cv2.multiply(colours.astype(np.float32), alpha))
        board[:] = np.clip(blended + 0.5, 0, 255).astype(np.uint8)

    def _draw_grid(self, board: np.ndarray) -> None:
        """Lines every ``grid_m`` metres in the map's own axes, stronger every 5."""
        step = self.config.map.grid_m
        ppm = self.map.pixels_per_m
        for axis, size in ((0, board.shape[1]), (1, board.shape[0])):
            count = int(size / (step * ppm)) + 1
            for k in range(count + 1):
                position = round(k * step * ppm)
                strong = k * step % 5 < 1e-9
                colour = (110, 110, 110) if strong else (70, 70, 70)
                if axis == 0:
                    cv2.line(board, (position, 0), (position, board.shape[0] - 1), colour, 1)
                else:
                    cv2.line(board, (0, position), (board.shape[1] - 1, position), colour, 1)

    def _draw_map(self, ground: np.ndarray, close: np.ndarray, pairs: list,
                  velocities: np.ndarray, grid: np.ndarray, in_view: np.ndarray) -> np.ndarray:
        if self._background is None:
            self._background = cv2.convertScaleAbs(self.map_background(), alpha=0.55)
            self._draw_grid(self._background)
        board = self._background.copy()
        self._density_overlay(board, grid, in_view)
        area = np.rint(self.map.to_map(self.area_ground)).astype(np.int32)
        cv2.polylines(board, [area], True, AREA_COLOUR, 1, cv2.LINE_AA)
        quad = np.rint(self.map.to_map(self.plane.world_points)).astype(np.int32)
        cv2.polylines(board, [quad], True, YELLOW, 2, cv2.LINE_AA)
        points = self.map.to_map(ground)
        for i, j, _ in pairs:
            cv2.line(board, tuple(int(v) for v in np.rint(points[i])),
                     tuple(int(v) for v in np.rint(points[j])), CLOSE_COLOUR, 2, cv2.LINE_AA)
        radius = max(3, round(0.2 * self.map.pixels_per_m))  # a 0.4 m wide dot
        if self.config.map.show_flow and self.config.speed.enabled:
            ahead = self.map.to_map(ground + np.nan_to_num(velocities))  # one second ahead
            for start, end, velocity in zip(points, ahead, velocities, strict=True):
                if np.isnan(velocity[0]) or np.hypot(*velocity) < self.config.speed.moving_ms:
                    continue
                cv2.arrowedLine(board, tuple(int(v) for v in np.rint(start)),
                                tuple(int(v) for v in np.rint(end)), WHITE, 1, cv2.LINE_AA,
                                tipLength=0.25)
        for point, is_close in zip(points, close, strict=True):
            centre = tuple(int(v) for v in np.rint(point))
            cv2.circle(board, centre, radius + 1, BLACK, -1, cv2.LINE_AA)
            cv2.circle(board, centre, radius, CLOSE_COLOUR if is_close else FREE_COLOUR, -1,
                       cv2.LINE_AA)
        return board

    def _legend(self, board: np.ndarray, scale_max: float | None = None,
                note: str | None = None) -> None:
        """Title bar on top; density colour bar and a 5 m scale bar along the bottom."""
        scale_max = self.config.density.scale_max_pm2 if scale_max is None else scale_max
        scale = self.text_scale * 0.8
        thickness = max(1, round(scale * 1.6))
        height, width = board.shape[:2]
        pad = round(10 * scale)
        lines = [f"Top-down map, {self.config.map.grid_m:g} m grid" + (f", {note}" if note
                                                                       else "")]
        (_, text_h), _ = cv2.getTextSize("Ag", FONT, scale, thickness)
        cv2.rectangle(board, (0, 0), (width, text_h + 2 * pad), (25, 25, 25), -1)
        cv2.putText(board, lines[0], (pad, text_h + pad), FONT, scale, WHITE, thickness,
                    cv2.LINE_AA)
        # density colour bar and 5 m scale bar along the bottom
        bar_w, bar_h = round(width * 0.45), max(8, round(height * 0.012))
        y1 = height - pad
        y0 = y1 - bar_h
        ramp = np.linspace(0, 255, bar_w).astype(np.uint8)[None, :].repeat(bar_h, axis=0)
        board[y0:y1, pad:pad + bar_w] = cv2.applyColorMap(ramp, cv2.COLORMAP_INFERNO)
        caption = f"density 0 - {scale_max:g} people/m2"
        cv2.rectangle(board, (0, y0 - text_h - 2 * pad), (width, height), (25, 25, 25), -1)
        board[y0:y1, pad:pad + bar_w] = cv2.applyColorMap(ramp, cv2.COLORMAP_INFERNO)
        cv2.putText(board, caption, (pad, y0 - pad), FONT, scale, WHITE, thickness, cv2.LINE_AA)
        five = round(5 * self.map.pixels_per_m)
        x1 = width - pad
        x0 = max(pad + bar_w + pad, x1 - five)
        cv2.line(board, (x0, y1 - bar_h // 2), (x1, y1 - bar_h // 2), WHITE, 2)
        for x in (x0, x1):
            cv2.line(board, (x, y0), (x, y1), WHITE, 2)
        label = "5 m" if x1 - x0 == five else f"{(x1 - x0) / self.map.pixels_per_m:.1f} m"
        (label_w, _), _ = cv2.getTextSize(label, FONT, scale, thickness)
        cv2.putText(board, label, (x1 - label_w, y0 - pad), FONT, scale, WHITE, thickness,
                    cv2.LINE_AA)

    def _side_by_side(self, scene: np.ndarray, board: np.ndarray) -> np.ndarray:
        height = scene.shape[0]
        canvas = np.full((max(height, self.map_height), board.shape[1], 3), 25, np.uint8)
        top = (canvas.shape[0] - board.shape[0]) // 2
        canvas[top:top + board.shape[0]] = board
        self._legend(canvas)
        if canvas.shape[0] != height:
            canvas = cv2.resize(canvas, (round(canvas.shape[1] * height / canvas.shape[0]),
                                         height), interpolation=cv2.INTER_AREA)
        separator = np.full((height, 4, 3), 255, np.uint8)
        return np.hstack([scene, separator, canvas])

    # ------------------------------------------------------------------ results

    def people(self) -> list:
        return self.tracks.summaries(min_seconds=self.config.speed.min_track_seconds,
                                     axes=self.map.axes, speeds=self.config.speed.enabled)

    def people_rows(self) -> list[dict]:
        rows = []
        for p in self.people():
            rows.append({
                "tracker_id": p.tracker_id,
                "first_time_s": round(p.first_time_s, 2),
                "last_time_s": round(p.last_time_s, 2),
                "seconds_mapped": round(p.last_time_s - p.first_time_s, 2),
                "samples": p.samples,
                "distance_m": round(p.distance_m, 2),
                "speed_ms": None if p.speed_ms is None else round(p.speed_ms, 2),
                "heading": p.heading,
                "bearing_deg": None if p.bearing_deg is None else round(p.bearing_deg),
                "min_distance_m": None if p.min_distance_m is None else round(p.min_distance_m,
                                                                              2),
                "seconds_close": round(p.seconds_within, 2),
                "mean_density_pm2": round(p.mean_density, 3),
            })
        return rows

    def _stats(self) -> dict:
        frames = self.frames
        people = np.array([f["people"] for f in frames]) if frames else np.zeros(0)
        close = np.array([f["people_close"] for f in frames]) if frames else np.zeros(0)
        means = [f["density_mean_pm2"] for f in frames if f["density_mean_pm2"] is not None]
        peaks = [f["density_peak_pm2"] for f in frames]
        spacing = [d for w in self.tracks.walkers.values() for d in w.nearest if np.isfinite(d)]
        persons = self.people()
        speeds = [p.speed_ms for p in persons if p.speed_ms is not None]
        walking = [p.speed_ms for p in persons
                   if p.speed_ms is not None and p.heading is not None]
        return {
            "people_mean": round(float(people.mean()), 1) if len(people) else 0.0,
            "people_peak": int(people.max()) if len(people) else 0,
            "density_mean_pm2": round(float(np.mean(means)), 3) if means else None,
            "density_peak_pm2": round(float(max(peaks)), 3) if peaks else 0.0,
            "share_close": round(float(close.sum() / people.sum()), 3) if people.sum() else 0.0,
            "median_spacing_m": round(float(np.median(spacing)), 2) if spacing else None,
            "people_tracked": len(persons),
            "speed_measured": len(speeds),
            "walking": len(walking),
            "median_walking_speed_ms": round(float(np.median(walking)), 2) if walking else None,
            "mean_walking_speed_ms": round(float(np.mean(walking)), 2) if walking else None,
        }

    def table(self) -> list[dict]:
        """A few headline numbers (the per-frame and per-person tables are extra CSV files)."""
        s = self._stats()
        d = self.config.proximity_m
        rows = [
            {"quantity": "people on the map, mean / peak",
             "value": f"{s['people_mean']:g} / {s['people_peak']}"},
            {"quantity": "mapped area, m2", "value": f"{self.area_m2:.0f}"},
            {"quantity": "density, mean / peak, people per m2",
             "value": f"{s['density_mean_pm2'] or 0:.2f} / {s['density_peak_pm2']:.2f}"},
            {"quantity": f"share of people within {d:g} m of someone",
             "value": f"{100 * s['share_close']:.0f} %"},
            {"quantity": "median distance to the nearest person, m",
             "value": "-" if s["median_spacing_m"] is None else f"{s['median_spacing_m']:.2f}"},
        ]
        if self.config.speed.enabled:
            flows = flow_table(self.people())
            rows.append({"quantity": "walkers measured, median speed m/s",
                         "value": f"{s['walking']}, " + (
                             "-" if s["median_walking_speed_ms"] is None
                             else f"{s['median_walking_speed_ms']:.2f}")})
            for flow in flows[:2]:
                rows.append({"quantity": f"flow towards map {flow['direction']}",
                             "value": f"{flow['people']} people, {flow['median_speed_ms']:.2f} "
                                      "m/s"})
        return rows

    def calibration_info(self) -> dict:
        calibration = self.config.calibration
        centre = (self.info.width / 2, self.info.height / 2)
        return {
            "reference": "first frame of the video; later frames are registered to it"
                         if self.motion is not None else "every frame (camera assumed fixed)",
            "frame_size": [self.info.width, self.info.height],
            "points": [list(p) for p in calibration.points],
            "units": calibration.units,
            "points_px": np.round(self.plane.image_points, 2).tolist(),
            "width_m": calibration.width_m,
            "length_m": calibration.length_m,
            "image_to_ground_homography": np.round(self.plane.matrix, 10).tolist(),
            "metres_per_pixel_at_centre": [round(v, 4)
                                           for v in self.plane.metres_per_pixel(centre)],
            "area_px": np.round(self.area_px, 1).tolist(),
            "area_ground_m": np.round(self.area_ground, 3).tolist(),
            "area_m2": round(self.area_m2, 1),
            "map": {"pixels_per_m": round(self.map.pixels_per_m, 3),
                    "right_axis": np.round(self.map.axes[0], 5).tolist(),
                    "up_axis": np.round(self.map.axes[1], 5).tolist(),
                    "ground_to_map": np.round(self.map.matrix, 6).tolist()},
        }

    def summary(self) -> dict:
        stats = self._stats()
        return {
            "model": {
                "backend": self.config.model.backend,
                "weights": self.config.model.weights,
                "imgsz": self.config.model.imgsz,
                "confidence": self.config.model.confidence,
                "device": self.segmenter.device,
            },
            "calibration": self.calibration_info(),
            "feet_estimated_from_head": {
                "positions": self.estimated_feet,
                "share": round(self.estimated_feet / self.mapped_positions, 3)
                if self.mapped_positions else 0.0,
            },
            "camera_motion": None if self.motion is None else {
                "max_shift_px": round(self.max_shift_px, 1),
                "frames_kept_previous_registration": self.motion.failures,
            },
            "settings": {
                "proximity_m": self.config.proximity_m,
                "density": self.config.density.model_dump(),
                "speed": self.config.speed.model_dump(),
            },
            **stats,
            "flows": flow_table(self.people()) if self.config.speed.enabled else [],
        }

    def density_image(self) -> np.ndarray:
        """Time-averaged density on the top-down map, with a legend."""
        average = np.divide(self.density_sum, self.density_seen,
                            out=np.zeros_like(self.density_sum), where=self.density_seen > 0)
        board = cv2.convertScaleAbs(self.map_background(), alpha=0.6)
        self._draw_grid(board)
        peak = float(average.max())
        top = max(0.1, float(np.ceil(peak * 10) / 10))
        self._density_overlay(board, average * self.config.density.scale_max_pm2 / top,
                              self.density_seen > 0, max_opacity=0.75)
        area = np.rint(self.map.to_map(self.area_ground)).astype(np.int32)
        cv2.polylines(board, [area], True, AREA_COLOUR, 1, cv2.LINE_AA)
        canvas = np.full((self.map_height, board.shape[1], 3), 25, np.uint8)
        offset = (canvas.shape[0] - board.shape[0]) // 2
        canvas[offset:offset + board.shape[0]] = board
        self._legend(canvas, scale_max=top, note="average density")
        return canvas

    def finish(self, output_dir: Path, stem: str) -> dict[str, Path]:
        """Per-frame and per-person tables, the calibration and the average density map."""
        output_dir = Path(output_dir)
        paths = {}
        frames = output_dir / f"{stem}_frames.csv"
        if self.frames:
            write_table(frames, self.frames)
        else:
            with frames.open("w", encoding="utf-8", newline="\n") as handle:
                handle.write(",".join(FRAME_COLUMNS) + "\n")
        paths["frames"] = frames
        people = output_dir / f"{stem}_people.csv"
        rows = self.people_rows()
        if rows:
            write_table(people, rows)
        else:
            with people.open("w", encoding="utf-8", newline="\n") as handle:
                handle.write(",".join(PEOPLE_COLUMNS) + "\n")
        paths["people"] = people
        calibration = output_dir / f"{stem}_calibration.json"
        with calibration.open("w", encoding="utf-8", newline="\n") as handle:
            json.dump(self.calibration_info(), handle, indent=2)
        paths["calibration"] = calibration
        density = output_dir / f"{stem}_density.png"
        cv2.imwrite(str(density), self.density_image())
        paths["density"] = density
        return paths
