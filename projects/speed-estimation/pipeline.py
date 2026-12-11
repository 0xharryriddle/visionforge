"""Speed estimation: segment vehicles -> track -> map the ground contact point to road metres ->
speed from the distance travelled over time.

Everything heavy lives in ``core``; the numbers are decided in ``logic.py``. This file wires the
blocks together and decides what the outputs look like.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import supervision as sv
from logic import (
    NEGATIVE,
    POSITIVE,
    RoadPlane,
    SpeedEstimator,
    VehicleSpeed,
    direction_of,
    histogram,
    speed_stats,
    touches_border,
)
from pydantic import Field, model_validator

from core.annotate import (
    BLACK,
    FONT,
    YELLOW,
    PanelAnchor,
    SceneAnnotator,
    draw_panel,
    draw_polygon,
    draw_tag,
    text_scale,
)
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

# Palette indices used for ``color_index`` (see ``annotation.palette`` in config.yaml).
NOT_MEASURED, FIRST_DIRECTION, SECOND_DIRECTION, OVER_LIMIT = 0, 1, 2, 3
DEFAULT_PALETTE = ["#9e9e9e", "#2e86de", "#20bf6b", "#eb3b5a"]
ZONE_COLOUR = (230, 230, 230)
VEHICLE_COLUMNS = ("tracker_id", "class", "direction", "mean_kmh", "median_kmh", "max_kmh",
                   "frames_observed", "samples_used", "first_time_s", "last_time_s",
                   "distance_m", "over_limit")


class CalibrationConfig(StrictModel):
    """A rectangle on the road: 4 image points and its real size."""

    points: list[Point2] = Field(min_length=4, max_length=4)
    """Corners in order around the rectangle: near end (2 points), then far end (2 points)."""
    units: Units = "relative"
    width_m: float = Field(gt=0)
    """Real distance between points 1-2 (and 3-4), in metres."""
    length_m: float = Field(gt=0)
    """Real distance between points 2-3 (and 4-1), in metres; the direction of travel."""

    @model_validator(mode="after")
    def _validate(self) -> CalibrationConfig:
        if self.units == "relative":
            for x, y in self.points:
                if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
                    raise ValueError(f"relative calibration points must be within [0, 1], got "
                                     f"({x}, {y}); set units: pixel to use pixels")
        return self

    def to_pixels(self, width: int, height: int) -> np.ndarray:
        """The 4 points as a float ``(4, 2)`` pixel array, not rounded."""
        return scale_points(self.points, self.units, width, height)

    def plane(self, width: int, height: int) -> RoadPlane:
        return RoadPlane(self.to_pixels(width, height), self.width_m, self.length_m)


class SpeedConfig(StrictModel):
    """How speeds are computed and reported (see ``logic.py``)."""

    window_seconds: float = Field(1.0, gt=0)
    smoothing: int = Field(15, ge=1)
    skip_frames: int = Field(5, ge=0)
    min_track_frames: int = Field(15, ge=2)
    limit_kmh: float | None = Field(None, gt=0)
    directions: tuple[str, str] = ("away", "towards")
    """Names of travel along the calibration length (near end -> far end) and against it."""
    histogram_bin_kmh: float = Field(10.0, gt=0)


class SpeedEstimationConfig(ProjectConfig):
    """``config.yaml`` schema: the shared project fields plus calibration and speed settings."""

    calibration: CalibrationConfig
    measure_zone: PolygonConfig | None = None
    """Only contact points inside it are used; ``null`` measures everywhere."""
    speed: SpeedConfig = Field(default_factory=SpeedConfig)
    panel: PanelAnchor = "top-left"


class SpeedEstimationPipeline:
    """Implements ``core.runner.FramePipeline``."""

    def __init__(self, config: SpeedEstimationConfig, segmenter: Segmenter | None = None) -> None:
        self.config = config
        self.segmenter = segmenter or build_segmenter(config.model)
        self.class_names = self.segmenter.class_names
        self.palette = list(config.annotation.palette or DEFAULT_PALETTE)

    def start(self, info: VideoInfo) -> None:
        self.info = info
        self.plane = self.config.calibration.plane(info.width, info.height)
        self.zone = (None if self.config.measure_zone is None
                     else self.config.measure_zone.to_pixels(info.width, info.height))
        speed = self.config.speed
        self.estimator = SpeedEstimator(
            self.plane, info.fps, window_seconds=speed.window_seconds,
            smoothing=speed.smoothing, skip_frames=speed.skip_frames,
            min_track_frames=speed.min_track_frames, limit_kmh=speed.limit_kmh,
        )
        self.tracker = Tracker(info.fps, self.config.tracker)
        annotation = self.config.annotation.model_copy(update={"palette": self.palette})
        self.annotator = SceneAnnotator.from_config(info.resolution_wh, annotation)
        # Same look as SceneAnnotator's labels, plus smart positioning: vehicles bunch up in
        # the distance and their speed labels would otherwise cover each other.
        thickness = sv.calculate_optimal_line_thickness(resolution_wh=info.resolution_wh)
        self.labeller = sv.LabelAnnotator(
            color=sv.ColorPalette.from_hex(self.palette),
            text_scale=sv.calculate_optimal_text_scale(resolution_wh=info.resolution_wh),
            text_thickness=max(1, thickness // 2), text_padding=4,
            text_position=sv.Position.TOP_LEFT, smart_position=True,
        )
        self.dot_radius = max(2, round(min(info.width, info.height) / 240))
        self.ticks = self._calibration_ticks()

    # ------------------------------------------------------------------ per frame

    def process(self, frame: np.ndarray, index: int) -> np.ndarray:
        tracked = self.tracker.update(self.segmenter.predict(frame))
        contact = (tracked.get_anchors_coordinates(sv.Position.BOTTOM_CENTER) if len(tracked)
                   else np.zeros((0, 2)))
        usable = ~touches_border(tracked.xyxy, self.info.width, self.info.height)
        if self.zone is not None and len(tracked):
            usable &= np.array([cv2.pointPolygonTest(self.zone.astype(np.float32),
                                                     (float(x), float(y)), False) >= 0
                                for x, y in contact], dtype=bool)
        if len(tracked):
            self.estimator.update(index, tracked.tracker_id, tracked.class_id, contact, usable)

        # Zones first, so masks and labels are drawn on top of them and stay readable.
        scene = self._draw_zones(frame.copy())
        ids = [int(tracker_id) for tracker_id in (tracked.tracker_id if len(tracked) else [])]
        speeds = [self.estimator.current_speed(tracker_id) for tracker_id in ids]
        colours = np.array([self._colour(tracker_id, kmh)
                            for tracker_id, kmh in zip(ids, speeds, strict=True)], dtype=int)
        measured = np.array([kmh is not None for kmh in speeds], dtype=bool)
        if len(tracked):  # masks (and boxes/traces if enabled) in the colour of each state
            scene = self.annotator.draw(scene, tracked, None, color_index=colours)
        if measured.any():  # only measured vehicles get a label: no id clutter far away
            labels = [f"#{tracker_id} {kmh:.0f} km/h"
                      for tracker_id, kmh in zip(ids, speeds, strict=True) if kmh is not None]
            self._draw_contact_points(scene, contact[measured], colours[measured])
            if self.config.annotation.show_labels:
                scene = self.labeller.annotate(scene, tracked[measured], labels,
                                               custom_color_lookup=colours[measured])
        self._draw_panel(scene, index)
        return scene

    def _colour(self, tracker_id: int, kmh: float | None) -> int:
        """Palette index: grey until measured, red above the threshold, else by direction."""
        if kmh is None:
            return NOT_MEASURED
        if self.estimator.is_over_limit(kmh):
            return OVER_LIMIT
        track = self.estimator.tracks[tracker_id]
        positions = track.positions[self.config.speed.skip_frames:]
        return FIRST_DIRECTION if direction_of(positions) == POSITIVE else SECOND_DIRECTION

    # ------------------------------------------------------------------ drawing

    def _calibration_ticks(self) -> list[tuple[tuple[int, int], tuple[int, int]]]:
        """Lines across the calibration rectangle every 1/3 of its length (one 18 m dash
        period on the sample), to make the scale visible."""
        calibration = self.config.calibration
        ticks = []
        for fraction in (1 / 3, 2 / 3):
            y = calibration.length_m * fraction
            a, b = self.plane.to_image([[0.0, y], [calibration.width_m, y]])
            ticks.append(((round(a[0]), round(a[1])), (round(b[0]), round(b[1]))))
        return ticks

    def _draw_zones(self, scene: np.ndarray) -> np.ndarray:
        if self.zone is not None:
            draw_polygon(scene, self.zone, color=ZONE_COLOUR, fill_opacity=0.06)
        quad = np.rint(self.plane.image_points).astype(np.int32)
        draw_polygon(scene, quad, color=YELLOW, fill_opacity=0.22)
        thickness = max(1, round(min(scene.shape[:2]) / 480))
        for start, end in self.ticks:
            cv2.line(scene, start, end, YELLOW, thickness, cv2.LINE_AA)
        # Size tag just left of the rectangle's first long side (the median on the sample).
        calibration = self.config.calibration
        text = f"{calibration.width_m:g} x {calibration.length_m:g} m"
        scale = text_scale(scene) * 0.8
        (width, _), _ = cv2.getTextSize(text, FONT, scale, max(1, round(scale * 1.6)))
        middle = (quad[0] + quad[3]) / 2
        draw_tag(scene, text, (round(middle[0] - width / 2 - 14), round(middle[1])),
                 color=YELLOW, scale=scale)
        return scene

    def _draw_contact_points(self, scene: np.ndarray, points: np.ndarray,
                             colours: np.ndarray) -> None:
        """A dot on the point that is mapped to the road (bottom-centre of the box)."""
        palette = sv.ColorPalette.from_hex(self.palette)
        for (x, y), colour in zip(points, colours, strict=True):
            centre = (round(float(x)), round(float(y)))
            cv2.circle(scene, centre, self.dot_radius + 2, BLACK, -1, cv2.LINE_AA)
            cv2.circle(scene, centre, self.dot_radius, palette.by_idx(int(colour)).as_bgr(), -1,
                       cv2.LINE_AA)

    def _draw_panel(self, scene: np.ndarray, index: int) -> None:
        limit = self.config.speed.limit_kmh
        header = ["direction", "vehicles", "mean", "max"]
        if limit is not None:
            header.append(f">{limit:g}")
        vehicles = self.estimator.vehicles(final=False)
        rows = []
        for direction, name in enumerate(self.config.speed.directions):
            speeds = [v.mean_kmh for v in vehicles if v.direction == direction]
            stats = speed_stats(speeds)
            row: list[object] = [name, stats["vehicles"],
                                 "-" if stats["mean_kmh"] is None else f"{stats['mean_kmh']:.0f}",
                                 "-" if stats["max_kmh"] is None else f"{stats['max_kmh']:.0f}"]
            if limit is not None:
                row.append(sum(v.over_limit for v in vehicles if v.direction == direction))
            rows.append(row)
        draw_panel(scene, rows, title=f"Speed, km/h   t = {index / self.info.fps:.1f} s",
                   header=header, anchor=self.config.panel)

    # ------------------------------------------------------------------ results

    def vehicles(self) -> list[VehicleSpeed]:
        return self.estimator.vehicles(final=True)

    def _direction_name(self, direction: int) -> str:
        return self.config.speed.directions[direction]

    def table(self) -> list[dict]:
        """One row per (direction, class) with at least one vehicle, plus an ``all`` row per
        direction. Speeds are statistics over the vehicles' mean speeds."""
        vehicles = self.vehicles()
        rows = []
        for direction in (POSITIVE, NEGATIVE):
            mine = [v for v in vehicles if v.direction == direction]
            classes = sorted({v.class_id for v in mine})
            groups = [(self._class_name(c), [v for v in mine if v.class_id == c])
                      for c in classes]
            groups.append(("all", mine))
            for name, group in groups:
                stats = speed_stats([v.mean_kmh for v in group])
                rows.append({"direction": self._direction_name(direction), "class": name,
                             **stats, "over_limit": sum(v.over_limit for v in group)})
        return rows

    def _class_name(self, class_id: int) -> str:
        return self.class_names.get(int(class_id), str(class_id))

    def vehicle_rows(self) -> list[dict]:
        fps = self.info.fps
        return [
            {
                "tracker_id": v.tracker_id,
                "class": self._class_name(v.class_id),
                "direction": self._direction_name(v.direction),
                "mean_kmh": round(v.mean_kmh, 1),
                "median_kmh": round(v.median_kmh, 1),
                "max_kmh": round(v.max_kmh, 1),
                "frames_observed": v.frames_observed,
                "samples_used": v.samples_used,
                "first_time_s": round(v.first_frame / fps, 2),
                "last_time_s": round(v.last_frame / fps, 2),
                "distance_m": round(v.distance_m, 1),
                "over_limit": v.over_limit,
            }
            for v in self.vehicles()
        ]

    def summary(self) -> dict:
        vehicles = self.vehicles()
        speed = self.config.speed
        calibration = self.config.calibration
        per_direction = {}
        for direction in (POSITIVE, NEGATIVE):
            mine = [v for v in vehicles if v.direction == direction]
            per_direction[self._direction_name(direction)] = {
                **speed_stats([v.mean_kmh for v in mine]),
                "over_limit": sum(v.over_limit for v in mine),
                "per_class": {
                    self._class_name(c): speed_stats([v.mean_kmh for v in mine
                                                      if v.class_id == c])
                    for c in sorted({v.class_id for v in mine})
                },
                "histogram": histogram([v.mean_kmh for v in mine], speed.histogram_bin_kmh),
            }
        return {
            "model": {
                "backend": self.config.model.backend,
                "weights": self.config.model.weights,
                "confidence": self.config.model.confidence,
                "device": self.segmenter.device,
            },
            "calibration": {
                "points": [list(p) for p in calibration.points],
                "units": calibration.units,
                "points_px": np.round(self.plane.image_points, 1).tolist(),
                "width_m": calibration.width_m,
                "length_m": calibration.length_m,
                "image_to_road_homography": np.round(self.plane.matrix, 8).tolist(),
            },
            "measure_zone_px": None if self.zone is None else self.zone.tolist(),
            "settings": speed.model_dump(),
            "vehicles_measured": len(vehicles),
            "over_limit": sum(v.over_limit for v in vehicles),
            "speed_kmh": speed_stats([v.mean_kmh for v in vehicles]),
            "histogram": histogram([v.mean_kmh for v in vehicles], speed.histogram_bin_kmh),
            "per_direction": per_direction,
            "vehicles": self.vehicle_rows(),
        }

    def finish(self, output_dir: Path, stem: str) -> dict[str, Path]:
        """Per-vehicle table next to the standard outputs."""
        path = output_dir / f"{stem}_vehicles.csv"
        rows = self.vehicle_rows()
        if rows:
            write_table(path, rows)
        else:  # header only, so the file still documents its columns
            path.write_text(",".join(VEHICLE_COLUMNS) + "\n", encoding="utf-8")
        return {"vehicles": path}
