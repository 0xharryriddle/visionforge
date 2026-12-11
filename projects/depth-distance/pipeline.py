"""Depth distance: segment -> track -> monocular depth map -> distance of every object ->
smoothing -> near / mid / far bands -> proximity alerts.

Everything heavy lives in ``core`` and ``depth.py``; the numbers are decided in ``logic.py``.
This file wires the blocks together and decides what the outputs look like.
"""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np
import supervision as sv
from depth import DepthEstimator, DepthModel
from logic import (
    BAND_NAMES,
    FAR,
    MID,
    NEAR,
    AlertMonitor,
    BandClassifier,
    ObjectLog,
    ScaleFitter,
    TrackSmoother,
    count_by,
    mask_distance,
    nearest,
    sample_depth,
)
from pydantic import Field, model_validator

from core.annotate import FONT, RED, WHITE, PanelAnchor, SceneAnnotator, draw_panel, text_scale
from core.config import Point2, ProjectConfig, StrictModel, Units, scale_points
from core.models import Segmenter, build_segmenter
from core.runner import write_table
from core.tracking import Tracker
from core.video import LiveSource, VideoInfo

# Palette indices used for ``color_index`` (see ``annotation.palette`` in config.yaml).
UNKNOWN = 3
DEFAULT_PALETTE = ["#eb3b5a", "#f7b731", "#20bf6b", "#9e9e9e"]  # near, mid, far, no distance
TIMELINE_COLUMNS = ("time_s", "nearest_id", "nearest_class", "nearest_distance", "objects",
                    "near_objects", "alerts_open")


class ReferenceConfig(StrictModel):
    """Image points whose real distance from the camera is known; they fix the depth scale."""

    points: list[Point2] = Field(min_length=1)
    distances_m: list[float] = Field(min_length=1)
    units: Units = "relative"
    fit_seconds: float = Field(2.0, gt=0)
    """Depth maps from the first ``fit_seconds`` of the video are used; then the scale is fixed."""

    @model_validator(mode="after")
    def _validate(self) -> ReferenceConfig:
        if len(self.points) != len(self.distances_m):
            raise ValueError("depth.reference needs one distance per point")
        if any(d <= 0 for d in self.distances_m):
            raise ValueError("depth.reference distances must be positive")
        if self.units == "relative" and any(not (0 <= v <= 1) for p in self.points for v in p):
            raise ValueError("relative reference points must be within [0, 1]; set units: pixel "
                             "for pixels")
        return self

    def to_pixels(self, width: int, height: int) -> np.ndarray:
        return scale_points(self.points, self.units, width, height)


class DepthConfig(StrictModel):
    """The monocular depth model and how its output becomes metres."""

    weights: str = "yolo26n-depth.pt"
    imgsz: int | tuple[int, int] = (416, 736)
    """Network input, one size or ``[height, width]``; the frame is resized to it without
    letterbox (stretched if the shapes differ). The weights were trained at 768 x 768."""
    every: int = Field(3, ge=1)
    """Run the depth model on every N-th frame and reuse the last map in between."""
    device: str | None = None
    """``null`` = the same device as ``model.device``."""
    scale: float | None = Field(None, gt=0)
    """Metres per model unit. Ignored when ``reference`` is set (the scale is fitted)."""
    reference: ReferenceConfig | None = None

    @model_validator(mode="after")
    def _validate(self) -> DepthConfig:
        sizes = [self.imgsz] if isinstance(self.imgsz, int) else list(self.imgsz)
        if any(size < 32 for size in sizes):
            raise ValueError("depth.imgsz must be at least 32")
        return self


class DistanceConfig(StrictModel):
    """How one object's distance is read off the depth map (see ``logic.py``)."""

    percentile: float = Field(50.0, ge=0, le=100)
    edge_px: int = Field(3, ge=0)
    min_pixels: int = Field(20, ge=1)
    smoothing_seconds: float = Field(0.5, ge=0)
    min_samples: int = Field(5, ge=1)
    """Objects with fewer distance samples are left out of the results (one-frame ghosts)."""


class BandsConfig(StrictModel):
    near: float = Field(50.0, gt=0)
    """Closer than this is "near" (metres; raw model units when uncalibrated)."""
    far: float = Field(80.0, gt=0)
    """From this on is "far"; in between is "mid"."""
    hysteresis: float = Field(2.0, ge=0)

    @model_validator(mode="after")
    def _validate(self) -> BandsConfig:
        if self.near > self.far:
            raise ValueError("bands.near must not be beyond bands.far")
        return self


class AlertConfig(StrictModel):
    distance: float | None = Field(45.0, gt=0)
    """An object closer than this raises an alert; ``null`` turns alerts off."""
    max_gap_seconds: float = Field(0.5, ge=0)


class InsetConfig(StrictModel):
    show: bool = True
    anchor: PanelAnchor = "top-right"
    width: float = Field(0.25, gt=0, le=0.5)
    """Width of the depth-map inset as a fraction of the frame width."""


class DepthDistanceConfig(ProjectConfig):
    """``config.yaml`` schema: the shared project fields plus depth, distance, bands, alerts."""

    depth: DepthConfig = Field(default_factory=DepthConfig)
    distance: DistanceConfig = Field(default_factory=DistanceConfig)
    bands: BandsConfig = Field(default_factory=BandsConfig)
    alert: AlertConfig = Field(default_factory=AlertConfig)
    inset: InsetConfig = Field(default_factory=InsetConfig)
    panel: PanelAnchor = "top-left"


def same_video(video: str | Path | LiveSource, sample: str | Path | LiveSource) -> bool:
    """Whether ``video`` is the file ``sample`` or a copy of it (same name and size: Gradio
    hands over a copy of an upload, so paths cannot be compared). Live sources never are."""
    if isinstance(video, LiveSource) or isinstance(sample, LiveSource):
        return video == sample
    path, sample = Path(video), Path(sample)
    return (path.is_file() and sample.is_file() and path.name == sample.name
            and path.stat().st_size == sample.stat().st_size)


def without_foreign_reference(config: DepthDistanceConfig,
                              sample: DepthDistanceConfig) -> DepthDistanceConfig | None:
    """``config`` without the sample's reference points if it runs them on another video, or
    ``None`` if there is nothing to drop. The reference points of ``sample`` (the bundled
    config) belong to the sample's camera; on another source the run falls back to
    ``depth.scale``, or to raw model units without one - as the app does."""
    reference = config.depth.reference
    if (reference is None or reference != sample.depth.reference
            or same_video(config.source, sample.source)):
        return None
    return config.model_copy(update={"depth": config.depth.model_copy(update={"reference": None})})


def raw_unit_hysteresis(metre_bands: BandsConfig, near: float) -> float:
    """A band/alert hysteresis for raw model units, from one meant for metres: the same share
    of the near boundary (``2`` m of ``50`` m = 4 %). A hysteresis in metres means nothing in
    raw units, where the whole range may be a few units."""
    return metre_bands.hysteresis * near / metre_bands.near


def build_depth_model(config: DepthDistanceConfig) -> DepthEstimator:
    depth = config.depth
    imgsz = depth.imgsz if isinstance(depth.imgsz, int) else list(depth.imgsz)
    return DepthEstimator(depth.weights, imgsz, depth.device or config.model.device)


def format_distance(value: float | None, unit: str) -> str:
    if value is None:
        return "-"
    text = f"{value:.0f}" if value >= 10 else f"{value:.1f}"
    return f"{text} {unit}"


class DepthDistancePipeline:
    """Implements ``core.runner.FramePipeline``."""

    def __init__(self, config: DepthDistanceConfig, segmenter: Segmenter | None = None,
                 depth_model: DepthModel | None = None) -> None:
        self.config = config
        self.segmenter = segmenter or build_segmenter(config.model)
        self.depth_model = depth_model or build_depth_model(config)
        self.class_names = self.segmenter.class_names
        self.palette = list(config.annotation.palette or DEFAULT_PALETTE)

    # ------------------------------------------------------------------ set-up

    @property
    def calibrated(self) -> bool:
        return self.config.depth.reference is not None or self.config.depth.scale is not None

    @property
    def unit(self) -> str:
        return "m" if self.calibrated else "u"

    @property
    def scale(self) -> float:
        """Metres per model unit right now (1 when uncalibrated)."""
        if self.fitter is not None:
            return self.fitter.scale or 1.0
        return self.config.depth.scale or 1.0

    def start(self, info: VideoInfo) -> None:
        self.info = info
        config = self.config
        self.tracker = Tracker(info.fps, config.tracker)
        self.smoother = TrackSmoother(config.distance.smoothing_seconds)
        self.bands = BandClassifier(config.bands.near, config.bands.far, config.bands.hysteresis)
        self.alerts = (None if config.alert.distance is None else
                       AlertMonitor(config.alert.distance, config.bands.hysteresis,
                                    config.alert.max_gap_seconds))
        self.log = ObjectLog(1.0 / info.fps)
        self.last_index: int | None = None
        self.timeline: list[dict] = []
        self.depth: np.ndarray | None = None
        self.depth_index = -10**9
        self.depth_maps = 0
        self.reference_px: np.ndarray | None = None
        self.reference_raw: list[list[float]] = []
        self.fitter: ScaleFitter | None = None
        reference = config.depth.reference
        if reference is not None:
            self.reference_px = reference.to_pixels(info.width, info.height)
            maps = math.ceil(reference.fit_seconds * info.fps / config.depth.every)
            self.fitter = ScaleFitter(self.reference_px, reference.distances_m, fit_maps=maps)
        annotation = config.annotation.model_copy(update={"palette": self.palette})
        self.annotator = SceneAnnotator.from_config(info.resolution_wh, annotation)
        thickness = sv.calculate_optimal_line_thickness(resolution_wh=info.resolution_wh)
        # Same look as SceneAnnotator's labels, plus smart positioning: distant vehicles bunch
        # up and their labels would otherwise cover each other.
        self.labeller = sv.LabelAnnotator(
            color=sv.ColorPalette.from_hex(self.palette),
            text_scale=sv.calculate_optimal_text_scale(resolution_wh=info.resolution_wh),
            text_thickness=max(1, thickness // 2), text_padding=4,
            text_position=sv.Position.TOP_LEFT, smart_position=True,
        )
        self.inset_image: np.ndarray | None = None
        self.inset_range: tuple[float, float] | None = None

    # ------------------------------------------------------------------ per frame

    def _update_depth(self, frame: np.ndarray, index: int) -> None:
        if self.depth is not None and index - self.depth_index < self.config.depth.every:
            return
        depth = np.asarray(self.depth_model.predict(frame), dtype=np.float32)
        if depth.shape != frame.shape[:2]:
            raise ValueError(f"depth map {depth.shape} does not match the frame "
                             f"{frame.shape[:2]}")
        self.depth, self.depth_index = depth, index
        self.depth_maps += 1
        if self.fitter is not None and not self.fitter.done:
            self.fitter.update(depth)
            self.reference_raw.append([sample_depth(depth, p) or float("nan")
                                       for p in self.reference_px])
        if self.config.inset.show:
            self.inset_image = self._colourise(depth, frame.shape[1])

    def _raw_distances(self, tracked: sv.Detections) -> list[float | None]:
        """Raw (model-unit) distance of every tracked object, from its mask (or its box)."""
        settings = self.config.distance
        height, width = self.depth.shape
        margin = settings.edge_px + 2
        values: list[float | None] = []
        for i, (x0, y0, x1, y1) in enumerate(tracked.xyxy):
            # Work on the box (plus a margin) only: masks are full-frame, objects are small.
            left, top = max(0, int(x0) - margin), max(0, int(y0) - margin)
            right, bottom = min(width, int(math.ceil(x1)) + margin), \
                min(height, int(math.ceil(y1)) + margin)
            if right <= left or bottom <= top:
                values.append(None)
                continue
            if tracked.mask is not None:
                mask = tracked.mask[i, top:bottom, left:right]
            else:  # a backend without masks: use the middle of the box
                mask = np.zeros((bottom - top, right - left), dtype=bool)
                h, w = mask.shape
                mask[h // 4:h - h // 4, w // 4:w - w // 4] = True
            values.append(mask_distance(self.depth[top:bottom, left:right], mask,
                                        edge_px=settings.edge_px,
                                        percentile=settings.percentile,
                                        min_pixels=settings.min_pixels))
        return values

    def process(self, frame: np.ndarray, index: int) -> np.ndarray:
        time_s = index / self.info.fps
        # Time since the previous processed frame: one frame interval for a file, more when a
        # live source skips frames (index follows the wall clock).
        interval = (1 if self.last_index is None else index - self.last_index) / self.info.fps
        self.last_index = index
        tracked = self.tracker.update(self.segmenter.predict(frame))
        self._update_depth(frame, index)
        scale = self.scale

        ids = [int(t) for t in (tracked.tracker_id if len(tracked) else [])]
        classes = [int(c) for c in (tracked.class_id if len(tracked) else [])]
        raw = self._raw_distances(tracked) if len(tracked) else []
        smoothed: dict[int, float | None] = {}
        bands: list[int | None] = []
        for tracker_id, class_id, value in zip(ids, classes, raw, strict=True):
            distance = self.smoother.update(tracker_id, time_s,
                                            None if value is None else value * scale)
            band = self.bands.update(tracker_id, distance)
            smoothed[tracker_id] = distance
            bands.append(band)
            self.log.update(time_s, tracker_id, class_id,
                            None if distance is None else distance / scale, band,
                            interval=interval)
        open_alerts = (self.alerts.update(time_s, smoothed, dict(zip(ids, classes, strict=True)))
                       if self.alerts is not None else [])
        closest = nearest(smoothed)
        self.timeline.append({
            "time_s": round(time_s, 3),
            "nearest_id": closest[0] if closest else "",
            "nearest_class": self._class_name(classes[ids.index(closest[0])]) if closest else "",
            "nearest_distance": round(closest[1], 1) if closest else "",
            "objects": len(ids),
            "near_objects": sum(band == NEAR for band in bands),
            "alerts_open": len(open_alerts),
        })
        return self._draw(frame, tracked, ids, classes, smoothed, bands, open_alerts, closest,
                          time_s)

    # ------------------------------------------------------------------ drawing

    def _draw(self, frame, tracked, ids, classes, smoothed, bands, open_alerts, closest,
              time_s) -> np.ndarray:
        scene = frame.copy()
        if len(tracked):
            colours = np.array([UNKNOWN if band is None else band for band in bands], dtype=int)
            scene = self.annotator.draw(scene, tracked, None, color_index=colours)
            alerting = {event.tracker_id for event in open_alerts}
            known = np.array([smoothed[i] is not None for i in ids], dtype=bool)
            if known.any() and self.config.annotation.show_labels:
                labels = [f"{'! ' if i in alerting else ''}#{i} {self._class_name(c)} "
                          f"{format_distance(smoothed[i], self.unit)}"
                          for i, c in zip(ids, classes, strict=True) if smoothed[i] is not None]
                scene = self.labeller.annotate(scene, tracked[known], labels,
                                               custom_color_lookup=colours[known])
        if open_alerts:  # a red frame around the picture while any alert is open
            thickness = max(4, round(min(scene.shape[:2]) / 90))
            cv2.rectangle(scene, (0, 0), (scene.shape[1] - 1, scene.shape[0] - 1), RED,
                          thickness)
        if self.config.inset.show and self.inset_image is not None:
            self._paste_inset(scene)
        self._draw_panel(scene, ids, classes, smoothed, bands, open_alerts, closest, time_s)
        return scene

    def _colourise(self, depth: np.ndarray, frame_width: int) -> np.ndarray:
        """A small colour image of the depth map: red = near, blue = far (log scale; the range
        is fixed from the first map so colours do not pulse)."""
        width = max(32, round(frame_width * self.config.inset.width))
        height = max(18, round(width * depth.shape[0] / depth.shape[1]))
        small = cv2.resize(depth, (width, height), interpolation=cv2.INTER_AREA)
        logs = np.log(np.clip(np.nan_to_num(small, nan=1e-3), 1e-3, None))
        if self.inset_range is None:
            low, high = np.percentile(logs, [2, 98])
            self.inset_range = (float(low), float(max(high, low + 1e-3)))
        low, high = self.inset_range
        normalised = np.clip((logs - low) / (high - low), 0, 1)
        return cv2.applyColorMap(((1 - normalised) * 255).astype(np.uint8), cv2.COLORMAP_TURBO)

    def _paste_inset(self, scene: np.ndarray) -> None:
        inset = self.inset_image
        height, width = inset.shape[:2]
        frame_h, frame_w = scene.shape[:2]
        margin = round(12 * text_scale(scene))
        anchor = self.config.inset.anchor
        x0 = margin if "left" in anchor else frame_w - width - margin
        y0 = margin if "top" in anchor else frame_h - height - margin
        if x0 < 0 or y0 < 0:
            return
        scene[y0:y0 + height, x0:x0 + width] = inset
        cv2.rectangle(scene, (x0 - 1, y0 - 1), (x0 + width, y0 + height), WHITE, 1)
        scale = text_scale(scene) * 0.75
        thickness = max(1, round(scale * 1.6))
        caption = "depth map: red near, blue far"
        (text_w, text_h), _ = cv2.getTextSize(caption, FONT, scale, thickness)
        pad = 4
        cv2.rectangle(scene, (x0, y0 + height - text_h - 2 * pad), (x0 + text_w + 2 * pad,
                                                                     y0 + height), (0, 0, 0), -1)
        cv2.putText(scene, caption, (x0 + pad, y0 + height - pad), FONT, scale, WHITE,
                    thickness, cv2.LINE_AA)

    def _draw_panel(self, scene, ids, classes, smoothed, bands, open_alerts, closest,
                    time_s) -> None:
        unit = self.unit
        if closest:
            name = self._class_name(classes[ids.index(closest[0])])
            nearest_text = f"#{closest[0]} {name} {format_distance(closest[1], unit)}"
        else:
            nearest_text = "-"
        bands_config = self.config.bands
        rows: list[list[object]] = [
            ["nearest", nearest_text],
            ["objects", len(ids)],
            [f"near (< {bands_config.near:g} {unit})", sum(b == NEAR for b in bands)],
        ]
        if self.alerts is not None:
            total = len(self.alerts.events)
            rows.append([f"alerts (< {self.config.alert.distance:g} {unit})",
                         f"{len(open_alerts)} now / {total}"])
        title = f"Distance   t = {time_s:.1f} s"
        if not self.calibrated:
            title += "   (raw model units)"
        draw_panel(scene, rows, title=title, anchor=self.config.panel)

    # ------------------------------------------------------------------ results

    def _class_name(self, class_id: int) -> str:
        return self.class_names.get(int(class_id), str(class_id))

    def _metres(self, raw: float | None) -> float | None:
        return None if raw is None else raw * self.scale

    def _suffix(self) -> str:
        return "m" if self.calibrated else "raw"

    def object_rows(self) -> list[dict]:
        """One row per object: when it was seen, its minimum and mean distance, the time of its
        closest approach, its time in the near band and its alert count."""
        suffix = self._suffix()
        alerts = self.alerts.events if self.alerts is not None else []
        rows = []
        for record in self.log.records(self.config.distance.min_samples):
            rows.append({
                "tracker_id": record.tracker_id,
                "class": self._class_name(record.class_id),
                "first_seen_s": round(record.first_s, 2),
                "last_seen_s": round(record.last_s, 2),
                f"min_distance_{suffix}": round(self._metres(record.min_distance), 1),
                f"mean_distance_{suffix}": round(self._metres(record.mean_distance), 1),
                "closest_at_s": round(record.closest_time, 2),
                "near_s": round(record.near_s, 2),
                "alerts": sum(e.tracker_id == record.tracker_id for e in alerts),
            })
        return rows

    def table(self) -> list[dict]:
        return self.object_rows()

    def alert_rows(self) -> list[dict]:
        if self.alerts is None:
            return []
        suffix = self._suffix()
        return [{
            "tracker_id": e.tracker_id,
            "class": self._class_name(e.class_id),
            "start_s": round(e.start_s, 2),
            "end_s": round(e.end_s, 2),
            "duration_s": round(e.end_s - e.start_s, 2),
            f"min_distance_{suffix}": round(e.min_distance, 1),
            "min_at_s": round(e.min_time_s, 2),
            "open_at_end": e.open,
        } for e in self.alerts.events]

    def summary(self) -> dict:
        objects = self.object_rows()
        suffix = self._suffix()
        closest = min(objects, key=lambda r: r[f"min_distance_{suffix}"]) if objects else None
        depth = self.config.depth
        if depth.reference is not None:
            scale_source = "fitted from depth.reference"
        elif depth.scale is not None:
            scale_source = "depth.scale"
        else:
            scale_source = "none: raw model units, not metres"
        depth_summary = {
            "weights": depth.weights,
            "imgsz": depth.imgsz,
            "every": depth.every,
            "device": self.depth_model.device,
            "maps_computed": self.depth_maps,
            "scale_m_per_unit": round(self.scale, 4) if self.calibrated else None,
            "scale_source": scale_source,
        }
        if self.fitter is not None:
            raw = np.array(self.reference_raw, dtype=float).reshape(-1, len(self.reference_px))
            depth_summary["reference"] = {
                "points_px": np.round(self.reference_px, 1).tolist(),
                "distances_m": list(depth.reference.distances_m),
                "maps_used": self.fitter.maps,
                "raw_depth_median": [None if np.all(np.isnan(column))
                                     else round(float(np.nanmedian(column)), 3)
                                     for column in raw.T],
            }
        return {
            "model": {
                "backend": self.config.model.backend,
                "weights": self.config.model.weights,
                "confidence": self.config.model.confidence,
                "device": self.segmenter.device,
            },
            "depth": depth_summary,
            "unit": "m" if self.calibrated else "raw model units",
            "settings": {
                "distance": self.config.distance.model_dump(),
                "bands": {**self.config.bands.model_dump(), "names": list(BAND_NAMES)},
                "alert": self.config.alert.model_dump(),
            },
            "objects": len(objects),
            "objects_per_class": count_by(row["class"] for row in objects),
            "closest_approach": None if closest is None else {
                "tracker_id": closest["tracker_id"], "class": closest["class"],
                "distance": closest[f"min_distance_{suffix}"], "at_s": closest["closest_at_s"],
            },
            "alert_events": self.alert_rows(),
            "per_object": objects,
        }

    def finish(self, output_dir: Path, stem: str) -> dict[str, Path]:
        """Per-frame timeline next to the standard outputs."""
        path = output_dir / f"{stem}_timeline.csv"
        if self.timeline:
            write_table(path, self.timeline)
        else:
            path.write_text(",".join(TIMELINE_COLUMNS) + "\n", encoding="utf-8")
        return {"timeline": path}


__all__ = ["FAR", "MID", "NEAR", "DepthDistanceConfig", "DepthDistancePipeline"]
