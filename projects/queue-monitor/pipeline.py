"""Queue monitor: segment people -> count the lane -> track the step into the service zone.

Everything heavy lives in ``core``; the numbers are decided in ``logic.py``. This file wires the
blocks together and decides what the outputs look like: the annotated video, the per-time-bin
table (the main CSV), the per-frame CSV and a chart of the queue length over time.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import supervision as sv
import yaml
from logic import LANE, SERVICE, QueueMonitor, Rules
from pydantic import Field

from core.annotate import (
    BLACK,
    FONT,
    PanelAnchor,
    SceneAnnotator,
    draw_panel,
    draw_polygon,
    draw_tag,
    text_scale,
)
from core.config import AnchorName, PolygonConfig, ProjectConfig, StrictModel
from core.models import Segmenter, build_segmenter
from core.runner import write_table
from core.tracking import Tracker
from core.video import VideoInfo

# Person colours on the video (BGR for OpenCV, hex for the mask annotator), by place.
IN_QUEUE_I, IN_SERVICE_I, OTHER_I = 0, 1, 2
PALETTE_HEX = ["#ffb020", "#30c060", "#8c9aa8"]
PALETTE_BGR = [tuple(int(h[i:i + 2], 16) for i in (5, 3, 1)) for h in PALETTE_HEX]
LANE_BGR = (255, 200, 80)       # light blue: the queue lane
SERVICE_BGR = (90, 200, 60)     # green: the service point
FLASH_SECONDS = 1.5             # how long a "+1 served" tag stays on the video
ANCHORS = {position.value.lower(): position for position in sv.Position}


class QueueRules(StrictModel):
    """Smoothing and debouncing (see ``logic.Rules``)."""

    anchor: AnchorName = "bottom_center"
    """Box point that says where a person stands: the feet."""
    smooth_seconds: float = Field(1.0, ge=0.0)
    """Queue length = mean of the lane count over this many seconds, rounded."""
    serve_seconds: float = Field(0.3, ge=0.0)
    """Time a person must stay in the service zone to count as served (or stay gone after
    vanishing there, through the door)."""
    estimate_intervals: int = Field(5, ge=1)
    """Times between serves averaged for the time per serve and the wait estimate."""

    def to_rules(self) -> Rules:
        return Rules(**self.model_dump(exclude={"anchor"}))


class QueueMonitorConfig(ProjectConfig):
    """``config.yaml`` schema: the shared project fields, the two floor polygons and the rules."""

    lane: PolygonConfig
    """Floor polygon where people stand while they wait, up to the service point."""
    service: PolygonConfig
    """Floor polygon at the front: the counter, window, gate or door."""
    rules: QueueRules = Field(default_factory=QueueRules)
    bin_seconds: float = Field(10.0, gt=0)
    """Length of one row of the summary table (``<stem>_summary.csv``)."""
    panel: PanelAnchor = "top-left"
    """Corner of the statistics panel."""


def parse_geometry(text: str) -> tuple[PolygonConfig, PolygonConfig]:
    """Read ``lane`` and ``service`` (each ``{name, points}`` or a bare list of points) from
    YAML or JSON text. Raises ``ValueError`` with a readable message."""
    try:
        data: Any = yaml.safe_load(text)
    except yaml.YAMLError as error:
        raise ValueError(f"not valid YAML/JSON: {error}") from None
    if not isinstance(data, dict) or "lane" not in data or "service" not in data:
        raise ValueError("expected a mapping with 'lane' and 'service'")
    polygons = []
    for key in ("lane", "service"):
        value = data[key]
        if isinstance(value, list):
            value = {"points": value}
        if not isinstance(value, dict):
            raise ValueError(f"{key}: expected a list of points or a mapping with 'points'")
        polygons.append(PolygonConfig.model_validate({"name": key, **value}))
    return polygons[0], polygons[1]


def geometry_to_yaml(lane: PolygonConfig, service: PolygonConfig) -> str:
    """Inverse of :func:`parse_geometry`, one polygon per line."""
    lines = []
    for key, polygon in (("lane", lane), ("service", service)):
        points = ", ".join(f"[{x:g}, {y:g}]" for x, y in polygon.points)
        units = "" if polygon.units == "relative" else f", units: {polygon.units}"
        lines.append(f"{key}: {{points: [{points}]{units}}}")
    return "\n".join(lines) + "\n"


def draw_geometry(frame: np.ndarray, lane: np.ndarray, service: np.ndarray) -> np.ndarray:
    """Queue lane (blue) and service zone (green), labelled, in place."""
    draw_polygon(frame, lane, color=LANE_BGR, fill_opacity=0.12)
    draw_polygon(frame, service, color=SERVICE_BGR, fill_opacity=0.22)
    scale = text_scale(frame) * 0.8
    for polygon, text, colour in ((lane, "QUEUE", LANE_BGR), (service, "SERVICE", SERVICE_BGR)):
        x, y = polygon.mean(axis=0)
        draw_tag(frame, text, (round(x), round(polygon[:, 1].max()) + 18), color=colour,
                 scale=scale)
    return frame


def format_seconds(value: float | None) -> str:
    return "-" if value is None else f"{value:.0f} s" if value >= 10 else f"{value:.1f} s"


class QueueMonitorPipeline:
    """Implements ``core.runner.FramePipeline`` (with the optional ``finish`` hook)."""

    def __init__(self, config: QueueMonitorConfig, segmenter: Segmenter | None = None) -> None:
        self.config = config
        self.segmenter = segmenter or build_segmenter(config.model)
        self.class_names = self.segmenter.class_names

    # -- FramePipeline -------------------------------------------------------------------

    def start(self, info: VideoInfo) -> None:
        self.fps = info.fps
        self.lane = self.config.lane.to_pixels(info.width, info.height, exact=True)
        self.service = self.config.service.to_pixels(info.width, info.height, exact=True)
        self.monitor = QueueMonitor(self.lane, self.service, info.fps,
                                    self.config.rules.to_rules())
        self.tracker = Tracker(info.fps, self.config.tracker)
        annotation = self.config.annotation.model_copy(update={"palette": PALETTE_HEX,
                                                               "show_labels": False})
        self.annotator = SceneAnnotator.from_config(info.resolution_wh, annotation)
        self.dot_radius = max(3, round(min(info.width, info.height) / 160))
        self.flashes: list[int] = []
        """Last frame of each "+1 served" tag on screen."""

    def feet(self, detections: sv.Detections) -> np.ndarray:
        if len(detections) == 0:
            return np.zeros((0, 2))
        return detections.get_anchors_coordinates(ANCHORS[self.config.rules.anchor])

    def process(self, frame: np.ndarray, index: int) -> np.ndarray:
        detections = self.segmenter.predict(frame)
        tracked = self.tracker.update(detections)
        track_ids = tracked.tracker_id if len(tracked) else []
        feet = self.feet(detections)
        serves = self.monitor.update(feet, index, track_ids, self.feet(tracked))
        until = index + max(1, round(FLASH_SECONDS * self.fps))
        self.flashes = [last for last in self.flashes if last >= index] + [until] * len(serves)

        scene = draw_geometry(frame.copy(), self.lane, self.service)
        places = self.monitor.where(feet)
        states = [IN_QUEUE_I if place == LANE else IN_SERVICE_I if place == SERVICE else OTHER_I
                  for place in places]
        if len(detections):
            scene = self.annotator.draw(scene, detections, color_index=states)
            self._draw_people(scene, detections, feet, places, states)
        if self.flashes:
            x, y = self.service.mean(axis=0)
            draw_tag(scene, f"+{len(self.flashes)} served", (round(x), round(y) - 60),
                     color=PALETTE_BGR[IN_SERVICE_I])
        self._draw_panel(scene, index)
        return scene

    def _draw_people(self, scene: np.ndarray, detections: sv.Detections, feet: np.ndarray,
                     places: list[str], states: list[int]) -> None:
        """Feet dot for everyone; the place in the line (1 = nearest the service point) above
        each person in the lane. Places are re-read on every frame: nobody is followed."""
        contour = self.service.astype(np.float32).reshape(-1, 1, 2)
        in_lane = [k for k, place in enumerate(places) if place == LANE]
        nearest = sorted(in_lane, key=lambda k: -cv2.pointPolygonTest(
            contour, (float(feet[k][0]), float(feet[k][1])), True))
        place_of = {k: rank for rank, k in enumerate(nearest, start=1)}
        scale = text_scale(scene) * 0.9
        for k, ((x, y), box) in enumerate(zip(feet, detections.xyxy, strict=True)):
            centre = (round(float(x)), round(float(y)))
            cv2.circle(scene, centre, self.dot_radius + 2, BLACK, -1, cv2.LINE_AA)
            cv2.circle(scene, centre, self.dot_radius, PALETTE_BGR[states[k]], -1, cv2.LINE_AA)
            if k in place_of:
                top = (round(float(box[0] + box[2]) / 2), max(12, round(float(box[1])) - 14))
                draw_tag(scene, str(place_of[k]), top, color=PALETTE_BGR[IN_QUEUE_I],
                         scale=scale)

    def _draw_panel(self, scene: np.ndarray, index: int) -> None:
        stats = self.monitor.stats()
        rows = [
            ["in queue", stats["queue_now"]],
            ["served", f"{stats['served']} ({stats['served_per_min']:.0f} per min)"],
            ["time per serve", format_seconds(stats["recent_time_per_serve_s"])],
            ["wait if you join now", format_seconds(stats["wait_if_you_join_now_s"])],
        ]
        draw_panel(scene, rows, title=f"Queue   t = {index / self.fps:.1f} s",
                   anchor=self.config.panel, opacity=0.75)

    # -- results -------------------------------------------------------------------------

    def table(self) -> list[dict]:
        """One row per ``bin_seconds``: mean and largest queue, serves, serves per minute."""
        return self.monitor.time_bins(self.config.bin_seconds)

    def summary(self) -> dict:
        return {
            "model": {
                "backend": self.config.model.backend,
                "weights": self.config.model.weights,
                "confidence": self.config.model.confidence,
                "imgsz": self.config.model.imgsz,
                "device": self.segmenter.device,
            },
            "geometry_px": {
                "lane": np.round(self.lane, 1).tolist(),
                "service": np.round(self.service, 1).tolist(),
            },
            "rules": self.config.rules.model_dump(),
            **self.monitor.stats(),
            "served_times_s": [round(t, 2) for t in self.monitor.served_times],
            "bin_seconds": self.config.bin_seconds,
            "bins": self.table(),
        }

    def finish(self, output_dir: Path, stem: str) -> dict[str, Path]:
        """Write ``<stem>_frames.csv`` (one row per frame: lane count, queue length, serves so
        far, wait estimate) and ``<stem>_queue.png`` (queue length over time)."""
        frames_path = output_dir / f"{stem}_frames.csv"
        rows = self.monitor.frames()
        if rows:
            write_table(frames_path, rows)
        else:
            with frames_path.open("w", newline="", encoding="utf-8") as handle:
                csv.writer(handle).writerow(["frame", "time_s"])
        chart_path = output_dir / f"{stem}_queue.png"
        cv2.imwrite(str(chart_path), queue_chart(self.monitor))
        return {"frames": frames_path, "chart": chart_path}


# --- the chart --------------------------------------------------------------------------------

SURFACE = (255, 255, 255)
TEXT = (25, 25, 25)
TEXT_2 = (102, 102, 102)
GRID = (232, 232, 232)
LINE = (224, 125, 37)        # #257de0: the queue length
SERVED_MARK = (148, 184, 0)  # #00b894: a serve


def queue_chart(monitor: QueueMonitor, size: tuple[int, int] = (1200, 480)) -> np.ndarray:
    """Queue length over time (step line) with a marker on the time axis for every serve.

    Drawn with OpenCV, so it needs no plotting library.
    """
    width, height = size
    image = np.full((height, width, 3), SURFACE, dtype=np.uint8)
    left, right, top, bottom = 70, 30, 60, 60
    plot_w, plot_h = width - left - right, height - top - bottom
    series = monitor.lengths
    if not series:
        return image
    t0 = series[0][0] / monitor.fps
    t1 = max(monitor.now, t0 + 1e-6)
    y_max = max(2, max(length for _, length in series) + 1)

    def px(t: float, value: float) -> tuple[int, int]:
        return (round(left + (t - t0) / (t1 - t0) * plot_w),
                round(top + plot_h - value / y_max * plot_h))

    font, small = FONT, 0.5
    step = 1 if y_max <= 8 else 2 if y_max <= 16 else 5
    for value in range(0, y_max + 1, step):
        y = px(t0, value)[1]
        cv2.line(image, (left, y), (left + plot_w, y), GRID, 1, cv2.LINE_AA)
        cv2.putText(image, str(value), (left - 30, y + 5), font, small, TEXT_2, 1, cv2.LINE_AA)
    t_step = next((s for s in (1, 2, 5, 10, 15, 30, 60, 120, 300, 600) if (t1 - t0) / s <= 12),
                  600 * math.ceil((t1 - t0) / 600 / 12))
    t = np.ceil(t0 / t_step) * t_step
    while t <= t1 + 1e-9:
        x = px(t, 0)[0]
        cv2.line(image, (x, top + plot_h), (x, top + plot_h + 5), TEXT_2, 1, cv2.LINE_AA)
        cv2.putText(image, f"{t:g}", (x - 10, top + plot_h + 22), font, small, TEXT_2, 1,
                    cv2.LINE_AA)
        t += t_step
    cv2.line(image, (left, top + plot_h), (left + plot_w, top + plot_h), TEXT_2, 1)
    cv2.putText(image, "time (s)", (left + plot_w // 2 - 30, height - 12), font, small, TEXT_2,
                1, cv2.LINE_AA)
    cv2.putText(image, "Queue length (people in the lane) over time", (left, 28), font, 0.7,
                TEXT, 2, cv2.LINE_AA)

    points = []
    for (frame, length), (next_frame, _) in zip(series, [*series[1:], (monitor.frame + 1, 0)],
                                                strict=True):
        points += [px(frame / monitor.fps, length), px(next_frame / monitor.fps, length)]
    cv2.polylines(image, [np.array(points, dtype=np.int32).reshape(-1, 1, 2)], False, LINE, 2,
                  cv2.LINE_AA)
    for served in monitor.served_times:
        _triangle(image, (px(served, 0)[0], top + plot_h - 9))

    x = width - right - 300
    cv2.line(image, (x, 24), (x + 24, 24), LINE, 2, cv2.LINE_AA)
    cv2.putText(image, "in queue", (x + 32, 29), font, small, TEXT, 1, cv2.LINE_AA)
    _triangle(image, (x + 140, 24))
    cv2.putText(image, "one served", (x + 154, 29), font, small, TEXT, 1, cv2.LINE_AA)
    return image


def _triangle(image: np.ndarray, centre: tuple[int, int]) -> None:
    x, y = centre
    triangle = np.array([[x, y - 8], [x - 7, y + 5], [x + 7, y + 5]], dtype=np.int32)
    cv2.fillPoly(image, [triangle], SERVED_MARK, cv2.LINE_AA)
    cv2.polylines(image, [triangle], True, SURFACE, 1, cv2.LINE_AA)
