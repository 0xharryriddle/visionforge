"""Traffic state: segment vehicles -> track -> map each vehicle's lowest point to the road plane
-> crossings of a measuring line per lane (flow, headways) and occupancy of a stretch (density,
speed) -> a plain-language state per carriageway.

Everything heavy lives in ``core``; the numbers are decided in ``logic.py``. This file wires the
blocks together and decides what the outputs look like.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
import supervision as sv
from chart import STATE_BGR, draw_chart
from logic import (
    STATES,
    Lane,
    RoadPlane,
    RollingWindow,
    StateThresholds,
    StateTracker,
    TrafficMonitor,
    flow_bins,
    flow_per_hour,
    harmonic_mean,
    headway_stats,
    reference_points,
    round_sig,
    touches_border,
)
from pydantic import Field, model_validator

from core.annotate import (
    BLACK,
    WHITE,
    YELLOW,
    PanelAnchor,
    SceneAnnotator,
    draw_panel,
    draw_tag,
)
from core.config import Point2, ProjectConfig, StrictModel, Units, scale_points
from core.models import Segmenter, build_segmenter
from core.runner import write_table
from core.tracking import Tracker
from core.video import VideoInfo

DEFAULT_PALETTE = ["#f47230", "#257de0", "#dc3c3d", "#9e9e9e"]
CROSSING_COLUMNS = ("time_s", "frame", "carriageway", "lane", "tracker_id", "class",
                    "speed_kmh", "headway_s", "short_headway", "merged_ids")


# --------------------------------------------------------------------------- config


class CalibrationConfig(StrictModel):
    """A rectangle on the road: 4 image points and its real size (as in speed-estimation)."""

    points: list[Point2] = Field(min_length=4, max_length=4)
    units: Units = "relative"
    width_m: float = Field(gt=0)
    length_m: float = Field(gt=0)

    @model_validator(mode="after")
    def _validate(self) -> CalibrationConfig:
        if self.units == "relative":
            for x, y in self.points:
                if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
                    raise ValueError(f"relative calibration points must be within [0, 1], got "
                                     f"({x}, {y}); set units: pixel to use pixels")
        return self

    def plane(self, width: int, height: int) -> RoadPlane:
        return RoadPlane(scale_points(self.points, self.units, width, height), self.width_m,
                         self.length_m)


class CarriagewayConfig(StrictModel):
    name: str
    travel: Literal["away", "towards"]
    """``away``: traffic moves to larger road y (from the calibration's near end to its far
    end); ``towards``: to smaller y."""
    panel: PanelAnchor = "top-left"


class LaneConfig(StrictModel):
    name: str
    carriageway: str
    x: tuple[float, float]
    """Road-plane x range (metres) between the lane's two painted lines."""
    auxiliary: bool = False

    @model_validator(mode="after")
    def _validate(self) -> LaneConfig:
        if self.x[1] <= self.x[0]:
            raise ValueError(f"lane {self.name}: x must go from smaller to larger, got {self.x}")
        return self


class MeasureConfig(StrictModel):
    line_y_m: float = 10.0
    stretch_m: tuple[float, float] = (0.0, 54.0)
    reference_band: float = Field(0.06, gt=0, le=1)
    speed_window_s: float = Field(1.0, gt=0)
    lane_window_s: float = Field(0.3, ge=0)
    min_headway_s: float = Field(1.0, ge=0)
    bin_seconds: float = Field(5.0, gt=0)
    tailgating_s: float = Field(2.0, gt=0)

    @model_validator(mode="after")
    def _validate(self) -> MeasureConfig:
        if self.stretch_m[1] <= self.stretch_m[0]:
            raise ValueError(f"stretch_m must go from smaller to larger y, got {self.stretch_m}")
        return self


class StateConfig(StrictModel):
    window_seconds: float = Field(5.0, gt=0)
    free_kmh: float = Field(70.0, gt=0)
    dense_density: float = Field(20.0, gt=0)
    queue_kmh: float = Field(30.0, gt=0)
    queue_density: float = Field(45.0, gt=0)
    hold_seconds: float = Field(1.0, ge=0)
    margin: float = Field(0.1, ge=0, lt=1)
    warmup_seconds: float = Field(1.0, ge=0)
    """No state is named until the window holds this much video (tracks need to settle)."""

    def thresholds(self) -> StateThresholds:
        return StateThresholds(self.free_kmh, self.queue_kmh, self.dense_density,
                               self.queue_density)


class TrafficStateConfig(ProjectConfig):
    """``config.yaml`` schema: the shared project fields plus road geometry and settings."""

    calibration: CalibrationConfig
    carriageways: list[CarriagewayConfig] = Field(min_length=1)
    lanes: list[LaneConfig] = Field(min_length=1)
    measure: MeasureConfig = Field(default_factory=MeasureConfig)
    state: StateConfig = Field(default_factory=StateConfig)

    @model_validator(mode="after")
    def _validate(self) -> TrafficStateConfig:
        names = [c.name for c in self.carriageways]
        if len(set(names)) != len(names):
            raise ValueError("carriageway names must be unique")
        lane_names = [lane.name for lane in self.lanes]
        if len(set(lane_names)) != len(lane_names):
            raise ValueError("lane names must be unique")
        for lane in self.lanes:
            if lane.carriageway not in names:
                raise ValueError(f"lane {lane.name}: unknown carriageway {lane.carriageway!r}")
        spans = sorted(lane.x for lane in self.lanes)
        for (_, end), (start, _) in zip(spans, spans[1:], strict=False):
            if start < end - 1e-9:
                raise ValueError("lanes must not overlap")
        for name in names:  # densities are given per through lane of each carriageway
            if not any(lane.carriageway == name and not lane.auxiliary for lane in self.lanes):
                raise ValueError(f"carriageway {name!r} needs at least one through lane "
                                 "(a lane with auxiliary: false); add one or remove the "
                                 "carriageway")
        return self


class RoadOverlay:
    """The fixed drawing: the stretch of each carriageway (outline and light fill), the lane
    lines inside it, the measuring line and a tag per lane, precomputed in pixels."""

    def __init__(self, plane: RoadPlane, lanes: list[Lane], line_y: float,
                 stretch: tuple[float, float]) -> None:
        y0, y1 = stretch

        def polyline(points: list[tuple[float, float]]) -> np.ndarray:
            return np.rint(plane.to_image(points)).astype(np.int32)

        self.stretch_px: dict[str, np.ndarray] = {}
        self.line_px: dict[str, np.ndarray] = {}
        for name in dict.fromkeys(lane.carriageway for lane in lanes):
            mine = [lane for lane in lanes if lane.carriageway == name]
            a, b = min(lane.x_min for lane in mine), max(lane.x_max for lane in mine)
            self.stretch_px[name] = polyline([(a, y) for y in np.linspace(y0, y1, 12)]
                                             + [(b, y) for y in np.linspace(y1, y0, 12)])
            self.line_px[name] = polyline([(x, line_y) for x in np.linspace(a, b, 8)])
        edges = sorted({lane.x_min for lane in lanes} | {lane.x_max for lane in lanes})
        self.lane_lines_px = [polyline([(x, y) for y in np.linspace(y0, y1, 12)]) for x in edges]
        self.tags = []
        for lane in lanes:  # just short of the stretch's near end
            x, y = plane.to_image([((lane.x_min + lane.x_max) / 2, y0 - 2.5)])[0]
            self.tags.append((lane.name, (round(float(x)), round(float(y)))))

    def draw(self, scene: np.ndarray, colours: dict[str, tuple[int, int, int]]) -> np.ndarray:
        """Draw in place; ``colours`` gives each carriageway's stretch colour (BGR)."""
        overlay = scene.copy()
        for name, outline in self.stretch_px.items():
            cv2.fillPoly(overlay, [outline], colours.get(name, WHITE))
        cv2.addWeighted(overlay, 0.12, scene, 0.88, 0, dst=scene)
        thin = max(1, round(min(scene.shape[:2]) / 720))
        for polyline in self.lane_lines_px:
            cv2.polylines(scene, [polyline], False, (235, 235, 235), thin, cv2.LINE_AA)
        width = max(2, round(min(scene.shape[:2]) / 240))
        for name, outline in self.stretch_px.items():
            cv2.polylines(scene, [outline], True, colours.get(name, WHITE), thin + 1,
                          cv2.LINE_AA)
            cv2.polylines(scene, [self.line_px[name]], False, BLACK, width + 2, cv2.LINE_AA)
            cv2.polylines(scene, [self.line_px[name]], False, YELLOW, width, cv2.LINE_AA)
        scale = min(scene.shape[:2]) / 720 * 0.45
        for name, centre in self.tags:
            draw_tag(scene, name, centre, color=(235, 235, 235), scale=scale)
        return scene


# --------------------------------------------------------------------------- pipeline


class TrafficStatePipeline:
    """Implements ``core.runner.FramePipeline``."""

    def __init__(self, config: TrafficStateConfig, segmenter: Segmenter | None = None) -> None:
        self.config = config
        self.segmenter = segmenter or build_segmenter(config.model)
        self.class_names = self.segmenter.class_names
        carriageways = len(config.carriageways)
        palette = list(config.annotation.palette or DEFAULT_PALETTE)
        # One colour per carriageway, then "short headway" and "off the lanes"; pad with grey.
        self.palette = palette + ["#9e9e9e"] * max(0, carriageways + 2 - len(palette))
        self.short_slot, self.off_slot = carriageways, carriageways + 1
        self.lanes = [Lane(lane.name, lane.carriageway, lane.x[0], lane.x[1], lane.auxiliary)
                      for lane in config.lanes]
        self.carriageway_names = [c.name for c in config.carriageways]

    def start(self, info: VideoInfo) -> None:
        self.info = info
        self.plane = self.config.calibration.plane(info.width, info.height)
        measure = self.config.measure
        directions = {c.name: 1 if c.travel == "away" else -1 for c in self.config.carriageways}
        self.monitor = TrafficMonitor(
            self.plane, self.lanes, directions, measure.line_y_m, measure.stretch_m, info.fps,
            speed_window_s=measure.speed_window_s, lane_window_s=measure.lane_window_s,
            min_headway_s=measure.min_headway_s,
        )
        self.tracker = Tracker(info.fps, self.config.tracker)
        annotation = self.config.annotation.model_copy(update={"palette": self.palette})
        self.annotator = SceneAnnotator.from_config(info.resolution_wh, annotation)
        thickness = sv.calculate_optimal_line_thickness(resolution_wh=info.resolution_wh)
        self.labeller = sv.LabelAnnotator(
            color=sv.ColorPalette.from_hex(self.palette),
            text_scale=sv.calculate_optimal_text_scale(resolution_wh=info.resolution_wh) * 0.9,
            text_thickness=max(1, thickness // 2), text_padding=3,
            text_position=sv.Position.BOTTOM_CENTER, smart_position=True,
        )
        state = self.config.state
        self.windows = {name: RollingWindow(state.window_seconds)
                        for name in self.carriageway_names}
        self.states = {name: StateTracker(state.thresholds(), state.hold_seconds, state.margin)
                       for name in self.carriageway_names}
        self.live: dict[str, tuple[float, float | None]] = {}
        self.window_log: list[dict] = []
        self.dot_radius = max(2, round(min(info.width, info.height) / 240))
        self.overlay = RoadOverlay(self.plane, self.lanes, measure.line_y_m, measure.stretch_m)

    # ------------------------------------------------------------------ geometry

    def _through_lanes(self, carriageway: str) -> int:
        return sum(1 for lane in self.lanes
                   if lane.carriageway == carriageway and not lane.auxiliary)

    # ------------------------------------------------------------------ per frame

    def process(self, frame: np.ndarray, index: int) -> np.ndarray:
        tracked = self.tracker.update(self.segmenter.predict(frame))
        if len(tracked):
            points = reference_points(tracked.xyxy, tracked.mask,
                                      self.config.measure.reference_band)
            usable = ~touches_border(tracked.xyxy, self.info.width, self.info.height)
            ids, classes = tracked.tracker_id, tracked.class_id
        else:
            points, usable, ids, classes = np.zeros((0, 2)), np.zeros(0, bool), [], []
        self.monitor.update(index, ids, classes, points, usable)
        self._update_states(index / self.info.fps)

        scene = self._draw_zones(frame.copy())
        if len(tracked):
            scene = self._draw_vehicles(scene, tracked, points, usable)
        for carriageway in self.config.carriageways:
            self._draw_panel(scene, carriageway)
        return scene

    def _update_states(self, now: float) -> None:
        counts, sums, speed_n = (self.monitor.counts[-1], self.monitor.speed_sums[-1],
                                 self.monitor.speed_counts[-1])
        length = self.monitor.stretch_length_m
        entry: dict[str, object] = {"time_s": round(now, 3)}
        for name in self.carriageway_names:
            lanes = self.monitor.lane_indices(name)
            window = self.windows[name]
            window.add(now, float(counts[lanes].sum()), float(sums[lanes].sum()),
                       int(speed_n[lanes].sum()))
            density, speed, covered = window.values(length)
            per_lane = density / self._through_lanes(name)
            self.live[name] = (per_lane, speed)
            state = self.states[name].state
            if covered + 1 / self.info.fps >= self.config.state.warmup_seconds - 1e-9:
                state = self.states[name].update(now, speed, per_lane)
            entry[name] = {"density_veh_km_lane": round(per_lane, 2),
                           "speed_kmh": None if speed is None else round(speed, 1),
                           "state": state}
        self.window_log.append(entry)

    # ------------------------------------------------------------------ drawing

    def _draw_zones(self, scene: np.ndarray) -> np.ndarray:
        colours = {name: STATE_BGR.get(self.states[name].state or "", WHITE)
                   for name in self.carriageway_names}
        return self.overlay.draw(scene, colours)

    def _carriageway_slot(self, x_road: float) -> int:
        lane = next((lane for lane in self.lanes if lane.x_min <= x_road < lane.x_max), None)
        return self.off_slot if lane is None else self.carriageway_names.index(lane.carriageway)

    def _draw_vehicles(self, scene: np.ndarray, tracked: sv.Detections, points: np.ndarray,
                       usable: np.ndarray) -> np.ndarray:
        road = self.plane.to_road(points)
        slots = np.array([self._carriageway_slot(float(x)) for x, _ in road], dtype=int)
        scene = self.annotator.draw(scene, tracked, None, color_index=slots)
        palette = sv.ColorPalette.from_hex(self.palette)
        for (x, y), slot, ok in zip(points, slots, usable, strict=True):
            if not ok:
                continue
            centre = (round(float(x)), round(float(y)))
            cv2.circle(scene, centre, self.dot_radius + 2, BLACK, -1, cv2.LINE_AA)
            cv2.circle(scene, centre, self.dot_radius, palette.by_idx(int(slot)).as_bgr(), -1,
                       cv2.LINE_AA)
        # Label every vehicle that has crossed the line with its headway in its lane.
        self.monitor.sorted_crossings()  # fills in headways
        tailgating = self.config.measure.tailgating_s
        chosen, labels, colours = [], [], []
        for index, tracker_id in enumerate(tracked.tracker_id):
            track = self.monitor.tracks.get(int(tracker_id))
            crossing = None if track is None else track.crossing
            if crossing is None:
                continue
            lane = self.lanes[crossing.lane]
            if crossing.headway_s is None:
                text, slot = f"{lane.name} first", self.carriageway_names.index(lane.carriageway)
            else:
                short = crossing.headway_s < tailgating
                text = f"{lane.name} {crossing.headway_s:.1f} s"
                slot = self.short_slot if short else \
                    self.carriageway_names.index(lane.carriageway)
            chosen.append(index)
            labels.append(text)
            colours.append(slot)
        if chosen and self.config.annotation.show_labels:
            scene = self.labeller.annotate(scene, tracked[np.array(chosen)], labels,
                                           custom_color_lookup=np.array(colours))
        return scene

    def _draw_panel(self, scene: np.ndarray, carriageway: CarriagewayConfig) -> None:
        name = carriageway.name
        lanes = set(self.monitor.lane_indices(name))
        crossings = [c for c in self.monitor.crossings if c.lane in lanes]
        elapsed = self.monitor.duration_s()
        state = self.config.state
        per_lane, speed = self.live.get(name, (0.0, None))
        flow = flow_per_hour(len(crossings), elapsed)
        headways = [c.headway_s for c in crossings if c.headway_s is not None]
        short = sum(h < self.config.measure.tailgating_s for h in headways)
        enough = elapsed >= self.config.measure.bin_seconds and crossings
        rows = [
            ["at the line", f"{len(crossings)} veh in {elapsed:.0f} s"],
            ["flow", f"~{round_sig(flow, 2):.0f} veh/h" if enough else "-"],
            [f"density, {state.window_seconds:g} s", f"{round_sig(per_lane, 2):g} veh/km/lane"],
            [f"speed, {state.window_seconds:g} s", "-" if speed is None else f"{speed:.0f} km/h"],
            [f"headway < {self.config.measure.tailgating_s:g} s", f"{short} of {len(headways)}"],
        ]
        title = f"{name}: {(self.states[name].state or '-').upper()}"
        draw_panel(scene, rows, title=title, anchor=carriageway.panel)

    # ------------------------------------------------------------------ results

    def _lane_name(self, index: int) -> str:
        return self.lanes[index].name

    def _class_name(self, class_id: int) -> str:
        return self.class_names.get(int(class_id), str(class_id))

    def _group(self, lane_indices: list[int]) -> dict:
        """Statistics of one carriageway or lane (``lane_indices``)."""
        monitor = self.monitor
        duration = monitor.duration_s()
        crossings = [c for c in monitor.sorted_crossings() if c.lane in lane_indices]
        density, speed, frames = monitor.stretch_stats(lane_indices)
        headways = [c.headway_s for c in crossings if c.headway_s is not None]
        flow = flow_per_hour(len(crossings), duration)
        kv = density * speed if speed is not None else None
        return {
            "vehicles_at_line": len(crossings),
            "seconds": round(duration, 2),
            "flow_veh_h": round_sig(flow, 2),
            "bins": self._bins(lane_indices, crossings, duration),
            "density_veh_km": round_sig(density, 2),
            "mean_vehicles_in_stretch": round(density * monitor.stretch_length_m / 1000, 2),
            "frames": frames,
            "space_mean_speed_kmh": None if speed is None else round(speed, 1),
            "harmonic_mean_speed_at_line_kmh": _round(harmonic_mean(
                [c.speed_kmh for c in crossings]), 1),
            "k_times_v_veh_h": round_sig(kv, 2),
            "q_over_kv": None if not kv else round(flow / kv, 2),
            "headways_s": [round(h, 2) for h in headways],
            "headway": headway_stats(headways, self.config.measure.tailgating_s),
        }

    def _bins(self, lane_indices: list[int], crossings: list, duration: float) -> list[dict]:
        """Flow at the line and density/speed on the stretch per time bin."""
        start = self.monitor.frame_times[0] if self.monitor.frame_times else 0.0
        bins = flow_bins([c.time_s for c in crossings], duration,
                         self.config.measure.bin_seconds, start)
        for entry in bins:
            density, speed, _ = self.monitor.stretch_stats(lane_indices, entry["from_s"],
                                                           entry["to_s"])
            entry["flow_veh_h"] = round_sig(flow_per_hour(entry["vehicles"], entry["seconds"]), 2)
            entry["density_veh_km"] = round_sig(density, 2)
            entry["speed_kmh"] = _round(speed, 1)
        return bins

    def _results(self) -> dict[str, dict]:
        results = {}
        for name in self.carriageway_names:
            lanes = self.monitor.lane_indices(name)
            group = self._group(lanes)
            through = self._through_lanes(name)
            density = group["density_veh_km"] or 0.0
            group["through_lanes"] = through
            group["density_veh_km_lane"] = round_sig(density / through, 2)
            tracker = self.states[name]
            shares = Counter()
            for segment in tracker.timeline:
                shares[segment["state"]] += segment["to_s"] - segment["from_s"]
            group["state_timeline"] = tracker.timeline
            group["state"] = shares.most_common(1)[0][0] if shares else None
            group["state_seconds"] = {state: round(shares.get(state, 0.0), 2) for state in STATES}
            group["lanes"] = {self._lane_name(i): self._group([i]) for i in lanes}
            results[name] = group
        return results

    def table(self) -> list[dict]:
        """One row per carriageway (lane ``all``), then one per lane."""
        rows = []
        for name, group in self._results().items():
            entries = [("all", group, group["density_veh_km_lane"], group["state"])]
            entries += [(lane, values, values["density_veh_km"], "")
                        for lane, values in group["lanes"].items()]
            for lane, values, per_lane, state in entries:
                headway = values["headway"]
                rows.append({
                    "carriageway": name,
                    "lane": lane,
                    "vehicles": values["vehicles_at_line"],
                    "seconds": values["seconds"],
                    "flow_veh_h": _whole(values["flow_veh_h"]),
                    "density_veh_km": values["density_veh_km"],
                    "per_lane_veh_km": per_lane,
                    "speed_kmh": _whole(values["space_mean_speed_kmh"]),
                    "k_x_v_veh_h": _whole(values["k_times_v_veh_h"]),
                    "headways": headway["headways"],
                    "median_headway_s": headway["median_s"],
                    "below_threshold": headway["below_threshold"],
                    "state": state,
                })
        return rows

    def crossing_rows(self) -> list[dict]:
        fps = self.info.fps
        tailgating = self.config.measure.tailgating_s
        return [
            {
                "time_s": round(c.time_s, 3),
                "frame": round(c.time_s * fps, 1),
                "carriageway": self.lanes[c.lane].carriageway,
                "lane": self._lane_name(c.lane),
                "tracker_id": c.tracker_id,
                "class": self._class_name(c.class_id),
                "speed_kmh": _round(c.speed_kmh, 1),
                "headway_s": _round(c.headway_s, 2),
                "short_headway": c.headway_s is not None and c.headway_s < tailgating,
                "merged_ids": " ".join(str(i) for i in c.merged_ids),
            }
            for c in self.monitor.sorted_crossings()
        ]

    def summary(self) -> dict:
        measure = self.config.measure
        calibration = self.config.calibration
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
                "width_m": calibration.width_m,
                "length_m": calibration.length_m,
                "image_to_road_homography": np.round(self.plane.matrix, 8).tolist(),
            },
            "lanes": [{"name": lane.name, "carriageway": lane.carriageway,
                       "x_m": [lane.x_min, lane.x_max], "auxiliary": lane.auxiliary}
                      for lane in self.lanes],
            "measure": measure.model_dump(),
            "stretch_length_m": self.monitor.stretch_length_m,
            "state_thresholds": self.config.state.model_dump(),
            "duration_s": round(self.monitor.duration_s(), 3),
            "note": ("Rates are extrapolated from a short clip: flow_veh_h is "
                     "vehicles_at_line * 3600 / seconds, with the count behind it given next "
                     "to it. Headway statistics come from a handful of gaps per lane."),
            "carriageways": self._results(),
            "crossings": self.crossing_rows(),
            "windows": self.window_log[:: max(1, round(self.info.fps / 2))],
        }

    def finish(self, output_dir: Path, stem: str) -> dict[str, Path]:
        """Crossings table and the chart next to the standard outputs."""
        path = output_dir / f"{stem}_crossings.csv"
        rows = self.crossing_rows()
        if rows:
            write_table(path, rows)
        else:
            path.write_text(",".join(CROSSING_COLUMNS) + "\n", encoding="utf-8")
        chart = output_dir / f"{stem}_chart.png"
        image = draw_chart(self._results(), self.palette, self.config.state.thresholds(),
                           self.config.measure.tailgating_s, self.monitor.duration_s())
        cv2.imwrite(str(chart), image)
        return {"crossings": path, "chart": chart}


def _round(value: float | None, digits: int) -> float | None:
    return None if value is None else round(value, digits)


def _whole(value: float | None) -> int | None:
    return None if value is None else int(round(value))

