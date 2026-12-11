"""Path patterns: segment -> track -> each object's ground point -> routes learned from the
trajectories -> trajectories unlike those routes.

Two modes:

* **learn** (default): routes need every trajectory of the video before anything can be
  coloured, so the video is read twice. :meth:`PathPatternsPipeline.detect` runs the model and
  the tracker over the whole file and keeps the tracked objects (boxes, ground points and the
  mask inside each box, bit-packed); the routes are learned from them; then ``run_pipeline``
  replays the video and draws from the kept objects, without running the model again.
* **score**: routes saved earlier (``--routes routes.json``) are loaded; one pass over the
  video, live, as a deployment would run: each object is assigned to a route as soon as only
  one route fits its path so far, and flagged as soon as its path shows it.

Everything heavy lives in ``core``; the numbers are decided in ``logic.py``.
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable
from dataclasses import asdict, replace
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
import supervision as sv
from chart import RED, UNDECIDED, RoutesOverlay, draw_routes_image, route_colours
from logic import (
    FLAG_REASONS,
    OFF_ROUTE,
    REASON_TEXT,
    STOPPED,
    WRONG_WAY,
    LinkSettings,
    LiveLinker,
    RouteModel,
    RouteSettings,
    Track,
    TrackBuilder,
    Verdict,
    assignment_delay,
    judge,
    learn_routes,
    link_tracks,
    live_route,
    model_from_dict,
    model_to_dict,
    path_length,
    smooth,
    usable,
)
from pydantic import Field

from core.annotate import BLACK, PanelAnchor, SceneAnnotator, draw_panel, draw_tag
from core.config import ProjectConfig, StrictModel
from core.models import Segmenter, build_segmenter
from core.runner import write_table
from core.tracking import Tracker
from core.video import LiveSource, VideoInfo, open_frames

ROUTE_PALETTE = ["#2e86de", "#20bf6b", "#fa8231", "#8854d0", "#0fb9b1", "#f7b731", "#f368e0",
                 "#a5673f"]
"""One colour per route, in order (wraps around). Red is kept for unusual trajectories."""
TRAJECTORY_COLUMNS = ("object", "tracker_ids", "class", "first_s", "last_s", "length_px",
                      "status", "route", "score", "routes_that_fit", "flags", "flag_times_s",
                      "longest_stop_s")
LIVE_JUDGE_FRAMES = 5
"""Score mode judges the paths seen so far once per this many frames of video."""
SHORT_REASON = {OFF_ROUTE: "OFF ROUTE", WRONG_WAY: "WRONG WAY", STOPPED: "STOPPED"}
UNUSUAL_MEANING = ("unlike the routes seen in the learning video; not dangerous or illegal, "
                   "and nothing about the driver or person")


class RoutesConfig(StrictModel):
    """How tracks become routes. Distances are fractions of the frame diagonal."""

    points: int = Field(24, ge=4)
    """Positions every path is resampled to."""
    threshold: float = Field(0.035, gt=0.0)
    """Tracks further apart than this (both ways) are not one route."""
    direction_weight: float = Field(0.2, ge=0.0)
    """Penalty for moving the opposite way, added at every point."""
    quantile: float = Field(0.9, gt=0.0, le=1.0)
    """Quantile of the point distances that gives the distance between two paths."""
    min_objects: int = Field(2, ge=1)
    """Objects a group of tracks needs to be a route."""
    min_spread: float = Field(0.01, gt=0.0)
    """Floor of a route's spread."""
    unusual: float = Field(3.0, gt=0.0)
    """A path further than this many spreads from every route is off-route."""
    min_length: float = Field(0.05, ge=0.0)
    """Tracks that never got this far around (bounding-box diagonal) are not used."""
    min_assign_length: float = Field(0.03, ge=0.0)
    """A path seen so far is matched to the routes from this length on."""
    smooth_seconds: float = Field(0.2, ge=0.0)
    """Moving average applied to each track before it becomes a path."""


class StopsConfig(StrictModel):
    """When standing still is unusual."""

    seconds: float = Field(4.0, gt=0.0)
    """Standing still at least this long is a stop."""
    speed: float = Field(0.01, gt=0.0)
    """Slower than this (fractions of the frame diagonal per second) is standing still."""
    normal_fraction: float = Field(0.25, ge=0.0, le=1.0)
    """A stop is unusual on a stretch of its route where fewer of the route's objects stopped."""
    stretches: int = Field(10, ge=1)
    """Stretches along each route over which stops are counted."""


class LinkingConfig(StrictModel):
    """Re-joining tracks the tracker broke (0 seconds = off)."""

    seconds: float = Field(1.5, ge=0.0)
    """A new id may continue a lost object for this long after it was lost ..."""
    distance: float = Field(0.25, ge=0.0)
    """... at most this fraction of the frame width away."""


class PathPatternsConfig(ProjectConfig):
    """``config.yaml`` schema."""

    ground_point: Literal["mask_bottom", "bottom_center"] = "mask_bottom"
    """``mask_bottom``: lowest row of the mask, at the mean column of its bottom band
    (vehicles); ``bottom_center``: middle of the box's bottom edge (people)."""
    reference_band: float = Field(0.06, gt=0.0, le=1.0)
    """Bottom band of the mask (fraction of its height) for ``mask_bottom``."""
    routes: RoutesConfig = Field(default_factory=RoutesConfig)
    stops: StopsConfig = Field(default_factory=StopsConfig)
    linking: LinkingConfig = Field(default_factory=LinkingConfig)
    trace_seconds: float = Field(1.5, ge=0.0)
    """Length of the trail drawn behind each object."""
    panel: PanelAnchor = "top-left"
    route_palette: list[str] = Field(default_factory=lambda: list(ROUTE_PALETTE), min_length=1)


# --------------------------------------------------------------------------- ground point
# reference_points and touches_border are copied from projects/traffic-state/logic.py
# (projects never import each other).


def reference_points(xyxy: np.ndarray, masks: np.ndarray | None, band: float = 0.06
                     ) -> np.ndarray:
    """The pixel each vehicle stands on: ``(N, 2)`` as ``(x, y)``.

    ``y`` is the lower edge of the mask's lowest row; ``x`` the mean column of the mask pixels
    in its bottom ``band`` (a fraction of the mask height, at least 2 rows). Without a mask (or
    an empty one) the box's bottom-centre is used.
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


def touches_border(xyxy: np.ndarray, width: int, height: int, margin: float = 2.0) -> np.ndarray:
    """Which boxes touch the frame edge (their lowest point is then not the object's)."""
    boxes = np.asarray(xyxy, dtype=np.float64).reshape(-1, 4)
    return ((boxes[:, 0] <= margin) | (boxes[:, 1] <= margin)
            | (boxes[:, 2] >= width - 1 - margin) | (boxes[:, 3] >= height - 1 - margin))


# --------------------------------------------------------------------------- kept detections


class KeptFrame:
    """One frame's tracked objects, small enough to keep for a whole video: boxes, ids,
    classes, ground points, border flags and each mask cropped to its box and bit-packed."""

    def __init__(self, detections: sv.Detections, points: np.ndarray, border: np.ndarray
                 ) -> None:
        if len(detections) == 0:
            detections = sv.Detections(xyxy=np.zeros((0, 4), np.float32),
                                       class_id=np.zeros(0, int), tracker_id=np.zeros(0, int))
        self.xyxy = detections.xyxy.astype(np.float32)
        self.confidence = (None if detections.confidence is None
                           else detections.confidence.astype(np.float32))
        self.class_id = detections.class_id.astype(int)
        self.tracker_id = detections.tracker_id.astype(int)
        self.points = np.asarray(points, dtype=np.float32).reshape(-1, 2)
        self.border = np.asarray(border, dtype=bool)
        self.masks: list[tuple[int, int, int, int, np.ndarray]] | None = None
        if detections.mask is not None:
            height, width = detections.mask.shape[1:3]
            self.shape = (height, width)
            self.masks = []
            for mask, (x0, y0, x1, y1) in zip(detections.mask, self.xyxy, strict=True):
                left, top = max(0, int(x0)), max(0, int(y0))
                right, bottom = min(width, int(math.ceil(x1)) + 1), min(height,
                                                                        int(math.ceil(y1)) + 1)
                crop = mask[top:bottom, left:right]
                self.masks.append((left, top, crop.shape[1], crop.shape[0],
                                   np.packbits(crop, axis=None)))

    def detections(self) -> sv.Detections:
        """The frame's objects back as ``sv.Detections`` (full-frame masks)."""
        if len(self.xyxy) == 0:
            return sv.Detections.empty()
        mask = None
        if self.masks is not None:
            mask = np.zeros((len(self.masks), *self.shape), dtype=bool)
            for index, (left, top, width, height, packed) in enumerate(self.masks):
                crop = np.unpackbits(packed, count=width * height).reshape(height, width)
                mask[index, top:top + height, left:left + width] = crop.astype(bool)
        return sv.Detections(xyxy=self.xyxy, mask=mask, confidence=self.confidence,
                             class_id=self.class_id, tracker_id=self.tracker_id)


# --------------------------------------------------------------------------- the pipeline


def odd(value: float) -> int:
    """Nearest odd integer, at least 1 (a centred moving-average window)."""
    return max(1, int(round(value)) | 1)


def route_settings(config: PathPatternsConfig, width: int, height: int, fps: float
                   ) -> RouteSettings:
    """The config's relative settings in pixels for a ``width`` x ``height`` frame."""
    diagonal = math.hypot(width, height)
    routes, stops = config.routes, config.stops
    return RouteSettings(
        points=routes.points, quantile=routes.quantile, threshold=routes.threshold * diagonal,
        direction_weight=routes.direction_weight * diagonal, min_objects=routes.min_objects,
        min_spread=routes.min_spread * diagonal, unusual=routes.unusual,
        min_length=routes.min_length * diagonal,
        min_assign_length=routes.min_assign_length * diagonal,
        smooth_window=odd(routes.smooth_seconds * fps), stop_seconds=stops.seconds,
        stop_speed=stops.speed * diagonal, normal_stop_fraction=stops.normal_fraction,
        stop_bins=stops.stretches)


def link_settings(config: PathPatternsConfig, width: int, fps: float) -> LinkSettings:
    return LinkSettings(max_gap=round(config.linking.seconds * fps),
                        max_distance=config.linking.distance * width,
                        velocity_frames=max(2, round(fps)), min_frames=max(2, round(0.3 * fps)),
                        tolerance=0.02 * width)


def load_routes(path: str | Path) -> dict:
    """Read a routes file (JSON written by a learning run)."""
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot read routes file {path}: {error}") from None


class PathPatternsPipeline:
    """Implements ``core.runner.FramePipeline``.

    Args:
        config: The project configuration.
        segmenter: The model (tests pass a fake one).
        routes: Routes saved by an earlier run (the data of a routes file): score mode.
            Without it, routes are learned from the video itself (call :meth:`detect` first).
    """

    def __init__(self, config: PathPatternsConfig, segmenter: Segmenter | None = None,
                 routes: dict | None = None) -> None:
        self.config = config
        self.segmenter = segmenter or build_segmenter(config.model)
        self.class_names = self.segmenter.class_names
        self.saved_routes = routes
        self.mode = "score" if routes is not None else "learn"
        if routes is not None:
            model_from_dict(routes)  # fail early on a broken file
        self.kept: list[KeptFrame] | None = None
        self.detect_seconds = 0.0
        self.model: RouteModel | None = None
        self.palette = list(config.route_palette)

    # ------------------------------------------------------------------ detection pass

    def _observe(self, frame: np.ndarray) -> tuple[sv.Detections, np.ndarray, np.ndarray]:
        tracked = self.tracker.update(self.segmenter.predict(frame))
        if len(tracked) == 0:
            return tracked, np.zeros((0, 2)), np.zeros(0, dtype=bool)
        if self.config.ground_point == "mask_bottom":
            points = reference_points(tracked.xyxy, tracked.mask, self.config.reference_band)
        else:
            points = tracked.get_anchors_coordinates(sv.Position.BOTTOM_CENTER)
        height, width = frame.shape[:2]
        return tracked, np.asarray(points, dtype=np.float64), touches_border(tracked.xyxy,
                                                                             width, height)

    def detect(self, source: str | Path, max_frames: int | None = None,
               progress: Callable[[int, int | None], None] | None = None) -> None:
        """Learn mode, first pass: model and tracker over the whole video, objects kept,
        routes learned. ``max_frames`` must match the second pass."""
        if self.mode != "learn":
            raise RuntimeError("detect() is for learning; with saved routes run one pass")
        if isinstance(source, LiveSource):
            raise ValueError("learning routes needs the whole video before anything can be "
                             "drawn, so it needs a file; for a camera or stream, learn on a "
                             "recording first and pass --routes routes.json")
        started = time.perf_counter()
        info, frames = open_frames(Path(source), max_frames)
        total = info.total_frames if max_frames is None else min(info.total_frames or max_frames,
                                                                 max_frames)
        self.tracker = Tracker(info.fps, self.config.tracker)
        self.kept = []
        builder = TrackBuilder()
        for index, frame in enumerate(frames):
            tracked, points, border = self._observe(frame)
            self.kept.append(KeptFrame(tracked, points, border))
            if len(tracked):
                builder.add(index, tracked.tracker_id, tracked.class_id, points, border)
            if progress is not None:
                progress(index + 1, total)
        if not self.kept:
            raise RuntimeError(f"No frames could be read from {source}")
        self.detect_seconds = time.perf_counter() - started
        self._learn(builder.tracks(), info, Path(source).name)

    def _learn(self, raw: list[Track], info: VideoInfo, name: str) -> None:
        settings = route_settings(self.config, info.width, info.height, info.fps)
        tracks = raw
        if self.config.linking.seconds > 0:
            tracks = link_tracks(raw, link_settings(self.config, info.width, info.fps))
        self.raw_count = len(raw)
        self.tracks = {t.track_id: t for t in tracks}
        self.object_of = {i: t.track_id for t in tracks for i in t.tracker_ids}
        self.model = learn_routes(tracks, info.fps, info.width, info.height, settings, name)
        self.verdicts = {t.track_id: judge(t, self.model) for t in tracks
                         if usable(t, settings)}

    # ------------------------------------------------------------------ per frame

    def start(self, info: VideoInfo) -> None:
        self.info = info
        self.fps = info.fps
        if self.mode == "learn":
            if self.kept is None:
                raise RuntimeError("learn mode reads the video twice: call detect(source) "
                                   "before run_pipeline, or pass saved routes")
        else:
            self.model = model_from_dict(self.saved_routes, info.width, info.height, info.fps)
            settings = route_settings(self.config, info.width, info.height, info.fps)
            self.model.settings = self._judging(self.model.settings, settings)
            self.tracker = Tracker(info.fps, self.config.tracker)
            self.linker = LiveLinker(link_settings(self.config, info.width, info.fps)
                                     if self.config.linking.seconds > 0
                                     else LinkSettings(max_gap=0))
            self.live_flags: dict[int, dict[str, int]] = {}
            self.last_judged = -LIVE_JUDGE_FRAMES
            self.verdicts = {}
        annotation = self.config.annotation.model_copy(
            update={"palette": self.annotator_palette()})
        self.annotator = SceneAnnotator.from_config(info.resolution_wh, annotation)
        self.colours = route_colours(len(self.model.routes), self.palette)
        self.overlay = RoutesOverlay((info.height, info.width), self.model.routes, self.colours)
        self.thickness = max(2, round(min(info.width, info.height) / 300))
        self.last_index = -1
        self.background: np.ndarray | None = None
        self.latest_route: dict[int, int] = {}
        self.seen_flagged: set[int] = set()

    @staticmethod
    def _judging(saved: RouteSettings, configured: RouteSettings) -> RouteSettings:
        """Score mode: the routes' shape settings come from the file, the judging thresholds
        (unusual score, stops) from this run's config."""
        return replace(saved, unusual=configured.unusual, stop_seconds=configured.stop_seconds,
                       stop_speed=configured.stop_speed,
                       normal_stop_fraction=configured.normal_stop_fraction)

    def process(self, frame: np.ndarray, index: int) -> np.ndarray:
        if self.background is None:
            self.background = frame.copy()
        self.last_index = index
        if self.mode == "learn":
            kept = self.kept[index] if index < len(self.kept) else None
            tracked = kept.detections() if kept is not None else sv.Detections.empty()
            objects = [self.object_of.get(int(t), int(t)) for t in tracked.tracker_id] \
                if len(tracked) else []
            prefixes = [self._prefix(o, index) for o in objects]
            flags = [self._flags_at(o, index) for o in objects]
        else:
            tracked, points, border = self._observe(frame)
            objects = self.linker.update(index, tracked.tracker_id, tracked.class_id, points,
                                         border) if len(tracked) else \
                self.linker.update(index, [], [], np.zeros((0, 2)), [])
            prefixes = [self.linker.track_of(o) for o in objects]
            # Judge every 5 frames of video: by index difference, since a live source skips.
            judge_now = index - self.last_judged >= LIVE_JUDGE_FRAMES
            if judge_now:
                self.last_judged = index
            flags = [self._live_flags(o, p, index, judge_now)
                     for o, p in zip(objects, prefixes, strict=True)]
        routes = [live_route(p, self.model.routes, self.model.settings) for p in prefixes]
        for obj, route, flag in zip(objects, routes, flags, strict=True):
            if route is not None:
                self.latest_route[obj] = route
            if flag:
                self.seen_flagged.add(obj)
        return self._draw(frame, index, tracked, objects, prefixes, routes, flags)

    def _prefix(self, object_id: int, index: int) -> Track | None:
        track = self.tracks.get(object_id)
        return None if track is None else track.until(index)

    def _flags_at(self, object_id: int, index: int) -> list[str]:
        verdict = self.verdicts.get(object_id)
        if verdict is None:
            return []
        return list(dict.fromkeys(f.reason for f in verdict.flags if f.frame <= index))

    def _live_flags(self, object_id: int, track: Track | None, index: int,
                    judge_now: bool) -> list[str]:
        """Score mode: judge the path so far when ``judge_now`` (every 5 frames); a flag,
        once raised, stays."""
        raised = self.live_flags.setdefault(object_id, {})
        if track is not None and judge_now and usable(track, self.model.settings):
            for flag in judge(track, self.model, dated=False).flags:
                raised.setdefault(flag.reason, index)
        return list(raised)

    # ------------------------------------------------------------------ drawing

    def _colour_index(self, route: int | None, flags: list[str]) -> int:
        if flags:
            return len(self.annotator_palette()) - 1
        return 0 if route is None else 1 + route % max(1, min(len(self.palette),
                                                               len(self.model.routes)))

    def annotator_palette(self) -> list[str]:
        return ["#9e9e9e", *self.palette[:len(self.model.routes) or 1], "#eb3b5a"]

    def _colour(self, route: int | None, flags: list[str]) -> tuple[int, int, int]:
        if flags:
            return RED
        return UNDECIDED if route is None else self.colours[route]

    def _draw(self, frame: np.ndarray, index: int, tracked: sv.Detections, objects: list[int],
              prefixes: list[Track | None], routes: list[int | None], flags: list[list[str]]
              ) -> np.ndarray:
        scene = self.overlay.draw(frame)
        if len(tracked):
            colour_index = np.array([self._colour_index(r, f) for r, f in zip(routes, flags,
                                                                                strict=True)])
            labels = [self._label(o, r, f) for o, r, f in zip(objects, routes, flags,
                                                              strict=True)]
            self._draw_trails(scene, prefixes, routes, flags, index)
            scene = self.annotator.draw(scene, tracked, labels, color_index=colour_index)
            for box, flag in zip(tracked.xyxy, flags, strict=True):
                if flag:
                    x0, y0, x1, y1 = (int(v) for v in box)
                    cv2.rectangle(scene, (x0, y0), (x1, y1), RED, self.thickness, cv2.LINE_AA)
        self._draw_panel(scene, index)
        return scene

    def _label(self, object_id: int, route: int | None, flags: list[str]) -> str:
        if flags:
            return f"#{object_id} " + " ".join(SHORT_REASON[f] for f in flags)
        return f"#{object_id} " + ("?" if route is None else self.model.routes[route].name)

    def _draw_trails(self, scene: np.ndarray, prefixes: list[Track | None],
                     routes: list[int | None], flags: list[list[str]], index: int) -> None:
        if self.config.trace_seconds <= 0:
            return
        horizon = index - self.config.trace_seconds * self.fps
        for track, route, flag in zip(prefixes, routes, flags, strict=True):
            if track is None:
                continue
            points = track.points[track.frames >= horizon]
            if len(points) < 2:
                continue
            polyline = np.rint(points).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(scene, [polyline], False, BLACK, self.thickness + 2, cv2.LINE_AA)
            cv2.polylines(scene, [polyline], False, self._colour(route, flag), self.thickness,
                          cv2.LINE_AA)

    def _draw_panel(self, scene: np.ndarray, index: int) -> None:
        so_far = [0] * len(self.model.routes)
        for obj, route in self.latest_route.items():
            if obj not in self.seen_flagged:  # unusual ones count as unusual only
                so_far[route] += 1
        title = ("Routes learned on this video" if self.mode == "learn"
                 else "Routes from the routes file")
        rows = [[route.name, so_far[i], route.count] for i, route in enumerate(self.model.routes)]
        if not rows:
            rows = [["none", "-", "-"]]
        rows.append(["unusual", len(self.seen_flagged), ""])
        draw_panel(scene, rows, title=f"{title}   t = {index / self.fps:.1f} s",
                   header=["route", "so far", "learned"], anchor=self.config.panel)
        if self.mode == "learn" and index == 0 and not self.model.routes:
            height = scene.shape[0]
            draw_tag(scene, "no routes: no group of tracks was large enough",
                     (scene.shape[1] // 2, height - 40))

    # ------------------------------------------------------------------ results

    def _final_verdicts(self) -> dict[int, Verdict]:
        if self.mode == "learn":
            return self.verdicts
        if not self.verdicts:
            self.verdicts = {t.track_id: judge(t, self.model) for t in self.linker.tracks()
                             if usable(t, self.model.settings)}
        return self.verdicts

    def _all_tracks(self) -> list[Track]:
        if self.mode == "learn":
            return sorted(self.tracks.values(), key=lambda t: (t.first_frame, t.track_id))
        return self.linker.tracks()

    def _route_counts(self) -> tuple[list[int], list[float | None]]:
        """Objects per route and their median speed in this video (learn mode: the learned
        numbers; score mode: the objects of this video on each route)."""
        routes = self.model.routes
        if self.mode == "learn":
            return [r.count for r in routes], [r.speed for r in routes]
        counts = [0] * len(routes)
        speeds: list[list[float]] = [[] for _ in routes]
        for verdict in self._final_verdicts().values():
            if verdict.fit.route is not None:
                counts[verdict.fit.route] += 1
                track = verdict.track
                seconds = (track.last_frame - track.first_frame) / self.fps
                if seconds > 0:
                    speeds[verdict.fit.route].append(
                        path_length(smooth(track.points, self.model.settings.smooth_window))
                        / seconds)
        return counts, [float(np.median(s)) if s else None for s in speeds]

    def table(self) -> list[dict]:
        """One row per route."""
        counts, speeds = self._route_counts()
        total = len(self._final_verdicts())
        width, height = self.info.width, self.info.height
        rows = []
        for route, count, speed in zip(self.model.routes, counts, speeds, strict=True):
            rows.append({
                "route": route.name,
                "objects": count,
                "share_pct": round(100.0 * count / total, 1) if total else 0.0,
                "speed_px_s": None if speed is None else round(speed),
                "spread_px": round(route.spread, 1),
                "length_px": round(route.length),
                "from_xy": f"{route.path[0, 0] / width:.2f} {route.path[0, 1] / height:.2f}",
                "to_xy": f"{route.path[-1, 0] / width:.2f} {route.path[-1, 1] / height:.2f}",
            })
        return rows

    def trajectory_rows(self) -> list[dict]:
        verdicts = self._final_verdicts()
        routes = self.model.routes
        rows = []
        for track in self._all_tracks():
            verdict = verdicts.get(track.track_id)
            smoothed = smooth(track.points, self.model.settings.smooth_window)
            if verdict is None:
                status = "too_short"
            elif not routes:
                status = "no_routes"
            elif verdict.flags:
                status = "unusual"
            else:
                status = "on_route"
            stops = [] if verdict is None else verdict.stops
            rows.append({
                "object": track.track_id,
                "tracker_ids": "+".join(str(i) for i in track.tracker_ids),
                "class": self.class_names.get(int(track.class_id), str(track.class_id)),
                "first_s": round(track.first_frame / self.fps, 2),
                "last_s": round(track.last_frame / self.fps, 2),
                "length_px": round(path_length(smoothed)),
                "status": status,
                "route": ("" if verdict is None or verdict.fit.route is None
                          else routes[verdict.fit.route].name),
                "score": ("" if verdict is None or not math.isfinite(verdict.fit.score)
                          else round(verdict.fit.score, 2)),
                "routes_that_fit": ("" if verdict is None
                                    else " ".join(routes[i].name for i in verdict.fit.candidates)),
                "flags": "" if verdict is None else " ".join(f.reason for f in verdict.flags),
                "flag_times_s": ("" if verdict is None
                                 else " ".join(f"{f.frame / self.fps:.1f}" for f in verdict.flags)),
                "longest_stop_s": round(max(((e - s) / self.fps for s, e, _ in stops),
                                            default=0.0), 1),
            })
        return rows

    def _stability(self) -> dict:
        """After how much of its path an object's live route settles on its final route."""
        fractions, seconds, never = [], [], 0
        for verdict in self._final_verdicts().values():
            if verdict.fit.route is None or verdict.flags:
                continue
            delay = assignment_delay(verdict.track, self.model.routes, self.model.settings,
                                     verdict.fit.route, self.fps)
            if delay is None:
                never += 1
                continue
            fractions.append(delay[0])
            seconds.append(delay[1])
        return {
            "objects": len(fractions) + never,
            "median_fraction_of_path": round(float(np.median(fractions)), 2) if fractions else None,
            "median_seconds": round(float(np.median(seconds)), 2) if seconds else None,
            "max_fraction_of_path": round(float(np.max(fractions)), 2) if fractions else None,
            "never_settled": never,
        }

    def summary(self) -> dict:
        verdicts = self._final_verdicts()
        flagged = [v for v in verdicts.values() if v.flags]
        by_reason = {reason: sum(any(f.reason == reason for f in v.flags) for v in flagged)
                     for reason in FLAG_REASONS}
        settings = self.model.settings
        tracks = self._all_tracks()
        return {
            "mode": self.mode,
            "model": {
                "backend": self.config.model.backend,
                "weights": self.config.model.weights,
                "confidence": self.config.model.confidence,
                "imgsz": self.config.model.imgsz,
                "device": self.segmenter.device,
            },
            "routes_learned_on": self.model.source,
            "settings": {
                "relative": {"routes": self.config.routes.model_dump(),
                             "stops": self.config.stops.model_dump(),
                             "linking": self.config.linking.model_dump(),
                             "ground_point": self.config.ground_point},
                "pixels": asdict(settings),
            },
            "speed_unit": "pixels per second along the path (no calibration)",
            "objects": len(tracks),
            "tracker_ids": sum(len(t.tracker_ids) for t in tracks),
            "linked_fragments": sum(len(t.tracker_ids) - 1 for t in tracks),
            "usable_trajectories": len(verdicts),
            "routes": [{**row, "path_px": np.round(route.path, 1).tolist(),
                        "stop_fraction_per_stretch": np.round(route.stop_fraction, 2).tolist()}
                       for row, route in zip(self.table(), self.model.routes, strict=True)],
            "on_no_route_groups_too_small": len(self.model.singles),
            "shared_stretch_tracks": sum(len(g) for g in self.model.shared),
            "unusual": {
                "meaning": UNUSUAL_MEANING,
                "total": len(flagged),
                **by_reason,
                "reasons": dict(REASON_TEXT),
                "trajectories": [{
                    "object": v.track.track_id,
                    "tracker_ids": v.track.tracker_ids,
                    "flags": [{"reason": f.reason, "time_s": round(f.frame / self.fps, 2),
                               **({"route": self.model.routes[f.route].name}
                                  if f.route is not None else {}),
                               **({"detail": f.detail} if f.detail else {})}
                              for f in v.flags],
                    "score": round(v.fit.score, 2) if math.isfinite(v.fit.score) else None,
                } for v in sorted(flagged, key=lambda v: v.flags[0].frame)],
            },
            "assignment_stability": self._stability(),
            "detection_pass_seconds": round(self.detect_seconds, 1),
        }

    def finish(self, output_dir: Path, stem: str) -> dict[str, Path]:
        """The routes picture, the per-trajectory table and (learn mode) the routes file."""
        extras: dict[str, Path] = {}
        verdicts = self._final_verdicts()
        image = draw_routes_image(
            self.background if self.background is not None
            else np.zeros((self.info.height, self.info.width, 3), np.uint8),
            self.model.routes,
            [smooth(v.track.points, self.model.settings.smooth_window) for v in verdicts.values()],
            list(verdicts.values()), self.palette,
            "Routes learned on this video" if self.mode == "learn"
            else f"Routes from {self.model.source or 'the routes file'}")
        extras["routes_png"] = output_dir / f"{stem}_routes.png"
        cv2.imwrite(str(extras["routes_png"]), image)
        path = output_dir / f"{stem}_trajectories.csv"
        rows = self.trajectory_rows()
        if rows:
            write_table(path, rows)
        else:
            path.write_text(",".join(TRAJECTORY_COLUMNS) + "\n", encoding="utf-8")
        extras["trajectories"] = path
        if self.mode == "learn":
            extras["routes"] = self.save_routes(output_dir / f"{stem}_routes.json")
        return extras

    def save_routes(self, path: str | Path) -> Path:
        """Write the learned routes, to be loaded later with ``--routes``."""
        if self.model is None:
            raise RuntimeError("no routes learned yet")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(model_to_dict(self.model), indent=1), encoding="utf-8")
        return path
