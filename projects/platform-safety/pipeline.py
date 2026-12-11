"""Platform safety: segment people and trains -> track people -> who is beyond the platform-edge
line and for how long, and what the train is doing meanwhile.

Everything heavy lives in ``core``; the numbers are decided in ``logic.py``; ``camera.py`` keeps
the geometry on the platform when a hand-held camera drifts. This file wires the blocks
together and decides what the output video looks like.
"""

from __future__ import annotations

import csv
import sys
from collections import deque
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
import supervision as sv
import yaml
from camera import CameraMotion, apply, relative
from logic import (
    HIDDEN,
    IGNORED,
    TRAIN_STATES,
    LineWatch,
    PlatformGeometry,
    Timeline,
    TrainStateMachine,
    coverage,
    event_columns,
    event_record,
    feet_hidden,
    foot_points,
    motion_score,
    seconds_to_frames,
    state_totals,
)
from pydantic import Field, model_validator

from core.annotate import BLACK, FONT, WHITE, PanelAnchor, SceneAnnotator, draw_panel, text_scale
from core.config import Point2, ProjectConfig, StrictModel, Units, scale_points
from core.models import Segmenter, build_segmenter
from core.runner import write_table
from core.tracking import Tracker
from core.video import VideoInfo

# BGR colours
STRIP_IDLE = (60, 200, 255)      # amber: the danger strip, nobody in it
STRIP_ALERT = (40, 40, 235)      # red: someone is beyond the line
EDGE_COLOUR = (40, 40, 235)
TRACK_COLOUR = (200, 160, 60)
STATE_COLOURS = {"none": (110, 110, 110), "arriving": (0, 190, 255),
                 "standing": (80, 190, 80), "departing": (230, 140, 40)}
# Person colours, as hex for SceneAnnotator's palette; color_index picks one per person.
PALETTE = ["#3cc85a", "#e62828", "#9a9a9a", "#e6a028"]
BEHIND_IDX, BEYOND_IDX, IGNORED_IDX, BOARDING_IDX = range(4)


class GeometryConfig(StrictModel):
    """The platform layout of one camera view, drawn on the first frame of the video."""

    edge: list[Point2] = Field(min_length=2)
    """Platform edge, as a polyline along the platform."""
    safety_line: list[Point2] = Field(min_length=2)
    """Safety line (or the track-side edge of the tactile strip), in the same direction."""
    track: list[Point2] | None = Field(None, min_length=3)
    """Track bed next to the platform: where a train is looked for; feet inside are ignored."""
    platform: list[Point2] | None = Field(None, min_length=3)
    """Area of the watched platform; feet outside it (other platforms) are ignored."""
    units: Units = "relative"
    strip_width_m: float | None = Field(None, gt=0)
    """Real distance from the safety line to the edge, to report the closest approach in m."""

    @model_validator(mode="after")
    def _check(self) -> GeometryConfig:
        if self.units == "relative":
            for points in (self.edge, self.safety_line, self.track or [], self.platform or []):
                for x, y in points:
                    if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
                        raise ValueError(f"relative coordinates must be within [0, 1], got "
                                         f"({x}, {y}); set units: pixel for pixels")
        return self

    def pixels(self, width: int, height: int) -> dict[str, np.ndarray | None]:
        def scaled(points):
            return None if points is None else scale_points(points, self.units, width, height)
        return {"edge": scaled(self.edge), "safety_line": scaled(self.safety_line),
                "track": scaled(self.track), "platform": scaled(self.platform)}


class CameraConfig(StrictModel):
    follow: bool = True
    """Move the geometry with the camera (hand-held or swaying camera); false for a fixed one."""
    features: int = Field(1500, ge=100)
    min_inliers: int = Field(40, ge=3)
    scale: float = Field(1.0, gt=0.0, le=1.0)
    """Features are found on the frame resized by this factor (faster; transform in full-size
    pixels)."""


class PeopleConfig(StrictModel):
    """How a person's position becomes events (see ``logic.LineWatch``)."""

    foot: Literal["box", "mask"] = "box"
    """Foot point: bottom-centre of the box, or the lowest part of the mask."""
    enter_seconds: float = Field(0.3, ge=0.0)
    """Net time beyond the line before an event starts (filters a box jittering on it)."""
    leave_seconds: float = Field(0.5, ge=0.0)
    """Net time behind the line again before the event ends."""
    rejoin_seconds: float = Field(1.0, ge=0.0)
    """A track lost beyond the line keeps its event open this long for a new id to take over."""
    rejoin_distance: float = Field(0.05, ge=0.0)
    """... if the new id appears within this fraction of the frame width."""
    hidden_feet: bool = True
    """Treat feet cut off by the frame or covered by someone in front as unknown."""
    ignore_in_train: bool = True
    """Ignore people whose foot point lies on a train mask (inside it, reflections)."""


class TrainConfig(StrictModel):
    """How the train state is decided (see ``logic.TrainStateMachine``)."""

    present_coverage: float = Field(0.005, ge=0.0, le=1.0)
    """Share of the track zone covered by train masks for a train to be there ..."""
    absent_coverage: float = Field(0.002, ge=0.0, le=1.0)
    """... and at or below which it is gone."""
    present_seconds: float = Field(0.3, ge=0.0)
    absent_seconds: float = Field(0.5, ge=0.0)
    moving_threshold: float = Field(0.08, ge=0.0, le=1.0)
    """Share of the train's pixels in the track zone that changed over ``motion_gap_seconds``
    (after compensating the camera's own motion) for the train to be moving ..."""
    still_threshold: float = Field(0.015, ge=0.0, le=1.0)
    """... and below which it stands."""
    moving_seconds: float = Field(0.5, ge=0.0)
    still_seconds: float = Field(1.0, ge=0.0)
    motion_gap_seconds: float = Field(0.2, gt=0.0)
    """Motion compares a frame with the one this long before (not the previous frame), so
    the thresholds do not depend on the frame rate and a slow start still shows."""
    diff_threshold: int = Field(25, ge=1, le=255)
    """Grey-level change that counts a pixel as changed."""


class PlatformSafetyConfig(ProjectConfig):
    """``config.yaml`` schema: the shared project fields plus the platform sections."""

    geometry: GeometryConfig
    camera: CameraConfig = Field(default_factory=CameraConfig)
    people: PeopleConfig = Field(default_factory=PeopleConfig)
    train: TrainConfig = Field(default_factory=TrainConfig)
    timeline_seconds: float = Field(1.0, gt=0.0)
    panel: PanelAnchor = "top-right"


def parse_geometry(text: str) -> GeometryConfig:
    """Geometry from YAML/JSON text: the mapping itself or one with a 'geometry' key."""
    data = yaml.safe_load(text)
    if isinstance(data, dict) and "geometry" in data:
        data = data["geometry"]
    if not isinstance(data, dict):
        raise ValueError("expected a mapping with edge, safety_line (and optionally track, "
                         "platform, strip_width_m)")
    return GeometryConfig.model_validate(data)


def geometry_to_yaml(geometry: GeometryConfig) -> str:
    lines = []
    for key, value in geometry.model_dump(exclude_none=True).items():
        if isinstance(value, list):
            points = ", ".join(f"[{x:g}, {y:g}]" for x, y in value)
            lines.append(f"{key}: [{points}]")
        else:
            lines.append(f"{key}: {value}")
    return "\n".join(lines) + "\n"


def draw_geometry(frame: np.ndarray, geometry: GeometryConfig) -> np.ndarray:
    """The geometry on a frame (for previews): strip in amber, edge red, track zone blue,
    platform outline grey."""
    height, width = frame.shape[:2]
    pixels = geometry.pixels(width, height)
    scene = frame.copy()
    strip = np.vstack([pixels["edge"], pixels["safety_line"][::-1]])
    overlay = scene.copy()
    cv2.fillPoly(overlay, [np.rint(strip).astype(np.int32)], STRIP_IDLE)
    cv2.addWeighted(overlay, 0.35, scene, 0.65, 0, dst=scene)
    thickness = max(2, round(min(height, width) / 360))
    if pixels["platform"] is not None:
        cv2.polylines(scene, [np.rint(pixels["platform"]).astype(np.int32)], True,
                      (200, 200, 200), 1, cv2.LINE_AA)
    if pixels["track"] is not None:
        cv2.polylines(scene, [np.rint(pixels["track"]).astype(np.int32)], True, TRACK_COLOUR,
                      thickness, cv2.LINE_AA)
    cv2.polylines(scene, [np.rint(pixels["safety_line"]).astype(np.int32)], False, STRIP_IDLE,
                  thickness, cv2.LINE_AA)
    cv2.polylines(scene, [np.rint(pixels["edge"]).astype(np.int32)], False, EDGE_COLOUR,
                  thickness, cv2.LINE_AA)
    return scene


def _polygon_mask(polygon: np.ndarray | None, shape: tuple[int, int]) -> np.ndarray:
    mask = np.zeros(shape, np.uint8)
    if polygon is not None:
        cv2.fillPoly(mask, [np.rint(polygon).astype(np.int32)], 1)
    return mask.astype(bool)


class PlatformSafetyPipeline:
    """Implements ``core.runner.FramePipeline``."""

    def __init__(self, config: PlatformSafetyConfig, segmenter: Segmenter | None = None) -> None:
        self.config = config
        self.segmenter = segmenter or build_segmenter(config.model)
        names = self.segmenter.class_names
        self.person_ids = [k for k, v in names.items() if v == "person"]
        self.train_ids = [k for k, v in names.items() if v == "train"]
        if not self.person_ids:
            raise ValueError("the model must return the 'person' class (model.classes)")
        self.warned_no_masks = False

    # --- lifecycle ----------------------------------------------------------------------------

    def start(self, info: VideoInfo) -> None:
        self.fps = info.fps
        self.size = (info.height, info.width)
        self.reference = self.config.geometry.pixels(info.width, info.height)
        self.geometry = self._geometry(np.array([[1.0, 0, 0], [0, 1.0, 0]]))
        people, train = self.config.people, self.config.train
        self.watch = LineWatch(
            info.fps, enter_frames=seconds_to_frames(people.enter_seconds, info.fps),
            leave_frames=seconds_to_frames(people.leave_seconds, info.fps),
            rejoin_frames=round(people.rejoin_seconds * info.fps),
            rejoin_distance=people.rejoin_distance * info.width)
        self.train = TrainStateMachine(
            info.fps, present_threshold=train.present_coverage,
            absent_threshold=train.absent_coverage,
            present_frames=seconds_to_frames(train.present_seconds, info.fps),
            absent_frames=seconds_to_frames(train.absent_seconds, info.fps),
            moving_threshold=train.moving_threshold, still_threshold=train.still_threshold,
            moving_frames=seconds_to_frames(train.moving_seconds, info.fps),
            still_frames=seconds_to_frames(train.still_seconds, info.fps))
        self.camera = (CameraMotion(features=self.config.camera.features,
                                    min_inliers=self.config.camera.min_inliers,
                                    scale=self.config.camera.scale)
                       if self.config.camera.follow else None)
        self.transform = np.array([[1.0, 0, 0], [0, 1.0, 0]])
        self.tracker = Tracker(info.fps, self.config.tracker)
        annotation = self.config.annotation.model_copy(update={"palette": PALETTE})
        self.annotator = SceneAnnotator.from_config(info.resolution_wh, annotation)
        self.timeline = Timeline(every=max(1, round(self.config.timeline_seconds * info.fps)))
        # (frame index, grey frame, camera transform) of the last motion_gap_seconds: motion
        # compares with the newest one at least that far back on the video clock (a live
        # source skips frames, so a count of processed frames would not do).
        self.motion_gap = max(1, round(train.motion_gap_seconds * info.fps))
        self.history: deque[tuple[int, np.ndarray, np.ndarray]] = deque()
        self.signals: list[dict] = []
        self.peak_beyond = 0
        self.dot = max(3, round(min(info.width, info.height) / 180))

    def _geometry(self, transform: np.ndarray) -> PlatformGeometry:
        ref = self.reference

        def moved(points):
            return None if points is None else apply(transform, points)
        return PlatformGeometry(moved(ref["edge"]), moved(ref["safety_line"]),
                                track=moved(ref["track"]), platform=moved(ref["platform"]),
                                strip_width_m=self.config.geometry.strip_width_m)

    # --- per frame ----------------------------------------------------------------------------

    def process(self, frame: np.ndarray, index: int) -> np.ndarray:
        detections = self.segmenter.predict(frame)
        if len(detections) and detections.mask is None and not self.warned_no_masks:
            self.warned_no_masks = True
            print(f"warning: {self.config.model.weights} returns no masks (use a -seg model): "
                  "no train can be seen, so every event will count as a violation",
                  file=sys.stderr, flush=True)
        class_id = (detections.class_id if len(detections)
                    else np.zeros(0, dtype=int))
        people = detections[np.isin(class_id, self.person_ids)]
        trains = detections[np.isin(class_id, self.train_ids)]
        train_masks = trains.mask if len(trains) and trains.mask is not None else None
        person_masks = people.mask if len(people) and people.mask is not None else None

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if self.camera is not None:
            moving = None
            if detections.mask is not None and len(detections):
                moving = np.logical_or.reduce(detections.mask, axis=0)
            self.transform = self.camera.update(gray, moving)
            self.geometry = self._geometry(self.transform)
        track_zone = _polygon_mask(self.geometry.track, self.size)

        # Train: presence from the masks in the track zone, motion from frame differencing.
        presence = coverage(train_masks, track_zone) if self.geometry.track is not None else None
        motion = None
        while len(self.history) > 1 and self.history[1][0] <= index - self.motion_gap:
            self.history.popleft()
        if self.history and self.history[0][0] <= index - self.motion_gap and \
                train_masks is not None:
            region = track_zone & np.logical_or.reduce(train_masks, axis=0)
            if person_masks is not None:
                region &= ~np.logical_or.reduce(person_masks, axis=0)
            _, previous, previous_transform = self.history[0]
            if self.camera is not None:
                step = relative(previous_transform, self.transform)
                previous = cv2.warpAffine(previous, step, (gray.shape[1], gray.shape[0]),
                                          borderMode=cv2.BORDER_REPLICATE)
            motion = motion_score(previous, gray, region, self.config.train.diff_threshold)
        self.history.append((index, gray, self.transform))
        state = self.train.update(index, presence, motion)
        self.signals.append({"frame": index, "presence": None if presence is None
                             else round(presence, 4),
                             "motion": None if motion is None else round(motion, 4)})

        # People: track, locate the feet, debounce.
        tracked = self.tracker.update(people)
        points = foot_points(tracked, self.config.people.foot)
        statuses = self.geometry.locate(points) if len(tracked) else np.zeros(0, dtype=object)
        if len(tracked):
            if self.config.people.hidden_feet:
                hidden = feet_hidden(tracked, points, self.size[0])
                statuses[hidden & (statuses != IGNORED)] = HIDDEN
            if self.config.people.ignore_in_train and train_masks is not None:
                # The floor just below the feet: platform for someone standing in front of a
                # train, train body for someone inside it or reflected in its windows.
                union = np.logical_or.reduce(train_masks, axis=0)
                below = max(2, round(self.size[0] / 100))
                xs = np.clip(np.rint(points[:, 0]).astype(int), 0, self.size[1] - 1)
                ys = np.rint(points[:, 1]).astype(int) + below
                inside = ys < self.size[0]
                on_train = np.zeros(len(points), dtype=bool)
                on_train[inside] = union[ys[inside], xs[inside]]
                statuses[on_train] = IGNORED
        depths = self.geometry.depth(points)
        ids = tracked.tracker_id if len(tracked) else np.zeros(0, dtype=int)
        beyond = self.watch.update(index, ids, statuses, points, depths)
        on_platform = int(np.sum(statuses != IGNORED)) if len(tracked) else 0
        self.peak_beyond = max(self.peak_beyond, int(beyond.sum()))
        self.timeline.add(index, self.fps, state, on_platform, int(beyond.sum()))
        return self._draw(frame, tracked, statuses, beyond, points, state, index)

    # --- drawing ------------------------------------------------------------------------------

    def _draw(self, frame: np.ndarray, tracked: sv.Detections, statuses: np.ndarray,
              beyond: np.ndarray, points: np.ndarray, state: str, index: int) -> np.ndarray:
        alert = bool(beyond.any())
        scene = frame.copy()
        strip = np.rint(self.geometry.strip).astype(np.int32)
        overlay = scene.copy()
        cv2.fillPoly(overlay, [strip], STRIP_ALERT if alert else STRIP_IDLE)
        cv2.addWeighted(overlay, 0.45 if alert else 0.18, scene, 0.55 if alert else 0.82, 0,
                        dst=scene)
        thickness = max(2, round(min(self.size) / 360))
        if self.geometry.track is not None:
            cv2.polylines(scene, [np.rint(self.geometry.track).astype(np.int32)], True,
                          TRACK_COLOUR, 1, cv2.LINE_AA)
        cv2.polylines(scene, [np.rint(self.geometry.safety_line).astype(np.int32)], False,
                      STRIP_ALERT if alert else STRIP_IDLE, thickness, cv2.LINE_AA)
        cv2.polylines(scene, [np.rint(self.geometry.edge).astype(np.int32)], False, EDGE_COLOUR,
                      thickness, cv2.LINE_AA)

        if len(tracked):
            standing = state == "standing"
            colours = np.where(statuses == IGNORED, IGNORED_IDX,
                               np.where(beyond, BOARDING_IDX if standing else BEYOND_IDX,
                                        BEHIND_IDX))
            labels = []
            for tracker_id, is_beyond, status in zip(tracked.tracker_id, beyond, statuses,
                                                     strict=True):
                label = f"#{int(tracker_id)}"
                track = self.watch.tracks.get(int(tracker_id))
                if is_beyond and track is not None and track.event is not None:
                    label += f" {(index - track.event.start_frame + 1) / self.fps:.1f}s"
                elif status == HIDDEN:
                    label += " ?"
                labels.append(label)
            visible = statuses != IGNORED
            scene = self.annotator.draw(scene, tracked[visible],
                                        [lab for lab, v in zip(labels, visible, strict=True)
                                         if v], color_index=colours[visible])
            for (x, y), colour_index, status in zip(points, colours, statuses, strict=True):
                if status == IGNORED:
                    continue
                colour = sv.Color.from_hex(PALETTE[colour_index]).as_bgr()
                centre = (round(float(x)), round(float(y)))
                cv2.circle(scene, centre, self.dot + 2, BLACK, -1, cv2.LINE_AA)
                cv2.circle(scene, centre, self.dot, colour, -1, cv2.LINE_AA)

        events = self.watch.events
        rows = [["train", state],
                ["beyond now", int(beyond.sum())],
                ["events", len(events)],
                ["violations", sum(1 for e in events if self._kind(e) == "violation")]]
        draw_panel(scene, rows, title=f"Platform edge   t = {index / self.fps:.1f} s",
                   anchor=self.config.panel)
        self._draw_state_bar(scene, state, alert)
        return scene

    def _kind(self, event) -> str:
        return event_record(event, self.train, None, self.fps)["kind"]

    def _draw_state_bar(self, scene: np.ndarray, state: str, alert: bool) -> None:
        """A coloured tag with the live train state, bottom-left; red text when someone is
        beyond the line while the train is not standing."""
        scale = text_scale(scene) * 1.1
        thickness = max(1, round(scale * 1.8))
        text = f"TRAIN {state.upper()}"
        if alert:
            text += "   PERSON BEYOND LINE"
        (width, height), baseline = cv2.getTextSize(text, FONT, scale, thickness)
        pad = round(8 * scale)
        x0, y1 = pad, scene.shape[0] - pad
        y0 = y1 - height - baseline - 2 * pad
        colour = STRIP_ALERT if alert and state != "standing" else STATE_COLOURS[state]
        cv2.rectangle(scene, (x0, y0), (x0 + width + 2 * pad, y1), colour, -1)
        cv2.putText(scene, text, (x0 + pad, y1 - pad - baseline), FONT, scale, WHITE, thickness,
                    cv2.LINE_AA)

    # --- results ------------------------------------------------------------------------------

    def events(self) -> list[dict]:
        return [event_record(e, self.train, self.geometry, self.fps) for e in self.watch.events]

    def table(self) -> list[dict]:
        columns = ["event", "person", "start_s", "end_s", "seconds", "train", "kind",
                   "closest_pct"]
        return [{key: row[key] for key in columns} for row in self.events()]

    def summary(self) -> dict:
        events = self.events()
        people, train = self.config.people, self.config.train
        return {
            "model": {"backend": self.config.model.backend, "weights": self.config.model.weights,
                      "confidence": self.config.model.confidence,
                      "device": self.segmenter.device},
            "settings": {"foot": people.foot, "enter_seconds": people.enter_seconds,
                         "leave_seconds": people.leave_seconds,
                         "rejoin_seconds": people.rejoin_seconds,
                         "camera_follow": self.config.camera.follow,
                         "train": train.model_dump(), "fps": round(self.fps, 3)},
            "events_total": len(events),
            "violations": sum(1 for e in events if e["kind"] == "violation"),
            "boarding": sum(1 for e in events if e["kind"] == "boarding"),
            "peak_people_beyond": self.peak_beyond,
            "train_transitions": self.train.transitions,
            "by_train_state": state_totals(self.watch.events, self.train, self.fps),
            "events": events,
            "camera": None if self.camera is None else {
                "frames_kept_previous_transform": self.camera.kept_previous},
            "timeline": self.timeline.with_backdated_states(self.train, self.fps),
        }

    def finish(self, output_dir: Path, stem: str) -> dict[str, Path]:
        output_dir = Path(output_dir)
        files = {
            "states": write_table(output_dir / f"{stem}_train_states.csv",
                                  state_totals(self.watch.events, self.train, self.fps)),
            "timeline": write_table(output_dir / f"{stem}_timeline.csv",
                                    self.timeline.with_backdated_states(self.train, self.fps)),
            # Per-frame train signals, to check or re-tune the thresholds without the model.
            "signals": write_table(output_dir / f"{stem}_train_signals.csv", [
                {**row, "train_state": state}
                for row, state in zip(self.signals, self.train.states, strict=True)]),
        }
        events = self.events()
        path = output_dir / f"{stem}_events.csv"
        if events:
            files["events"] = write_table(path, events)
        else:   # the header alone (write_table takes its columns from the rows)
            with path.open("w", newline="", encoding="utf-8") as handle:
                csv.writer(handle).writerow(
                    event_columns(self.config.geometry.strip_width_m is not None))
            files["events"] = path
        image = output_dir / f"{stem}_timeline.png"
        cv2.imwrite(str(image), timeline_image(self.train, self.watch.events, self.fps))
        files["chart"] = image
        return files


def timeline_image(train: TrainStateMachine, events, fps: float, width: int = 1200) -> np.ndarray:
    """Train-state band on top, one row per event below (red: violation, green: boarding)."""
    end = (train.frames[-1] + 1) if train.frames else 1
    rows = max(1, len(events))
    row_h, top, left = 22, 60, 110
    height = top + rows * row_h + 50
    image = np.full((height, width, 3), 255, np.uint8)
    span = width - left - 20

    def x_of(frame: int) -> int:
        return left + round(span * frame / end)
    for state, first, last in train.segments():
        cv2.rectangle(image, (x_of(first), 20), (x_of(last), 44), STATE_COLOURS[state], -1)
    cv2.putText(image, "train", (10, 38), FONT, 0.5, BLACK, 1, cv2.LINE_AA)
    x = left
    for state in TRAIN_STATES:
        cv2.rectangle(image, (x, 4), (x + 12, 14), STATE_COLOURS[state], -1)
        cv2.putText(image, state, (x + 16, 14), FONT, 0.4, BLACK, 1, cv2.LINE_AA)
        x += 110
    for row, event in enumerate(events):
        y = top + row * row_h
        record = event_record(event, train, None, fps)
        colour = (80, 190, 80) if record["kind"] == "boarding" else (40, 40, 235)
        cv2.rectangle(image, (x_of(event.start_frame), y + 3),
                      (max(x_of(event.last_frame + 1), x_of(event.start_frame) + 2), y + row_h - 3),
                      colour, -1)
        cv2.putText(image, f"{event.event_id} {record['person']}", (10, y + 15), FONT, 0.42,
                    BLACK, 1, cv2.LINE_AA)
    axis_y = top + rows * row_h + 10
    cv2.line(image, (left, axis_y), (left + span, axis_y), BLACK, 1)
    step = max(1, round(end / fps / 10))
    for second in range(0, int(end / fps) + 1, step):
        x = x_of(round(second * fps))
        cv2.line(image, (x, axis_y), (x, axis_y + 5), BLACK, 1)
        cv2.putText(image, f"{second}s", (x - 8, axis_y + 20), FONT, 0.4, BLACK, 1, cv2.LINE_AA)
    return image
