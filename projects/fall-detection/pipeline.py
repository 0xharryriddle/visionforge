"""Fall detection: body pose -> track -> posture per frame -> fall / got down / down too long.

Everything heavy lives in ``core``; the decisions are made in ``logic.py``. This file holds
the config schema and decides what the output video, the events table and the chart look like.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import supervision as sv
from logic import (
    EVENT_COLUMNS,
    SIGNAL_COLUMNS,
    FallAnalytics,
    Kind,
    Measurement,
    PostureThresholds,
    State,
)
from pydantic import Field, model_validator

from core.annotate import (
    BLACK,
    RED,
    WHITE,
    PanelAnchor,
    SceneAnnotator,
    draw_panel,
    draw_skeleton,
    text_scale,
)
from core.config import ProjectConfig, StrictModel
from core.models import KEYPOINTS, Segmenter, build_segmenter
from core.runner import write_table
from core.tracking import Tracker
from core.video import VideoInfo

PALETTE = sv.ColorPalette.DEFAULT
# Index into ``annotation.palette`` (box colour) for each state; ALARM = down past the limit.
STATE_INDEX = {State.UNKNOWN: 0, State.UPRIGHT: 1, State.LOW: 2, State.DOWN: 3}
ALARM_INDEX = 4
ORANGE = (0, 140, 255)
LABEL_SECONDS = 1.0     # "fall" / "got down" label right after the event, then "down 2.3 s"


class DetectionConfig(StrictModel):
    """Posture thresholds and event timing (see ``logic.FallAnalytics``)."""

    min_joint_confidence: float = Field(0.4, ge=0.0, le=1.0)
    torso_up_deg: float = Field(35.0, ge=0, le=180)
    torso_down_deg: float = Field(60.0, ge=0, le=180)
    aspect_up: float = Field(0.75, gt=0)
    aspect_down: float = Field(1.2, gt=0)
    knee_folded_deg: float = Field(110.0, ge=0, le=180)
    legs_out_deg: float = Field(55.0, ge=0, le=180)
    use_height: bool = False
    height_up: float = Field(0.75, gt=0)
    height_down: float = Field(0.45, gt=0)
    fall_max_seconds: float = Field(1.0, gt=0)
    min_drop: float = Field(0.05, ge=0)
    confirm_down_seconds: float = Field(0.2, ge=0)
    confirm_up_seconds: float = Field(0.3, ge=0)
    confirm_sit_seconds: float = Field(1.0, ge=0)
    alert_seconds: float = Field(3.0, gt=0)
    link_seconds: float = Field(1.0, ge=0)
    link_distance: float = Field(1.5, ge=0)
    lost_seconds: float = Field(1.0, ge=0)
    min_track_seconds: float = Field(1.0, ge=0)
    reference_seconds: float = Field(3.0, gt=0)

    @model_validator(mode="after")
    def _validate(self) -> DetectionConfig:
        self.thresholds()   # raises ValueError on a wrong order
        return self

    def thresholds(self) -> PostureThresholds:
        return PostureThresholds(
            torso_up_deg=self.torso_up_deg, torso_down_deg=self.torso_down_deg,
            aspect_up=self.aspect_up, aspect_down=self.aspect_down,
            knee_folded_deg=self.knee_folded_deg, legs_out_deg=self.legs_out_deg,
            use_height=self.use_height, height_up=self.height_up,
            height_down=self.height_down)

    def analytics(self, fps: float) -> FallAnalytics:
        return FallAnalytics(
            fps, self.thresholds(), min_confidence=self.min_joint_confidence,
            fall_max_seconds=self.fall_max_seconds, min_drop=self.min_drop,
            confirm_down_seconds=self.confirm_down_seconds,
            confirm_up_seconds=self.confirm_up_seconds,
            confirm_sit_seconds=self.confirm_sit_seconds, alert_seconds=self.alert_seconds,
            reference_seconds=self.reference_seconds, link_seconds=self.link_seconds,
            link_distance=self.link_distance, lost_seconds=self.lost_seconds,
            min_track_seconds=self.min_track_seconds)


class FallDetectionConfig(ProjectConfig):
    """``config.yaml`` schema: the shared project fields plus the detection settings."""

    detection: DetectionConfig = Field(default_factory=DetectionConfig)
    banner_seconds: float = Field(2.0, ge=0)
    """How long the "fall" banner stays on the video after a fall is confirmed."""
    panel: PanelAnchor = "top-left"
    max_panel_rows: int = Field(6, ge=1)


class FallDetectionPipeline:
    """Implements ``core.runner.FramePipeline``."""

    def __init__(self, config: FallDetectionConfig, segmenter: Segmenter | None = None) -> None:
        self.config = config
        self.segmenter = segmenter or build_segmenter(config.model)

    def start(self, info: VideoInfo) -> None:
        self.fps = info.fps
        self.analytics = self.config.detection.analytics(info.fps)
        self.tracker = Tracker(info.fps, self.config.tracker)
        self.annotator = SceneAnnotator.from_config(info.resolution_wh, self.config.annotation)
        self.last_index = -1
        self._closed = False
        self._seen_events: set[int] = set()
        self._falls: list[tuple[int, int]] = []     # (frame confirmed, person) for the banner

    def process(self, frame: np.ndarray, index: int) -> np.ndarray:
        detections = self.segmenter.predict(frame)
        tracked = self.tracker.update(detections)
        keypoints = tracked.data.get(KEYPOINTS) if len(tracked) else None
        if keypoints is None:
            keypoints = np.zeros((len(tracked), 17, 3), dtype=np.float32)
        ids = [] if len(tracked) == 0 else [int(i) for i in tracked.tracker_id]
        boxes = tracked.xyxy if len(tracked) else np.zeros((0, 4))
        measurements = self.analytics.update(ids, boxes, keypoints, index)
        self.last_index = index
        for event in self.analytics.events:
            if event.number not in self._seen_events:
                self._seen_events.add(event.number)
                if event.kind is Kind.FALL:
                    self._falls.append((index, event.person))

        by_track = {m.tracker_id: m for m in measurements}
        shown = np.array([i in by_track for i in ids], dtype=bool)
        scene = frame.copy()
        if shown.any():
            people = tracked[shown]
            shown_measurements = [by_track[i] for i, keep in zip(ids, shown, strict=True)
                                  if keep]
            colours = [ALARM_INDEX if m.alert else STATE_INDEX[m.state]
                       for m in shown_measurements]
            scene = self.annotator.draw(scene, people, [self._label(m) for m in
                                                        shown_measurements],
                                        color_index=colours)
            draw_skeleton(scene, keypoints[shown],
                          colors=[PALETTE.by_idx(m.person).as_bgr()
                                  for m in shown_measurements],
                          min_confidence=self.config.detection.min_joint_confidence)
        self._draw_banners(scene, index)
        self._draw_panel(scene, index)
        return scene

    # ------------------------------------------------------------------ drawing

    def _label(self, m: Measurement) -> str:
        if m.state is State.DOWN and m.kind is not None:
            if m.down_seconds < LABEL_SECONDS and m.kind is not Kind.FOUND_DOWN:
                text = "fall" if m.kind is Kind.FALL else "got down"
            else:
                text = f"down {m.down_seconds:.1f} s"
        else:
            text = {State.UNKNOWN: "-", State.UPRIGHT: "upright", State.LOW: "low",
                    State.DOWN: "down"}[m.state]
        return f"P{m.person} {text}"

    def _draw_banners(self, scene: np.ndarray, index: int) -> None:
        """Red banner while someone is past the alarm limit, orange one after a fall."""
        lines: list[tuple[str, tuple[int, int, int]]] = []
        alert_seconds = self.config.detection.alert_seconds
        for number in self.analytics.reported_people() or sorted(self.analytics.people):
            person = self.analytics.people[number]
            event = person.machine.event
            if event is not None and event.alert_frame is not None:
                seconds = person.machine.down_seconds(index)
                lines.append((f"P{number} down {seconds:.1f} s  (> {alert_seconds:g} s)", RED))
        window = round(self.config.banner_seconds * self.fps)
        for frame, number in self._falls:
            if index - frame < window:
                lines.append((f"fall  P{number}", ORANGE))
        if not lines:
            return
        scale = text_scale(scene) * 1.4
        thickness = max(2, round(scale * 2))
        height, width = scene.shape[:2]
        y = round(height * 0.06)
        for text, colour in lines:
            (w, h), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
            pad = round(10 * scale)
            x0 = max(0, (width - w) // 2 - pad)
            box = (x0, y, min(width, x0 + w + 2 * pad), y + h + base + 2 * pad)
            cv2.rectangle(scene, box[:2], box[2:], colour, -1, cv2.LINE_AA)
            cv2.rectangle(scene, box[:2], box[2:], BLACK, 2, cv2.LINE_AA)
            cv2.putText(scene, text, (x0 + pad, y + pad + h), cv2.FONT_HERSHEY_SIMPLEX, scale,
                        WHITE, thickness, cv2.LINE_AA)
            y = box[3] + round(6 * scale)

    def _draw_panel(self, scene: np.ndarray, index: int) -> None:
        people = self.analytics.reported_people()
        # People seen on this frame first, then the others; at most max_panel_rows.
        people.sort(key=lambda n: (self.analytics.people[n].last_frame != index, n))
        rows = []
        for number in people[: self.config.max_panel_rows]:
            row = self.analytics.person_row(number)
            live = self.analytics.people[number].last_frame == index
            state = row["state"] if live else "-"
            rows.append([f"P{number}", state, row["falls"], row["got_down"] + row["found_down"],
                         row["alerts"]])
        if not rows:
            rows = [["-", "-", 0, 0, 0]]
        summary = self.analytics.summary()
        title = (f"t={index / self.fps:.1f}s  falls {summary['falls']}  "
                 f"alarms {summary['alerts']}")
        draw_panel(scene, rows, title=title,
                   header=["person", "state", "falls", "got down", "alarms"],
                   anchor=self.config.panel)

    # ------------------------------------------------------------------ results

    def _close(self) -> None:
        """Close the events still open at the end of the video (once; the runner asks for
        the table and the summary before ``finish``)."""
        if not self._closed:
            self._closed = True
            self.analytics.finish(self.last_index if self.last_index >= 0 else None)

    def table(self) -> list[dict]:
        self._close()
        return self.analytics.table()

    def event_table(self) -> list[dict]:
        self._close()
        return self.analytics.event_rows()

    def summary(self) -> dict:
        self._close()
        return {
            "model": {
                "backend": self.config.model.backend,
                "weights": self.config.model.weights,
                "confidence": self.config.model.confidence,
                "device": self.segmenter.device,
            },
            "detection": self.config.detection.model_dump(),
            **self.analytics.summary(),
        }

    def finish(self, output_dir: Path, stem: str) -> dict[str, Path]:
        """Write the events CSV, the per-frame signals and the chart."""
        self._close()
        files = {}
        for name, rows, columns in (("events", self.event_table(), EVENT_COLUMNS),
                                    ("signals", self.analytics.signal_rows(), SIGNAL_COLUMNS)):
            path = output_dir / f"{stem}_{name}.csv"
            if rows:
                write_table(path, rows)
            else:  # nothing happened: still write the header, so the file has the same shape
                path.write_text(",".join(columns) + "\n", encoding="utf-8")
            files[name] = path
        chart = output_dir / f"{stem}_torso.png"
        cv2.imwrite(str(chart), draw_chart(self.analytics, self.config.detection,
                                           max(self.last_index + 1, 1) / self.fps))
        files["chart"] = chart
        return files


def draw_chart(analytics: FallAnalytics, detection: DetectionConfig, duration: float,
               size: tuple[int, int] = (1280, 440)) -> np.ndarray:
    """Torso angle of every reported person over time, with the thresholds and the events.

    Drawn with OpenCV (no plotting library). Orange bands: on the ground after a fall or
    getting down; red marks: the alarm.
    """
    width, height = size
    image = np.full((height, width, 3), 255, dtype=np.uint8)
    left, right, top, bottom = 70, 20, 40, 50
    plot_w, plot_h = width - left - right, height - top - bottom
    top_deg = 120.0

    def x_of(seconds: float) -> int:
        return left + round(plot_w * min(max(seconds / max(duration, 1e-6), 0.0), 1.0))

    def y_of(degrees: float) -> int:
        return top + round(plot_h * (1 - min(max(degrees, 0.0), top_deg) / top_deg))

    font, grey = cv2.FONT_HERSHEY_SIMPLEX, (110, 110, 110)
    people = set(analytics.reported_people())
    for event in analytics.events:
        if event.person not in people:
            continue
        x0, x1 = x_of(event.down_frame / analytics.fps), x_of(event.end_frame / analytics.fps)
        cv2.rectangle(image, (x0, top), (max(x1, x0 + 2), top + plot_h), (200, 225, 255), -1)
        cv2.putText(image, f"P{event.person}", (x0 + 2, top + 14), font, 0.4, BLACK, 1,
                    cv2.LINE_AA)
    for event in analytics.events:     # alarm lines on top of every band
        if event.person in people and event.alert_frame is not None:
            xa = x_of(event.alert_frame / analytics.fps)
            cv2.line(image, (xa, top), (xa, top + plot_h), RED, 2, cv2.LINE_AA)
            cv2.putText(image, "alarm", (xa + 3, top + plot_h - 6), font, 0.45, RED, 1,
                        cv2.LINE_AA)
    for degrees in range(0, int(top_deg) + 1, 30):
        y = y_of(degrees)
        cv2.line(image, (left, y), (left + plot_w, y), (235, 235, 235), 1)
        cv2.putText(image, f"{degrees}", (left - 34, y + 5), font, 0.45, grey, 1, cv2.LINE_AA)
    for degrees, label in ((detection.torso_up_deg, "upright below"),
                           (detection.torso_down_deg, "lying above")):
        y = y_of(degrees)
        cv2.line(image, (left, y), (left + plot_w, y), grey, 1, cv2.LINE_AA)
        cv2.putText(image, f"{label} {degrees:g}", (left + plot_w - 150, y - 5), font, 0.42,
                    grey, 1, cv2.LINE_AA)
    step = 5 if duration <= 60 else 10 if duration <= 180 else 30
    for second in range(0, int(duration) + 1, step):
        x = x_of(second)
        cv2.line(image, (x, top + plot_h), (x, top + plot_h + 5), grey, 1)
        cv2.putText(image, f"{second}", (x - 8, top + plot_h + 22), font, 0.45, grey, 1,
                    cv2.LINE_AA)
    cv2.putText(image, "seconds", (left + plot_w // 2 - 30, height - 8), font, 0.5, grey, 1,
                cv2.LINE_AA)
    cv2.putText(image, "torso angle from vertical (deg) per person; orange = on the ground, "
                       "red line = alarm", (left, 25), font, 0.55, BLACK, 1, cv2.LINE_AA)
    # One polyline per person, broken where the torso angle was not measured.
    lines: dict[int, list[list[tuple[int, int]]]] = {}
    last: dict[int, int] = {}
    for row in analytics.signal_rows():
        person = row["person"]
        if person not in people:
            continue
        if row["torso_deg"] is None or last.get(person, -10) < row["frame"] - 3:
            lines.setdefault(person, []).append([])
        if row["torso_deg"] is not None:
            lines[person][-1].append((x_of(row["time_s"]), y_of(row["torso_deg"])))
            last[person] = row["frame"]
    for person, pieces in lines.items():
        colour = PALETTE.by_idx(person).as_bgr()
        for piece in pieces:
            if len(piece) > 1:
                cv2.polylines(image, [np.array(piece, dtype=np.int32)], False, colour, 2,
                              cv2.LINE_AA)
    cv2.rectangle(image, (left, top), (left + plot_w, top + plot_h), grey, 1)
    return image
