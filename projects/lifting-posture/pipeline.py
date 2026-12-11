"""Lifting posture: body pose -> track -> trunk and knee angles -> bends and time per trunk band.

Everything heavy lives in ``core``; the numbers are decided in ``logic.py``. This file holds
the config schema and decides what the output video, the tables and the chart look like.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from logic import (
    ANGLE_COLUMNS,
    BEND_COLUMNS,
    HIPS,
    LEGS,
    SHOULDERS,
    SIDES,
    BendClass,
    BendSettings,
    CutDetector,
    Measurement,
    PostureAnalytics,
    View,
    band_names,
    straighter_leg,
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
    draw_tag,
    text_scale,
)
from core.config import ProjectConfig, StrictModel
from core.models import KEYPOINTS, Segmenter, build_segmenter
from core.runner import write_table
from core.tracking import Tracker
from core.video import VideoInfo

GREY = (170, 170, 170)
SKELETON = (235, 205, 150)   # light blue: the trunk line carries the band colour
# Trunk band colours (BGR): 0-20 green, 20-60 orange, over 60 red.
BAND_COLOURS = ((80, 200, 80), (0, 165, 255), RED)
# Box colour index into ``annotation.palette``: not measured / frontal, then the three bands.
UNMEASURED_INDEX = 0
CLASS_NAMES = {BendClass.BENT_BACK: "bent back", BendClass.SEMI_SQUAT: "semi-squat",
               BendClass.BENT_KNEES: "bent knees", BendClass.UNKNOWN: "knees not seen"}
CLASS_COLOURS = {BendClass.BENT_BACK: (205, 215, 255), BendClass.SEMI_SQUAT: (185, 240, 255),
                 BendClass.BENT_KNEES: (250, 228, 200), BendClass.UNKNOWN: (225, 225, 225)}
# Chart line colours per person (dark, to stand out on the light bend shading).
CHART_COLOURS = ((160, 80, 20), (30, 120, 30), (130, 40, 140), (0, 100, 190))
NOTE = "demo - not a medical or safety assessment"


class PostureConfig(StrictModel):
    """Angle measurement, view check and bend rules (see ``logic.PostureAnalytics``)."""

    min_joint_confidence: float = Field(0.5, ge=0.0, le=1.0)
    smoothing_seconds: float = Field(0.125, ge=0.0)
    band_edges: tuple[float, float] = (20.0, 60.0)
    three_quarter_ratio: float = Field(0.30, gt=0)
    frontal_ratio: float = Field(0.58, gt=0)
    frontal_exit_ratio: float = Field(0.52, gt=0)
    bend_trunk_deg: float = Field(30.0, ge=0, le=180)
    bend_trunk_exit_deg: float = Field(25.0, ge=0, le=180)
    bend_knee_deg: float = Field(110.0, ge=0, le=180)
    bend_knee_exit_deg: float = Field(120.0, ge=0, le=180)
    min_bend_seconds: float = Field(0.3, ge=0)
    merge_seconds: float = Field(0.3, ge=0)
    max_gap_seconds: float = Field(0.5, gt=0)
    straight_knee_deg: float = Field(135.0, ge=0, le=180)
    bent_knee_deg: float = Field(90.0, ge=0, le=180)
    risky_trunk_deg: float = Field(60.0, ge=0, le=180)
    min_track_seconds: float = Field(1.0, ge=0)

    @model_validator(mode="after")
    def _validate(self) -> PostureConfig:
        self.analytics(30.0)   # raises ValueError on thresholds in the wrong order
        return self

    def bends(self) -> BendSettings:
        return BendSettings(
            enter_trunk_deg=self.bend_trunk_deg, exit_trunk_deg=self.bend_trunk_exit_deg,
            enter_knee_deg=self.bend_knee_deg, exit_knee_deg=self.bend_knee_exit_deg,
            min_bend_seconds=self.min_bend_seconds, merge_seconds=self.merge_seconds,
            max_gap_seconds=self.max_gap_seconds, straight_knee_deg=self.straight_knee_deg,
            bent_knee_deg=self.bent_knee_deg, risky_trunk_deg=self.risky_trunk_deg)

    def analytics(self, fps: float) -> PostureAnalytics:
        return PostureAnalytics(
            fps, self.bends(), min_confidence=self.min_joint_confidence,
            smoothing_seconds=self.smoothing_seconds, band_edges=self.band_edges,
            three_quarter_ratio=self.three_quarter_ratio, frontal_ratio=self.frontal_ratio,
            frontal_exit_ratio=self.frontal_exit_ratio,
            min_track_seconds=self.min_track_seconds)


class LiftingPostureConfig(ProjectConfig):
    """``config.yaml`` schema: the shared project fields plus the posture settings."""

    posture: PostureConfig = Field(default_factory=PostureConfig)
    cut_threshold: float | None = Field(0.1, gt=0.0, le=1.0)
    """Median grey-level change between two frames that marks a cut to another shot (the
    tracking starts over); null turns the cut check off."""
    panel: PanelAnchor = "top-left"
    max_panel_rows: int = Field(4, ge=1)


class LiftingPosturePipeline:
    """Implements ``core.runner.FramePipeline``."""

    def __init__(self, config: LiftingPostureConfig, segmenter: Segmenter | None = None) -> None:
        self.config = config
        self.segmenter = segmenter or build_segmenter(config.model)

    def start(self, info: VideoInfo) -> None:
        self.fps = info.fps
        self.analytics = self.config.posture.analytics(info.fps)
        self.tracker = Tracker(info.fps, self.config.tracker)
        self.cuts = CutDetector(self.config.cut_threshold)
        self.annotator = SceneAnnotator.from_config(info.resolution_wh, self.config.annotation)
        self.last_index = -1
        self._closed = False

    def process(self, frame: np.ndarray, index: int) -> np.ndarray:
        if self.cuts.update(frame):
            self.analytics.cut(index)
            self.tracker.reset()
        detections = self.segmenter.predict(frame)
        tracked = self.tracker.update(detections)
        keypoints = tracked.data.get(KEYPOINTS) if len(tracked) else None
        if keypoints is None:
            keypoints = np.zeros((len(tracked), 17, 3), dtype=np.float32)
        ids = [] if len(tracked) == 0 else [int(i) for i in tracked.tracker_id]
        measurements = self.analytics.update(ids, keypoints, index)
        self.last_index = index

        scene = frame.copy()
        if len(tracked):
            colours = [UNMEASURED_INDEX if m.band is None else m.band + 1 for m in measurements]
            scene = self.annotator.draw(scene, tracked, [self._label(m) for m in measurements],
                                        color_index=colours)
            min_confidence = self.config.posture.min_joint_confidence
            draw_skeleton(scene, keypoints, colors=SKELETON, min_confidence=min_confidence)
            for measurement, joints in zip(measurements, keypoints, strict=True):
                self._draw_angles(scene, measurement, joints)
        self._draw_banners(scene, index, measurements)
        self._draw_panel(scene, index)
        self._draw_note(scene)
        return scene

    # ------------------------------------------------------------------ drawing

    def _label(self, m: Measurement) -> str:
        if m.view is View.FRONTAL:
            return f"P{m.person} frontal view: no angles"
        text = f"P{m.person}"
        if m.bending:
            text += " bending"
        return text

    def _draw_angles(self, scene: np.ndarray, m: Measurement, joints: np.ndarray) -> None:
        """The trunk line against a vertical, and the knee angle, with their values."""
        if m.view is View.FRONTAL:
            seen = joints[list(SHOULDERS + HIPS), 2] >= self.config.posture.min_joint_confidence
            if seen.any():
                centre = joints[list(SHOULDERS + HIPS), :2][seen].mean(axis=0)
                draw_tag(scene, "frontal view: no angles", (round(centre[0]), round(centre[1])),
                         color=GREY)
            return
        if m.trunk is None or m.side is None:
            return
        i = SIDES.index(m.side)
        hip = tuple(int(v) for v in np.rint(joints[HIPS[i], :2]))
        shoulder = tuple(int(v) for v in np.rint(joints[SHOULDERS[i], :2]))
        colour = BAND_COLOURS[m.band if m.band is not None else 0]
        thickness = max(3, round(min(scene.shape[:2]) / 140))
        length = int(np.hypot(shoulder[0] - hip[0], shoulder[1] - hip[1]))
        top = (hip[0], hip[1] - length)
        _dashed(scene, hip, top, WHITE, max(1, thickness // 2))
        cv2.line(scene, hip, shoulder, BLACK, thickness + 2, cv2.LINE_AA)
        cv2.line(scene, hip, shoulder, colour, thickness, cv2.LINE_AA)
        for point in (hip, shoulder):
            cv2.circle(scene, point, thickness + 1, BLACK, -1, cv2.LINE_AA)
            cv2.circle(scene, point, thickness, colour, -1, cv2.LINE_AA)
        # Trunk value beyond the shoulder, away from the hip.
        direction = np.subtract(shoulder, hip) / max(length, 1)
        offset = 40 * text_scale(scene) / 0.6
        at = (round(shoulder[0] + direction[0] * offset),
              round(shoulder[1] + direction[1] * offset))
        draw_tag(scene, f"trunk {m.trunk:.0f}", at, color=colour)
        leg = straighter_leg(joints, self.config.posture.min_joint_confidence)
        if m.knee is not None and leg is not None:
            knee = joints[LEGS[leg[1]][1], :2]
            straight = m.knee >= self.config.posture.straight_knee_deg
            draw_tag(scene, f"knee {m.knee:.0f}",
                     (round(knee[0] + 60 * text_scale(scene) / 0.6), round(knee[1])),
                     color=(235, 235, 235) if straight else (230, 200, 150))

    def _draw_banners(self, scene: np.ndarray, index: int,
                      measurements: list[Measurement]) -> None:
        """Red banner while someone bends past the risky angle with straight knees; a grey
        one for a second after a cut."""
        lines: list[tuple[str, tuple[int, int, int]]] = []
        posture = self.config.posture
        for m in measurements:
            if m.risky:
                lines.append((f"P{m.person} trunk > {posture.risky_trunk_deg:g} deg, "
                              "knees straight", RED))
        if self.analytics.cuts and index - self.analytics.cuts[-1] < round(self.fps):
            lines.append(("cut to a new shot: tracking starts over", (90, 90, 90)))
        if not lines:
            return
        scale = text_scale(scene) * 1.2
        thickness = max(2, round(scale * 2))
        height, width = scene.shape[:2]
        y = round(height * 0.04)
        for text, colour in lines:
            (w, h), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
            pad = round(10 * scale)
            x0 = max(0, width - w - 2 * pad - round(width * 0.02))
            box = (x0, y, min(width, x0 + w + 2 * pad), y + h + base + 2 * pad)
            cv2.rectangle(scene, box[:2], box[2:], colour, -1, cv2.LINE_AA)
            cv2.rectangle(scene, box[:2], box[2:], BLACK, 2, cv2.LINE_AA)
            cv2.putText(scene, text, (x0 + pad, y + pad + h), cv2.FONT_HERSHEY_SIMPLEX, scale,
                        WHITE, thickness, cv2.LINE_AA)
            y = box[3] + round(6 * scale)

    def _draw_panel(self, scene: np.ndarray, index: int) -> None:
        people = self.analytics.reported_people()
        # Everyone on this frame (reported or not yet), else the last reported person.
        current = sorted(n for n, person in self.analytics.people.items()
                         if person.last_frame == index)
        rows = []
        for number in (current or people[-1:])[: self.config.max_panel_rows]:
            person = self.analytics.people[number]
            row = self.analytics.person_row(number)
            live = person.last_frame == index
            names = band_names(self.analytics.band_edges)
            rows.append([
                f"P{number}",
                str(person.view) if live else "-",
                f"{person.trunk:.0f}" if live and person.trunk is not None else "-",
                f"{person.knee:.0f}" if live and person.knee is not None else "-",
                row["bends"],
                f"{row[f'trunk_{names[2]}_s']:.1f}",
                f"{row['risky_s']:.1f}",
            ])
        if not rows:
            rows = [["-", "-", "-", "-", 0, "0.0", "0.0"]]
        upper = self.analytics.band_edges[1]
        draw_panel(scene, rows, title=f"t={index / self.fps:.1f}s",
                   header=["person", "view", "trunk", "knee", "bends", f">{upper:g} s",
                           "risky s"],
                   anchor=self.config.panel)

    def _draw_note(self, scene: np.ndarray) -> None:
        scale = text_scale(scene) * 0.8
        (width, height), _ = cv2.getTextSize(NOTE, cv2.FONT_HERSHEY_SIMPLEX, scale,
                                             max(1, round(scale * 1.6)))
        draw_tag(scene, NOTE, (width // 2 + 8, scene.shape[0] - height - 8), color=(45, 45, 45),
                 scale=scale)

    # ------------------------------------------------------------------ results

    def _close(self) -> None:
        """Close the bends still open at the end of the video (once)."""
        if not self._closed:
            self._closed = True
            self.analytics.finish()

    def table(self) -> list[dict]:
        self._close()
        return self.analytics.table()

    def bend_table(self) -> list[dict]:
        self._close()
        return self.analytics.bend_rows()

    def summary(self) -> dict:
        self._close()
        return {
            "note": "A demonstration of pose estimation, not a medical or occupational safety "
                    "assessment.",
            "model": {
                "backend": self.config.model.backend,
                "weights": self.config.model.weights,
                "confidence": self.config.model.confidence,
                "device": self.segmenter.device,
            },
            "posture": self.config.posture.model_dump(),
            "cut_threshold": self.config.cut_threshold,
            **self.analytics.summary(),
        }

    def finish(self, output_dir: Path, stem: str) -> dict[str, Path]:
        """Write the bends CSV, the per-frame angles and the chart."""
        self._close()
        files = {}
        for name, rows, columns in (("bends", self.bend_table(), BEND_COLUMNS),
                                    ("angles", self.analytics.angle_rows(), ANGLE_COLUMNS)):
            path = output_dir / f"{stem}_{name}.csv"
            if rows:
                write_table(path, rows)
            else:  # nothing measured: still write the header, so the file has the same shape
                with path.open("w", encoding="utf-8", newline="") as handle:
                    handle.write(",".join(columns) + "\n")
            files[name] = path
        chart = output_dir / f"{stem}_trunk.png"
        cv2.imwrite(str(chart), draw_chart(self.analytics, self.config.posture,
                                           max(self.last_index + 1, 1) / self.fps))
        files["chart"] = chart
        return files


def _dashed(image: np.ndarray, start: tuple[int, int], end: tuple[int, int],
            colour: tuple[int, int, int], thickness: int, dash: int = 8) -> None:
    length = float(np.hypot(end[0] - start[0], end[1] - start[1]))
    if length < 1:
        return
    steps = int(length // dash)
    for k in range(0, steps, 2):
        a = k * dash / length
        b = min(1.0, (k + 1) * dash / length)
        p = (round(start[0] + (end[0] - start[0]) * a), round(start[1] + (end[1] - start[1]) * a))
        q = (round(start[0] + (end[0] - start[0]) * b), round(start[1] + (end[1] - start[1]) * b))
        cv2.line(image, p, q, colour, thickness, cv2.LINE_AA)


def draw_chart(analytics: PostureAnalytics, posture: PostureConfig, duration: float,
               size: tuple[int, int] = (1280, 460)) -> np.ndarray:
    """Trunk angle (thick) and knee angle (thin) of every reported person over time.

    Drawn with OpenCV (no plotting library). Shaded: the bends, coloured by class; grey
    ticks along the bottom: frontal view (no angle); dashed vertical lines: cuts.
    """
    width, height = size
    image = np.full((height, width, 3), 255, dtype=np.uint8)
    left, right, top, bottom = 70, 20, 40, 60
    plot_w, plot_h = width - left - right, height - top - bottom
    top_deg = 180.0
    font, grey = cv2.FONT_HERSHEY_SIMPLEX, (110, 110, 110)

    def x_of(seconds: float) -> int:
        return left + round(plot_w * min(max(seconds / max(duration, 1e-6), 0.0), 1.0))

    def y_of(degrees: float) -> int:
        return top + round(plot_h * (1 - min(max(degrees, 0.0), top_deg) / top_deg))

    for bend in analytics.bends():
        x0, x1 = x_of(bend.start_s), x_of(bend.end_s)
        cv2.rectangle(image, (x0, top), (max(x1, x0 + 2), top + plot_h), CLASS_COLOURS[bend.kind],
                      -1)
        cv2.putText(image, CLASS_NAMES[bend.kind], (x0 + 2, top + 14), font, 0.4, BLACK, 1,
                    cv2.LINE_AA)
    for degrees in range(0, int(top_deg) + 1, 30):
        y = y_of(degrees)
        cv2.line(image, (left, y), (left + plot_w, y), (235, 235, 235), 1)
        cv2.putText(image, f"{degrees}", (left - 40, y + 5), font, 0.45, grey, 1, cv2.LINE_AA)
    for degrees, label in ((posture.band_edges[0], "trunk band"),
                           (posture.band_edges[1], "trunk band"),
                           (posture.straight_knee_deg, "straight knee")):
        y = y_of(degrees)
        cv2.line(image, (left, y), (left + plot_w, y), grey, 1, cv2.LINE_AA)
        cv2.putText(image, f"{label} {degrees:g}", (left + plot_w - 170, y - 5), font, 0.42,
                    grey, 1, cv2.LINE_AA)
    for index in analytics.cuts:
        x = x_of(index / analytics.fps)
        _dashed(image, (x, top), (x, top + plot_h), BLACK, 1, dash=6)
        cv2.putText(image, "cut", (x + 3, top + plot_h - 6), font, 0.45, BLACK, 1, cv2.LINE_AA)
    step = 2 if duration <= 30 else 5 if duration <= 90 else 30
    for second in range(0, int(duration) + 1, step):
        x = x_of(second)
        cv2.line(image, (x, top + plot_h), (x, top + plot_h + 5), grey, 1)
        cv2.putText(image, f"{second}", (x - 8, top + plot_h + 22), font, 0.45, grey, 1,
                    cv2.LINE_AA)
    cv2.putText(image, "seconds", (left + plot_w // 2 - 30, height - 10), font, 0.5, grey, 1,
                cv2.LINE_AA)
    cv2.putText(image, "trunk flexion (thick) and knee angle (thin), degrees; shaded = bends; "
                       "grey ticks = frontal view", (left, 25), font, 0.52, BLACK, 1, cv2.LINE_AA)
    rows = analytics.angle_rows()
    for n, person in enumerate(analytics.reported_people()):
        cv2.putText(image, f"P{person}", (left + plot_w - 40 * (n + 1), 25), font, 0.55,
                    CHART_COLOURS[(person - 1) % len(CHART_COLOURS)], 2, cv2.LINE_AA)
        colour = CHART_COLOURS[(person - 1) % len(CHART_COLOURS)]
        mine = [row for row in rows if row["person"] == person]
        for key, thickness in (("knee_deg", 1), ("trunk_deg", 2)):
            piece: list[tuple[int, int]] = []
            last = None
            for row in mine + [None]:
                value = None if row is None else row[key]
                if value is None or (last is not None and row["frame"] - last > 3):
                    if len(piece) > 1:
                        cv2.polylines(image, [np.array(piece, dtype=np.int32)], False, colour,
                                      thickness, cv2.LINE_AA)
                    piece = []
                if value is not None:
                    piece.append((x_of(row["time_s"]), y_of(value)))
                    last = row["frame"]
        for row in mine:
            if row["view"] == str(View.FRONTAL):
                x = x_of(row["time_s"])
                cv2.line(image, (x, top + plot_h - 8), (x, top + plot_h), GREY, 2)
    cv2.rectangle(image, (left, top), (left + plot_w, top + plot_h), grey, 1)
    return image
