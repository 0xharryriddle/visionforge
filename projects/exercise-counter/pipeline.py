"""Exercise counter: body pose -> track -> joint angle -> repetitions per person.

Everything heavy lives in ``core``; the numbers are decided in ``logic.py``. This file holds
the config schema (exercise presets) and decides what the output video looks like.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import cv2
import numpy as np
import supervision as sv
from logic import JOINTS, REP_COLUMNS, ExerciseAnalytics, Measurement, Phase
from pydantic import Field, model_validator

from core.annotate import (
    BLACK,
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

JointName = str
PALETTE = sv.ColorPalette.DEFAULT
# Phase colours (BGR): extended / flexed / not measured on this frame.
PHASE_COLOURS = {Phase.EXTENDED: (80, 200, 80), Phase.FLEXED: (0, 165, 255),
                 Phase.UNKNOWN: (170, 170, 170)}


class ExercisePreset(StrictModel):
    """How one exercise is measured and when a repetition counts."""

    joints: tuple[JointName, JointName, JointName]
    """Three joints; the angle is measured at the middle one (hip-KNEE-ankle for a squat)."""
    extended_angle: float = Field(gt=0, le=180)
    """Above this the joint counts as extended (standing up, arms locked out)."""
    flexed_angle: float = Field(gt=0, le=180)
    """Below this the joint counts as flexed (bottom of the squat, chest at the floor)."""
    min_rep_seconds: float = Field(0.5, ge=0)
    """A full cycle faster than this is a keypoint glitch, not a repetition."""
    rest: Literal["extended", "flexed"] = "extended"
    """Position a repetition starts and ends in: extended for a squat (standing), flexed for a
    jumping jack (arms down, small shoulder angle)."""
    extended_label: str = "up"
    """Name of the extended position on the video (a pull-up hangs "down" when extended)."""
    flexed_label: str = "down"

    @model_validator(mode="after")
    def _validate(self) -> ExercisePreset:
        unknown = [name for name in self.joints if name not in JOINTS]
        if unknown:
            raise ValueError(f"unknown joints {unknown}; use {sorted(JOINTS)}")
        if self.extended_angle <= self.flexed_angle:
            raise ValueError(f"extended_angle ({self.extended_angle}) must be greater than "
                             f"flexed_angle ({self.flexed_angle})")
        return self


class CountingConfig(StrictModel):
    """Measurement settings shared by every exercise (see ``logic.ExerciseAnalytics``)."""

    min_joint_confidence: float = Field(0.5, ge=0.0, le=1.0)
    """Frames where none of the two limbs has its three joints above this are skipped."""
    smoothing_seconds: float = Field(0.1, ge=0.0)
    """Window of the running median applied to the angle."""
    max_gap_seconds: float = Field(1.0, ge=0.0)
    """After a longer gap in measurements the smoothing restarts."""
    min_track_seconds: float = Field(1.0, ge=0.0)
    """People measured for less than this, without any repetition, are left out of the tables."""


class ExerciseCounterConfig(ProjectConfig):
    """``config.yaml`` schema: the shared project fields plus the exercise presets."""

    exercise: str
    presets: dict[str, ExercisePreset] = Field(min_length=1)
    counting: CountingConfig = Field(default_factory=CountingConfig)
    panel: PanelAnchor = "top-left"
    max_panel_rows: int = Field(6, ge=1)
    """At most this many people in the on-video panel (the ones with most repetitions)."""

    @model_validator(mode="after")
    def _validate(self) -> ExerciseCounterConfig:
        if self.exercise not in self.presets:
            raise ValueError(f"exercise {self.exercise!r} has no preset; "
                             f"available: {sorted(self.presets)}")
        return self

    @property
    def preset(self) -> ExercisePreset:
        return self.presets[self.exercise]

    def with_preset(self, exercise: str | None = None, **changes) -> ExerciseCounterConfig:
        """Copy that selects ``exercise`` and overrides some of its fields (None = keep)."""
        name = exercise or self.exercise
        if name not in self.presets:
            raise ValueError(f"exercise {name!r} has no preset; available: {sorted(self.presets)}")
        updates = {key: value for key, value in changes.items() if value is not None}
        preset = ExercisePreset.model_validate(
            {**self.presets[name].model_dump(), **updates})
        return self.model_copy(update={"exercise": name,
                                       "presets": {**self.presets, name: preset}})


class ExerciseCounterPipeline:
    """Implements ``core.runner.FramePipeline``."""

    def __init__(self, config: ExerciseCounterConfig, segmenter: Segmenter | None = None) -> None:
        self.config = config
        self.segmenter = segmenter or build_segmenter(config.model)

    def start(self, info: VideoInfo) -> None:
        preset, counting = self.config.preset, self.config.counting
        self.fps = info.fps
        self.analytics = ExerciseAnalytics(
            preset.joints, preset.extended_angle, preset.flexed_angle, info.fps,
            min_rep_seconds=preset.min_rep_seconds,
            rest=preset.rest,
            min_confidence=counting.min_joint_confidence,
            smoothing_frames=max(1, round(counting.smoothing_seconds * info.fps)),
            max_gap_seconds=counting.max_gap_seconds,
            min_track_seconds=counting.min_track_seconds,
        )
        self.tracker = Tracker(info.fps, self.config.tracker)
        self.annotator = SceneAnnotator.from_config(info.resolution_wh, self.config.annotation)

    def process(self, frame: np.ndarray, index: int) -> np.ndarray:
        detections = self.segmenter.predict(frame)
        tracked = self.tracker.update(detections)
        keypoints = tracked.data.get(KEYPOINTS) if len(tracked) else None
        if keypoints is None:
            keypoints = np.zeros((len(tracked), 17, 3), dtype=np.float32)
        ids = [] if len(tracked) == 0 else [int(i) for i in tracked.tracker_id]
        measurements = self.analytics.update(ids, keypoints, index)

        # Only draw people whose exercise joints have been measured at least once: a leg
        # reflected in a mirror is a "person" to the detector but not someone exercising.
        shown = np.array([self.analytics.ever_measured(i) for i in ids], dtype=bool)
        scene = frame.copy()
        if shown.any():
            people = tracked[shown]
            shown_ids = [i for i, keep in zip(ids, shown, strict=True) if keep]
            shown_measurements = [m for m, keep in zip(measurements, shown, strict=True) if keep]
            scene = self.annotator.draw(scene, people, self._labels(shown_measurements),
                                        color_index=shown_ids)
            draw_skeleton(scene, keypoints[shown],
                          colors=[PALETTE.by_idx(i).as_bgr() for i in shown_ids],
                          min_confidence=self.config.counting.min_joint_confidence)
            for measurement, joints in zip(shown_measurements, keypoints[shown], strict=True):
                self._draw_angle(scene, measurement, joints)
        self._draw_panel(scene, index)
        return scene

    # ------------------------------------------------------------------ drawing

    def _phase_label(self, phase: Phase) -> str:
        preset = self.config.preset
        return {Phase.EXTENDED: preset.extended_label, Phase.FLEXED: preset.flexed_label,
                Phase.UNKNOWN: "-"}[phase]

    def _labels(self, measurements: list[Measurement]) -> list[str]:
        return [f"#{m.tracker_id} reps {m.reps}" for m in measurements]

    def _draw_angle(self, scene: np.ndarray, measurement: Measurement,
                    joints: np.ndarray) -> None:
        """Highlight the measured limb and write the angle and phase next to the joint."""
        if measurement.joints is None or measurement.angle is None:
            return
        points = [tuple(int(v) for v in np.rint(joints[i, :2])) for i in measurement.joints]
        colour = PHASE_COLOURS[measurement.phase]
        thickness = max(3, round(min(scene.shape[:2]) / 160))
        for start, end in ((points[0], points[1]), (points[1], points[2])):
            cv2.line(scene, start, end, BLACK, thickness + 2, cv2.LINE_AA)
            cv2.line(scene, start, end, colour, thickness, cv2.LINE_AA)
        cv2.circle(scene, points[1], thickness * 2, BLACK, -1, cv2.LINE_AA)
        cv2.circle(scene, points[1], thickness * 2 - 2, colour, -1, cv2.LINE_AA)
        # Text on the outside of the joint: away from the midpoint of the two other joints.
        outward = np.subtract(points[1], np.add(points[0], points[2]) / 2)
        norm = float(np.linalg.norm(outward)) or 1.0
        offset = outward / norm * 45 * text_scale(scene) / 0.6
        centre = (round(points[1][0] + offset[0]), round(points[1][1] + offset[1]))
        text = f"{measurement.angle:.0f} deg {self._phase_label(measurement.phase)}"
        draw_tag(scene, text, centre, color=colour)

    def _draw_panel(self, scene: np.ndarray, index: int) -> None:
        preset = self.config.preset
        people = sorted(self.analytics.reported_people(),
                        key=lambda i: (-self.analytics.people[i].counter.count, i))
        rows = []
        for tracker_id in people[: self.config.max_panel_rows]:
            person = self.analytics.people[tracker_id]
            live = person.last_frame == index and person.last_measured == index
            angle = f"{person.angle:.0f}" if live and person.angle is not None else "-"
            phase = self._phase_label(person.counter.phase) if live else "-"
            rows.append([f"#{tracker_id}", person.counter.count, phase, angle])
        if not rows:
            rows = [["-", 0, "-", "-"]]
        title = (f"{self.config.exercise}  t={index / self.fps:.1f}s  "
                 f"{preset.extended_label}>{preset.extended_angle:g}  "
                 f"{preset.flexed_label}<{preset.flexed_angle:g}")
        draw_panel(scene, rows, title=title, header=["person", "reps", "phase", "angle"],
                   anchor=self.config.panel)

    # ------------------------------------------------------------------ results

    def table(self) -> list[dict]:
        return self.analytics.table()

    def rep_table(self) -> list[dict]:
        return self.analytics.rep_rows()

    def summary(self) -> dict:
        preset = self.config.preset
        return {
            "model": {
                "backend": self.config.model.backend,
                "weights": self.config.model.weights,
                "confidence": self.config.model.confidence,
                "device": self.segmenter.device,
            },
            "exercise": {"name": self.config.exercise, **preset.model_dump()},
            "counting": self.config.counting.model_dump(),
            **self.analytics.summary(),
        }

    def finish(self, output_dir: Path, stem: str) -> dict[str, Path]:
        """Write the per-repetition table next to the standard outputs."""
        path = output_dir / f"{stem}_reps.csv"
        rows = self.rep_table()
        if rows:
            write_table(path, rows)
        else:  # no repetition: still write the header, so the file always has the same shape
            path.write_text(",".join(REP_COLUMNS) + "\n", encoding="utf-8")
        return {"reps": path}
