"""Camera health: classical image measures per frame -> debounced states -> events.

No neural network: every measure is OpenCV and numpy (``logic.py``), so the pipeline runs on
any CPU and can sit in front of any other project. An optional fault-injection stage degrades
the frames *before* the detector sees them (simulated faults with exact ground truth), and the
summary compares what was detected with what was injected.

This file holds the config schema, wires the injector and the detector together and decides
what the outputs look like.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from chart import KIND_BGR, draw_chart
from logic import (
    EXPECTED,
    KINDS,
    LABELS,
    LOST,
    CameraHealth,
    Fault,
    FaultInjector,
    Measures,
    Thresholds,
    match_faults,
)
from pydantic import Field, model_validator

from core.annotate import BLACK, FONT, GREEN, WHITE, YELLOW, text_scale
from core.config import ConfigPath, StrictModel, VideoSource
from core.runner import write_table
from core.video import VideoInfo

EVENT_COLUMNS = ("kind", "label", "start_s", "raised_s", "end_s", "duration_s", "worst",
                 "unit", "note", "open", "simulated_fault")
FAULT_COLUMNS = ("fault", "what", "from_s", "to_s", "expected", "found", "delay_s",
                 "onset_error_s", "detected_s", "fault_s", "worst", "also")


# --------------------------------------------------------------------------- config


class FaultConfig(StrictModel):
    """One simulated fault (see ``logic.Fault``)."""

    kind: Literal["blur", "cover", "shift", "dark", "bright", "freeze"]
    start: float = Field(ge=0)
    end: float = Field(gt=0)
    strength: float | None = Field(None, ge=0)
    ramp: float = Field(0.0, ge=0)
    opacity: float = Field(1.0, gt=0, le=1)
    corner: Literal["bottom-left", "bottom-right", "top-left", "top-right", "centre"] = \
        "bottom-left"
    direction_deg: float = 30.0
    rotation_deg: float = 0.0

    @model_validator(mode="after")
    def _validate(self) -> FaultConfig:
        if self.end <= self.start:
            raise ValueError(f"fault {self.kind}: end ({self.end}) must be after start "
                             f"({self.start})")
        if self.kind == "cover" and self.strength is not None and self.strength > 1:
            raise ValueError("cover strength is the share of the frame covered (0-1)")
        if self.kind == "dark" and self.strength is not None and self.strength >= 1:
            raise ValueError("dark strength is a brightness gain below 1 (0.3 = 30 % as bright)")
        if self.kind == "bright" and self.strength is not None and self.strength <= 1:
            raise ValueError("bright strength is a brightness gain above 1 (2 = twice as bright)")
        return self

    def fault(self) -> Fault:
        return Fault(**self.model_dump())


class DetectConfig(StrictModel):
    """Every threshold of ``logic.Thresholds``; ``config.yaml`` says what each one means."""

    long_side: int = Field(640, ge=64)
    cell_px: int = Field(40, ge=8)
    learn_seconds: float = Field(2.0, gt=0)
    hold_seconds: float = Field(0.5, ge=0)
    release_seconds: float = Field(1.0, ge=0)
    adapt_brightness_s: float = Field(30.0, gt=0)
    adapt_texture_s: float = Field(10.0, gt=0)
    adapt_sharpness_s: float = Field(60.0, gt=0)
    min_texture: float = Field(0.03, ge=0)
    collapse_ratio: float = Field(0.35, gt=0, lt=1)
    blocked_on: float = Field(0.2, gt=0, le=1)
    blocked_off: float = Field(0.12, gt=0, le=1)
    blocked_onset_s: float = Field(2.0, gt=0)
    blur_on: float = Field(0.55, gt=0)
    blur_off: float = Field(0.7, gt=0)
    dark_on: float = Field(0.5, gt=0)
    dark_off: float = Field(0.6, gt=0)
    dark_level: float = Field(25.0, ge=0, le=255)
    bright_on: float = Field(1.6, gt=1)
    bright_off: float = Field(1.4, gt=1)
    bright_level: float = Field(220.0, ge=0, le=255)
    clipped_on: float = Field(0.1, gt=0, le=1)
    clipped_off: float = Field(0.05, gt=0, le=1)
    still_level: float = Field(0.02, ge=0)
    frozen_seconds: float = Field(1.0, gt=0)
    cut_residual: float = Field(0.035, gt=0)
    cut_follow: float = Field(0.3, ge=0, le=1)
    cut_unchanged: float = Field(0.35, ge=0, le=1)
    cut_texture: float = Field(0.4, ge=0, le=1)
    moved_on_px: float = Field(10.0, gt=0)
    moved_off_px: float = Field(6.0, gt=0)
    lost_change: float = Field(0.03, ge=0)
    min_points: int = Field(12, ge=4)
    settle_seconds: float = Field(5.0, gt=0)
    steady_px: float = Field(4.0, gt=0)

    @model_validator(mode="after")
    def _validate(self) -> DetectConfig:
        pairs = [("blocked_off", "blocked_on"), ("blur_on", "blur_off"), ("dark_on", "dark_off"),
                 ("bright_off", "bright_on"), ("clipped_off", "clipped_on"),
                 ("moved_off_px", "moved_on_px")]
        for low, high in pairs:
            if getattr(self, low) > getattr(self, high):
                raise ValueError(f"detect.{low} must not be above detect.{high} (hysteresis)")
        return self

    def thresholds(self) -> Thresholds:
        return Thresholds(**self.model_dump())


class OverlayConfig(StrictModel):
    meters: bool = True
    """Draw the measures as small meters (bottom left)."""
    cells: bool = True
    """Outline the grid cells whose texture collapsed (blocked)."""
    shift: bool = True
    """Draw where the reference view is now (moved)."""


class CameraHealthConfig(StrictModel):
    """``config.yaml`` schema. Not a ``core.config.ProjectConfig``: there is no model, so no
    ``model:``, ``tracker:`` or ``annotation:`` section."""

    source: VideoSource
    output_dir: ConfigPath
    max_frames: int | None = Field(None, ge=1)
    show: bool = False
    faults: list[FaultConfig] = Field(default_factory=list)
    detect: DetectConfig = Field(default_factory=DetectConfig)
    overlay: OverlayConfig = Field(default_factory=OverlayConfig)


# --------------------------------------------------------------------------- drawing


def _bar(scene: np.ndarray, x: int, y: int, width: int, height: int, fraction: float,
         marks: list[float], alarm: bool) -> None:
    cv2.rectangle(scene, (x, y), (x + width, y + height), (90, 90, 90), -1)
    fill = round(width * min(max(fraction, 0.0), 1.0))
    if fill > 0:
        cv2.rectangle(scene, (x, y), (x + fill, y + height), (61, 60, 220) if alarm else GREEN,
                      -1)
    for mark in marks:
        mx = x + round(width * min(max(mark, 0.0), 1.0))
        cv2.line(scene, (mx, y - 2), (mx, y + height + 2), WHITE, 1)


class Overlay:
    """State banner, simulated-fault caption, meters, blocked cells and the estimated shift."""

    def __init__(self, info: VideoInfo, thresholds: Thresholds, grid: tuple[int, int],
                 config: OverlayConfig, has_faults: bool) -> None:
        self.info, self.th, self.grid, self.config = info, thresholds, grid, config
        self.has_faults = has_faults
        self.scale = text_scale(np.zeros((info.height, info.width), np.uint8))

    def draw(self, scene: np.ndarray, m: Measures, faults: list[Fault],
             alarms: dict[str, float]) -> np.ndarray:
        if self.config.cells and m.collapsed is not None and "blocked" in m.state:
            self._cells(scene, m.collapsed)
        if self.config.shift and m.matrix is not None and (
                "moved" in m.state or (m.shift_px or 0) > self.th.moved_off_px):
            self._shift(scene, m.matrix, m.shift_px, "moved" in m.state)
        self._banner(scene, m, alarms)
        if faults:
            self._fault_caption(scene, faults)
        elif self.has_faults:
            self._box_text(scene, "this video has SIMULATED faults: captioned while on",
                           self.scale * 0.6, (220, 220, 220), top_right=True)
        if self.config.meters:
            self._meters(scene, m)
        return scene

    def _box_text(self, scene, text: str, s: float, colour, top_right: bool = False,
                  origin: tuple[int, int] = (0, 0)) -> int:
        """Text on a dark box; returns the box's right edge."""
        thickness = max(1, round(s * 1.8))
        (width, height), _ = cv2.getTextSize(text, FONT, s, thickness)
        pad = round(8 * self.scale)
        x0, y0 = origin
        if top_right:
            x0, y0 = self.info.width - width - 2 * pad - 10, 10
        cv2.rectangle(scene, (x0, y0), (x0 + width + 2 * pad, y0 + height + 2 * pad), BLACK, -1)
        cv2.putText(scene, text, (x0 + pad, y0 + height + pad), FONT, s, colour, thickness,
                    cv2.LINE_AA)
        return x0 + width + 2 * pad

    def _banner(self, scene, m: Measures, alarms: dict[str, float]) -> None:
        s = self.scale * 1.15
        if m.state:
            text = " + ".join(LABELS[k].upper() for k in m.state)
            text += f" since {min(alarms.get(k, m.time_s) for k in m.state):.1f} s"
            colour = KIND_BGR[m.state[0]]
        elif m.learning:
            text, colour = "LEARNING THE BASELINE", (120, 120, 120)
        else:
            text, colour = "CAMERA OK", (60, 150, 40)
        thickness = max(2, round(s * 2))
        (width, height), _ = cv2.getTextSize(text, FONT, s, thickness)
        pad = round(10 * self.scale)
        cv2.rectangle(scene, (0, 0), (width + 2 * pad, height + 2 * pad), colour, -1)
        cv2.putText(scene, text, (pad, height + pad), FONT, s, WHITE, thickness, cv2.LINE_AA)
        clock = f"video time {m.time_s:.1f} s"
        (_, clock_h), _ = cv2.getTextSize(clock, FONT, self.scale * 0.7, 1)
        self._box_text(scene, clock, self.scale * 0.7, WHITE,
                       origin=(width + 2 * pad, (height + 2 * pad - clock_h) // 2 - pad))

    def _fault_caption(self, scene, faults: list[Fault]) -> None:
        s = self.scale * 0.85
        thickness = max(1, round(s * 1.8))
        lines = ["SIMULATED FAULT (injected, not real):"] + [
            f"{f.describe()}  {f.start:g}-{f.end:g} s" for f in faults]
        sizes = [cv2.getTextSize(line, FONT, s, thickness)[0] for line in lines]
        width = max(w for w, _ in sizes)
        line_h = round(max(h for _, h in sizes) * 1.8)
        pad = round(8 * self.scale)
        x0 = self.info.width - width - 2 * pad - 10
        y0 = 10
        cv2.rectangle(scene, (x0, y0), (x0 + width + 2 * pad, y0 + line_h * len(lines) + pad),
                      YELLOW, -1)
        for number, line in enumerate(lines):
            cv2.putText(scene, line, (x0 + pad, y0 + pad + line_h * (number + 1) - line_h // 4),
                        FONT, s, BLACK, thickness, cv2.LINE_AA)

    def _meters(self, scene, m: Measures) -> None:
        th = self.th
        s = self.scale * 0.62
        rows = []
        if m.sharpness is not None:
            rows.append(("sharpness", f"{m.sharpness:.2f}x", m.sharpness / 1.5,
                         [th.blur_on / 1.5], m.sharpness < th.blur_on))
        if m.blocked_new is not None:
            rows.append(("blocked", f"{max(m.blocked_new, 0):.0%}", max(m.blocked_new, 0) / 0.6,
                         [th.blocked_on / 0.6], m.blocked_new >= th.blocked_on))
        if m.brightness is not None:
            value = np.log2(max(m.brightness, 1 / 8))
            rows.append(("brightness", f"{m.brightness:.2f}x", (value + 2) / 4,
                         [(np.log2(th.dark_on) + 2) / 4, (np.log2(th.bright_on) + 2) / 4],
                         m.brightness < th.dark_on or m.brightness > th.bright_on))
        if m.shift_px is not None:
            if m.shift_px == LOST:
                rows.append(("shift", "lost", 1.0, [th.moved_on_px / 40], True))
            else:
                rows.append(("shift", f"{m.shift_px:.0f} px", m.shift_px / 40,
                             [th.moved_on_px / 40], m.shift_px > th.moved_on_px))
        rows.append(("no new frame", f"{m.still_s:.1f} s", m.still_s / 2,
                     [th.frozen_seconds / 2], m.still_s >= th.frozen_seconds))
        thickness = max(1, round(s * 1.6))
        label_w = cv2.getTextSize("no new frame", FONT, s, thickness)[0][0]
        value_w = cv2.getTextSize("0.00x", FONT, s, thickness)[0][0]
        bar_w = round(150 * self.scale)
        line_h = round(26 * self.scale)
        pad = round(8 * self.scale)
        width = label_w + bar_w + value_w + 4 * pad
        height = line_h * len(rows) + pad
        x0, y0 = 10, self.info.height - height - round(34 * self.scale)
        region = scene[y0:y0 + height, x0:x0 + width]
        cv2.addWeighted(np.zeros_like(region), 0.6, region, 0.4, 0, dst=region)
        for number, (name, value, fraction, marks, alarm) in enumerate(rows):
            y = y0 + pad + line_h * number
            cv2.putText(scene, name, (x0 + pad, y + line_h - 2 * pad), FONT, s, WHITE,
                        thickness, cv2.LINE_AA)
            _bar(scene, x0 + 2 * pad + label_w, y + pad // 2, bar_w, line_h - 2 * pad,
                 fraction, marks, alarm)
            cv2.putText(scene, value, (x0 + 3 * pad + label_w + bar_w, y + line_h - 2 * pad),
                        FONT, s, WHITE, thickness, cv2.LINE_AA)

    def _cells(self, scene, collapsed: np.ndarray) -> None:
        rows, cols = collapsed.shape
        cell_w, cell_h = self.info.width / cols, self.info.height / rows
        for r, c in zip(*np.nonzero(collapsed), strict=True):
            cv2.rectangle(scene, (round(c * cell_w) + 2, round(r * cell_h) + 2),
                          (round((c + 1) * cell_w) - 2, round((r + 1) * cell_h) - 2),
                          KIND_BGR["blocked"], 2)

    def _shift(self, scene, matrix: np.ndarray, shift_px: float, alarm: bool) -> None:
        """Where the reference view's outline and centre are now."""
        w, h = self.info.width, self.info.height
        corners = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float64)
        now = corners @ matrix[:, :2].T + matrix[:, 2]
        colour = KIND_BGR["moved"] if alarm else (200, 200, 200)
        cv2.polylines(scene, [np.rint(now).astype(np.int32)], True, colour, 2, cv2.LINE_AA)
        centre = np.array([w / 2, h / 2])
        moved = centre @ matrix[:, :2].T + matrix[:, 2]
        start = tuple(int(v) for v in np.rint(centre))
        end = tuple(int(v) for v in np.rint(centre + (moved - centre) * 4))
        cv2.arrowedLine(scene, start, end, colour, 2, cv2.LINE_AA, tipLength=0.25)
        self._box_text(scene, f"view shifted {shift_px:.0f} px (arrow x4)", self.scale * 0.6,
                       WHITE, origin=(start[0] + 12, start[1] - round(40 * self.scale)))


# --------------------------------------------------------------------------- pipeline


class CameraHealthPipeline:
    """Implements ``core.runner.FramePipeline`` (with ``finish``); no model."""

    def __init__(self, config: CameraHealthConfig) -> None:
        self.config = config
        self.thresholds = config.detect.thresholds()
        self.faults = [f.fault() for f in config.faults]

    def start(self, info: VideoInfo) -> None:
        self.info = info
        self.monitor = CameraHealth(info.width, info.height, info.fps, self.thresholds)
        self.injector = FaultInjector([Fault(**vars(f)) for f in self.faults])
        self.overlay = Overlay(info, self.thresholds, self.monitor.grid, self.config.overlay,
                               bool(self.faults))
        self.rows: list[dict] = []
        self.cost_s: list[float] = []
        self.inject_s = 0.0
        self.alarms: dict[str, float] = {}
        self._events: list | None = None

    def process(self, frame: np.ndarray, index: int) -> np.ndarray:
        t = index / self.info.fps
        started = time.perf_counter()
        frame, active = self.injector.apply(frame, t)
        measured = time.perf_counter()
        m = self.monitor.update(frame, index)
        self.cost_s.append(time.perf_counter() - measured)
        self.inject_s += measured - started
        for kind in m.state:
            if kind not in self.alarms:  # the alarm is dated from when its condition began
                self.alarms[kind] = next((e.start_s for e in reversed(
                    self.monitor.events(final=False)) if e.kind == kind), t)
        for kind in list(self.alarms):
            if kind not in m.state:
                del self.alarms[kind]
        row = m.row()
        row["simulated_fault"] = " ".join(f.kind for f in active)
        self.rows.append(row)
        return self.overlay.draw(frame.copy(), m, active, self.alarms)

    # ------------------------------------------------------------------ results

    def events(self):
        if self._events is None:
            self._events = self.monitor.events(final=True)
        return self._events

    def duration_s(self) -> float:
        return self.rows[-1]["time_s"] if self.rows else 0.0

    def _faults_in_video(self) -> list[Fault]:
        return [f for f in self.faults if f.start < self.duration_s()]

    def comparison(self) -> tuple[list[dict], list]:
        return match_faults(self.events(), self._faults_in_video())

    def table(self) -> list[dict]:
        """One row per detected event (the events CSV)."""
        rows = []
        for event in self.events():
            row = event.row()
            row["simulated_fault"] = " ".join(
                f.kind for f in self.faults
                if f.start <= (event.end_s if event.end_s is not None else 1e9)
                and event.start_s <= f.end + 1.0 and EXPECTED[f.kind] == event.kind)
            rows.append(row)
        return rows

    def summary(self) -> dict:
        events = self.events()
        comparison, unmatched = self.comparison()
        cost_ms = np.array(self.cost_s) * 1000 if self.cost_s else np.zeros(1)
        analysed = sum(1 for r in self.rows if r["analysed"])
        seconds = {kind: 0.0 for kind in KINDS if kind != "cut"}
        for event in events:
            if event.kind in seconds:
                seconds[event.kind] += event.duration_s
        skipped = [f for f in self.faults if f not in self._faults_in_video()]
        return {
            "detector": "classical image measures (OpenCV + numpy), no model",
            "thresholds": self.config.detect.model_dump(),
            "analysis_size": list(self.monitor.work),
            "grid": list(self.monitor.grid),
            "duration_s": round(self.duration_s(), 3),
            "frames_analysed": analysed,
            "frames_repeated": len(self.rows) - analysed,
            "analysis_ms_per_frame": {"mean": round(float(cost_ms.mean()), 2),
                                      "median": round(float(np.median(cost_ms)), 2),
                                      "p95": round(float(np.percentile(cost_ms, 95)), 2)},
            "events": [event.row() for event in events],
            "seconds_per_kind": {k: round(v, 2) for k, v in seconds.items()},
            "simulated_faults": {
                "note": "These faults were injected on purpose before the detector saw the "
                        "frames; they are not in the source video." if self.faults else
                        "No simulated faults: the video was analysed as it is.",
                "faults": [dict(vars(f)) for f in self.faults],
                "comparison": comparison,
                "not_reached": [f.describe() for f in skipped],
                "events_matching_no_fault": [e.row() for e in unmatched],
            },
        }

    def finish(self, output_dir: Path, stem: str) -> dict[str, Path]:
        """Per-frame measures, the fault comparison and the chart."""
        files: dict[str, Path] = {}
        measures = output_dir / f"{stem}_measures.csv"
        write_table(measures, self.rows)
        files["measures"] = measures
        if not self.events():  # core writes an empty file for an empty table: give it a header
            (output_dir / f"{stem}_summary.csv").write_text(",".join(EVENT_COLUMNS) + "\n",
                                                            encoding="utf-8")
        if self.faults:
            path = output_dir / f"{stem}_faults.csv"
            write_table(path, self.comparison()[0] or [dict.fromkeys(FAULT_COLUMNS)])
            files["faults"] = path
        chart = output_dir / f"{stem}_chart.png"
        title = (f"Camera health of {stem}: measures over time"
                 + (" (with simulated faults)" if self.faults else ""))
        image = draw_chart(self.rows, [e.row() for e in self.events()],
                           [{"what": f.describe(), "from_s": f.start, "to_s": f.end}
                            for f in self.faults],
                           self.thresholds, max(self.duration_s(), 1e-6), title)
        cv2.imwrite(str(chart), image)
        files["chart"] = chart
        return files
