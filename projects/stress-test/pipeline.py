"""Stress test: decode a frame once -> degrade it at every level -> run the source project's
detector, tracker and counting line on each version -> compare every level with the clean run.

Each level (and the clean reference) has its own fresh ``core.tracking.Tracker`` and
``core.counting.LineCounter``, built from the same settings, so the only difference between two
runs is the picture. The frame-rate degradation does not change pixels: its runs only see every
k-th frame (their tracker is told the lower frame rate, the counter keeps video time). The
decisions - degradations, event matching, the breaking rule - live in ``logic.py``.
"""

from __future__ import annotations

import copy
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import supervision as sv
from benchmark import draw_curves, panel_from_summary
from logic import (
    DEGRADATIONS,
    RunStats,
    SensorModel,
    breaking_point,
    check_level,
    compare_events,
    degrade,
    format_level,
    format_truth,
    frame_noise,
    get_degradation,
    is_broken,
    keeps_frame,
    parse_level,
    tolerance,
    truth_error,
    verdict,
)
from pydantic import Field, field_validator, model_validator

from core.annotate import BLACK, FONT, WHITE
from core.config import LineConfig, ProjectConfig, StrictModel
from core.counting import LineCounter
from core.models import Segmenter, build_segmenter
from core.runner import write_table
from core.tracking import Tracker
from core.video import VideoInfo

GOOD, NEAR, BAD = (90, 200, 90), (40, 190, 250), (80, 80, 235)  # BGR: same, within tol, broken
EVENT_COLUMNS = ["level", "value", "seed", "change", "tracker_id", "frame_index", "at_s",
                 "direction"]


class TruthConfig(StrictModel):
    """The count made by eye, as a range, and where it comes from."""

    count: tuple[int, int]
    """Low and high end of the count by eye (equal when it is exact)."""
    directions: dict[str, tuple[int, int]] | None = None
    source: str = ""


class SensorConfig(StrictModel):
    """The sensor the low-light degradation assumes (``logic.SensorModel``)."""

    electrons_at_white: float = Field(6000.0, gt=0)
    read_noise: float = Field(3.0, ge=0)


def _deep_merge(base: dict, top: dict) -> dict:
    merged = copy.deepcopy(base)
    for key, value in top.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _count_rule(data: dict) -> str:
    """Where the counting happens (the line's ends), comparable across a merge."""
    line = data.get("line")
    if isinstance(line, dict):
        line = tuple(repr(line.get(key)) for key in ("start", "end", "units"))
    return repr(line)


def truth_dropped(clip: dict, merged: dict, top: dict) -> str | None:
    """Why the clip's count by eye does not apply to this run, or ``None`` when it does: another
    video, only part of the clip, or another line than the clip's (copied from
    tracker-comparison)."""
    if "source" in top:
        return "another video (--source)"
    if top.get("max_frames") is not None:
        return "only part of the clip is processed (--max-frames)"
    if _count_rule(clip) != _count_rule(merged):
        return "the counting line differs from the clip's"
    return None


class StressTestConfig(ProjectConfig):
    """``config.yaml`` schema.

    ``clips`` holds one entry per sample video (source, model, tracker, line, truth); ``clip``
    picks the one to run and its entry is merged under the top-level keys (the pattern of
    ``projects/tracker-comparison``). The clip's count by eye is dropped (``truth_note`` says
    why) for another ``source``, with ``max_frames``, or with another line.
    """

    clip: str | None = None
    clips: dict[str, dict[str, Any]] = Field(default_factory=dict)
    truth_note: str | None = None
    """Why the clip's count by eye was dropped (set by the clip merge)."""
    from_project: str | None = None
    """The project whose sample, settings and count by eye this clip uses (for the credit)."""
    degradation: str = "resolution"
    levels: dict[str, list[float]] = Field(default_factory=dict)
    """Levels to run per degradation, mild to severe; a degradation not listed runs its
    default levels (``logic.DEGRADATIONS``)."""
    seeds: list[int] = Field(default_factory=lambda: [0], min_length=1)
    """Seeds for the random degradations (noise, low light); one run per seed and level."""
    sensor: SensorConfig = Field(default_factory=SensorConfig)
    line: LineConfig
    truth: TruthConfig | None = None
    max_box_area: float | None = Field(None, gt=0.0, le=1.0)
    """Drop detections larger than this fraction of the frame (conveyor: the belt)."""
    event_tolerance_seconds: float = Field(1.0, gt=0)
    """A degraded run's crossing this close in time to a clean one (same direction) is the
    same event."""
    short_track_seconds: float = Field(0.5, ge=0)
    tile_scale: float = Field(0.5, gt=0.05, le=1.0)
    columns: int = Field(3, ge=1)

    @model_validator(mode="before")
    @classmethod
    def _apply_clip(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        name = data.get("clip")
        clips = data.get("clips") or {}
        if name is None:
            return data
        if name not in clips:
            raise ValueError(f"unknown clip {name!r}; choose from {sorted(clips)}")
        merged = _deep_merge(clips[name], dict(data))
        reason = truth_dropped(clips[name], merged, data)
        if reason and "truth" not in data and merged.get("truth") is not None:
            merged["truth"] = None  # the clip's count by eye does not apply to this run
            merged["truth_note"] = f"count by eye of {name} not compared: {reason}"
        return merged

    @field_validator("levels", mode="before")
    @classmethod
    def _parse_levels(cls, value: Any) -> Any:
        if not isinstance(value, dict):
            return value
        return {name: None if items is None else [parse_level(item) for item in items]
                for name, items in value.items()}

    @model_validator(mode="after")
    def _check(self) -> StressTestConfig:
        for name in self.levels:
            get_degradation(name)
        get_degradation(self.degradation)
        for level in self.level_values:
            check_level(self.degradation, level)
        return self

    @property
    def level_values(self) -> list[float]:
        chosen = self.levels.get(self.degradation)
        return list(chosen) if chosen else list(DEGRADATIONS[self.degradation].levels)

    @property
    def sensor_model(self) -> SensorModel:
        return SensorModel(self.sensor.electrons_at_white, self.sensor.read_noise)


def drop_oversized(detections: sv.Detections, resolution_wh: tuple[int, int],
                   max_fraction: float | None) -> sv.Detections:
    """Remove detections whose box covers more than ``max_fraction`` of the frame (copied from
    ``projects/conveyor-counting``)."""
    if max_fraction is None or len(detections) == 0:
        return detections
    width, height = resolution_wh
    return detections[detections.box_area <= max_fraction * width * height]


class LevelRun:
    """One version of the video: the clean reference or one level (and seed) of the
    degradation, with its own tracker, line counter and measures."""

    def __init__(self, degradation: str, value: float, seed: int, *, fps: float,
                 config: StressTestConfig, line: tuple[tuple[int, int], tuple[int, int]]
                 ) -> None:
        spec = get_degradation(degradation)
        self.degradation = degradation
        self.value = value
        self.seed = seed
        self.clean = value == spec.clean
        self.step = int(value) if spec.frame_step else 1
        self.label = "clean" if self.clean else format_level(degradation, value)
        # The tracker gets the rate it really receives (its lost-track buffer is in frames at
        # 30 fps, scaled by it); the counter's min_frames is kept in video time.
        self.tracker_fps = fps / self.step
        self.tracker = Tracker(self.tracker_fps, config.tracker)
        self.counter = LineCounter(line[0], line[1], anchor=config.line.anchor,
                                   min_frames=max(1, round(config.line.min_frames / self.step)))
        self.stats = RunStats()
        self.latest = sv.Detections.empty()
        self.picture: np.ndarray | None = None
        self.degrade_ms: list[float] = []
        self.model_ms: list[float] = []

    @property
    def events(self) -> list[dict]:
        return [{"tracker_id": e.tracker_id, "frame_index": e.frame_index,
                 "direction": e.direction} for e in self.counter.events]

    @property
    def seconds(self) -> float:
        return (sum(self.degrade_ms) + sum(self.model_ms)) / 1000

    @property
    def ms_per_frame(self) -> float | None:
        """Mean time of one timed pass (degradation + model + tracker), per frame it saw."""
        if not self.model_ms:
            return None
        return (sum(self.degrade_ms) + sum(self.model_ms)) / len(self.model_ms)


class StressTestPipeline:
    """Implements ``core.runner.FramePipeline`` (with the optional ``finish`` hook)."""

    def __init__(self, config: StressTestConfig, segmenter: Segmenter | None = None) -> None:
        self.config = config
        self.segmenter = segmenter or build_segmenter(config.model)
        self.class_names = self.segmenter.class_names
        self.spec = get_degradation(config.degradation)

    # -- FramePipeline -------------------------------------------------------------------

    def start(self, info: VideoInfo) -> None:
        self.info = info
        self.frames = 0
        width, height = info.resolution_wh
        self.line = self.config.line.to_pixels(width, height)
        name = self.spec.name
        seeds = self.config.seeds if self.spec.stochastic else [self.config.seeds[0]]
        self.seeds = seeds
        self.level_values = self.config.level_values
        if name == "resolution":  # a height the source does not go below is the clean picture
            skipped = [value for value in self.level_values if value >= height]
            self.level_values = [value for value in self.level_values if value < height]
            if skipped:
                print("note    resolution levels "
                      + ", ".join(f"{value:g}" for value in skipped)
                      + f" skipped: not below the source's {height} lines (the clean picture)")
        self.clean = LevelRun(name, self.spec.clean, seeds[0], fps=info.fps,
                              config=self.config, line=self.line)
        self.runs = [self.clean] + [
            LevelRun(name, value, seed, fps=info.fps, config=self.config, line=self.line)
            for value in self.level_values for seed in seeds]
        # Per frame: drawing the random field of every seed (shared by the levels, so timed
        # apart from them).
        self.noise_ms: list[float] = []
        self.grid_runs = [run for run in self.runs if run.clean or run.seed == seeds[0]]
        self.columns = min(self.config.columns, len(self.grid_runs))
        self.rows = -(-len(self.grid_runs) // self.columns)
        scale = self.config.tile_scale
        self.tile_wh = (round(width * scale) // 2 * 2, round(height * scale) // 2 * 2)
        self.scale = (self.tile_wh[0] / width, self.tile_wh[1] / height)
        self.timeline: list[dict] = []
        self._results_cache: tuple[int, dict] | None = None

    def process(self, frame: np.ndarray, index: int) -> np.ndarray:
        normals: dict[int, np.ndarray] = {}  # one noise pattern per seed, shared by the levels
        if self.spec.stochastic and len(self.runs) > 1:
            started = time.perf_counter()
            normals = {seed: frame_noise(frame.shape, seed, index) for seed in self.seeds}
            if index > 0:  # timed apart: no level's degrade_ms carries the shared draw
                self.noise_ms.append((time.perf_counter() - started) * 1000)
        for run in self.runs:
            if not keeps_frame(index, run.step):
                continue  # a lower frame rate: this camera delivered no picture here
            started = time.perf_counter()
            normal = None if run.clean else normals.get(run.seed)
            picture = degrade(frame, run.degradation, run.value, seed=run.seed,
                              frame_index=index, sensor=self.config.sensor_model,
                              normal=normal)
            degraded = time.perf_counter()
            detections = drop_oversized(self.segmenter.predict(picture),
                                        self.info.resolution_wh, self.config.max_box_area)
            # Only boxes, scores and classes are used: no masks through N trackers.
            detections = sv.Detections(xyxy=detections.xyxy, confidence=detections.confidence,
                                       class_id=detections.class_id)
            run.latest = run.tracker.update(detections)
            run.counter.update(run.latest, frame_index=index)
            run.stats.add(detections, run.latest, index / self.info.fps)
            if index > 0:  # the first frame carries the model's warm-up: not timed
                run.degrade_ms.append((degraded - started) * 1000)
                run.model_ms.append((time.perf_counter() - degraded) * 1000)
            if run in self.grid_runs:
                run.picture = cv2.resize(picture, self.tile_wh, interpolation=cv2.INTER_AREA)
        self.frames = index + 1
        if index % max(1, round(self.info.fps)) == 0:
            self.timeline.append({"time_s": round(index / self.info.fps, 2),
                                  **{run.label: run.counter.total for run in self.grid_runs}})
        return self._draw_grid()

    # -- drawing -------------------------------------------------------------------------

    def _draw_grid(self) -> np.ndarray:
        tile_w, tile_h = self.tile_wh
        canvas = np.zeros((tile_h * self.rows, tile_w * self.columns, 3), dtype=np.uint8)
        for position, run in enumerate(self.grid_runs):
            row, column = divmod(position, self.columns)
            tile = run.picture.copy() if run.picture is not None else \
                np.zeros((tile_h, tile_w, 3), np.uint8)
            self._draw_tile(tile, run)
            canvas[row * tile_h:(row + 1) * tile_h, column * tile_w:(column + 1) * tile_w] = tile
        if len(self.grid_runs) < self.rows * self.columns:  # a free cell: the scoreboard
            row, column = divmod(len(self.grid_runs), self.columns)
            self._draw_scoreboard(
                canvas[row * tile_h:(row + 1) * tile_h, column * tile_w:(column + 1) * tile_w])
        return canvas

    def _colour(self, run: LevelRun) -> tuple[int, int, int]:
        """White for the clean run; green when equal to it, amber within tolerance, red off."""
        total, clean = run.counter.total, self.clean.counter.total
        if run.clean:
            return WHITE
        return GOOD if total == clean else BAD if is_broken(total, clean) else NEAR

    def _draw_scoreboard(self, cell: np.ndarray) -> None:
        """The running count of every level against the clean run, and the rule."""
        clean = self.clean.counter.total
        scale = cell.shape[0] / 360
        size = 0.55 * scale
        step = round(28 * scale)
        y = round(30 * scale)
        cv2.putText(cell, f"{self.spec.name}: running count", (14, y), FONT, size * 1.1, WHITE,
                    2, cv2.LINE_AA)
        for run in self.grid_runs:
            y += step
            total = run.counter.total
            colour = self._colour(run)
            cv2.putText(cell, run.label, (14, y), FONT, size, colour, 1, cv2.LINE_AA)
            text = f"{total}" if run.clean else f"{total}  ({total - clean:+d})"
            cv2.putText(cell, text, (round(cell.shape[1] * 0.62), y), FONT, size, colour, 1,
                        cv2.LINE_AA)
        notes = [f"broken: off the clean count by more than {tolerance(clean):.3g}",
                 "(one event or 10 %, whichever is larger)"]
        for index, note in enumerate(notes):
            cv2.putText(cell, note, (14, cell.shape[0] - round((34 - 20 * index) * scale)),
                        FONT, size * 0.8, (190, 190, 190), 1, cv2.LINE_AA)

    def _draw_tile(self, tile: np.ndarray, run: LevelRun) -> None:
        sx, sy = self.scale
        (x1, y1), (x2, y2) = self.line
        start, end = (round(x1 * sx), round(y1 * sy)), (round(x2 * sx), round(y2 * sy))
        cv2.line(tile, start, end, BLACK, 4, cv2.LINE_AA)
        cv2.line(tile, start, end, (0, 220, 255), 2, cv2.LINE_AA)
        counted = {event.tracker_id for event in run.counter.events}
        palette = sv.ColorPalette.DEFAULT
        tracked = run.latest
        for box, tracker_id in zip(tracked.xyxy, tracked.tracker_id if len(tracked) else [],
                                   strict=False):
            bx1, by1, bx2, by2 = (round(box[0] * sx), round(box[1] * sy),
                                  round(box[2] * sx), round(box[3] * sy))
            colour = palette.by_idx(int(tracker_id)).as_bgr()
            cv2.rectangle(tile, (bx1, by1), (bx2, by2), colour,
                          3 if tracker_id in counted else 1, cv2.LINE_AA)
            label = f"{int(tracker_id)}"
            (w, h), _ = cv2.getTextSize(label, FONT, 0.4, 1)
            cv2.rectangle(tile, (bx1, by1 - h - 4), (bx1 + w + 4, by1), colour, -1)
            cv2.putText(tile, label, (bx1 + 2, by1 - 3), FONT, 0.4, BLACK, 1, cv2.LINE_AA)
        self._draw_header(tile, run)

    def _draw_header(self, tile: np.ndarray, run: LevelRun) -> None:
        total = run.counter.total
        clean = self.clean.counter.total
        colour = WHITE if run.clean else GOOD if total == clean else \
            BAD if is_broken(total, clean) else NEAR
        bar_h = 46
        region = tile[:bar_h]
        cv2.addWeighted(np.zeros_like(region), 0.65, region, 0.35, 0, dst=region)
        cv2.putText(tile, run.label, (8, 19), FONT, 0.55, WHITE, 2, cv2.LINE_AA)
        text = f"counted {total}"
        if not run.clean:
            text += f"  (clean {clean})"
        elif self.config.truth is not None:
            text += f"  (by eye {format_truth(self.config.truth.count)})"
        cv2.putText(tile, text, (8, 39), FONT, 0.5, colour, 1, cv2.LINE_AA)
        right = f"ids {len(run.stats.tracks)}"
        (w, _), _ = cv2.getTextSize(right, FONT, 0.5, 1)
        cv2.putText(tile, right, (tile.shape[1] - w - 8, 19), FONT, 0.5, WHITE, 1, cv2.LINE_AA)

    # -- results -------------------------------------------------------------------------

    def _level_result(self, run: LevelRun) -> dict:
        fps = self.info.fps
        truth = self.config.truth
        clean = self.clean
        tolerance_frames = max(1, round(self.config.event_tolerance_seconds * fps))
        changes = compare_events(clean.events, run.events, tolerance_frames, fps)
        confidence = run.stats.mean_confidence
        return {
            "label": run.label,
            "value": run.value,
            "seed": run.seed,
            "clean": run.clean,
            "count": run.counter.total,
            "in": run.counter.in_count,
            "out": run.counter.out_count,
            "vs_clean": run.counter.total - clean.counter.total,
            "broken": is_broken(run.counter.total, clean.counter.total),
            "matched": changes["matched"],
            "lost": changes["lost"],
            "appeared": changes["appeared"],
            "error_vs_eye": truth_error(run.counter.total, truth.count) if truth else None,
            "frames_seen": run.stats.frames,
            "detections_per_frame": round(run.stats.detections_per_frame, 2),
            "mean_confidence": None if confidence is None else round(confidence, 3),
            "ids": len(run.stats.tracks),
            "short_ids": run.stats.short_ids(self.config.short_track_seconds),
            "seconds": round(run.seconds, 2),
            "ms_per_frame": None if run.ms_per_frame is None else round(run.ms_per_frame, 2),
            # Per frame the run saw: a lower frame rate does fewer passes, not cheaper ones.
            "time_vs_clean": round(run.ms_per_frame / clean.ms_per_frame, 2)
            if run.ms_per_frame and clean.ms_per_frame else None,
            "degrade_ms": round(float(np.mean(run.degrade_ms)), 2) if run.degrade_ms else 0.0,
            "model_ms": round(float(np.mean(run.model_ms)), 2) if run.model_ms else 0.0,
            "events": run.events,
        }

    def results(self) -> dict:
        """Every run's measures and, per seed, the breaking point of the curve."""
        if self._results_cache is not None and self._results_cache[0] == self.frames:
            return self._results_cache[1]
        levels = [self._level_result(run) for run in self.runs]
        clean_count = self.clean.counter.total
        breaking = {}
        for seed in sorted({row["seed"] for row in levels if not row["clean"]}):
            curve = [row for row in levels if not row["clean"] and row["seed"] == seed]
            point = breaking_point([row["value"] for row in curve],
                                   [row["count"] for row in curve], clean_count)
            breaking[seed] = {
                "level": point.level,
                "label": None if point.level is None else format_level(self.spec.name,
                                                                       point.level),
                "last_good": point.last_good,
                "recovered": list(point.recovered),
                "monotone": point.monotone,
                "verdict": verdict(point, self.spec.name),
            }
        result = {"levels": levels, "breaking": breaking, "clean_count": clean_count}
        self._results_cache = (self.frames, result)
        return result

    def table(self) -> list[dict]:
        """One row per level (and seed): the short table printed in the terminal."""
        truth = self.config.truth
        several = len(self.config.seeds) > 1 and self.spec.stochastic
        rows = []
        for row in self.results()["levels"]:
            rows.append({
                "level": row["label"],
                **({"seed": "" if row["clean"] else row["seed"]} if several else {}),
                "count": row["count"],
                "in": row["in"],
                "out": row["out"],
                "vs_clean": "" if row["clean"] else f"{row['vs_clean']:+d}",
                "lost": "" if row["clean"] else len(row["lost"]),
                "new": "" if row["clean"] else len(row["appeared"]),
                "by_eye": format_truth(truth.count) if truth else "-",
                "det_per_frame": row["detections_per_frame"],
                "conf": "" if row["mean_confidence"] is None else row["mean_confidence"],
                "ids": row["ids"],
                "short_ids": row["short_ids"],
                "time_x": row["time_vs_clean"] if row["time_vs_clean"] is not None else "",
                "broken": "" if row["clean"] else ("BROKEN" if row["broken"] else "ok"),
            })
        return rows

    def summary(self) -> dict:
        config = self.config
        truth = config.truth
        results = self.results()
        spec = self.spec
        return {
            "clip": config.clip,
            "from_project": config.from_project,
            "model": {
                "backend": config.model.backend,
                "weights": config.model.weights,
                "confidence": config.model.confidence,
                "imgsz": config.model.imgsz,
                "classes": list(self.class_names.values()),
                "device": self.segmenter.device,
            },
            "tracker": config.tracker.model_dump(),
            "line": {"start": list(self.line[0]), "end": list(self.line[1]),
                     "anchor": config.line.anchor, "min_frames": config.line.min_frames},
            "max_box_area": config.max_box_area,
            "truth": None if truth is None else truth.model_dump(),
            "truth_note": config.truth_note,
            "degradation": {
                "name": spec.name, "parameter": spec.parameter, "unit": spec.unit,
                "clean": spec.clean, "description": spec.description,
                "levels": self.level_values,
                "seeds": config.seeds if spec.stochastic else config.seeds[:1],
                **({"sensor": config.sensor.model_dump()} if spec.name == "lowlight" else {}),
                **({"noise_ms": round(float(np.mean(self.noise_ms)), 2) if self.noise_ms
                    else 0.0} if spec.stochastic else {}),
            },
            "rule": {
                "text": "a level breaks the count when it differs from the clean run by more "
                        "than max(1, 10 % of the clean count) events; the breaking level is "
                        "the first such level",
                "tolerance": tolerance(results["clean_count"]),
                "event_tolerance_seconds": config.event_tolerance_seconds,
            },
            "clean_count": results["clean_count"],
            "breaking": {str(seed): value for seed, value in results["breaking"].items()},
            "levels": results["levels"],
        }

    def verdicts(self) -> list[str]:
        """One line per seed for the terminal."""
        breaking = self.results()["breaking"]
        prefix = len(breaking) > 1
        return [(f"seed {seed}: " if prefix else "") + value["verdict"]
                for seed, value in breaking.items()]

    def chart(self) -> np.ndarray:
        """One panel: count against level, clean and by-eye reference, breaking level."""
        return draw_curves([self.panel()], columns=1, panel_w=560, panel_h=300)

    def panel(self) -> dict:
        """The data of this run's chart panel (the benchmark chart uses the same)."""
        return panel_from_summary(self.summary())

    def event_rows(self) -> list[dict]:
        rows = []
        for row in self.results()["levels"]:
            for change, items in (("lost", row["lost"]), ("appeared", row["appeared"])):
                for item in items:
                    rows.append({"level": row["label"], "value": row["value"],
                                 "seed": row["seed"], "change": change,
                                 "tracker_id": item["tracker_id"],
                                 "frame_index": item["frame_index"], "at_s": item["time_s"],
                                 "direction": item["direction"]})
        return rows

    def finish(self, output_dir: Path, stem: str) -> dict[str, Path]:
        """``<stem>_events.csv`` (crossings lost / added per level), ``<stem>_counts.csv``
        (running count per second and level) and ``<stem>_chart.png``."""
        files = {}
        path = output_dir / f"{stem}_events.csv"
        rows = self.event_rows()
        if rows:
            write_table(path, rows)
        else:
            path.write_text(",".join(EVENT_COLUMNS) + "\n", encoding="utf-8")
        files["events"] = path
        if self.timeline:
            files["counts"] = write_table(output_dir / f"{stem}_counts.csv", self.timeline)
        chart_path = output_dir / f"{stem}_chart.png"
        cv2.imwrite(str(chart_path), self.chart())
        files["chart"] = chart_path
        return files

