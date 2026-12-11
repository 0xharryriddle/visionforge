"""PPE compliance: segment people -> track them (reset at every scene cut) -> a few times a
second per person, ask an open-vocabulary model what is on the head and measure the share of
high-visibility colour on the torso -> debounce per person -> compliance share over time and a
violation log with a snapshot of each.

The decisions are in ``logic.py``; this file wires the models, the tracker and the drawing.
"""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np
import supervision as sv
from logic import (
    COMPLIANT,
    HARD_HAT,
    ITEM_LABELS,
    ITEMS,
    NO,
    PENDING,
    TOO_SMALL,
    UNKNOWN,
    VEST,
    VIOLATION,
    ComplianceMonitor,
    CutRules,
    DebounceRules,
    HatRules,
    Item,
    Person,
    SceneCutDetector,
    Timeline,
    VestRules,
    box_coverage,
    hivis_share,
    missing_text,
    person_label,
    pick_head_item,
    read_hat,
    read_vest,
)
from pydantic import Field, field_validator, model_validator

from core.annotate import (
    FONT,
    WHITE,
    PanelAnchor,
    draw_panel,
    draw_tag,
    text_scale,
)
from core.config import ModelConfig, ProjectConfig, StrictModel
from core.models import Segmenter, build_segmenter
from core.runner import write_table
from core.tracking import Tracker
from core.video import VideoInfo

STATUS_BGR = {
    COMPLIANT: (80, 200, 80),
    VIOLATION: (60, 60, 235),
    PENDING: (0, 200, 255),
    TOO_SMALL: (150, 150, 150),
}
VIOLATION_COLUMNS = ("violation", "person", "shot", "start_s", "end_s", "duration_s", "missing",
                     "confirmed_s", "ended_by", "snapshot_s", "snapshot")

BODY_NAMES = ["safety vest", "vest", "jacket", "business suit", "shirt", "coverall", "overall",
              "coat"]
"""Prompted with the head names so that body parts of the crop get a body name, not a
head name."""


# --------------------------------------------------------------------------- config


def _pair(value: list[float] | tuple[float, float]) -> tuple[float, float]:
    if len(value) != 2 or value[0] >= value[1]:
        raise ValueError(f"expected [low, high] with low < high, got {value}")
    return float(value[0]), float(value[1])


class HatConfig(StrictModel):
    hat_names: list[str] = Field(default_factory=lambda: ["safety helmet", "helmet"])
    head_names: list[str] = Field(default_factory=lambda: ["safety helmet", "helmet",
                                                           "baseball hat", "cap", "hair"])
    head_band: tuple[float, float] = (-0.1, 0.3)
    min_coverage: float = Field(0.1, ge=0.0, le=1.0)
    min_confidence: float = Field(0.1, ge=0.0, le=1.0)
    crop_padding: tuple[float, float, float] = (0.12, 0.08, 0.03)
    """Person box widened by these fractions of its size (sides, top, bottom) for the crop."""

    @field_validator("head_band")
    @classmethod
    def _band(cls, value: tuple[float, float]) -> tuple[float, float]:
        return _pair(value)

    def rules(self) -> HatRules:
        return HatRules(tuple(self.hat_names), tuple(self.head_names), self.head_band,
                        self.min_coverage, self.min_confidence)


class VestConfig(StrictModel):
    yellow_hue: tuple[int, int] = (24, 45)
    yellow_min_s: int = Field(60, ge=0, le=255)
    yellow_min_v: int = Field(140, ge=0, le=255)
    orange_hue: tuple[int, int] = (172, 18)
    orange_min_s: int = Field(120, ge=0, le=255)
    orange_min_v: int = Field(120, ge=0, le=255)
    torso_band: tuple[float, float] = (0.15, 0.55)
    min_share: float = Field(0.05, ge=0.0, le=1.0)
    min_pixels: int = Field(100, ge=1)

    @field_validator("torso_band")
    @classmethod
    def _band(cls, value: tuple[float, float]) -> tuple[float, float]:
        return _pair(value)

    def rules(self) -> VestRules:
        return VestRules(**self.model_dump())


class DebounceConfig(StrictModel):
    window_s: float = Field(1.5, gt=0.0)
    min_votes: int = Field(3, ge=1)
    agree: float = Field(0.6, gt=0.5, le=1.0)
    check_every_s: float = Field(0.4, ge=0.0)
    lost_s: float = Field(2.0, ge=0.0)

    def rules(self) -> DebounceRules:
        return DebounceRules(**self.model_dump())


class SceneCutConfig(StrictModel):
    enabled: bool = True
    threshold: float = Field(0.3, gt=0.0, le=1.0)
    min_gap_s: float = Field(1.0, ge=0.0)

    def rules(self) -> CutRules:
        return CutRules(self.threshold, self.min_gap_s)


def default_ppe_model() -> ModelConfig:
    return ModelConfig(backend="yoloe-seg", weights="yoloe-26n-seg-pf.pt", confidence=0.05,
                       duplicate_iou=None, classes=["safety helmet", "helmet", "baseball hat",
                                                    "cap", "hair", *BODY_NAMES])


class PPEConfig(ProjectConfig):
    """``config.yaml`` schema."""

    require: list[str] = Field(default_factory=lambda: list(ITEMS))
    ppe_model: ModelConfig = Field(default_factory=default_ppe_model)
    min_person_height: float = Field(0.2, ge=0.0, le=1.0)
    """People whose box is shorter than this share of the frame height are not judged."""
    hat: HatConfig = Field(default_factory=HatConfig)
    vest: VestConfig = Field(default_factory=VestConfig)
    debounce: DebounceConfig = Field(default_factory=DebounceConfig)
    scene_cut: SceneCutConfig = Field(default_factory=SceneCutConfig)
    timeline_bin_s: float = Field(1.0, gt=0.0)
    snapshot_height: int = Field(320, ge=32)
    """Snapshots are resized to at most this height (pixels)."""
    panel: PanelAnchor = "bottom-right"

    @field_validator("require")
    @classmethod
    def _require(cls, value: list[str]) -> list[str]:
        names = [v.strip().lower().replace(" ", "_").replace("-", "_") for v in value]
        names = ["hard_hat" if n in ("hat", "helmet", "hardhat") else n for n in names]
        unknown = sorted(set(names) - set(ITEMS))
        if unknown or not names:
            raise ValueError(f"require: choose from {list(ITEMS)}, got {value}")
        return [item for item in ITEMS if item in names]

    @model_validator(mode="after")
    def _names(self) -> PPEConfig:
        prompts = {c.lower() for c in self.ppe_model.classes}
        missing = [n for n in self.hat.head_names if n.lower() not in prompts]
        if missing:
            raise ValueError(f"hat.head_names {missing} must also be in ppe_model.classes")
        heads = {n.lower() for n in self.hat.head_names}
        if any(n.lower() not in heads for n in self.hat.hat_names):
            raise ValueError("every name in hat.hat_names must also be in hat.head_names")
        return self


# --------------------------------------------------------------------------- pipeline


def crop_box(box: np.ndarray, padding: tuple[float, float, float], width: int,
             height: int) -> tuple[int, int, int, int]:
    """The person box widened by ``padding`` (sides, top, bottom fractions), inside the frame."""
    x0, y0, x1, y1 = (float(v) for v in box)
    w, h = x1 - x0, y1 - y0
    side, top, bottom = padding
    return (int(max(0, x0 - side * w)), int(max(0, y0 - top * h)),
            int(min(width, np.ceil(x1 + side * w))), int(min(height, np.ceil(y1 + bottom * h))))


class PPECompliancePipeline:
    """Implements ``core.runner.FramePipeline``."""

    def __init__(self, config: PPEConfig, segmenter: Segmenter | None = None,
                 ppe_segmenter: Segmenter | None = None) -> None:
        self.config = config
        self.segmenter = segmenter or build_segmenter(config.model)
        needs_hat = HARD_HAT in config.require
        self.ppe_segmenter = ppe_segmenter or (build_segmenter(config.ppe_model)
                                               if needs_hat else None)
        self.hat_rules = config.hat.rules()
        self.vest_rules = config.vest.rules()
        if self.ppe_segmenter is not None:
            self.prompt_names = dict(self.ppe_segmenter.class_names)

    # ------------------------------------------------------------------ setup

    def start(self, info: VideoInfo) -> None:
        self.info = info
        self.fps = info.fps
        self.tracker = Tracker(info.fps, self.config.tracker)
        self.monitor = ComplianceMonitor(self.config.require, self.config.debounce.rules())
        self.cuts = SceneCutDetector(self.config.scene_cut.rules())
        self.cut_times: list[float] = []
        self.timeline = Timeline(self.config.timeline_bin_s)
        self.readings: list[dict] = []
        self.previous_index: int | None = None
        self.last_t = 0.0
        self.checks = 0

    # ------------------------------------------------------------------ per frame

    def process(self, frame: np.ndarray, index: int) -> np.ndarray:
        t = index / self.fps
        dt = (1 if self.previous_index is None else index - self.previous_index) / self.fps
        self.previous_index, self.last_t = index, t
        if self.config.scene_cut.enabled and self.cuts.update(frame, t):
            self.tracker.reset()
            self.monitor.new_shot(t)
            self.cut_times.append(round(t, 3))

        tracked = self.tracker.update(self.segmenter.predict(frame))
        self.monitor.expire(t)
        height, width = frame.shape[:2]
        masks = tracked.mask if tracked.mask is not None and len(tracked) else \
            np.zeros((len(tracked), height, width), bool)
        people: list[Person] = []
        for row in range(len(tracked)):
            tracker_id = int(tracked.tracker_id[row])
            box = tracked.xyxy[row]
            small = (box[3] - box[1]) < self.config.min_person_height * height
            if not small and self.monitor.due(tracker_id, t):
                self._check(frame, t, tracker_id, row, tracked, masks)
            people.append(self.monitor.seen(tracker_id, t, dt, small=small))
        self.timeline.add(t, [p.status(self.monitor.required) for p in people], dt)
        return self._draw(frame, tracked, masks, people, t)

    def _check(self, frame: np.ndarray, t: float, tracker_id: int, row: int,
               tracked: sv.Detections, masks: np.ndarray) -> None:
        """Measure one person now: what is on the head, how much hi-vis is on the torso."""
        height, width = frame.shape[:2]
        box = tuple(float(v) for v in tracked.xyxy[row])
        x0, y0, x1, y1 = crop_box(tracked.xyxy[row], self.config.hat.crop_padding, width, height)
        crop = frame[y0:y1, x0:x1]
        readings = {HARD_HAT: UNKNOWN, VEST: UNKNOWN}
        detail = {"head_item": "", "head_confidence": "", "hivis_share": ""}
        if HARD_HAT in self.monitor.required and self.ppe_segmenter is not None:
            item = self._head_item(crop, (x0, y0), box, row, masks)
            readings[HARD_HAT], confidence = read_hat(item, self.hat_rules)
            if item is not None:
                detail.update(head_item=item.name, head_confidence=round(confidence, 3))
        if VEST in self.monitor.required:
            share = hivis_share(frame, masks[row], box, self.vest_rules)
            readings[VEST], _ = read_vest(share, self.vest_rules)
            detail["hivis_share"] = "" if share is None else round(share, 4)
        person = self.monitor.observe(tracker_id, t, readings, box=box,
                                      crop=self._snapshot_crop(crop, masks[row][y0:y1, x0:x1])
                                      if NO in readings.values() else None)
        self.checks += 1
        self.readings.append({
            "t_s": round(t, 3), "person": person.person_id, "shot": person.shot,
            "x0": round(box[0]), "y0": round(box[1]), "x1": round(box[2]), "y1": round(box[3]),
            "hat_reading": readings[HARD_HAT], **detail, "vest_reading": readings[VEST],
            "hat_state": person.items[HARD_HAT].state, "vest_state": person.items[VEST].state,
        })

    def _head_item(self, crop: np.ndarray, offset: tuple[int, int], box: tuple, row: int,
                   masks: np.ndarray) -> Item | None:
        if crop.size == 0:
            return None
        found = self.ppe_segmenter.predict(np.ascontiguousarray(crop))
        if len(found) == 0:
            return None
        dx, dy = offset
        items, own, other = [], [], []
        for j in range(len(found)):
            x0, y0, x1, y1 = (float(v) for v in found.xyxy[j])
            item_box = (x0 + dx, y0 + dy, x1 + dx, y1 + dy)
            name = self.prompt_names.get(int(found.class_id[j]), str(found.class_id[j]))
            items.append(Item(name, float(found.confidence[j]), item_box))
            covers = [box_coverage(masks[q], item_box) for q in range(len(masks))]
            own.append(covers[row])
            other.append(max((c for q, c in enumerate(covers) if q != row), default=0.0))
        return pick_head_item(items, box, own, other, self.hat_rules)

    def _snapshot_crop(self, crop: np.ndarray, mask: np.ndarray) -> np.ndarray | None:
        """The person's crop with everything outside their mask dimmed, so a snapshot shows
        whom it is about when others stand close; at most ``snapshot_height`` tall."""
        if crop.size == 0:
            return None
        crop = crop.copy()
        crop[~mask] = (crop[~mask] * 0.35).astype(np.uint8)
        limit = self.config.snapshot_height
        if crop.shape[0] > limit:
            scale = limit / crop.shape[0]
            size = (max(1, round(crop.shape[1] * scale)), limit)
            return cv2.resize(crop, size, interpolation=cv2.INTER_AREA)
        return crop

    # ------------------------------------------------------------------ drawing

    def _draw(self, frame: np.ndarray, tracked: sv.Detections, masks: np.ndarray,
              people: list[Person], t: float) -> np.ndarray:
        scene = frame.copy()
        required = self.monitor.required
        if people:
            overlay = scene.copy()
            for row, person in enumerate(people):
                overlay[masks[row]] = STATUS_BGR[person.status(required)]
            opacity = self.config.annotation.mask_opacity
            cv2.addWeighted(overlay, opacity, scene, 1 - opacity, 0, dst=scene)
        self._draw_panel(scene, people, t)
        scale = text_scale(scene) * 0.85
        for row, person in enumerate(people):  # tags last: never hidden under the panel
            if person.small:
                continue  # grey mask only: a tag on every far-away figure is clutter
            x0, y0, x1, _ = tracked.xyxy[row]
            colour = STATUS_BGR[person.status(required)]
            centre = (round((x0 + x1) / 2), max(14, round(y0) - 16))
            draw_tag(scene, person_label(person, required), centre, color=colour, scale=scale)
        return scene

    def _draw_panel(self, scene: np.ndarray, people: list[Person], t: float) -> None:
        required = self.monitor.required
        statuses = [p.status(required) for p in people]
        share = self.monitor.compliance_share()
        now = statuses.count(COMPLIANT) + statuses.count(VIOLATION)
        rows = [
            ["required", " + ".join(ITEM_LABELS[i] for i in required)],
            ["people in view", sum(s != TOO_SMALL for s in statuses)],
            ["compliant", statuses.count(COMPLIANT)],
            ["in violation", statuses.count(VIOLATION)],
            ["not decided yet", statuses.count(PENDING)],
            ["compliance now", f"{100 * statuses.count(COMPLIANT) / now:.0f} %" if now else "-"],
            ["compliance so far", "-" if share is None else f"{100 * share:.0f} %"],
            ["violations logged", len(self.monitor.violations)],
        ]
        if self.cut_times and t - self.cut_times[-1] < 1.5:
            rows.append(["scene cut: ids reset", ""])
        draw_panel(scene, rows, title=f"PPE check   t = {t:.1f} s", anchor=self.config.panel)

    # ------------------------------------------------------------------ results

    def _finished(self) -> None:
        """Close what is still open (idempotent: a closed violation stays closed)."""
        self.monitor.finish()

    def violation_rows(self) -> list[dict]:
        self._finished()
        rows = []
        for v in self.monitor.violations:
            rows.append({
                "violation": v.number, "person": v.person_id, "shot": v.shot,
                "start_s": round(v.start_s, 2), "end_s": round(v.end_s, 2),
                "duration_s": round(v.duration_s, 2), "missing": missing_text(v.missing),
                "confirmed_s": round(v.confirmed_s, 2), "ended_by": v.ended_by,
                "snapshot_s": "" if v.snapshot is None else round(v.snapshot.t, 2),
                "snapshot": "" if v.snapshot is None else self._snapshot_name(v.number,
                                                                              v.person_id),
            })
        return rows

    @staticmethod
    def _snapshot_name(number: int, person_id: int) -> str:
        return f"violation{number:02d}_person{person_id}.jpg"

    def person_rows(self) -> list[dict]:
        rows = []
        for p in self.monitor.people:
            judged = p.seconds[COMPLIANT] + p.seconds[VIOLATION] + p.seconds[PENDING]
            decided = p.seconds[COMPLIANT] + p.seconds[VIOLATION]
            if judged == 0 and p.readings == 0:
                continue  # only ever too small: not a judged person
            rows.append({
                "person": p.person_id, "shot": p.shot,
                "from_s": round(p.first_s, 2), "to_s": round(p.last_s, 2),
                "hard_hat": p.verdict(HARD_HAT) if HARD_HAT in self.monitor.required else "-",
                "vest": p.verdict(VEST) if VEST in self.monitor.required else "-",
                "compliant_pct": round(100 * p.seconds[COMPLIANT] / decided) if decided else "",
                "violations": len(p.violations),
            })
        return rows

    def table(self) -> list[dict]:
        """One row per judged person: verdict per item, compliant share, violations."""
        return self.person_rows()

    def summary(self) -> dict:
        violations = self.violation_rows()
        people = self.person_rows()
        share = self.monitor.compliance_share()
        shots = []
        for shot, start in enumerate(self.monitor.shot_starts, start=1):
            members = [p for p in self.monitor.people if p.shot == shot]
            shot_share = self.monitor.compliance_share(members)
            shots.append({"shot": shot, "start_s": round(start, 2),
                          "people": sum(1 for r in people if r["shot"] == shot),
                          "violations": sum(1 for v in violations if v["shot"] == shot),
                          "compliance_pct": None if shot_share is None
                          else round(100 * shot_share, 1)})
        seconds = {s: round(sum(p.seconds[s] for p in self.monitor.people), 2)
                   for s in (COMPLIANT, VIOLATION, PENDING, TOO_SMALL)}
        return {
            "model": {
                "people": {"backend": self.config.model.backend,
                           "weights": self.config.model.weights,
                           "confidence": self.config.model.confidence,
                           "imgsz": self.config.model.imgsz},
                "ppe": None if self.ppe_segmenter is None else {
                    "backend": self.config.ppe_model.backend,
                    "weights": self.config.ppe_model.weights,
                    "prompts": list(self.config.ppe_model.classes),
                    "confidence": self.config.ppe_model.confidence,
                    "imgsz": self.config.ppe_model.imgsz},
                "device": self.segmenter.device,
            },
            "required": list(self.monitor.required),
            "rules": {
                "min_person_height": self.config.min_person_height,
                "hat": {k: list(v) if isinstance(v, tuple) else v
                        for k, v in asdict(self.hat_rules).items()},
                "vest": {k: list(v) if isinstance(v, tuple) else v
                         for k, v in asdict(self.vest_rules).items()},
                "debounce": asdict(self.monitor.rules),
                "scene_cut": {**asdict(self.cuts.rules),
                              "enabled": self.config.scene_cut.enabled},
            },
            "scene_cuts_s": self.cut_times,
            "shots": shots,
            "people_judged": len(people),
            "violations_logged": len(violations),
            "compliance_pct": None if share is None else round(100 * share, 1),
            "person_seconds": seconds,
            "checks": self.checks,
            "violations": violations,
            "people": people,
            "note": ("Compliance share = compliant person-seconds / (compliant + in-violation) "
                     "person-seconds; people not yet decided or too small are left out. A "
                     "hard hat is read from what an open-vocabulary model names the head item; "
                     "a vest is high-visibility yellow/lime or orange on the torso, by colour. "
                     "Nobody is identified."),
        }

    def finish(self, output_dir: Path, stem: str) -> dict[str, Path]:
        """Violation table, snapshots and their contact sheet, the timeline, every reading."""
        output_dir = Path(output_dir)
        rows = self.violation_rows()
        files: dict[str, Path] = {}
        violations = output_dir / f"{stem}_violations.csv"
        if rows:
            write_table(violations, rows)
        else:
            violations.write_text(",".join(VIOLATION_COLUMNS) + "\n", encoding="utf-8")
        files["log"] = violations
        files["timeline"] = write_table(output_dir / f"{stem}_timeline.csv", self.timeline.rows())
        if self.readings:
            files["readings"] = write_table(output_dir / f"{stem}_readings.csv", self.readings)
        folder = output_dir / f"{stem}_snapshots"
        folder.mkdir(parents=True, exist_ok=True)
        for old in folder.glob("violation*.jpg"):
            old.unlink()
        tiles = []
        for violation, row in zip(self.monitor.violations, rows, strict=True):
            if violation.snapshot is None:
                continue
            cv2.imwrite(str(folder / row["snapshot"]), violation.snapshot.crop)
            tiles.append((violation.snapshot.crop,
                          [f"#{violation.number} person {violation.person_id}",
                           missing_text(violation.missing),
                           f"{row['start_s']:.1f}-{row['end_s']:.1f} s"]))
        sheet = output_dir / f"{stem}_violations.png"
        cv2.imwrite(str(sheet), contact_sheet(tiles, title=f"{len(rows)} violations"))
        files["sheet"] = sheet
        files["crops"] = folder
        return files


def contact_sheet(tiles: list[tuple[np.ndarray, list[str]]], *, title: str,
                  tile_height: int = 260, columns: int = 6) -> np.ndarray:
    """One tile per violation: the snapshot, then its caption lines, on a dark sheet."""
    scale, line = 0.5, 20
    caption_lines = max((len(lines) for _, lines in tiles), default=0)
    resized = []
    for crop, lines in tiles:
        factor = tile_height / crop.shape[0]
        width = max(1, round(crop.shape[1] * factor))
        resized.append((cv2.resize(crop, (width, tile_height), interpolation=cv2.INTER_AREA),
                        lines))
    tile_width = max([200, *(img.shape[1] for img, _ in resized)])
    cell_h = tile_height + caption_lines * line + 12
    rows = max(1, -(-len(resized) // columns))
    cols = max(1, min(columns, len(resized)))
    header = 40
    sheet = np.full((header + rows * cell_h + 8, cols * (tile_width + 8) + 8, 3), 32, np.uint8)
    cv2.putText(sheet, title if resized else f"{title}: none", (10, 27), FONT, 0.7, WHITE, 2,
                cv2.LINE_AA)
    for i, (img, lines) in enumerate(resized):
        r, c = divmod(i, columns)
        x, y = 8 + c * (tile_width + 8), header + r * cell_h
        sheet[y:y + tile_height, x:x + img.shape[1]] = img
        cv2.rectangle(sheet, (x, y), (x + img.shape[1] - 1, y + tile_height - 1),
                      STATUS_BGR[VIOLATION], 2)
        for k, text in enumerate(lines):
            colour = WHITE if k != 1 else (140, 140, 255)
            cv2.putText(sheet, text, (x + 2, y + tile_height + 16 + k * line), FONT, scale,
                        colour, 1, cv2.LINE_AA)
    return sheet

