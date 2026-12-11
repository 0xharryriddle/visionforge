"""PPE compliance: the head item and its reading, the hi-vis share of the torso, the per-person
debounce, violations (start, end, snapshot), scene cuts, the timeline - without a model.

The last tests run the whole pipeline on a synthetic two-shot video with a fake person
"segmenter" (everything that differs from the background) and a fake head model (a yellow head
is a helmet, anything else hair), so tracking, the cut reset, drawing, encoding and every
output file are exercised without weights.
"""

from __future__ import annotations

import csv
import json
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np
import pytest
import supervision as sv
from conftest import PROJECTS_DIR, load_project_module

from core.config import ModelConfig, load_config
from core.models import Segmenter, register_backend
from core.runner import run_pipeline
from core.video import VideoWriter, video_info

logic = load_project_module("ppe-compliance", "logic")
pipeline = load_project_module("ppe-compliance", "pipeline")

YES, NO, UNKNOWN = logic.YES, logic.NO, logic.UNKNOWN
HAT, VEST = logic.HARD_HAT, logic.VEST
HAT_RULES = logic.HatRules()
VEST_RULES = logic.VestRules()


# --------------------------------------------------------------------------- hard hat


def test_box_coverage_counts_the_covered_share_and_clips_to_the_frame():
    mask = np.zeros((100, 100), bool)
    mask[0:50, :] = True
    assert logic.box_coverage(mask, (0, 0, 10, 100)) == pytest.approx(0.5)
    assert logic.box_coverage(mask, (-20, -20, 10, 10)) == 1.0
    assert logic.box_coverage(mask, (50, 50, 50, 60)) == 0.0  # empty box


PERSON = (100.0, 100.0, 200.0, 400.0)  # head band: y 70 .. 190


def item(name, confidence, y0=105, y1=145, x0=130, x1=170):
    return logic.Item(name, confidence, (x0, y0, x1, y1))


def test_head_item_is_the_most_confident_head_name_in_the_head_band():
    items = [item("cap", 0.3), item("helmet", 0.6), item("hair", 0.2),
             item("safety vest", 0.9), item("helmet", 0.95, y0=250, y1=300)]
    chosen = logic.pick_head_item(items, PERSON, [0.8] * 5, [0.0] * 5, HAT_RULES)
    assert chosen.name == "helmet" and chosen.confidence == 0.6  # the vest is not a head
    # name, the second helmet is at waist height


def test_head_item_must_belong_to_this_person():
    items = [item("helmet", 0.9), item("cap", 0.4)]
    # the helmet is mostly another person's (their mask covers it more), the cap is ours
    chosen = logic.pick_head_item(items, PERSON, [0.3, 0.5], [0.7, 0.1], HAT_RULES)
    assert chosen.name == "cap"
    # covered too little by anyone: nothing decides
    assert logic.pick_head_item(items, PERSON, [0.05, 0.05], [0.0, 0.0], HAT_RULES) is None
    assert logic.pick_head_item([], PERSON, [], [], HAT_RULES) is None


def test_head_band_reaches_a_little_above_the_box():
    above = item("helmet", 0.5, y0=60, y1=90)  # centre 75: above the box top (100)
    assert logic.pick_head_item([above], PERSON, [0.5], [0.0], HAT_RULES) is not None
    too_high = item("helmet", 0.5, y0=40, y1=60)  # centre 50 < 70
    assert logic.pick_head_item([too_high], PERSON, [0.5], [0.0], HAT_RULES) is None


@pytest.mark.parametrize(("name", "confidence", "expected"), [
    ("helmet", 0.5, YES), ("safety helmet", 0.1, YES), ("Helmet", 0.3, YES),
    ("helmet", 0.08, NO),  # a weak helmet is not trusted
    ("cap", 0.9, NO), ("baseball hat", 0.4, NO), ("hair", 0.2, NO),
])
def test_read_hat(name, confidence, expected):
    assert logic.read_hat(item(name, confidence), HAT_RULES)[0] == expected


def test_no_head_item_is_unknown_not_a_violation():
    assert logic.read_hat(None, HAT_RULES) == (UNKNOWN, 0.0)


# --------------------------------------------------------------------------- vest


def hsv_of(bgr):
    return cv2.cvtColor(np.array([[bgr]], np.uint8), cv2.COLOR_BGR2HSV)


@pytest.mark.parametrize(("bgr", "hivis"), [
    ((40, 255, 190), True),    # fluorescent lime
    ((0, 255, 255), True),     # fluorescent yellow
    ((0, 110, 255), True),     # safety orange
    ((40, 40, 230), True),     # orange-red
    ((20, 60, 90), False),     # dark brown (an orange hue, too dark)
    ((150, 200, 225), False),  # skin / beige: not saturated enough
    ((80, 40, 30), False),     # navy
    ((240, 240, 240), False),  # white
    ((40, 40, 40), False),     # black
    ((60, 140, 60), False),    # dull green: hue outside the lime range
])
def test_hivis_colours(bgr, hivis):
    assert bool(logic.hivis_pixels(hsv_of(bgr), VEST_RULES)[0, 0]) is hivis


def person_scene(torso_bgr, *, stripe=None, size=(120, 300)):
    """A person-shaped mask on a grey frame: head, then a torso painted ``torso_bgr``,
    optionally with a hi-vis ``stripe`` (rows from the box top) on it."""
    width, height = size
    frame = np.full((height + 40, width + 40, 3), 128, np.uint8)
    mask = np.zeros(frame.shape[:2], bool)
    x0, y0 = 20, 20
    mask[y0:y0 + height, x0:x0 + width] = True
    frame[mask] = torso_bgr
    if stripe is not None:
        frame[y0 + stripe[0]:y0 + stripe[1], x0:x0 + width] = (40, 255, 190)
    return frame, mask, (x0, y0, x0 + width, y0 + height)


def test_hivis_share_reads_the_torso_band_only():
    frame, mask, box = person_scene((80, 40, 30))
    assert logic.hivis_share(frame, mask, box, VEST_RULES) == 0.0
    # a hi-vis stripe across rows 60-120 of 300: the band is rows 45-165, so 60/120 of it
    frame, mask, box = person_scene((80, 40, 30), stripe=(60, 120))
    assert logic.hivis_share(frame, mask, box, VEST_RULES) == pytest.approx(0.5, abs=0.02)
    # the same colour on the trousers (rows 200-280) is outside the band
    frame, mask, box = person_scene((80, 40, 30), stripe=(200, 280))
    assert logic.hivis_share(frame, mask, box, VEST_RULES) == 0.0


def test_hivis_share_counts_mask_pixels_only_and_needs_enough_of_them():
    frame, mask, box = person_scene((80, 40, 30))
    frame[:] = (40, 255, 190)  # the whole picture is lime ...
    mask[:, :] = False         # ... but the person mask is empty
    assert logic.hivis_share(frame, mask, box, VEST_RULES) is None
    frame, mask, box = person_scene((40, 255, 190), size=(6, 30))  # 6 x 12 band pixels
    assert logic.hivis_share(frame, mask, box, VEST_RULES) is None


def test_read_vest_threshold():
    assert logic.read_vest(None, VEST_RULES) == (UNKNOWN, 0.0)
    assert logic.read_vest(0.05, VEST_RULES)[0] == YES
    assert logic.read_vest(0.049, VEST_RULES)[0] == NO


# --------------------------------------------------------------------------- debounce


DEBOUNCE = logic.DebounceRules()


def feed(state, readings, start=0.0, step=0.4):
    out = []
    for i, reading in enumerate(readings):
        out.append(state.observe(start + i * step, reading))
    return out


def test_state_needs_three_agreeing_readings():
    state = logic.ItemState(DEBOUNCE)
    assert feed(state, [NO, NO, NO]) == [UNKNOWN, UNKNOWN, NO]
    assert state.no_since == 0.0


def test_one_odd_reading_does_not_flip_the_state():
    state = logic.ItemState(DEBOUNCE)
    states = feed(state, [YES, YES, YES, NO, YES, YES, NO, YES])
    assert states[2:] == [YES] * 6


def test_unknown_readings_hold_the_state():
    state = logic.ItemState(DEBOUNCE)
    feed(state, [NO, NO, NO])
    assert feed(state, [UNKNOWN] * 10, start=1.2) == [NO] * 10


def test_state_changes_once_the_window_agrees():
    state = logic.ItemState(DEBOUNCE)
    states = feed(state, [NO, NO, NO, YES, YES, YES, YES])
    # window 1.5 s holds 4 readings at 0.4 s: NO NO NO YES -> NO; NO NO YES YES -> 50 %,
    # unchanged; NO YES YES YES -> 75 % yes -> YES
    assert states == [UNKNOWN, UNKNOWN, NO, NO, NO, YES, YES]
    assert state.no_since is None


# --------------------------------------------------------------------------- violations


def crop(height=50):
    return np.zeros((height, 20, 3), np.uint8)


def test_violation_opens_debounced_and_starts_at_the_first_no():
    monitor = logic.ComplianceMonitor()
    for k in range(3):
        monitor.observe(7, 0.4 * k, {HAT: NO, VEST: YES}, box=(0, 0, 10, 10 + k), crop=crop())
    (violation,) = monitor.violations
    assert violation.start_s == 0.0 and violation.confirmed_s == pytest.approx(0.8)
    assert violation.missing == [HAT] and violation.end_s is None
    assert violation.snapshot.t == pytest.approx(0.8)  # the largest box of the "no" readings
    for k in range(3, 7):
        monitor.observe(7, 0.4 * k, {HAT: YES, VEST: YES}, box=(0, 0, 10, 10), crop=crop())
    assert violation.end_s is not None and violation.ended_by == "complied"
    assert monitor.active[7].status(monitor.required) == logic.COMPLIANT
    assert len(monitor.violations) == 1


def test_violation_collects_every_missing_item_and_the_largest_snapshot():
    monitor = logic.ComplianceMonitor()
    monitor.observe(1, 0.0, {HAT: NO, VEST: YES}, box=(0, 0, 10, 10), crop=crop())
    monitor.observe(1, 0.4, {HAT: NO, VEST: NO}, box=(0, 0, 10, 10), crop=crop())
    monitor.observe(1, 0.8, {HAT: NO, VEST: NO}, box=(0, 0, 10, 10), crop=crop())
    monitor.observe(1, 1.2, {HAT: NO, VEST: NO}, box=(0, 0, 30, 30), crop=crop(90))
    monitor.observe(1, 1.6, {HAT: UNKNOWN, VEST: NO}, box=(0, 0, 20, 20), crop=crop())
    (violation,) = monitor.violations
    assert violation.missing == [HAT, VEST]
    assert violation.snapshot.crop.shape[0] == 90


def test_only_required_items_make_a_violation():
    monitor = logic.ComplianceMonitor(required=[VEST])
    for k in range(4):
        monitor.observe(1, 0.4 * k, {HAT: NO, VEST: YES})
    assert monitor.violations == []
    assert monitor.active[1].status(monitor.required) == logic.COMPLIANT
    with pytest.raises(ValueError, match="required"):
        logic.ComplianceMonitor(required=["gloves"])
    with pytest.raises(ValueError, match="required"):
        logic.ComplianceMonitor(required=[])


def test_left_view_scene_cut_and_video_end_close_violations():
    monitor = logic.ComplianceMonitor()
    for tracker_id in (1, 2):
        for k in range(3):
            monitor.seen(tracker_id, 0.4 * k, 0.4)
            monitor.observe(tracker_id, 0.4 * k, {HAT: NO, VEST: NO})
    for k in range(3, 10):  # person 2 keeps being seen, person 1 is gone after 0.8 s
        monitor.seen(2, 0.4 * k, 0.4)
        monitor.expire(0.4 * k)
    first, second = monitor.violations
    assert first.ended_by == "left view" and first.end_s == pytest.approx(0.8)
    assert second.end_s is None
    monitor.new_shot(4.0)
    assert second.ended_by == "scene cut" and second.end_s == pytest.approx(3.6)
    # the tracker restarts its ids after a cut: the same tracker id is a new person
    monitor.seen(1, 4.1, 0.4)
    assert monitor.active[1].person_id == 3 and monitor.active[1].shot == 2
    for k in range(3):
        monitor.observe(1, 4.1 + 0.4 * k, {HAT: YES, VEST: NO})
    monitor.finish()
    assert monitor.violations[-1].ended_by == "video end"
    assert [v.shot for v in monitor.violations] == [1, 1, 2]


def test_due_spaces_the_readings_of_each_person():
    monitor = logic.ComplianceMonitor()
    assert monitor.due(1, 0.0)
    monitor.observe(1, 0.0, {HAT: YES, VEST: YES})
    assert not monitor.due(1, 0.2)
    assert monitor.due(1, 0.4)
    assert monitor.due(2, 0.2)  # someone new is measured at once


def test_time_accounting_and_compliance_share():
    monitor = logic.ComplianceMonitor()
    for k in range(3):
        monitor.observe(1, 0.4 * k, {HAT: YES, VEST: YES})
        monitor.observe(2, 0.4 * k, {HAT: YES, VEST: NO})
    for _ in range(10):
        monitor.seen(1, 1.0, 0.1)
        monitor.seen(2, 1.0, 0.1)
    monitor.seen(3, 1.0, 1.0, small=True)
    assert monitor.compliance_share() == pytest.approx(0.5)
    first, second, third = monitor.people
    assert first.verdict(HAT) == YES and second.verdict(VEST) == NO
    assert third.status(monitor.required) == logic.TOO_SMALL
    assert third.verdict(HAT) == UNKNOWN
    assert logic.ComplianceMonitor().compliance_share() is None


def test_timeline_rows():
    timeline = logic.Timeline(1.0)
    for k in range(10):  # first second: one compliant and one in violation
        timeline.add(0.1 * k, [logic.COMPLIANT, logic.VIOLATION], 0.1)
    for k in range(10):  # second: one compliant, one pending, one too small
        timeline.add(1.0 + 0.1 * k, [logic.COMPLIANT, logic.PENDING, logic.TOO_SMALL], 0.1)
    timeline.add(2.0, [logic.PENDING], 0.1)
    rows = timeline.rows()
    assert [r["time_s"] for r in rows] == [0.0, 1.0, 2.0]
    assert rows[0]["compliance_pct"] == 50.0 and rows[0]["people"] == 2.0
    assert rows[1]["compliance_pct"] == 100.0 and rows[1]["people"] == 2.0
    assert rows[1]["too_small"] == 1.0
    assert rows[2]["compliance_pct"] == ""
    with pytest.raises(ValueError):
        logic.Timeline(0)


# --------------------------------------------------------------------------- scene cuts


def textured(base_bgr, shift=0, seed=0):
    rng = np.random.default_rng(seed)
    frame = np.empty((180, 320, 3), np.uint8)
    frame[:] = base_bgr
    noise = rng.integers(-25, 25, (180, 320, 1))
    frame = np.clip(frame.astype(int) + noise, 0, 255).astype(np.uint8)
    return np.roll(frame, shift, axis=1)


def test_scene_cut_detector_ignores_motion_and_finds_a_new_place():
    detector = logic.SceneCutDetector()
    indoor, outdoor = (180, 160, 140), (60, 130, 190)
    cuts = [detector.update(textured(indoor, shift=5 * k, seed=k), k / 25) for k in range(10)]
    assert not any(cuts)
    assert detector.update(textured(outdoor), 0.4)
    assert detector.last_distance > 0.3
    assert not detector.update(textured(indoor), 0.44)  # back within min_gap_s: one event
    assert detector.update(textured(outdoor), 2.0)


def test_person_label():
    monitor = logic.ComplianceMonitor()
    for k in range(3):
        monitor.observe(4, 0.4 * k, {HAT: YES, VEST: NO})
    person = monitor.active[4]
    assert logic.person_label(person, monitor.required) == "#1 hat ok vest NO"
    assert logic.person_label(person, (VEST,)) == "#1 vest NO"
    person.small = True
    assert logic.person_label(person, monitor.required) == "#1 too small"
    assert logic.missing_text([HAT, VEST]) == "no hard hat, no vest"


# --------------------------------------------------------------------------- whole pipeline


WIDTH, HEIGHT, FPS = 320, 240, 10.0
SHOT, FRAMES = 30, 60
GREY, SKY = (128, 128, 128), (210, 160, 90)
HELMET, HAIR = (0, 200, 255), (30, 40, 60)
LIME, NAVY = (40, 255, 190), (80, 40, 30)


@register_backend("fake-people")
class PeopleSegmenter(Segmenter):
    """Everything that differs from the colour of the top-left corner is a person."""

    def __init__(self, config: ModelConfig) -> None:
        self.device = "cpu"

    @property
    def class_names(self) -> dict[int, str]:
        return {0: "person"}

    def predict(self, frame: np.ndarray) -> sv.Detections:
        background = frame[0, 0].astype(int)
        differs = (np.abs(frame.astype(int) - background).max(axis=2) > 40).astype(np.uint8)
        count, labels = cv2.connectedComponents(differs)
        boxes, masks = [], []
        for label in range(1, count):
            mask = labels == label
            if mask.sum() < 300:
                continue
            ys, xs = np.nonzero(mask)
            boxes.append([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1])
            masks.append(mask)
        if not boxes:
            return sv.Detections.empty()
        return sv.Detections(xyxy=np.array(boxes, np.float32), mask=np.array(masks),
                             confidence=np.full(len(boxes), 0.9, np.float32),
                             class_id=np.zeros(len(boxes), int))


class HeadModel(Segmenter):
    """Names the head of a person crop: yellow is a helmet, anything else hair."""

    device = "cpu"

    def __init__(self, prompts: list[str]) -> None:
        self.prompts = prompts

    @property
    def class_names(self) -> dict[int, str]:
        return dict(enumerate(self.prompts))

    def predict(self, frame: np.ndarray) -> sv.Detections:
        height, width = frame.shape[:2]
        top = frame[int(0.08 * height):int(0.22 * height), width // 4:3 * width // 4]
        yellow = np.mean(np.all(np.abs(top.astype(int) - HELMET) < 30, axis=2)) > 0.3
        name = "helmet" if yellow else "hair"
        box = [width / 4, 0.08 * height, 3 * width / 4, 0.22 * height]
        return sv.Detections(xyxy=np.array([box], np.float32),
                             confidence=np.array([0.7], np.float32),
                             class_id=np.array([self.prompts.index(name)]))


def draw_person(frame, x, head, body):
    frame[40:60, x:x + 50] = head
    frame[60:200, x:x + 50] = body


def write_video(path: Path) -> None:
    with VideoWriter(path, fps=FPS, crf=12) as writer:
        for index in range(FRAMES):
            if index < SHOT:  # shot 1: a compliant worker and one with neither item
                frame = np.full((HEIGHT, WIDTH, 3), GREY, np.uint8)
                draw_person(frame, 40 + index // 6, HELMET, LIME)
                draw_person(frame, 200, HAIR, NAVY)
            else:  # shot 2, another place: one worker with a helmet and no vest
                frame = np.full((HEIGHT, WIDTH, 3), SKY, np.uint8)
                draw_person(frame, 130, HELMET, NAVY)
            writer.write(frame)


def e2e_config(tmp_path: Path, source: Path, **extra):
    data = {"source": source, "output_dir": tmp_path / "out",
            "model": ModelConfig(backend="fake-people", classes=["person"])}
    data.update(extra)
    return pipeline.PPEConfig(**data)


def make_pipeline(config):
    return pipeline.PPECompliancePipeline(config,
                                          ppe_segmenter=HeadModel(config.ppe_model.classes))


def test_pipeline_finds_both_shots_their_people_and_violations(tmp_path: Path):
    source = tmp_path / "site.mp4"
    write_video(source)
    config = e2e_config(tmp_path, source)
    result = run_pipeline(make_pipeline(config), config.source, config.output_dir)
    summary = result.summary
    assert result.frames == FRAMES
    assert summary["scene_cuts_s"] == [pytest.approx(SHOT / FPS)]
    people = {(row["shot"], row["hard_hat"], row["vest"]) for row in result.table}
    assert people == {(1, YES, YES), (1, NO, NO), (2, YES, NO)}
    assert summary["people_judged"] == 3 and summary["violations_logged"] == 2
    first, second = summary["violations"]
    assert (first["shot"], first["missing"], first["ended_by"]) == \
        (1, "no hard hat, no vest", "scene cut")
    assert first["start_s"] < 0.3 and first["end_s"] == pytest.approx(2.9)
    assert (second["shot"], second["missing"], second["ended_by"]) == (2, "no vest", "video end")
    assert second["person"] == 3  # tracker ids restart after the cut; person ids do not
    # shot 1: one of two decided people compliant; shot 2: nobody
    shots = {s["shot"]: s for s in summary["shots"]}
    assert shots[1]["compliance_pct"] == pytest.approx(50.0, abs=3)
    assert shots[2]["compliance_pct"] == 0.0

    assert set(result.extras) == {"log", "timeline", "readings", "sheet", "crops"}
    with result.extras["log"].open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert list(rows[0]) == list(pipeline.VIOLATION_COLUMNS)
    for row in rows:
        snapshot = cv2.imread(str(result.extras["crops"] / row["snapshot"]))
        assert snapshot is not None and snapshot.shape[0] > 100
    assert cv2.imread(str(result.extras["sheet"])) is not None
    with result.extras["timeline"].open(encoding="utf-8") as handle:
        timeline = list(csv.DictReader(handle))
    assert [float(r["time_s"]) for r in timeline] == [float(k) for k in range(6)]
    assert float(timeline[1]["compliance_pct"]) == 50.0
    assert float(timeline[4]["compliance_pct"]) == 0.0
    saved = json.loads(result.summary_path.read_text(encoding="utf-8"))
    assert saved["required"] == [HAT, VEST] and saved["rules"]["vest"]["min_share"] == 0.05
    annotated = video_info(result.video_path)
    assert (annotated.width, annotated.height, annotated.total_frames) == (WIDTH, HEIGHT, FRAMES)


def test_pipeline_without_scene_cuts_keeps_one_shot(tmp_path: Path):
    source = tmp_path / "site.mp4"
    write_video(source)
    config = e2e_config(tmp_path, source, scene_cut={"enabled": False})
    result = run_pipeline(make_pipeline(config), config.source, config.output_dir)
    assert result.summary["scene_cuts_s"] == []
    assert {s["shot"] for s in result.summary["shots"]} == {1}


def test_pipeline_vest_only_needs_no_head_model(tmp_path: Path):
    source = tmp_path / "site.mp4"
    write_video(source)
    config = e2e_config(tmp_path, source, require=["vest"], max_frames=SHOT)
    built = pipeline.PPECompliancePipeline(config)  # would fail if it tried to load YOLOE
    assert built.ppe_segmenter is None
    result = run_pipeline(built, config.source, config.output_dir, max_frames=SHOT)
    assert {(row["hard_hat"], row["vest"]) for row in result.table} == {("-", YES), ("-", NO)}
    assert result.summary["violations"][0]["missing"] == "no vest"


def test_config_validation(tmp_path: Path):
    source = tmp_path / "x.mp4"
    assert e2e_config(tmp_path, source, require=["hat", "Vest"]).require == [HAT, VEST]
    with pytest.raises(ValueError, match="require"):
        e2e_config(tmp_path, source, require=["gloves"])
    with pytest.raises(ValueError, match="head_names"):
        e2e_config(tmp_path, source, hat={"head_names": ["helmet", "beanie"]})
    with pytest.raises(ValueError, match="hat_names"):
        e2e_config(tmp_path, source, hat={"hat_names": ["hard hat"]})
    with pytest.raises(ValueError, match="low < high"):
        e2e_config(tmp_path, source, vest={"torso_band": [0.6, 0.2]})


def test_crop_box_stays_inside_the_frame():
    assert pipeline.crop_box(np.array([10, 10, 110, 210]), (0.12, 0.08, 0.03), 1000, 1000) == \
        (0, 0, 122, 216)
    assert pipeline.crop_box(np.array([50, 50, 150, 250]), (0.1, 0.1, 0.0), 1000, 1000) == \
        (40, 30, 160, 250)
    assert pipeline.crop_box(np.array([0, 0, 100, 100]), (0.5, 0.5, 0.5), 120, 120) == \
        (0, 0, 120, 120)


def test_shipped_config_matches_the_documented_defaults():
    config = load_config(PROJECTS_DIR / "ppe-compliance" / "config.yaml", pipeline.PPEConfig)
    assert config.model.weights == "yolo26n-seg.pt"
    assert config.ppe_model.weights == "yoloe-26n-seg-pf.pt"
    assert config.ppe_model.classes == pipeline.default_ppe_model().classes
    assert asdict(config.hat.rules()) == asdict(logic.HatRules())
    assert asdict(config.vest.rules()) == asdict(logic.VestRules())
    assert asdict(config.debounce.rules()) == asdict(logic.DebounceRules())
    assert asdict(config.scene_cut.rules()) == asdict(logic.CutRules())
    assert config.source.is_file()
