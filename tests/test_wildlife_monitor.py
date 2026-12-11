"""wildlife-monitor without weights: the visit logic, the report images, and an end-to-end run
with a fake registered backend on a synthetic two-clip video."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import supervision as sv
from conftest import PROJECTS_DIR, load_project_module

from core.config import ModelConfig, load_config
from core.models import Segmenter, register_backend
from core.models.yoloe_seg import parse_prompts
from core.runner import run_pipeline
from core.video import VideoWriter

logic = load_project_module("wildlife-monitor", "logic")
report = load_project_module("wildlife-monitor", "report")
project = load_project_module("wildlife-monitor", "pipeline")

FPS = 10.0


def feed(log, frames: dict[int, list[str]], until: int, *, cuts=(), scores=None):
    """Feed frames 0..until-1; ``frames`` maps index -> names seen (missing = empty)."""
    for index in range(until):
        names = frames.get(index, [])
        log.update(index, names, [0.8] * len(names), cut=index in cuts,
                   score=(scores or {}).get(index, 0.5 if names else 0.0))
    log.finish()
    return log


def seen(start: int, stop: int, names: list[str]) -> dict[int, list[str]]:
    return {index: list(names) for index in range(start, stop)}


# --- cuts between clips --------------------------------------------------------------------


def test_cut_detector_ignores_a_moving_animal_but_finds_a_new_clip():
    background = np.full((90, 160, 3), 80, dtype=np.uint8)
    detector = logic.CutDetector(0.05)
    assert not detector.update(background)
    for x in range(10, 60, 10):  # a dark animal walking across a still scene
        frame = background.copy()
        cv2.rectangle(frame, (x, 30), (x + 40, 70), (20, 20, 20), -1)
        assert not detector.update(frame)
    night = np.full_like(background, 15)  # next clip: infrared at night
    assert detector.update(night)
    assert detector.last_change > 0.2
    assert not detector.update(night)
    off = logic.CutDetector(None)
    assert not off.update(background) and not off.update(night)


def test_frame_change_is_robust_to_a_large_local_change():
    a = logic.thumbnail(np.full((72, 128, 3), 100, dtype=np.uint8))
    b = a.copy()
    b[:, :25] = 0  # 39 % of the thumbnail changes completely
    assert logic.frame_change(a, b) == 0.0  # the median pixel did not change
    assert logic.frame_change(a, a * 0.5) > 0.15


# --- picture geometry -------------------------------------------------------------------------


def test_content_bounds_finds_the_picture_between_black_bars():
    frame = np.zeros((72, 128, 3), dtype=np.uint8)
    frame[:, 16:112] = 90  # a 4:3 picture pillarboxed into 16:9
    assert logic.content_bounds(frame, step=4) == (16, 0, 112, 72)
    assert logic.content_bounds(np.zeros((72, 128, 3), np.uint8)) == (0, 0, 128, 72)


def test_cut_off_by_frame_edge_bar_or_status_bar():
    picture = (16, 0, 112, 72)
    assert not logic.is_cut_off((30, 10, 60, 40), picture, margin=2)
    assert logic.is_cut_off((15, 10, 60, 40), picture, margin=2)  # touches the black bar
    assert logic.is_cut_off((30, 10, 111, 40), picture, margin=2)
    status_bar = logic.polygon_mask([np.array([[0, 64], [127, 64], [127, 71], [0, 71]])],
                                    128, 72)
    assert status_bar[66, 50] and not status_bar[10, 50]
    assert logic.is_cut_off((30, 30, 60, 63), picture, margin=2, ignore_mask=status_bar)
    assert not logic.is_cut_off((30, 10, 60, 40), picture, margin=2, ignore_mask=status_bar)


# --- best snapshot -------------------------------------------------------------------------


def test_sharpness_prefers_a_crisp_animal_to_a_blurred_one():
    pattern = np.kron(np.indices((8, 8)).sum(axis=0) % 2, np.ones((8, 8))).astype(np.uint8) * 200
    blurred = cv2.GaussianBlur(pattern, (15, 15), 5)
    assert logic.sharpness(pattern) > 5 * logic.sharpness(blurred)
    frame = np.zeros((100, 100), np.uint8)
    frame[20:84, 20:84] = pattern
    assert logic.sharpness(frame, (20, 20, 84, 84)) == pytest.approx(logic.sharpness(pattern))
    assert logic.sharpness(frame, (50, 50, 50, 90)) == 0.0  # empty box


def test_snapshot_score_rewards_size_confidence_sharpness_and_a_whole_animal():
    base = logic.snapshot_score(0.05, 0.8, 100.0, False)
    assert base == pytest.approx((0.5 ** 0.5) * 0.8 * 0.5)
    assert logic.snapshot_score(0.10, 0.8, 100.0, False) > base
    assert logic.snapshot_score(0.50, 0.8, 100.0, False) == logic.snapshot_score(
        0.10, 0.8, 100.0, False)  # big enough is big enough
    assert logic.snapshot_score(0.05, 0.9, 100.0, False) > base
    assert logic.snapshot_score(0.05, 0.8, 300.0, False) > base
    assert logic.snapshot_score(0.05, 0.8, 100.0, True) == pytest.approx(base * 0.4)
    assert logic.snapshot_score(0.05, 0.8, 0.0, False) == 0.0


# --- counting and naming -------------------------------------------------------------------


def test_peak_count_needs_the_number_to_hold():
    counts = [1, 2, 2, 3, 2, 2, 2, 1]
    assert logic.peak_count(counts, hold=1) == 3
    assert logic.peak_count(counts, hold=3) == 2  # the single 3 is a double detection
    assert logic.peak_count(counts, hold=20) == 1  # shorter than hold: whole visit
    assert logic.peak_count([], hold=3) == 0


def test_peak_count_ignores_dropouts_and_uses_video_time():
    # Found on every other frame only: still one animal, never 0.
    assert logic.peak_count([1, 0] * 45, hold=15) == 1
    assert logic.peak_count([2, 0, 2, 2, 0, 2, 1], hold=4) == 2  # dropouts do not break a run
    assert logic.peak_count([0, 0], hold=3) == 0
    # A live source fed every 5th frame: two counts of 2 cover 10 video frames.
    assert logic.peak_count([1, 2, 2, 1], hold=8, indices=[0, 5, 10, 15]) == 2
    assert logic.peak_count([1, 2, 2, 1], hold=8) == 1  # 2 frames of 2 by default indices
    with pytest.raises(ValueError, match="one index"):
        logic.peak_count([1, 2], indices=[0])


def test_species_vote_weights_confidence_and_keeps_generic_names_apart():
    vote = logic.species_vote({"moose": 4.8, "animal": 4.3, "bison": 0.9}, ["animal"])
    assert (vote.species, vote.identified) == ("moose", True)
    assert vote.share == pytest.approx(0.48)
    assert list(vote.shares) == ["moose", "animal", "bison"]
    # Mostly "animal": no species is named.
    vote = logic.species_vote({"animal": 9.1, "bear": 0.4, "fox": 0.3}, ["Animal"], 0.25)
    assert (vote.species, vote.identified) == ("animal", False)
    assert logic.species_vote({"animal": 9.1, "bear": 0.4}, ["animal"], 0.0).species == "bear"
    vote = logic.species_vote({}, ["animal"])
    assert (vote.species, vote.identified, vote.shares) == ("animal", False, {})
    assert logic.species_vote({"bird": 2.0}, ["animal", "bird"]).species == "bird"


# --- visits --------------------------------------------------------------------------------


def make_log(**kwargs):
    settings = {"gap_seconds": 1.0, "min_seconds": 0.5, "hold_seconds": 0.3,
                "generic": ["animal"]} | kwargs
    return logic.VisitLog(FPS, **settings)


def test_an_animal_back_within_the_gap_continues_the_visit():
    frames = seen(10, 20, ["wolf"]) | seen(28, 40, ["wolf"])  # out of view for 0.8 s
    log = feed(make_log(), frames, 60)
    assert len(log.visits) == 1
    visit = log.visits[0]
    assert (visit.number, visit.start_s, visit.end_s) == (1, 1.0, 4.0)
    assert visit.frames_with_animal == 22
    assert visit.end_reason == logic.END_LEFT
    assert visit.counts.count(0) == 8  # the gap belongs to the visit, the tail does not


def test_a_longer_gap_starts_a_new_visit():
    frames = seen(10, 20, ["deer"]) | seen(32, 45, ["deer", "deer"])  # 1.2 s gap
    log = feed(make_log(), frames, 60)
    assert [(v.start_s, v.end_s, v.most_at_once) for v in log.visits] == [
        (1.0, 2.0, 1), (3.2, 4.5, 2)]
    assert [v.number for v in log.visits] == [1, 2]


def test_a_cut_between_clips_ends_a_visit_even_without_a_gap():
    frames = seen(0, 30, ["goose"]) | seen(30, 50, ["fox"])
    log = feed(make_log(), frames, 50, cuts={30})
    assert [(v.clip, v.vote.species, v.end_reason) for v in log.visits] == [
        (1, "goose", logic.END_CUT), (2, "fox", logic.END_VIDEO)]
    assert log.clips() == [(1, 0.0, 3.0), (2, 3.0, 5.0)]
    assert log.clip == 2


def test_a_one_frame_detection_is_a_false_trigger_not_a_visit():
    frames = {5: ["animal"]} | seen(20, 40, ["bear"])
    log = feed(make_log(), frames, 50)
    assert [v.vote.species for v in log.visits] == ["bear"]
    assert log.visits[0].number == 1
    assert len(log.rejected) == 1
    assert log.rejected[0].reject_reason == "too short: 0.1 s < 0.5 s"
    assert log.rejected[0].number is None


def test_visit_species_count_and_best_frame():
    log = make_log()
    for index in range(10, 30):
        names = ["animal", "moose"] if 15 <= index < 25 else ["animal"]
        if index == 18:
            names = ["animal", "moose", "bison"]  # one frame with a double detection
        log.update(index, names, [0.5, 0.9, 0.3][:len(names)], score=index / 100)
        if index == 22:
            log.update(23, ["moose"], [0.9], score=0.99)  # the best picture
            break
    log.finish()
    visit = log.visits[0]
    assert visit.vote.species == "moose" and visit.vote.identified
    assert visit.most_at_once == 2
    assert (visit.best_index, visit.snapshot_s) == (23, 2.3)
    assert visit.end_reason == logic.END_VIDEO


def test_an_intermittently_detected_animal_is_at_least_one_at_once():
    log = logic.VisitLog(30, hold_seconds=0.5)
    feed(log, {index: ["deer"] for index in range(0, 90, 2)}, 90)
    (visit,) = log.visits
    assert visit.frames_with_animal == 45
    assert visit.most_at_once == 1


def test_live_source_holds_a_count_in_video_time():
    log = make_log(hold_seconds=1.0)  # 10 frames at 10 fps
    for index in range(0, 60, 5):  # only every 5th frame is processed
        names = ["deer", "deer"] if 20 <= index < 35 else ["deer"]
        log.update(index, names, [0.8] * len(names))
    log.finish()
    assert log.visits[0].most_at_once == 2  # 3 processed frames = 15 video frames
    assert log.visits[0].indices == list(range(0, 60, 5))


def test_live_source_jumping_over_the_gap_ends_the_visit():
    log = make_log()
    log.update(0, ["fox"], [0.9])
    log.update(5, ["fox"], [0.9])
    log.update(30, ["fox"], [0.9])  # frames 6-29 were skipped: 2.5 s later
    log.update(36, ["fox"], [0.9])
    log.finish()
    assert [(v.first_index, v.last_index) for v in log.visits] == [(0, 5), (30, 36)]
    assert log.footage_seconds == pytest.approx(3.7)


def test_visit_log_rejects_bad_input():
    with pytest.raises(ValueError, match="fps"):
        logic.VisitLog(0)
    with pytest.raises(ValueError, match=">= 0"):
        logic.VisitLog(10, gap_seconds=-1)
    log = make_log()
    log.update(3, ["fox"], [0.9])
    with pytest.raises(ValueError, match="increase"):
        log.update(3, [], [])
    with pytest.raises(ValueError, match="one confidence"):
        log.update(4, ["fox"], [])


def test_empty_share_rows_and_totals():
    frames = seen(0, 20, ["deer"]) | seen(60, 70, ["animal"])
    log = feed(make_log(), frames, 100)
    assert logic.empty_share(log.visits, log.footage_seconds) == pytest.approx(0.7)
    assert logic.empty_share([], 0.0) == 0.0
    rows = logic.visit_rows(log.visits, {log.visits[0].uid: "visit_01_deer.jpg"})
    assert rows[0] == {"visit": 1, "clip": 1, "species": "deer", "start_s": 0.0, "end_s": 2.0,
                       "duration_s": 2.0, "most_at_once": 1, "ended": logic.END_LEFT,
                       "snapshot_s": 0.0, "votes": "deer 100%",
                       "snapshot": "visit_01_deer.jpg"}
    assert rows[1]["species"] == "animal?" and rows[1]["snapshot"] == ""
    assert "snapshot" not in logic.visit_rows(log.visits)[0]
    assert logic.species_totals(log.visits) == {"deer": {"visits": 1, "seconds": 2.0},
                                                "animal?": {"visits": 1, "seconds": 1.0}}


def test_clock():
    assert logic.clock(0) == "0:00.0"
    assert logic.clock(75.25) == "1:15.2"
    assert logic.clock(3725) == "1:02:05"
    assert logic.clock(59.96) == "1:00.0"  # not "0:60.0"
    assert logic.clock(3599.97) == "1:00:00"


# --- report images -------------------------------------------------------------------------


def test_report_images_draw_without_errors():
    frames = seen(0, 20, ["deer"]) | seen(40, 50, ["animal"])
    log = feed(make_log(), frames, 60, cuts={30}, scores={5: 0.9})
    frame = np.full((180, 320, 3), 90, np.uint8)
    boxed = report.box_animal(frame, (20, 30, 120, 150), (0, 0, 255))
    assert boxed.shape == frame.shape and not np.array_equal(boxed, frame)
    captioned = report.caption_snapshot(boxed, log.visits[0])
    assert captioned.shape == frame.shape
    assert report.visit_title(log.visits[0]).startswith("#1 deer  0:00.0-0:02.0 (2.0 s)")
    sheet = report.contact_sheet([(v, frame) for v in log.visits], columns=3, title="t")
    assert sheet.ndim == 3 and sheet.shape[1] == 10 + 2 * 430  # two tiles in the row
    assert report.contact_sheet([]).shape[0] > 0
    strip = report.timeline(log.footage_seconds, log.clips(), log.visits, log.timeline, FPS,
                            colors={"deer": (0, 0, 255)}, empty_pct=50.0)
    assert strip.shape[1] == 1600
    assert report.timeline(0.0, [], [], [], FPS).shape[1] == 1600


# --- config --------------------------------------------------------------------------------


def test_default_config_is_valid():
    config = load_config(PROJECTS_DIR / "wildlife-monitor" / "config.yaml",
                         project.WildlifeMonitorConfig)
    assert config.source.is_file()
    assert config.model.backend == "yoloe-seg"
    assert config.model.weights == "yoloe-26n-seg-pf.pt"
    assert parse_prompts(config.model.classes) == config.model.classes
    assert set(config.visits.generic) <= set(config.model.classes)
    assert [zone.name for zone in config.ignore] == ["status bar"]


# --- end to end with a fake model ----------------------------------------------------------

WIDTH, HEIGHT, FRAMES = 320, 180, 80
DEER, ANIMAL = 0, 1


@register_backend("fake-wildlife")
class ColourAnimalSegmenter(Segmenter):
    """Red blobs are deer, yellow or white blobs are "animal" (connected components)."""

    def __init__(self, config: ModelConfig) -> None:
        self.device = "cpu"

    @property
    def class_names(self) -> dict[int, str]:
        return {DEER: "deer", ANIMAL: "animal"}

    def predict(self, frame: np.ndarray) -> sv.Detections:
        blue, green, red = (frame[..., i].astype(int) for i in range(3))
        masks_by_class = {
            DEER: (red > 150) & (green < 100) & (blue < 100),
            ANIMAL: (red > 150) & (green > 150),
        }
        boxes, masks, class_ids = [], [], []
        for class_id, colour in masks_by_class.items():
            count, labels = cv2.connectedComponents(colour.astype(np.uint8))
            for label in range(1, count):
                mask = labels == label
                if mask.sum() < 30:
                    continue
                ys, xs = np.nonzero(mask)
                boxes.append([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1])
                masks.append(mask)
                class_ids.append(class_id)
        if not boxes:
            return sv.Detections.empty()
        return sv.Detections(xyxy=np.array(boxes, dtype=np.float32), mask=np.array(masks),
                             confidence=np.full(len(boxes), 0.8, dtype=np.float32),
                             class_id=np.array(class_ids))


def write_memory_card(path: Path) -> None:
    """Two 4-second clips at 10 fps. Clip 1 (dusk): a deer visits twice 0.4 s apart, then a
    yellow one-frame flicker. Clip 2 (day): two deer together. A white "date" sits in the
    status bar of clip 2 all the time."""
    with VideoWriter(path, fps=FPS, crf=18) as writer:
        for index in range(FRAMES):
            frame = np.full((HEIGHT, WIDTH, 3), 60 if index < 40 else 150, dtype=np.uint8)
            if 2 <= index < 14 or 18 <= index < 30:
                cv2.circle(frame, (40 + index * 6, 80), 16, (0, 0, 230), -1)
            if index == 37:
                cv2.circle(frame, (250, 60), 12, (0, 230, 230), -1)
            if 45 <= index < 71:
                cv2.circle(frame, (60 + (index - 45) * 4, 70), 16, (0, 0, 230), -1)
                cv2.circle(frame, (60 + (index - 45) * 4, 125), 14, (0, 0, 230), -1)
            if index >= 40:
                cv2.rectangle(frame, (200, 170), (300, 178), (255, 255, 255), -1)
            writer.write(frame)


def make_config(tmp_path: Path, **overrides) -> project.WildlifeMonitorConfig:
    data = {
        "source": tmp_path / "card.mp4",
        "output_dir": tmp_path / "out",
        "model": ModelConfig(backend="fake-wildlife"),
        "ignore": [{"name": "status bar", "points": [(0, 0.92), (1, 0.92), (1, 1), (0, 1)]}],
        "visits": {"gap_seconds": 0.5, "min_seconds": 0.5, "hold_seconds": 0.3,
                   "generic": ["animal"]},
    }
    return project.WildlifeMonitorConfig(**(data | overrides))


def test_pipeline_logs_visits_snapshots_and_empty_share(tmp_path: Path):
    write_memory_card(tmp_path / "card.mp4")
    config = make_config(tmp_path)
    result = run_pipeline(project.WildlifeMonitorPipeline(config), config.source,
                          config.output_dir)

    assert result.frames == FRAMES
    assert [(row["visit"], row["clip"], row["species"], row["start_s"], row["end_s"],
             row["most_at_once"], row["ended"]) for row in result.table] == [
        (1, 1, "deer", 0.2, 3.0, 1, "left view"),
        (2, 2, "deer", 4.5, 7.1, 2, "left view"),
    ]
    assert [row["snapshot"] for row in result.table] == ["visit_01_deer.jpg",
                                                         "visit_02_deer.jpg"]
    summary = json.loads(result.summary_path.read_text(encoding="utf-8"))
    footage = summary["footage"]
    assert [clip["start_s"] for clip in footage["clips"]] == [0.0, 4.0]
    assert footage["visits"] == 2 and footage["false_triggers"] == 1
    assert footage["empty_pct"] == pytest.approx(100 * (1 - (2.8 + 2.6) / 8.0), abs=0.1)
    assert summary["rejected"][0]["reason"].startswith("too short")
    assert summary["visits"][1]["votes"] == {"deer": 1.0}  # the status bar was never seen
    assert summary["species"] == {"deer": {"visits": 2, "seconds": 5.4}}

    snapshots = sorted(path.name for path in result.extras["snapshots"].glob("*.jpg"))
    assert snapshots == ["visit_01_deer.jpg", "visit_02_deer.jpg"]
    assert cv2.imread(str(result.extras["sheet"])) is not None
    assert cv2.imread(str(result.extras["timeline"])) is not None
    assert result.video_path.is_file() and result.table_path.is_file()


def test_without_the_ignore_region_the_status_bar_becomes_an_animal(tmp_path: Path):
    write_memory_card(tmp_path / "card.mp4")
    config = make_config(tmp_path, ignore=[])
    result = run_pipeline(project.WildlifeMonitorPipeline(config), config.source,
                          config.output_dir)
    clip2 = [row for row in result.table if row["clip"] == 2]
    assert len(clip2) == 1 and clip2[0]["start_s"] == 4.0  # from the first frame of clip 2
    assert "animal" in clip2[0]["votes"]


def test_a_reel_without_animals_still_gets_a_csv_header(tmp_path: Path):
    with VideoWriter(tmp_path / "card.mp4", fps=FPS, crf=18) as writer:
        for _ in range(10):
            writer.write(np.full((HEIGHT, WIDTH, 3), 90, dtype=np.uint8))
    config = make_config(tmp_path)
    result = run_pipeline(project.WildlifeMonitorPipeline(config), config.source,
                          config.output_dir)
    assert result.table == []
    lines = result.table_path.read_text(encoding="utf-8").splitlines()
    assert lines == [",".join(logic.VISIT_COLUMNS)]
    visits = feed(make_log(), seen(0, 20, ["deer"]), 30).visits
    assert list(logic.visit_rows(visits, {})[0]) == logic.VISIT_COLUMNS


def test_app_ignores_the_status_bar_only_on_the_sample(tmp_path: Path):
    import gradio as gr

    app = load_project_module("wildlife-monitor", "app")
    assert isinstance(app.build_demo(), gr.Blocks)
    other = tmp_path / "my_video.mp4"
    other.write_bytes(b"not the sample")
    assert app.status_bar_default(str(app.DEFAULTS.source))
    assert not app.status_bar_default(str(other))
    assert not app.status_bar_default(None)
