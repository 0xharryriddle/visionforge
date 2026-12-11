"""Exercise counter: model-free tests of the repetition logic, plus one end-to-end run with a
fake pose model on a synthetic video (no network weights are loaded)."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np
import pytest
import supervision as sv
from conftest import REPO_ROOT, load_project_module

from core.config import ModelConfig, load_config
from core.models import KEYPOINTS, Segmenter, register_backend
from core.runner import run_pipeline
from core.video import VideoWriter, video_info

logic = load_project_module("exercise-counter", "logic")

FPS = 25.0
SQUAT = ("hip", "knee", "ankle")


def cycles(n: int, *, top: float = 170.0, bottom: float = 80.0, frames_per_rep: int = 40,
           rest: int = 10) -> list[float]:
    """Angle series of ``n`` clean repetitions (cosine dips), with rests at the top."""
    series = [top] * rest
    for _ in range(n):
        phase = np.linspace(0, 2 * np.pi, frames_per_rep, endpoint=False)
        series += list(bottom + (top - bottom) * (1 + np.cos(phase)) / 2)
        series += [top] * rest
    return series


def count(series, extended=155.0, flexed=110.0, min_rep_seconds=0.5, fps=FPS):
    machine = logic.RepStateMachine(extended, flexed, fps, min_rep_seconds)
    for index, angle in enumerate(series):
        machine.update(angle, index)
    return machine


# ---------------------------------------------------------------- geometry


def test_joint_angle():
    assert logic.joint_angle((0, 1), (0, 0), (1, 0)) == pytest.approx(90)
    assert logic.joint_angle((-1, 0), (0, 0), (1, 0)) == pytest.approx(180)
    assert logic.joint_angle((1, 1), (0, 0), (1, 0)) == pytest.approx(45)
    assert logic.joint_angle((1, 0, 0.9), (0, 0, 0.9), (1, 0, 0.9)) == pytest.approx(0)
    assert math.isnan(logic.joint_angle((0, 0), (0, 0), (1, 0)))  # zero-length limb


def test_joint_indices_follow_coco_order():
    assert logic.joint_indices(SQUAT) == {"left": (11, 13, 15), "right": (12, 14, 16)}
    assert logic.joint_indices(("shoulder", "elbow", "wrist"))["right"] == (6, 8, 10)
    with pytest.raises(ValueError):
        logic.joint_indices(("hip", "nose", "ankle"))


def keypoints(left_conf: float, right_conf: float) -> np.ndarray:
    joints = np.zeros((17, 3))
    joints[[11, 13, 15], 2] = left_conf
    joints[[12, 14, 16], 2] = right_conf
    return joints


def test_select_side_prefers_the_more_confident_limb():
    indices = logic.joint_indices(SQUAT)
    assert logic.select_side(keypoints(0.9, 0.6), indices, 0.5) == "left"
    assert logic.select_side(keypoints(0.6, 0.9), indices, 0.5) == "right"
    # One hidden joint ruins a side: its score is the weakest joint.
    weak_knee = keypoints(0.95, 0.7)
    weak_knee[13, 2] = 0.2
    assert logic.select_side(weak_knee, indices, 0.5) == "right"


def test_select_side_skips_uncertain_frames_and_is_sticky():
    indices = logic.joint_indices(SQUAT)
    assert logic.select_side(keypoints(0.3, 0.4), indices, 0.5) is None
    # Keeps the previous side unless the other is clearly better.
    assert logic.select_side(keypoints(0.8, 0.85), indices, 0.5, previous="left") == "left"
    assert logic.select_side(keypoints(0.6, 0.95), indices, 0.5, previous="left") == "right"


def test_smoother_is_a_running_median():
    smoother = logic.AngleSmoother(3)
    assert [smoother.update(v) for v in (100, 100, 10, 100, 100)] == [100, 100, 100, 100, 100]
    smoother.reset()
    assert smoother.update(50) == 50


# ---------------------------------------------------------------- state machine


@pytest.mark.parametrize("n", [1, 3, 7])
def test_clean_cycles_give_n_reps(n):
    machine = count(cycles(n))
    assert machine.count == n
    for rep in machine.reps:
        assert rep.deepest_angle == pytest.approx(80, abs=1)
        assert 1.0 < rep.duration < 2.0          # 40 frames per rep at 25 fps, minus the top
        assert rep.range_of_motion == pytest.approx(90, abs=1)
    assert [rep.number for rep in machine.reps] == list(range(1, n + 1))


def test_noise_around_a_threshold_does_not_double_count():
    rng = np.random.default_rng(0)
    series = cycles(3)
    # Jitter of +-8 degrees while lingering at each threshold - crosses it many times.
    noisy = []
    for angle in series:
        noisy.append(angle)
        if abs(angle - 110) < 15 or abs(angle - 155) < 15:
            noisy += list(angle + rng.uniform(-8, 8, size=6))
    assert count(noisy).count == 3


def test_half_repetition_is_not_counted():
    series = cycles(2) + cycles(1, bottom=125.0) + cycles(1)  # 125 never reaches flexed (110)
    machine = count(series)
    assert machine.count == 3


def test_starting_at_the_bottom_does_not_count_a_half_rep():
    series = [80.0] * 10 + [170.0] * 10 + cycles(2)
    assert count(series).count == 2


def test_unfinished_last_rep_is_not_counted():
    series = cycles(2) + [170.0] * 5 + list(np.linspace(170, 80, 20))  # ends at the bottom
    machine = count(series)
    assert machine.count == 2
    assert machine.phase is logic.Phase.FLEXED


def test_too_fast_cycle_is_rejected():
    glitch = [170.0] * 5 + [70.0, 70.0] + [170.0] * 5   # 3 frames = 0.12 s
    machine = count(glitch + cycles(1), min_rep_seconds=0.5)
    assert machine.count == 1
    assert machine.rejected == 1


def test_thresholds_must_be_ordered():
    with pytest.raises(ValueError):
        logic.RepStateMachine(100, 120, FPS)
    with pytest.raises(ValueError):
        logic.RepStateMachine(120, 100, FPS, rest="sideways")


def jacks(n: int, *, low: float = 15.0, high: float = 135.0, frames_per_rep: int = 27,
          rest: int = 8) -> list[float]:
    """Shoulder-angle series of ``n`` jumping jacks: arms down (low) is the rest position."""
    return [180.0 - angle for angle in cycles(n, top=180.0 - low, bottom=180.0 - high,
                                              frames_per_rep=frames_per_rep, rest=rest)]


def test_rest_flexed_counts_flexed_extended_flexed_cycles():
    machine = logic.RepStateMachine(110, 40, FPS, 0.3, rest="flexed")
    for index, angle in enumerate(jacks(4)):
        machine.update(angle, index)
    assert machine.count == 4
    assert machine.phase is logic.Phase.FLEXED          # arms down again
    for rep in machine.reps:
        assert rep.deepest_angle == pytest.approx(135, abs=1)   # the extreme is the TOP here
        assert rep.rest_angle == pytest.approx(15, abs=1)
        assert rep.range_of_motion == pytest.approx(120, abs=2)


def test_rest_flexed_unfinished_and_half_reps_are_not_counted():
    arms_to_shoulder = jacks(1, high=95.0)               # never reaches 110: half a jack
    unfinished = [15.0] * 5 + list(np.linspace(15, 135, 12)) + list(np.linspace(135, 60, 6))
    machine = logic.RepStateMachine(110, 40, FPS, 0.3, rest="flexed")
    for index, angle in enumerate(jacks(2) + arms_to_shoulder + jacks(1) + unfinished):
        machine.update(angle, index)
    assert machine.count == 3
    assert machine.phase is logic.Phase.EXTENDED         # the video ended with the arms up


# ---------------------------------------------------------------- per-person analytics


def pose_for_angle(angle_deg: float, conf: float = 0.9, x0: float = 100.0) -> np.ndarray:
    """17 COCO joints with the LEFT knee bent to ``angle_deg``; right leg weaker."""
    joints = np.zeros((17, 3))
    joints[:, 2] = conf
    knee = np.array([x0, 200.0])
    ankle = knee + [0.0, 80.0]
    theta = np.radians(180.0 - angle_deg)       # thigh direction relative to straight up
    hip = knee + 80.0 * np.array([np.sin(theta), -np.cos(theta)])
    joints[11, :2], joints[13, :2], joints[15, :2] = hip, knee, ankle
    joints[12, :2], joints[14, :2], joints[16, :2] = hip + 5, knee + 5, ankle + 5
    joints[[12, 14, 16], 2] = conf * 0.6
    return joints


def test_analytics_counts_each_person_and_skips_uncertain_frames():
    analytics = logic.ExerciseAnalytics(SQUAT, 155, 110, FPS, min_rep_seconds=0.5,
                                        smoothing_frames=3)
    a_series, b_series = cycles(3), cycles(1) + [170.0] * (len(cycles(3)) - len(cycles(1)))
    for index, (a, b) in enumerate(zip(a_series, b_series, strict=True)):
        poses = np.stack([pose_for_angle(a), pose_for_angle(b, x0=300)])
        if 30 <= index < 40:
            poses[0, :, 2] = 0.1  # person 1 is unreadable for 10 frames: skipped, not counted
        measurements = analytics.update([1, 2], poses, index)
        assert len(measurements) == 2
        if 30 <= index < 40:
            assert measurements[0].angle is None and measurements[0].side is None
        else:
            assert measurements[0].side == "left"
    table = analytics.table()
    assert [(row["person"], row["reps"]) for row in table] == [(1, 3), (2, 1)]
    assert table[0]["measured_s"] < table[0]["seen_s"]
    reps = analytics.rep_rows()
    assert len(reps) == 4 and set(reps[0]) == set(logic.REP_COLUMNS)
    assert all(row["deepest_deg"] < 85 for row in reps)
    summary = analytics.summary()
    assert summary["total_reps"] == 4
    assert summary["mean_rom_deg"] == pytest.approx(90, abs=2)


def test_low_confidence_garbage_is_not_counted():
    """Wildly swinging joints with low confidence must not produce repetitions."""
    analytics = logic.ExerciseAnalytics(SQUAT, 155, 110, FPS, min_confidence=0.5)
    rng = np.random.default_rng(1)
    for index in range(200):
        pose = pose_for_angle(float(rng.uniform(40, 180)), conf=0.3)
        analytics.update([5], pose[None], index)
    assert analytics.total_reps == 0
    assert analytics.people[5].frames_seen == 200
    assert analytics.people[5].frames_measured == 0
    assert analytics.table() == []          # never measurable: not reported at all
    assert not analytics.ever_measured(5)


def test_skipped_frames_keep_the_video_clock():
    """A live source skips frames it has no time for: ``index`` jumps (here by 3).

    Repetition times, min_rep_seconds, the smoothing window and the seen/measured time all
    follow ``index / fps``, so the result matches processing every frame.
    """
    series = cycles(3)
    every, sparse = (logic.ExerciseAnalytics(SQUAT, 155, 110, FPS, min_rep_seconds=1.0,
                                             smoothing_frames=5) for _ in range(2))
    for index, angle in enumerate(series):
        every.update([1], pose_for_angle(angle)[None], index)
        if index % 3 == 0:
            sparse.update([1], pose_for_angle(angle)[None], index)
    full, gappy = every.rep_rows(), sparse.rep_rows()
    assert len(full) == len(gappy) == 3
    for a, b in zip(full, gappy, strict=True):
        # each end of a repetition can move by up to the 3-frame sampling step
        assert b["duration_s"] == pytest.approx(a["duration_s"], abs=6 / FPS)
        assert b["start_s"] == pytest.approx(a["start_s"], abs=4 / FPS)
        assert 1.0 <= b["duration_s"] <= 2.0       # 40-frame cycles at 25 fps, not 40/3
    row = sparse.table()[0]
    assert row["seen_s"] == pytest.approx(every.table()[0]["seen_s"], abs=4 / FPS)  # not 1/3
    assert row["measured_s"] == pytest.approx(row["seen_s"])
    # the smoother's window is 5 frames of the clock: at most 2 values when every 3rd arrives
    smoother = logic.AngleSmoother(5)
    assert [smoother.update(v, i) for v, i in ((100, 0), (10, 3), (10, 6))] == [100, 55, 10]


def test_short_lived_ids_are_not_reported():
    analytics = logic.ExerciseAnalytics(SQUAT, 155, 110, FPS, min_track_seconds=1.0)
    for index in range(5):
        analytics.update([9], pose_for_angle(170)[None], index)
    assert analytics.table() == []


# ---------------------------------------------------------------- config


def test_default_config_loads():
    project = load_project_module("exercise-counter", "pipeline")
    config = load_config(REPO_ROOT / "projects/exercise-counter/config.yaml",
                         project.ExerciseCounterConfig)
    assert config.model.backend == "yolo-pose"
    assert config.exercise in config.presets
    assert {"squat", "push-up", "pull-up"} <= set(config.presets)
    assert config.source.name == "sample.mp4"
    for preset in config.presets.values():
        assert preset.extended_angle > preset.flexed_angle
    changed = config.with_preset("push-up", flexed_angle=95)
    assert changed.preset.flexed_angle == 95 and changed.preset.joints[1] == "elbow"
    with pytest.raises(ValueError):
        config.with_preset("yoga")
    with pytest.raises(ValueError):
        config.with_preset(extended_angle=config.preset.flexed_angle - 1)


# ---------------------------------------------------------------- end to end

WIDTH, HEIGHT = 320, 240
FRAMES = 150


def knee_angle_at(index: int) -> float:
    """Ground truth of the synthetic video: 3 squats of 40 frames, from frame 15."""
    t = index - 15
    if t < 0 or t >= 120:
        return 170.0
    return 80.0 + 90.0 * (1 + math.cos(2 * math.pi * (t % 40) / 40)) / 2


@register_backend("fake-pose")
class FakePose(Segmenter):
    """Reads the knee angle back from the frame: the synthetic video writes it as the
    brightness of a square, so the fake model returns one person with a matching pose."""

    def __init__(self, config: ModelConfig) -> None:
        self.device = "cpu"

    @property
    def class_names(self) -> dict[int, str]:
        return {0: "person"}

    def predict(self, frame: np.ndarray) -> sv.Detections:
        level = float(frame[100:140, 140:180].mean())
        angle = level / 255.0 * 180.0
        joints = pose_for_angle(angle, x0=160.0)
        detections = sv.Detections(
            xyxy=np.array([[100, 60, 220, 230]], dtype=np.float32),
            confidence=np.array([0.9], dtype=np.float32),
            class_id=np.array([0]),
        )
        detections.data[KEYPOINTS] = joints[None].astype(np.float32)
        return detections


def write_synthetic_video(path: Path) -> None:
    with VideoWriter(path, fps=FPS, crf=10) as writer:
        for index in range(FRAMES):
            frame = np.full((HEIGHT, WIDTH, 3), 30, dtype=np.uint8)
            frame[100:140, 140:180] = round(knee_angle_at(index) / 180.0 * 255.0)
            writer.write(frame)


def test_pipeline_end_to_end_with_fake_pose(tmp_path: Path):
    project = load_project_module("exercise-counter", "pipeline")
    source = tmp_path / "synthetic.mp4"
    write_synthetic_video(source)
    config = load_config(REPO_ROOT / "projects/exercise-counter/config.yaml",
                         project.ExerciseCounterConfig,
                         {"source": str(source), "output_dir": str(tmp_path / "out"),
                          "model.backend": "fake-pose", "exercise": "squat"})
    result = run_pipeline(project.ExerciseCounterPipeline(config), config.source,
                          config.output_dir)

    assert result.frames == FRAMES
    assert len(result.table) == 1
    row = result.table[0]
    assert row["reps"] == 3
    assert row["side"] == "left"
    assert row["deepest_deg"] == pytest.approx(80, abs=4)

    annotated = video_info(result.video_path)
    assert (annotated.width, annotated.height) == (WIDTH, HEIGHT)
    assert annotated.total_frames == FRAMES

    summary = json.loads(result.summary_path.read_text(encoding="utf-8"))
    assert summary["exercise"]["name"] == "squat"
    assert summary["total_reps"] == 3
    assert len(summary["reps"]) == 3
    assert summary["mean_rep_s"] == pytest.approx(1.2, abs=0.4)

    with result.table_path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert rows[0]["reps"] == "3"

    reps_path = result.extras["reps"]
    with reps_path.open(encoding="utf-8", newline="") as handle:
        reps = list(csv.DictReader(handle))
    assert [r["rep"] for r in reps] == ["1", "2", "3"]
    starts = [float(r["start_s"]) for r in reps]
    assert starts == sorted(starts)
    assert all(float(r["duration_s"]) > 0.5 for r in reps)


def test_no_person_still_writes_every_file(tmp_path: Path):
    project = load_project_module("exercise-counter", "pipeline")
    source = tmp_path / "empty.mp4"
    with VideoWriter(source, fps=FPS) as writer:
        for _ in range(10):
            writer.write(np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8))

    class NoOne(FakePose):
        def predict(self, frame: np.ndarray) -> sv.Detections:
            return sv.Detections.empty()

    config = load_config(REPO_ROOT / "projects/exercise-counter/config.yaml",
                         project.ExerciseCounterConfig,
                         {"source": str(source), "output_dir": str(tmp_path / "out")})
    result = run_pipeline(project.ExerciseCounterPipeline(config, segmenter=NoOne(config.model)),
                          source, config.output_dir)
    assert result.table == []
    assert result.extras["reps"].read_text(encoding="utf-8").startswith("person,rep,")


def test_app_angle_sliders_only_offer_valid_angles():
    import gradio as gr

    app = load_project_module("exercise-counter", "app")
    demo = app.build_demo()
    sliders = {block.label: block for block in demo.blocks.values()
               if isinstance(block, gr.Slider)}
    for label in ("Extended above (deg)", "Flexed below (deg)"):
        lowest = sliders[label].minimum
        assert lowest > 0     # the preset's angles must be > 0: no raw validation error
        app.DEFAULTS.with_preset(app.DEFAULTS.exercise, extended_angle=180, flexed_angle=lowest)
