"""Lifting posture: model-free tests of the angles, the view check, the bend rules, the time per
trunk band and the cut handling, plus one end-to-end run with a fake pose model on a synthetic
two-shot video (no network weights are loaded)."""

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

logic = load_project_module("lifting-posture", "logic")

FPS = 24.0


def body(trunk_deg: float = 0.0, knee_deg: float = 178.0, *, ratio: float = 0.05,
         x: float = 300.0, ground: float = 400.0, facing: int = -1, conf: float = 0.9,
         far_conf: float = 0.8) -> np.ndarray:
    """``(17, 3)`` COCO keypoints of a synthetic person seen from the side.

    The trunk (hip -> shoulder, 60 px) leans ``trunk_deg`` from vertical towards ``facing``
    (-1 = facing left); both legs bend to ``knee_deg``. ``ratio`` sets how far apart the two
    shoulders are horizontally, as a fraction of the trunk: about 0 from the side, 0.7 from the
    front. The left side is the near side (confidence ``conf``), the right one ``far_conf``.
    """
    half = math.radians((180.0 - knee_deg) / 2)
    ankle = np.array([0.0, 0.0])
    knee = ankle + 45.0 * np.array([facing * math.sin(half), math.cos(half)])
    hip = knee + 45.0 * np.array([-facing * math.sin(half), math.cos(half)])
    t = math.radians(trunk_deg)
    shoulder = hip + 60.0 * np.array([facing * math.sin(t), math.cos(t)])
    spread = np.array([ratio * 60.0 / 2, 0.0])
    hip_spread = spread      # hips as far apart as the shoulders: each side is parallel
    local = np.zeros((17, 2))
    local[0:5] = shoulder + np.array([facing * 8.0, 14.0])            # head
    local[5], local[6] = shoulder + spread, shoulder - spread
    local[7], local[8] = local[5] + [0, -25], local[6] + [0, -25]      # elbows
    local[9], local[10] = local[7] + [0, -25], local[8] + [0, -25]     # wrists
    local[11], local[12] = hip + hip_spread, hip - hip_spread
    local[13], local[14] = knee + hip_spread, knee - hip_spread
    local[15], local[16] = ankle + hip_spread, ankle - hip_spread
    joints = np.zeros((17, 3))
    joints[:, 0] = x + local[:, 0]
    joints[:, 1] = ground - local[:, 1]
    joints[:, 2] = conf
    joints[[6, 8, 10, 12, 14, 16], 2] = far_conf
    return joints


def box_of(joints: np.ndarray) -> np.ndarray:
    return np.array([joints[:, 0].min() - 10, joints[:, 1].min() - 10,
                     joints[:, 0].max() + 10, joints[:, 1].max() + 10])


# ---------------------------------------------------------------- angles and view


def test_trunk_angle_is_hip_to_shoulder_against_vertical():
    for angle in (0, 20, 45, 60, 90, 110):
        joints = body(angle)
        assert logic.trunk_angle(joints, "left") == pytest.approx(angle, abs=0.6)
    # Leaning the other way gives the same (unsigned) angle.
    assert logic.trunk_angle(body(50, facing=1), "left") == pytest.approx(50, abs=0.6)


def test_knee_angle_uses_the_straighter_confident_leg():
    joints = body(0, 120)
    assert logic.knee_angle(joints, 0.5) == pytest.approx(120, abs=0.5)
    walking = joints.copy()
    walking[[11, 13, 15], :2] = [[300, 310], [300, 355], [300, 400]]   # left leg straight
    assert logic.knee_angle(walking, 0.5) == pytest.approx(180, abs=0.5)
    hidden = joints.copy()
    hidden[[13, 14], 2] = 0.1
    assert logic.knee_angle(hidden, 0.5) is None


def test_select_side_prefers_the_confident_side_and_is_sticky():
    joints = body(40)               # left 0.9, right 0.8
    assert logic.select_side(joints, 0.5) == "left"
    joints[[6, 12], 2] = 0.93       # right slightly better: keep the previous side
    assert logic.select_side(joints, 0.5, previous="left") == "left"
    joints[[6, 12], 2] = 0.99       # right clearly better
    assert logic.select_side(joints, 0.5, previous="left") == "right"
    joints[[5, 6, 11, 12], 2] = 0.2
    assert logic.select_side(joints, 0.5) is None


def test_shoulder_ratio_and_view_classes():
    side = logic.shoulder_ratio(body(0, ratio=0.05))
    three_quarter = logic.shoulder_ratio(body(0, ratio=0.45))
    frontal = logic.shoulder_ratio(body(0, ratio=0.7))
    assert side == pytest.approx(0.05, abs=0.01)
    assert frontal == pytest.approx(0.7, abs=0.01)
    view = logic.classify_view
    assert view(side) is logic.View.SIDE
    assert view(three_quarter) is logic.View.THREE_QUARTER
    assert view(frontal) is logic.View.FRONTAL
    assert view(None) is logic.View.UNKNOWN
    # Hysteresis: 0.55 does not start a frontal view, but does not end one either.
    assert view(0.55, logic.View.SIDE) is logic.View.THREE_QUARTER
    assert view(0.55, logic.View.FRONTAL) is logic.View.FRONTAL
    assert view(0.50, logic.View.FRONTAL) is logic.View.THREE_QUARTER
    hidden = body(0)
    hidden[5, 2] = 0.1
    assert logic.shoulder_ratio(hidden) is None


def test_bands_and_bend_classes():
    assert [logic.trunk_band(a) for a in (0, 19.9, 20, 60, 60.1, 120)] == [0, 0, 1, 1, 2, 2]
    assert logic.band_names() == ("0-20", "20-60", "over_60")
    classify = logic.classify_bend
    assert classify(150) is logic.BendClass.BENT_BACK
    assert classify(135) is logic.BendClass.BENT_BACK
    assert classify(134) is logic.BendClass.SEMI_SQUAT
    assert classify(90) is logic.BendClass.BENT_KNEES
    assert classify(None) is logic.BendClass.UNKNOWN


def test_smoother_window_follows_the_video_clock():
    smoother = logic.Smoother(3)
    assert smoother.update(10, 0) == 10
    assert smoother.update(50, 1) == 30
    assert smoother.update(12, 2) == 12
    assert smoother.update(14, 9) == 14       # frames 0-2 are out of the window


# ---------------------------------------------------------------- bends


def run_bends(series, settings=None, fps=FPS, step=1):
    """Feed ``[(trunk, knee), ...]`` (one per frame) to a BendDetector; every ``step``-th."""
    detector = logic.BendDetector(1, fps, settings or logic.BendSettings())
    for index in range(0, len(series), step):
        trunk, knee = series[index]
        if trunk is None:
            detector.idle(index)
        else:
            detector.update(logic.Sample(index, trunk, knee, logic.View.SIDE, step))
    detector.finish()
    return detector


def ramp(low, high, frames):
    return list(np.linspace(low, high, frames))


def test_one_stoop_gives_one_bent_back_bend_with_peak_and_risky_time():
    trunk = [5] * 12 + ramp(5, 80, 12) + [80] * 24 + ramp(80, 5, 12) + [5] * 12
    series = [(t, 150.0) for t in trunk]
    detector = run_bends(series)
    [bend] = detector.bends
    assert bend.kind is logic.BendClass.BENT_BACK
    assert bend.peak_trunk == pytest.approx(80)
    assert bend.knee_at_deepest == pytest.approx(150)
    over_60 = sum(1 for t in trunk if t > 60)
    assert bend.over_60_frames == over_60 and bend.risky_frames == over_60
    assert 12 < bend.start_frame < 24 and 48 < bend.end_frame < 60


def test_class_comes_from_the_knee_at_the_deepest_point_not_the_lowest_knee():
    # A step with a bent knee as the bend starts, then a deep stoop with straight knees:
    # the minimum knee (105) would say semi-squat; the deepest point says bent back.
    series = [(5, 178)] * 10 + [(30, 105)] * 4 + [(t, 150) for t in ramp(40, 85, 10)] \
        + [(85, 150)] * 10 + [(t, 170) for t in ramp(85, 5, 10)] + [(5, 178)] * 10
    [bend] = run_bends(series).bends
    assert bend.knee_at_deepest == pytest.approx(150)
    assert bend.kind is logic.BendClass.BENT_BACK


def test_a_squat_with_an_upright_trunk_is_a_bent_knees_bend():
    knees = [178] * 10 + ramp(178, 60, 15) + [60] * 10 + ramp(60, 178, 15) + [178] * 10
    series = [(15.0, k) for k in knees]
    [bend] = run_bends(series).bends
    assert bend.kind is logic.BendClass.BENT_KNEES
    assert bend.knee_at_deepest == pytest.approx(60)
    assert bend.risky_frames == 0


def test_short_blips_are_dropped_and_close_bends_merge():
    blip = [(5, 178)] * 10 + [(40, 178)] * 3 + [(5, 178)] * 10           # 3 frames < 0.3 s
    detector = run_bends(blip)
    assert detector.bends == [] and detector.dropped == 1
    # Two dips 4 frames apart (< merge_seconds 0.3 s = 7 frames): one bend.
    two = [(5, 178)] * 10 + [(50, 160)] * 10 + [(10, 178)] * 4 + [(50, 160)] * 10 \
        + [(5, 178)] * 20
    assert len(run_bends(two).bends) == 1
    # Twenty frames apart: two bends.
    apart = [(5, 178)] * 10 + [(50, 160)] * 10 + [(10, 178)] * 20 + [(50, 160)] * 10 \
        + [(5, 178)] * 20
    assert len(run_bends(apart).bends) == 2


def test_hysteresis_keeps_a_bend_open_between_the_two_thresholds():
    # 30 starts a bend, it only ends under 25: values of 27-28 keep it going.
    series = [(5, 178)] * 10 + [(32, 178)] * 5 + [(27, 178)] * 20 + [(28, 178)] * 5 \
        + [(5, 178)] * 10
    [bend] = run_bends(series).bends
    assert bend.end_frame - bend.start_frame + 1 == 30


def test_a_long_gap_ends_the_bend():
    series = [(5, 178)] * 10 + [(70, 150)] * 12 + [(None, None)] * 30 + [(70, 150)] * 12 \
        + [(5, 178)] * 10
    detector = run_bends(series)
    assert len(detector.bends) == 2


def test_bends_are_the_same_when_a_live_source_skips_frames():
    trunk = [5] * 24 + ramp(5, 80, 12) + [80] * 24 + ramp(80, 5, 12) + [5] * 24
    series = [(t, 150.0) for t in trunk]
    full = run_bends(series).bends[0]
    skipped = run_bends(series, step=3).bends[0]
    assert skipped.kind is full.kind
    assert abs(skipped.start_s - full.start_s) <= 3 / FPS
    assert abs(skipped.duration_s - full.duration_s) <= 4 / FPS
    assert abs(skipped.over_60_frames - full.over_60_frames) <= 3


def test_bend_settings_reject_thresholds_in_the_wrong_order():
    with pytest.raises(ValueError):
        logic.BendSettings(enter_trunk_deg=20, exit_trunk_deg=25)
    with pytest.raises(ValueError):
        logic.BendSettings(straight_knee_deg=90, bent_knee_deg=100)


# ---------------------------------------------------------------- analytics


def feed(analytics, frames, track=1, start=0, step=1):
    """``frames`` is a list of keypoint arrays (None = the person is not detected)."""
    for offset in range(0, len(frames), step):
        joints = frames[offset]
        index = start + offset
        if joints is None:
            analytics.update([], np.zeros((0, 17, 3)), index)
        else:
            analytics.update([track], joints[None], index)


def lift_frames(frontal_at=()):
    """2 s upright, a 1.5 s stoop to 80 degrees, 2 s upright; frontal on the given frames."""
    trunk = [5] * 48 + ramp(5, 80, 12) + [80] * 12 + ramp(80, 5, 12) + [5] * 48
    return [body(t, 150, ratio=0.7 if i in frontal_at else 0.05) for i, t in enumerate(trunk)]


def test_analytics_band_times_add_up_and_the_lift_is_found():
    analytics = logic.PostureAnalytics(FPS)
    frames = lift_frames()
    feed(analytics, frames)
    analytics.finish()
    [row] = analytics.table()
    measured = row["trunk_0-20_s"] + row["trunk_20-60_s"] + row["trunk_over_60_s"]
    assert measured == pytest.approx(len(frames) / FPS, abs=0.05)
    assert row["bends"] == 1 and row["bent_back"] == 1
    assert row["trunk_over_60_s"] > 0.5 and row["risky_s"] == row["trunk_over_60_s"]
    assert row["frontal_s"] == 0
    [bend] = analytics.bend_rows()
    assert bend["class"] == "bent_back" and bend["peak_trunk_deg"] == pytest.approx(80, abs=1)
    rows = analytics.angle_rows()
    assert len(rows) == len(frames) and set(rows[0]) == set(logic.ANGLE_COLUMNS)


def test_a_frontal_view_reports_no_angle_and_counts_as_frontal_time():
    frontal = set(range(100, 132))
    analytics = logic.PostureAnalytics(FPS)
    feed(analytics, lift_frames(frontal_at=frontal))
    analytics.finish()
    [row] = analytics.table()
    assert row["frontal_s"] == pytest.approx(len(frontal) / FPS, abs=0.25)
    rows = analytics.angle_rows()
    frontal_rows = [r for r in rows if r["view"] == "frontal"]
    assert frontal_rows and all(r["trunk_deg"] is None and r["knee_deg"] is None
                                for r in frontal_rows)


def test_a_bend_seen_only_from_the_front_is_not_reported():
    analytics = logic.PostureAnalytics(FPS)
    frames = lift_frames(frontal_at=set(range(40, 90)))
    feed(analytics, frames)
    analytics.finish()
    assert analytics.bend_rows() == []


def test_a_cut_starts_a_new_person_even_with_the_same_track_id():
    analytics = logic.PostureAnalytics(FPS)
    frames = lift_frames()
    feed(analytics, frames, track=1)
    analytics.cut(len(frames))
    feed(analytics, frames, track=1, start=len(frames))
    analytics.finish()
    table = analytics.table()
    assert [row["person"] for row in table] == [1, 2]
    assert [row["shot"] for row in table] == [1, 2]
    assert [row["bends"] for row in table] == [1, 1]
    summary = analytics.summary()
    assert summary["total_bends"] == 2 and summary["cuts_s"] == [round(len(frames) / FPS, 2)]


def test_a_bend_open_at_the_cut_is_closed_there():
    analytics = logic.PostureAnalytics(FPS)
    frames = lift_frames()[:66]                  # ends in the middle of the stoop
    feed(analytics, frames)
    analytics.cut(len(frames))
    feed(analytics, lift_frames()[:20], start=len(frames))
    analytics.finish()
    [bend] = analytics.bend_rows()
    assert bend["person"] == 1 and bend["end_frame"] == len(frames) - 1


def test_band_times_are_the_same_when_a_live_source_skips_frames():
    frames = lift_frames()
    full = logic.PostureAnalytics(FPS)
    feed(full, frames)
    full.finish()
    skipped = logic.PostureAnalytics(FPS)
    feed(skipped, frames, step=3)
    skipped.finish()
    [a], [b] = full.table(), skipped.table()
    for key in ("trunk_0-20_s", "trunk_20-60_s", "trunk_over_60_s", "seen_s"):
        assert b[key] == pytest.approx(a[key], abs=4 / FPS)
    assert b["bends"] == a["bends"] == 1


def test_short_tracks_without_a_bend_are_not_reported():
    analytics = logic.PostureAnalytics(FPS)
    feed(analytics, [body(5)] * 10, track=7)
    analytics.finish()
    assert analytics.table() == []


def test_cut_detector():
    detector = logic.CutDetector(0.1)
    dark = np.full((72, 128, 3), 40, dtype=np.uint8)
    moved = dark.copy()
    moved[:20, :20] = 255                        # something moves: part of the picture
    bright = np.full((72, 128, 3), 200, dtype=np.uint8)
    assert [detector.update(f) for f in (dark, dark, moved, bright, bright)] == \
        [False, False, False, True, False]
    assert logic.CutDetector(None).update(bright) is False


# ---------------------------------------------------------------- end to end

WIDTH, HEIGHT = 480, 320
FRAMES = 150
CUT = 75


def trunk_at(index: int) -> float:
    """Each shot: upright, a stoop to 80 degrees, upright again."""
    local = index % CUT
    if 20 <= local < 32:
        return 5 + (local - 20) / 12 * 75
    if 32 <= local < 44:
        return 80.0
    if 44 <= local < 56:
        return 80 - (local - 44) / 12 * 75
    return 5.0


@register_backend("fake-lifting-pose")
class FakePose(Segmenter):
    """Reads the trunk angle back from the frame (the brightness of a square) and returns one
    person seen from the side, bent by that angle with nearly straight knees."""

    def __init__(self, config: ModelConfig) -> None:
        self.device = "cpu"

    @property
    def class_names(self) -> dict[int, str]:
        return {0: "person"}

    def predict(self, frame: np.ndarray) -> sv.Detections:
        level = float(frame[10:40, 10:40].mean())
        joints = body(level / 255.0 * 180.0, 150.0, x=240.0, ground=300.0)
        detections = sv.Detections(
            xyxy=box_of(joints)[None].astype(np.float32),
            confidence=np.array([0.9], dtype=np.float32),
            class_id=np.array([0]),
        )
        detections.data[KEYPOINTS] = joints[None].astype(np.float32)
        return detections


def write_synthetic_video(path: Path) -> None:
    with VideoWriter(path, fps=FPS, crf=10) as writer:
        for index in range(FRAMES):
            background = 30 if index < CUT else 170     # the second shot looks different
            frame = np.full((HEIGHT, WIDTH, 3), background, dtype=np.uint8)
            frame[10:40, 10:40] = round(trunk_at(index) / 180.0 * 255.0)
            writer.write(frame)


def test_pipeline_end_to_end_with_fake_pose(tmp_path: Path):
    project = load_project_module("lifting-posture", "pipeline")
    source = tmp_path / "synthetic.mp4"
    write_synthetic_video(source)
    config = load_config(REPO_ROOT / "projects/lifting-posture/config.yaml",
                         project.LiftingPostureConfig,
                         {"source": str(source), "output_dir": str(tmp_path / "out"),
                          "model.backend": "fake-lifting-pose"})
    result = run_pipeline(project.LiftingPosturePipeline(config), config.source,
                          config.output_dir)

    assert result.frames == FRAMES
    assert [row["shot"] for row in result.table] == [1, 2]
    assert all(row["bends"] == 1 and row["bent_back"] == 1 for row in result.table)

    annotated = video_info(result.video_path)
    assert (annotated.width, annotated.height) == (WIDTH, HEIGHT)
    assert annotated.total_frames == FRAMES

    summary = json.loads(result.summary_path.read_text(encoding="utf-8"))
    assert summary["total_bends"] == 2 and summary["cuts_s"] == [round(CUT / FPS, 2)]
    assert summary["risky_s"] > 0 and "not a medical" in summary["note"]

    with result.extras["bends"].open(encoding="utf-8", newline="") as handle:
        bends = list(csv.DictReader(handle))
    assert [b["class"] for b in bends] == ["bent_back", "bent_back"]
    # the angle travels as a grey level through H.264: a few degrees of slack
    assert float(bends[0]["peak_trunk_deg"]) == pytest.approx(80, abs=4)
    with result.extras["angles"].open(encoding="utf-8", newline="") as handle:
        angles = list(csv.DictReader(handle))
    assert len(angles) >= FRAMES - 5
    assert result.extras["chart"].exists()


def test_default_config_loads():
    project = load_project_module("lifting-posture", "pipeline")
    config = load_config(REPO_ROOT / "projects/lifting-posture/config.yaml",
                         project.LiftingPostureConfig)
    assert config.model.weights == "yolo26m-pose.pt"
    assert config.posture.straight_knee_deg == 135
    assert config.posture.band_edges == (20.0, 60.0)
