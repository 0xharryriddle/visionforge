"""Fall detection: model-free tests of the features, the posture rule, the state machine and
the track linking, plus one end-to-end run with a fake pose model on a synthetic video (no
network weights are loaded)."""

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

logic = load_project_module("fall-detection", "logic")

FPS = 25.0

# A standing body in local coordinates: x to the right, y UP, feet at the origin, 170 px tall.
# COCO order: nose, eyes, ears, shoulders, elbows, wrists, hips, knees, ankles (left first).
_STANDING = np.array([
    [0, 160], [-4, 164], [4, 164], [-8, 162], [8, 162],         # head
    [-18, 140], [18, 140], [-22, 112], [22, 112], [-24, 86], [24, 86],   # arms
    [-10, 90], [10, 90], [-10, 46], [10, 46], [-10, 4], [10, 4],         # legs
], dtype=float)


def body(angle_deg: float = 0.0, *, x: float = 300.0, ground: float = 400.0,
         knee: float = 180.0, bow_deg: float = 0.0, conf: float = 0.9, scale: float = 1.0,
         ankle_conf: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """``(box, keypoints)`` of a synthetic person.

    ``angle_deg`` tips the whole body over around the feet (0 upright, 90 lying); ``knee``
    folds both legs to that hip-knee-ankle angle with the torso upright (60 = deep crouch /
    sitting on the heels): the knees move forward, the hips and everything above drop.
    ``bow_deg`` then tips the upper body forward around the hips (a bow); with
    ``angle_deg=90, bow_deg=-90`` the person sits on the floor with the legs out in front.
    ``ankle_conf`` overrides the ankles' confidence (the model often misses folded ankles).
    """
    local = _STANDING.copy()
    half = math.radians((180.0 - knee) / 2)
    for hip, knee_joint, ankle in ((11, 13, 15), (12, 14, 16)):
        a = local[ankle]
        local[knee_joint] = a + 42.0 * np.array([math.sin(half), math.cos(half)])
        local[hip] = local[knee_joint] + 44.0 * np.array([-math.sin(half), math.cos(half)])
    drop = 86.0 * (1 - math.cos(half))
    local[:11, 1] -= drop                          # head, arms and shoulders come down too
    if bow_deg:
        pivot = local[[11, 12]].mean(axis=0)
        b = math.radians(bow_deg)
        bow = np.array([[math.cos(b), math.sin(b)], [-math.sin(b), math.cos(b)]])
        local[:11] = (local[:11] - pivot) @ bow.T + pivot
    local *= scale
    theta = math.radians(angle_deg)
    rotation = np.array([[math.cos(theta), math.sin(theta)],
                         [-math.sin(theta), math.cos(theta)]])
    rotated = local @ rotation.T
    image = np.column_stack([x + rotated[:, 0], ground - rotated[:, 1]])
    keypoints = np.column_stack([image, np.full(17, conf)])
    if ankle_conf is not None:
        keypoints[[15, 16], 2] = ankle_conf
    margin = 6.0 * scale
    box = np.array([image[:, 0].min() - margin, image[:, 1].min() - margin,
                    image[:, 0].max() + margin, image[:, 1].max() + margin])
    return box, keypoints


def run(analytics, frames, tracker_id: int = 1, start: int = 0):
    """Feed ``frames`` - a list of ``body(...)`` results or ``None`` (not detected)."""
    for offset, item in enumerate(frames):
        if item is None:
            analytics.update([], np.zeros((0, 4)), np.zeros((0, 17, 3)), start + offset)
        else:
            box, keypoints = item
            analytics.update([tracker_id], box[None], keypoints[None], start + offset)
    return start + len(frames)


def hold(seconds: float, **pose) -> list:
    return [body(**pose)] * round(seconds * FPS)


def ramp(seconds: float, key: str, a: float, b: float, **pose) -> list:
    n = max(1, round(seconds * FPS))
    return [body(**{**pose, key: float(v)}) for v in np.linspace(a, b, n)]


def analytics(**options):
    return logic.FallAnalytics(FPS, **options)


# ---------------------------------------------------------------- features


def test_torso_angle_from_vertical():
    _, upright = body(0)
    _, lying = body(90)
    _, tipped = body(45)
    assert logic.torso_angle(upright, 0.5) == pytest.approx(0, abs=1e-6)
    assert logic.torso_angle(lying, 0.5) == pytest.approx(90, abs=1e-6)
    assert logic.torso_angle(tipped, 0.5) == pytest.approx(45, abs=1e-6)
    _, upside_down = body(180)
    assert logic.torso_angle(upside_down, 0.5) == pytest.approx(180, abs=1e-6)


def test_torso_angle_uses_one_side_or_gives_up():
    _, joints = body(90)
    joints[[6, 12], 2] = 0.1                  # right shoulder and hip hidden
    # one side only: shoulders are wider than hips, so the line leans by about 10 degrees
    assert logic.torso_angle(joints, 0.5) == pytest.approx(90, abs=12)
    joints[5, 2] = 0.1                        # no shoulder left
    assert logic.torso_angle(joints, 0.5) is None
    _, end_on = body(0)
    end_on[[5, 6], :2] = end_on[[11, 12], :2] + [0.5, -1.0]   # torso seen end-on: 1 px long
    assert logic.torso_angle(end_on, 0.5) is None


def test_measure_box_features():
    box, joints = body(0)
    features = logic.measure(box, joints, 0.5, standing_height=float(box[3] - box[1]))
    assert features.aspect < 0.5
    assert features.height_ratio == pytest.approx(1.0)
    box, joints = body(90)
    features = logic.measure(box, joints, 0.5, standing_height=182.0)
    assert features.aspect > 2.0 and features.height_ratio < 0.4
    assert logic.measure(box, joints, 0.5).height_ratio is None   # no standing height yet


def test_posture_votes_and_names_the_signal():
    thresholds = logic.PostureThresholds()
    up = logic.measure(*body(0), 0.5, standing_height=182.0)
    assert logic.classify_posture(up, thresholds) == (logic.Posture.UP, "torso")
    lying = logic.measure(*body(90), 0.5, standing_height=182.0)
    posture, signal = logic.classify_posture(lying, thresholds)
    assert posture is logic.Posture.DOWN and signal == "torso+aspect"
    with_height = logic.PostureThresholds(use_height=True)
    assert logic.classify_posture(lying, with_height) == (logic.Posture.DOWN,
                                                          "torso+aspect+height")
    crouch = logic.measure(*body(0, knee=60.0), 0.5, standing_height=182.0)
    assert crouch.knee_deg == pytest.approx(60, abs=1)
    assert logic.classify_posture(crouch, thresholds) == (logic.Posture.LOW, "legs")
    # A standing person with the arms stretched out has a wide box: the torso overrules it.
    box, joints = body(0)
    wide = logic.Features(torso_deg=5.0, aspect=1.4, box_height=100.0, centre=(0.0, 0.0),
                          knee_deg=175.0)
    assert logic.classify_posture(wide, thresholds) == (logic.Posture.UP, "torso")
    box, joints = body(90)
    joints[:, 2] = 0.1                         # no joints: the box decides alone
    posture, signal = logic.classify_posture(logic.measure(box, joints, 0.5), thresholds)
    assert (posture, signal) == (logic.Posture.DOWN, "aspect")
    box, joints = body(0)
    joints[:, 2] = 0.1
    assert logic.classify_posture(logic.measure(box, joints, 0.5), thresholds) == \
        (logic.Posture.UP, "box")


def test_thresholds_must_be_ordered():
    with pytest.raises(ValueError):
        logic.PostureThresholds(torso_up_deg=70)
    with pytest.raises(ValueError):
        logic.PostureThresholds(aspect_up=1.5)
    with pytest.raises(ValueError):
        logic.PostureThresholds(height_down=0.9)


def test_standing_reference_is_a_windowed_median():
    reference = logic.StandingReference(window=5)
    assert reference.height is None
    for index, height in enumerate([100, 100, 300, 100, 100]):
        reference.update(height, index)
    assert reference.height == 100
    for index in range(5, 10):
        reference.update(150, index)
    assert reference.height == 150             # the old heights left the window


# ---------------------------------------------------------------- scenarios


def test_fast_fall_lying_still_and_getting_up():
    tracker = analytics(alert_seconds=2.0)
    frames = (hold(1.0) + ramp(0.5, "angle_deg", 0, 90) + hold(3.0, angle_deg=90)
              + ramp(1.5, "angle_deg", 90, 0) + hold(1.0))
    run(tracker, frames)
    tracker.finish()
    [event] = tracker.event_rows()
    assert event["kind"] == "fall"
    assert event["descent_s"] <= 1.0
    assert event["recovered"] and event["status"] == "recovered"
    assert 3.0 <= event["time_down_s"] <= 4.5
    assert event["alert"] and event["alert_s"] == pytest.approx(event["down_s"] + 2.0, abs=0.05)
    assert event["signal"]                      # which signal(s) said "down"
    assert event["drop"] > 0.2                  # the hips came down (in body heights)
    assert not event["linked"]
    summary = tracker.summary()
    assert (summary["falls"], summary["got_down"], summary["recovered"]) == (1, 0, 1)
    # Confirmed on the ground during the 0.5 s fall, not after it.
    assert 1.0 < event["down_s"] <= 1.5


def test_slow_lying_down_is_got_down_not_a_fall():
    tracker = analytics()
    frames = (hold(1.0) + ramp(1.5, "knee", 180.0, 60.0)              # kneel / crouch
              + ramp(2.0, "angle_deg", 0, 90, knee=60.0)            # then lie down slowly
              + hold(2.0, angle_deg=90, knee=60.0))
    run(tracker, frames)
    tracker.finish()
    [event] = tracker.event_rows()
    assert event["kind"] == "got_down"
    assert event["descent_s"] > 1.0
    assert not event["recovered"] and event["status"] == "down_at_end"
    assert not event["alert"] or event["time_down_s"] >= 3.0


def test_sitting_or_crouching_is_no_event():
    tracker = analytics()
    frames = (hold(1.0) + ramp(1.0, "knee", 180.0, 60.0) + hold(3.0, knee=60.0)
              + ramp(1.0, "knee", 60.0, 180.0) + hold(1.0))
    run(tracker, frames)
    tracker.finish()
    assert tracker.event_rows() == []
    states = {row["state"] for row in tracker.signal_rows()}
    assert {"upright", "low"} <= states and "down" not in states


def test_lying_still_raises_the_alert_and_stays_down_at_the_end():
    tracker = analytics(alert_seconds=3.0)
    run(tracker, hold(1.0) + ramp(0.4, "angle_deg", 0, 85) + hold(5.0, angle_deg=85))
    tracker.finish()
    [event] = tracker.event_rows()
    assert event["kind"] == "fall" and event["alert"]
    assert event["status"] == "down_at_end"
    assert event["time_down_s"] == pytest.approx(5.0, abs=0.4)


def test_short_dip_and_one_frame_glitch_do_not_open_an_event():
    tracker = analytics()
    glitch = [body(90)]                         # a single frame "lying": keypoint glitch
    run(tracker, hold(1.0) + glitch + hold(1.0) + ramp(0.3, "angle_deg", 0, 50)
        + ramp(0.3, "angle_deg", 50, 0) + hold(1.0))   # a deep bow, not reaching 60
    tracker.finish()
    assert tracker.event_rows() == []


def test_fast_bow_from_kneeling_is_got_down_not_a_fall():
    # Kneeling upright, ankles not found (as on the real clip): the pose reads as upright.
    # A quick deep bow tips the torso past 60 degrees, but the hips stay on the heels.
    tracker = analytics()
    kneel = {"knee": 40.0, "ankle_conf": 0.1}
    frames = (hold(1.5, **kneel) + ramp(0.5, "bow_deg", 0, 85, **kneel)
              + hold(1.5, bow_deg=85, **kneel) + ramp(0.5, "bow_deg", 85, 0, **kneel)
              + hold(1.0, **kneel))
    run(tracker, frames)
    tracker.finish()
    [event] = tracker.event_rows()
    assert event["kind"] == "got_down" and event["descent_s"] <= 1.0
    assert event["drop"] < 0.05
    assert event["recovered"] and not event["alert"]


def test_sitting_up_ends_the_time_on_the_ground_and_standing_marks_recovered():
    tracker = analytics(alert_seconds=3.0)
    frames = (hold(1.0) + ramp(0.5, "angle_deg", 0, 90) + hold(1.5, angle_deg=90)
              + ramp(0.5, "bow_deg", 0, -90, angle_deg=90)          # sits up, legs out
              + hold(4.0, angle_deg=90, bow_deg=-90))
    end = run(tracker, frames)
    [event] = tracker.event_rows()
    assert event["kind"] == "fall" and event["status"] == "sat_up"
    assert not event["alert"]                   # sat up after 2 s: no "down > 3 s" alert
    assert event["time_down_s"] == pytest.approx(2.0, abs=0.4)
    assert not event["recovered"]
    run(tracker, hold(1.0), start=end)          # stands up later
    tracker.finish()
    [event] = tracker.event_rows()
    assert event["recovered"] and event["status"] == "recovered"
    assert event["time_down_s"] == pytest.approx(2.0, abs=0.4)


def test_person_entering_already_on_the_ground_is_found_down():
    tracker = analytics(alert_seconds=1.0)
    run(tracker, hold(2.0, angle_deg=90) + ramp(1.5, "angle_deg", 90, 0) + hold(1.0))
    tracker.finish()
    [event] = tracker.event_rows()
    assert event["kind"] == "found_down"
    assert event["descent_s"] is None and event["drop"] is None
    assert event["recovered"] and event["alert"]
    assert tracker.summary()["falls"] == 0


def test_missing_joints_fall_back_to_the_box():
    tracker = analytics()
    frames = hold(1.0) + ramp(0.5, "angle_deg", 0, 90) + hold(2.0, angle_deg=90)
    blind = []
    for box, joints in frames:
        joints = joints.copy()
        joints[:, 2] = 0.05                     # the model placed no confident joint
        blind.append((box, joints))
    run(tracker, blind)
    tracker.finish()
    [event] = tracker.event_rows()
    assert event["kind"] == "fall"
    assert "torso" not in event["signal"]
    assert tracker.table()[0]["torso_share"] == 0


def test_broken_track_is_linked_back_and_the_fall_is_kept():
    tracker = analytics()
    end = run(tracker, hold(1.0) + ramp(0.3, "angle_deg", 0, 40), tracker_id=1)
    end = run(tracker, [None] * 5, start=end)               # lost mid-fall for 0.2 s
    run(tracker, hold(2.0, angle_deg=90, x=330.0), tracker_id=7, start=end)  # new id, on floor
    tracker.finish()
    [event] = tracker.event_rows()
    assert event["kind"] == "fall" and event["linked"]
    assert event["tracks"] == "1 7"
    assert tracker.summary()["track_links"] == 1
    assert [row["person"] for row in tracker.table()] == [1]
    link = tracker.links[0]
    assert (link.old_track, link.new_track, link.gap_frames) == (1, 7, 6)


def test_old_track_number_coming_back_is_someone_else():
    # Track 1 falls, breaks, and is continued by track 7 on the ground. Then the tracker puts
    # number 1 on the person kneeling next to them: that must not move person 1.
    tracker = analytics()
    end = run(tracker, hold(1.0) + ramp(0.3, "angle_deg", 0, 60), tracker_id=1)
    end = run(tracker, [None] * 3, start=end)
    lying, kneeling = body(90, x=330.0), body(0, x=200.0, knee=60.0)
    for index in range(end, end + 100):
        ids = [7] if index < end + 25 else [7, 1]
        pairs = [lying] if index < end + 25 else [lying, kneeling]
        tracker.update(ids, np.stack([p[0] for p in pairs]), np.stack([p[1] for p in pairs]),
                       index)
    tracker.finish()
    [event] = [row for row in tracker.event_rows() if row["person"] == 1]
    assert event["kind"] == "fall" and event["status"] == "down_at_end" and event["alert"]
    assert len(tracker.people) == 2 and tracker.person_of(1) == 2


def test_old_track_number_swapped_back_rejoins_its_person():
    # Track 1 lies on the floor, drops out, and is continued by track 7; then the tracker
    # swaps back - track 7 is gone and track 1 is on the same body again.
    tracker = analytics()
    end = run(tracker, hold(1.0) + ramp(0.3, "angle_deg", 0, 90) + hold(1.0, angle_deg=90),
              tracker_id=1)
    end = run(tracker, [None] * 3, start=end)
    end = run(tracker, hold(1.0, angle_deg=90, x=310.0), tracker_id=7, start=end)
    run(tracker, hold(3.0, angle_deg=90, x=310.0), tracker_id=1, start=end)
    tracker.finish()
    [event] = tracker.event_rows()
    assert event["kind"] == "fall" and event["alert"] and event["tracks"] == "1 7"
    assert len(tracker.people) == 1


def test_kneeling_partner_does_not_continue_someone_lying():
    # Track 1 lies on the floor and drops out; a new track starts next to them, kneeling.
    tracker = analytics()
    end = run(tracker, hold(1.0) + ramp(0.3, "angle_deg", 0, 90) + hold(1.0, angle_deg=90),
              tracker_id=1)
    end = run(tracker, [None] * 3, start=end)
    run(tracker, hold(1.0, x=340.0, knee=60.0), tracker_id=2, start=end)
    assert tracker.links == [] and len(tracker.people) == 2


def test_new_track_far_away_or_upright_is_not_linked():
    tracker = analytics()
    end = run(tracker, hold(1.0), tracker_id=1)
    end = run(tracker, [None] * 3, start=end)
    run(tracker, hold(1.0, angle_deg=90, x=900.0), tracker_id=2, start=end)   # far away
    tracker.finish()
    assert tracker.links == []
    assert [row["kind"] for row in tracker.event_rows()] == ["found_down"]

    tracker = analytics()
    end = run(tracker, hold(1.0), tracker_id=1)
    end = run(tracker, [None] * 3, start=end)
    run(tracker, hold(1.0, x=320.0), tracker_id=2, start=end)   # someone upright, close by
    assert tracker.links == [] and len(tracker.people) == 2

    tracker = analytics(link_seconds=1.0)
    end = run(tracker, hold(1.0), tracker_id=1)
    end = run(tracker, [None] * 40, start=end)                   # 1.6 s: too long a gap
    run(tracker, hold(1.0, angle_deg=90), tracker_id=2, start=end)
    assert tracker.links == []


def test_track_lost_on_the_ground_is_reported_lost():
    tracker = analytics(lost_seconds=1.0)
    end = run(tracker, hold(1.0) + ramp(0.4, "angle_deg", 0, 90) + hold(1.0, angle_deg=90))
    run(tracker, [None] * 50, start=end)
    tracker.finish()
    [event] = tracker.event_rows()
    assert event["status"] == "lost" and not event["recovered"]
    assert event["time_down_s"] == pytest.approx(1.0, abs=0.3)


def test_person_down_then_unseen_is_closed_as_lost_while_running():
    # Person 1 falls and lies; then they get up and the tracker gives them a new number
    # (upright: not linked). The old event must not stay open (live banner) until finish().
    tracker = analytics(lost_seconds=1.0, link_seconds=1.0)
    end = run(tracker, hold(1.0) + ramp(0.4, "angle_deg", 0, 90) + hold(4.0, angle_deg=90))
    last_seen = end - 1
    end = run(tracker, hold(1.5, x=320.0), tracker_id=2, start=end)    # > 1 s unseen
    assert len(tracker.people) == 2
    machine = tracker.people[1].machine
    assert machine.event is None and machine.down_seconds(end) == 0
    [event] = tracker.event_rows()
    assert event["status"] == "lost" and event["alert"]
    assert event["end_s"] == pytest.approx(last_seen / FPS)
    # The swapped-back old number lying again starts over instead of crashing.
    run(tracker, hold(1.0, angle_deg=90), tracker_id=1, start=end)
    tracker.finish()
    assert [row["status"] for row in tracker.event_rows()] == ["lost", "down_at_end"]


def test_two_people_are_independent():
    tracker = analytics()
    a = hold(1.0) + ramp(0.5, "angle_deg", 0, 90) + hold(2.0, angle_deg=90)
    b = hold(1.0, x=800.0) + ramp(2.5, "knee", 180.0, 60.0, x=800.0)
    for index, (pa, pb) in enumerate(zip(a, b, strict=True)):
        tracker.update([1, 2], np.stack([pa[0], pb[0]]), np.stack([pa[1], pb[1]]), index)
    tracker.finish()
    rows = {row["person"]: row for row in tracker.table()}
    assert rows[1]["falls"] == 1 and rows[2]["falls"] == 0 and rows[2]["got_down"] == 0
    signal_rows = tracker.signal_rows()
    assert len(signal_rows) == 2 * len(a) and set(signal_rows[0]) == set(logic.SIGNAL_COLUMNS)
    assert set(tracker.event_rows()[0]) == set(logic.EVENT_COLUMNS)


def test_skipped_frames_keep_the_video_clock():
    """A live source skips frames: the descent time still follows ``index / fps``."""
    every, sparse = analytics(), analytics()
    frames = (hold(1.0) + ramp(1.2, "knee", 180.0, 60.0)
              + ramp(1.2, "angle_deg", 0, 90, knee=60.0) + hold(2.0, angle_deg=90))
    run(every, frames)
    for index, (box, joints) in enumerate(frames):
        if index % 3 == 0:
            sparse.update([1], box[None], joints[None], index)
    every.finish()
    sparse.finish()
    [a], [b] = every.event_rows(), sparse.event_rows()
    assert a["kind"] == b["kind"] == "got_down"         # 2.4 s descent: not a fall
    assert b["descent_s"] == pytest.approx(a["descent_s"], abs=4 / FPS)
    assert sparse.table()[0]["seen_s"] == pytest.approx(every.table()[0]["seen_s"], abs=4 / FPS)


# ---------------------------------------------------------------- config


def test_default_config_loads():
    project = load_project_module("fall-detection", "pipeline")
    config = load_config(REPO_ROOT / "projects/fall-detection/config.yaml",
                         project.FallDetectionConfig)
    assert config.model.backend == "yolo-pose"
    assert config.model.weights == "yolo26n-pose.pt"
    assert config.source.name == "sample.mp4"
    thresholds = config.detection.thresholds()
    assert thresholds.torso_up_deg < thresholds.torso_down_deg


# ---------------------------------------------------------------- end to end

WIDTH, HEIGHT = 640, 480
FRAMES = 150


def angle_at(index: int) -> float:
    """Ground truth of the synthetic video: upright, a fall at frames 30-40, on the ground
    until frame 100, up again by frame 125."""
    if index < 30:
        return 0.0
    if index < 40:
        return 9.0 * (index - 30)
    if index < 100:
        return 90.0
    if index < 125:
        return 90.0 - 3.6 * (index - 100)
    return 0.0


@register_backend("fake-fall-pose")
class FakePose(Segmenter):
    """Reads the body angle back from the frame (written as the brightness of a square) and
    returns one person tipped over by that angle."""

    def __init__(self, config: ModelConfig) -> None:
        self.device = "cpu"

    @property
    def class_names(self) -> dict[int, str]:
        return {0: "person"}

    def predict(self, frame: np.ndarray) -> sv.Detections:
        level = float(frame[10:40, 10:40].mean())
        box, joints = body(level / 255.0 * 180.0, x=300.0, ground=420.0)
        detections = sv.Detections(
            xyxy=box[None].astype(np.float32),
            confidence=np.array([0.9], dtype=np.float32),
            class_id=np.array([0]),
        )
        detections.data[KEYPOINTS] = joints[None].astype(np.float32)
        return detections


def write_synthetic_video(path: Path) -> None:
    with VideoWriter(path, fps=FPS, crf=10) as writer:
        for index in range(FRAMES):
            frame = np.full((HEIGHT, WIDTH, 3), 30, dtype=np.uint8)
            frame[10:40, 10:40] = round(angle_at(index) / 180.0 * 255.0)
            writer.write(frame)


def test_pipeline_end_to_end_with_fake_pose(tmp_path: Path):
    project = load_project_module("fall-detection", "pipeline")
    source = tmp_path / "synthetic.mp4"
    write_synthetic_video(source)
    config = load_config(REPO_ROOT / "projects/fall-detection/config.yaml",
                         project.FallDetectionConfig,
                         {"source": str(source), "output_dir": str(tmp_path / "out"),
                          "model.backend": "fake-fall-pose", "detection.alert_seconds": 2.0})
    result = run_pipeline(project.FallDetectionPipeline(config), config.source,
                          config.output_dir)

    assert result.frames == FRAMES
    [row] = result.table
    assert row["falls"] == 1 and row["recovered"] == 1 and row["alerts"] == 1

    annotated = video_info(result.video_path)
    assert (annotated.width, annotated.height) == (WIDTH, HEIGHT)
    assert annotated.total_frames == FRAMES

    summary = json.loads(result.summary_path.read_text(encoding="utf-8"))
    assert summary["falls"] == 1 and summary["got_down"] == 0
    [event] = summary["events"]
    assert event["kind"] == "fall" and event["recovered"]
    assert event["down_s"] == pytest.approx(36 / FPS, abs=0.2)

    with result.extras["events"].open(encoding="utf-8", newline="") as handle:
        events = list(csv.DictReader(handle))
    assert [e["kind"] for e in events] == ["fall"]
    with result.extras["signals"].open(encoding="utf-8", newline="") as handle:
        signals = list(csv.DictReader(handle))
    assert len(signals) >= FRAMES - 5
    assert result.extras["chart"].exists()


def test_no_person_still_writes_every_file(tmp_path: Path):
    project = load_project_module("fall-detection", "pipeline")
    source = tmp_path / "empty.mp4"
    with VideoWriter(source, fps=FPS) as writer:
        for _ in range(10):
            writer.write(np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8))

    class NoOne(FakePose):
        def predict(self, frame: np.ndarray) -> sv.Detections:
            return sv.Detections.empty()

    config = load_config(REPO_ROOT / "projects/fall-detection/config.yaml",
                         project.FallDetectionConfig,
                         {"source": str(source), "output_dir": str(tmp_path / "out")})
    result = run_pipeline(project.FallDetectionPipeline(config, segmenter=NoOne(config.model)),
                          source, config.output_dir)
    assert result.table == []
    assert result.extras["events"].read_text(encoding="utf-8").startswith("event,person,")
    assert result.extras["signals"].read_text(encoding="utf-8").startswith("frame,time_s,")
