"""Platform safety: geometry, foot points, debounced events, train states - without a model.

The unit tests drive ``projects/platform-safety/logic.py`` with synthetic foot points, train
signals and detections.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
import supervision as sv
from conftest import load_project_module

from core.config import ModelConfig
from core.models import Segmenter, register_backend
from core.runner import run_pipeline
from core.video import VideoWriter, video_info

logic = load_project_module("platform-safety", "logic")

FPS = 10
# A platform seen from the side: the edge along y = 100, the safety line along y = 80, people
# stand at y < 80; the track is below the edge.
EDGE = np.array([[0, 100], [200, 100]])
LINE = np.array([[0, 80], [200, 80]])
TRACK = np.array([[0, 100], [200, 100], [200, 160], [0, 160]])
PLATFORM = np.array([[0, 0], [200, 0], [200, 100], [0, 100]])


def geometry(**kwargs):
    return logic.PlatformGeometry(EDGE, LINE, track=TRACK, platform=PLATFORM, **kwargs)


def boxes(*xyxy, masks=None) -> sv.Detections:
    return sv.Detections(xyxy=np.array(xyxy, dtype=np.float32).reshape(-1, 4),
                         mask=masks, confidence=np.full(len(xyxy), 0.9, dtype=np.float32),
                         class_id=np.zeros(len(xyxy), dtype=int))


def watch(**kwargs):
    defaults = {"enter_frames": 3, "leave_frames": 5, "rejoin_frames": 10,
                "rejoin_distance": 30.0}
    return logic.LineWatch(FPS, **{**defaults, **kwargs})


def feed(line_watch, statuses: list[str], *, track_id: int = 1, start: int = 0,
         point=(50.0, 90.0), depth: float = 0.5):
    """One track with ``statuses[i]`` on frame ``start + i``; return the debounced flags."""
    flags = []
    for i, status in enumerate(statuses):
        flags.append(bool(line_watch.update(start + i, [track_id], [status],
                                            np.array([point]), [depth])[0]))
    return flags


B, H, X, IG = logic.BEYOND, logic.BEHIND, logic.HIDDEN, logic.IGNORED


# --- geometry --------------------------------------------------------------------------------


def test_polyline_distance_uses_the_nearest_segment_and_clamps_to_its_ends():
    line = np.array([[0, 0], [10, 0], [10, 10]])
    distances = logic.polyline_distance(np.array([[5, 3], [13, 5], [-4, -3]]), line)
    assert distances.tolist() == pytest.approx([3.0, 3.0, 5.0])
    with pytest.raises(ValueError):
        logic.polyline_distance(np.array([[0, 0]]), np.array([[1, 1]]))


def test_locate_strip_platform_track_and_elsewhere():
    status = geometry().locate(np.array([[50, 90], [50, 40], [50, 130], [50, 200]]))
    assert status.tolist() == [B, H, IG, IG]  # strip, platform, track, far away


def test_without_a_platform_polygon_everything_off_the_track_is_behind():
    plain = logic.PlatformGeometry(EDGE, LINE, track=TRACK)
    assert plain.locate(np.array([[50, 90], [50, 200], [50, 130]])).tolist() == [B, H, IG]


def test_depth_runs_from_line_to_edge_and_gives_metres_when_the_width_is_known():
    geo = geometry(strip_width_m=0.8)
    depth = geo.depth(np.array([[50, 80], [50, 85], [50, 95], [50, 60]]))
    assert depth.tolist() == pytest.approx([0.0, 0.25, 0.75, 0.0])
    assert geo.edge_distance_m(0.75) == pytest.approx(0.2)
    assert geometry().edge_distance_m(0.75) is None
    with pytest.raises(ValueError):
        geometry(strip_width_m=0)


def test_foot_point_from_box_or_from_the_bottom_of_the_mask():
    mask = np.zeros((1, 120, 200), dtype=bool)
    mask[0, 20:70, 40:60] = True   # body
    mask[0, 70:90, 52:58] = True   # legs, to the right of the box centre
    detections = boxes([30, 20, 70, 90], masks=mask)  # box widened by an arm
    assert logic.foot_points(detections, "box").tolist() == [[50.0, 90.0]]
    [[x, y]] = logic.foot_points(detections, "mask").tolist()
    assert (x, y) == pytest.approx((54.5, 90.0))
    assert logic.foot_points(boxes([30, 20, 70, 90]), "mask").tolist() == [[50.0, 90.0]]
    with pytest.raises(ValueError):
        logic.foot_points(detections, "feet")


def test_feet_hidden_by_the_frame_border_or_by_someone_in_front():
    detections = boxes(
        [40, 20, 60, 70],    # 0: feet at y=70, inside the box of person 1 who stands lower
        [30, 30, 70, 95],    # 1: in front
        [120, 50, 140, 119],  # 2: cut off by the bottom of a 120-px frame
        [150, 10, 170, 60],  # 3: free
    )
    points = logic.foot_points(detections)
    assert logic.feet_hidden(detections, points, 120).tolist() == [True, False, True, False]


# --- events ----------------------------------------------------------------------------------


def test_event_starts_after_enter_frames_back_dated_and_ends_after_leave_frames():
    line_watch = watch()
    flags = feed(line_watch, [H] * 2 + [B] * 6 + [H] * 6)
    assert flags == [False] * 4 + [True] * 8 + [False] * 2
    [event] = line_watch.events
    assert (event.start_frame, event.last_frame, event.frames) == (2, 7, 6)
    assert event.closed


def test_jitter_on_the_line_makes_at_most_one_event():
    line_watch = watch()
    feed(line_watch, [B, H] * 20)            # never three net frames beyond
    assert line_watch.events == []
    line_watch = watch()
    feed(line_watch, [B, B, H] * 20)         # leaks towards "beyond": one event, never left
    assert len(line_watch.events) == 1
    assert not line_watch.events[0].closed


def test_hidden_and_ignored_frames_are_no_evidence():
    line_watch = watch()
    flags = feed(line_watch, [B, X, X, B, IG, B] + [X] * 10 + [H] * 5)
    assert flags[5] is True and flags[15] is True and flags[-1] is False
    [event] = line_watch.events
    assert (event.start_frame, event.last_frame) == (0, 5)


def test_deepest_point_and_depth_are_kept():
    line_watch = watch(enter_frames=1)
    for frame, depth in enumerate([0.2, 0.7, 0.4]):
        line_watch.update(frame, [1], [B], np.array([[10.0 * frame, 90.0]]), [depth])
    [event] = line_watch.events
    assert event.max_depth == 0.7 and event.deepest_point == (10.0, 90.0)


def test_events_of_several_people_are_separate_and_numbered_in_order():
    line_watch = watch(enter_frames=1, leave_frames=1)
    sequence = [([1, 2], [B, H]), ([1, 2], [B, B]), ([1, 2], [H, B]), ([1, 2], [H, H])]
    for frame, (ids, statuses) in enumerate(sequence):
        line_watch.update(frame, ids, statuses, np.array([[20, 90], [150, 90]]), [0.5, 0.5])
    first, second = line_watch.events
    assert (first.event_id, first.track_ids, first.start_frame, first.last_frame) == (1, [1], 0, 1)
    assert (second.event_id, second.track_ids, second.start_frame, second.last_frame) == (
        2, [2], 1, 2)


def test_a_track_lost_beyond_the_line_ends_its_event_after_the_rejoin_window():
    line_watch = watch(rejoin_frames=4)
    feed(line_watch, [B] * 5)
    for frame in range(5, 12):
        line_watch.update(frame, [], [], np.zeros((0, 2)), [])
        assert line_watch.events[0].closed == (frame - 4 > 4)
    assert line_watch.events[0].last_frame == 4


def test_a_track_that_breaks_and_restarts_inside_the_strip_continues_the_event():
    line_watch = watch(rejoin_frames=10, rejoin_distance=30)
    feed(line_watch, [B] * 6, track_id=1, point=(50, 90))
    for frame in range(6, 9):                       # lost for three frames
        line_watch.update(frame, [], [], np.zeros((0, 2)), [])
    flags = feed(line_watch, [B] * 4 + [H] * 5, track_id=7, start=9, point=(60, 92))
    assert flags[0] is True                         # no new enter debounce: same person
    [event] = line_watch.events
    assert event.track_ids == [1, 7]
    assert (event.start_frame, event.last_frame) == (0, 12)  # gap counted as beyond
    assert event.closed


def test_a_new_track_far_away_or_too_late_starts_its_own_event():
    for gap, point in ((3, (180, 90)), (15, (52, 90))):
        line_watch = watch(rejoin_frames=10, rejoin_distance=30)
        feed(line_watch, [B] * 6, track_id=1, point=(50, 90))
        for frame in range(6, 6 + gap):
            line_watch.update(frame, [], [], np.zeros((0, 2)), [])
        feed(line_watch, [B] * 4, track_id=7, start=6 + gap, point=point)
        assert [event.track_ids for event in line_watch.events] == [[1], [7]]


def test_an_established_track_does_not_steal_a_lost_event():
    line_watch = watch(rejoin_frames=10, rejoin_distance=30)
    line_watch.update(0, [2], [H], np.array([[55, 70]]), [0.0])   # track 2 known, behind
    feed(line_watch, [B] * 6, track_id=1, start=1, point=(50, 90))
    for frame in range(7, 12):
        line_watch.update(frame, [2], [H], np.array([[55, 70]]), [0.0])
    feed(line_watch, [B] * 4, track_id=2, start=12, point=(52, 90))
    assert [event.track_ids for event in line_watch.events] == [[1], [2]]


def test_event_still_open_at_the_end_is_reported_in_progress():
    line_watch = watch()
    feed(line_watch, [B] * 8)
    train = logic.TrainStateMachine(FPS)
    for frame in range(8):
        train.update(frame, 0.0, None)
    [event] = line_watch.open_events()
    record = logic.event_record(event, train, geometry(), FPS)
    assert record["in_progress_at_end"] is True
    assert (record["start_s"], record["end_s"], record["seconds"]) == (0.0, 0.8, 0.8)


def test_frames_must_increase_and_statuses_must_be_known():
    line_watch = watch()
    line_watch.update(3, [1], [B], np.array([[0, 0]]), [0.0])
    with pytest.raises(ValueError):
        line_watch.update(3, [1], [B], np.array([[0, 0]]), [0.0])
    with pytest.raises(ValueError):
        line_watch.update(4, [1], ["maybe"], np.array([[0, 0]]), [0.0])


# --- train state -----------------------------------------------------------------------------


def train_machine(**kwargs):
    defaults = {"present_threshold": 0.3, "absent_threshold": 0.1, "present_frames": 3,
                "absent_frames": 3, "moving_threshold": 0.1, "still_threshold": 0.05,
                "moving_frames": 3, "still_frames": 5}
    return logic.TrainStateMachine(FPS, **{**defaults, **kwargs})


def run_train(machine, signals):
    return [machine.update(frame, presence, motion)
            for frame, (presence, motion) in enumerate(signals)]


def arrival_stop_departure():
    """Frames 0-9 empty; 10-29 arriving (moving); 30-59 standing; 60-79 leaving; 80-99 empty."""
    return ([(0.0, None)] * 10 + [(0.8, 0.4)] * 20 + [(0.9, 0.01)] * 30 + [(0.8, 0.3)] * 20
            + [(0.0, None)] * 20)


def test_train_cycle_is_detected_and_back_dated():
    machine = train_machine()
    live = run_train(machine, arrival_stop_departure())
    assert [(t["from"], t["to"], t["frame"]) for t in machine.transitions] == [
        ("none", "arriving", 10), ("arriving", "standing", 30),
        ("standing", "departing", 60), ("departing", "none", 80)]
    # The live state lags by the confirmation time; the history does not.
    assert live[11] == "none" and live[12] == "arriving"
    assert live[33] == "arriving" and live[34] == "standing"
    assert machine.segments() == [("none", 0, 10), ("arriving", 10, 30), ("standing", 30, 60),
                                  ("departing", 60, 80), ("none", 80, 100)]
    assert machine.state_at(45) == "standing" and machine.state_at(500) == "none"



def test_segments_asked_every_frame_match_the_history_built_at_the_end():
    asked, once = train_machine(), train_machine()
    for frame, (presence, motion) in enumerate(arrival_stop_departure()):
        asked.update(frame, presence, motion)
        once.update(frame, presence, motion)
        asked.segments()
    assert asked.segments() == once.segments()
    assert [state for state, _, _ in once.segments()] == [
        "none", "arriving", "standing", "departing", "none"]

def test_motion_inside_the_hysteresis_band_does_not_break_a_run():
    machine = train_machine()
    signals = [(0.9, 0.4)] * 5 + [(0.9, 0.01), (0.9, 0.07)] * 4 + [(0.9, 0.01)] * 3
    run_train(machine, signals)
    assert [t["to"] for t in machine.transitions] == ["arriving", "standing"]
    assert machine.transitions[-1]["frame"] == 5


def test_short_motion_while_standing_is_not_a_departure():
    machine = train_machine()
    signals = [(0.9, 0.01)] * 10 + [(0.9, 0.5)] * 2 + [(0.9, 0.01)] * 10
    run_train(machine, signals)
    assert [t["to"] for t in machine.transitions] == ["arriving", "standing"]
    assert machine.segments() == [("standing", 0, 22)]   # standing from the first frame


def test_train_passing_without_stopping_is_arriving_then_none():
    machine = train_machine()
    run_train(machine, [(0.0, None)] * 5 + [(0.8, 0.5)] * 15 + [(0.0, None)] * 10)
    assert [t["to"] for t in machine.transitions] == ["arriving", "none"]


def test_a_departing_train_that_stops_again_is_standing():
    machine = train_machine()
    run_train(machine, [(0.9, 0.01)] * 10 + [(0.9, 0.3)] * 10 + [(0.9, 0.0)] * 10)
    assert [t["to"] for t in machine.transitions] == [
        "arriving", "standing", "departing", "standing"]


def test_unknown_signals_change_nothing():
    machine = train_machine()
    run_train(machine, [(None, None)] * 10)
    assert machine.state == "none" and machine.transitions == []
    with pytest.raises(ValueError):
        machine.update(5, 0.0, 0.0)


def test_signals():
    region = np.zeros((10, 10), dtype=bool)
    region[:, :5] = True
    masks = np.zeros((2, 10, 10), dtype=bool)
    masks[0, :5, :] = True
    masks[1, :5, :3] = True   # overlaps the first: counted once
    assert logic.coverage(masks, region) == pytest.approx(0.5)
    assert logic.coverage(None, region) == 0.0
    previous = np.zeros((10, 10), dtype=np.uint8)
    current = previous.copy()
    current[:2, :] = 200
    assert logic.motion_score(previous, current, region, min_pixels=1) == pytest.approx(0.2)
    assert logic.motion_score(None, current, region) is None
    assert logic.motion_score(previous, current, region, min_pixels=100) is None


# --- reporting -------------------------------------------------------------------------------


def events_over_cycle():
    """Train as in ``arrival_stop_departure``; person 1 beyond the line from frame 25 to 40
    (the train arriving, then standing), person 2 from 35 to 50 (standing only: boarding)."""
    machine = train_machine()
    run_train(machine, arrival_stop_departure())
    line_watch = watch(enter_frames=1, leave_frames=1)
    for frame in range(100):
        ids, statuses = [1, 2], [B if 25 <= frame <= 40 else H, B if 35 <= frame <= 50 else H]
        line_watch.update(frame, ids, statuses, np.array([[20, 90], [150, 95]]),
                          [0.5, 0.75])
    return machine, line_watch.events


def test_event_record_splits_seconds_by_train_state_and_tells_boarding_from_violation():
    machine, events = events_over_cycle()
    first, second = (logic.event_record(e, machine, geometry(strip_width_m=1.0), FPS)
                     for e in events)
    assert first["kind"] == "violation" and first["train"] == "arriving>standing"
    assert (first["s_arriving"], first["s_standing"], first["seconds"]) == (0.5, 1.1, 1.6)
    assert first["closest_pct"] == 50 and first["closest_edge_m"] == 0.5
    assert second["kind"] == "boarding" and second["train"] == "standing"
    assert second["s_standing"] == second["seconds"] == 1.6
    assert second["person"] == "#2" and second["in_progress_at_end"] is False
    assert "closest_edge_m" not in logic.event_record(events[0], machine, geometry(), FPS)


def test_state_totals_add_up():
    machine, events = events_over_cycle()
    rows = {row["train_state"]: row for row in logic.state_totals(events, machine, FPS)}
    assert rows["none"]["video_s"] == 3.0 and rows["standing"]["video_s"] == 3.0
    assert rows["TOTAL"]["video_s"] == 10.0
    assert rows["arriving"]["events"] == 1 and rows["standing"]["events"] == 2
    assert rows["arriving"]["person_s_beyond"] == 0.5
    assert rows["standing"]["person_s_beyond"] == 2.7
    assert rows["TOTAL"]["person_s_beyond"] == 3.2 and rows["TOTAL"]["events"] == 2


def test_timeline_samples_and_back_dates():
    machine = train_machine()
    timeline = logic.Timeline(every=10)
    for frame, (presence, motion) in enumerate(arrival_stop_departure()):
        state = machine.update(frame, presence, motion)
        timeline.add(frame, FPS, state, 3, 1 if 30 <= frame < 60 else 0)
    assert [row["time_s"] for row in timeline.rows] == [float(t) for t in range(10)]
    assert timeline.rows[1]["train_state"] == "none"          # live: not yet confirmed
    back = timeline.with_backdated_states(machine, FPS)
    assert [row["train_state"] for row in back] == [
        "none", "arriving", "arriving", "standing", "standing", "standing", "departing",
        "departing", "none", "none"]
    assert back[4]["people_beyond"] == 1


# --- camera motion -----------------------------------------------------------------------------

camera = load_project_module("platform-safety", "camera")


def textured(seed: int = 0, size: tuple[int, int] = (240, 320)) -> np.ndarray:
    """A grey image with plenty of corners for ORB (random blocks, slightly blurred)."""
    rng = np.random.default_rng(seed)
    small = rng.integers(0, 255, (size[0] // 8, size[1] // 8), dtype=np.uint8)
    image = np.kron(small, np.ones((8, 8), dtype=np.uint8))
    # Without the blur the 8-px blocks repeat so exactly that RANSAC can accept matches one block
    # off: the half-scale shift then came out more than 1 px wrong for 8 of 40 random textures.
    return cv2.GaussianBlur(np.ascontiguousarray(image), (5, 5), 1.0)


def shifted(image: np.ndarray, dx: float, dy: float) -> np.ndarray:
    matrix = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(image, matrix, (image.shape[1], image.shape[0]),
                          borderMode=cv2.BORDER_REFLECT)


def test_apply_and_relative_transforms():
    a = np.array([[1.0, 0, 5], [0, 1.0, -2]])
    b = np.array([[1.0, 0, 8], [0, 1.0, 1]])
    assert np.allclose(camera.apply(a, [[0, 0], [10, 10]]), [[5, -2], [15, 8]])
    step = camera.relative(a, b)
    assert np.allclose(camera.apply(step, camera.apply(a, [[3, 4]])), camera.apply(b, [[3, 4]]))


@pytest.mark.parametrize(("scale", "size"), [(1.0, (240, 320)), (0.5, (480, 640))])
def test_camera_motion_follows_a_shift_and_ignores_masked_movers(scale, size):
    reference = textured(size=size)
    motion = camera.CameraMotion(features=1500, min_inliers=20, scale=scale)
    assert np.allclose(motion.update(reference), camera.IDENTITY)
    frame = shifted(reference, 6, -4)
    frame[40:120, 60:200] = textured(seed=1, size=size)[40:120, 60:200]  # moving on its own
    moving = np.zeros(frame.shape, bool)
    moving[40:120, 60:200] = True
    transform = motion.update(frame, moving)
    assert np.allclose(transform[:, :2], np.eye(2), atol=0.01)
    assert np.allclose(transform[:, 2], [6, -4], atol=0.5 / scale)
    assert motion.kept_previous == 0


def test_camera_motion_keeps_the_previous_transform_when_matching_fails():
    reference = textured()
    motion = camera.CameraMotion(features=1500, min_inliers=20, scale=1.0)
    motion.update(reference)
    good = motion.update(shifted(reference, 3, 2))
    blank = np.full_like(reference, 128)                      # nothing to match
    assert np.array_equal(motion.update(blank), good)
    jump = shifted(reference, 60, 0)                          # more than max_shift * width
    assert np.array_equal(motion.update(jump), good)
    assert motion.kept_previous == 2


# --- end to end with a fake model --------------------------------------------------------------

pipeline = load_project_module("platform-safety", "pipeline")
WIDTH, HEIGHT, FRAMES = 320, 240, 75
PERSON_ID, TRAIN_ID = 0, 6


@register_backend("fake-platform")
class ColourSegmenter(Segmenter):
    """Red rectangles are people, blue (striped) rectangles are trains; real masks."""

    def __init__(self, config: ModelConfig) -> None:
        self.device = "cpu"

    @property
    def class_names(self) -> dict[int, str]:
        return {PERSON_ID: "person", TRAIN_ID: "train"}

    def predict(self, frame: np.ndarray) -> sv.Detections:
        blue, green, red = (frame[..., i].astype(int) for i in range(3))
        boxes, masks, classes = [], [], []
        for class_id, mask in ((PERSON_ID, (red > 150) & (blue < 100)),
                               (TRAIN_ID, (blue > 150) & (red < 100))):
            count, labels = cv2.connectedComponents(mask.astype(np.uint8))
            for label in range(1, count):
                component = labels == label
                if component.sum() < 50:
                    continue
                ys, xs = np.nonzero(component)
                boxes.append([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1])
                masks.append(component)
                classes.append(class_id)
        if not boxes:
            return sv.Detections.empty()
        return sv.Detections(xyxy=np.array(boxes, dtype=np.float32), mask=np.array(masks),
                             confidence=np.full(len(boxes), 0.9, dtype=np.float32),
                             class_id=np.array(classes))


def train_left(index: int) -> int | None:
    """Left end of the train (300 px long): slides in from the right over frames 10-24, stands
    25-49, slides out to the left over 50-64, gone from 65."""
    if index < 10 or index >= 65:
        return None
    if index < 25:
        return 320 - 20 * (index - 9)
    if index < 50:
        return 10
    return 10 - 20 * (index - 49)


def person_feet(index: int) -> list[tuple[int, int]]:
    """(x, feet y) of the people: A beyond the line (y 130-150) in frames 2-8 with no train,
    B beyond it in frames 30-39 while the train stands; behind it (y < 130) otherwise."""
    a = (60, 142 if 2 <= index <= 8 else 115)
    b = (220, 142 if 30 <= index <= 39 else 115)
    return [a, b]


def scene(index: int) -> np.ndarray:
    frame = np.full((HEIGHT, WIDTH, 3), 40, dtype=np.uint8)
    left = train_left(index)
    if left is not None:
        x = np.arange(WIDTH)
        stripes = ((x - left) // 8) % 2 == 0
        inside = (x >= left) & (x < left + 300)
        frame[160:235, inside & stripes] = (255, 0, 0)
        frame[160:235, inside & ~stripes] = (160, 90, 0)
    for x, feet in person_feet(index):
        cv2.rectangle(frame, (x - 12, feet - 50), (x + 12, feet - 1), (0, 0, 255), -1)
    return frame


def write_platform_video(path: Path) -> None:
    with VideoWriter(path, fps=FPS, crf=12) as writer:
        for index in range(FRAMES):
            writer.write(scene(index))


def platform_config(tmp_path: Path, source: Path, **updates):
    config = pipeline.PlatformSafetyConfig(
        source=source, output_dir=tmp_path / "out", model=ModelConfig(backend="fake-platform"),
        geometry={"edge": [[0, 0.625], [1, 0.625]], "safety_line": [[0, 0.54], [1, 0.54]],
                  "track": [[0, 0.625], [1, 0.625], [1, 1], [0, 1]],
                  "platform": [[0, 0.2], [1, 0.2], [1, 0.625], [0, 0.625]],
                  "strip_width_m": 1.0},
        camera={"follow": False},
        people={"enter_seconds": 0.2, "leave_seconds": 0.2},
        timeline_seconds=0.5,
    )
    return config.model_copy(update=updates)


def test_pipeline_finds_the_violation_the_boarding_and_the_train_cycle(tmp_path: Path):
    source = tmp_path / "platform.mp4"
    write_platform_video(source)
    config = platform_config(tmp_path, source)
    result = run_pipeline(pipeline.PlatformSafetyPipeline(config), source, config.output_dir)
    assert result.frames == FRAMES

    summary = json.loads(result.summary_path.read_text(encoding="utf-8"))
    states = [t["to"] for t in summary["train_transitions"]]
    assert states == ["arriving", "standing", "departing", "none"]
    frames = {t["to"]: t["frame"] for t in summary["train_transitions"]}
    assert 10 <= frames["arriving"] <= 11      # the first stripes cover > 0.5 % of the zone
    assert 24 <= frames["standing"] <= 27
    assert 49 <= frames["departing"] <= 51
    assert 58 <= frames["none"] <= 66

    first, second = summary["events"]
    assert first["kind"] == "violation" and first["train"] == "none"
    assert first["start_s"] == pytest.approx(0.2, abs=0.11)
    assert first["seconds"] == pytest.approx(0.7, abs=0.11)
    assert second["kind"] == "boarding" and second["train"] == "standing"
    assert second["seconds"] == pytest.approx(1.0, abs=0.11)
    assert 0 < first["closest_pct"] <= 100 and first["closest_edge_m"] < 1.0
    assert summary["violations"] == 1 and summary["boarding"] == 1

    assert [row["event"] for row in result.table] == [1, 2]
    totals = {row["train_state"]: row for row in summary["by_train_state"]}
    assert totals["none"]["events"] == 1 and totals["standing"]["events"] == 1
    assert totals["TOTAL"]["video_s"] == pytest.approx(FRAMES / FPS)
    for key in ("states", "timeline", "events", "chart"):
        assert result.extras[key].exists()
    with result.extras["states"].open(encoding="utf-8", newline="") as handle:
        assert [row["train_state"] for row in csv.DictReader(handle)][-1] == "TOTAL"

    annotated = video_info(result.video_path)
    assert (annotated.width, annotated.height, annotated.total_frames) == (WIDTH, HEIGHT, FRAMES)


def test_pipeline_draws_an_empty_scene_and_survives_camera_follow(tmp_path: Path):
    source = tmp_path / "platform.mp4"
    write_platform_video(source)
    config = platform_config(tmp_path, source, camera=pipeline.CameraConfig(follow=True))
    project = pipeline.PlatformSafetyPipeline(config)
    project.start(video_info(source))
    empty = np.full((HEIGHT, WIDTH, 3), 40, dtype=np.uint8)
    for index in range(3):
        drawn = project.process(empty, index)
    assert drawn.shape == empty.shape and not np.array_equal(drawn, empty)
    assert project.table() == [] and project.summary()["events_total"] == 0


def test_config_rejects_relative_points_outside_the_frame(tmp_path: Path):
    with pytest.raises(ValueError, match="within"):
        pipeline.GeometryConfig(edge=[[0, 0.5], [1.2, 0.5]], safety_line=[[0, 0.4], [1, 0.4]])


def test_people_on_the_train_are_ignored_but_not_those_in_front_of_it(tmp_path: Path):
    source = tmp_path / "platform.mp4"
    write_platform_video(source)
    config = platform_config(tmp_path, source)
    config = config.model_copy(update={"geometry": config.geometry.model_copy(
        update={"track": None, "platform": None})})
    project = pipeline.PlatformSafetyPipeline(config)
    project.start(video_info(source))
    frame = np.full((HEIGHT, WIDTH, 3), 40, dtype=np.uint8)
    frame[160:235, 10:310] = (255, 0, 0)                                     # a standing train
    cv2.rectangle(frame, (48, 92), (72, 141), (0, 0, 255), -1)              # feet at y = 142
    cv2.rectangle(frame, (200, 165), (220, 205), (0, 0, 255), -1)           # inside the train
    for index in range(6):
        project.process(frame, index)
    assert project.timeline.rows[-1]["people_on_platform"] == 1
    assert project.timeline.rows[-1]["people_beyond"] == 1


def test_events_csv_has_its_header_even_without_events(tmp_path: Path):
    source = tmp_path / "platform.mp4"
    write_platform_video(source)
    config = platform_config(tmp_path, source)
    project = pipeline.PlatformSafetyPipeline(config)
    project.start(video_info(source))
    empty = np.full((HEIGHT, WIDTH, 3), 40, dtype=np.uint8)
    for index in range(3):
        project.process(empty, index)
    files = project.finish(tmp_path / "out", "empty")
    with files["events"].open(encoding="utf-8", newline="") as handle:
        rows = list(csv.reader(handle))
    assert rows == [logic.event_columns(True)]


def test_event_columns_match_the_event_records(tmp_path: Path):
    source = tmp_path / "platform.mp4"
    write_platform_video(source)
    config = platform_config(tmp_path, source)
    result = run_pipeline(pipeline.PlatformSafetyPipeline(config), source, config.output_dir)
    with result.extras["events"].open(encoding="utf-8", newline="") as handle:
        assert next(csv.reader(handle)) == logic.event_columns(True)
    project = pipeline.PlatformSafetyPipeline(platform_config(
        tmp_path, source, geometry=config.geometry.model_copy(update={"strip_width_m": None})))
    result = run_pipeline(project, source, tmp_path / "plain")
    with result.extras["events"].open(encoding="utf-8", newline="") as handle:
        assert next(csv.reader(handle)) == logic.event_columns(False)


def test_train_motion_looks_back_on_the_video_clock_when_frames_are_skipped(tmp_path: Path):
    """A live source skips frames: motion compares with the frame motion_gap_seconds back on
    the video clock, not with the one a fixed number of processed frames back."""
    source = tmp_path / "platform.mp4"
    write_platform_video(source)
    project = pipeline.PlatformSafetyPipeline(platform_config(tmp_path, source))
    project.start(video_info(source))
    gap = project.motion_gap
    assert gap == 2                                     # 0.2 s at 10 fps
    standing = scene(30)                                # the train stands in the track zone
    for index in (0, 1, 2 * gap, 2 * gap + 1, 4 * gap):
        project.process(standing, index)
    motion = {row["frame"]: row["motion"] for row in project.signals}
    assert motion[0] is None and motion[1] is None      # nothing 0.2 s back yet
    assert motion[2 * gap] is not None                  # frame 1 is far enough back
    assert motion[2 * gap + 1] is not None              # frame 1 again (frame 4 is too recent)
    assert motion[4 * gap] is not None
    assert [i for i, _, _ in project.history] == [2 * gap + 1, 4 * gap]


@register_backend("fake-platform-boxes")
class BoxOnlySegmenter(ColourSegmenter):
    """The same detections without masks (a detection checkpoint instead of a -seg one)."""

    def predict(self, frame: np.ndarray) -> sv.Detections:
        detections = super().predict(frame)
        detections.mask = None
        return detections


def test_a_model_without_masks_is_warned_about_once(tmp_path: Path, capsys):
    source = tmp_path / "platform.mp4"
    write_platform_video(source)
    config = platform_config(tmp_path, source, model=ModelConfig(backend="fake-platform-boxes"))
    project = pipeline.PlatformSafetyPipeline(config)
    project.start(video_info(source))
    for index in range(3):
        project.process(scene(30), index)
    assert capsys.readouterr().err.count("returns no masks") == 1


def test_run_applies_set_on_top_of_the_geometry_file(tmp_path: Path, monkeypatch):
    run = load_project_module("platform-safety", "run")
    seen = []

    class Stop(Exception):
        pass

    def capture(config):
        seen.append(config)
        raise Stop

    monkeypatch.setattr(run, "PlatformSafetyPipeline", capture)
    geometry = tmp_path / "geometry.yaml"
    geometry.write_text("edge: [[0, 0.6], [1, 0.6]]\nsafety_line: [[0, 0.5], [1, 0.5]]\n",
                        encoding="utf-8")
    monkeypatch.setattr(sys, "argv", [
        "run.py", "--geometry", str(geometry), "--set", "geometry.strip_width_m=0.8",
        "--set", "people.enter_seconds=0.6", "--output-dir", str(tmp_path)])
    with pytest.raises(Stop):
        run.main()
    [config] = seen
    assert [list(point) for point in config.geometry.edge] == [[0, 0.6], [1, 0.6]]
    assert config.geometry.track is None                # replaced, not merged with the config's
    assert config.geometry.strip_width_m == 0.8
    assert config.people.enter_seconds == 0.6
