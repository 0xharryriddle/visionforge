"""Queue monitor: lane count and its smoothing, serves (lane -> service zone), time per serve,
the wait estimate, Little's law and the per-time tables - without a model.

The unit tests drive ``projects/queue-monitor/logic.py`` with synthetic foot points. The last tests
run the whole pipeline on a synthetic video with a colour-threshold "segmenter" registered as
``fake-queue``, so video reading, tracking, the queue logic, drawing, encoding and every output
file are exercised without weights.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import supervision as sv
from conftest import load_project_module

from core.config import ModelConfig, load_config
from core.models import Segmenter, register_backend
from core.runner import run_pipeline
from core.video import VideoWriter, video_info

logic = load_project_module("queue-monitor", "logic")
pipeline = load_project_module("queue-monitor", "pipeline")

FPS = 10
# A horizontal queue: people wait in x 100-500 and are served at the counter in x 0-100.
LANE = np.array([[100, 0], [500, 0], [500, 100], [100, 100]])
SERVICE = np.array([[0, 0], [100, 0], [100, 100], [0, 100]])


def monitor(**rules) -> logic.QueueMonitor:
    return logic.QueueMonitor(LANE, SERVICE, FPS, logic.Rules(**rules))


def step(queue: logic.QueueMonitor, frame: int, people: dict[int, float], y: float = 50.0):
    """One frame: ``track id -> foot x`` (all feet at height ``y``); every person is both
    detected and tracked."""
    ids = list(people)
    points = np.array([[people[tid], y] for tid in ids], dtype=float).reshape(-1, 2)
    return queue.update(points, frame, ids, points)


def play(queue: logic.QueueMonitor, frames: list[dict[int, float]], start: int = 0):
    """Feed consecutive frames; return all serves."""
    serves = []
    for offset, people in enumerate(frames):
        serves += step(queue, start + offset, people)
    return serves


# --- helpers -----------------------------------------------------------------------------------


def test_inside_polygon_includes_the_edge():
    inside = logic.inside_polygon(np.array([[50, 50], [100, 50], [150, 50]]), SERVICE)
    assert inside.tolist() == [True, True, False]
    assert logic.inside_polygon(np.zeros((0, 2)), SERVICE).tolist() == []


def test_trailing_mean_rounds_half_up():
    assert logic.trailing_mean([3, 3, 4, 4], 4) == 4      # 3.5 -> 4
    assert logic.trailing_mean([9, 9, 3, 3, 4], 3) == 3   # only the last three
    assert logic.trailing_mean([], 5) == 0
    with pytest.raises(ValueError):
        logic.trailing_mean([1], 0)


def test_service_intervals_and_recent_interval():
    times = [10.0, 30.0, 20.0, 50.0]
    assert logic.service_intervals(times) == [10.0, 10.0, 20.0]
    assert logic.recent_interval(times, now=60, count=5) == pytest.approx(40 / 3)
    assert logic.recent_interval(times, now=60, count=1) == 20.0
    assert logic.recent_interval(times, now=35, count=5) == 10.0  # serves after now ignored
    assert logic.recent_interval([10.0], now=60, count=5) is None  # one serve, no interval
    with pytest.raises(ValueError):
        logic.recent_interval(times, now=60, count=0)


def test_estimate_wait_is_queue_length_times_interval():
    assert logic.estimate_wait(4, 12.5) == 50.0
    assert logic.estimate_wait(0, None) == 0.0  # empty queue: straight to the counter
    assert logic.estimate_wait(3, None) is None


def test_per_minute_and_little_wait():
    assert logic.per_minute(6, 30.0) == 12.0
    assert logic.per_minute(6, 0.0) == 0.0
    assert logic.little_wait(3.0, served=6, duration=60.0) == 30.0  # 3 people / (0.1 per s)
    assert logic.little_wait(3.0, served=0, duration=60.0) is None


# --- queue length ------------------------------------------------------------------------------


def test_only_feet_in_the_lane_count():
    queue = monitor(smooth_seconds=0)
    step(queue, 0, {1: 150, 2: 300, 3: 60, 4: 600})            # lane, lane, service, outside
    step(queue, 1, {1: 150}, y=150)                             # below the lane: outside
    assert queue.counts == [(0, 2), (1, 0)]
    assert queue.lengths == [(0, 2), (1, 0)]                    # no smoothing
    assert queue.where(np.array([[100, 50], [101, 50]])) == ["service", "lane"]  # service wins


def test_a_person_hidden_for_a_moment_does_not_change_the_length():
    queue = monitor(smooth_seconds=1.0)
    line = {1: 150, 2: 250, 3: 350}
    # Track 2 is hidden behind someone for 3 frames: the count drops, the length stays 3.
    play(queue, [line] * 10 + [{1: 150, 3: 350}] * 3 + [line] * 10)
    assert [count for _, count in queue.counts[10:13]] == [2, 2, 2]
    assert {length for _, length in queue.lengths[9:]} == {3}


def test_a_passer_by_crossing_the_lane_quickly_is_smoothed_away():
    queue = monitor(smooth_seconds=1.0)
    play(queue, [{1: 150, 2: 250}] * 10)
    for i in range(7):  # track 9 crosses the lane sideways at x 400, 40 px per frame
        points = np.array([[150, 50], [250, 50], [400, -60 + 40 * i]], dtype=float)
        queue.update(points, 10 + i, [1, 2, 9], points)
    assert max(count for _, count in queue.counts) == 3   # while it is in the lane ...
    assert max(length for _, length in queue.lengths) == 2  # ... 3 frames of 10: mean 2.3


def test_the_smoothing_window_is_time_on_a_live_source():
    queue = monitor(smooth_seconds=1.0)  # 10 frames
    # A live source processes every 5th frame: only frames of the last second are averaged.
    for k in range(6):
        step(queue, 5 * k, {1: 150, 2: 250, 3: 350})
    step(queue, 30, {1: 150})
    step(queue, 35, {1: 150})
    assert [length for _, length in queue.lengths][-2:] == [2, 1]  # (3+1)/2, then (1+1)/2


def test_the_length_follows_a_queue_that_grows():
    queue = monitor(smooth_seconds=1.0)
    play(queue, [{1: 150}] * 10 + [{1: 150, 2: 250}] * 10)
    assert [length for _, length in queue.lengths][9:20:5] == [1, 2, 2]  # 2 after half a second


# --- serves ------------------------------------------------------------------------------------


def test_a_serve_is_counted_once_at_the_frame_of_entering_the_service_zone():
    queue = monitor(serve_seconds=0.3)
    frames = [{1: 150}] * 10 + [{1: x} for x in (130, 110, 90, 70)] + [{1: 60}] * 6
    serves = play(queue, frames)
    assert serves == [logic.Serve(1, 12)]   # x 90 on frame 12, counted on frame 14
    assert queue.served_times == [1.2]
    assert queue.lengths[-1][1] == 0


def test_vanishing_from_the_service_zone_is_served():
    queue = monitor(serve_seconds=0.5)
    play(queue, [{1: 150}] * 10 + [{1: 90}] + [{}] * 5)  # one frame at the door, then gone
    assert [serve.frame for serve in queue.serves] == [10]


def test_a_brief_touch_of_the_service_zone_is_not_a_serve():
    queue = monitor(serve_seconds=0.5)
    play(queue, [{1: x} for x in [150] * 12 + [130, 110, 95, 95, 110, 130] + [150] * 5])
    assert queue.serves == []


def test_only_steps_from_the_lane_count_and_each_id_once():
    queue = monitor(serve_seconds=0.1)
    # Track 5 appears straight in the service zone (the staff member): not a serve.
    # Track 1 is served, steps back into the lane and is "served" again: one serve.
    play(queue, [{5: 50, 1: 150}] * 5 + [{5: 50, 1: 90}] * 3 + [{5: 50, 1: 150}] * 3
         + [{5: 50, 1: 90}] * 3)
    assert queue.serves == [logic.Serve(1, 5)]
    # Track 2 walks from outside straight into the service zone: not a serve either.
    play(queue, [{2: 50}] * 5, start=14)
    assert len(queue.serves) == 1


def test_stepping_outside_on_the_way_does_not_hide_the_lane():
    queue = monitor(serve_seconds=0.1)
    # In the lane, a frame with the feet just outside both polygons (a step sideways), then
    # the service zone: the last place that counts is still the lane.
    step(queue, 0, {1: 150})
    step(queue, 1, {1: 120}, y=120)
    step(queue, 2, {1: 90})
    assert [serve.frame for serve in queue.serves] == [2]


def test_a_missed_detection_in_the_service_zone_is_not_a_vanish():
    queue = monitor(serve_seconds=0.5)  # 5 frames
    # One frame in the service zone, missed by the detector for one frame, back in the lane.
    serves = play(queue, [{1: 150}] * 10 + [{1: 90}] + [{}] + [{1: 150}] * 10)
    assert serves == [] and queue.serves == []
    # Missed for four frames (less than serve_seconds), then still at the counter: one serve
    # once the stay is long enough, at the frame of entering.
    queue = monitor(serve_seconds=0.5)
    serves = play(queue, [{1: 150}] * 10 + [{1: 90}] + [{}] * 4 + [{1: 90}] * 3)
    assert serves == [logic.Serve(1, 10)]
    # Gone for serve_seconds: a vanish (through the door), counted on the fifth missing frame.
    queue = monitor(serve_seconds=0.5)
    assert play(queue, [{1: 150}] * 10 + [{1: 90}] + [{}] * 4) == []
    assert step(queue, 15, {}) == [logic.Serve(1, 10)]


def test_walking_off_sideways_from_the_service_zone_is_not_a_serve():
    queue = monitor(serve_seconds=0.5)
    # Lane -> service zone for two frames -> below both polygons (walked off), still tracked.
    play(queue, [{1: 150}] * 10 + [{1: 90}] * 2)
    for frame in range(12, 25):
        step(queue, frame, {1: 90}, y=160)
    assert queue.serves == []


# --- the estimate and the tables ---------------------------------------------------------------


def moving_line(frames: int) -> list[dict[int, float]]:
    """Five people 50 px apart; every 2 s the front one steps into the service zone (x 100) and
    is gone on the next frame, and the others close up at 10 px per frame."""
    people = {tid: 110 + 50 * k for k, tid in enumerate(range(1, 6))}
    result: list[dict[int, float]] = []
    for index in range(frames):
        front = min(people, key=people.get) if people else None
        if front is not None and people[front] == 100:
            del people[front]
        elif front is not None and index % 20 == 0 and index:
            people[front] = 100
        for k, tid in enumerate(sorted(people, key=people.get)):
            if people[tid] != 100:
                people[tid] = max(110 + 50 * k, people[tid] - 10)
        result.append(dict(people))
    return result


def test_time_per_serve_estimate_and_little():
    queue = monitor(smooth_seconds=0, serve_seconds=0.1, estimate_intervals=2)
    play(queue, moving_line(81))
    assert queue.served_times == pytest.approx([2.0, 4.0, 6.0, 8.0])
    assert queue.queue_length() == 1
    assert queue.time_per_serve() == pytest.approx(2.0)
    assert queue.estimate() == pytest.approx(2.0)  # 1 person x 2 s
    stats = queue.stats()
    assert stats["served"] == 4
    assert stats["served_per_min"] == pytest.approx(4 * 60 / 8.1, abs=0.01)
    assert stats["mean_time_per_serve_s"] == 2.0
    assert stats["wait_if_you_join_now_s"] == 2.0
    assert stats["little_mean_wait_s"] == pytest.approx(stats["queue_mean"] * 8.1 / 4, abs=0.1)
    assert stats["queue_max"] == 5 and stats["duration_s"] == 8.1


def test_frames_table_has_one_row_per_frame():
    queue = monitor(smooth_seconds=0, serve_seconds=0.1)
    play(queue, moving_line(45))
    rows = queue.frames()
    assert len(rows) == 45
    assert list(rows[0]) == ["frame", "time_s", "in_lane", "queue_length", "served_so_far",
                             "wait_if_you_join_now_s"]
    assert [rows[k]["served_so_far"] for k in (19, 20, 39, 40)] == [0, 1, 1, 2]
    assert rows[19]["wait_if_you_join_now_s"] is None          # no time per serve yet
    assert rows[44]["wait_if_you_join_now_s"] == pytest.approx(3 * 2.0)


def test_time_bins():
    queue = monitor(smooth_seconds=0, serve_seconds=0.1)
    play(queue, [{1: 110, 2: 300}] * 40 + [{1: 100, 2: 300}] + [{2: 300}] * 19)
    bins = queue.time_bins(3.0)
    assert [(row["start_s"], row["end_s"]) for row in bins] == [(0, 3), (3, 6)]
    assert [row["served"] for row in bins] == [0, 1]
    assert [row["served_per_min"] for row in bins] == [0.0, 20.0]
    assert [row["queue_max"] for row in bins] == [2, 2]
    assert bins[1]["queue_mean"] == pytest.approx((10 * 2 + 20 * 1) / 30, abs=0.01)
    with pytest.raises(ValueError):
        queue.time_bins(0)
    assert monitor().time_bins(5.0) == []


def test_the_chart_draws_runs_longer_than_two_hours():
    queue = monitor()
    step(queue, 0, {1: 150})
    step(queue, FPS * 3 * 3600, {1: 150})  # a live source: 3 h later
    assert pipeline.queue_chart(queue).shape == (480, 1200, 3)


def test_invalid_input_is_rejected():
    queue = monitor()
    step(queue, 5, {})
    with pytest.raises(ValueError, match="increase"):
        step(queue, 5, {})
    with pytest.raises(ValueError, match="same length"):
        queue.update(np.zeros((0, 2)), 6, [1, 2], np.zeros((1, 2)))
    with pytest.raises(ValueError, match="negative"):
        logic.Rules(smooth_seconds=-1)
    with pytest.raises(ValueError, match="estimate_intervals"):
        logic.Rules(estimate_intervals=0)
    with pytest.raises(ValueError, match="fps"):
        logic.QueueMonitor(LANE, SERVICE, 0)
    with pytest.raises(ValueError, match="3 points"):
        logic.QueueMonitor(LANE[:2], SERVICE, FPS)


# --- configuration -----------------------------------------------------------------------------


def test_default_config_loads_with_its_sample_and_geometry():
    config = load_config(Path(pipeline.__file__).with_name("config.yaml"),
                         pipeline.QueueMonitorConfig)
    assert config.source.name == "sample.mp4" and config.model.weights == "yolo26n-seg.pt"
    lane = config.lane.to_pixels(1280, 720, exact=True)
    service = config.service.to_pixels(1280, 720, exact=True)
    # The lane ends where the service zone starts (x 780 px), at the staff member.
    assert lane[:, 0].max() == pytest.approx(780, abs=0.5)
    assert service[:, 0].min() == pytest.approx(780, abs=0.5)


def test_geometry_text_round_trips_and_rejects_bad_input():
    text = """
lane: {points: [[0.1, 0.5], [0.9, 0.5], [0.9, 0.9]]}
service: [[0, 0.5], [0.1, 0.5], [0.1, 0.9]]
"""
    lane, service = pipeline.parse_geometry(text)
    assert lane.name == "lane" and service.points[1] == (0.1, 0.5)
    assert pipeline.parse_geometry(pipeline.geometry_to_yaml(lane, service)) == (lane, service)
    with pytest.raises(ValueError):
        pipeline.parse_geometry(text.replace("0.9, 0.9", "1.5, 0.9"))
    with pytest.raises(ValueError):
        pipeline.parse_geometry("lane: [[0, 0], [1, 0]]\nservice: [[0, 0], [1, 0], [1, 1]]")
    with pytest.raises(ValueError, match="lane"):
        pipeline.parse_geometry("[1, 2]")


# --- the whole pipeline on a synthetic video ---------------------------------------------------

WIDTH, HEIGHT_PX, FRAMES = 320, 240, 80
RED = (40, 40, 230)
PERSON = 0


@register_backend("fake-queue")
class RedPersonSegmenter(Segmenter):
    """Finds red rectangles ("people") by thresholding; returns real masks."""

    def __init__(self, config: ModelConfig) -> None:
        self.device = "cpu"

    @property
    def class_names(self) -> dict[int, str]:
        return {PERSON: "person"}

    def predict(self, frame: np.ndarray) -> sv.Detections:
        blue, green, red = (frame[..., i].astype(int) for i in range(3))
        mask = (red > 150) & (green < 100) & (blue < 100)
        count, labels = cv2.connectedComponents(mask.astype(np.uint8))
        boxes, masks = [], []
        for label in range(1, count):
            component = labels == label
            if component.sum() < 50:
                continue
            ys, xs = np.nonzero(component)
            boxes.append([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1])
            masks.append(component)
        if not boxes:
            return sv.Detections.empty()
        return sv.Detections(
            xyxy=np.array(boxes, dtype=np.float32),
            mask=np.array(masks),
            confidence=np.full(len(boxes), 0.9, dtype=np.float32),
            class_id=np.full(len(boxes), PERSON),
        )


def feet_of(index: int) -> list[tuple[int, int]]:
    """Foot points on frame ``index``.

    A: in the queue from the start (x 130), walks to the counter at 5 px per frame from frame
    24 (x 95, inside the service zone, on frame 30) and boards (gone) from frame 45.
    B: walks in from the right (frames 10-19) and waits at x 240 to the end.
    """
    people = []
    if index < 45:
        people.append((max(60, 130 - 5 * max(0, index - 23)), 200))
    if index >= 10:
        people.append((340 - 10 * min(index - 10, 10), 200))
    return people


def write_synthetic_video(path: Path) -> None:
    with VideoWriter(path, fps=FPS, crf=18) as writer:
        for index in range(FRAMES):
            frame = np.full((HEIGHT_PX, WIDTH, 3), 30, dtype=np.uint8)
            for x, y in feet_of(index):
                cv2.rectangle(frame, (x - 15, y - 60), (x + 15, y), RED, -1)
            writer.write(frame)


def make_config(tmp_path: Path, source: Path):
    return pipeline.QueueMonitorConfig(
        source=source,
        output_dir=tmp_path / "out",
        model=ModelConfig(backend="fake-queue"),
        lane={"name": "lane", "points": [[0.3, 0.6], [1.0, 0.6], [1.0, 1.0], [0.3, 1.0]]},
        service={"name": "service", "points": [[0.0, 0.6], [0.3, 0.6], [0.3, 1.0], [0.0, 1.0]]},
        rules={"smooth_seconds": 0.5},
        bin_seconds=4,
    )


def test_pipeline_counts_the_queue_and_writes_all_outputs(tmp_path: Path):
    source = tmp_path / "synthetic.mp4"
    write_synthetic_video(source)
    config = make_config(tmp_path, source)
    result = run_pipeline(pipeline.QueueMonitorPipeline(config), source, config.output_dir)

    assert result.frames == FRAMES
    summary = json.loads(result.summary_path.read_text(encoding="utf-8"))
    assert summary["served"] == 1
    assert summary["served_times_s"] == [pytest.approx(3.0, abs=0.15)]
    assert summary["queue_max"] == 2 and summary["queue_now"] == 1
    assert summary["model"]["backend"] == "fake-queue"
    assert [row["served"] for row in summary["bins"]] == [1, 0]

    with result.table_path.open(encoding="utf-8", newline="") as handle:
        bins = list(csv.DictReader(handle))
    assert [row["served"] for row in bins] == ["1", "0"]
    with result.extras["frames"].open(encoding="utf-8", newline="") as handle:
        frames = list(csv.DictReader(handle))
    assert len(frames) == FRAMES and frames[-1]["served_so_far"] == "1"
    assert frames[5]["in_lane"] == "1" and frames[25]["in_lane"] == "2"

    annotated = video_info(result.video_path)
    assert (annotated.width, annotated.height, annotated.total_frames) == (WIDTH, HEIGHT_PX,
                                                                           FRAMES)
    chart = cv2.imread(str(result.extras["chart"]))
    assert chart is not None and chart.shape == (480, 1200, 3) and chart.std() > 10


def test_pipeline_draws_on_frames_without_people(tmp_path: Path):
    source = tmp_path / "synthetic.mp4"
    write_synthetic_video(source)
    config = make_config(tmp_path, source)
    project = pipeline.QueueMonitorPipeline(config)
    project.start(video_info(source))
    empty = np.full((HEIGHT_PX, WIDTH, 3), 30, dtype=np.uint8)
    scene = project.process(empty, 0)
    assert scene.shape == empty.shape
    assert not np.array_equal(scene, empty)  # zones and panel are drawn
    assert project.table() == [{"start_s": 0.0, "end_s": 0.1, "queue_mean": 0.0,
                                "queue_max": 0, "served": 0, "served_per_min": 0.0}]
    assert pipeline.queue_chart(project.monitor).shape == (480, 1200, 3)
