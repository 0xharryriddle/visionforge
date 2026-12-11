"""Conveyor counting: throughput logic without a model, and the pipeline end to end.

The end-to-end test draws red squares sliding right across a vertical counting line on a
synthetic video; a connected-components "segmenter" stands in for YOLO, so tracking,
counting (one item wobbles back and forth over the line), throughput, drawing, encoding and
the JSON/CSV exports all run without weights.
"""

from __future__ import annotations

import csv
import json
import math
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

logic = load_project_module("conveyor-counting", "logic")


# -- rolling rate ------------------------------------------------------------------------


def test_steady_line_gives_the_known_rate():
    times = [2.0 * k for k in range(1, 31)]  # one item every 2 s -> 30 per minute
    assert logic.rolling_rate(times, now=40.0, window=30.0) == pytest.approx(30.0)
    assert logic.rolling_rate(times, now=60.0, window=10.0) == pytest.approx(30.0)


def test_rate_window_is_half_open():
    # (now - window, now]: an item exactly ``window`` seconds ago has left the window.
    assert logic.rolling_rate([10.0, 20.0], now=20.0, window=10.0) == pytest.approx(6.0)


def test_rate_never_extrapolates_before_a_full_window():
    # 3 items in the first 6 s of a 30 s window: 6 per minute, not 30 - no start-up spike.
    assert logic.rolling_rate([1.0, 2.0, 3.0], now=6.0, window=30.0) == pytest.approx(6.0)
    assert logic.rolling_rate([0.5], now=0.5, window=10.0) == pytest.approx(6.0)
    assert logic.rolling_rate([], now=0.0, window=30.0) == 0.0


def test_peak_rate_finds_the_burst():
    times = [1.0, 2.0, *[20.0 + 0.5 * k for k in range(10)], 40.0]  # 10 items in 4.5 s
    assert logic.peak_rate(times, duration=60.0, window=10.0) == pytest.approx(60.0)
    # Shorter than one window: the mean rate over the whole video.
    assert logic.peak_rate([1.0, 2.0], duration=6.0, window=30.0) == pytest.approx(20.0)
    assert logic.peak_rate([], duration=60.0, window=10.0) == 0.0


# -- gaps and stoppages ------------------------------------------------------------------


def test_gaps_between_consecutive_items():
    assert logic.gaps([5.0, 1.0, 2.5]) == pytest.approx([1.5, 2.5])
    assert logic.gaps([3.0]) == []


def test_long_gap_opens_and_closes_one_stoppage():
    stops = logic.stoppages([1.0, 2.0, 10.0, 11.0], duration=12.0, threshold=5.0)
    assert len(stops) == 1
    stop = stops[0]
    assert (stop.start_s, stop.end_s, stop.flagged_at_s) == (2.0, 10.0, 7.0)
    assert stop.duration_s == pytest.approx(8.0)
    assert not stop.ongoing


def test_starved_start_and_stopped_end_are_stoppages():
    stops = logic.stoppages([7.0], duration=20.0, threshold=5.0)
    assert [(s.start_s, s.end_s, s.ongoing) for s in stops] == [(0.0, 7.0, False),
                                                                (7.0, 20.0, True)]
    # A gap of exactly the threshold is not a stoppage.
    assert logic.stoppages([5.0, 10.0], duration=10.0, threshold=5.0) == []


def test_no_crossings_at_all():
    stops = logic.stoppages([], duration=12.0, threshold=5.0)
    assert [(s.start_s, s.end_s, s.flagged_at_s, s.ongoing) for s in stops] == [
        (0.0, 12.0, 5.0, True)]
    assert logic.stoppages([], duration=3.0, threshold=5.0) == []

    summary = logic.throughput_summary([], duration=12.0, window=30.0, stop_after=5.0)
    assert summary["total"] == 0
    assert summary["mean_rate_per_min"] == 0.0
    assert summary["peak_rate_per_min"] == 0.0
    assert summary["longest_gap_s"] is None and summary["mean_gap_s"] is None
    assert summary["first_item_s"] is None
    assert summary["stopped_s"] == pytest.approx(7.0)
    json.dumps(summary)  # JSON-serialisable

    rows = logic.time_bins([], duration=12.0, bin_seconds=5.0, stopped=stops)
    assert [row["items"] for row in rows] == [0, 0, 0]
    assert [row["stopped_s"] for row in rows] == [0.0, 5.0, 2.0]

    meter = logic.ThroughputMeter(window=30.0, stop_after=5.0)
    assert meter.state(4.0).stopped is False
    assert meter.state(6.0) == logic.MeterState(total=0, rate_per_min=0.0, since_last_s=6.0,
                                                stopped=True)


# -- time bins and summary ---------------------------------------------------------------


def test_time_bins_count_rate_and_idle_time():
    times = [1.0, 2.0, 3.0, 14.0, 15.0]
    stops = logic.stoppages(times, duration=17.0, threshold=5.0)  # idle 3 -> 14
    rows = logic.time_bins(times, duration=17.0, bin_seconds=5.0, stopped=stops)
    assert [(row["start_s"], row["end_s"]) for row in rows] == [(0, 5), (5, 10), (10, 15),
                                                                (15, 17)]
    assert [row["items"] for row in rows] == [3, 0, 1, 1]
    assert [row["rate_per_min"] for row in rows] == [36.0, 0.0, 12.0, 30.0]
    # Flagged from 8 s (3 + 5) until the next item at 14 s.
    assert [row["stopped_s"] for row in rows] == [0.0, 2.0, 4.0, 0.0]
    assert sum(row["items"] for row in rows) == len(times)


def test_bin_labels_stay_distinct_for_fractional_bins():
    assert logic.format_clock(75.0) == "1:15"
    assert logic.format_clock(2.5) == "0:02.5"
    assert logic.format_clock(59.96) == "1:00"
    for bin_seconds in (2.5, 0.5):
        rows = logic.time_bins([], duration=6.0, bin_seconds=bin_seconds)
        labels = [f"{logic.format_clock(r['start_s'])}-{logic.format_clock(r['end_s'])}"
                  for r in rows]
        assert len(set(labels)) == len(labels)
    assert labels[:3] == ["0:00-0:00.5", "0:00.5-0:01", "0:01-0:01.5"]


def test_item_exactly_at_the_end_lands_in_the_last_bin():
    rows = logic.time_bins([10.0], duration=10.0, bin_seconds=5.0)
    assert [row["items"] for row in rows] == [0, 1]


def test_throughput_summary():
    summary = logic.throughput_summary([1.0, 2.0, 3.0, 14.0, 15.0], duration=20.0,
                                       window=10.0, stop_after=5.0)
    assert summary["total"] == 5
    assert summary["mean_rate_per_min"] == pytest.approx(15.0)
    assert summary["peak_rate_per_min"] == pytest.approx(18.0)  # 3 items in the first full window
    assert summary["longest_gap_s"] == pytest.approx(11.0)
    assert summary["mean_gap_s"] == pytest.approx(3.5)
    assert [s["start_s"] for s in summary["stoppages"]] == [3.0]
    assert summary["stopped_s"] == pytest.approx(6.0)


def test_meter_tracks_the_live_state():
    meter = logic.ThroughputMeter(window=10.0, stop_after=3.0)
    for t in (1.0, 2.0, 3.0):
        meter.add(t)
    state = meter.state(4.0)
    assert state.total == 3
    assert state.rate_per_min == pytest.approx(18.0)  # 3 items in the 10 s window
    assert state.since_last_s == pytest.approx(1.0) and not state.stopped
    assert meter.state(6.5).stopped
    with pytest.raises(ValueError):
        meter.add(2.0)  # out of order


def test_drop_oversized_removes_the_belt_segmented_as_an_item():
    boxes = np.array([[0, 0, 20, 20], [0, 0, 90, 90]], dtype=np.float32)  # 4% and 81%
    detections = sv.Detections(xyxy=boxes, class_id=np.array([0, 0]))
    kept = logic.drop_oversized(detections, (100, 100), max_fraction=0.2)
    assert len(kept) == 1 and kept.xyxy[0].tolist() == [0, 0, 20, 20]
    assert len(logic.drop_oversized(detections, (100, 100), max_fraction=None)) == 2
    assert len(logic.drop_oversized(sv.Detections.empty(), (100, 100), 0.2)) == 0


def test_invalid_arguments_are_rejected():
    with pytest.raises(ValueError):
        logic.rolling_rate([1.0], now=5.0, window=0)
    with pytest.raises(ValueError):
        logic.stoppages([1.0], duration=5.0, threshold=0)
    with pytest.raises(ValueError):
        logic.time_bins([1.0], duration=5.0, bin_seconds=-1)
    with pytest.raises(ValueError):
        logic.gaps([1.0, float("nan")])


# -- the pipeline, end to end with a fake model ------------------------------------------

WIDTH, HEIGHT, FPS, FRAMES = 320, 240, 10, 90
LINE_X, SIZE = 160, 30


@register_backend("fake-conveyor-blobs")
class BlobSegmenter(Segmenter):
    """Every red blob is one item: connected components of a colour threshold, real masks."""

    def __init__(self, config: ModelConfig) -> None:
        self.device = "cpu"

    @property
    def class_names(self) -> dict[int, str]:
        return {0: "suitcase"}

    def predict(self, frame: np.ndarray) -> sv.Detections:
        blue, green, red = (frame[..., i].astype(int) for i in range(3))
        binary = ((red > 150) & (green < 100) & (blue < 100)).astype(np.uint8)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(binary)
        boxes, masks = [], []
        for label in range(1, count):
            x, y, w, h, area = stats[label]
            if area >= 50:
                boxes.append([x, y, x + w, y + h])
                masks.append(labels == label)
        if not boxes:
            return sv.Detections.empty()
        return sv.Detections(
            xyxy=np.array(boxes, dtype=np.float32),
            mask=np.array(masks),
            confidence=np.full(len(boxes), 0.9, dtype=np.float32),
            class_id=np.zeros(len(boxes), dtype=int),
        )


def item_positions(frame: int) -> list[tuple[float, float]]:
    """Centres of the items on ``frame``; each item has its own lane (y)."""
    items = []
    if frame < 35:                                   # A: crosses x=160 at frame ~18
        items.append((20 + 8 * frame, 45))
    if 8 <= frame < 43:                              # B: crosses at frame ~26
        items.append((20 + 8 * (frame - 8), 120))
    if 10 <= frame < 60:                             # C: reaches the line, wobbles on it
        if frame < 25:
            x = 40 + 8 * (frame - 10)
        elif frame < 45:
            x = LINE_X + 12 * math.sin((frame - 25) * math.pi / 3)
        else:
            x = LINE_X + 8 * (frame - 45)
        items.append((x, 195))
    if 60 <= frame < 85:                             # D: after a pause, crosses at ~78
        items.append((20 + 8 * (frame - 60), 120))
    return items


def write_synthetic_video(path: Path) -> None:
    with VideoWriter(path, fps=FPS, crf=18) as writer:
        for index in range(FRAMES):
            frame = np.full((HEIGHT, WIDTH, 3), 30, dtype=np.uint8)
            for x, y in item_positions(index):
                half = SIZE // 2
                cv2.rectangle(frame, (round(x) - half, y - half), (round(x) + half, y + half),
                              (0, 0, 255), -1)
            writer.write(frame)


def make_config(project, tmp_path: Path, source: Path):
    return project.ConveyorCountingConfig(
        source=source,
        output_dir=tmp_path / "out",
        model=ModelConfig(backend="fake-conveyor-blobs"),
        line={"start": (0.5, 0.0), "end": (0.5, 1.0)},
        throughput={"window_seconds": 5, "stop_after_seconds": 3, "bin_seconds": 3},
    )


def test_pipeline_counts_each_item_once_and_reports_throughput(tmp_path: Path):
    project = load_project_module("conveyor-counting", "pipeline")
    source = tmp_path / "belt.mp4"
    write_synthetic_video(source)
    config = make_config(project, tmp_path, source)

    result = run_pipeline(project.ConveyorCountingPipeline(config), source, config.output_dir)

    assert result.frames == FRAMES
    summary = json.loads(result.summary_path.read_text(encoding="utf-8"))
    # Four items, the wobbling one included, each counted exactly once.
    assert summary["total"] == 4
    crossings = summary["crossings"]
    assert len({row["tracker_id"] for row in crossings}) == 4
    assert {row["class"] for row in crossings} == {"suitcase"}
    times = [row["time_s"] for row in crossings]
    assert times == sorted(times)
    assert times[0] == pytest.approx(1.8, abs=0.25) and times[-1] == pytest.approx(7.8, abs=0.25)
    assert crossings[0]["gap_s"] is None
    assert summary["longest_gap_s"] == pytest.approx(times[-1] - times[-2], abs=0.01)
    # The pause between the third and the fourth item is the only stoppage.
    assert len(summary["stoppages"]) == 1
    assert summary["stoppages"][0]["start_s"] == pytest.approx(times[2], abs=0.01)
    assert summary["stoppages"][0]["end_s"] == pytest.approx(times[3], abs=0.01)
    assert summary["mean_rate_per_min"] == pytest.approx(4 * 60 / 9.0, abs=0.01)
    assert summary["directions"]["in"] + summary["directions"]["out"] == 4

    # Main CSV: one row per 3 s bin, then TOTAL.
    assert [row["time"] for row in result.table] == ["0:00-0:03", "0:03-0:06", "0:06-0:09",
                                                     "TOTAL"]
    assert sum(row["items"] for row in result.table[:-1]) == 4
    assert result.table[-1]["items"] == 4
    with result.table_path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert list(rows[0]) == ["time", "items", "rate_per_min", "stopped_s"]
    assert rows[-1]["time"] == "TOTAL" and rows[-1]["items"] == "4"

    # Extra CSV from the finish hook: one row per counted item.
    assert set(result.extras) == {"crossings"}
    with result.extras["crossings"].open(encoding="utf-8", newline="") as handle:
        items = list(csv.DictReader(handle))
    assert [row["item"] for row in items] == ["1", "2", "3", "4"]

    annotated = video_info(result.video_path)
    assert (annotated.width, annotated.height, annotated.total_frames) == (WIDTH, HEIGHT, FRAMES)


def test_pipeline_with_no_crossings(tmp_path: Path):
    project = load_project_module("conveyor-counting", "pipeline")
    source = tmp_path / "belt.mp4"
    write_synthetic_video(source)
    config = make_config(project, tmp_path, source)

    result = run_pipeline(project.ConveyorCountingPipeline(config), source, config.output_dir,
                          max_frames=12)  # nothing has reached the line yet

    assert result.summary["total"] == 0
    assert result.summary["crossings"] == []
    assert result.table[-1] == {"time": "TOTAL", "items": 0, "rate_per_min": 0.0,
                                "stopped_s": 0.0}
    header = result.extras["crossings"].read_text(encoding="utf-8").strip()
    assert header == ",".join(project.CROSSING_COLUMNS)


def test_default_config_loads():
    project = load_project_module("conveyor-counting", "pipeline")
    folder = PROJECTS_DIR / "conveyor-counting"
    config = load_config(folder / "config.yaml", project.ConveyorCountingConfig)
    assert config.model.classes == ["suitcase"]
    assert config.model.weights.endswith("-seg.pt")
    assert config.max_box_area is not None and 0 < config.max_box_area < 1
    assert config.source.name == "sample.mp4" and config.source.is_file()
    assert config.output_dir.name == "conveyor-counting"
    assert config.throughput.stop_after_seconds > 0
    assert len(config.annotation.palette) >= 2  # to come / counted
    start, end = config.line.to_pixels(1280, 720)
    assert start != end
