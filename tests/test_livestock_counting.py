"""Livestock counting: the logic that decides the numbers, then the whole pipeline.

The unit tests feed synthetic counts and tracks to ``projects/livestock-counting/logic.py``.
The end-to-end test runs the real pipeline (tracking, counting, drawing, encoding, JSON/CSV)
on a synthetic video with a colour-threshold "segmenter" standing in for YOLO.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import supervision as sv
from conftest import load_project_module, make_detections

from core.config import ModelConfig, load_config
from core.models import Segmenter, available_backends, build_segmenter, register_backend
from core.runner import run_pipeline
from core.video import VideoWriter, video_info

logic = load_project_module("livestock-counting", "logic")

COW, SHEEP = 0, 1
NAMES = {COW: "cow", SHEEP: "sheep"}


# -- smoothing --------------------------------------------------------------------------------


def test_frames_for_rounds_and_can_force_odd():
    assert logic.frames_for(0.5, 30) == 15
    assert logic.frames_for(0.4, 25) == 10
    assert logic.frames_for(0.4, 25, odd=True) == 11
    assert logic.frames_for(0.0, 30) == 1  # never zero


def test_median_smoothing_removes_one_frame_dips_and_spikes():
    smoother = logic.CountSmoother(window=5)
    raw = [4, 4, 4, 2, 4, 4, 9, 4, 4, 4]  # an occlusion dip and a ghost spike
    smoothed = [smoother.update({"cow": value})["cow"] for value in raw]
    assert smoothed[4:] == [4] * 6
    assert max(smoothed) == 4


def test_smoothing_follows_a_real_change_with_a_short_lag():
    smoother = logic.CountSmoother(window=5)
    smoothed = [smoother.update({"cow": value})["cow"] for value in [3] * 5 + [6] * 5]
    assert smoothed[:5] == [3] * 5
    assert smoothed[5:7] == [3, 3]  # lag of window // 2 frames
    assert smoothed[7:] == [6, 6, 6]


def test_smoother_reports_total_and_handles_classes_that_disappear():
    smoother = logic.CountSmoother(window=1)
    assert smoother.update({"cow": 2, "sheep": 3}) == {"cow": 2, "sheep": 3, "total": 5}
    assert smoother.update({"cow": 1}) == {"cow": 1, "sheep": 0, "total": 1}


def test_smoother_window_is_in_video_frames_on_a_live_source():
    # A 5-frame window on a source processed every 5th frame holds one frame: no smoothing,
    # as at 5 frames of real time, instead of a 25-frame median.
    smoother = logic.CountSmoother(window=5)
    smoothed = [smoother.update({"cow": value}, index)["cow"]
                for index, value in zip(range(0, 50, 5), [3] * 5 + [6] * 5, strict=True)]
    assert smoothed == [3] * 5 + [6] * 5
    # Consecutive indices behave as without them.
    by_index, plain = logic.CountSmoother(window=3), logic.CountSmoother(window=3)
    raw = [4, 4, 1, 4, 4, 7, 7]
    assert [by_index.update({"cow": v}, i)["cow"] for i, v in enumerate(raw)] == [
        plain.update({"cow": v})["cow"] for v in raw]


def test_smoother_rejects_bad_window():
    with pytest.raises(ValueError):
        logic.CountSmoother(window=0)


# -- peak and per-second series ----------------------------------------------------------


def test_peak_keeps_the_maximum_and_the_first_frame_it_was_reached():
    peaks = logic.PeakTracker()
    for index, value in enumerate([1, 3, 5, 5, 2]):
        peaks.update({"total": value}, index)
    assert peaks.get("total") == 5
    assert peaks.frame["total"] == 2
    assert peaks.get("sheep") == 0  # never seen


def test_second_series_averages_frames_within_each_second():
    series = logic.SecondSeries(fps=4)
    for index, value in enumerate([2, 2, 4, 4, 1, 1, 1, 1, 7]):
        series.update({"cow": value, "total": value}, index)
    assert series.rows() == [
        {"second": 0, "cow": 3.0, "total": 3.0},
        {"second": 1, "cow": 1.0, "total": 1.0},
        {"second": 2, "cow": 7.0, "total": 7.0},  # a partial last second
    ]


def test_second_series_handles_fractional_fps():
    series = logic.SecondSeries(fps=2.5)
    for index in range(5):
        series.update({"total": index}, index)
    assert [row["second"] for row in series.rows()] == [0, 1]
    assert series.rows()[0]["total"] == 1.0  # frames 0, 1, 2


# -- counting by class and unique ids ---------------------------------------------------------


def test_count_by_class_includes_zero_classes():
    detections = make_detections({1: (10, 10, COW), 2: (50, 50, COW)})
    assert logic.count_by_class(detections, NAMES) == {"cow": 2, "sheep": 0}
    assert logic.count_by_class(sv.Detections.empty(), NAMES) == {"cow": 0, "sheep": 0}


def test_unique_tracks_ignores_short_lived_ghost_ids():
    unique = logic.UniqueTracks(min_frames=3)
    for index in range(10):
        objects = {1: (10, 10, COW), 2: (60, 10, SHEEP)}
        if index == 4:
            objects[99] = (100, 100, COW)  # one-frame ghost
        if index in (6, 7):
            objects[50] = (100, 100, SHEEP)  # two-frame ghost
        unique.update(make_detections(objects), index)
    assert unique.confirmed() == {1: COW, 2: SHEEP}
    assert unique.total == 2
    assert unique.rejected == 2
    assert unique.by_class(NAMES) == {"cow": 1, "sheep": 1}


def test_unique_tracks_counts_frames_not_consecutive_frames():
    unique = logic.UniqueTracks(min_frames=3)
    for index in (0, 5, 9):  # seen on three separate frames
        unique.update(make_detections({7: (10, 10, COW)}), index)
    assert unique.is_confirmed(7)


def test_unique_tracks_count_skipped_frames_on_a_live_source():
    unique = logic.UniqueTracks(min_frames=10)
    for index in range(0, 15, 5):  # every 5th frame processed: seen for 15 video frames
        unique.update(make_detections({4: (10, 10, COW)}), index, frames=5)
    unique.update(make_detections({8: (50, 10, COW)}), 15, frames=5)  # one sighting
    assert unique.confirmed() == {4: COW}


def test_unique_tracks_takes_the_majority_class_of_each_id():
    unique = logic.UniqueTracks(min_frames=1)
    for index, class_id in enumerate([SHEEP, COW, SHEEP, SHEEP]):
        unique.update(make_detections({3: (10, 10, class_id)}), index)
    assert unique.confirmed() == {3: SHEEP}


def test_unique_tracks_counts_an_id_switch_twice():
    """Documented limitation: a re-identified animal gets a new id and is counted again."""
    unique = logic.UniqueTracks(min_frames=2)
    for index in range(4):
        unique.update(make_detections({1: (10, 10, COW)}), index)
    for index in range(4, 8):  # same animal, tracker lost it and gave it id 2
        unique.update(make_detections({2: (12, 10, COW)}), index)
    assert unique.total == 2


def test_unique_tracks_requires_tracker_ids():
    detections = sv.Detections(xyxy=np.array([[0, 0, 5, 5]], dtype=float),
                               class_id=np.array([0]))
    with pytest.raises(ValueError):
        logic.UniqueTracks().update(detections, 0)


# -- configuration ----------------------------------------------------------------------------


def test_default_config_is_valid_and_the_line_is_optional(tmp_path: Path):
    project = load_project_module("livestock-counting", "pipeline")
    folder = Path(project.__file__).parent
    config = load_config(folder / "config.yaml", project.LivestockCountingConfig)
    assert config.source.is_file()
    assert config.line is not None and config.model.classes
    static = tmp_path / "static.yaml"
    static.write_text("source: herd.mp4\noutput_dir: out\n", encoding="utf-8")
    assert load_config(static, project.LivestockCountingConfig).line is None


# -- the opt-in tiled backend -----------------------------------------------------------------


def test_tiled_backend_is_registered_and_rejects_unknown_options():
    load_project_module("livestock-counting", "pipeline")  # importing it registers the backend
    assert "yolo-seg-tiled" in available_backends()
    with pytest.raises(ValueError, match="slices"):  # checked before any weights are loaded
        build_segmenter(ModelConfig(backend="yolo-seg-tiled", options={"slices": 4}))


# -- end to end with a fake model -------------------------------------------------------------

WIDTH, HEIGHT, FRAMES, FPS = 320, 240, 50, 25
COLOURS = {COW: (0, 0, 255), SHEEP: (255, 255, 255)}  # red "cow", white "sheep" (BGR)


@register_backend("fake-livestock")
class ColourSegmenter(Segmenter):
    """Finds red blobs (cows) and white blobs (sheep) by thresholding; returns real masks."""

    def __init__(self, config: ModelConfig) -> None:
        self.device = "cpu"

    @property
    def class_names(self) -> dict[int, str]:
        return dict(NAMES)

    def predict(self, frame: np.ndarray) -> sv.Detections:
        blue, green, red = (frame[..., i].astype(int) for i in range(3))
        layers = {
            COW: (red > 150) & (green < 100) & (blue < 100),
            SHEEP: (red > 200) & (green > 200) & (blue > 200),
        }
        boxes, masks, class_ids = [], [], []
        for class_id, layer in layers.items():
            count, labels = cv2.connectedComponents(layer.astype(np.uint8))
            for label in range(1, count):
                mask = labels == label
                if mask.sum() < 50:
                    continue
                ys, xs = np.nonzero(mask)
                boxes.append([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1])
                masks.append(mask)
                class_ids.append(class_id)
        if not boxes:
            return sv.Detections.empty()
        return sv.Detections(
            xyxy=np.array(boxes, dtype=np.float32),
            mask=np.array(masks),
            confidence=np.full(len(boxes), 0.9, dtype=np.float32),
            class_id=np.array(class_ids),
        )


def write_synthetic_video(path: Path) -> None:
    """Two cows walk left to right across x = 160; one sheep grazes still on the left.

    The second cow only enters at frame 10, so the live count goes 2 -> 3 -> 2 (when the
    first cow leaves the frame).
    """
    with VideoWriter(path, fps=FPS, crf=18) as writer:
        for index in range(FRAMES):
            frame = np.full((HEIGHT, WIDTH, 3), 40, dtype=np.uint8)
            cv2.circle(frame, (40, 200), 14, COLOURS[SHEEP], -1)
            first_x = 60 + index * 6  # leaves the frame around index 45
            if first_x < WIDTH - 20:
                cv2.rectangle(frame, (first_x - 15, 40), (first_x + 15, 70), COLOURS[COW], -1)
            if index >= 10:
                second_x = 20 + (index - 10) * 6
                cv2.rectangle(frame, (second_x - 15, 120), (second_x + 15, 150),
                              COLOURS[COW], -1)
            writer.write(frame)


def make_config(project, tmp_path: Path, **updates):
    return project.LivestockCountingConfig(
        source=tmp_path / "synthetic.mp4",
        output_dir=tmp_path / "out",
        model=ModelConfig(backend="fake-livestock"),
        counting={"smoothing_seconds": 0.2, "min_track_seconds": 0.4},
        **updates,
    )


def test_pipeline_with_a_line_counts_crossings_peak_and_unique_ids(tmp_path: Path):
    project = load_project_module("livestock-counting", "pipeline")
    write_synthetic_video(tmp_path / "synthetic.mp4")
    # A vertical line drawn top to bottom: moving right is "in".
    config = make_config(project, tmp_path, line={"start": (0.5, 0.0), "end": (0.5, 1.0)})
    result = run_pipeline(project.LivestockCountingPipeline(config), config.source,
                          config.output_dir)

    assert result.frames == FRAMES
    rows = {row["class"]: row for row in result.table}
    assert list(rows) == ["cow", "sheep", "TOTAL"]
    assert rows["cow"] | {"average": None} == {"class": "cow", "peak": 2, "average": None,
                                               "unique_ids": 2, "in": 2, "out": 0,
                                               "crossed": 2}
    assert rows["sheep"]["peak"] == 1 and rows["sheep"]["crossed"] == 0
    assert rows["TOTAL"]["peak"] == 3
    assert rows["TOTAL"]["unique_ids"] == 3
    assert rows["TOTAL"]["crossed"] == 2

    annotated = video_info(result.video_path)
    assert (annotated.width, annotated.height, annotated.total_frames) == (WIDTH, HEIGHT, FRAMES)

    summary = json.loads(result.summary_path.read_text(encoding="utf-8"))
    assert summary["headline"] == {"crossed_line": 2, "peak_simultaneous": 3,
                                   "unique_ids_estimate": 3, "final_count": 2}
    assert summary["line"]["total"] == {"in": 2, "out": 0, "all": 2}
    series = summary["count_per_second"]
    assert [row["second"] for row in series] == [0, 1]
    assert series[0]["sheep"] == 1.0
    assert max(row["total"] for row in series) <= 3

    with result.table_path.open(encoding="utf-8", newline="") as handle:
        csv_rows = list(csv.DictReader(handle))
    assert [row["class"] for row in csv_rows] == ["cow", "sheep", "TOTAL"]
    assert csv_rows[0]["crossed"] == "2"


def test_pipeline_without_a_line_reports_counts_only(tmp_path: Path):
    project = load_project_module("livestock-counting", "pipeline")
    write_synthetic_video(tmp_path / "synthetic.mp4")
    config = make_config(project, tmp_path)
    assert config.line is None
    result = run_pipeline(project.LivestockCountingPipeline(config), config.source,
                          config.output_dir, max_frames=30)

    assert set(result.table[0]) == {"class", "peak", "average", "unique_ids"}
    assert result.table[-1]["peak"] == 3
    summary = result.summary
    assert summary["headline"]["crossed_line"] is None
    assert summary["line"] is None


def test_pipeline_times_tracks_in_video_frames_on_a_live_source(tmp_path: Path):
    """A live source processes only some frames; the unique-id threshold is still time."""
    project = load_project_module("livestock-counting", "pipeline")
    write_synthetic_video(tmp_path / "synthetic.mp4")
    config = make_config(project, tmp_path)
    pipeline = project.LivestockCountingPipeline(config)
    info = video_info(config.source)
    pipeline.start(info)
    frame = np.full((HEIGHT, WIDTH, 3), 40, dtype=np.uint8)
    cv2.circle(frame, (40, 200), 14, COLOURS[SHEEP], -1)
    step = pipeline.unique.min_frames  # one processed frame per min_track_seconds
    for index in range(0, 3 * step, step):
        pipeline.process(frame, index)
    # 3 processed frames, fewer than min_frames, but they span 3 * min_track_seconds.
    assert 3 < pipeline.unique.min_frames
    assert pipeline.unique.total == 1
