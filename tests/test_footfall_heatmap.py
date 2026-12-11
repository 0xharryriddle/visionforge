"""Footfall heatmap: model-free tests of the heat map and time bins, plus one end-to-end run.

The end-to-end test draws two coloured "people" walking in opposite directions across the
counting line; a colour-threshold segmenter registered as ``fake-footfall`` stands in for YOLO,
so the whole chain (tracking, counting, heat, drawing, encoding, JSON/CSV/PNG) runs without
weights.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import supervision as sv
from conftest import PROJECTS_DIR, load_project_module

from core.config import ModelConfig, load_config
from core.models import Segmenter, register_backend
from core.runner import run_pipeline
from core.video import VideoInfo, VideoWriter

logic = load_project_module("footfall-heatmap", "logic")


# -- heat accumulation -------------------------------------------------------------------


def test_gaussian_kernel_peaks_at_one_in_the_centre():
    kernel = logic.gaussian_kernel(2.0)
    assert kernel.shape == (13, 13)  # truncated at 3 sigma
    assert kernel[6, 6] == pytest.approx(1.0)
    assert kernel.max() == kernel[6, 6]
    np.testing.assert_allclose(kernel, kernel.T)
    np.testing.assert_allclose(kernel, kernel[::-1, ::-1])
    with pytest.raises(ValueError):
        logic.gaussian_kernel(0)


def test_footprints_add_up_at_the_feet_position():
    heat = logic.HeatAccumulator(100, 80, sigma=3)
    assert heat.add([(40, 30)], weight=0.5) == 1
    assert heat.peak == pytest.approx(0.5)
    assert np.unravel_index(heat.heat.argmax(), heat.heat.shape) == (30, 40)
    heat.add([(40, 30), (40, 30)], weight=0.5)
    assert heat.peak == pytest.approx(1.5)  # three stamps of 0.5 on the same spot
    assert heat.heat[30, 90] == 0  # far away: untouched


def test_points_outside_the_frame_are_ignored_and_borders_clip():
    heat = logic.HeatAccumulator(50, 40, sigma=4)
    assert heat.add([(-1, 10), (50, 10), (10, 40)]) == 0
    assert heat.peak == 0
    assert heat.add([(0, 0), (49, 39)]) == 2  # corner footprints are clipped, not an error
    assert heat.heat[0, 0] == pytest.approx(1.0)
    assert heat.heat[39, 49] == pytest.approx(1.0)


def test_downscaled_map_is_upsampled_back_to_the_frame_size():
    heat = logic.HeatAccumulator(101, 61, sigma=8, downscale=4)
    assert heat.heat.shape == (16, 26)
    heat.add([(50, 30)])
    values = heat.normalised(percentile=100, gamma=1)
    assert values.shape == (61, 101)
    assert values.max() == pytest.approx(1.0, abs=0.05)
    row, col = np.unravel_index(values.argmax(), values.shape)
    assert abs(row - 30) <= 4 and abs(col - 50) <= 4
    heat.reset()
    assert heat.peak == 0


def test_normalise_saturates_at_the_percentile_and_keeps_zero():
    heat = np.zeros((10, 10), dtype=np.float32)
    heat[0, :] = 1.0
    heat[1, 0] = 100.0  # someone who stood still for a long time
    by_max = logic.normalise(heat, percentile=100, gamma=1)
    assert by_max[0, 5] == pytest.approx(0.01)  # the walkway almost vanishes
    robust = logic.normalise(heat, percentile=90, gamma=1)
    assert robust[0, 5] == pytest.approx(1.0)  # the walkway keeps full colour
    assert robust[1, 0] == 1.0  # clipped, not above 1
    assert (robust[2:] == 0).all() and (by_max[2:] == 0).all()
    lifted = logic.normalise(heat, percentile=100, gamma=0.5)
    assert lifted[0, 5] == pytest.approx(0.1)
    assert logic.normalise(np.zeros((3, 3))).max() == 0
    with pytest.raises(ValueError):
        logic.normalise(heat, percentile=0)


def test_overlay_follows_intensity_and_leaves_cold_pixels_untouched():
    frame = np.full((20, 30, 3), 100, dtype=np.uint8)
    values = np.zeros((20, 30), dtype=np.float32)
    values[5, 5] = 1.0
    values[5, 10] = 0.3
    values[5, 15] = 0.01  # below min_level
    out = logic.blend_heat(frame.copy(), values, max_opacity=0.6, min_level=0.02)
    untouched = np.ones((20, 30), dtype=bool)
    untouched[5, 5] = untouched[5, 10] = False
    assert (out[untouched] == 100).all()
    hot_colour = logic.colourise(np.array([[1.0]]))[0, 0].astype(float)
    np.testing.assert_allclose(out[5, 5], 0.4 * 100 + 0.6 * hot_colour, atol=1)
    warm_colour = logic.colourise(np.array([[0.3]]))[0, 0].astype(float)
    np.testing.assert_allclose(out[5, 10], 0.82 * 100 + 0.18 * warm_colour, atol=1)
    with pytest.raises(ValueError):
        logic.blend_heat(frame, np.zeros((5, 5)))


def test_blend_with_no_heat_returns_the_frame_unchanged():
    frame = np.random.default_rng(0).integers(0, 255, (12, 16, 3), dtype=np.uint8)
    out = logic.blend_heat(frame.copy(), np.zeros((12, 16), dtype=np.float32))
    np.testing.assert_array_equal(out, frame)


def test_colour_bar_goes_from_cold_to_hot():
    bar = logic.colour_bar(64, 5)
    assert bar.shape == (5, 64, 3)
    np.testing.assert_array_equal(bar[0, 0], logic.colourise(np.array([[0.0]]))[0, 0])
    np.testing.assert_array_equal(bar[0, -1], logic.colourise(np.array([[1.0]]))[0, 0])


def test_median_background_removes_a_passer_by():
    frames = [np.full((10, 10, 3), 50, dtype=np.uint8) for _ in range(5)]
    frames[2][3:6, 3:6] = 255  # someone walks through on one frame only
    np.testing.assert_array_equal(logic.median_background(frames), frames[0])
    with pytest.raises(ValueError):
        logic.median_background([])


# -- time bins -----------------------------------------------------------------------------


def test_time_bins_count_crossings_per_bin():
    # 10 s at 10 fps in 5 s bins; frame 50 is t = 5.0 s exactly, the start of the 2nd bin.
    events = [(0, "in"), (49, "in"), (49, "out"), (50, "out"), (99, "in")]
    rows = logic.time_bins(events, fps=10, bin_seconds=5, frames=100)
    assert rows == [
        {"start_s": 0.0, "end_s": 5.0, "in": 2, "out": 1, "total": 3},
        {"start_s": 5.0, "end_s": 10.0, "in": 1, "out": 1, "total": 2},
    ]


def test_time_bins_keep_empty_bins_and_shorten_the_last_one():
    rows = logic.time_bins([(250, "out")], fps=25, bin_seconds=4, frames=275)  # 11 s
    assert [(row["start_s"], row["end_s"]) for row in rows] == [(0, 4), (4, 8), (8, 11)]
    assert [row["out"] for row in rows] == [0, 0, 1]
    assert sum(row["in"] for row in rows) == 0


def test_time_bins_peak_visible_per_bin():
    visible = [0, 1, 3, 2, 2, 1, 4, 0]
    rows = logic.time_bins([], fps=2, bin_seconds=2, frames=8, visible=visible)
    assert [row["peak_visible"] for row in rows] == [3, 4]


def test_time_bins_ignore_events_outside_the_run_and_reject_bad_input():
    assert logic.time_bins([(10, "in")], fps=10, bin_seconds=1, frames=10)[0]["in"] == 0
    assert logic.time_bins([], fps=10, bin_seconds=1, frames=0) == []
    with pytest.raises(ValueError):
        logic.time_bins([(0, "sideways")], fps=10, bin_seconds=1, frames=10)
    with pytest.raises(ValueError):
        logic.time_bins([], fps=0, bin_seconds=1, frames=10)


def test_format_clock():
    assert logic.format_clock(0) == "0:00"
    assert logic.format_clock(75.2) == "1:15"


# -- end to end with a fake model ------------------------------------------------------------

WIDTH, HEIGHT, FRAMES, FPS = 320, 240, 50, 25
PERSON = 0
WALKERS = {"red": ((0, 0, 255), 80), "green": ((0, 255, 0), 220)}  # BGR colour, x position


@register_backend("fake-footfall")
class WalkerSegmenter(Segmenter):
    """Finds the red and the green "person" by colour thresholding; returns real masks."""

    def __init__(self, config: ModelConfig) -> None:
        self.device = "cpu"

    @property
    def class_names(self) -> dict[int, str]:
        return {PERSON: "person"}

    def predict(self, frame: np.ndarray) -> sv.Detections:
        blue, green, red = (frame[..., i].astype(int) for i in range(3))
        masks = [(red > 150) & (green < 100) & (blue < 100),
                 (green > 150) & (red < 100) & (blue < 100)]
        boxes, kept = [], []
        for mask in masks:
            if mask.sum() < 50:
                continue
            ys, xs = np.nonzero(mask)
            boxes.append([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1])
            kept.append(mask)
        if not boxes:
            return sv.Detections.empty()
        return sv.Detections(
            xyxy=np.array(boxes, dtype=np.float32),
            mask=np.array(kept),
            confidence=np.full(len(boxes), 0.9, dtype=np.float32),
            class_id=np.full(len(boxes), PERSON),
        )


def write_walkers_video(path: Path) -> None:
    """Red walks down (feet cross y=120 on frame 20), green walks up (frame ~31)."""
    with VideoWriter(path, fps=FPS, crf=18) as writer:
        for index in range(FRAMES):
            frame = np.full((HEIGHT, WIDTH, 3), 60, dtype=np.uint8)
            red_top = round(10 + 3.5 * index)
            green_top = round(190 - 3.5 * index)
            for (colour, x), top in zip(WALKERS.values(), (red_top, green_top), strict=True):
                cv2.rectangle(frame, (x - 10, top), (x + 10, top + 40 - 1), colour, -1)
            writer.write(frame)


def make_config(project, tmp_path: Path, source: Path):
    return project.FootfallConfig(
        source=source,
        output_dir=tmp_path / "out",
        model=ModelConfig(backend="fake-footfall"),
        line={"start": (0.0, 0.5), "end": (1.0, 0.5), "anchor": "bottom_center"},
        bin_seconds=1,
    )


def test_pipeline_counts_bins_and_maps_the_walkers(tmp_path: Path):
    project = load_project_module("footfall-heatmap", "pipeline")
    source = tmp_path / "walkers.mp4"
    write_walkers_video(source)
    config = make_config(project, tmp_path, source)
    pipeline = project.FootfallPipeline(config)
    result = run_pipeline(pipeline, source, config.output_dir)

    assert result.frames == FRAMES
    # Line drawn left to right: moving up the image is "in" (green), down is "out" (red).
    assert result.table == [
        {"time": "0:00-0:01", "in": 0, "out": 1, "total": 1, "peak_visible": 2},
        {"time": "0:01-0:02", "in": 1, "out": 0, "total": 1, "peak_visible": 2},
        {"time": "TOTAL", "in": 1, "out": 1, "total": 2, "peak_visible": 2},
    ]

    summary = json.loads(result.summary_path.read_text(encoding="utf-8"))
    assert summary["total"] == {"in": 1, "out": 1, "all": 2}
    assert summary["peak_visible"]["people"] == 2
    assert [row["in"] for row in summary["series"]] == [0, 1]
    assert sorted(event["direction"] for event in summary["events"]) == ["in", "out"]
    assert summary["heatmap"]["peak_person_seconds"] > 0

    with result.table_path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert rows[-1] == {"time": "TOTAL", "in": "1", "out": "1", "total": "2",
                        "peak_visible": "2"}

    # Heat lies on the two walkways, not between them.
    heat = pipeline.heat.normalised(percentile=100, gamma=1)
    assert heat[:, 75:86].max() > 0.5 and heat[:, 215:226].max() > 0.5
    assert heat[:, 140:160].max() == 0

    png = pipeline.save_heatmap(config.output_dir / "walkers_heatmap.png")
    image = cv2.imread(str(png))
    assert image.shape == (HEIGHT, WIDTH, 3)
    on_path, between = image[150, 80].astype(int), image[150, 150].astype(int)
    assert np.ptp(on_path) > 30  # coloured by the heat
    assert np.ptp(between) <= 2  # grey background: nobody walked there


def test_default_config_is_valid():
    project = load_project_module("footfall-heatmap", "pipeline")
    config = load_config(PROJECTS_DIR / "footfall-heatmap" / "config.yaml", project.FootfallConfig)
    assert config.source.is_file()
    assert config.model.classes == ["person"]
    assert config.line.anchor == config.heatmap.anchor == "bottom_center"


def test_time_series_follows_max_frames(tmp_path: Path):
    project = load_project_module("footfall-heatmap", "pipeline")
    source = tmp_path / "walkers.mp4"
    write_walkers_video(source)
    config = make_config(project, tmp_path, source)
    result = run_pipeline(project.FootfallPipeline(config), source, config.output_dir,
                          max_frames=20)
    assert result.frames == 20
    assert [row["time"] for row in result.table] == ["0:00-0:01", "TOTAL"]
    assert result.table[-1]["total"] == 0  # nobody has reached the line yet


class EmptySegmenter(Segmenter):
    """Finds nobody."""

    device = "cpu"

    def __init__(self) -> None:
        pass

    @property
    def class_names(self) -> dict[int, str]:
        return {PERSON: "person"}

    def predict(self, frame: np.ndarray) -> sv.Detections:
        return sv.Detections.empty()


def test_background_is_sampled_over_the_frames_actually_processed(tmp_path: Path):
    project = load_project_module("footfall-heatmap", "pipeline")
    config = make_config(project, tmp_path, tmp_path / "unused.mp4")
    pipeline = project.FootfallPipeline(config, segmenter=EmptySegmenter())
    frame = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    # A 5-minute video of which only 30 s are processed (the app's limit, --max-frames).
    pipeline.start(VideoInfo(WIDTH, HEIGHT, 30.0, 9000))
    for index in range(900):
        pipeline.process(frame, index)
    assert 40 <= len(pipeline._samples) <= 80
    pipeline.start(VideoInfo(WIDTH, HEIGHT, 30.0, 9000))  # a short run: every frame
    for index in range(10):
        pipeline.process(frame, index)
    assert len(pipeline._samples) == 10


def test_a_live_source_that_skips_frames_keeps_the_video_clock(tmp_path: Path):
    project = load_project_module("footfall-heatmap", "pipeline")
    config = make_config(project, tmp_path, tmp_path / "unused.mp4")
    pipeline = project.FootfallPipeline(config, segmenter=WalkerSegmenter(ModelConfig()))
    pipeline.start(VideoInfo(WIDTH, HEIGHT, FPS, None, realtime=True))
    frame = np.full((HEIGHT, WIDTH, 3), 60, dtype=np.uint8)
    cv2.rectangle(frame, (70, 20), (90, 59), WALKERS["red"][0], -1)  # one person standing
    for k in range(20):  # every 5th frame of a 25 fps camera: 4 s of video
        pipeline.process(frame, 5 * k)
    assert pipeline.frames_seen == 96
    assert [(row["start_s"], row["end_s"]) for row in pipeline.series()][-1] == (3, 3.84)
    assert [row["peak_visible"] for row in pipeline.series()] == [1, 1, 1, 1]
    # The person stood there for the whole run: about 3.8 person-seconds, not 20 / 25 s.
    assert pipeline.heat.peak == pytest.approx(1 / FPS + 19 * 5 / FPS, rel=0.05)
    # Tracked from the second processed frame on: frame index 5, not position 1.
    assert pipeline.summary()["peak_visible"]["frame_index"] == 5


def test_time_bins_place_head_counts_by_frame_index():
    rows = logic.time_bins([(35, "in")], fps=10, bin_seconds=2, frames=40, visible=[1, 3, 2],
                           indices=[0, 25, 39])
    assert [row["peak_visible"] for row in rows] == [1, 3]
    assert [row["in"] for row in rows] == [0, 1]
