"""Scene parsing: model-free tests of shares, groups, ignore regions, smoothing, time bins and the
chart, plus one end-to-end run with a fake parser.

The end-to-end test draws a synthetic "street": a blue sky band on top, a green band that grows
over time, a grey road at the bottom. A colour-threshold parser stands in for YOLO, so the whole
chain (shares, overlay, panel, encoding, JSON/CSV/timeline/PNG) runs without weights, and the
expected shares are known exactly.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from conftest import PROJECTS_DIR, load_project_module

from core.config import load_config
from core.runner import run_pipeline
from core.video import VideoWriter, video_info

logic = load_project_module("scene-parsing", "logic")

NAMES = {0: "road", 1: "building", 2: "vegetation", 3: "terrain", 4: "sky"}


# -- shares of one frame -------------------------------------------------------------------


def test_class_shares_count_every_class():
    class_map = np.array([[0, 0, 1, 1], [2, 2, 2, 4]], dtype=np.uint8)
    shares = logic.class_shares(class_map, 5)
    np.testing.assert_allclose(shares, [2 / 8, 2 / 8, 3 / 8, 0, 1 / 8])
    assert shares.sum() == pytest.approx(1.0)


def test_void_pixels_stay_in_the_denominator_but_belong_to_no_class():
    class_map = np.array([[0, 255], [255, 255]], dtype=np.uint8)
    shares = logic.class_shares(class_map, 5)
    assert shares[0] == pytest.approx(0.25)
    assert shares.sum() == pytest.approx(0.25)


def test_ignore_regions_are_left_out_entirely():
    class_map = np.zeros((10, 10), dtype=np.uint8)
    class_map[8:] = 3  # bottom two rows: "terrain" (think: the dashboard)
    class_map[0, :2] = 4  # top-left corner: think of a sticker on the windscreen
    ignore = logic.region_mask([np.array([[0, 8], [9, 8], [9, 9], [0, 9]]),
                                np.array([[0, 0], [1, 0], [1, 0], [0, 0]])], 10, 10)
    assert ignore.sum() == 22 and ignore[8:].all() and ignore[0, :2].all()
    shares = logic.class_shares(class_map, 5, ignore)
    assert shares[0] == pytest.approx(1.0) and shares[3] == 0 and shares[4] == 0
    everything = logic.class_shares(class_map, 5, np.ones((10, 10), dtype=bool))
    assert everything.sum() == 0  # nothing analysed: zeros, not a division by zero
    assert not logic.region_mask([], 4, 3).any()
    with pytest.raises(ValueError):
        logic.class_shares(class_map, 5, np.zeros((3, 3), dtype=bool))
    with pytest.raises(ValueError):
        logic.class_shares(np.zeros((2, 2, 2), dtype=np.uint8), 5)


def test_groups_resolve_names_and_add_up():
    groups = logic.resolve_groups({"green": ["Vegetation", "terrain"], "sky": ["sky"]}, NAMES)
    assert groups == {"green": [2, 3], "sky": [4]}
    shares = np.array([0.4, 0.1, 0.2, 0.05, 0.25])
    totals = logic.group_shares(shares, groups)
    assert totals["green"] == pytest.approx(0.25) and totals["sky"] == pytest.approx(0.25)
    assert logic.group_shares(shares, {"empty": []}) == {"empty": 0.0}


def test_unknown_group_class_names_fail_with_a_suggestion():
    with pytest.raises(ValueError, match="'vegetaton' .*closest: vegetation"):
        logic.resolve_groups({"green": ["vegetaton"]}, NAMES)


# -- series --------------------------------------------------------------------------------


def test_moving_average_is_centred_and_shrinks_at_the_ends():
    values = np.array([0.0, 0.0, 3.0, 0.0, 0.0])
    np.testing.assert_allclose(logic.moving_average(values, 3), [0, 1, 1, 1, 0])
    np.testing.assert_allclose(logic.moving_average(values, 1), values)
    two_columns = np.stack([values, 2 * values], axis=1)
    np.testing.assert_allclose(logic.moving_average(two_columns, 3)[:, 1], [0, 2, 2, 2, 0])
    np.testing.assert_allclose(logic.moving_average(np.arange(4.0), 10), [1.5] * 4)


def test_series_stats_report_extremes_with_their_time():
    stats = logic.series_stats([0.2, 0.5, 0.1, 0.5], [0.0, 0.5, 1.0, 1.5])
    assert stats == pytest.approx({"mean": 0.325, "min": 0.1, "min_time_s": 1.0, "max": 0.5,
                                   "max_time_s": 0.5})  # first maximum wins
    assert logic.series_stats([], [])["mean"] is None
    with pytest.raises(ValueError):
        logic.series_stats([1, 2], [0])


def test_time_bins_average_per_bin_and_shorten_the_last_one():
    times = np.arange(10) / 2  # 2 fps, 5 s
    values = np.stack([np.arange(10.0), np.ones(10)], axis=1)
    rows = logic.time_bins(times, values, bin_seconds=2, duration=5.0)
    assert [(row["start_s"], row["end_s"], row["frames"]) for row in rows] == [
        (0, 2, 4), (2, 4, 4), (4, 5, 2)]
    np.testing.assert_allclose(rows[0]["mean"], [1.5, 1])
    np.testing.assert_allclose(rows[2]["mean"], [8.5, 1])


def test_time_bins_keep_empty_bins_and_reject_bad_input():
    rows = logic.time_bins([0.0, 5.0], np.array([[1.0], [3.0]]), bin_seconds=2, duration=6.0)
    assert [row["frames"] for row in rows] == [1, 0, 1]
    assert rows[1]["mean"] is None
    assert logic.time_bins([], np.zeros((0, 1)), 2, 0) == []
    with pytest.raises(ValueError):
        logic.time_bins([0.0], np.zeros((1, 1)), 0, 1)
    with pytest.raises(ValueError):
        logic.time_bins([0.0, 1.0], np.zeros((1, 1)), 1, 2)


def test_flicker_and_clock():
    assert logic.flicker([0.1, 0.3, 0.2]) == pytest.approx(0.15)
    assert logic.flicker([0.5]) == 0
    assert logic.format_clock(75.0) == "1:15"
    assert logic.format_clock(2.5) == "0:02.5"
    assert logic.format_clock(1.97) == "0:02"


# -- drawing -------------------------------------------------------------------------------


def test_overlay_colours_classes_and_skips_void_and_ignored_pixels():
    frame = np.full((2, 3, 3), 100, dtype=np.uint8)
    class_map = np.array([[0, 1, 255], [0, 1, 1]], dtype=np.uint8)
    lut = logic.colour_lut([(0, 0, 200), (200, 0, 0)])
    skip = np.zeros((2, 3), dtype=bool)
    skip[1, 2] = True
    out = logic.colour_overlay(frame, class_map, lut, opacity=0.5, num_classes=2, skip=skip)
    np.testing.assert_array_equal(out[0, 0], [50, 50, 150])
    np.testing.assert_array_equal(out[0, 1], [150, 50, 50])
    np.testing.assert_array_equal(out[0, 2], [100, 100, 100])  # void
    np.testing.assert_array_equal(out[1, 2], [100, 100, 100])  # ignored
    assert (frame == 100).all(), "the input frame is not modified"
    assert logic.hex_to_bgr("#6b8e23") == (35, 142, 107)
    with pytest.raises(ValueError):
        logic.hex_to_bgr("green")


def test_chart_draws_each_series_in_its_colour():
    times = np.linspace(0, 10, 50)
    image = logic.render_chart(times, {"up": np.linspace(0, 40, 50), "flat": np.full(50, 20)},
                               {"up": (0, 160, 0), "flat": (200, 0, 0)}, size=(800, 400))
    assert image.shape == (400, 800, 3)
    green = (image[..., 1] > 120) & (image[..., 0] < 80) & (image[..., 2] < 80)
    blue = (image[..., 0] > 150) & (image[..., 1] < 80) & (image[..., 2] < 80)
    assert green.sum() > 300 and blue.sum() > 300
    assert logic.nice_ceiling(41) == 50 and logic.nice_ceiling(0) == 10
    assert logic.nice_ceiling(99) == 100


# -- end to end with a fake parser -----------------------------------------------------------

WIDTH, HEIGHT, FRAMES, FPS = 320, 240, 40, 20
SKY, GREEN, ROAD = (230, 160, 60), (40, 160, 40), (90, 90, 90)  # BGR


def green_rows(index: int) -> int:
    """Height of the green band on frame ``index``: grows from 20 to 59 rows."""
    return 20 + index


def write_street_video(path: Path) -> None:
    """Sky on rows 0-59, green below it (growing), road below that; bottom 24 rows = bonnet."""
    with VideoWriter(path, fps=FPS, crf=10) as writer:
        for index in range(FRAMES):
            frame = np.empty((HEIGHT, WIDTH, 3), dtype=np.uint8)
            frame[:] = ROAD
            frame[:60] = SKY
            frame[60:60 + green_rows(index)] = GREEN
            frame[HEIGHT - 24:] = (40, 40, 200)  # a red "bonnet", ignored by the config
            writer.write(frame)


class ColourParser:
    """Labels pixels by colour; ids follow the Cityscapes names the config groups use."""

    device = "cpu"
    class_names = {0: "road", 2: "building", 8: "vegetation", 9: "terrain", 10: "sky",
                   11: "person", 12: "rider", 13: "car"}

    def predict(self, frame: np.ndarray) -> np.ndarray:
        blue, green, red = (frame[..., i].astype(int) for i in range(3))
        class_map = np.full(frame.shape[:2], 0, dtype=np.uint8)  # road by default
        class_map[(blue > 180) & (red < 120)] = 10
        class_map[(green > 120) & (red < 100) & (blue < 100)] = 8
        class_map[(red > 150) & (blue < 100)] = 13  # the bonnet looks like a car
        return class_map


def make_config(project, tmp_path: Path, source: Path, **extra):
    fields = {
        "source": source,
        "output_dir": tmp_path / "out",
        "ignore_regions": [{"name": "bonnet", "points": [(0, 0.9), (1, 0.9), (1, 1), (0, 1)]}],
        "groups": {
            "green": {"classes": ["vegetation", "terrain"], "color": "#3c9a1e"},
            "sky": {"classes": ["sky"], "color": "#3d8fd6"},
            "road": {"classes": ["road"], "color": "#80409a"},
            "vehicles": {"classes": ["car"], "color": "#e08a00"},
        },
        "bin_seconds": 1,
    }
    return project.SceneParsingConfig(**(fields | extra))


def test_pipeline_measures_shares_and_writes_all_outputs(tmp_path: Path):
    project = load_project_module("scene-parsing", "pipeline")
    source = tmp_path / "street.mp4"
    write_street_video(source)
    config = make_config(project, tmp_path, source)
    pipeline = project.SceneParsingPipeline(config, parser=ColourParser())
    result = run_pipeline(pipeline, source, config.output_dir)
    assert result.frames == FRAMES

    # 10 % of the frame (rows 216-239) is ignored; 216 rows x 320 columns are analysed.
    analysed = 216
    expected_green = np.array([green_rows(i) for i in range(FRAMES)]) / analysed
    summary = json.loads(result.summary_path.read_text(encoding="utf-8"))
    assert summary["frames_analysed"] == FRAMES
    assert summary["ignore_regions"]["share_of_frame_pct"] == pytest.approx(10.0, abs=0.5)
    assert [region["name"] for region in summary["ignore_regions"]["regions"]] == ["bonnet"]
    green = summary["groups"]["green"]
    assert green["mean_pct"] == pytest.approx(100 * expected_green.mean(), abs=0.6)
    assert green["min_pct"] == pytest.approx(100 * expected_green[0], abs=0.6)
    assert green["min_time_s"] == 0
    assert green["max_pct"] == pytest.approx(100 * expected_green[-1], abs=0.6)
    assert green["max_time_s"] == pytest.approx((FRAMES - 1) / FPS, abs=0.01)
    assert summary["groups"]["sky"]["mean_pct"] == pytest.approx(100 * 60 / analysed, abs=0.6)
    assert summary["groups"]["vehicles"]["max_pct"] < 0.5, "the bonnet is not counted"
    assert summary["headline"]["green_view_index_pct"] == green["mean_pct"]
    assert summary["classes"]["vegetation"]["mean_pct"] == green["mean_pct"]
    assert summary["unlabelled_pct"] == pytest.approx(0, abs=0.01)

    # Main CSV: one row per class.
    with result.table_path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert [row["class"] for row in rows] == list(ColourParser.class_names.values())
    vegetation = next(row for row in rows if row["class"] == "vegetation")
    assert vegetation["group"] == "green"
    assert float(vegetation["max_pct"]) == pytest.approx(green["max_pct"])

    # Timeline: two 1-second bins, the green share grows from the first to the second.
    with result.extras["timeline"].open(encoding="utf-8", newline="") as handle:
        timeline = list(csv.DictReader(handle))
    assert [row["time"] for row in timeline] == ["0:00-0:01", "0:01-0:02"]
    assert [int(row["frames"]) for row in timeline] == [20, 20]
    first, second = (float(row["group_green_pct"]) for row in timeline)
    assert first == pytest.approx(100 * expected_green[:20].mean(), abs=0.6)
    assert second == pytest.approx(100 * expected_green[20:].mean(), abs=0.6)
    assert float(timeline[0]["class_sky_pct"]) == float(timeline[0]["group_sky_pct"])

    chart = cv2.imread(str(result.extras["chart"]))
    assert chart is not None and chart.shape[2] == 3
    annotated = video_info(result.video_path)
    assert (annotated.width, annotated.height, annotated.total_frames) == (WIDTH, HEIGHT, FRAMES)


def test_smoothing_and_no_ignore_regions(tmp_path: Path):
    project = load_project_module("scene-parsing", "pipeline")
    source = tmp_path / "street.mp4"
    write_street_video(source)
    config = make_config(project, tmp_path, source, smoothing_seconds=0.5, ignore_regions=None)
    assert config.ignore_regions == []  # null in the YAML means "analyse everything"
    pipeline = project.SceneParsingPipeline(config, parser=ColourParser())
    result = run_pipeline(pipeline, source, config.output_dir, max_frames=30)
    assert result.frames == 30
    summary = result.summary
    assert summary["ignore_regions"] == {"share_of_frame_pct": 0.0, "regions": []}
    # Without the ignore region the red bonnet (24 of 240 rows) counts as "car".
    assert summary["groups"]["vehicles"]["mean_pct"] == pytest.approx(10.0, abs=0.6)
    # A 10-frame moving average pulls the extremes of the rising green share inwards.
    raw_min = 100 * green_rows(0) / HEIGHT
    assert summary["groups"]["green"]["min_pct"] > raw_min + 0.5
    assert [row["time"] for row in pipeline.timeline()] == ["0:00-0:01", "0:01-0:01.5"]


def test_unknown_class_in_a_group_is_reported(tmp_path: Path):
    project = load_project_module("scene-parsing", "pipeline")
    config = make_config(project, tmp_path, tmp_path / "none.mp4")
    config.groups["green"].classes.append("trees")
    with pytest.raises(ValueError, match="trees"):
        project.SceneParsingPipeline(config, parser=ColourParser())


def test_default_config_is_valid():
    project = load_project_module("scene-parsing", "pipeline")
    config = load_config(PROJECTS_DIR / "scene-parsing" / "config.yaml",
                         project.SceneParsingConfig)
    assert config.source.is_file()
    assert config.model.weights == "yolo26n-sem.pt" and config.model.imgsz == 1024
    assert list(config.groups) == ["green", "sky", "road", "built", "people", "vehicles"]
    assert config.groups["green"].classes == ["vegetation", "terrain"]
    assert [region.name for region in config.ignore_regions] == ["dashboard",
                                                                 "windscreen sticker"]
    # Every class named in a group exists in the model's Cityscapes vocabulary.
    cityscapes = dict(enumerate(project.CITYSCAPES_COLOURS))
    for group in config.groups.values():
        assert set(group.classes) <= set(cityscapes.values())
    with pytest.raises(ValueError):
        project.GroupConfig(classes=["sky"], color="blue")


def test_app_ignores_the_sample_regions_only_on_the_sample(tmp_path: Path):
    import gradio as gr

    app = load_project_module("scene-parsing", "app")
    assert isinstance(app.build_demo(), gr.Blocks)
    other = tmp_path / "my_video.mp4"
    other.write_bytes(b"not the sample")
    assert app.regions_default(str(app.DEFAULTS.source))
    assert not app.regions_default(str(other))
    assert not app.regions_default(None)
