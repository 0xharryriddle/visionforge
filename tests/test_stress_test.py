"""Stress test: the degradations, the breaking rule, event matching, and the pipeline end to end.

No weights and no sample video: each degradation is checked on synthetic images, the breaking
rule on hand-made curves, and the pipeline on a synthetic video with a connected-components
"segmenter" standing in for YOLO.
"""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np
import pytest
import supervision as sv
from conftest import PROJECTS_DIR, load_project_module

from core.config import ModelConfig, TrackerConfig, load_config
from core.models import Segmenter, register_backend
from core.runner import run_pipeline
from core.video import VideoWriter, video_info

logic = load_project_module("stress-test", "logic")


def scene(height: int = 720, width: int = 1280) -> np.ndarray:
    """A textured test picture: a checkerboard, a gradient and some coloured shapes."""
    y, x = np.mgrid[0:height, 0:width]
    board = (((x // 16) + (y // 16)) % 2 * 120 + 60).astype(np.uint8)
    image = np.dstack([board, (x * 255 // width).astype(np.uint8), board[::-1]])
    image = np.ascontiguousarray(image)
    cv2.circle(image, (width // 3, height // 2), height // 6, (20, 40, 220), -1)
    cv2.rectangle(image, (width // 2, height // 4), (width // 2 + 200, height // 4 + 90),
                  (230, 230, 230), -1)
    return image


def grey(level: int, height: int = 360, width: int = 640) -> np.ndarray:
    return np.full((height, width, 3), level, dtype=np.uint8)


# -- each degradation does what its parameter says ----------------------------------------


def test_blur_lowers_gradient_energy_monotonically():
    image = scene()
    assert logic.blur(image, 0) is image
    energies = [logic.gradient_energy(logic.blur(image, sigma)) for sigma in (0, 1, 2, 3, 6, 12)]
    assert all(b < a for a, b in zip(energies, energies[1:], strict=False)), energies
    # Sigma is in pixels at 720p: the same blur on a 360p copy uses half the pixels.
    small = cv2.resize(image, (640, 360), interpolation=cv2.INTER_AREA)
    blurred_small = logic.blur(small, 4)
    expected = cv2.GaussianBlur(small, (0, 0), sigmaX=2, sigmaY=2,
                                borderType=cv2.BORDER_REPLICATE)
    assert np.array_equal(blurred_small, expected)


def test_resolution_720_is_the_identity_and_lower_heights_lose_detail():
    image = scene()
    assert logic.resample(image, 720) is image
    assert logic.resample(image, 1080) is image
    energies = [logic.gradient_energy(logic.resample(image, h)) for h in (720, 540, 360, 240,
                                                                           120)]
    assert all(b < a for a, b in zip(energies, energies[1:], strict=False)), energies
    assert logic.resample(image, 120).shape == image.shape
    # A flat picture survives any resolution.
    assert np.array_equal(logic.resample(grey(90), 40), grey(90))


def test_noise_has_the_given_sigma_and_a_fixed_seed_repeats():
    image = grey(128)
    a = logic.degrade(image, "noise", 20, seed=0, frame_index=7)
    b = logic.degrade(image, "noise", 20, seed=0, frame_index=7)
    assert np.array_equal(a, b), "same seed and frame: the same noise"
    assert not np.array_equal(a, logic.degrade(image, "noise", 20, seed=1, frame_index=7))
    assert not np.array_equal(a, logic.degrade(image, "noise", 20, seed=0, frame_index=8))
    difference = a.astype(float) - 128
    assert abs(difference.std() - 20) < 0.5 and abs(difference.mean()) < 0.5
    # Every level of one frame and seed uses the same pattern, only scaled.
    normal = logic.frame_noise(image.shape, 0, 7)
    assert np.array_equal(logic.add_noise(image, 20, normal), a)
    small = logic.add_noise(image, 5, normal).astype(float) - 128
    assert np.corrcoef(small.ravel(), difference.ravel())[0, 1] > 0.95
    assert logic.add_noise(image, 0, normal) is image


def test_low_light_at_factor_one_is_the_identity():
    image = scene(360, 640)
    normal = logic.frame_noise(image.shape, 0, 0)
    assert logic.low_light(image, 1.0, normal) is image
    assert logic.degrade(image, "lowlight", 1.0) is image
    with pytest.raises(ValueError):
        logic.low_light(image, 0.0, normal)


def test_low_light_noise_follows_the_sensor_model():
    sensor = logic.SensorModel(electrons_at_white=6000, read_noise=3)
    normal = logic.frame_noise((360, 640, 3), 0, 0)
    image = grey(118)  # mid grey: linear ~0.18
    level = float(logic.to_linear(image)[0, 0, 0])
    stds = []
    for factor in (1 / 4, 1 / 16, 1 / 64, 1 / 256):
        linear = logic.to_linear(logic.low_light(image, factor, normal, sensor)).astype(float)
        stds.append(linear.std())
        if factor >= 1 / 64:  # before clipping at black matters
            # The gain brings the brightness back: the mean stays where it was ...
            assert linear.mean() == pytest.approx(level, abs=0.003)
            # ... and the noise, in linear light, is what the model says.
            expected = float(logic.low_light_noise_std(np.array(level), factor, sensor))
            assert linear.std() == pytest.approx(expected, rel=0.08)
    assert all(b > a for a, b in zip(stds, stds[1:], strict=False))
    # Shot noise grows with the signal, read noise does not: dark pixels get relatively more.
    shot_only = logic.SensorModel(read_noise=0)
    bright = logic.low_light_noise_std(np.array(0.8), 1 / 64, shot_only)
    dim = logic.low_light_noise_std(np.array(0.05), 1 / 64, shot_only)
    assert bright > dim and bright / 0.8 < dim / 0.05
    assert logic.low_light_noise_std(np.array(0.0), 1 / 64, sensor) > 0  # read noise alone


def test_srgb_round_trip():
    codes = np.arange(256, dtype=np.uint8).reshape(16, 16, 1)
    assert np.array_equal(logic.to_srgb8(logic.to_linear(codes)), codes)
    assert logic.to_linear(np.array([0, 255], np.uint8)).tolist() == [0.0, 1.0]


def test_jpeg_quality():
    image = scene(360, 640)
    assert logic.jpeg(image, 100) is image
    errors = [np.abs(logic.jpeg(image, q).astype(int) - image).mean() for q in (90, 50, 20, 5)]
    assert all(b > a for a, b in zip(errors, errors[1:], strict=False)), errors
    assert np.array_equal(logic.jpeg(image, 30), logic.jpeg(image, 30)), "deterministic"


def test_frame_rate_changes_which_frames_are_seen_not_the_pixels():
    image = scene(360, 640)
    assert logic.degrade(image, "framerate", 5) is image
    assert [i for i in range(12) if logic.keeps_frame(i, 5)] == [0, 5, 10]
    assert all(logic.keeps_frame(i, 1) for i in range(5))
    with pytest.raises(ValueError):
        logic.keeps_frame(3, 0)


def test_levels_names_and_parsing():
    assert set(logic.DEGRADATIONS) == {"blur", "lowlight", "noise", "resolution", "jpeg",
                                       "framerate"}
    for spec in logic.DEGRADATIONS.values():
        assert 5 <= len(spec.levels) <= 6 and spec.clean not in spec.levels
        assert logic.format_level(spec.name, spec.clean) == "clean"
    assert logic.format_level("blur", 3) == "sigma 3 px"
    assert logic.format_level("lowlight", 1 / 64) == "1/64 light (6 EV)"
    assert logic.format_level("resolution", 240) == "240 lines"
    assert logic.format_level("jpeg", 10) == "JPEG q10"
    assert logic.format_level("framerate", 5) == "1/5 frames"
    assert [logic.axis_label("lowlight", v) for v in (1.0, 1 / 64)] == ["clean", "1/64"]
    assert logic.axis_label("jpeg", 7) == "q7" and logic.axis_label("framerate", 10) == "1/10"
    assert logic.parse_level("1/64") == pytest.approx(1 / 64)
    assert logic.parse_level("2.5") == 2.5 and logic.parse_level(3) == 3.0
    with pytest.raises(ValueError, match="unknown degradation"):
        logic.get_degradation("fog")
    for name, bad in (("jpeg", 0.5), ("jpeg", 100), ("lowlight", 2), ("resolution", 4),
                      ("framerate", 2.5), ("blur", -1), ("noise", 0)):
        with pytest.raises(ValueError):
            logic.check_level(name, bad)
    for name, good in (("jpeg", 7), ("lowlight", 1 / 512), ("resolution", 120),
                       ("framerate", 30), ("blur", 0.5), ("noise", 5)):
        logic.check_level(name, good)


# -- the breaking rule ---------------------------------------------------------------------


def test_tolerance_is_one_event_or_ten_percent():
    assert logic.tolerance(6) == 1.0 and logic.tolerance(21) == pytest.approx(2.1)
    assert not logic.is_broken(7, 6) and logic.is_broken(8, 6) and logic.is_broken(4, 6)
    assert not logic.is_broken(19, 21) and logic.is_broken(18, 21)
    assert not logic.is_broken(0, 0) and logic.is_broken(2, 0)


def test_breaking_point_never_breaks():
    point = logic.breaking_point([1, 2, 3, 4], [21, 20, 22, 19], 21)
    assert point.level is None and point.index is None and point.recovered == ()
    assert point.broken == (False, False, False, False)
    assert logic.verdict(point, "blur") == "did not break it"


def test_breaking_point_breaks_at_level_three():
    point = logic.breaking_point([1, 2, 3, 4, 5], [8, 8, 6, 3, 0], 8)
    assert (point.level, point.index, point.last_good) == (3, 2, 2)
    assert point.monotone and point.recovered == ()
    assert logic.verdict(point, "blur") == "breaks at sigma 3 px (last good sigma 2 px)"
    first = logic.breaking_point([540, 360], [2, 1], 8)
    assert first.level == 540 and first.last_good is None
    assert "mildest" in logic.verdict(first, "resolution")


def test_breaking_point_dips_and_recovers():
    # A little degradation removes a double count (closer to the truth), more breaks it, a
    # lucky level comes back within tolerance, then it breaks for good.
    point = logic.breaking_point([1, 2, 3, 4, 5], [16, 13, 16, 12, 4], 17)
    assert point.level == 2 and point.recovered == (3.0,)
    assert not point.monotone
    assert "within tolerance again at sigma 3 px" in logic.verdict(point, "blur")
    with pytest.raises(ValueError):
        logic.breaking_point([1, 2], [3], 3)


def test_truth_error():
    assert logic.truth_error(18, (17, 20)) == 0
    assert logic.truth_error(16, (17, 20)) == -1 and logic.truth_error(23, (17, 20)) == 3
    assert logic.truth_error(5, None) is None
    assert logic.format_truth((8, 8)) == "8" and logic.format_truth((17, 20)) == "17-20"


# -- event matching --------------------------------------------------------------------------


def test_match_events():
    matched, missing, extra = logic.match_events([10, 50, 90], [12, 95, 200], tolerance=10)
    assert matched == [(10, 12), (90, 95)]
    assert missing == [50] and extra == [200]
    assert logic.match_events([], [5], 3) == ([], [], [5])


def test_compare_events_per_direction():
    def event(tracker_id, frame, direction):
        return {"tracker_id": tracker_id, "frame_index": frame, "direction": direction}

    clean = [event(1, 30, "in"), event(2, 60, "out"), event(3, 90, "in")]
    degraded = [event(7, 33, "in"), event(8, 61, "in"), event(9, 150, "out")]
    result = logic.compare_events(clean, degraded, tolerance=10, fps=30)
    assert result["matched"] == 1
    # Frame 61 is near the clean "out" at 60, but in the other direction: not the same event.
    assert [(e["tracker_id"], e["time_s"]) for e in result["lost"]] == [(2, 2.0), (3, 3.0)]
    assert [(e["tracker_id"], e["direction"]) for e in result["appeared"]] == \
        [(8, "in"), (9, "out")]


def test_compare_events_keeps_two_crossings_of_one_frame_apart():
    two = [{"tracker_id": 4, "frame_index": 100, "direction": "in"},
           {"tracker_id": 7, "frame_index": 100, "direction": "in"}]
    result = logic.compare_events(two, [], tolerance=5, fps=30)
    assert [e["tracker_id"] for e in result["lost"]] == [4, 7]
    result = logic.compare_events([], two, tolerance=5, fps=30)
    assert [e["tracker_id"] for e in result["appeared"]] == [4, 7]
    # One of the two is matched: the other one is the lost crossing, not the first again.
    one = [{"tracker_id": 1, "frame_index": 101, "direction": "in"}]
    result = logic.compare_events(two, one, tolerance=5, fps=30)
    assert result["matched"] == 1 and [e["tracker_id"] for e in result["lost"]] == [7]


def test_run_stats():
    stats = logic.RunStats()
    boxes = np.array([[0, 0, 10, 10], [20, 20, 30, 30]], dtype=np.float32)
    detections = sv.Detections(xyxy=boxes, confidence=np.array([0.5, 0.7], np.float32),
                               class_id=np.zeros(2, int))
    for frame in range(10):
        tracked = sv.Detections(xyxy=boxes[:1], confidence=np.array([0.5], np.float32),
                                class_id=np.zeros(1, int), tracker_id=np.array([1]))
        if frame == 4:
            tracked = sv.Detections(xyxy=boxes, confidence=np.array([0.5, 0.7], np.float32),
                                    class_id=np.zeros(2, int), tracker_id=np.array([1, 2]))
        stats.add(detections, tracked, frame / 10)
    assert stats.frames == 10 and stats.detections_per_frame == 2.0
    assert stats.mean_confidence == pytest.approx(0.6)
    assert len(stats.tracks) == 2 and stats.short_ids(0.5) == 1
    assert logic.RunStats().mean_confidence is None


# -- benchmark table and chart -------------------------------------------------------------


def test_benchmark_rows_and_chart():
    benchmark = load_project_module("stress-test", "benchmark")
    results = {"clip-a": {
        "blur": {"clean": 8, "truth": [8, 8], "levels": [1, 2, 4], "counts": [8, 7, 3]},
        "noise": {"clean": 8, "truth": [8, 8], "levels": [10, 20], "counts": [8, 8],
                  "spread": [[8, 8], [7, 9]], "breaking": {0: None, 1: None, 2: 20}},
    }}
    rows = logic.benchmark_rows(results)
    assert [(r["degradation"], r["breaking_level"], r["last_good"]) for r in rows] == [
        ("blur", "sigma 4 px", "sigma 2 px"), ("noise", "-", "-")]
    assert rows[1]["curve"] == "noise 10: 8 | noise 20: 8 (7-9)"
    assert "seed 2: noise 20" in rows[1]["breaking_per_seed"]
    chart = benchmark.draw_curves([
        {"title": "a: blur", "labels": ["clean", "1", "2", "4"], "counts": [8, 8, 7, 3],
         "clean": 8, "truth": [8, 8], "breaking_index": 3},
        {"title": "a: noise", "labels": ["clean", "10", "20"], "counts": [8, 8, 8],
         "spread": [(8, 8), (8, 8), (7, 9)], "clean": 8, "truth": None,
         "breaking_index": None},
    ], columns=2)
    assert chart.ndim == 3 and chart.shape[1] == 2 * 330 and (chart != 255).any()


# -- config and the pipeline end to end ----------------------------------------------------


def test_default_config_and_every_clip_load():
    project = load_project_module("stress-test", "pipeline")
    path = PROJECTS_DIR / "stress-test" / "config.yaml"
    config = load_config(path, project.StressTestConfig)
    assert config.clip in config.clips and config.source.is_file()
    assert config.degradation in logic.DEGRADATIONS
    assert (config.clip, config.degradation, config.level_values) == (
        "vehicle-counting", "blur", [2, 4, 6, 8])
    assert config.output_dir.name == "stress-test"
    assert config.model.weights == "yolo26n-seg.pt"
    for name in config.clips:
        clip = load_config(path, project.StressTestConfig, {"clip": name})
        assert clip.source.is_file() and clip.source.parent.name == clip.from_project == name
        assert clip.truth is not None and clip.truth.source
    clip = load_config(path, project.StressTestConfig,
                       {"clip": "conveyor-counting", "source": str(config.source),
                        "degradation": "lowlight", "levels.lowlight": ["1/16", 0.001]})
    assert clip.truth is None and clip.max_box_area == 0.25
    assert clip.level_values == pytest.approx([1 / 16, 0.001])
    assert clip.truth_note and "--source" in clip.truth_note
    with pytest.raises(ValueError, match="unknown clip"):
        load_config(path, project.StressTestConfig, {"clip": "nope"})
    with pytest.raises(ValueError, match="clean reference"):
        load_config(path, project.StressTestConfig, {"degradation": "blur", "levels.blur": [0, 2]})
    with pytest.raises(ValueError, match="whole frame step"):
        load_config(path, project.StressTestConfig,
                    {"degradation": "framerate", "levels.framerate": [2.5]})
    with pytest.raises(ValueError, match="unknown degradation"):
        load_config(path, project.StressTestConfig, {"degradation": "fog"})
    with pytest.raises(ValueError, match="unknown degradation"):
        load_config(path, project.StressTestConfig, {"levels.fog": [1, 2]})
    # Another degradation without levels of its own runs its defaults.
    other = load_config(path, project.StressTestConfig, {"degradation": "jpeg"})
    assert other.level_values == list(logic.DEGRADATIONS["jpeg"].levels)


def test_truth_is_dropped_when_the_run_is_not_the_clip_with_its_line():
    """The count by eye is for the whole clip with its own line."""
    project = load_project_module("stress-test", "pipeline")
    path = PROJECTS_DIR / "stress-test" / "config.yaml"

    def load(**overrides):
        return load_config(path, project.StressTestConfig,
                           {"clip": "vehicle-counting", **overrides})

    kept = load(**{"model.imgsz": 640, "line.min_frames": 3})
    assert kept.truth is not None and kept.truth_note is None
    cut = load(max_frames=100)
    assert cut.truth is None and "--max-frames" in cut.truth_note
    moved = load(**{"line.start": [0.5, 0.1], "line.end": [0.5, 0.9]})
    assert moved.truth is None and "line" in moved.truth_note
    given = load(max_frames=100, truth={"count": [5, 5]})
    assert given.truth.count == (5, 5)


WIDTH, HEIGHT, FPS, FRAMES, SIZE = 320, 240, 10, 40, 24


@register_backend("fake-stress-test-blobs")
class BlobSegmenter(Segmenter):
    """Every red blob of at least 150 pixels is one object (connected components)."""

    def __init__(self, config: ModelConfig) -> None:
        self.device = "cpu"

    @property
    def class_names(self) -> dict[int, str]:
        return {0: "person"}

    def predict(self, frame: np.ndarray) -> sv.Detections:
        blue, green, red = (frame[..., i].astype(int) for i in range(3))
        binary = ((red > 150) & (green < 100) & (blue < 100)).astype(np.uint8)
        count, _, stats, _ = cv2.connectedComponentsWithStats(binary)
        boxes = [[x, y, x + w, y + h] for x, y, w, h, area in stats[1:count] if area >= 150]
        if not boxes:
            return sv.Detections.empty()
        return sv.Detections(xyxy=np.array(boxes, dtype=np.float32),
                             mask=np.zeros((len(boxes), HEIGHT, WIDTH), dtype=bool),
                             confidence=np.full(len(boxes), 0.9, dtype=np.float32),
                             class_id=np.zeros(len(boxes), dtype=int))


def write_video(path: Path) -> None:
    """Three red squares cross the vertical line x=160 (two going right, one left)."""
    with VideoWriter(path, fps=FPS, crf=18) as writer:
        for frame in range(FRAMES):
            image = np.full((HEIGHT, WIDTH, 3), 60, dtype=np.uint8)
            for x, y in ((20 + 8 * frame, 50), (300 - 7 * frame, 120), (10 + 9 * frame, 190)):
                half = SIZE // 2
                cv2.rectangle(image, (round(x) - half, y - half), (round(x) + half, y + half),
                              (0, 0, 255), -1)
            writer.write(image)


def make_config(project, source: Path, out: Path, **kwargs):
    return project.StressTestConfig(
        source=source, output_dir=out, model=ModelConfig(backend="fake-stress-test-blobs"),
        tracker=TrackerConfig(track_activation_threshold=0.5),
        line={"start": (0.5, 0.0), "end": (0.5, 1.0)},
        truth={"count": (3, 3), "source": "drawn"}, **kwargs)


def test_pipeline_finds_where_resolution_breaks_the_count(tmp_path: Path):
    project = load_project_module("stress-test", "pipeline")
    source = tmp_path / "walk.mp4"
    write_video(source)
    # The squares are 24 px: at 60 lines (a quarter) they survive, at 8 lines they are gone.
    config = make_config(project, source, tmp_path / "out", degradation="resolution",
                         levels={"resolution": [120, 60, 8]})
    result = run_pipeline(project.StressTestPipeline(config), source, config.output_dir,
                          stem="walk_resolution")
    assert result.frames == FRAMES
    rows = result.table
    assert [row["level"] for row in rows] == ["clean", "120 lines", "60 lines", "8 lines"]
    assert [row["count"] for row in rows] == [3, 3, 3, 0]
    assert (rows[0]["in"], rows[0]["out"]) == (2, 1)
    assert [row["broken"] for row in rows] == ["", "ok", "ok", "BROKEN"]
    assert rows[3]["lost"] == 3 and rows[3]["new"] == 0 and rows[3]["det_per_frame"] < 0.5
    summary = json.loads(result.summary_path.read_text(encoding="utf-8"))
    assert summary["clean_count"] == 3 and summary["truth"]["count"] == [3, 3]
    assert summary["breaking"]["0"]["level"] == 8 and summary["breaking"]["0"]["last_good"] == 60
    assert summary["levels"][1]["error_vs_eye"] == 0
    assert summary["levels"][0]["time_vs_clean"] == 1.0
    with result.extras["events"].open(encoding="utf-8", newline="") as handle:
        events = list(csv.DictReader(handle))
    assert len(events) == 3 and {row["change"] for row in events} == {"lost"}
    assert result.extras["counts"].is_file() and result.extras["chart"].is_file()
    benchmark = load_project_module("stress-test", "benchmark")
    panel = benchmark.panel_from_summary(summary)
    assert panel["labels"] == ["clean", "120", "60", "8"] and panel["breaking_index"] == 3
    files, rows = benchmark.write_benchmark([summary], tmp_path / "bench")
    assert rows[0]["breaking_level"] == "8 lines" and files["chart"].is_file()
    grid = video_info(result.video_path)
    # Four tiles of half the frame, three per row.
    assert (grid.width, grid.height) == (3 * WIDTH // 2, 2 * HEIGHT // 2)


def test_frame_rate_runs_see_fewer_frames_on_the_video_clock(tmp_path: Path):
    project = load_project_module("stress-test", "pipeline")
    source = tmp_path / "walk.mp4"
    write_video(source)
    config = make_config(project, source, tmp_path / "out", degradation="framerate",
                         levels={"framerate": [2, 4]})
    pipeline = project.StressTestPipeline(config)
    run_pipeline(pipeline, source, config.output_dir, stem="walk_framerate")
    levels = pipeline.results()["levels"]
    assert [row["frames_seen"] for row in levels] == [40, 20, 10]
    # Every 2nd frame: the squares (24 px) jump 14-18 px, the boxes still overlap and every
    # crossing is kept, matched with the clean one in video time. Every 4th frame: they jump
    # further than their own size, no box overlaps the next one and the tracker loses them all.
    assert [row["count"] for row in levels] == [3, 3, 0]
    assert levels[1]["matched"] == 3 and not levels[1]["lost"]
    assert len(levels[2]["lost"]) == 3 and levels[2]["ids"] == 0
    # Each tracker is told the rate it really receives.
    assert [run.tracker_fps for run in pipeline.runs] == pytest.approx([FPS, FPS / 2, FPS / 4])
    # time_x is per frame seen: a pass as costly as the clean one is 1.0, not 1/2 or 1/4.
    for run in pipeline.runs:
        run.degrade_ms = [1.0] * len(run.model_ms)
        run.model_ms = [9.0] * len(run.model_ms)
    assert [pipeline._level_result(run)["time_vs_clean"] for run in pipeline.runs] == \
        [1.0, 1.0, 1.0]
    assert pipeline._level_result(pipeline.runs[2])["ms_per_frame"] == 10.0


def test_resolution_levels_not_below_the_source_are_skipped(tmp_path: Path, capsys):
    project = load_project_module("stress-test", "pipeline")
    source = tmp_path / "walk.mp4"
    write_video(source)
    config = make_config(project, source, tmp_path / "out", degradation="resolution",
                         levels={"resolution": [480, 240, 120]})
    pipeline = project.StressTestPipeline(config)
    result = run_pipeline(pipeline, source, config.output_dir, stem="walk", max_frames=5)
    assert "480, 240 skipped" in capsys.readouterr().out
    assert [row["level"] for row in result.table] == ["clean", "120 lines"]
    summary = json.loads(result.summary_path.read_text(encoding="utf-8"))
    assert summary["degradation"]["levels"] == [120]


def test_shared_noise_draw_is_timed_apart_from_the_levels(tmp_path: Path, monkeypatch):
    project = load_project_module("stress-test", "pipeline")
    source = tmp_path / "walk.mp4"
    write_video(source)
    draw = project.frame_noise

    def slow_draw(*args, **kwargs):
        time.sleep(0.05)
        return draw(*args, **kwargs)

    monkeypatch.setattr(project, "frame_noise", slow_draw)
    config = make_config(project, source, tmp_path / "out", degradation="noise",
                         levels={"noise": [5, 30]}, seeds=[0, 1])
    pipeline = project.StressTestPipeline(config)
    result = run_pipeline(pipeline, source, config.output_dir, stem="walk", max_frames=5)
    assert len(pipeline.noise_ms) == 4 and min(pipeline.noise_ms) >= 100  # two seeds
    assert all(max(run.degrade_ms) < 50 for run in pipeline.runs), "no level pays the draw"
    summary = json.loads(result.summary_path.read_text(encoding="utf-8"))
    assert summary["degradation"]["noise_ms"] >= 100


def test_noise_seeds_give_one_run_each_and_the_same_clean(tmp_path: Path):
    project = load_project_module("stress-test", "pipeline")
    source = tmp_path / "walk.mp4"
    write_video(source)
    config = make_config(project, source, tmp_path / "out", degradation="noise",
                         levels={"noise": [5, 30]}, seeds=[0, 1])
    first = project.StressTestPipeline(config)
    result = run_pipeline(first, source, config.output_dir, stem="walk_noise", max_frames=20)
    assert [(row["level"], row["seed"]) for row in result.table] == [
        ("clean", ""), ("noise 5", 0), ("noise 5", 1), ("noise 30", 0), ("noise 30", 1)]
    assert set(json.loads(result.summary_path.read_text())["breaking"]) == {"0", "1"}
    second = project.StressTestPipeline(config)
    again = run_pipeline(second, source, tmp_path / "again", stem="walk_noise", max_frames=20)
    assert [row["count"] for row in again.table] == [row["count"] for row in result.table]
    assert [row["det_per_frame"] for row in again.table] == \
        [row["det_per_frame"] for row in result.table], "fixed seeds repeat"
