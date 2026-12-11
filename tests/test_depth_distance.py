"""Depth distance: model-free tests of the distance logic on synthetic depth maps and masks,
plus end-to-end runs of the pipeline with a fake segmenter and a fake depth model."""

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
from core.models import Segmenter
from core.runner import run_pipeline
from core.video import LiveSource, VideoInfo, VideoWriter, video_info

logic = load_project_module("depth-distance", "logic")
NEAR, MID, FAR = logic.NEAR, logic.MID, logic.FAR


def square_scene(size: int = 40, edge: int = 2, inside: float = 10.0, outside: float = 50.0):
    """A depth map with one square object, and a mask that is ``edge`` px too large, so its
    border pixels lie on the background (as a real mask's border does)."""
    depth = np.full((100, 120), outside, dtype=np.float32)
    depth[30:30 + size, 40:40 + size] = inside
    mask = np.zeros(depth.shape, dtype=bool)
    mask[30 - edge:30 + size + edge, 40 - edge:40 + size + edge] = True
    return depth, mask


# --------------------------------------------------------------------------- one object


def test_valid_depth_drops_nan_inf_and_non_positive():
    values = np.array([1.0, np.nan, np.inf, -np.inf, 0.0, -2.0, 3.5])
    assert logic.valid_depth(values).tolist() == [1.0, 3.5]


def test_erode_mask_removes_the_border_also_at_the_frame_edge():
    mask = np.zeros((20, 20), dtype=bool)
    mask[5:15, 5:15] = True
    eroded = logic.erode_mask(mask, 2)
    assert eroded.sum() == 6 * 6 and eroded[7:13, 7:13].all()
    corner = np.zeros((20, 20), dtype=bool)
    corner[:6, :6] = True  # touches the frame edge: eroded from that side too
    assert logic.erode_mask(corner, 2).sum() == 2 * 2
    assert np.array_equal(logic.erode_mask(mask, 0), mask)
    assert not logic.erode_mask(np.zeros((5, 5), dtype=bool), 2).any()


def test_mask_distance_ignores_edge_pixels_that_mix_in_the_background():
    depth, mask = square_scene(edge=3)
    assert logic.mask_distance(depth, mask, edge_px=3) == pytest.approx(10.0)
    # Without erosion the background ring leaks in: the mean is far off, the median a bit.
    assert depth[mask].mean() > 13
    # A low percentile is the near side of an object.
    ramp = np.tile(np.linspace(1, 100, 120, dtype=np.float32), (100, 1))
    full = np.ones_like(mask)
    assert logic.mask_distance(ramp, full, edge_px=0, percentile=0) == pytest.approx(1.0)
    assert logic.mask_distance(ramp, full, edge_px=0, percentile=50) == pytest.approx(50.5)


def test_mask_distance_handles_tiny_empty_and_invalid_masks():
    depth, _ = square_scene()
    tiny = np.zeros(depth.shape, dtype=bool)
    tiny[40:44, 50:56] = True  # 24 px: erosion leaves too few, the whole mask is used
    assert logic.mask_distance(depth, tiny, edge_px=3, min_pixels=20) == pytest.approx(10.0)
    assert logic.mask_distance(depth, tiny, edge_px=3, min_pixels=30) is None
    assert logic.mask_distance(depth, np.zeros(depth.shape, dtype=bool)) is None
    invalid = depth.copy()
    invalid[30:70, 40:80] = np.nan
    _, mask = square_scene(edge=0)
    assert logic.mask_distance(invalid, mask) is None
    partly = depth.copy()
    partly[30:50, 40:80] = 0.0  # half the object invalid: the rest still gives its depth
    assert logic.mask_distance(partly, mask, edge_px=1) == pytest.approx(10.0)
    with pytest.raises(ValueError, match="differ in size"):
        logic.mask_distance(depth, mask[:50])


def test_sample_depth():
    depth, _ = square_scene()
    assert logic.sample_depth(depth, (60, 50)) == pytest.approx(10.0)
    assert logic.sample_depth(depth, (5, 5)) == pytest.approx(50.0)
    assert logic.sample_depth(depth, (500, 5)) is None
    depth[:10, :10] = np.nan
    assert logic.sample_depth(depth, (4, 4), radius=3) is None


# --------------------------------------------------------------------------- scale


def test_scale_fitter_recovers_the_scale_and_shrugs_off_an_occluded_point():
    points = np.array([[10.0, 90.0], [60.0, 60.0], [100.0, 20.0]])
    distances = [20.0, 40.0, 80.0]
    fitter = logic.ScaleFitter(points, distances, fit_maps=3)
    for _ in range(3):
        depth = np.ones((100, 120), dtype=np.float32)
        for (x, y), metres in zip(points, distances, strict=True):
            depth[int(y) - 3:int(y) + 4, int(x) - 3:int(x) + 4] = metres / 7.0
        depth[57:64, 57:64] = 1.0  # a vehicle covers the middle point on every map
        fitter.update(depth)
    assert fitter.done and fitter.scale == pytest.approx(7.0)
    fitter.update(np.full((100, 120), 99.0, dtype=np.float32))  # frozen: ignored
    assert fitter.scale == pytest.approx(7.0) and fitter.maps == 3
    with pytest.raises(ValueError):
        logic.ScaleFitter(points, [1.0, 2.0])
    with pytest.raises(ValueError):
        logic.ScaleFitter(points, [1.0, -2.0, 3.0])
    assert logic.ScaleFitter(points[:1], [5.0]).scale is None  # nothing seen yet


# --------------------------------------------------------------------------- over time


def test_track_smoother_is_a_causal_windowed_median_per_track():
    smoother = logic.TrackSmoother(window_seconds=0.5)
    assert smoother.update(1, 0.0, None) is None
    assert smoother.update(1, 0.0, 10.0) == 10.0
    assert smoother.update(1, 0.1, 100.0) == pytest.approx(55.0)  # median of two
    assert smoother.update(1, 0.2, 12.0) == 12.0  # one outlier among three is rejected
    assert smoother.update(2, 0.2, 40.0) == 40.0  # tracks are independent
    assert smoother.update(1, 0.65, None) == 12.0  # 0.0 and 0.1 left the window
    assert smoother.update(1, 2.0, None) is None  # everything is too old


def test_classify_band_with_and_without_hysteresis():
    assert [logic.classify_band(d, None, 10, 20) for d in (5, 9.99, 10, 19.99, 20, 50)] == \
        [NEAR, NEAR, MID, MID, FAR, FAR]
    # Near stays near until it is 1 m past the boundary; mid needs 1 m to enter near.
    assert logic.classify_band(10.5, NEAR, 10, 20, hysteresis=1) == NEAR
    assert logic.classify_band(11.5, NEAR, 10, 20, hysteresis=1) == MID
    assert logic.classify_band(9.5, MID, 10, 20, hysteresis=1) == MID
    assert logic.classify_band(8.5, MID, 10, 20, hysteresis=1) == NEAR
    assert logic.classify_band(19.5, FAR, 10, 20, hysteresis=1) == FAR
    assert logic.classify_band(20.5, MID, 10, 20, hysteresis=1) == MID
    assert logic.classify_band(5.0, FAR, 10, 20, hysteresis=1) == NEAR  # jumps are fine
    with pytest.raises(ValueError):
        logic.classify_band(5.0, None, 20, 10)


def test_band_classifier_does_not_flicker_at_a_boundary():
    noisy = 10 + 0.6 * np.sin(np.arange(40))  # hovers around the 10 m boundary
    with_h = logic.BandClassifier(10, 20, hysteresis=1)
    without = logic.BandClassifier(10, 20, hysteresis=0)
    bands_h = [with_h.update(7, d) for d in noisy]
    bands_0 = [without.update(7, d) for d in noisy]
    def changes(bands: list[int | None]) -> int:
        return sum(a != b for a, b in zip(bands[:-1], bands[1:], strict=True))

    assert changes(bands_h) == 0 and changes(bands_0) > 10
    assert with_h.update(7, None) == bands_h[-1]  # no distance: keep the band
    assert with_h.update(8, None) is None


def test_alert_events_open_close_and_end_when_the_object_is_lost():
    monitor = logic.AlertMonitor(threshold=10, hysteresis=1, max_gap=0.5)
    assert monitor.update(0.0, {1: 15.0, 2: 30.0}, {1: 2, 2: 7}) == []
    assert [e.tracker_id for e in monitor.update(0.1, {1: 9.0, 2: 30.0}, {1: 2, 2: 7})] == [1]
    monitor.update(0.2, {1: 7.5})
    monitor.update(0.3, {1: 10.5})  # within the hysteresis: still open
    monitor.update(0.4, {1: 11.5})  # beyond it: closed
    assert monitor.active == []
    event = monitor.events[0]
    assert (event.start_s, event.end_s, event.min_distance, event.min_time_s) == \
        (0.1, 0.3, 7.5, 0.2)
    assert event.class_id == 2 and not event.open

    monitor.update(1.0, {2: 5.0})  # a second object comes close, then is lost
    monitor.update(1.2, {2: None})  # seen without a distance: not extended
    assert len(monitor.active) == 1
    monitor.update(1.6, {})
    assert monitor.active == [] and monitor.events[1].end_s == 1.0
    monitor.update(2.0, {3: 1.0})
    monitor.close_all()
    assert [e.open for e in monitor.events] == [False, False, False]
    assert len(monitor.events) == 3


def test_nearest_object():
    assert logic.nearest({}) is None
    assert logic.nearest({4: None}) is None
    assert logic.nearest({4: 12.0, 2: 30.0, 9: None}) == (4, 12.0)
    assert logic.nearest({5: 3.0, 3: 3.0}) == (3, 3.0)  # tie: lower id


def test_object_log_summarises_each_object():
    log = logic.ObjectLog(frame_interval=0.1)
    for step, distance in enumerate([30.0, 20.0, 8.0, 9.0, 25.0]):
        band = logic.classify_band(distance, None, 10, 20)
        log.update(step * 0.1, 1, 2, distance, band)
    log.update(0.5, 1, 2, None, None)  # seen, no distance
    log.update(0.2, 5, 7, 50.0, FAR)
    first, ghost = log.records()
    assert first.tracker_id == 1 and ghost.tracker_id == 5
    assert (first.first_s, first.last_s) == (0.0, 0.5)
    assert first.min_distance == 8.0 and first.mean_distance == pytest.approx(18.4)
    assert first.closest_time == pytest.approx(0.2)
    assert first.near_s == pytest.approx(0.2)
    assert [r.tracker_id for r in log.records(min_samples=2)] == [1]
    assert logic.count_by(["car", "truck", "car"]) == {"car": 2, "truck": 1}


def test_object_log_near_time_counts_skipped_frames():
    """On a live source the frame index jumps: a near frame counts for the time since the
    previous processed frame, not for one frame interval."""
    log = logic.ObjectLog(frame_interval=0.1)
    log.update(0.0, 1, 2, 5.0, NEAR)                   # first frame: one interval
    log.update(0.5, 1, 2, 5.0, NEAR, interval=0.5)     # four frames skipped
    log.update(0.6, 1, 2, 50.0, FAR, interval=0.1)
    assert log.objects[1].near_s == pytest.approx(0.6)


def test_hysteresis_scaled_to_raw_units():
    """--uncalibrated --bands 3 6: the 2 m hysteresis would need 1 unit to turn "near"; scaled
    to 4 % of the near boundary the bands work in raw units."""
    project = load_project_module("depth-distance", "pipeline")
    metres = project.BandsConfig(near=50, far=80, hysteresis=2)
    hysteresis = project.raw_unit_hysteresis(metres, 3)
    assert hysteresis == pytest.approx(0.12)
    broken, scaled = logic.BandClassifier(3, 6, 2), logic.BandClassifier(3, 6, hysteresis)
    assert [logic.BAND_NAMES[broken.update(1, d)] for d in (5.0, 4.0, 2.5)] == ["mid"] * 3
    assert [logic.BAND_NAMES[scaled.update(1, d)] for d in (5.0, 4.0, 2.5, 3.05, 3.2)] == [
        "mid", "mid", "near", "near", "mid"]
    alert = logic.AlertMonitor(2, hysteresis)
    alert.update(0.0, {1: 1.5})
    assert alert.update(0.1, {1: 3.0}) == []  # closed once 2.12 is passed, not only at 4


# --------------------------------------------------------------------------- config


def test_default_config_loads():
    project = load_project_module("depth-distance", "pipeline")
    config = load_config(PROJECTS_DIR / "depth-distance" / "config.yaml",
                         project.DepthDistanceConfig)
    assert config.source.name == "sample.mp4" and config.source.is_file()
    assert config.source.parent.name == "vehicle-counting"  # the clip is reused, not copied
    assert config.model.weights == "yolo26n-seg.pt" and "person" in config.model.classes
    assert config.depth.weights == "yolo26n-depth.pt" and config.depth.imgsz == (416, 736)
    assert config.depth.every >= 1
    reference = config.depth.reference
    assert reference is not None and len(reference.points) == len(reference.distances_m) == 4
    assert reference.to_pixels(1280, 720).shape == (4, 2)
    assert config.bands.near < config.bands.far
    assert config.alert.distance is not None


def test_config_rejects_bad_values():
    project = load_project_module("depth-distance", "pipeline")
    with pytest.raises(ValueError):
        project.ReferenceConfig(points=[[0.1, 0.1]], distances_m=[1.0, 2.0])
    with pytest.raises(ValueError):
        project.ReferenceConfig(points=[[1.5, 0.1]], distances_m=[1.0])
    with pytest.raises(ValueError):
        project.BandsConfig(near=50, far=20)
    with pytest.raises(ValueError):
        project.DepthConfig(scale=0)
    with pytest.raises(ValueError):
        project.DepthConfig(imgsz=8)


# --------------------------------------------------------------------------- end to end

SYN_W, SYN_H, SYN_FPS, SYN_FRAMES = 320, 240, 25, 50
CAR, TRUCK = 0, 1
BACKGROUND_DEPTH = 50.0


def colour_masks(frame: np.ndarray) -> dict[int, np.ndarray]:
    blue, green, red = (frame[..., i].astype(int) for i in range(3))
    return {CAR: (red > 150) & (green < 100) & (blue < 100),
            TRUCK: (green > 150) & (red < 100) & (blue < 100)}


class ColourSegmenter(Segmenter):
    """Finds the red and the green square by thresholding; returns real masks."""

    device = "cpu"

    @property
    def class_names(self) -> dict[int, str]:
        return {CAR: "car", TRUCK: "truck"}

    def predict(self, frame: np.ndarray) -> sv.Detections:
        boxes, kept, classes = [], [], []
        for class_id, mask in colour_masks(frame).items():
            if mask.sum() < 50:
                continue
            ys, xs = np.nonzero(mask)
            boxes.append([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1])
            kept.append(mask)
            classes.append(class_id)
        if not boxes:
            return sv.Detections.empty()
        return sv.Detections(xyxy=np.array(boxes, dtype=np.float32), mask=np.array(kept),
                             confidence=np.full(len(boxes), 0.9, dtype=np.float32),
                             class_id=np.array(classes))


class SizeDepth:
    """Fake depth model: an object's depth is 600 / its height in pixels (it looks bigger when
    it is closer), the background is 50, and the top row is invalid (NaN)."""

    device = "cpu"

    def __init__(self) -> None:
        self.calls = 0

    def predict(self, frame: np.ndarray) -> np.ndarray:
        self.calls += 1
        depth = np.full(frame.shape[:2], BACKGROUND_DEPTH, dtype=np.float32)
        for mask in colour_masks(frame).values():
            if mask.any():
                ys = np.nonzero(mask)[0]
                depth[mask] = 600.0 / (ys.max() - ys.min() + 1)
        depth[0, :] = np.nan
        return depth


def car_height(index: int) -> int:
    return 12 + index  # 12 px -> 61 px: raw depth 50 -> ~9.8, it drives towards the camera


def write_synthetic_video(path: Path) -> None:
    """A red "car" grows (approaches) on the left; a green "truck" keeps its size (30 raw)."""
    with VideoWriter(path, fps=SYN_FPS, crf=18) as writer:
        for index in range(SYN_FRAMES):
            frame = np.full((SYN_H, SYN_W, 3), 30, dtype=np.uint8)
            h = car_height(index)
            cv2.rectangle(frame, (60, 200 - h), (60 + h, 199), (0, 0, 255), -1)
            cv2.rectangle(frame, (230, 60), (249, 79), (0, 255, 0), -1)
            writer.write(frame)


def make_config(project, source: Path, output_dir: Path, **updates):
    settings = {
        "source": source,
        "output_dir": output_dir,
        "model": ModelConfig(backend="none"),
        # Background (50 raw) at 100 m: the fitted scale is 2 m per unit.
        "depth": {"every": 2, "reference": {"points": [[0.05, 0.5], [0.95, 0.95]],
                                            "distances_m": [100, 100]}},
        "distance": {"smoothing_seconds": 0.2, "min_samples": 3},
        "bands": {"near": 30, "far": 80, "hysteresis": 2},
        "alert": {"distance": 25},
        **updates,
    }
    return project.DepthDistanceConfig(**settings)


def test_pipeline_end_to_end(tmp_path: Path):
    project = load_project_module("depth-distance", "pipeline")
    source = tmp_path / "synthetic.mp4"
    write_synthetic_video(source)
    config = make_config(project, source, tmp_path / "out")
    depth = SizeDepth()
    pipeline = project.DepthDistancePipeline(config, segmenter=ColourSegmenter(),
                                             depth_model=depth)
    result = run_pipeline(pipeline, config.source, config.output_dir)

    assert result.frames == SYN_FRAMES
    assert depth.calls == SYN_FRAMES // 2  # depth on every 2nd frame only
    rows = {row["class"]: row for row in result.table}
    assert set(rows) == {"car", "truck"}
    car, truck = rows["car"], rows["truck"]
    # Truck: 600 / 20 px = 30 raw = 60 m all along, in the mid band.
    assert truck["min_distance_m"] == pytest.approx(60, abs=1)
    assert truck["mean_distance_m"] == pytest.approx(60, abs=1)
    assert truck["near_s"] == 0 and truck["alerts"] == 0
    # Car: approaches from 100 m to 2 * 600 / 61 = 19.7 m; smoothing and the reused map lag.
    assert car["min_distance_m"] == pytest.approx(19.7, abs=1.5)
    assert car["closest_at_s"] > 1.7
    assert 0.2 < car["near_s"] < 1.0
    assert car["alerts"] == 1
    assert list(car) == ["tracker_id", "class", "first_seen_s", "last_seen_s",
                         "min_distance_m", "mean_distance_m", "closest_at_s", "near_s", "alerts"]

    annotated = video_info(result.video_path)
    assert (annotated.width, annotated.height, annotated.total_frames) == (SYN_W, SYN_H,
                                                                          SYN_FRAMES)

    summary = json.loads(result.summary_path.read_text(encoding="utf-8"))
    assert summary["unit"] == "m"
    assert summary["depth"]["scale_m_per_unit"] == pytest.approx(2.0)
    assert summary["depth"]["every"] == 2 and summary["depth"]["maps_computed"] == 25
    assert summary["depth"]["reference"]["raw_depth_median"] == [50.0, 50.0]
    assert summary["objects_per_class"] == {"car": 1, "truck": 1}
    assert summary["closest_approach"]["class"] == "car"
    (event,) = summary["alert_events"]
    assert event["class"] == "car" and event["open_at_end"] is True
    assert event["end_s"] == pytest.approx((SYN_FRAMES - 1) / SYN_FPS, abs=0.01)
    assert event["min_distance_m"] < 25

    with result.table_path.open(encoding="utf-8", newline="") as handle:
        assert {row["class"] for row in csv.DictReader(handle)} == {"car", "truck"}
    with result.extras["timeline"].open(encoding="utf-8", newline="") as handle:
        timeline = list(csv.DictReader(handle))
    assert len(timeline) == SYN_FRAMES
    assert list(timeline[0]) == list(project.TIMELINE_COLUMNS)
    last = timeline[-1]
    assert last["nearest_class"] == "car" and float(last["nearest_distance"]) < 25
    assert last["near_objects"] == "1" and last["alerts_open"] == "1"


def test_uncalibrated_run_reports_raw_units(tmp_path: Path):
    project = load_project_module("depth-distance", "pipeline")
    source = tmp_path / "synthetic.mp4"
    write_synthetic_video(source)
    config = make_config(project, source, tmp_path / "out",
                         depth={"every": 1, "reference": None, "scale": None},
                         bands={"near": 15, "far": 40}, alert={"distance": None})
    pipeline = project.DepthDistancePipeline(config, ColourSegmenter(), SizeDepth())
    result = run_pipeline(pipeline, source, config.output_dir, max_frames=20)
    truck = next(row for row in result.table if row["class"] == "truck")
    assert truck["min_distance_raw"] == pytest.approx(30, abs=0.5)
    assert "min_distance_m" not in truck
    assert result.summary["unit"] == "raw model units"
    assert result.summary["depth"]["scale_m_per_unit"] is None
    assert result.summary["alert_events"] == []


def test_sample_reference_is_dropped_for_another_video(tmp_path: Path):
    """run.py: the sample's reference points belong to its camera; on another file (or a live
    source) they are not used, on the sample or a copy of it they are."""
    project = load_project_module("depth-distance", "pipeline")
    sample = load_config(PROJECTS_DIR / "depth-distance" / "config.yaml",
                         project.DepthDistanceConfig)
    copy = tmp_path / sample.source.name
    copy.write_bytes(sample.source.read_bytes())
    other = tmp_path / "other.mp4"
    write_synthetic_video(other)
    assert project.same_video(copy, sample.source)
    assert not project.same_video(other, sample.source)
    assert not project.same_video(LiveSource(0), sample.source)

    assert project.without_foreign_reference(sample, sample) is None
    assert project.without_foreign_reference(
        sample.model_copy(update={"source": copy}), sample) is None
    for source in (other, LiveSource(0)):
        dropped = project.without_foreign_reference(
            sample.model_copy(update={"source": source}), sample)
        assert dropped.depth.reference is None and dropped.depth.scale is None
        assert not project.DepthDistancePipeline(dropped, ColourSegmenter(),
                                                 SizeDepth()).calibrated
    # A reference of the user's own (not the sample's) is kept.
    own = sample.model_copy(update={"source": other, "depth": sample.depth.model_copy(
        update={"reference": make_config(project, other, tmp_path).depth.reference})})
    assert project.without_foreign_reference(own, sample) is None


def test_near_time_on_a_live_source_follows_the_frame_index(tmp_path: Path):
    """Frames skipped by a live source still count as time in the near band."""
    project = load_project_module("depth-distance", "pipeline")
    config = make_config(project, tmp_path / "unused.mp4", tmp_path / "out",
                         depth={"every": 1, "reference": None, "scale": 2.0},
                         distance={"smoothing_seconds": 0.0, "min_samples": 1})
    pipeline = project.DepthDistancePipeline(config, ColourSegmenter(), SizeDepth())
    pipeline.start(VideoInfo(SYN_W, SYN_H, SYN_FPS, None, realtime=True))
    frame = np.full((SYN_H, SYN_W, 3), 30, dtype=np.uint8)
    cv2.rectangle(frame, (60, 140), (119, 199), (0, 0, 255), -1)  # 60 px: 2 * 10 raw = 20 m
    indices = [0, 1, 6, 11, 16]
    for index in indices:
        pipeline.process(frame, index)
    (car,) = [row for row in pipeline.object_rows() if row["class"] == "car"]
    assert car["min_distance_m"] == pytest.approx(20, abs=0.5)
    record = next(r for r in pipeline.log.objects.values() if r.class_id == CAR)
    first = int(round(record.first_s * SYN_FPS))
    assert record.near_s == pytest.approx((1 + indices[-1] - first) / SYN_FPS)


def test_pipeline_with_no_objects_writes_empty_results(tmp_path: Path):
    project = load_project_module("depth-distance", "pipeline")
    source = tmp_path / "empty.mp4"
    with VideoWriter(source, fps=SYN_FPS) as writer:
        for _ in range(5):
            writer.write(np.zeros((SYN_H, SYN_W, 3), dtype=np.uint8))
    config = make_config(project, source, tmp_path / "out", depth={"scale": 3.0})
    result = run_pipeline(project.DepthDistancePipeline(config, ColourSegmenter(), SizeDepth()),
                          source, config.output_dir)
    assert result.table == []
    assert result.summary["objects"] == 0 and result.summary["closest_approach"] is None
    assert result.summary["depth"]["scale_source"] == "depth.scale"
    with result.extras["timeline"].open(encoding="utf-8", newline="") as handle:
        timeline = list(csv.DictReader(handle))
    assert len(timeline) == 5 and list(timeline[0]) == list(project.TIMELINE_COLUMNS)
    assert {row["nearest_id"] for row in timeline} == {""}
