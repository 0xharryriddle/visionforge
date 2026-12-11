"""Speed estimation: model-free tests of the road mapping and the speed logic, plus one
end-to-end run of the pipeline with a fake model on a synthetic video."""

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
from core.video import VideoWriter, video_info

logic = load_project_module("speed-estimation", "logic")

# --------------------------------------------------------------------------- synthetic camera

FPS = 30.0
WIDTH, HEIGHT = 1280, 720


def camera_homography(height_m: float = 8.0, tilt_deg: float = 12.0, yaw_deg: float = 8.0,
                      focal_px: float = 1500.0) -> np.ndarray:
    """Road (x across, y along, metres) -> image (pixels) for a pinhole camera ``height_m``
    above the road at the origin, looking along +y, pitched down by ``tilt_deg`` and turned
    by ``yaw_deg``: a real perspective with foreshortening, not just a scale."""
    tilt, yaw = np.radians(tilt_deg), np.radians(yaw_deg)
    # Camera axes in road coordinates (z up): x right, y down (image), z forward.
    forward = np.array([np.sin(yaw) * np.cos(tilt), np.cos(yaw) * np.cos(tilt), -np.sin(tilt)])
    right = np.array([np.cos(yaw), -np.sin(yaw), 0.0])
    down = np.cross(forward, right)
    rotation = np.stack([right, down, forward])  # road -> camera
    centre = np.array([0.0, 0.0, height_m])
    intrinsics = np.array([[focal_px, 0, WIDTH / 2], [0, focal_px, HEIGHT / 2], [0, 0, 1]])
    # A road point (x, y, 0) maps to K R ((x, y, 0) - C) = K [r1 r2 -R C] (x, y, 1).
    return intrinsics @ np.column_stack([rotation[:, 0], rotation[:, 1], -rotation @ centre])


def project(homography: np.ndarray, points: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    image = np.c_[points, np.ones(len(points))] @ homography.T
    return image[:, :2] / image[:, 2:]


CAMERA = camera_homography()
# Calibration rectangle: 3.5 m x 54 m, 10 to 64 m in front of the camera.
RECTANGLE = np.array([[0.0, 10.0], [3.5, 10.0], [3.5, 64.0], [0.0, 64.0]])


def calibrated_plane() -> logic.RoadPlane:
    return logic.RoadPlane(project(CAMERA, RECTANGLE), 3.5, 54.0)


# --------------------------------------------------------------------------- RoadPlane


def test_corners_map_to_the_rectangle_and_back():
    plane = calibrated_plane()
    road = plane.to_road(plane.image_points)
    assert np.allclose(road, [[0, 0], [3.5, 0], [3.5, 54], [0, 54]], atol=1e-6)
    pixels = np.array([[640.0, 600.0], [300.0, 500.0], [900.0, 700.0]])
    assert np.allclose(plane.to_image(plane.to_road(pixels)), pixels, atol=1e-6)


def test_mapping_recovers_true_distances_under_perspective():
    """Points far outside the rectangle, in other lanes, still land at their true position
    (up to the rectangle's offset): the plane mapping is exact for a flat road."""
    plane = calibrated_plane()
    truth = np.array([[-8.0, 5.0], [6.0, 90.0], [1.75, 40.0], [-4.0, 70.0]])
    road = plane.to_road(project(CAMERA, truth))
    assert np.allclose(road, truth - [0.0, 10.0], atol=1e-6)


def test_points_above_the_horizon_are_not_visible():
    plane = calibrated_plane()
    horizon_y = project(CAMERA, [[0.0, 1e7]])[0, 1]
    assert plane.visible([[640.0, horizon_y + 50]]).tolist() == [True]
    assert plane.visible([[640.0, horizon_y - 50]]).tolist() == [False]


def test_calibration_points_must_form_a_convex_quadrilateral():
    with pytest.raises(ValueError, match="convex"):
        logic.RoadPlane([[0, 0], [10, 10], [10, 0], [0, 10]], 3.5, 54)  # crossing edges
    with pytest.raises(ValueError, match="4 image points"):
        logic.RoadPlane([[0, 0], [10, 0], [10, 10]], 3.5, 54)
    with pytest.raises(ValueError, match="positive"):
        logic.RoadPlane([[0, 0], [10, 0], [10, 10], [0, 10]], 0, 54)
    assert logic.is_convex_quadrilateral(np.array([[0, 0], [10, 0], [8, 10], [2, 10]]))


# --------------------------------------------------------------------------- speed maths


def test_fit_velocity_is_exact_for_uniform_motion():
    times = np.arange(10) / FPS
    positions = np.c_[1.0 + 0.5 * times, 3.0 - 20.0 * times]
    assert np.allclose(logic.fit_velocity(times, positions), [0.5, -20.0])
    with pytest.raises(ValueError):
        logic.fit_velocity([1.0, 1.0], [[0, 0], [1, 1]])


def test_window_speeds_wait_for_half_a_window_and_handle_gaps():
    times = np.array([0, 1, 2, 3, 4, 10, 11, 12, 13, 14, 15, 16], dtype=float) / 10
    positions = np.c_[np.zeros(len(times)), 25.0 * times]  # 25 m/s, with a 0.6 s gap
    speeds = logic.window_speeds(times, positions, window=1.0)
    assert np.isnan(speeds[:5]).all()  # less than half a window of history
    assert np.allclose(speeds[5:], 25.0)


def test_running_median_is_causal_and_ignores_nan():
    values = np.array([np.nan, 10, 50, 12, np.nan, 11, 13])
    out = logic.running_median(values, 3)
    assert np.isnan(out[0])
    assert out.tolist()[1:] == [10, 30, 12, 12, 12, 12]


def test_direction_and_border_helpers():
    assert logic.direction_of([[0, 0], [0.2, 5]]) == logic.POSITIVE
    assert logic.direction_of([[0, 5], [0.2, 0]]) == logic.NEGATIVE
    boxes = np.array([[0, 10, 20, 30], [10, 10, 20, 30], [10, 10, 20, 239], [10, 10, 319, 30]])
    assert logic.touches_border(boxes, 320, 240).tolist() == [True, False, True, True]


def test_stats_and_histogram():
    assert logic.speed_stats([]) == {"vehicles": 0, "mean_kmh": None, "median_kmh": None,
                                     "min_kmh": None, "max_kmh": None}
    stats = logic.speed_stats([100, 110, 121])
    assert stats == {"vehicles": 3, "mean_kmh": 110.3, "median_kmh": 110.0, "min_kmh": 100.0,
                     "max_kmh": 121.0}
    bins = logic.histogram([95, 101, 109.9, 121], 10)
    assert [(b["from_kmh"], b["vehicles"]) for b in bins] == [(90, 1), (100, 2), (110, 0),
                                                               (120, 1)]
    assert logic.histogram([]) == []


# --------------------------------------------------------------------------- SpeedEstimator


def drive(estimator, tracks: dict[int, tuple[float, float, float, float]], frames: int,
          noise_px: float = 0.0, seed: int = 0) -> None:
    """Feed tracks ``id -> (x0, y0, vx, vy)`` (road metres, m/s) through the synthetic
    camera, as the contact points a detector would report."""
    rng = np.random.default_rng(seed)
    for frame in range(frames):
        t = frame / FPS
        road = np.array([[x0 + vx * t, y0 + vy * t] for x0, y0, vx, vy in tracks.values()])
        pixels = project(CAMERA, road) + rng.normal(0, noise_px, (len(road), 2))
        estimator.update(frame, list(tracks), [2] * len(tracks), pixels, [True] * len(tracks))


def test_known_speed_through_a_known_perspective():
    """A point moving at 100 km/h away and one at 60 km/h towards the camera, in other lanes
    than the calibration rectangle, come out at exactly those speeds."""
    estimator = logic.SpeedEstimator(calibrated_plane(), FPS, limit_kmh=80)
    drive(estimator, {1: (5.5, 8.0, 0.0, 100 / 3.6), 2: (-6.0, 70.0, 0.0, -60 / 3.6)}, 60)
    vehicles = {v.tracker_id: v for v in estimator.vehicles()}
    assert vehicles[1].mean_kmh == pytest.approx(100.0, abs=1e-6)
    assert vehicles[1].max_kmh == pytest.approx(100.0, abs=1e-6)
    assert vehicles[1].direction == logic.POSITIVE and vehicles[1].over_limit
    assert vehicles[2].mean_kmh == pytest.approx(60.0, abs=1e-6)
    assert vehicles[2].direction == logic.NEGATIVE and not vehicles[2].over_limit
    # 60 frames, 5 skipped at each end.
    assert vehicles[1].samples_used == 50 and vehicles[1].frames_observed == 60
    assert vehicles[1].distance_m == pytest.approx(49 / FPS * 100 / 3.6, abs=1e-6)


def test_diagonal_motion_counts_full_displacement():
    estimator = logic.SpeedEstimator(calibrated_plane(), FPS)
    drive(estimator, {1: (0.0, 20.0, 3.0, 4.0)}, 45)  # 5 m/s = 18 km/h, lane change
    assert estimator.vehicles()[0].mean_kmh == pytest.approx(18.0, abs=1e-6)


def test_pixel_noise_is_smoothed_out():
    estimator = logic.SpeedEstimator(calibrated_plane(), FPS)
    drive(estimator, {1: (1.75, 0.0, 0.0, 120 / 3.6)}, 75, noise_px=0.7, seed=3)
    vehicle = estimator.vehicles()[0]
    assert vehicle.mean_kmh == pytest.approx(120.0, rel=0.02)
    assert vehicle.max_kmh < 126


def test_incremental_speeds_match_the_batch_functions():
    estimator = logic.SpeedEstimator(calibrated_plane(), FPS, window_seconds=0.5, smoothing=5,
                                     skip_frames=3)
    rng = np.random.default_rng(1)
    for frame in range(40):
        if frame in (12, 13, 20):  # missed detections leave gaps
            continue
        road = np.array([[1.0, 5.0 + 0.9 * frame + rng.normal(0, 0.3)]])
        estimator.update(frame, [7], [2], project(CAMERA, road), [True])
    track = estimator.tracks[7]
    times = np.asarray(track.frames[3:], dtype=float) / FPS
    batch = logic.running_median(
        logic.window_speeds(times, np.asarray(track.positions[3:]), 0.5), 5)
    assert np.allclose(track.smoothed, batch, equal_nan=True)


def test_short_tracks_and_unusable_samples_are_not_measured():
    plane = calibrated_plane()
    estimator = logic.SpeedEstimator(plane, FPS, skip_frames=5, min_track_frames=15)
    drive(estimator, {1: (1.0, 5.0, 0.0, 20.0)}, 24)  # 24 - 2 * 5 = 14 samples left
    assert estimator.vehicles() == []
    assert estimator.current_speed(1) == pytest.approx(72.0, abs=1e-6)  # live value exists
    # Samples flagged unusable (border, outside the zone) are never recorded.
    estimator.update(30, [9], [2], project(CAMERA, [[1.0, 20.0]]), [False])
    assert estimator.tracks[9].frames == [] and estimator.tracks[9].seen == 1
    assert estimator.current_speed(9) is None and estimator.current_speed(404) is None


# --------------------------------------------------------------------------- config + pipeline


def test_default_config_loads():
    project = load_project_module("speed-estimation", "pipeline")
    config = load_config(PROJECTS_DIR / "speed-estimation" / "config.yaml",
                         project.SpeedEstimationConfig)
    assert config.source.name == "sample.mp4" and config.source.is_file()
    assert config.calibration.width_m == 3.5 and config.calibration.length_m == 54
    assert config.speed.directions == ("away", "towards")
    plane = config.calibration.plane(1280, 720)
    assert np.allclose(plane.to_road(plane.image_points), plane.world_points, atol=1e-6)
    assert config.measure_zone is not None


def test_config_rejects_bad_calibration():
    project = load_project_module("speed-estimation", "pipeline")
    good = {"points": [[0.4, 0.9], [0.6, 0.9], [0.6, 0.7], [0.5, 0.7]], "width_m": 3.5,
            "length_m": 54}
    project.CalibrationConfig(**good)
    with pytest.raises(ValueError):
        project.CalibrationConfig(**{**good, "points": good["points"][:3]})
    with pytest.raises(ValueError):
        project.CalibrationConfig(**{**good, "points": [[1.5, 0.9], *good["points"][1:]]})
    with pytest.raises(ValueError):
        project.CalibrationConfig(**{**good, "length_m": 0})


SYN_W, SYN_H, SYN_FPS, SYN_FRAMES = 320, 240, 25, 50
CAR, TRUCK = 0, 1


class ColourSegmenter(Segmenter):
    """Finds the red and the green square by thresholding; returns real masks."""

    device = "cpu"

    @property
    def class_names(self) -> dict[int, str]:
        return {CAR: "car", TRUCK: "truck"}

    def predict(self, frame: np.ndarray) -> sv.Detections:
        blue, green, red = (frame[..., i].astype(int) for i in range(3))
        masks = {CAR: (red > 150) & (green < 100) & (blue < 100),
                 TRUCK: (green > 150) & (red < 100) & (blue < 100)}
        boxes, kept, classes = [], [], []
        for class_id, mask in masks.items():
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


def write_synthetic_video(path: Path) -> None:
    """Top-down view, 0.05 m per pixel: a red "car" drives up the frame at 4 px/frame
    (5 m/s = 18 km/h), a green "truck" down it at 3 px/frame (3.75 m/s = 13.5 km/h)."""
    with VideoWriter(path, fps=SYN_FPS, crf=18) as writer:
        for index in range(SYN_FRAMES):
            frame = np.full((SYN_H, SYN_W, 3), 30, dtype=np.uint8)
            car_bottom = 225 - 4 * index
            truck_bottom = 40 + 3 * index
            cv2.rectangle(frame, (80, car_bottom - 20), (110, car_bottom - 1), (0, 0, 255), -1)
            cv2.rectangle(frame, (200, truck_bottom - 30), (240, truck_bottom - 1),
                          (0, 255, 0), -1)
            writer.write(frame)


def test_pipeline_end_to_end(tmp_path: Path):
    project = load_project_module("speed-estimation", "pipeline")
    source = tmp_path / "synthetic.mp4"
    write_synthetic_video(source)
    config = project.SpeedEstimationConfig(
        source=source,
        output_dir=tmp_path / "out",
        model=ModelConfig(backend="none"),
        # 240 x 160 px rectangle = 12 m x 8 m; its far end is the top of the frame.
        calibration={"points": [[40, 200], [280, 200], [280, 40], [40, 40]], "units": "pixel",
                     "width_m": 12, "length_m": 8},
        speed={"limit_kmh": 15, "skip_frames": 3, "min_track_frames": 10},
    )
    pipeline = project.SpeedEstimationPipeline(config, segmenter=ColourSegmenter())
    result = run_pipeline(pipeline, config.source, config.output_dir)

    assert result.frames == SYN_FRAMES
    rows = {(row["direction"], row["class"]): row for row in result.table}
    assert set(rows) == {("away", "car"), ("away", "all"), ("towards", "truck"),
                         ("towards", "all")}
    assert rows[("away", "car")]["mean_kmh"] == pytest.approx(18.0, abs=0.5)
    assert rows[("away", "car")]["over_limit"] == 1
    assert rows[("towards", "truck")]["mean_kmh"] == pytest.approx(13.5, abs=0.5)
    assert rows[("towards", "all")]["over_limit"] == 0

    annotated = video_info(result.video_path)
    assert (annotated.width, annotated.height, annotated.total_frames) == (SYN_W, SYN_H,
                                                                          SYN_FRAMES)

    summary = json.loads(result.summary_path.read_text(encoding="utf-8"))
    assert summary["vehicles_measured"] == 2 and summary["over_limit"] == 1
    assert summary["calibration"]["width_m"] == 12
    assert summary["per_direction"]["away"]["vehicles"] == 1
    assert sum(b["vehicles"] for b in summary["histogram"]) == 2

    with result.table_path.open(encoding="utf-8", newline="") as handle:
        assert list(csv.DictReader(handle))[0]["direction"] == "away"
    with result.extras["vehicles"].open(encoding="utf-8", newline="") as handle:
        vehicles = list(csv.DictReader(handle))
    assert [v["class"] for v in vehicles] == ["car", "truck"] or \
        [v["class"] for v in vehicles] == ["truck", "car"]
    car = next(v for v in vehicles if v["class"] == "car")
    assert car["direction"] == "away" and car["over_limit"] == "True"
    assert float(car["mean_kmh"]) == pytest.approx(18.0, abs=0.5)
    assert list(vehicles[0]) == list(project.VEHICLE_COLUMNS)


def test_pipeline_with_no_vehicles_writes_empty_results(tmp_path: Path):
    project = load_project_module("speed-estimation", "pipeline")
    source = tmp_path / "empty.mp4"
    with VideoWriter(source, fps=SYN_FPS) as writer:
        for _ in range(5):
            writer.write(np.zeros((SYN_H, SYN_W, 3), dtype=np.uint8))
    config = project.SpeedEstimationConfig(
        source=source, output_dir=tmp_path / "out", model=ModelConfig(backend="none"),
        calibration={"points": [[0.1, 0.9], [0.9, 0.9], [0.9, 0.1], [0.1, 0.1]],
                     "width_m": 10, "length_m": 10},
        measure_zone={"name": "zone", "points": [[0, 0.5], [1, 0.5], [1, 1], [0, 1]]},
    )
    result = run_pipeline(project.SpeedEstimationPipeline(config, ColourSegmenter()), source,
                          config.output_dir)
    assert [row["vehicles"] for row in result.table] == [0, 0]
    header = result.extras["vehicles"].read_text(encoding="utf-8").strip().split(",")
    assert header == list(project.VEHICLE_COLUMNS)
