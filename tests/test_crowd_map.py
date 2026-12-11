"""Crowd map: model-free tests of the ground mapping, density, distances, speeds, feet points
and camera-motion compensation, plus end-to-end runs of the pipeline with a fake model on
synthetic videos."""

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

logic = load_project_module("crowd-map", "logic")

# --------------------------------------------------------------------------- synthetic camera


def camera_homography(height_m: float = 30.0, tilt_deg: float = 50.0, yaw_deg: float = 20.0,
                      focal_px: float = 3000.0, size: tuple[int, int] = (720, 1280)
                      ) -> np.ndarray:
    """Ground (x, y metres) -> image pixels for a pinhole camera ``height_m`` above the origin,
    looking along +y and pitched down by ``tilt_deg`` from the horizon, turned by ``yaw_deg``."""
    tilt, yaw = np.radians(tilt_deg), np.radians(yaw_deg)
    forward = np.array([np.sin(yaw) * np.cos(tilt), np.cos(yaw) * np.cos(tilt), -np.sin(tilt)])
    right = np.array([np.cos(yaw), -np.sin(yaw), 0.0])
    down = np.cross(forward, right)
    rotation = np.stack([right, down, forward])
    centre = np.array([0.0, 0.0, height_m])
    width, height = size
    intrinsics = np.array([[focal_px, 0, width / 2], [0, focal_px, height / 2], [0, 0, 1]])
    return intrinsics @ np.column_stack([rotation[:, 0], rotation[:, 1], -rotation @ centre])


def project(homography: np.ndarray, points) -> np.ndarray:
    return logic.apply_homography(homography, points)


CAMERA = camera_homography()
GROUND_CENTRE = np.array([0.0, 30.0 / np.tan(np.radians(50.0))])  # where the camera looks
RECTANGLE = GROUND_CENTRE + np.array([[-2.0, -3.0], [2.0, -3.0], [2.0, 3.0], [-2.0, 3.0]])


def calibrated_plane() -> logic.GroundPlane:
    return logic.GroundPlane(project(CAMERA, RECTANGLE), 4.0, 6.0)


# --------------------------------------------------------------------------- ground plane


def test_plane_recovers_true_distances_anywhere():
    plane = calibrated_plane()
    rng = np.random.default_rng(1)
    a = GROUND_CENTRE + rng.uniform(-8, 8, size=(50, 2))
    b = GROUND_CENTRE + rng.uniform(-8, 8, size=(50, 2))
    measured = np.linalg.norm(plane.to_ground(project(CAMERA, a))
                              - plane.to_ground(project(CAMERA, b)), axis=1)
    np.testing.assert_allclose(measured, np.linalg.norm(a - b, axis=1), rtol=1e-6, atol=1e-6)


def test_plane_round_trip_and_horizon():
    plane = calibrated_plane()
    pixels = np.array([[100.0, 900.0], [600.0, 300.0]])
    np.testing.assert_allclose(plane.to_image(plane.to_ground(pixels)), pixels, atol=1e-6)
    horizon_y = project(CAMERA, [[0, 1e6]])[0, 1]  # a point very far away is near the horizon
    assert plane.visible([[360, 1000]]).all()
    assert not plane.visible([[360, horizon_y - 200]]).any()


def test_plane_rejects_bad_input():
    with pytest.raises(ValueError):
        logic.GroundPlane([[0, 0], [10, 0], [0, 10], [10, 10]], 1, 1)  # crossed
    with pytest.raises(ValueError):
        logic.GroundPlane([[0, 0], [10, 0], [10, 10]], 1, 1)
    with pytest.raises(ValueError):
        logic.GroundPlane([[0, 0], [10, 0], [10, 10], [0, 10]], 0, 1)


def test_metres_per_pixel_of_a_top_down_view():
    plane = logic.GroundPlane([[0, 0], [100, 0], [100, 50], [0, 50]], 2.0, 1.0)  # 50 px / m
    assert plane.metres_per_pixel((10, 10)) == pytest.approx((0.02, 0.02))


def test_polygon_area_and_inside():
    square = np.array([[0, 0], [4, 0], [4, 4], [0, 4]], dtype=float)
    assert logic.polygon_area(square) == pytest.approx(16.0)
    assert logic.polygon_area(square[::-1]) == pytest.approx(16.0)
    inside = logic.inside_polygon(np.array([[1, 1], [5, 5], [4, 2]]), square)
    assert inside.tolist() == [True, False, True]
    assert logic.inside_polygon(np.array([[99, 99]]), None).tolist() == [True]


# --------------------------------------------------------------------------- map view


def test_map_view_keeps_distances_and_looks_like_the_camera():
    plane = calibrated_plane()
    region = GROUND_CENTRE + np.array([[-6.0, -6], [6, -6], [6, 6], [-6, 6]])
    view = logic.MapView(plane, region, (360, 640), pixels_per_m=20)
    a, b = GROUND_CENTRE, GROUND_CENTRE + np.array([3.0, 4.0])
    assert np.linalg.norm(view.to_map([a])[0] - view.to_map([b])[0]) == pytest.approx(100.0)
    np.testing.assert_allclose(view.to_ground(view.to_map([a, b])), [a, b], atol=1e-9)
    # Moving right / up in the image moves right / up on the map.
    centre = plane.to_ground([[360, 640]])[0]
    right = plane.to_ground([[380, 640]])[0]
    up = plane.to_ground([[360, 620]])[0]
    (cx, cy), (rx, ry), (ux, uy) = view.to_map([centre, right, up])
    assert rx > cx and abs(ry - cy) < 1e-6
    assert uy < cy
    # The region fits inside the map.
    corners = view.to_map(region)
    assert corners.min() >= 0 and (corners[:, 0] <= view.width).all()
    assert (corners[:, 1] <= view.height).all()


def test_map_view_unmirrors_a_mirrored_calibration():
    plane = calibrated_plane()
    mirrored = logic.GroundPlane(project(CAMERA, RECTANGLE)[[1, 0, 3, 2]], 4.0, 6.0)
    for calibration in (plane, mirrored):
        view = logic.MapView(calibration, calibration.to_ground(
            calibration.image_points), (360, 640), 10)
        centre = calibration.to_ground([[360, 640]])[0]
        right = calibration.to_ground([[400, 640]])[0]
        up = calibration.to_ground([[360, 600]])[0]
        (cx, cy), (rx, _), (_, uy) = view.to_map([centre, right, up])
        assert rx > cx and uy < cy


def test_headings_and_bearings():
    assert logic.heading_name(1, 0) == "right"
    assert logic.heading_name(0, 1) == "up"
    assert logic.heading_name(-1, -1) == "down-left"
    assert logic.heading_name(0.2, -1) == "down"
    assert logic.map_bearing(0, 1) == pytest.approx(0)
    assert logic.map_bearing(1, 0) == pytest.approx(90)
    assert logic.map_bearing(0, -1) == pytest.approx(180)


# --------------------------------------------------------------------------- density, distances


def test_density_integrates_to_the_number_of_people():
    people = np.array([[0.0, 0.0], [1.0, 0.5], [-2.0, 1.0]])
    step = 0.1
    axis = np.arange(-8, 8, step) + step / 2
    cells = np.stack(np.meshgrid(axis, axis), axis=-1)
    grid = logic.density_grid(people, cells, sigma_m=0.7)
    assert grid.sum() * step**2 == pytest.approx(3.0, rel=1e-3)
    alone = logic.local_density(np.array([[0.0, 0.0]]), 0.7)
    assert alone[0] == pytest.approx(1 / (2 * np.pi * 0.49))
    assert logic.density_grid(np.zeros((0, 2)), cells, 0.7).sum() == 0
    with pytest.raises(ValueError):
        logic.density_grid(people, cells, 0)


def test_nearest_neighbours_and_close_pairs():
    points = np.array([[0.0, 0.0], [0.6, 0.0], [3.0, 0.0], [3.0, 0.9]])
    distance, index = logic.nearest_neighbours(points)
    np.testing.assert_allclose(distance, [0.6, 0.6, 0.9, 0.9])
    assert index.tolist() == [1, 0, 3, 2]
    pairs = logic.close_pairs(points, 1.0)
    assert [(i, j) for i, j, _ in pairs] == [(0, 1), (2, 3)]
    assert logic.close_pairs(points, 0.5) == []
    lonely, lonely_index = logic.nearest_neighbours(np.array([[1.0, 1.0]]))
    assert np.isinf(lonely[0]) and lonely_index[0] == -1


# --------------------------------------------------------------------------- walking speed


def walk(tracks, people: dict[int, tuple[np.ndarray, np.ndarray]], seconds: float, fps: float,
         noise: float = 0.0, seed: int = 0):
    rng = np.random.default_rng(seed)
    for frame in range(round(seconds * fps)):
        t = frame / fps
        ids = list(people)
        positions = np.array([start + velocity * t for start, velocity in people.values()])
        positions = positions + rng.normal(0, noise, positions.shape)
        spacing, _ = logic.nearest_neighbours(positions)
        tracks.update(t, ids, positions, spacing, logic.local_density(positions, 0.7))


def test_walking_speed_and_heading():
    tracks = logic.CrowdTracks(window_seconds=1.0, proximity_m=1.0, frame_seconds=1 / 25)
    people = {1: (np.array([0.0, 0.0]), np.array([1.3, 0.0])),     # 1.3 m/s along +x
              2: (np.array([0.0, 5.0]), np.array([0.0, -0.9])),    # 0.9 m/s along -y
              3: (np.array([10.0, 10.0]), np.array([0.0, 0.0]))}   # standing
    walk(tracks, people, 4.0, 25.0, noise=0.03)
    result = {p.tracker_id: p for p in tracks.summaries(min_seconds=1.0)}
    assert result[1].speed_ms == pytest.approx(1.3, abs=0.05)
    assert result[1].heading == "right" and result[1].bearing_deg == pytest.approx(90, abs=3)
    assert result[2].speed_ms == pytest.approx(0.9, abs=0.05)
    assert result[2].heading == "down"
    assert result[3].heading is None  # standing still: no direction
    assert result[1].distance_m == pytest.approx(1.3 * 3.96, abs=0.15)
    # Map axes turned by 90 degrees: +x on the ground is "up" on the map.
    turned = tracks.summary(tracks.walkers[1], axes=np.array([[0.0, -1.0], [1.0, 0.0]]))
    assert turned.heading == "up"
    flows = logic.flow_table(list(result.values()))
    assert {row["direction"] for row in flows} == {"right", "down"}
    assert sum(row["people"] for row in flows) == 2


def test_time_close_to_someone():
    tracks = logic.CrowdTracks(proximity_m=1.0, frame_seconds=0.04)
    # Two people walk side by side 0.8 m apart for 2 s; a third is far away.
    people = {1: (np.array([0.0, 0.0]), np.array([1.0, 0.0])),
              2: (np.array([0.0, 0.8]), np.array([1.0, 0.0])),
              3: (np.array([0.0, 20.0]), np.array([1.0, 0.0]))}
    walk(tracks, people, 2.0, 25.0)
    result = {p.tracker_id: p for p in tracks.summaries()}
    assert result[1].seconds_within == pytest.approx(2.0)
    assert result[1].min_distance_m == pytest.approx(0.8)
    assert result[3].seconds_within == 0


def test_closest_distance_ignores_one_frame_glitches():
    tracks = logic.CrowdTracks(frame_seconds=0.04, steady_seconds=0.2)  # 5 samples
    nearest = [1.2] * 10 + [0.05] + [1.2] * 4 + [0.7] * 8 + [1.5] * 5
    for frame, distance in enumerate(nearest):
        tracks.update(frame * 0.04, [1], [[frame * 0.04, 0.0]], [distance], [0.3])
    assert tracks.summaries()[0].min_distance_m == pytest.approx(0.7)
    np.testing.assert_allclose(logic.running_median(np.array([3.0, 1, 2]), 5), [2.0])


def test_speed_unknown_until_the_window_fills():
    tracks = logic.CrowdTracks(window_seconds=1.0)
    velocities = []
    for frame in range(30):
        position = np.array([[frame * 0.05, 0.0]])
        velocities.append(tracks.update(frame / 25, [7], position, [np.inf], [0.3])[0])
    assert np.isnan(velocities[5][0])  # 0.2 s of track
    assert velocities[-1][0] == pytest.approx(1.25)


def test_speeds_off_gives_no_speed_or_heading():
    tracks = logic.CrowdTracks()
    walk(tracks, {1: (np.zeros(2), np.array([1.0, 0.0]))}, 2.0, 25.0)
    person = tracks.summaries(speeds=False)[0]
    assert person.speed_ms is None and person.heading is None


# --------------------------------------------------------------------------- feet points


def test_occluded_feet_are_put_below_the_head():
    stature = logic.StatureModel(height=1000, bands=4, min_samples=5)
    full = np.array([[100, 200 + i, 140, 300 + i] for i in range(10)], dtype=float)  # 100 px
    stature.update(full, np.ones(len(full), dtype=bool))
    assert stature.expected(210) == pytest.approx(100.0)
    boxes = np.array([[0, 400, 40, 500],    # complete: bottom is the feet
                      [0, 400, 40, 450],    # legs hidden: feet 100 px below the top
                      [0, 0, 40, 50]])      # cut by the top edge: keep the bottom
    feet, estimated = logic.feet_points(boxes, stature, 0.75)
    np.testing.assert_allclose(feet, [[20, 500], [20, 500], [20, 50]])
    assert estimated.tolist() == [False, True, False]
    plain, none = logic.feet_points(boxes, stature, None)
    assert plain[1, 1] == 450 and not none.any()


def test_stature_needs_enough_samples():
    stature = logic.StatureModel(height=1000, min_samples=30)
    stature.update(np.array([[0, 0, 10, 100]]), np.array([True]))
    assert stature.expected(0) is None
    feet, estimated = logic.feet_points(np.array([[0, 100, 10, 120]]), stature, 0.75)
    assert feet[0, 1] == 120 and not estimated.any()


# --------------------------------------------------------------------------- camera motion


def textured_ground(width: int = 480, height: int = 640, seed: int = 3) -> np.ndarray:
    rng = np.random.default_rng(seed)
    image = np.full((height, width, 3), 90, np.uint8)
    for _ in range(400):
        x, y = rng.integers(0, width), rng.integers(0, height)
        colour = tuple(int(v) for v in rng.integers(0, 255, 3))
        cv2.rectangle(image, (int(x), int(y)), (int(x) + int(rng.integers(4, 20)),
                                                int(y) + int(rng.integers(4, 20))), colour, -1)
    return image


def test_camera_motion_recovers_a_drift_and_ignores_a_moving_person():
    ground = textured_ground(560, 720)
    motion = logic.CameraMotion(scale=0.5, max_corners=400, min_inliers=20)
    frames = []
    for k in range(8):
        dx, dy = 3.0 * k, -2.0 * k  # the camera drifts: content moves by (-dx, -dy)
        shift = np.float32([[1, 0, -dx], [0, 1, -dy]])
        frame = cv2.warpAffine(ground, shift, (480, 640))
        person = (100 + 25 * k, 300)  # a "person" walking across, boxed by the detector
        cv2.rectangle(frame, person, (person[0] + 40, person[1] + 90), (20, 200, 240), -1)
        frames.append((frame, np.array([[person[0], person[1], person[0] + 40,
                                         person[1] + 90]], dtype=float), dx, dy))
    for frame, boxes, dx, dy in frames:
        matrix = motion.update(frame, boxes)
        # A point of this frame maps back to where the same ground point was in frame 0.
        mapped = logic.apply_homography(matrix, [[240.0, 320.0]])[0]
        np.testing.assert_allclose(mapped, [240.0 + dx, 320.0 + dy], atol=0.6)
    assert motion.failures == 0
    assert motion.shift_px(480, 640) == pytest.approx(np.hypot(21, 14), abs=0.6)


def test_camera_motion_keeps_the_last_matrix_on_a_blank_frame():
    motion = logic.CameraMotion(min_inliers=20)
    motion.update(textured_ground())
    blank = np.zeros((640, 480, 3), np.uint8)
    matrix = motion.update(blank)
    np.testing.assert_allclose(matrix, np.eye(3))
    assert motion.failures == 1


# --------------------------------------------------------------------------- pipeline

SYN_W, SYN_H, SYN_FPS, SYN_FRAMES = 320, 240, 25, 60
PX_PER_M = 20.0  # top-down synthetic view: 20 px per metre


class ColourSegmenter(Segmenter):
    """Finds the red, green and blue "people" by thresholding."""

    device = "cpu"

    @property
    def class_names(self) -> dict[int, str]:
        return {0: "person"}

    def predict(self, frame: np.ndarray) -> sv.Detections:
        blue, green, red = (frame[..., i].astype(int) for i in range(3))
        masks = [(red > 150) & (green < 100) & (blue < 100),
                 (green > 150) & (red < 100) & (blue < 100),
                 (blue > 150) & (red < 100) & (green < 100)]
        boxes = []
        for mask in masks:
            if mask.sum() < 20:
                continue
            ys, xs = np.nonzero(mask)
            boxes.append([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1])
        if not boxes:
            return sv.Detections.empty()
        return sv.Detections(xyxy=np.array(boxes, dtype=np.float32),
                             confidence=np.full(len(boxes), 0.9, dtype=np.float32),
                             class_id=np.zeros(len(boxes), dtype=int))


def write_synthetic_video(path: Path) -> None:
    """Top-down, 20 px per metre. Red walks right at 1.5 m/s (1.2 px/frame), green walks
    0.8 m ahead of it (close), blue stands still far away. Boxes are 10 x 24 px, feet at the
    bottom."""
    with VideoWriter(path, fps=SYN_FPS, crf=12) as writer:
        for index in range(SYN_FRAMES):
            frame = np.full((SYN_H, SYN_W, 3), 40, dtype=np.uint8)
            x = 40 + 1.2 * index
            for (fx, fy), colour in (((x, 100), (0, 0, 255)), ((x + 16, 100), (0, 255, 0)),
                                     ((260, 200), (255, 0, 0))):
                cv2.rectangle(frame, (round(fx - 5), round(fy - 24)), (round(fx + 4),
                              round(fy - 1)), colour, -1)
            writer.write(frame)


def synthetic_config(project, tmp_path: Path, **extra):
    source = tmp_path / "synthetic.mp4"
    write_synthetic_video(source)
    size = (SYN_W - 1) / PX_PER_M, (SYN_H - 1) / PX_PER_M
    return project.CrowdMapConfig(
        source=source,
        output_dir=tmp_path / "out",
        model=ModelConfig(backend="none"),
        calibration={"points": [[0, 0], [1, 0], [1, 1], [0, 1]], "width_m": size[0],
                     "length_m": size[1]},
        motion={"compensate": False},
        occluded_feet_ratio=None,
        **extra,
    )


def test_pipeline_end_to_end(tmp_path: Path):
    project = load_project_module("crowd-map", "pipeline")
    config = synthetic_config(project, tmp_path)
    pipeline = project.CrowdMapPipeline(config, segmenter=ColourSegmenter())
    result = run_pipeline(pipeline, config.source, config.output_dir)

    assert result.frames == SYN_FRAMES
    frames = list(csv.DictReader(result.extras["frames"].open(encoding="utf-8")))
    assert len(frames) == SYN_FRAMES
    last = frames[-1]
    assert int(last["people"]) == 3
    assert int(last["people_close"]) == 2 and int(last["close_pairs"]) == 1
    assert float(last["visible_area_m2"]) == pytest.approx(
        (SYN_W - 1) * (SYN_H - 1) / PX_PER_M**2, rel=1e-3)
    people = {int(row["tracker_id"]): row
              for row in csv.DictReader(result.extras["people"].open(encoding="utf-8"))}
    walkers = [row for row in people.values() if row["heading"]]
    assert len(walkers) == 2
    for row in walkers:
        assert float(row["speed_ms"]) == pytest.approx(1.5, abs=0.08)
        assert row["heading"] == "right"
        assert float(row["min_distance_m"]) == pytest.approx(0.8, abs=0.06)
    standing = [row for row in people.values() if not row["heading"]]
    assert len(standing) == 1 and float(standing[0]["speed_ms"]) < 0.1

    summary = json.loads(result.summary_path.read_text(encoding="utf-8"))
    assert summary["people_peak"] == 3
    assert summary["walking"] == 2
    assert summary["flows"][0]["direction"] == "right"
    assert summary["calibration"]["area_m2"] == pytest.approx(
        (SYN_W - 1) * (SYN_H - 1) / PX_PER_M**2, rel=1e-3)
    calibration = json.loads(result.extras["calibration"].read_text(encoding="utf-8"))
    assert calibration["metres_per_pixel_at_centre"] == pytest.approx([0.05, 0.05], rel=1e-3)
    assert cv2.imread(str(result.extras["density"])) is not None
    annotated = video_info(result.video_path)
    assert annotated.height == SYN_H and annotated.width > SYN_W  # video + map side by side
    assert len(result.table) >= 5


def test_pipeline_without_speeds(tmp_path: Path):
    project = load_project_module("crowd-map", "pipeline")
    config = synthetic_config(project, tmp_path, speed={"enabled": False})
    result = run_pipeline(project.CrowdMapPipeline(config, ColourSegmenter()), config.source,
                          config.output_dir)
    rows = list(csv.DictReader(result.extras["people"].open(encoding="utf-8")))
    assert rows and all(row["speed_ms"] == "" and row["heading"] == "" for row in rows)
    assert result.summary["flows"] == []
    assert not any("speed" in row["quantity"] for row in result.table)


def test_pipeline_with_nobody_writes_empty_results(tmp_path: Path):
    project = load_project_module("crowd-map", "pipeline")
    source = tmp_path / "empty.mp4"
    with VideoWriter(source, fps=SYN_FPS) as writer:
        for _ in range(5):
            writer.write(np.zeros((SYN_H, SYN_W, 3), dtype=np.uint8))
    config = project.CrowdMapConfig(
        source=source, output_dir=tmp_path / "out", model=ModelConfig(backend="none"),
        calibration={"points": [[0.1, 0.9], [0.9, 0.9], [0.9, 0.1], [0.1, 0.1]],
                     "width_m": 10, "length_m": 10},
        area={"name": "area", "points": [[0.2, 0.2], [0.8, 0.2], [0.8, 0.8], [0.2, 0.8]]},
    )
    result = run_pipeline(project.CrowdMapPipeline(config, ColourSegmenter()), source,
                          config.output_dir)
    header = result.extras["people"].read_text(encoding="utf-8").strip().split(",")
    assert header == list(project.PEOPLE_COLUMNS)
    assert result.summary["people_peak"] == 0


def test_area_above_the_horizon_is_refused(tmp_path: Path):
    project = load_project_module("crowd-map", "pipeline")
    plane_points = project_test_points()
    config = project.CrowdMapConfig(
        source=tmp_path / "x.mp4", output_dir=tmp_path / "out", model=ModelConfig(backend="none"),
        calibration={"points": plane_points.tolist(), "units": "pixel", "width_m": 4,
                     "length_m": 6},
        area={"name": "sky", "points": [[0, 0], [1, 0], [1, 1], [0, 1]]},
    )
    pipeline = project.CrowdMapPipeline(config, ColourSegmenter())
    info = type("Info", (), {"width": 720, "height": 1280, "fps": 25.0})()
    with pytest.raises(ValueError, match="horizon"):
        pipeline.start(info)


def project_test_points() -> np.ndarray:
    """Calibration corners of a camera that sees the horizon inside the frame."""
    camera = camera_homography(height_m=5.0, tilt_deg=8.0, yaw_deg=0.0, focal_px=900.0)
    return project(camera, np.array([[-2.0, 20], [2, 20], [2, 26], [-2, 26]]))


def test_default_config_loads():
    project = load_project_module("crowd-map", "pipeline")
    config = load_config(PROJECTS_DIR / "crowd-map" / "config.yaml", project.CrowdMapConfig)
    assert config.model.backend == "yolo-seg-boxes"
    assert config.speed.enabled and config.motion.compensate
    assert len(config.calibration.points) == 4
