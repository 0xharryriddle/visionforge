"""Traffic state: model-free tests of lanes, crossings, headways, flow, density, the q = k * v
check and the state with hysteresis, plus one end-to-end run of the pipeline with a fake model
on a synthetic video."""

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

logic = load_project_module("traffic-state", "logic")

FPS = 30.0
WIDTH, HEIGHT = 1280, 720


# --------------------------------------------------------------------------- synthetic camera
# The same synthetic pinhole camera as tests/test_speed_estimation.py: a real perspective.


def camera_homography(height_m: float = 8.0, tilt_deg: float = 12.0, yaw_deg: float = 8.0,
                      focal_px: float = 1500.0) -> np.ndarray:
    tilt, yaw = np.radians(tilt_deg), np.radians(yaw_deg)
    forward = np.array([np.sin(yaw) * np.cos(tilt), np.cos(yaw) * np.cos(tilt), -np.sin(tilt)])
    right = np.array([np.cos(yaw), -np.sin(yaw), 0.0])
    down = np.cross(forward, right)
    rotation = np.stack([right, down, forward])
    centre = np.array([0.0, 0.0, height_m])
    intrinsics = np.array([[focal_px, 0, WIDTH / 2], [0, focal_px, HEIGHT / 2], [0, 0, 1]])
    return intrinsics @ np.column_stack([rotation[:, 0], rotation[:, 1], -rotation @ centre])


def project(homography: np.ndarray, points) -> np.ndarray:
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    image = np.c_[points, np.ones(len(points))] @ homography.T
    return image[:, :2] / image[:, 2:]


CAMERA = camera_homography()
RECTANGLE = np.array([[0.0, 10.0], [3.5, 10.0], [3.5, 64.0], [0.0, 64.0]])
# Road coordinates of the monitor: the rectangle's near end is y = 0 (true y = 10 m).
LANES = [
    logic.Lane("T1", "towards", -7.0, -3.5),
    logic.Lane("T2", "towards", -10.5, -7.0),
    logic.Lane("A1", "away", 0.0, 3.5),
    logic.Lane("A2", "away", 3.5, 7.0),
]
DIRECTIONS = {"towards": -1, "away": 1}


def plane() -> logic.RoadPlane:
    return logic.RoadPlane(project(CAMERA, RECTANGLE), 3.5, 54.0)


def monitor(**kwargs) -> logic.TrafficMonitor:
    return logic.TrafficMonitor(plane(), LANES, DIRECTIONS, line_y=10.0, stretch=(0.0, 50.0),
                                fps=FPS, **kwargs)


def feed(mon, vehicles, frames: int, start: int = 0):
    """``vehicles``: id -> function(t) returning road (x, y) in monitor coordinates, or None
    when the vehicle is not seen. Feeds every frame; returns the crossings in order."""
    for frame in range(start, start + frames):
        t = frame / FPS
        ids, points = [], []
        for tracker_id, position in vehicles.items():
            where = position(t)
            if where is not None:
                ids.append(tracker_id)
                points.append((where[0], where[1] + 10.0))  # monitor y -> true road y
        pixels = project(CAMERA, points) if points else np.zeros((0, 2))
        mon.update(frame, ids, [2] * len(ids), pixels, [True] * len(ids))
    return mon.sorted_crossings()


def straight(x: float, y0: float, speed_kmh: float, start: float = 0.0, end: float = 1e9):
    v = speed_kmh / 3.6

    def position(t: float):
        return (x, y0 + v * (t - start)) if start <= t <= end else None
    return position


# --------------------------------------------------------------------------- small helpers


def test_lane_index_and_find_crossing():
    assert [logic.lane_index(x, LANES) for x in (-5, -8, 1, 5, -2, 9)] == [0, 1, 2, 3, -1, -1]
    times, ys = [0.0, 0.1, 0.2, 0.3], [7.0, 9.0, 11.0, 13.0]
    index, time = logic.find_crossing(times, ys, 10.0, +1)
    assert index == 2 and time == pytest.approx(0.15)
    assert logic.find_crossing(times, ys, 10.0, -1) is None       # wrong direction
    assert logic.find_crossing([0, 1], [12.0, 13.0], 10.0, +1) is None  # starts past the line


def test_reference_point_is_the_bottom_band_of_the_mask():
    masks = np.zeros((2, 100, 100), dtype=bool)
    masks[0, 20:60, 10:50] = True            # a block: bottom band centred on x = 29.5
    masks[0, 55:60, 40:50] = False           # ... except a notch on its right end
    xyxy = np.array([[10, 20, 50, 60], [70, 70, 90, 90]], dtype=float)
    points = logic.reference_points(xyxy, masks, band=0.06)
    assert points[0, 1] == pytest.approx(59.5)
    assert points[0, 0] == pytest.approx(24.5)            # columns 10..39 only
    assert points[1].tolist() == [80.0, 90.0]             # empty mask: box bottom-centre
    assert logic.reference_points(xyxy, None).tolist() == [[30.0, 60.0], [80.0, 90.0]]


def test_round_sig_and_flow_helpers():
    assert logic.round_sig(1437.0, 2) == 1400.0
    assert logic.round_sig(0.0346, 2) == 0.035
    assert logic.round_sig(None) is None and logic.round_sig(0.0) == 0.0
    assert logic.flow_per_hour(8, 20.0) == pytest.approx(1440.0)
    bins = logic.flow_bins([0.5, 4.9, 5.0, 12.0, 14.0], 14.0, 5.0)
    assert [(b["from_s"], b["seconds"], b["vehicles"]) for b in bins] == [
        (0.0, 5.0, 2), (5.0, 5.0, 1), (10.0, 4.0, 2)]
    assert logic.density_per_km([2, 3, 4], 50.0) == pytest.approx(60.0)
    assert logic.harmonic_mean([100.0, 50.0, None]) == pytest.approx(200 / 3)
    assert logic.harmonic_mean([None]) is None
    stats = logic.headway_stats([1.2, 3.0, 1.9, 6.0], 2.0)
    assert stats["headways"] == 4 and stats["below_threshold"] == 2
    assert stats["median_s"] == 2.5 and stats["below_share"] == 0.5
    assert logic.headway_stats([], 2.0)["median_s"] is None


# --------------------------------------------------------------------------- crossings


def test_crossing_time_is_interpolated_between_frames():
    mon = monitor()
    # Away at 100 km/h from y = -5: reaches the line (y = 10) at 15 / 27.78 s = 0.54 s,
    # between frames 16 and 17.
    crossings = feed(mon, {1: straight(1.75, -5.0, 100.0)}, 40)
    assert len(crossings) == 1
    crossing = crossings[0]
    assert crossing.time_s == pytest.approx(15 / (100 / 3.6), abs=1e-6)
    assert LANES[crossing.lane].name == "A1" and crossing.headway_s is None
    assert crossing.speed_kmh == pytest.approx(100.0, abs=1e-6)


def test_headways_per_lane_and_directions():
    mon = monitor()
    vehicles = {
        1: straight(-5.0, 30.0, -40.0),                 # T1, crosses at 20 / 11.1 = 1.8 s
        2: straight(-5.0, 45.0, -40.0),                 # T1, 15 m behind: 1.35 s later
        3: straight(-8.5, 40.0, -40.0),                 # T2, crosses at 2.7 s
        4: straight(5.0, -20.0, 108.0),                 # A2, crosses at 1.0 s
        5: straight(5.0, -80.0, 108.0),                 # A2, 60 m behind: 2.0 s later
    }
    crossings = feed(mon, vehicles, 150)
    by_id = {c.tracker_id: c for c in crossings}
    assert set(by_id) == {1, 2, 3, 4, 5}
    assert by_id[1].headway_s is None and by_id[2].headway_s == pytest.approx(1.35, abs=1e-6)
    assert by_id[3].headway_s is None                   # first in its lane, not 0.9 s after 1
    assert by_id[5].headway_s == pytest.approx(2.0, abs=1e-6)
    assert [LANES[c.lane].name for c in crossings] == ["A2", "T1", "T2", "A2", "T1"]


def test_lane_change_before_the_line_does_not_make_a_false_gap():
    """Vehicle 2 starts behind vehicle 1 in T1 but moves to T2 before the line: it must count
    in T2 (first there), so T1 shows no 0.5 s gap; vehicle 3 then follows it in T2."""
    mon = monitor()

    def changer(t: float):
        x = -5.0 if t < 0.8 else max(-8.5, -5.0 - (t - 0.8) * 7.0)  # 0.5 s lane change
        return (x, 25.0 - 11.11 * t)

    vehicles = {1: straight(-5.0, 20.0, -40.0), 2: changer, 3: straight(-8.5, 40.0, -40.0)}
    crossings = feed(mon, vehicles, 120)
    lanes = {c.tracker_id: LANES[c.lane].name for c in crossings}
    assert lanes == {1: "T1", 2: "T2", 3: "T2"}
    by_id = {c.tracker_id: c for c in crossings}
    assert by_id[2].headway_s is None
    assert by_id[3].headway_s == pytest.approx((40 - 25) / 11.11, abs=0.02)


def test_one_vehicle_only():
    mon = monitor()
    crossings = feed(mon, {7: straight(-5.0, 30.0, -40.0)}, 90)
    assert len(crossings) == 1 and crossings[0].headway_s is None
    density, speed, frames = mon.stretch_stats(mon.lane_indices("towards"))
    assert frames == 90 and speed == pytest.approx(40.0, abs=1e-6)


def test_stopped_vehicle_on_the_line_counts_once():
    mon = monitor()
    rng = np.random.default_rng(0)

    def creeping(t: float):  # arrives at walking pace, then stops on the line and jitters
        y = max(10.0, 13.0 - 3.0 * t)
        return (-5.0, y + rng.normal(0, 0.15))

    crossings = feed(mon, {3: creeping}, 150)
    assert len(crossings) == 1
    assert crossings[0].speed_kmh < 15


def test_backwards_jitter_is_not_a_crossing():
    mon = monitor()
    # An away-lane track that drifts the wrong way over the line (a detector glitch).
    crossings = feed(mon, {4: straight(1.75, 12.0, -30.0)}, 30)
    assert crossings == []


def test_track_that_breaks_and_restarts_at_the_line_counts_once():
    mon = monitor()
    leader = straight(1.75, -5.0, 100.0, end=0.6)        # crosses at 0.54 s, lost at 0.6 s

    def again(t: float):  # new id from 0.65 s, its first sample jittered back before the line
        if t < 0.65:
            return None
        return (1.75, -5.0 + 100 / 3.6 * t - (5.0 if t < 0.68 else 0.0))

    crossings = feed(mon, {1: leader, 2: again, 9: straight(5.0, -40.0, 100.0)}, 60)
    away_a1 = [c for c in crossings if LANES[c.lane].name == "A1"]
    assert len(away_a1) == 1 and away_a1[0].merged_ids == [2]
    assert mon.tracks[2].crossing is away_a1[0]


def test_two_vehicles_seen_together_are_never_merged():
    mon = monitor(min_headway_s=1.0)
    vehicles = {1: straight(1.75, -5.0, 100.0), 2: straight(1.75, -15.0, 100.0)}  # 0.36 s
    crossings = feed(mon, vehicles, 40)
    assert len(crossings) == 2
    assert crossings[1].headway_s == pytest.approx(10 / (100 / 3.6), abs=1e-6)


def test_track_starting_past_the_line_is_not_counted():
    mon = monitor()
    assert feed(mon, {1: straight(-5.0, 5.0, -40.0)}, 30) == []


# --------------------------------------------------------------------------- density and q = kv


def test_density_counts_reference_points_in_the_stretch():
    mon = monitor()
    # Three parked vehicles: two inside the 50 m stretch (one in each towards lane), one past it.
    vehicles = {1: lambda t: (-5.0, 5.0), 2: lambda t: (-8.5, 49.0), 3: lambda t: (-5.0, 51.0),
                4: lambda t: (2.0, 20.0)}
    feed(mon, vehicles, 30)
    density, speed, frames = mon.stretch_stats(mon.lane_indices("towards"))
    assert density == pytest.approx(2 / 0.05) and frames == 30
    assert mon.stretch_stats([0])[0] == pytest.approx(1 / 0.05)
    assert mon.stretch_stats(mon.lane_indices("away"))[0] == pytest.approx(1 / 0.05)
    assert speed == pytest.approx(0.0, abs=1e-6)  # parked: zero speed, not "unknown"
    assert mon.stretch_stats([0], since_s=1.0) == (0.0, None, 0)


def test_flow_equals_density_times_speed_on_a_uniform_stream():
    """Vehicles every 25 m at 90 km/h: q = 3600 veh/h, k = 40 veh/km, v = 90 km/h."""
    mon = monitor()
    speed, spacing = 90.0, 25.0
    vehicles = {i: straight(5.0, -10.0 - spacing * i, speed) for i in range(40)}
    crossings = feed(mon, vehicles, 600)
    seconds = 20.0
    # Measure once the stream fills the stretch (after 60 m / 25 m/s = 2.4 s).
    times = [c.time_s for c in crossings if 4.0 <= c.time_s < 4.0 + 10.0]
    q = logic.flow_per_hour(len(times), 10.0)
    k, v, _ = mon.stretch_stats([3], since_s=4.0, until_s=14.0)
    assert q == pytest.approx(3600.0)
    assert k == pytest.approx(40.0, rel=0.03)
    assert v == pytest.approx(90.0, abs=1e-6)
    assert q / (k * v) == pytest.approx(1.0, rel=0.03)
    headways = [c.headway_s for c in crossings if c.headway_s is not None]
    assert np.allclose(headways, 1.0)
    assert mon.duration_s() == pytest.approx(seconds)


# --------------------------------------------------------------------------- state


def test_state_levels():
    thresholds = logic.StateThresholds(free_kmh=70, queue_kmh=30, dense_density=20,
                                       queue_density=45)
    assert logic.state_level(110, 6, thresholds) == 0
    assert logic.state_level(None, 0, thresholds) == 0          # empty road
    assert logic.state_level(110, 25, thresholds) == 1          # fast but dense
    assert logic.state_level(41, 25, thresholds) == 1
    assert logic.state_level(20, 25, thresholds) == 2
    assert logic.state_level(50, 50, thresholds) == 2
    assert logic.state_level(75, 6, thresholds, relax=0.1) == 1  # 75 < 70 * 1.1


def test_state_tracker_hysteresis():
    tracker = logic.StateTracker(logic.StateThresholds(), hold_s=1.0, margin=0.1)
    assert tracker.update(0.0, 100, 5) == "free flow"
    assert tracker.update(0.5, 60, 5) == "free flow"            # dense, but not for 1 s yet
    assert tracker.update(1.0, 100, 5) == "free flow"           # back: candidate dropped
    for t in np.arange(2.0, 3.01, 0.1):
        state = tracker.update(t, 60, 5)
    assert state == "dense"
    # 72 km/h is above 70 but not above 77 (70 + 10 %): stays dense however long it lasts.
    for t in np.arange(3.1, 8.0, 0.1):
        assert tracker.update(t, 72, 5) == "dense"
    for t in np.arange(8.0, 9.11, 0.1):
        state = tracker.update(t, 90, 5)
    assert state == "free flow"
    timeline = tracker.timeline
    assert [s["state"] for s in timeline] == ["free flow", "dense", "free flow"]
    assert timeline[1]["from_s"] == pytest.approx(2.0)          # dated back to its start
    assert timeline[2]["from_s"] == pytest.approx(8.0)
    assert timeline[-1]["to_s"] == pytest.approx(9.1)


def test_rolling_window():
    window = logic.RollingWindow(1.0)
    for frame in range(60):
        window.add(frame / 30, 2.0, 2 * 50.0, 2)
    density, speed, covered = window.values(50.0)
    assert density == pytest.approx(40.0) and speed == pytest.approx(50.0)
    assert covered == pytest.approx(29 / 30)
    assert logic.RollingWindow(5.0).values(50.0) == (0.0, None, 0.0)


# --------------------------------------------------------------------------- config + pipeline


def test_default_config_loads():
    project = load_project_module("traffic-state", "pipeline")
    config = load_config(PROJECTS_DIR / "traffic-state" / "config.yaml",
                         project.TrafficStateConfig)
    assert config.source.name == "sample.mp4" and config.source.is_file()
    assert [lane.name for lane in config.lanes] == ["T1", "T2", "T3", "A1", "A2"]
    assert config.measure.stretch_m == (0, 54) and config.measure.line_y_m == 10
    assert config.calibration.length_m == 54
    speed_estimation = load_config(PROJECTS_DIR / "speed-estimation" / "config.yaml",
                                   load_project_module("speed-estimation", "pipeline")
                                   .SpeedEstimationConfig)
    assert config.calibration.points == speed_estimation.calibration.points


def test_config_rejects_bad_geometry():
    project = load_project_module("traffic-state", "pipeline")
    base = {
        "source": str(PROJECTS_DIR / "traffic-state" / "config.yaml"),
        "output_dir": "out",
        "calibration": {"points": [[0.4, 0.9], [0.6, 0.9], [0.6, 0.7], [0.5, 0.7]],
                        "width_m": 3.5, "length_m": 54},
        "carriageways": [{"name": "a", "travel": "away"}],
        "lanes": [{"name": "L1", "carriageway": "a", "x": [0, 3.5]}],
    }
    project.TrafficStateConfig.model_validate(base)
    bad = [
        {"lanes": [{"name": "L1", "carriageway": "b", "x": [0, 3.5]}]},
        {"lanes": [{"name": "L1", "carriageway": "a", "x": [3.5, 0]}]},
        {"lanes": [{"name": "L1", "carriageway": "a", "x": [0, 3.5]},
                   {"name": "L2", "carriageway": "a", "x": [3, 7]}]},
        {"lanes": [{"name": "L1", "carriageway": "a", "x": [0, 3.5], "auxiliary": True}]},
        {"measure": {"stretch_m": [50, 0]}},
    ]
    for change in bad:
        with pytest.raises(ValueError):
            project.TrafficStateConfig.model_validate({**base, **change})


def test_config_needs_a_through_lane_per_carriageway():
    """Density per lane divides by each carriageway's through lanes: a carriageway with no
    lanes, or only auxiliary ones, is rejected up front instead of dividing by zero."""
    project = load_project_module("traffic-state", "pipeline")
    base = {
        "source": str(PROJECTS_DIR / "traffic-state" / "config.yaml"),
        "output_dir": "out",
        "calibration": {"points": [[0.4, 0.9], [0.6, 0.9], [0.6, 0.7], [0.5, 0.7]],
                        "width_m": 7, "length_m": 54},
        "carriageways": [{"name": "a", "travel": "away"}, {"name": "b", "travel": "towards"}],
    }
    no_lanes = [{"name": "A1", "carriageway": "a", "x": [0, 3.5]}]
    only_auxiliary = no_lanes + [{"name": "B1", "carriageway": "b", "x": [3.5, 7],
                                  "auxiliary": True}]
    for lanes in (no_lanes, only_auxiliary):
        with pytest.raises(ValueError, match="carriageway 'b' needs at least one through lane"):
            project.TrafficStateConfig.model_validate({**base, "lanes": lanes})
    project.TrafficStateConfig.model_validate(
        {**base, "lanes": only_auxiliary + [{"name": "B2", "carriageway": "b", "x": [7, 10]}]})


SYN_W, SYN_H, SYN_FPS, SYN_FRAMES = 320, 240, 25, 100
CAR = 2


class BlobSegmenter(Segmenter):
    """Every bright blob is a car; returns real masks."""

    device = "cpu"

    @property
    def class_names(self) -> dict[int, str]:
        return {CAR: "car"}

    def predict(self, frame: np.ndarray) -> sv.Detections:
        bright = frame.max(axis=2) > 150
        count, labels, stats, _ = cv2.connectedComponentsWithStats(bright.astype(np.uint8))
        keep = [i for i in range(1, count) if stats[i, cv2.CC_STAT_AREA] >= 50]
        if not keep:
            return sv.Detections.empty()
        boxes = [[stats[i, 0], stats[i, 1], stats[i, 0] + stats[i, 2], stats[i, 1] + stats[i, 3]]
                 for i in keep]
        return sv.Detections(xyxy=np.array(boxes, dtype=np.float32),
                             mask=np.array([labels == i for i in keep]),
                             confidence=np.full(len(keep), 0.9, dtype=np.float32),
                             class_id=np.full(len(keep), CAR))


def write_synthetic_video(path: Path) -> None:
    """Top-down view, 0.1 m per pixel, the road's far end at the top. Left half: two cars
    drive down (towards the camera) at 4 px/frame = 10 m/s = 36 km/h, 120 px (1.2 s) apart.
    Right half: one car drives up (away) at 8 px/frame = 72 km/h."""
    with VideoWriter(path, fps=SYN_FPS, crf=18) as writer:
        for index in range(SYN_FRAMES):
            frame = np.full((SYN_H, SYN_W, 3), 30, dtype=np.uint8)
            for start in (-40, -160):
                bottom = start + 4 * index
                cv2.rectangle(frame, (60, bottom - 30), (90, bottom - 1), (255, 255, 255), -1)
            bottom = 260 - 8 * index
            cv2.rectangle(frame, (220, bottom - 30), (250, bottom - 1), (255, 255, 255), -1)
            writer.write(frame)


def test_pipeline_end_to_end(tmp_path: Path):
    project = load_project_module("traffic-state", "pipeline")
    source = tmp_path / "synthetic.mp4"
    write_synthetic_video(source)
    # Calibration: the whole frame is 32 m x 24 m; road y = 0 at the bottom row, 24 m at the top.
    config = project.TrafficStateConfig(
        source=source,
        output_dir=tmp_path / "out",
        model=ModelConfig(backend="none"),
        calibration={"points": [[0, 240], [320, 240], [320, 0], [0, 0]], "units": "pixel",
                     "width_m": 32, "length_m": 24},
        carriageways=[{"name": "towards", "travel": "towards"},
                      {"name": "away", "travel": "away", "panel": "top-right"}],
        lanes=[{"name": "T1", "carriageway": "towards", "x": [2, 14]},
               {"name": "A1", "carriageway": "away", "x": [18, 30]}],
        measure={"line_y_m": 12, "stretch_m": [4, 20], "bin_seconds": 1.0},
        state={"window_seconds": 1.0, "queue_density": 100},
    )
    pipeline = project.TrafficStatePipeline(config, segmenter=BlobSegmenter())
    result = run_pipeline(pipeline, config.source, config.output_dir)
    assert result.frames == SYN_FRAMES

    rows = {(row["carriageway"], row["lane"]): row for row in result.table}
    assert rows[("towards", "all")]["vehicles"] == 2
    assert rows[("away", "all")]["vehicles"] == 1
    assert rows[("towards", "all")]["speed_kmh"] == 36
    assert rows[("away", "all")]["speed_kmh"] == 72
    assert rows[("towards", "T1")]["median_headway_s"] == pytest.approx(1.2, abs=0.05)
    # The short-headway count is named after no particular threshold (measure.tailgating_s).
    assert rows[("towards", "T1")]["below_threshold"] == 1 and "below_2s" not in rows[
        ("towards", "T1")]
    assert rows[("towards", "all")]["state"] == "dense"          # 36 km/h < 70 km/h

    with result.extras["crossings"].open(encoding="utf-8", newline="") as handle:
        crossings = list(csv.DictReader(handle))
    assert list(crossings[0]) == list(project.CROSSING_COLUMNS)
    assert sorted(c["lane"] for c in crossings) == ["A1", "T1", "T1"]
    # Towards: the first car's lowest row reaches road y = 12 m (row 120) at frame 40.
    first = min((c for c in crossings if c["lane"] == "T1"), key=lambda c: float(c["time_s"]))
    assert float(first["frame"]) == pytest.approx(40.0, abs=0.3)
    assert cv2.imread(str(result.extras["chart"])) is not None

    summary = json.loads(result.summary_path.read_text(encoding="utf-8"))
    towards = summary["carriageways"]["towards"]
    assert towards["vehicles_at_line"] == 2 and towards["headway"]["headways"] == 1
    assert sum(b["vehicles"] for b in towards["bins"]) == 2
    assert summary["stretch_length_m"] == 16
    # The away car makes its stretch dense (fast, but one car in 16 m); once it has left and
    # the 1 s window has emptied, the state returns to free flow after the 1 s hold.
    away = summary["carriageways"]["away"]["state_timeline"]
    assert [segment["state"] for segment in away] == ["dense", "free flow"]
    annotated = video_info(result.video_path)
    assert (annotated.width, annotated.height, annotated.total_frames) == (SYN_W, SYN_H,
                                                                          SYN_FRAMES)


def test_pipeline_with_no_vehicles_writes_empty_results(tmp_path: Path):
    project = load_project_module("traffic-state", "pipeline")
    source = tmp_path / "empty.mp4"
    with VideoWriter(source, fps=SYN_FPS) as writer:
        for _ in range(5):
            writer.write(np.zeros((SYN_H, SYN_W, 3), dtype=np.uint8))
    config = project.TrafficStateConfig(
        source=source, output_dir=tmp_path / "out", model=ModelConfig(backend="none"),
        calibration={"points": [[0.1, 0.9], [0.9, 0.9], [0.9, 0.1], [0.1, 0.1]],
                     "width_m": 10, "length_m": 10},
        carriageways=[{"name": "a", "travel": "away"}],
        lanes=[{"name": "L1", "carriageway": "a", "x": [0, 10]}],
    )
    result = run_pipeline(project.TrafficStatePipeline(config, BlobSegmenter()), source,
                          config.output_dir)
    assert [row["vehicles"] for row in result.table] == [0, 0]
    header = result.extras["crossings"].read_text(encoding="utf-8").strip().split(",")
    assert header == list(project.CROSSING_COLUMNS)
