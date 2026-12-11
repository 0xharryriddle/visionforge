"""Parking occupancy: model-free tests of the decision logic, plus one end-to-end run.

The end-to-end test draws red rectangles ("cars") on a synthetic video and registers a
colour-threshold segmenter as a fake backend, so the whole chain - slot geometry, coverage,
anchor rule, smoothing, drawing, encoding, JSON/CSV export - runs without weights.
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
from pydantic import ValidationError

from core.config import ModelConfig, PolygonConfig
from core.models import Segmenter, register_backend
from core.runner import run_pipeline
from core.video import VideoWriter, video_info

logic = load_project_module("parking-occupancy", "logic")
project = load_project_module("parking-occupancy", "pipeline")

W, H = 100, 100


def square_slot(name: str, x0: int, y0: int, x1: int, y1: int):
    polygon = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
    return logic.SlotRegion.from_polygon(name, polygon, (W, H))


def vehicles(*boxes: tuple[int, int, int, int], masks: bool = True) -> sv.Detections:
    """Detections whose masks fill their boxes exactly (end-exclusive pixel boxes)."""
    if not boxes:
        return sv.Detections.empty()
    mask = np.zeros((len(boxes), H, W), dtype=bool)
    for i, (x0, y0, x1, y1) in enumerate(boxes):
        mask[i, y0:y1, x0:x1] = True
    return sv.Detections(
        xyxy=np.array(boxes, dtype=np.float32),
        mask=mask if masks else None,
        confidence=np.full(len(boxes), 0.9, dtype=np.float32),
        class_id=np.zeros(len(boxes), dtype=int),
    )


def monitor(**kwargs):
    settings = dict(fps=10, occupied_threshold=0.4, free_threshold=0.2, occupy_frames=3,
                    release_frames=3, timeline_every=10)
    settings.update(kwargs)
    return logic.OccupancyMonitor(["S1"], **settings)


# --- geometry and per-frame scores ---------------------------------------------------------

def test_slot_region_rasterises_and_clips_to_the_frame():
    slot = square_slot("S", 10, 10, 29, 29)
    assert slot.area == 20 * 20
    clipped = logic.SlotRegion.from_polygon("C", np.array([[90, 90], [130, 90], [130, 130],
                                                           [90, 130]]), (W, H))
    assert clipped.area == 10 * 10
    with pytest.raises(ValueError, match="no area"):
        logic.SlotRegion.from_polygon("X", np.array([[200, 200], [210, 200], [210, 210]]), (W, H))


def test_coverage_is_the_share_of_the_slot_under_each_mask():
    slots = [square_slot("L", 0, 0, 19, 19), square_slot("R", 50, 0, 69, 19)]
    detections = vehicles((0, 0, 20, 20), (50, 0, 60, 20), (90, 90, 100, 100))
    coverage = logic.coverage_matrix(detections, slots)
    np.testing.assert_allclose(coverage, [[1.0, 0.0], [0.0, 0.5], [0.0, 0.0]])
    # Without masks the boxes are used instead.
    np.testing.assert_allclose(logic.coverage_matrix(vehicles((0, 0, 10, 20), masks=False),
                                                     slots), [[0.5, 0.0]])
    assert logic.coverage_matrix(sv.Detections.empty(), slots).shape == (0, 2)


def test_anchor_matrix_with_tolerance():
    slots = [square_slot("L", 0, 0, 19, 19), square_slot("R", 50, 0, 69, 19)]
    points = np.array([[10, 10], [60, 22], [40, 40]])
    np.testing.assert_array_equal(logic.anchor_matrix(points, slots),
                                  [[True, False], [False, False], [False, False]])
    np.testing.assert_array_equal(logic.anchor_matrix(points, slots, tolerance=5),
                                  [[True, False], [False, True], [False, False]])


def test_each_vehicle_counts_for_one_slot_only():
    # One vehicle covers 80% of L and 30% of R (a tall car spilling into the next bay).
    coverage = np.array([[0.8, 0.3]])
    np.testing.assert_allclose(logic.slot_scores(coverage), [0.8, 0.0])
    np.testing.assert_allclose(logic.slot_scores(coverage, exclusive=False), [0.8, 0.3])
    # Two partial detections of one car add up, capped at 1.
    np.testing.assert_allclose(logic.slot_scores(np.array([[0.7, 0], [0.6, 0]])), [1.0, 0.0])
    assert logic.slot_scores(np.zeros((0, 3))).tolist() == [0, 0, 0]


def test_anchor_rule_keeps_a_neighbouring_row_out_of_the_slot():
    # A car parked in the next row spills 30% into slot L, but stands outside it.
    slots = [square_slot("L", 0, 0, 19, 19)]
    spill = vehicles((0, 14, 20, 40))
    coverage = logic.coverage_matrix(spill, slots)
    assert coverage[0, 0] == pytest.approx(0.3)
    eligible = logic.anchor_matrix(spill.get_anchors_coordinates(sv.Position.BOTTOM_CENTER),
                                   slots)
    assert logic.slot_scores(coverage, eligible).tolist() == [0.0]
    parked = vehicles((0, 0, 20, 18))
    eligible = logic.anchor_matrix(parked.get_anchors_coordinates(sv.Position.BOTTOM_CENTER),
                                   slots)
    assert logic.slot_scores(logic.coverage_matrix(parked, slots), eligible)[0] == \
        pytest.approx(0.9)


# --- smoothing -------------------------------------------------------------------------------

def feed(m, scores):
    return [bool(m.update(np.array([score]))[0]) for score in scores]


def test_first_frame_sets_the_initial_state():
    assert feed(monitor(), [0.9]) == [True]
    assert feed(monitor(), [0.1]) == [False]


def test_missed_detections_do_not_free_an_occupied_slot():
    m = monitor()
    states = feed(m, [0.9, 0.0, 0.9, 0.0, 0.0, 0.9, 0.9, 0.9])
    assert all(states)
    assert m.changes.tolist() == [0]


def test_a_car_driving_across_a_free_slot_does_not_occupy_it():
    m = monitor()
    assert not any(feed(m, [0.0, 0.9, 0.9, 0.0, 0.0, 0.0]))
    assert m.events == []


def test_a_sustained_change_flips_after_the_debounce():
    m = monitor()
    states = feed(m, [0.0, 0.9, 0.9, 0.9, 0.9, 0.0, 0.0, 0.0])
    assert states == [False, False, False, True, True, True, True, False]
    assert m.events == [
        {"frame": 3, "time_s": 0.3, "slot": "S1", "state": "occupied"},
        {"frame": 7, "time_s": 0.7, "slot": "S1", "state": "free"},
    ]


def test_debounce_and_ratio_follow_the_frame_index_on_a_live_source():
    m = logic.OccupancyMonitor(["S1"], fps=10, occupy_frames=30, release_frames=30,
                               timeline_every=30)
    # A live source processes every 10th frame: 3 s of a car parked is 3 processed frames.
    for index, score in zip((0, 10, 20, 30, 40, 50), (0.0, 0.0, 0.9, 0.9, 0.9, 0.9), strict=True):
        m.update(np.array([score]), frame_index=index)
    assert m.events == [{"frame": 40, "time_s": 4.0, "slot": "S1", "state": "occupied"}]
    assert m.frames == 6 and m.span == 51
    assert m.occupied_ratio()[0] == pytest.approx(20 / 51)  # 2 steps of 10 frames of 51
    assert [row["time_s"] for row in m.timeline] == [0.0, 3.0]


def test_hysteresis_between_the_two_thresholds_keeps_the_state():
    occupied = monitor()
    assert all(feed(occupied, [0.9] + [0.3] * 10))       # 0.3 > free threshold: stays
    free = monitor()
    assert not any(feed(free, [0.0] + [0.3] * 10))       # 0.3 < occupied threshold: stays


def test_leaky_evidence_tolerates_flicker():
    m = monitor(occupy_frames=4)
    # Detected two frames out of three: net evidence still grows, so the slot ends up occupied.
    states = feed(m, [0.0] + [0.9, 0.9, 0.0] * 4)
    assert states[-1] is True
    # Detected one frame out of two: no net evidence, stays free.
    assert not any(feed(monitor(occupy_frames=4), [0.0] + [0.9, 0.0] * 10))


def test_statistics_table_and_timeline():
    m = logic.OccupancyMonitor(["A", "B"], fps=10, occupy_frames=1, release_frames=1,
                               timeline_every=5)
    for _ in range(4):
        m.update(np.array([0.9, 0.0]))
    for _ in range(6):
        m.update(np.array([0.0, 0.0]))
    assert m.table() == [
        {"slot": "A", "initial": "occupied", "final": "free", "changes": 1,
         "occupied_ratio": 0.4},
        {"slot": "B", "initial": "free", "final": "free", "changes": 0, "occupied_ratio": 0.0},
        {"slot": "TOTAL", "initial": "1/2 occupied", "final": "0/2 occupied", "changes": 1,
         "occupied_ratio": 0.2},
    ]
    summary = m.summary()
    assert summary["final"] == {"free": 2, "occupied": 0}
    assert summary["per_slot"]["A"]["state_changes"] == 1
    assert summary["free_timeline"] == [{"time_s": 0.0, "free": 1, "occupied": 1},
                                        {"time_s": 0.5, "free": 2, "occupied": 0}]
    json.dumps(summary)  # JSON-serialisable


def test_monitor_rejects_bad_settings():
    with pytest.raises(ValueError):
        logic.OccupancyMonitor(["A"], fps=10, occupied_threshold=0.2, free_threshold=0.5)
    with pytest.raises(ValueError):
        logic.OccupancyMonitor(["A", "A"], fps=10)
    with pytest.raises(ValueError):
        monitor().update(np.array([0.5, 0.5]))


# --- configuration ---------------------------------------------------------------------------

def test_slots_to_yaml_round_trips_any_name_and_exact_points():
    slots = [PolygonConfig(name=name, points=[(0.123456789, 0.1), (0.5, 0.1), (0.5, 0.987654321)])
             for name in ("P #3", "row: B", "1", "Platz S\u00fcd", 'say "hi"')]
    slots.append(PolygonConfig(name="px", points=[(10.25, 20), (300, 20), (300, 400)],
                               units="pixel"))
    assert project.parse_slots(project.slots_to_yaml(slots)) == slots


def test_parse_slots_accepts_yaml_json_and_config_files():
    yaml_text = "- {name: A1, points: [[0.1, 0.1], [0.2, 0.1], [0.2, 0.2]]}\n"
    json_text = '{"slots": [{"name": "A1", "points": [[0.1, 0.1], [0.2, 0.1], [0.2, 0.2]]}]}'
    assert project.parse_slots(yaml_text) == project.parse_slots(json_text)
    slots = project.parse_slots(project.slots_to_yaml(project.parse_slots(yaml_text)))
    assert slots[0].name == "A1" and slots[0].points[2] == (0.2, 0.2)
    config_slots = project.parse_slots(
        (Path(project.__file__).parent / "config.yaml").read_text(encoding="utf-8"))
    assert len(config_slots) >= 8
    with pytest.raises(ValueError):
        project.parse_slots("[]")
    with pytest.raises(ValueError):
        project.parse_slots(yaml_text * 2)  # duplicate names
    with pytest.raises(ValidationError):
        project.parse_slots("- {name: A, points: [[0.1, 0.1], [2, 0.1], [0.2, 0.2]]}")


def test_config_validation(tmp_path: Path):
    base = {"source": tmp_path / "v.mp4", "output_dir": tmp_path,
            "slots": [{"name": "A", "points": [(0, 0), (1, 0), (1, 1)]}]}
    project.ParkingOccupancyConfig(**base)
    with pytest.raises(ValidationError):
        project.ParkingOccupancyConfig(**{**base, "slots": base["slots"] * 2})
    with pytest.raises(ValidationError):
        project.ParkingOccupancyConfig(
            **base, occupancy={"occupied_coverage": 0.2, "free_coverage": 0.3})


# --- end to end ------------------------------------------------------------------------------

VW, VH, FPS, FRAMES = 320, 240, 10, 50
SLOT_1 = (40, 120, 120, 200)     # x0, y0, x1, y1 in pixels
SLOT_2 = (200, 120, 280, 200)


@register_backend("fake-parking")
class RedCarSegmenter(Segmenter):
    """Every red blob is a "car"; returns real masks."""

    def __init__(self, config: ModelConfig) -> None:
        self.device = "cpu"

    @property
    def class_names(self) -> dict[int, str]:
        return {2: "car"}

    def predict(self, frame: np.ndarray) -> sv.Detections:
        blue, green, red = (frame[..., i].astype(int) for i in range(3))
        red_mask = ((red > 150) & (green < 100) & (blue < 100)).astype(np.uint8)
        count, labels = cv2.connectedComponents(red_mask)
        boxes, masks = [], []
        for label in range(1, count):
            mask = labels == label
            if mask.sum() < 50:
                continue
            ys, xs = np.nonzero(mask)
            boxes.append([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1])
            masks.append(mask)
        if not boxes:
            return sv.Detections.empty()
        return sv.Detections(xyxy=np.array(boxes, dtype=np.float32), mask=np.array(masks),
                             confidence=np.full(len(boxes), 0.9, dtype=np.float32),
                             class_id=np.full(len(boxes), 2))


def write_parking_video(path: Path) -> None:
    """Slot 1: parked all along, but missed in frame 20. Slot 2: a car crosses it in frames
    5-7, then a car parks there from frame 25. A car parked in the next row (below) covers
    a third of slot 2's outline all along, but stands outside it."""
    with VideoWriter(path, fps=FPS, crf=18) as writer:
        for index in range(FRAMES):
            frame = np.full((VH, VW, 3), 40, dtype=np.uint8)
            red = (0, 0, 230)
            if index != 20:
                cv2.rectangle(frame, (45, 125), (115, 185), red, -1)
            if 5 <= index <= 7 or index >= 25:
                cv2.rectangle(frame, (205, 125), (275, 160), red, -1)
            cv2.rectangle(frame, (205, 170), (275, 235), red, -1)  # next row
            writer.write(frame)


def pixel_slot(name: str, box: tuple[int, int, int, int]) -> dict:
    x0, y0, x1, y1 = box
    return {"name": name, "units": "pixel", "points": [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]}


def test_pipeline_end_to_end(tmp_path: Path):
    source = tmp_path / "parking.mp4"
    write_parking_video(source)
    config = project.ParkingOccupancyConfig(
        source=source,
        output_dir=tmp_path / "out",
        model=ModelConfig(backend="fake-parking"),
        slots=[pixel_slot("S1", SLOT_1), pixel_slot("S2", SLOT_2)],
        occupancy={"occupy_seconds": 0.5, "release_seconds": 0.5},
    )
    result = run_pipeline(project.ParkingOccupancyPipeline(config), config.source,
                          config.output_dir)

    assert result.frames == FRAMES
    assert result.table == [
        {"slot": "S1", "initial": "occupied", "final": "occupied", "changes": 0,
         "occupied_ratio": 1.0},
        {"slot": "S2", "initial": "free", "final": "occupied", "changes": 1,
         "occupied_ratio": 0.42},
        {"slot": "TOTAL", "initial": "1/2 occupied", "final": "2/2 occupied", "changes": 1,
         "occupied_ratio": 0.71},
    ]

    summary = json.loads(result.summary_path.read_text(encoding="utf-8"))
    assert summary["frames_processed"] == FRAMES
    assert summary["events"] == [{"frame": 29, "time_s": 2.9, "slot": "S2",
                                  "state": "occupied"}]
    assert [point["free"] for point in summary["free_timeline"]] == [1, 1, 1, 0, 0]
    assert summary["model"]["backend"] == "fake-parking"

    annotated = video_info(result.video_path)
    assert (annotated.width, annotated.height, annotated.total_frames) == (VW, VH, FRAMES)

    with result.table_path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert [row["slot"] for row in rows] == ["S1", "S2", "TOTAL"]
    assert rows[1]["final"] == "occupied"


def test_without_the_anchor_rule_the_next_row_occupies_the_slot(tmp_path: Path):
    source = tmp_path / "parking.mp4"
    write_parking_video(source)
    config = project.ParkingOccupancyConfig(
        source=source,
        output_dir=tmp_path / "out",
        model=ModelConfig(backend="fake-parking"),
        slots=[pixel_slot("S1", SLOT_1), pixel_slot("S2", SLOT_2)],
        occupancy={"anchor": None},
    )
    result = run_pipeline(project.ParkingOccupancyPipeline(config), source, config.output_dir,
                          max_frames=3)
    assert result.table[1]["initial"] == "occupied"  # wrong: only the next row's car is there
