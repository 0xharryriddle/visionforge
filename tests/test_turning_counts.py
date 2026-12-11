"""Turning counts: gates, routes, origin/destination, U-turns, incomplete tracks, linking and
the matrix - without a model.

The unit tests drive ``projects/turning-counts/logic.py`` with synthetic samples and tracks.
The last tests run the whole pipeline on a synthetic video with a colour-threshold
"segmenter" registered as ``fake-turning``, so video reading, tracking, gates, drawing,
encoding and the JSON/CSV export are exercised without weights.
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
from core.video import VideoWriter, video_info

logic = load_project_module("turning-counts", "logic")
pipeline = load_project_module("turning-counts", "pipeline")

# A plus-shaped junction, 300 x 300 px: one 60 px deep gate on each edge.
NAMES = ["west", "north", "east", "south"]
POLYGONS = [
    np.array([[0, 100], [60, 100], [60, 200], [0, 200]]),
    np.array([[100, 0], [200, 0], [200, 60], [100, 60]]),
    np.array([[240, 100], [300, 100], [300, 200], [240, 200]]),
    np.array([[100, 240], [200, 240], [200, 300], [100, 300]]),
]
WEST, NORTH, EAST, SOUTH = range(4)
CENTRE = (150.0, 150.0)


def junction() -> logic.Gates:
    return logic.Gates(NAMES, POLYGONS)


def samples(points: list[tuple[float, float]], start: int = 0) -> list:
    """One sample per frame from ``start``, the gate looked up in the plus junction."""
    gates = junction().index_of(points)
    return [logic.Sample(start + i, x, y, int(g)) for i, ((x, y), g) in
            enumerate(zip(points, gates, strict=True))]


def path(*legs: tuple[tuple[float, float], tuple[float, float], int]) -> list:
    """Points along straight legs: ``(start, end, frames)`` each (end included)."""
    points: list[tuple[float, float]] = []
    for (x0, y0), (x1, y1), frames in legs:
        for t in np.linspace(0, 1, frames):
            points.append((x0 + (x1 - x0) * t, y0 + (y1 - y0) * t))
    return points


def counter(**kwargs) -> logic.TurningCounter:
    options = {"min_frames": 3, "merge_seconds": 0.4, "uturn_distance": 60.0,
               "link_seconds": 0.4, "link_distance": 40.0, "min_track_frames": 5}
    options.update(kwargs)
    return logic.TurningCounter(junction(), 25, **options)


def drive(tc: logic.TurningCounter, tracks: dict[int, list[tuple[float, float]]],
          starts: dict[int, int] | None = None) -> None:
    """Feed whole tracks (``id -> points``, one per frame from ``starts[id]``) frame by frame."""
    starts = starts or {}
    last = max(starts.get(t, 0) + len(p) for t, p in tracks.items())
    for frame in range(last):
        ids, points = [], []
        for tracker_id, track in tracks.items():
            offset = frame - starts.get(tracker_id, 0)
            if 0 <= offset < len(track):
                ids.append(tracker_id)
                points.append(track[offset])
        tc.update(frame, ids, [2] * len(ids), np.array(points).reshape(-1, 2))


# --- gates -------------------------------------------------------------------------------------


def test_gates_find_the_gate_of_each_point_and_minus_one_outside():
    gates = junction()
    assert gates.index_of([(30, 150), (150, 30), (270, 150), (150, 270), CENTRE]).tolist() == [
        WEST, NORTH, EAST, SOUTH, -1]
    assert gates.index_of([(60, 150)]).tolist() == [WEST], "the edge is inside"
    assert gates.index_of(np.zeros((0, 2))).tolist() == []


def test_overlapping_gates_the_first_one_wins():
    gates = logic.Gates(["a", "b"], [np.array([[0, 0], [10, 0], [10, 10], [0, 10]]),
                                     np.array([[5, 0], [20, 0], [20, 10], [5, 10]])])
    assert gates.index_of([(7, 5), (15, 5)]).tolist() == [0, 1]


@pytest.mark.parametrize(("names", "polygons", "message"), [
    (["a", "a"], [POLYGONS[0], POLYGONS[1]], "unique"),
    (["a"], [POLYGONS[0]], "at least two"),
    (["a", "b"], [POLYGONS[0], [[0, 0], [1, 1]]], "at least 3 points"),
    (["a", "b"], [POLYGONS[0]], "names but"),
])
def test_gates_reject_bad_definitions(names, polygons, message):
    with pytest.raises(ValueError, match=message):
        logic.Gates(names, polygons)


# --- routes: assigning a path to gates ---------------------------------------------------------


def test_a_left_turn_visits_west_then_north():
    route = logic.build_route(samples(path(((10, 150), CENTRE, 10), (CENTRE, (150, 10), 10))))
    assert [visit.gate for visit in route] == [WEST, NORTH]
    assert route[0].first_frame == 0 and route[-1].last_frame == 19


def test_a_box_grazing_a_gate_for_fewer_than_min_frames_is_not_a_visit():
    # Straight through west -> east, clipping the north gate's corner for two frames.
    points = path(((10, 150), (140, 150), 8)) + [(105, 55), (110, 55)] + path(
        ((140, 150), (290, 150), 8))
    route = logic.build_route(samples(points), min_frames=3)
    assert [visit.gate for visit in route] == [WEST, EAST]
    assert [v.gate for v in logic.build_route(samples(points), min_frames=2)] == [
        WEST, NORTH, EAST]


def test_the_same_gate_touched_twice_in_a_row_is_one_visit():
    # Waits on the edge of the west gate, steps out and back in (a wobble), then turns north.
    points = ([(50, 150)] * 5 + [(70, 150)] * 4 + [(50, 150)] * 5
              + path(((60, 150), CENTRE, 6), (CENTRE, (150, 10), 10)))
    route = logic.build_route(samples(points), merge_frames=10)
    assert [visit.gate for visit in route] == [WEST, NORTH]
    assert route[0].first_frame == 0 and route[0].last_frame == 14
    assert route[0].samples == 11, "the frames outside are not counted as inside"


def test_a_long_wait_just_outside_a_gate_is_still_not_a_u_turn():
    # Out of the gate for 50 frames (longer than merge_frames) but never more than 15 px away.
    points = [(50, 150)] * 5 + [(65, 150)] * 50 + [(50, 150)] * 5
    route = logic.build_route(samples(points), merge_frames=10, uturn_distance=60)
    assert [visit.gate for visit in route] == [WEST]


def test_a_u_turn_drives_away_and_comes_back_to_the_same_gate():
    points = path(((10, 150), CENTRE, 12), (CENTRE, (10, 160), 12))
    route = logic.build_route(samples(points), merge_frames=10, uturn_distance=60)
    assert [visit.gate for visit in route] == [WEST, WEST]
    movement = logic.classify(route, 0, len(points) - 1)
    assert movement.complete and movement.u_turn
    assert (movement.origin, movement.destination) == (WEST, WEST)


def test_a_quick_u_turn_shorter_than_merge_frames_still_counts_if_it_went_far():
    # Back after 9 frames: a wobble by time alone, but it went 90 px into the junction.
    points = path(((50, 150), (140, 150), 5), ((140, 150), (50, 150), 5))
    points = [(50, 150)] * 3 + points + [(50, 150)] * 3
    merged_by_time = logic.build_route(samples(points), merge_frames=30, uturn_distance=60)
    assert [visit.gate for visit in merged_by_time] == [WEST], "documented: time OR distance"
    split = logic.build_route(samples(points), merge_frames=4, uturn_distance=60)
    assert [visit.gate for visit in split] == [WEST, WEST]


def test_a_route_through_a_third_gate_keeps_the_first_and_last():
    points = path(((10, 150), (150, 40), 10), ((150, 40), (290, 150), 10))
    route = logic.build_route(samples(points))
    movement = logic.classify(route, 0, len(points) - 1)
    assert (movement.origin, movement.destination, movement.via) == (WEST, EAST, (NORTH,))


# --- pairing entry and exit, and why tracks stay incomplete -------------------------------------


def test_entry_is_the_last_frame_in_the_origin_and_exit_the_first_in_the_destination():
    points = path(((10, 150), CENTRE, 11), (CENTRE, (290, 150), 11))
    route = logic.build_route(samples(points, start=100))
    movement = logic.classify(route, 100, 100 + len(points) - 1)
    in_west = [i for i, (x, _) in enumerate(points) if x <= 60]
    in_east = [i for i, (x, _) in enumerate(points) if x >= 240]
    assert movement.entry_frame == 100 + in_west[-1]
    assert movement.exit_frame == 100 + in_east[0]
    assert movement.exit_frame > movement.entry_frame


def test_entered_but_lost_inside_is_never_left():
    points = path(((10, 150), CENTRE, 12))
    movement = logic.classify(logic.build_route(samples(points)), 0, len(points) - 1)
    assert (movement.status, movement.origin, movement.destination) == (
        logic.NEVER_LEFT, WEST, None)
    assert movement.entry_frame is not None and movement.exit_frame is None


def test_first_seen_inside_then_leaving_is_never_entered():
    points = path((CENTRE, (150, 290), 12))
    movement = logic.classify(logic.build_route(samples(points)), 0, len(points) - 1)
    assert (movement.status, movement.origin, movement.destination) == (
        logic.NEVER_ENTERED, None, SOUTH)


def test_never_in_a_gate_is_inside_only():
    points = path(((100, 140), (200, 160), 20))
    movement = logic.classify(logic.build_route(samples(points)), 0, 19)
    assert movement.status == logic.INSIDE_ONLY and not movement.complete


def test_still_in_view_at_the_end_is_in_progress_whatever_else_is_known():
    entered = logic.build_route(samples(path(((10, 150), CENTRE, 12))))
    leaving = logic.build_route(samples(path((CENTRE, (150, 290), 12))))
    assert logic.classify(entered, 0, 11, in_progress=True).status == logic.IN_PROGRESS
    assert logic.classify(entered, 0, 11, in_progress=True).origin == WEST
    assert logic.classify(leaving, 0, 11, in_progress=True).status == logic.IN_PROGRESS
    assert logic.classify([], 0, 11, in_progress=True).status == logic.IN_PROGRESS
    complete = logic.build_route(samples(path(((10, 150), (290, 150), 20))))
    assert logic.classify(complete, 0, 19, in_progress=True).complete, "a destination wins"


# --- the counter: vehicles, linking, results ---------------------------------------------------


def test_counter_follows_several_vehicles_and_reports_in_order_of_appearance():
    tc = counter()
    drive(tc, {
        7: path(((10, 150), CENTRE, 10), (CENTRE, (150, 10), 10)),  # west -> north
        3: path(((290, 150), (10, 150), 25)),  # east -> west
        9: path((CENTRE, (150, 290), 10)),  # first seen inside, leaves south
    }, starts={7: 0, 3: 2, 9: 5})
    results = {v.vehicle_id: m for v, m in tc.results(end_frame=60)}
    assert [v.vehicle_id for v in tc.reported()] == [7, 3, 9]
    assert (results[7].origin, results[7].destination) == (WEST, NORTH)
    assert (results[3].origin, results[3].destination) == (EAST, WEST)
    assert results[9].status == logic.NEVER_ENTERED
    assert tc.origin_of(7) == WEST and tc.origin_of(9) is None and tc.origin_of(99) is None


def test_short_tracks_are_noise_and_not_reported():
    tc = counter(min_track_frames=5)
    drive(tc, {1: [(150, 150)] * 4, 2: [(150, 150)] * 5})
    assert [v.vehicle_id for v in tc.reported()] == [2]


def test_end_tolerance_decides_what_is_still_in_progress():
    tc = counter()
    drive(tc, {1: path(((10, 150), CENTRE, 12))})  # last seen on frame 11
    assert tc.results(end_frame=20, end_tolerance=5)[0][1].status == logic.NEVER_LEFT
    assert tc.results(end_frame=20, end_tolerance=9)[0][1].status == logic.IN_PROGRESS
    assert tc.results()[0][1].status == logic.NEVER_LEFT, "no end frame: nothing in progress"


def test_a_vehicle_lost_inside_is_continued_by_a_new_id_nearby():
    tc = counter(link_seconds=0.4, link_distance=40)  # 10 frames
    full = path(((10, 150), (290, 150), 29))  # 10 px per frame
    drive(tc, {1: full[:12], 2: full[16:]}, starts={1: 0, 2: 16})  # hidden for 4 frames
    assert tc.links == [(1, 2)]
    [(vehicle, movement)] = tc.results(end_frame=100)
    assert vehicle.tracker_ids == [1, 2]
    assert (movement.origin, movement.destination) == (WEST, EAST)
    assert tc.vehicle_of(2) is vehicle


@pytest.mark.parametrize(("case", "lost_at", "second", "start"), [
    ("too late", (120, 150), (190, 150), 30),  # gap of 19 frames > 10
    ("too far", (120, 150), (150, 225), 16),  # 77 px from the predicted (170, 150)
    ("in a gate", (225, 150), (250, 150), 12),  # 5 px away, but in a gate: a new vehicle
])
def test_a_new_id_is_not_linked_when(case, lost_at, second, start):
    tc = counter(link_seconds=0.4, link_distance=40)
    first = path(((10, 150), lost_at, 12))
    drive(tc, {1: first, 2: path((second, (290, 150), 10))}, starts={1: 0, 2: start})
    assert tc.links == [], case
    assert len(tc.vehicles) == 2


def test_only_vehicles_that_came_in_and_have_not_left_are_linked():
    tc = counter(link_seconds=0.4, link_distance=40)
    # Vehicle 1 was only ever seen inside: no entry, so nothing to continue.
    drive(tc, {1: path(((100, 150), (130, 150), 8)), 2: path(((140, 150), (290, 150), 15))},
          starts={1: 0, 2: 10})
    assert tc.links == []


def test_the_nearest_lost_vehicle_wins_and_a_visible_one_is_never_linked():
    tc = counter(link_seconds=0.4, link_distance=60)
    a = path(((10, 140), (110, 140), 11))  # lost at frame 10 near (110, 140)
    b = path(((10, 175), (100, 175), 10))  # lost at frame 9 near (100, 175)
    visible = path(((10, 141), (128, 141), 13), ((128, 141), (128, 141), 10))  # in view
    drive(tc, {1: a, 2: b, 3: visible, 4: path(((128, 141), (290, 141), 12))},
          starts={1: 0, 2: 0, 3: 0, 4: 12})
    assert tc.links == [(1, 4)]


# --- matrix and totals -------------------------------------------------------------------------


def movements_for_matrix() -> list:
    complete = logic.Movement
    return [
        complete(logic.COMPLETE, WEST, NORTH, 1, 5),
        complete(logic.COMPLETE, WEST, NORTH, 2, 6),
        complete(logic.COMPLETE, EAST, WEST, 3, 9),
        complete(logic.COMPLETE, SOUTH, SOUTH, 4, 20),  # a U-turn
        logic.Movement(logic.NEVER_LEFT, origin=EAST, entry_frame=3),
        logic.Movement(logic.NEVER_ENTERED, destination=NORTH, exit_frame=8),
        logic.Movement(logic.INSIDE_ONLY),
        logic.Movement(logic.IN_PROGRESS, origin=WEST),
    ]


def test_the_matrix_counts_only_completed_movements_rows_from_columns_to():
    matrix = logic.od_matrix(movements_for_matrix(), 4)
    expected = np.zeros((4, 4), dtype=int)
    expected[WEST, NORTH], expected[EAST, WEST], expected[SOUTH, SOUTH] = 2, 1, 1
    assert matrix.tolist() == expected.tolist()
    assert int(np.trace(matrix)) == 1, "the diagonal holds U-turns"


def test_arm_totals_are_row_and_column_sums():
    totals = logic.arm_totals(logic.od_matrix(movements_for_matrix(), 4))
    assert totals == [{"in": 2, "out": 1}, {"in": 0, "out": 2}, {"in": 1, "out": 0},
                      {"in": 1, "out": 1}]
    assert sum(t["in"] for t in totals) == sum(t["out"] for t in totals) == 4


def test_incomplete_counts_list_every_reason_including_zeros():
    assert logic.incomplete_counts(movements_for_matrix()) == {
        "never_left": 1, "never_entered": 1, "inside_only": 1, "in_progress": 1}
    assert logic.incomplete_counts([]) == dict.fromkeys(logic.INCOMPLETE_REASONS, 0)


def test_od_rows_cover_every_pair_with_shares_that_add_up():
    rows = logic.od_rows(logic.od_matrix(movements_for_matrix(), 4), NAMES)
    assert len(rows) == 16
    assert rows[1] == {"origin": "west", "destination": "north", "movement": "west -> north",
                       "count": 2, "share_pct": 50.0}
    assert sum(row["count"] for row in rows) == 4
    assert sum(row["share_pct"] for row in rows) == pytest.approx(100.0)
    empty = logic.od_rows(np.zeros((2, 2), dtype=int), ["a", "b"])
    assert [row["share_pct"] for row in empty] == [0.0] * 4


# --- config ------------------------------------------------------------------------------------


def test_the_default_config_loads_with_three_gates_on_the_sample():
    config = load_config(PROJECTS_DIR / "turning-counts" / "config.yaml",
                         pipeline.TurningCountsConfig)
    assert [gate.name for gate in config.gates] == ["left", "far", "side"]
    assert config.source.name == "sample.mp4" and config.source.is_file()
    assert config.model.weights == "yolo26n-seg.pt"
    polygons = [gate.to_pixels(1280, 720) for gate in config.gates]
    gates = logic.Gates([gate.name for gate in config.gates], polygons)
    centres = [polygon.mean(axis=0) for polygon in polygons]
    assert gates.index_of(centres).tolist() == [0, 1, 2], "gates do not swallow each other"


def test_gate_text_round_trips_and_mistakes_are_reported():
    config = load_config(PROJECTS_DIR / "turning-counts" / "config.yaml",
                         pipeline.TurningCountsConfig)
    assert pipeline.parse_gates(pipeline.gates_to_yaml(config.gates)) == config.gates
    assert len(pipeline.parse_gates('{"gates": [{"name": "a", "points": [[0,0],[1,0],[1,1]]},'
                                    '{"name": "b", "points": [[0,0],[0,1],[1,1]]}]}')) == 2
    with pytest.raises(ValueError, match="at least two gates"):
        pipeline.parse_gates("- name: a\n  points: [[0, 0], [1, 0], [1, 1]]\n")
    with pytest.raises(ValueError, match="unique"):
        pipeline.parse_gates("- {name: a, points: [[0, 0], [1, 0], [1, 1]]}\n"
                             "- {name: a, points: [[0, 0], [0, 1], [1, 1]]}\n")
    with pytest.raises(ValueError):
        pipeline.parse_gates("- name: a\n  points: [[0, 0], [2, 0], [1, 1]]\n"
                             "- name: b\n  points: [[0, 0], [0, 1], [1, 1]]\n")


# --- end to end with a fake model ----------------------------------------------------------------

WIDTH, HEIGHT, FRAMES, FPS = 320, 240, 60, 25
CAR, TRUCK = 2, 7
BGR = {"red": (0, 0, 255), "green": (0, 255, 0), "blue": (255, 0, 0)}
CLASS_OF = {"red": CAR, "green": TRUCK, "blue": CAR}
E2E_GATES = [
    {"name": "west", "points": [[0.0, 0.25], [0.125, 0.25], [0.125, 0.75], [0.0, 0.75]]},
    {"name": "east", "points": [[0.8125, 0.25], [1.0, 0.25], [1.0, 0.75], [0.8125, 0.75]]},
    {"name": "south", "points": [[0.3125, 0.8125], [0.6875, 0.8125], [0.6875, 1.0],
                                 [0.3125, 1.0]]},
]


@register_backend("fake-turning")
class SquareSegmenter(Segmenter):
    """Finds the red, green and blue squares by thresholding; returns real masks."""

    def __init__(self, config: ModelConfig) -> None:
        self.device = "cpu"

    @property
    def class_names(self) -> dict[int, str]:
        return {CAR: "car", TRUCK: "truck"}

    def predict(self, frame: np.ndarray) -> sv.Detections:
        channels = {name: frame[..., i].astype(int) for i, name in enumerate("bgr")}
        boxes, masks, class_ids = [], [], []
        for colour, (b, g, r) in BGR.items():
            mask = np.ones(frame.shape[:2], dtype=bool)
            for value, channel in zip((b, g, r), "bgr", strict=True):
                mask &= channels[channel] > 150 if value else channels[channel] < 100
            if mask.sum() < 50:
                continue
            ys, xs = np.nonzero(mask)
            boxes.append([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1])
            masks.append(mask)
            class_ids.append(CLASS_OF[colour])
        if not boxes:
            return sv.Detections.empty()
        return sv.Detections(xyxy=np.array(boxes, dtype=np.float32), mask=np.array(masks),
                             confidence=np.full(len(boxes), 0.9, dtype=np.float32),
                             class_id=np.array(class_ids))


def square_centres(index: int) -> dict[str, tuple[int, int]]:
    """Where each square is on frame ``index`` (absent once it has left)."""
    centres = {}
    red_x = 20 if index < 8 else 20 + 10 * (index - 8)  # waits in west, drives to east
    if red_x <= 300:
        centres["red"] = (red_x, 100)
    if index <= 23:  # waits in east, drives west to the middle ...
        centres["green"] = (300 if index < 10 else 300 - 10 * (index - 9), 150)
    elif 150 + 8 * (index - 23) <= 222:  # ... then turns down into south
        centres["green"] = (160, 150 + 8 * (index - 23))
    if index <= 20:  # comes up out of south and vanishes in the middle: never left
        centres["blue"] = (120, 225 - 5 * index)
    return centres


def write_synthetic_video(path: Path) -> None:
    with VideoWriter(path, fps=FPS, crf=18) as writer:
        for index in range(FRAMES):
            frame = np.full((HEIGHT, WIDTH, 3), 30, dtype=np.uint8)
            for colour, (x, y) in square_centres(index).items():
                cv2.rectangle(frame, (x - 15, y - 15), (x + 15, y + 15), BGR[colour], -1)
            writer.write(frame)


def e2e_config(tmp_path: Path, source: Path):
    return pipeline.TurningCountsConfig(
        source=source, output_dir=tmp_path / "out", model=ModelConfig(backend="fake-turning"),
        gates=E2E_GATES,
    )


def test_pipeline_counts_movements_and_writes_all_outputs(tmp_path: Path):
    source = tmp_path / "junction.mp4"
    write_synthetic_video(source)
    config = e2e_config(tmp_path, source)
    project = pipeline.TurningCountsPipeline(config)
    result = run_pipeline(project, config.source, config.output_dir)

    assert result.frames == FRAMES
    counts = {row["movement"]: row["count"] for row in result.table}
    assert len(result.table) == 9
    assert {m: c for m, c in counts.items() if c} == {"west -> east": 1, "east -> south": 1}
    assert {row["movement"]: row["share_pct"] for row in result.table}["west -> east"] == 50.0

    annotated = video_info(result.video_path)
    assert (annotated.width, annotated.height) == (WIDTH, HEIGHT)
    assert annotated.total_frames == FRAMES

    summary = json.loads(result.summary_path.read_text(encoding="utf-8"))
    assert summary["frames_processed"] == FRAMES
    assert summary["matrix"]["gates"] == ["west", "east", "south"]
    assert summary["matrix"]["counts"] == [[0, 1, 0], [0, 0, 1], [0, 0, 0]]
    assert summary["arms"] == {"west": {"in": 1, "out": 0}, "east": {"in": 1, "out": 1},
                               "south": {"in": 0, "out": 1}}
    assert summary["completed_movements"] == 2 and summary["u_turns"] == 0
    assert summary["incomplete"]["total"] == 1 and summary["incomplete"]["never_left"] == 1
    assert summary["per_movement_class"] == {"west -> east": {"car": 1},
                                             "east -> south": {"truck": 1}}

    with result.table_path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert rows[1] == {"origin": "west", "destination": "east", "movement": "west -> east",
                       "count": "1", "share_pct": "50.0"}

    vehicles_path = result.extras["vehicles"]
    assert vehicles_path.name == f"{source.stem}_vehicles.csv"
    with vehicles_path.open(encoding="utf-8", newline="") as handle:
        vehicles = list(csv.DictReader(handle))
    assert list(vehicles[0]) == list(pipeline.VEHICLE_COLUMNS)
    by_route = {(v["origin"], v["destination"]): v for v in vehicles}
    red = by_route[("west", "east")]
    assert red["class"] == "car" and red["status"] == "complete"
    assert float(red["entry_time_s"]) < float(red["exit_time_s"])
    assert float(red["seconds_inside"]) == pytest.approx(
        float(red["exit_time_s"]) - float(red["entry_time_s"]), abs=0.011)
    assert by_route[("east", "south")]["class"] == "truck"
    assert by_route[("south", "")]["status"] == "never_left"


def test_a_short_run_reports_vehicles_still_in_view_as_in_progress(tmp_path: Path):
    source = tmp_path / "junction.mp4"
    write_synthetic_video(source)
    config = e2e_config(tmp_path, source)
    result = run_pipeline(pipeline.TurningCountsPipeline(config), source, config.output_dir,
                          max_frames=20)
    summary = result.summary
    assert summary["completed_movements"] == 0
    assert summary["incomplete"]["in_progress"] == 3, "all three squares are still moving"
    assert all(row["count"] == 0 for row in result.table)
