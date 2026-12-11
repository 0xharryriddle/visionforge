"""Path patterns: paths, the direction-aware distance, linking, clustering into routes, route
assignment of partial tracks, the three flags and saving/loading routes - without a model.

The unit tests drive ``projects/path-patterns/logic.py`` with synthetic trajectories. The last
tests run the whole pipeline (both passes of the learn mode, and the one live pass of the
score mode) on a synthetic video with a colour-threshold "segmenter" registered as
``fake-paths``, so video reading, tracking, drawing, encoding and the JSON/CSV/PNG export are
exercised without weights.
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

from core.config import ModelConfig
from core.models import Segmenter, register_backend
from core.runner import run_pipeline
from core.video import VideoInfo, VideoWriter, video_info

logic = load_project_module("path-patterns", "logic")
pipeline = load_project_module("path-patterns", "pipeline")

FPS = 25.0
SETTINGS = logic.RouteSettings(points=24, threshold=25.0, direction_weight=200.0,
                               min_objects=2, min_spread=5.0, unusual=3.0, min_length=40.0,
                               min_assign_length=30.0, smooth_window=3, stop_seconds=3.0,
                               stop_speed=8.0, normal_stop_fraction=0.25, stop_bins=10)


def line(start, end, frames: int, *, track_id: int = 0, first: int = 0, wobble: float = 0.0,
         seed: int = 0) -> logic.Track:
    """A straight track from ``start`` to ``end`` over ``frames`` samples, with a little
    random sideways noise."""
    t = np.linspace(0.0, 1.0, frames)[:, None]
    points = np.asarray(start, float) + t * (np.asarray(end, float) - np.asarray(start, float))
    points += np.random.default_rng(seed).normal(0.0, wobble, points.shape)
    return logic.Track(track_id, np.arange(first, first + frames), points)


def polyline_track(corners, frames_per_leg: int, *, track_id: int = 0, first: int = 0,
                   seed: int = 0, wobble: float = 0.5) -> logic.Track:
    legs = [line(a, b, frames_per_leg, seed=seed + i, wobble=wobble).points[:-1]
            for i, (a, b) in enumerate(zip(corners[:-1], corners[1:], strict=True))]
    points = np.concatenate([*legs, np.asarray(corners[-1], float)[None]])
    return logic.Track(track_id, np.arange(first, first + len(points)), points)


def learn(tracks, settings=SETTINGS):
    return logic.learn_routes(tracks, FPS, 400, 400, settings, "synthetic")


def east(n: int = 4, start_id: int = 0, y: float = 200.0, length: int = 60) -> list:
    """``n`` objects driving west to east along ``y``."""
    return [line((20, y + 2 * k), (380, y - 2 * k), length + 5 * k, track_id=start_id + k,
                 first=100 * k, wobble=1.0, seed=k) for k in range(n)]


# --------------------------------------------------------------------------- paths


def test_resample_spaces_points_evenly_and_keeps_the_ends():
    path = logic.resample([[0, 0], [10, 0], [10, 30]], 5)
    assert path[0].tolist() == [0, 0] and path[-1].tolist() == [10, 30]
    steps = np.linalg.norm(np.diff(path, axis=0), axis=1)
    np.testing.assert_allclose(steps, 10.0)
    still = logic.resample([[5, 5], [5, 5], [5, 5]], 4)
    assert still.tolist() == [[5, 5]] * 4
    with pytest.raises(ValueError):
        logic.resample(np.zeros((0, 2)), 4)


def test_smoothing_and_extent_ignore_jitter_in_place():
    rng = np.random.default_rng(1)
    jitter = 100 + rng.normal(0, 3, (200, 2))
    assert logic.path_length(jitter) > 500          # a standing object's path grows ...
    assert logic.extent(logic.smooth(jitter, 7)) < 20  # ... its extent does not


def test_directed_distance_respects_direction_and_tolerates_a_partial_track():
    route = logic.resample([[0, 0], [300, 0]], 24)
    reverse = route[::-1]
    late = logic.resample([[150, 2], [300, 2]], 24)   # detected late: second half only
    assert logic.directed_distance(route, route, 200) == pytest.approx(0.0)
    assert logic.directed_distance(late, route, 200) == pytest.approx(2.0)   # lies along it
    assert logic.directed_distance(route, late, 200) > 100                   # not the other way
    assert logic.directed_distance(reverse, route, 200) == pytest.approx(200.0)
    # the quantile: following a route for half its length, then leaving it, is far from it
    leaves = logic.resample([[0, 0], [150, 0], [150, 150]], 24)
    assert logic.directed_distance(leaves, route, 200) > 100


# --------------------------------------------------------------------------- clustering


def test_two_crossing_straight_routes_are_two_routes():
    tracks = east(4) + [line((200, 20), (200 + k, 380), 60, track_id=10 + k, first=50 * k,
                             wobble=1.0, seed=10 + k) for k in range(4)]
    model = learn(tracks)
    assert len(model.routes) == 2
    members = sorted(sorted(r.members) for r in model.routes)
    assert members == [[0, 1, 2, 3], [10, 11, 12, 13]]
    assert all(r.count == 4 and r.share == pytest.approx(0.5) for r in model.routes)
    eastward = next(r for r in model.routes if 0 in r.members)
    assert eastward.path[-1, 0] > eastward.path[0, 0]     # medoid in the direction of travel
    assert eastward.speed == pytest.approx(np.median([360 / ((59 + 5 * k) / FPS)
                                                      for k in range(4)]), rel=0.05)


def test_a_route_and_its_reverse_are_two_routes():
    west = [line((380, 200), (20, 200), 60, track_id=20 + k, first=30 * k, wobble=1.0,
                 seed=20 + k) for k in range(3)]
    model = learn(east(3) + west)
    assert len(model.routes) == 2
    assert sorted(sorted(r.members) for r in model.routes) == [[0, 1, 2], [20, 21, 22]]
    assert all(not logic.judge(t, model).flags for t in east(3) + west)


def test_a_partial_track_joins_its_route():
    late = line((210, 200), (380, 200), 30, track_id=9, first=500, wobble=1.0, seed=9)
    model = learn(east(4) + [late])
    assert len(model.routes) == 1
    assert sorted(model.routes[0].members) == [0, 1, 2, 3, 9]
    verdict = logic.judge(late, model)
    assert verdict.fit.route == 0 and not verdict.flags


def test_more_routes_than_expected_are_all_found():
    starts = [((20, 40), (380, 40)), ((380, 120), (20, 120)), ((40, 380), (40, 20)),
              ((120, 20), (120, 380)), ((20, 380), (380, 220))]
    tracks = []
    for r, (a, b) in enumerate(starts):
        tracks += [line(a, b, 50 + 3 * k, track_id=10 * r + k, wobble=1.0, seed=10 * r + k)
                   for k in range(3)]
    model = learn(tracks)
    assert len(model.routes) == 5
    assert sorted(sorted(r.members) for r in model.routes) == [
        [10 * r + k for k in range(3)] for r in range(5)]


def test_a_single_track_gives_no_route_and_no_judgement():
    only = line((20, 200), (380, 200), 60)
    model = learn([only])
    assert model.routes == [] and model.singles == [[0]]
    verdict = logic.judge(only, model)
    assert verdict.fit.route is None and verdict.fit.score == float("inf")
    assert verdict.flags == []
    assert learn([]).routes == []


def test_a_group_smaller_than_min_objects_is_not_a_route():
    model = learn(east(3), logic.RouteSettings(**{**SETTINGS.__dict__, "min_objects": 4}))
    assert model.routes == [] and model.singles == [[0, 1, 2]]


def test_agglomerate_stops_at_the_threshold():
    distance = np.array([[0, 1, 9, 9], [1, 0, 9, 9], [9, 9, 0, 2], [9, 9, 2, 0]], float)
    assert logic.agglomerate(distance, 3).tolist() == [0, 0, 1, 1]
    assert logic.agglomerate(distance, 0.5).tolist() == [0, 1, 2, 3]
    assert logic.agglomerate(distance, 10).tolist() == [0, 0, 0, 0]


def test_a_stretch_two_routes_share_belongs_to_neither():
    # a trunk that splits into two branches; stubs on the trunk fit both
    left = [polyline_track([(20, 200), (200, 200), (380, 40)], 30, track_id=k, first=80 * k,
                           seed=k) for k in range(3)]
    right = [polyline_track([(20, 200), (200, 200), (380, 360)], 30, track_id=10 + k,
                            first=80 * k + 40, seed=10 + k) for k in range(3)]
    stubs = [line((30, 200), (190, 200), 30, track_id=20 + k, first=500 + 40 * k, wobble=0.5,
                  seed=20 + k) for k in range(2)]
    model = learn(left + right + stubs)
    assert len(model.routes) == 2
    assert model.shared == [[20, 21]]
    # a live object on the trunk is undecided; once it takes a branch, it is assigned
    branch = next(i for i, r in enumerate(model.routes) if 0 in r.members)
    car = polyline_track([(20, 200), (200, 200), (380, 40)], 30, track_id=99, seed=99)
    assert logic.live_route(car.until(20), model.routes, SETTINGS) is None
    assert logic.live_route(car, model.routes, SETTINGS) == branch
    delay = logic.assignment_delay(car, model.routes, SETTINGS, branch, FPS)
    assert delay is not None and 0.4 < delay[0] < 0.8


# --------------------------------------------------------------------------- flags


def test_a_wanderer_is_off_route():
    wanderer = polyline_track([(20, 380), (120, 300), (60, 220), (200, 150), (150, 60)], 15,
                              track_id=50, first=900)
    model = learn(east(4))
    verdict = logic.judge(wanderer, model)
    assert [f.reason for f in verdict.flags] == [logic.OFF_ROUTE]
    assert verdict.fit.score > SETTINGS.unusual and verdict.fit.route is None
    assert wanderer.first_frame <= verdict.flags[0].frame <= wanderer.last_frame


def test_following_a_route_backwards_is_wrong_way():
    backwards = line((370, 201), (30, 199), 60, track_id=60, first=900, wobble=1.0, seed=60)
    verdict = logic.judge(backwards, learn(east(4)))
    assert [f.reason for f in verdict.flags] == [logic.WRONG_WAY]
    assert verdict.flags[0].route == 0
    # dated when the path so far first showed it, not at its end
    assert verdict.flags[0].frame < backwards.last_frame


def test_a_stop_where_traffic_flows_is_flagged_but_not_where_everyone_waits():
    def stopper(track_id: int, x_stop: float, seconds: float, first: int, seed: int):
        a = line((20, 200), (x_stop, 200), 30, wobble=0.3, seed=seed).points
        still = np.full((int(seconds * FPS), 2), (x_stop, 200.0))
        b = line((x_stop, 200), (380, 200), 30, wobble=0.3, seed=seed + 1).points
        points = np.concatenate([a, still, b])
        return logic.Track(track_id, np.arange(first, first + len(points)), points)

    model = learn(east(4))
    lone = stopper(70, 200, 5.0, 900, 70)
    verdict = logic.judge(lone, model)
    assert [f.reason for f in verdict.flags] == [logic.STOPPED]
    # 5 s standing still; the smoothed speed ramps down and up, so a little less is measured
    assert 4.0 <= float(verdict.flags[0].detail.split()[0]) <= 5.2
    # dated when the stop had lasted stop_seconds, not at its end
    stop_start = lone.first_frame + 30
    assert stop_start + 75 <= verdict.flags[0].frame <= stop_start + 75 + 15
    short = stopper(71, 200, 1.0, 900, 71)                    # shorter than stop_seconds
    assert logic.judge(short, model).flags == []

    # everyone waits at x = 300 (a give-way line): a stop there is normal
    waiting = [stopper(80 + k, 300, 4.0 + k, 200 * k, 80 + k) for k in range(4)]
    model = learn(waiting)
    assert len(model.routes) == 1 and model.routes[0].stop_fraction.max() == 1.0
    assert logic.judge(stopper(90, 300, 6.0, 2000, 90), model).flags == []
    assert [f.reason for f in logic.judge(stopper(91, 100, 6.0, 2000, 91), model).flags] == \
        [logic.STOPPED]


def test_find_stops_reports_the_interval():
    points = np.concatenate([np.c_[np.linspace(0, 100, 25), np.zeros(25)],
                             np.tile([100.0, 0.0], (100, 1)),
                             np.c_[np.linspace(100, 200, 25), np.zeros(25)]])
    stops = logic.find_stops(np.arange(150), points, FPS, 8.0, 3.0, window=1)
    assert len(stops) == 1
    first, last, position = stops[0]
    assert 22 <= first <= 32 and 115 <= last <= 128
    np.testing.assert_allclose(position, [100, 0], atol=2)


# --------------------------------------------------------------------------- linking


def test_a_track_broken_mid_route_is_linked_and_one_leaving_at_the_border_is_not():
    whole = line((20, 200), (380, 200), 90)
    a = logic.Track(1, whole.frames[:40], whole.points[:40])
    b = logic.Track(2, whole.frames[50:], whole.points[50:])     # 10 frames hidden
    settings = logic.LinkSettings(max_gap=30, max_distance=150, velocity_frames=20,
                                  min_frames=8, tolerance=5)
    joined = logic.link_tracks([a, b], settings)
    assert len(joined) == 1 and joined[0].tracker_ids == [1, 2]
    assert len(joined[0].frames) == 80

    left_view = logic.Track(1, a.frames, a.points, end_border=True)
    assert len(logic.link_tracks([left_view, b], settings)) == 2
    oncoming = logic.Track(3, b.frames, b.points[::-1])          # moves the other way
    assert len(logic.link_tracks([a, oncoming], settings)) == 2
    too_far = logic.Track(4, b.frames, b.points + [0, 120])
    assert len(logic.link_tracks([a, too_far], settings)) == 2


def test_live_linker_continues_a_lost_object():
    whole = line((20, 200), (380, 200), 90)
    linker = logic.LiveLinker(logic.LinkSettings(max_gap=30, max_distance=150,
                                                 velocity_frames=20, min_frames=8, tolerance=5))
    seen = []
    for frame in range(90):
        if 40 <= frame < 50:
            seen.append(linker.update(frame, [], [], np.zeros((0, 2)), []))
            continue
        tracker_id = 1 if frame < 40 else 2
        seen.append(linker.update(frame, [tracker_id], [0], whole.points[frame][None], [False]))
    assert seen[0] == [1] and seen[-1] == [1]
    assert linker.chains == {1: [1, 2]}
    assert len(linker.track_of(1).frames) == 80


# --------------------------------------------------------------------------- saving


def test_routes_survive_saving_and_loading_and_scale_to_another_resolution(tmp_path: Path):
    model = learn(east(4) + [line((200, 20), (200, 380), 60, track_id=10 + k, first=50 * k,
                                  wobble=1.0, seed=10 + k) for k in range(3)])
    path = tmp_path / "routes.json"
    path.write_text(json.dumps(logic.model_to_dict(model)), encoding="utf-8")
    data = json.loads(path.read_text(encoding="utf-8"))
    loaded = logic.model_from_dict(data)
    assert [r.name for r in loaded.routes] == ["A", "B"]
    for a, b in zip(model.routes, loaded.routes, strict=True):
        np.testing.assert_allclose(a.path, b.path, atol=0.01)
        assert (a.count, a.spread) == (b.count, pytest.approx(b.spread, abs=1e-3))
    backwards = line((370, 200), (30, 200), 60, track_id=60)
    assert [f.reason for f in logic.judge(backwards, loaded).flags] == [logic.WRONG_WAY]

    double = logic.model_from_dict(data, 800, 800)
    np.testing.assert_allclose(double.routes[0].path, model.routes[0].path * 2, atol=0.05)
    assert double.settings.threshold == pytest.approx(2 * SETTINGS.threshold)
    big = logic.Track(61, backwards.frames, backwards.points * 2)
    assert [f.reason for f in logic.judge(big, double).flags] == [logic.WRONG_WAY]

    with pytest.raises(ValueError, match="different shape"):
        logic.model_from_dict(data, 800, 400)
    with pytest.raises(ValueError, match="not a routes file"):
        logic.model_from_dict({"routes": []})


def test_route_names_continue_after_z():
    assert logic.route_names(28)[:3] == ["A", "B", "C"]
    assert logic.route_names(28)[25:] == ["Z", "AA", "AB"]


# --------------------------------------------------------------------------- the pipeline

WIDTH, HEIGHT, FRAMES = 320, 240, 150
COLOURS = {"red": (0, 0, 255), "green": (0, 255, 0), "blue": (255, 0, 0), "white": (255, 255, 255)}


@register_backend("fake-paths")
class SquareSegmenter(Segmenter):
    """Finds the coloured squares by thresholding; returns real masks."""

    def __init__(self, config: ModelConfig) -> None:
        self.device = "cpu"

    @property
    def class_names(self) -> dict[int, str]:
        return {2: "car"}

    def predict(self, frame: np.ndarray) -> sv.Detections:
        boxes, masks = [], []
        for b, g, r in COLOURS.values():
            mask = np.ones(frame.shape[:2], dtype=bool)
            for value, channel in zip((b, g, r), range(3), strict=True):
                mask &= frame[..., channel] > 150 if value else frame[..., channel] < 100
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


def square_positions(index: int, *, backwards_last: bool) -> dict[str, tuple[int, int]]:
    """Red, green and blue drive left to right one after the other along y = 120; white
    drives right to left (wrong way) at the end, or left to right too."""
    positions = {}
    for k, colour in enumerate(("red", "green", "blue")):
        x = 30 + 7 * (index - 35 * k)
        if 0 <= index - 35 * k and x <= 290:
            positions[colour] = (x, 120 + 3 * k)
    x = 30 + 7 * (index - 105)
    if 0 <= index - 105 and x <= 290:
        positions["white"] = (320 - x if backwards_last else x, 121)
    return positions


def write_video(path: Path, *, backwards_last: bool) -> None:
    with VideoWriter(path, fps=FPS) as writer:
        for index in range(FRAMES):
            frame = np.full((HEIGHT, WIDTH, 3), 60, np.uint8)
            for colour, (x, y) in square_positions(index, backwards_last=backwards_last).items():
                cv2.rectangle(frame, (x - 10, y - 10), (x + 10, y + 10), COLOURS[colour], -1)
            writer.write(frame)


def e2e_config(tmp_path: Path, source: Path, name: str):
    return pipeline.PathPatternsConfig(
        source=source, output_dir=tmp_path / name, model=ModelConfig(backend="fake-paths"))


def test_pipeline_learns_routes_in_two_passes_and_writes_all_outputs(tmp_path: Path):
    source = tmp_path / "road.mp4"
    write_video(source, backwards_last=True)
    config = e2e_config(tmp_path, source, "learn")
    project = pipeline.PathPatternsPipeline(config)
    with pytest.raises(RuntimeError, match="detect"):
        run_pipeline(project, source, config.output_dir)
    project.detect(source)
    result = run_pipeline(project, source, config.output_dir)

    assert result.frames == FRAMES
    assert [row["route"] for row in result.table] == ["A"]
    assert result.table[0]["objects"] == 3 and result.table[0]["share_pct"] == 75.0
    summary = json.loads(result.summary_path.read_text(encoding="utf-8"))
    assert summary["mode"] == "learn" and summary["usable_trajectories"] == 4
    assert summary["unusual"]["total"] == 1 and summary["unusual"]["wrong_way"] == 1
    assert summary["unusual"]["trajectories"][0]["flags"][0]["route"] == "A"
    assert "not dangerous" in summary["unusual"]["meaning"]
    assert summary["assignment_stability"]["objects"] == 3

    annotated = video_info(result.video_path)
    assert (annotated.width, annotated.height, annotated.total_frames) == (WIDTH, HEIGHT, FRAMES)
    assert set(result.extras) == {"routes_png", "trajectories", "routes"}
    assert cv2.imread(str(result.extras["routes_png"])).shape == (HEIGHT, WIDTH, 3)
    with result.extras["trajectories"].open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert [r["status"] for r in rows] == ["on_route", "on_route", "on_route", "unusual"]
    assert rows[3]["flags"] == "wrong_way" and rows[0]["route"] == "A"
    assert tuple(rows[0]) == pipeline.TRAJECTORY_COLUMNS


def test_saved_routes_score_a_later_video_in_one_live_pass(tmp_path: Path):
    learning = tmp_path / "normal.mp4"
    write_video(learning, backwards_last=False)
    config = e2e_config(tmp_path, learning, "learn")
    project = pipeline.PathPatternsPipeline(config)
    project.detect(learning)
    run_pipeline(project, learning, config.output_dir)
    routes = json.loads((config.output_dir / "normal_routes.json").read_text(encoding="utf-8"))
    assert len(routes["routes"]) == 1 and routes["routes"][0]["count"] == 4

    later = tmp_path / "later.mp4"
    write_video(later, backwards_last=True)
    scorer = pipeline.PathPatternsPipeline(e2e_config(tmp_path, later, "score"), routes=routes)
    result = run_pipeline(scorer, later, tmp_path / "score")   # no detect(): one pass
    assert result.summary["mode"] == "score"
    assert result.summary["unusual"]["wrong_way"] == 1
    assert result.table[0]["objects"] == 3
    assert "routes" not in result.extras
    with pytest.raises(RuntimeError):
        scorer.detect(later)


def test_live_score_judges_when_the_frame_index_jumps(tmp_path: Path):
    """A live source skips frames, so the index may never be a multiple of 5: paths are
    judged by index difference (every 5 frames of video), not on ``index % 5 == 0``."""
    learning = tmp_path / "normal.mp4"
    write_video(learning, backwards_last=False)
    config = e2e_config(tmp_path, learning, "learn")
    project = pipeline.PathPatternsPipeline(config)
    project.detect(learning)
    run_pipeline(project, learning, config.output_dir)
    routes = json.loads((config.output_dir / "normal_routes.json").read_text(encoding="utf-8"))

    scorer = pipeline.PathPatternsPipeline(e2e_config(tmp_path, learning, "live"),
                                           routes=routes)
    scorer.start(VideoInfo(WIDTH, HEIGHT, FPS, None, realtime=True))
    for step in range(FRAMES):  # frame ``step`` of the video arrives as index 5 * step + 1
        frame = np.full((HEIGHT, WIDTH, 3), 60, np.uint8)
        for colour, (x, y) in square_positions(step, backwards_last=True).items():
            cv2.rectangle(frame, (x - 10, y - 10), (x + 10, y + 10), COLOURS[colour], -1)
        scorer.process(frame, 5 * step + 1)
    raised = [reason for flags in scorer.live_flags.values() for reason in flags]
    assert raised == [logic.WRONG_WAY] and len(scorer.seen_flagged) == 1


def test_pipeline_without_any_route(tmp_path: Path):
    source = tmp_path / "empty.mp4"
    with VideoWriter(source, fps=FPS) as writer:
        for _ in range(10):
            writer.write(np.full((HEIGHT, WIDTH, 3), 60, np.uint8))
    config = e2e_config(tmp_path, source, "empty")
    project = pipeline.PathPatternsPipeline(config)
    project.detect(source)
    result = run_pipeline(project, source, config.output_dir)
    assert result.table == [] and result.summary["unusual"]["total"] == 0
    header = result.extras["trajectories"].read_text(encoding="utf-8").strip()
    assert header == ",".join(pipeline.TRAJECTORY_COLUMNS)
