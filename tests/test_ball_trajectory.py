"""Ball trajectory: the path and flight logic and the camera motion without a model, then an
end-to-end run with a fake model on a small synthetic rally."""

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

logic = load_project_module("ball-trajectory")
motion = load_project_module("ball-trajectory", "motion")


def cand(frame: int, x: float, y: float, conf: float = 0.5, inside: bool = False):
    """A candidate whose image and reference positions are the same (no camera motion)."""
    return logic.Candidate(frame, x, y, x, y, conf, 10.0, inside)


def parabola(t0: int, t1: int, start: tuple[float, float], end: tuple[float, float],
             height: float) -> dict[int, tuple[float, float]]:
    """A ball from ``start`` to ``end`` in frames t0..t1, rising ``height`` px above the
    straight line between them halfway."""
    points = {}
    for t in range(t0, t1 + 1):
        u = (t - t0) / (t1 - t0)
        x = start[0] + (end[0] - start[0]) * u
        y = start[1] + (end[1] - start[1]) * u - 4 * height * u * (1 - u)
        points[t] = (x, y)
    return points


# -- rejecting candidates -------------------------------------------------------------------


def test_foot_zone_is_the_bottom_of_a_person_box():
    boxes = np.array([[100, 100, 140, 200]])
    assert logic.in_foot_zone(120, 190, boxes, 0.3)       # a shoe
    assert logic.in_foot_zone(120, 202, boxes, 0.3)       # just below the box
    assert not logic.in_foot_zone(120, 150, boxes, 0.3)   # at the hands: may be the ball
    assert not logic.in_foot_zone(160, 190, boxes, 0.3)   # beside the player
    assert not logic.in_foot_zone(120, 190, boxes, 0.0)   # switched off
    assert not logic.in_foot_zone(120, 190, np.empty((0, 4)), 0.3)


def test_a_spot_that_keeps_coming_back_is_static_a_moving_ball_is_not():
    disc = [cand(f, 500 + (f % 2), 40) for f in range(0, 30, 2)]       # 15 frames, one spot
    ball = [cand(f, 100 + 8 * f, 300 - 2 * f) for f in range(30)]
    static = logic.static_candidates(disc + ball, radius=6, min_frames=12)
    assert static[:len(disc)].all()
    assert not static[len(disc):].any()
    # Seen on fewer frames than min_frames: kept.
    assert not logic.static_candidates(disc[:5], radius=6, min_frames=12).any()
    assert logic.static_candidates([], radius=6, min_frames=12).shape == (0,)


# -- linking --------------------------------------------------------------------------------


def test_linker_follows_a_parabola_past_distractors():
    rng = np.random.default_rng(1)
    path = parabola(0, 40, (100, 400), (500, 400), 250)
    frames = []
    for t, (x, y) in path.items():
        here = [cand(t, x, y, 0.4)]
        # A head bobbing near the path and random flickers elsewhere.
        here.append(cand(t, 300 + 3 * np.sin(t), 380 + 2 * np.cos(t), 0.6))
        if t % 3 == 0:
            here.append(cand(t, *rng.uniform(0, 600, 2), 0.3))
        frames.append(here)
    tracklets = logic.link_tracklets(frames, max_gap=6, gate_px=20, gate_speed=0.6,
                                     start_gate=45)
    longest = max(tracklets, key=len)
    assert len(longest) >= 38
    assert all(abs(c.x - path[c.frame][0]) < 1e-6 for c in longest)


def test_linker_bridges_short_gaps_and_repeated_frames():
    path = parabola(0, 30, (100, 300), (400, 300), 150)
    frames = []
    for t, (x, y) in path.items():
        if 10 <= t < 14:      # missed for 4 frames
            continue
        if t % 3 == 2 and t > 5:  # a repeated frame (once the ball is followed): no move
            x, y = path[t - 1]
        frames.append([cand(t, x, y)])
    tracklets = logic.link_tracklets(frames, max_gap=6, gate_px=20, gate_speed=0.6,
                                     start_gate=45)
    assert len(tracklets) == 1 and len(tracklets[0]) == len(frames)


def test_choose_ball_drops_flickers_still_things_and_heads():
    flight = [cand(f, 100 + 10 * f, 200) for f in range(10)]
    short = [cand(f, 50, 50 + 9 * f) for f in range(3)]
    still = [cand(f, 300 + 0.5 * f, 300) for f in range(10)]
    head = [cand(f, 600 + 8 * f, 100, 0.9, inside=True) for f in range(10)]
    ball = logic.choose_ball([flight, short, still, head], min_points=6, min_extent=30,
                             max_inside=0.5)
    assert sorted(ball) == list(range(10))
    assert {p.tracklet for p in ball.values()} == {0}
    assert all(p.detected for p in ball.values())


def test_choose_ball_prefers_the_stronger_tracklet_on_a_shared_frame():
    weak = [cand(f, 100 + 10 * f, 200, 0.2) for f in range(8)]
    strong = [cand(f, 100 + 10 * f, 400, 0.8) for f in range(4, 16)]
    ball = logic.choose_ball([weak, strong], min_points=6, min_extent=30)
    assert [ball[f].tracklet for f in (0, 3, 4, 7, 15)] == [0, 0, 1, 1, 1]


def test_split_runs_at_a_long_gap_and_at_a_cut():
    ball = {f: logic.BallPoint(f, f, 0, f, 0, True) for f in [*range(0, 10), *range(40, 50),
                                                      *range(52, 60)]}
    shot_of = {f: (0 if f < 55 else 1) for f in range(60)}
    runs = logic.split_runs(ball, range(60), shot_of, max_gap=10)
    assert [(r[0].frame, r[-1].frame) for r in runs] == [(0, 9), (40, 54), (55, 59)]


# -- flights --------------------------------------------------------------------------------


def two_flights() -> tuple[list[int], list[float], list[float]]:
    first = parabola(0, 30, (100, 400), (400, 380), 200)
    second = parabola(30, 55, (400, 380), (150, 420), 120)
    path = {**first, **second}
    t = sorted(path)
    return t, [path[f][0] for f in t], [path[f][1] for f in t]


def test_segment_flights_finds_the_contact_between_two_parabolas():
    t, x, y = two_flights()
    rng = np.random.default_rng(0)
    x = list(np.array(x) + rng.normal(0, 1.5, len(x)))
    y = list(np.array(y) + rng.normal(0, 1.5, len(y)))
    cuts = logic.segment_flights(t, x, y, penalty=1500, min_points=6)
    assert len(cuts) == 3 and cuts[0] == 0 and cuts[-1] == len(t) - 1
    assert abs(t[cuts[1]] - 30) <= 1


def test_one_parabola_is_one_flight_and_a_short_path_is_not_cut():
    path = parabola(0, 40, (100, 400), (500, 300), 250)
    t = sorted(path)
    cuts = logic.segment_flights(t, [path[f][0] for f in t], [path[f][1] for f in t],
                                 penalty=1500, min_points=6)
    assert cuts == [0, 40]
    assert logic.segment_flights([0, 1, 2], [0, 1, 2], [0, 1, 2], penalty=1, min_points=6) == [0, 2]


def test_fit_rms_is_zero_on_a_parabola():
    path = parabola(0, 20, (0, 0), (100, 0), 50)
    t = sorted(path)
    assert logic.fit_rms(t, [path[f][0] for f in t], [path[f][1] for f in t]) < 1e-6


def test_build_flights_labels_the_ends_and_fills_missing_frames():
    t, x, y = two_flights()
    # The ball is missed on frames 12-15; the video goes on to frame 80 (the ball is then lost).
    points = {f: logic.BallPoint(f, px, py, px, py, True) for f, px, py in zip(t, x, y, strict=True)
              if not 12 <= f <= 15}
    frames = list(range(81))
    shot_of = {f: 0 for f in frames}
    runs = logic.split_runs(points, frames, shot_of, max_gap=10)
    flights = logic.build_flights(runs, shot_of=shot_of, frames=frames, penalty=1500,
                                  min_points=6, max_gap=10)
    assert len(flights) == 2
    first, second = flights
    assert (first.start.kind, first.end.kind) == (logic.VIDEO_START, logic.CONTACT)
    assert (second.start.kind, second.end.kind) == (logic.CONTACT, logic.LOST)
    assert first.end.frame == second.start.frame
    assert abs(first.end.frame - 30) <= 1
    filled = [p for p in first.points if not p.detected]
    assert [p.frame for p in filled] == [12, 13, 14, 15]
    assert all(abs(p.x - x[t.index(p.frame)]) < 2 and abs(p.y - y[t.index(p.frame)]) < 2
               for p in filled)
    assert first.apex().ry == pytest.approx(min(y[:31]), abs=2)
    assert not first.complete


def test_build_flights_end_kinds_at_a_cut_and_at_the_video_end():
    frames = list(range(100))
    shot_of = {f: 0 if f < 50 else 1 for f in frames}
    a = parabola(20, 49, (100, 300), (300, 300), 100)   # runs into the cut
    b = parabola(70, 99, (100, 300), (300, 300), 100)   # appears, runs to the end
    points = {f: logic.BallPoint(f, px, py, px, py, True) for f, (px, py) in {**a, **b}.items()}
    runs = logic.split_runs(points, frames, shot_of, max_gap=10)
    flights = logic.build_flights(runs, shot_of=shot_of, frames=frames, penalty=1500,
                                  min_points=6, max_gap=10)
    assert [(f.start.kind, f.end.kind) for f in flights] == [
        (logic.APPEARS, logic.CUT), (logic.APPEARS, logic.VIDEO_END)]
    assert [f.shot for f in flights] == [0, 1]


def test_nearest_person_and_contacts():
    boxes = np.array([[100, 100, 140, 200], [300, 100, 340, 200]], dtype=float)
    assert logic.nearest_person(120, 150, boxes, [7, 9]) == (7, 0.0, 100.0)
    player, distance, _ = logic.nearest_person(310, 80, boxes, [7, 9])
    assert player == 9 and distance == pytest.approx(20.0)
    assert logic.nearest_person(0, 0, np.empty((0, 4)), [])[0] is None

    def flight(number, start, end):
        return logic.Flight(number, 0, logic.FlightEnd(start[0], start[1], *start[2]),
                            logic.FlightEnd(end[0], end[1], *end[2]))

    flights = [flight(1, (0, logic.VIDEO_START, (0, 0)), (10, logic.CONTACT, (320, 80))),
               flight(2, (10, logic.CONTACT, (320, 80)), (20, logic.CONTACT, (700, 50)))]
    people = {10: (boxes, [7, 9]), 20: (boxes, [7, 9])}
    logic.attach_players(flights, people, reach=0.35)
    assert flights[0].end.player == 9 and flights[0].end.distance_px == 20.0
    assert flights[1].end.player is None       # 360 px from the nearest box: nobody in reach
    assert flights[0].start.player is None     # not a contact


def test_a_contact_without_a_player_is_merged_back():
    def point(f):
        return logic.BallPoint(f, f, 0, f, 0, f % 2 == 0)

    def flight(number, start, end, start_player, end_player, start_kind=logic.CONTACT,
               end_kind=logic.CONTACT):
        return logic.Flight(number, 0,
                            logic.FlightEnd(start, start_kind, 0, 0, start_player),
                            logic.FlightEnd(end, end_kind, 0, 0, end_player),
                            [point(f) for f in range(start, end + 1)])

    flights = [flight(1, 0, 10, None, 4, start_kind=logic.APPEARS),
               flight(2, 10, 20, 4, None), flight(3, 20, 30, None, 5),
               flight(4, 30, 40, 5, None, end_kind=logic.LOST)]
    merged = logic.merge_unclaimed(flights)
    assert [(f.number, f.start.frame, f.end.frame) for f in merged] == [
        (1, 0, 10), (2, 10, 30), (3, 30, 40)]
    assert [p.frame for p in merged[1].points] == list(range(10, 31))
    assert merged[1].start.player == 4 and merged[1].end.player == 5


def test_time_scale_and_apex_height():
    assert logic.real_seconds(2.0, None) is None
    assert logic.real_seconds(2.0, 0.3) == pytest.approx(0.6)
    # 1 s in the air: up 0.5 s and down 0.5 s, h = g/8 = 1.23 m.
    assert logic.apex_height_m(1.0) == pytest.approx(9.81 / 8)
    assert logic.apex_height_m(2.0) == pytest.approx(4 * logic.apex_height_m(1.0))


# -- camera motion --------------------------------------------------------------------------


def texture(seed: int, size: tuple[int, int] = (360, 640)) -> np.ndarray:
    rng = np.random.default_rng(seed)
    small = rng.integers(0, 255, (size[0] // 8, size[1] // 8), dtype=np.uint8)
    grey = cv2.resize(small, size[::-1], interpolation=cv2.INTER_CUBIC)
    return cv2.cvtColor(cv2.GaussianBlur(grey, (3, 3), 0), cv2.COLOR_GRAY2BGR)


def test_people_mask_leaves_the_boxes_out():
    mask = motion.people_mask((100, 200), np.array([[100, 50, 200, 150]]), scale=0.5, grow=0.0)
    assert mask[50, 75] == 0 and mask[10, 10] == 255 and mask[50, 150] == 255


def test_camera_pan_is_removed_and_a_cut_starts_a_new_shot():
    big = texture(0, (420, 760))
    camera = motion.CameraMotion(width=640, min_inliers=30, cut_residual=12)
    steps = []
    for shift in range(0, 40, 4):          # the camera pans right: the scene moves left
        steps.append(camera.update(big[30:390, shift:shift + 640]))
    last = steps[-1]
    assert all(s.shot == 0 and not s.cut for s in steps)
    # A point of the scene seen in the last frame maps back onto where it was in the first.
    (rx, ry), = motion.apply_h(last.to_ref, [[300.0, 200.0]])
    assert rx == pytest.approx(300 + 36, abs=1.0) and ry == pytest.approx(200, abs=1.0)
    cut = camera.update(texture(1))
    assert cut.cut and cut.shot == 1 and np.allclose(cut.to_ref, np.eye(3))
    after = camera.update(texture(1))
    assert not after.cut and after.shot == 1


def test_apply_h_handles_no_points():
    assert motion.apply_h(np.eye(3), []).shape == (0, 2)


# -- end to end with a fake model -----------------------------------------------------------

WIDTH, HEIGHT, FPS = 640, 360, 30
P1 = (80, 160, 130, 300)        # player boxes, xyxy
P2 = (500, 160, 550, 300)
YELLOW = (0, 220, 255)          # BGR
BLUE = (200, 80, 30)
START = 40                      # the ball appears 40 frames in, and is lost 40 before the end
RALLY = {**parabola(START, START + 30, (105, 185), (525, 185), 100),
         **parabola(START + 30, START + 60, (525, 185), (105, 190), 80)}
FRAMES = START + 100


def write_rally(path: Path) -> None:
    background = texture(3, (HEIGHT, WIDTH))
    with VideoWriter(path, fps=FPS, crf=16) as writer:
        for index in range(FRAMES):
            frame = background.copy()
            for x1, y1, x2, y2 in (P1, P2):
                cv2.rectangle(frame, (x1, y1), (x2, y2), BLUE, -1)
            cv2.circle(frame, (600, 30), 5, YELLOW, -1)          # a yellow disc on the wall
            cv2.circle(frame, (95, 292), 5, YELLOW, -1)          # a yellow shoe
            if index in RALLY:
                x, y = RALLY[index]
                cv2.circle(frame, (round(x), round(y)), 6, YELLOW, -1)
            writer.write(frame)


@register_backend("fake-ball")
class ColourSegmenter(Segmenter):
    """Yellow blobs are "volleyball", blue blobs "person"."""

    def __init__(self, config: ModelConfig) -> None:
        self.device = "cpu"

    @property
    def class_names(self) -> dict[int, str]:
        return {0: "volleyball", 1: "person"}

    def predict(self, frame: np.ndarray) -> sv.Detections:
        b, g, r = (frame[..., k].astype(int) for k in range(3))
        boxes, classes = [], []
        for class_id, mask in ((0, (r > 180) & (g > 150) & (b < 110)),
                               (1, (b > 140) & (r < 90) & (g < 130))):
            count, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
            for label in range(1, count):
                x, y, w, h, area = stats[label]
                if area >= 20:
                    boxes.append([x, y, x + w, y + h])
                    classes.append(class_id)
        if not boxes:
            return sv.Detections.empty()
        return sv.Detections(xyxy=np.array(boxes, dtype=np.float32),
                             confidence=np.full(len(boxes), 0.9, dtype=np.float32),
                             class_id=np.array(classes, dtype=int))


def test_pipeline_finds_two_flights_and_the_contact(tmp_path: Path):
    project = load_project_module("ball-trajectory", "pipeline")
    source = tmp_path / "rally.mp4"
    write_rally(source)
    config = project.BallTrajectoryConfig(
        source=source, output_dir=tmp_path / "out", model=ModelConfig(backend="fake-ball"),
        time_scale=0.5, time_scale_note="test",
    )
    result = run_pipeline(project.BallTrajectoryPipeline(config), config.source,
                          config.output_dir)
    assert result.frames == FRAMES

    rows = result.table
    assert [row["flight"] for row in rows] == [1, 2]
    first, second = rows
    assert first["start"] == "appears" and second["end"] == "lost"
    assert first["end"] == second["start"] and first["end"].startswith("#")
    assert abs(first["start_s"] - START / FPS) < 0.05
    assert abs(first["video_s"] - 30 / FPS) < 0.1 and abs(second["video_s"] - 30 / FPS) < 0.1
    assert first["est_real_s"] == pytest.approx(first["video_s"] * 0.5, abs=0.01)
    assert abs(first["apex_x"] - 315) < 20 and abs(first["apex_y"] - 85) < 10

    summary = json.loads(result.summary_path.read_text(encoding="utf-8"))
    assert summary["shots"]["count"] == 1
    assert summary["contacts"] == 1 and summary["contacts_with_player"] == 1
    assert summary["flights_complete"] == 0
    assert summary["ball"]["dropped_static"] >= FRAMES - 5     # the disc on the wall
    assert summary["ball"]["dropped_feet"] >= FRAMES - 5       # the shoe
    assert summary["time_scale"]["value"] == 0.5
    assert summary["flights"][0]["end_player"] == summary["flights"][1]["start_player"]

    with result.extras["ball"].open(encoding="utf-8", newline="") as handle:
        ball = list(csv.DictReader(handle))
    assert len(ball) == FRAMES and "time_s" in ball[0]
    marked = [row for row in ball if row["status"] != "none"]
    assert {int(row["frame"]) for row in marked} == set(RALLY)
    assert all(abs(float(row["x"]) - RALLY[int(row["frame"])][0]) < 3 for row in marked)

    paths = cv2.imread(str(result.extras["paths"]))
    assert paths is not None and paths.shape[1] == WIDTH
    annotated = video_info(result.video_path)
    assert (annotated.width, annotated.height, annotated.total_frames) == (WIDTH, HEIGHT,
                                                                           FRAMES)


def test_without_time_scale_there_are_no_estimates(tmp_path: Path):
    project = load_project_module("ball-trajectory", "pipeline")
    source = tmp_path / "rally.mp4"
    write_rally(source)
    config = project.BallTrajectoryConfig(
        source=source, output_dir=tmp_path / "out", model=ModelConfig(backend="fake-ball"),
        render={"second_pass": False},
    )
    result = run_pipeline(project.BallTrajectoryPipeline(config), config.source,
                          config.output_dir)
    assert "est_real_s" not in result.table[0]
    summary = json.loads(result.summary_path.read_text(encoding="utf-8"))
    assert summary["time_scale"]["value"] is None
    assert all(f["est_real_s"] is None for f in summary["flights"])
    assert summary["render"].startswith("first pass")


def test_wrong_class_name_is_reported(tmp_path: Path):
    project = load_project_module("ball-trajectory", "pipeline")
    config = project.BallTrajectoryConfig(source=tmp_path / "x.mp4", output_dir=tmp_path,
                                          model=ModelConfig(backend="fake-ball"),
                                          ball={"class_name": "sports ball"})
    with pytest.raises(ValueError, match="sports ball"):
        project.BallTrajectoryPipeline(config)


def test_default_config_loads():
    project = load_project_module("ball-trajectory", "pipeline")
    config = load_config(PROJECTS_DIR / "ball-trajectory" / "config.yaml",
                         project.BallTrajectoryConfig)
    assert config.model.classes == ["volleyball", "person"]
    assert config.model.weights == "yoloe-26s-seg-pf.pt"
    assert config.time_scale == pytest.approx(0.3) and config.time_scale_note
    assert config.source.name == "sample.mp4" and config.source.parent.name == "ball-trajectory"
    assert config.output_dir.name == "ball-trajectory"
