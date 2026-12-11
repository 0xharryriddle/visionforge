"""Zone dwell time: membership, visits, grace period, minimum dwell, visitors - without a model.

The unit tests drive ``projects/zone-dwell-time/logic.py`` with synthetic tracks. The last
tests run the whole pipeline on a synthetic video with a colour-threshold "segmenter"
registered as ``fake-dwell``, so video reading, tracking, zones, drawing, encoding and the
JSON/CSV export are exercised without weights.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import supervision as sv
from conftest import load_project_module, make_detections

from core.config import ModelConfig, PolygonConfig
from core.models import Segmenter, register_backend
from core.runner import run_pipeline
from core.video import VideoWriter, video_info

logic = load_project_module("zone-dwell-time", "logic")
pipeline = load_project_module("zone-dwell-time", "pipeline")

PERSON = 0
SQUARE = np.array([[0, 0], [100, 0], [100, 100], [0, 100]])


def people(objects: dict[int, tuple[float, float]], box_size: float = 20.0) -> sv.Detections:
    """Tracked people: ``tracker_id -> (centre_x, centre_y)``."""
    return make_detections({tid: (x, y, PERSON) for tid, (x, y) in objects.items()}, box_size)


def feed(zone_dwell, frames: list[list[int]], start: int = 0) -> None:
    """``frames[i]`` is the list of track ids inside on frame ``start + i``."""
    for index, inside in enumerate(frames):
        zone_dwell.update(inside, start + index)


# --- membership --------------------------------------------------------------------------------


def test_membership_uses_the_feet_by_default():
    # Centre above the zone, feet (bottom-centre) inside it.
    standing_on_edge = people({1: (50, -5)}, box_size=20)  # box y from -15 to 5
    assert logic.Zone("floor", SQUARE).contains(standing_on_edge).tolist() == [True]
    assert logic.Zone("floor", SQUARE, anchor="center").contains(standing_on_edge).tolist() == [
        False
    ]


def test_membership_handles_empty_frames_and_many_people():
    zone = logic.Zone("floor", SQUARE)
    assert zone.contains(sv.Detections.empty()).tolist() == []
    inside = zone.contains(people({1: (50, 50), 2: (150, 50), 3: (10, 80)}))
    assert inside.tolist() == [True, False, True]


def test_unknown_anchor_is_rejected():
    with pytest.raises(ValueError, match="Unknown anchor"):
        logic.Zone("floor", SQUARE, anchor="feet")


# --- visits and dwell --------------------------------------------------------------------------


def test_dwell_is_frames_inside_over_fps():
    zone = logic.ZoneDwell("queue", fps=10)
    feed(zone, [[]] * 3 + [[7]] * 25 + [[]] * 5)
    [visit] = zone.visits()
    assert (visit.enter_frame, visit.last_frame, visit.frames) == (3, 27, 25)
    assert visit.record(10) == {
        "tracker_id": 7, "zone": "queue", "enter_frame": 3, "exit_frame": 27,
        "enter_time": 0.3, "exit_time": 2.8, "dwell_seconds": 2.5, "in_progress_at_end": False,
    }
    assert zone.stats()["avg_dwell_s"] == zone.stats()["max_dwell_s"] == 2.5


def test_short_dropout_within_grace_keeps_one_visit():
    zone = logic.ZoneDwell("queue", fps=10, grace_frames=2)
    feed(zone, [[1]] * 10 + [[]] * 2 + [[1]] * 10 + [[]] * 5)
    [visit] = zone.visits()
    assert visit.frames == 22  # the bridged gap counts as time in the zone
    assert zone.stats()["visits"] == 1


def test_absence_longer_than_grace_splits_the_visit():
    zone = logic.ZoneDwell("queue", fps=10, grace_frames=2)
    feed(zone, [[1]] * 10 + [[]] * 3 + [[1]] * 10 + [[]] * 5)
    assert [visit.frames for visit in zone.visits()] == [10, 10]
    stats = zone.stats()
    assert (stats["visitors"], stats["visits"]) == (1, 2)  # one person, two visits


def test_visits_shorter_than_min_dwell_are_pass_throughs():
    zone = logic.ZoneDwell("shelf", fps=10, min_dwell_frames=10)
    feed(zone, [[1]] * 4 + [[2]] * 12 + [[]] * 3)
    assert [visit.tracker_id for visit in zone.visits()] == [2]
    assert zone.short_visits == 1
    assert zone.stats()["visitors"] == 1


def test_open_visit_is_reported_once_long_enough_and_flagged_ongoing():
    zone = logic.ZoneDwell("shelf", fps=10, grace_frames=1, min_dwell_frames=5)
    feed(zone, [[3]] * 4)
    assert zone.visits() == []  # still too short to be a visit
    assert zone.current_dwell(3) == pytest.approx(0.4)  # but the timer runs
    feed(zone, [[3]] * 2, start=4)
    [visit] = zone.visits()
    assert visit.ongoing and visit.frames == 6
    assert visit.record(10)["in_progress_at_end"] is True
    assert zone.visits() == [visit]  # reading has no side effects
    feed(zone, [[]], start=6)  # inside the grace period: open, but no longer inside now
    assert zone.visits()[0].ongoing is False
    assert zone.current_dwell(99) is None


def test_unique_visitors_and_occupancy():
    zone = logic.ZoneDwell("queue", fps=10, grace_frames=0, min_dwell_frames=1)
    feed(zone, [[1, 2], [1, 2], [1, 2, 3], [1], [], [1], [1]])
    stats = zone.stats()
    assert (stats["visitors"], stats["visits"]) == (3, 4)  # track 1 left and came back
    assert stats["peak_occupancy"] == 3
    assert stats["mean_occupancy"] == pytest.approx(round(10 / 7, 2))
    assert zone.occupancy == 1


def test_frame_index_must_increase():
    zone = logic.ZoneDwell("queue", fps=10)
    zone.update([1], 5)
    with pytest.raises(ValueError, match="increase"):
        zone.update([1], 5)


def test_seconds_to_frames():
    assert logic.seconds_to_frames(1.0, 25) == 25
    assert logic.seconds_to_frames(0.5, 30) == 15
    assert logic.seconds_to_frames(0, 30) == 0


# --- all zones together ------------------------------------------------------------------------


def test_analytics_follows_people_between_zones():
    left = np.array([[0, 0], [100, 0], [100, 100], [0, 100]])
    right = np.array([[200, 0], [300, 0], [300, 100], [200, 100]])
    analytics = logic.DwellAnalytics([("left", left), ("right", right)], fps=10,
                                     grace_seconds=0.2, min_dwell_seconds=0.5)
    # Stands left for 10 frames, crosses the gap in 5 (x = 120 ... 200), stands right for 10.
    path = [50] * 10 + [100 + 20 * step for step in range(1, 6)] + [250] * 10
    for frame, x in enumerate(path):
        analytics.update(people({1: (x, 40)}), frame)

    rows = {row["zone"]: row for row in analytics.table()}
    assert list(rows) == ["left", "right"]
    assert (rows["left"]["visitors"], rows["left"]["max_dwell_s"]) == (1, 1.0)
    assert (rows["right"]["visitors"], rows["right"]["max_dwell_s"]) == (1, 1.1)

    summary = analytics.summary()
    json.dumps(summary)  # JSON-serialisable
    assert [(v["zone"], v["enter_frame"], v["exit_frame"]) for v in summary["visits"]] == [
        ("left", 0, 9), ("right", 14, 24)]
    assert summary["visits"][-1]["in_progress_at_end"] is True
    assert summary["settings"]["anchor"] == "bottom_center"


def test_analytics_counts_pass_throughs_separately():
    zone = np.array([[0, 0], [100, 0], [100, 100], [0, 100]])
    analytics = logic.DwellAnalytics([("door", zone)], fps=10, grace_seconds=0,
                                     min_dwell_seconds=0.5)
    for frame in range(12):
        objects = {1: (50, 40)}
        if frame < 3:
            objects[2] = (90, 40)
        analytics.update(people(objects), frame)
    door = analytics.summary()["zones"]["door"]
    assert (door["visitors"], door["short_visits_ignored"]) == (1, 1)


def test_analytics_rejects_bad_zone_sets_and_untracked_detections():
    with pytest.raises(ValueError, match="unique"):
        logic.DwellAnalytics([("a", SQUARE), ("a", SQUARE)], fps=10)
    with pytest.raises(ValueError, match="at least one"):
        logic.DwellAnalytics([], fps=10)
    analytics = logic.DwellAnalytics([("a", SQUARE)], fps=10)
    untracked = people({1: (50, 50)})
    untracked.tracker_id = None
    with pytest.raises(ValueError, match="tracker_id"):
        analytics.update(untracked, 0)


# --- zones as text (CLI --zones and the app) ---------------------------------------------------


def test_parse_zones_accepts_yaml_and_json_and_round_trips():
    yaml_text = "- name: queue\n  points: [[0.1, 0.2], [0.5, 0.2], [0.5, 0.9]]\n"
    json_text = '{"zones": [{"name": "queue", "points": [[0.1, 0.2], [0.5, 0.2], [0.5, 0.9]]}]}'
    from_yaml = pipeline.parse_zones(yaml_text)
    assert from_yaml == pipeline.parse_zones(json_text)
    assert from_yaml[0].points == [(0.1, 0.2), (0.5, 0.2), (0.5, 0.9)]
    assert pipeline.parse_zones(pipeline.zones_to_yaml(from_yaml)) == from_yaml


def test_zones_to_yaml_round_trips_any_name_and_exact_points():
    zones = [PolygonConfig(name=name, points=[(0.123456789, 0.1), (0.5, 0.1), (0.5, 0.987654321)])
             for name in ("aisle #3", "checkout: express", "1", "Kasse S\u00fcd", 'say "hi"')]
    zones.append(PolygonConfig(name="px", points=[(10.25, 20), (300, 20), (300, 400)],
                               units="pixel"))
    assert pipeline.parse_zones(pipeline.zones_to_yaml(zones)) == zones


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("", "non-empty list"),
        ("- name: [unclosed", "not valid YAML"),
        ("name: queue", "non-empty list"),
        ("- name: a\n  points: [[0, 0], [1, 0]]", "at least 3"),
        ("- name: a\n  points: [[0, 0], [2, 0], [1, 1]]", "within"),
        ("- {name: a, points: [[0, 0], [1, 0], [1, 1]]}\n"
         "- {name: a, points: [[0, 0], [1, 0], [1, 1]]}", "unique"),
    ],
)
def test_parse_zones_rejects_bad_input(text, message):
    with pytest.raises(ValueError, match=message):
        pipeline.parse_zones(text)


# --- end to end with a fake model --------------------------------------------------------------

WIDTH, HEIGHT, FRAMES, FPS = 320, 240, 60, 25
RED = (0, 0, 255)


@register_backend("fake-dwell")
class RedPersonSegmenter(Segmenter):
    """Finds red rectangles ("people") by thresholding; returns real masks."""

    def __init__(self, config: ModelConfig) -> None:
        self.device = "cpu"

    @property
    def class_names(self) -> dict[int, str]:
        return {PERSON: "person"}

    def predict(self, frame: np.ndarray) -> sv.Detections:
        blue, green, red = (frame[..., i].astype(int) for i in range(3))
        mask = (red > 150) & (green < 100) & (blue < 100)
        count, labels = cv2.connectedComponents(mask.astype(np.uint8))
        boxes, masks = [], []
        for label in range(1, count):
            component = labels == label
            if component.sum() < 50:
                continue
            ys, xs = np.nonzero(component)
            boxes.append([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1])
            masks.append(component)
        if not boxes:
            return sv.Detections.empty()
        return sv.Detections(
            xyxy=np.array(boxes, dtype=np.float32),
            mask=np.array(masks),
            confidence=np.full(len(boxes), 0.9, dtype=np.float32),
            class_id=np.full(len(boxes), PERSON),
        )


def person_x(index: int) -> int:
    """Centre x of the walker: stands left (frames 0-19), walks right, stands right (40-59)."""
    return 80 + 8 * min(max(index - 19, 0), 20)


def write_synthetic_video(path: Path) -> None:
    with VideoWriter(path, fps=FPS, crf=18) as writer:
        for index in range(FRAMES):
            frame = np.full((HEIGHT, WIDTH, 3), 30, dtype=np.uint8)
            x = person_x(index)
            cv2.rectangle(frame, (x - 20, 140), (x + 20, 200), RED, -1)  # feet at y = 200
            writer.write(frame)


def make_config(tmp_path: Path, source: Path):
    return pipeline.ZoneDwellConfig(
        source=source,
        output_dir=tmp_path / "out",
        model=ModelConfig(backend="fake-dwell"),
        zones=[
            {"name": "left", "points": [[0.0, 0.5], [0.4, 0.5], [0.4, 1.0], [0.0, 1.0]]},
            {"name": "right", "points": [[0.6, 0.5], [1.0, 0.5], [1.0, 1.0], [0.6, 1.0]]},
        ],
        dwell={"grace_seconds": 0.2, "min_dwell_seconds": 0.5},
        annotation={"color_by": "class"},
    )


def test_pipeline_measures_dwell_and_writes_all_outputs(tmp_path: Path):
    source = tmp_path / "synthetic.mp4"
    write_synthetic_video(source)
    config = make_config(tmp_path, source)
    result = run_pipeline(pipeline.ZoneDwellPipeline(config), source, config.output_dir)

    assert result.frames == FRAMES
    rows = {row["zone"]: row for row in result.table}
    assert list(rows) == ["left", "right"]
    assert rows["left"]["visitors"] == rows["right"]["visitors"] == 1
    assert rows["left"]["visits"] == rows["right"]["visits"] == 1

    # Feet inside "left" (x <= 128 px) until x = 128 at frame 25; inside "right"
    # (x >= 191 px) from x = 192 at frame 33. The tracker confirms a track on its 2nd frame.
    summary = json.loads(result.summary_path.read_text(encoding="utf-8"))
    left, right = summary["visits"]
    assert left["zone"] == "left" and right["zone"] == "right"
    assert left["tracker_id"] == right["tracker_id"]
    assert left["enter_frame"] <= 1 and abs(left["exit_frame"] - 25) <= 1
    assert abs(right["enter_frame"] - 33) <= 1 and right["exit_frame"] == FRAMES - 1
    assert right["in_progress_at_end"] is True
    assert right["dwell_seconds"] == pytest.approx((FRAMES - right["enter_frame"]) / FPS)
    assert summary["zones"]["left"]["peak_occupancy"] == 1
    assert summary["model"]["backend"] == "fake-dwell"

    annotated = video_info(result.video_path)
    assert (annotated.width, annotated.height, annotated.total_frames) == (WIDTH, HEIGHT, FRAMES)

    with result.table_path.open(encoding="utf-8", newline="") as handle:
        csv_rows = list(csv.DictReader(handle))
    assert [row["zone"] for row in csv_rows] == ["left", "right"]
    assert csv_rows[0]["visitors"] == "1"


def test_pipeline_draws_on_frames_without_people(tmp_path: Path):
    source = tmp_path / "synthetic.mp4"
    write_synthetic_video(source)
    config = make_config(tmp_path, source)
    project = pipeline.ZoneDwellPipeline(config)
    project.start(video_info(source))
    empty = np.full((HEIGHT, WIDTH, 3), 30, dtype=np.uint8)
    scene = project.process(empty, 0)
    assert scene.shape == empty.shape
    assert not np.array_equal(scene, empty)  # zones and panel are drawn
    assert [row["visits"] for row in project.table()] == [0, 0]
