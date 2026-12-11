"""near-miss without weights: conflict-area overlap, visits, roles, the PET pairing rule, the
ranking, the config and drawing-tool shapes, and an end-to-end run with a fake rotated-box
detector on a synthetic top-down video."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import cv2
import numpy as np
import pytest
import supervision as sv
import yaml
from conftest import PROJECTS_DIR, load_project_module

from core import geometry
from core.config import ModelConfig, load_config
from core.models import Segmenter, available_backends
from core.runner import run_pipeline
from core.video import VideoWriter

logic = load_project_module("near-miss", "logic")
project = load_project_module("near-miss", "pipeline")

CORNERS = logic.CORNERS
ENTERING, CIRCULATING, UNKNOWN = logic.ENTERING, logic.CIRCULATING, logic.UNKNOWN


def box(cx: float, cy: float, length: float = 30, width: float = 14,
        heading_deg: float = 0) -> np.ndarray:
    """Corners of a rotated box whose long side points ``heading_deg`` (counter-clockwise on
    screen)."""
    theta = math.radians(heading_deg)
    along = np.array([math.cos(theta), -math.sin(theta)])
    across = np.array([math.sin(theta), math.cos(theta)])
    centre = np.array([cx, cy])
    return np.array([centre + sa * along * length / 2 + sb * across * width / 2
                     for sa, sb in ((1, 1), (-1, 1), (-1, -1), (1, -1))])


# A square conflict area with its approach lane above it (pixels).
ZONE = np.array([[140, 100], [178, 100], [178, 140], [140, 140]], dtype=float)
APPROACH = np.array([[140, 0], [178, 0], [178, 95], [140, 95]], dtype=float)


def area(name: str = "north") -> logic.ConflictArea:
    return logic.ConflictArea(name, ZONE, APPROACH)


def analyser(**kwargs) -> logic.PetAnalyser:
    settings = {"min_frames": 2, "merge_frames": 2, "lookback_frames": 30,
                "min_history_frames": 3, "window_frames": 30}
    settings.update(kwargs)
    return logic.PetAnalyser([area()], fps=10.0, **settings)


def feed(pet: logic.PetAnalyser, tracks: dict[int, dict[int, np.ndarray]],
         frames: range) -> None:
    """``tracks``: id -> frame -> corners. Feeds every frame of ``frames``."""
    for frame in frames:
        ids = [t for t, boxes in tracks.items() if frame in boxes]
        corners = np.array([tracks[t][frame] for t in ids]).reshape(-1, 4, 2)
        pet.update(frame, ids, corners)


def circulating(start: int = 0, x0: float = 20, speed: float = 8, frames: int = 40,
                y: float = 120) -> dict[int, np.ndarray]:
    """Drives right along ``y`` through the zone (never in the approach)."""
    return {start + k: box(x0 + speed * k, y) for k in range(frames)}


def entering(start: int, y0: float = 22, speed: float = 6, frames: int = 30
             ) -> dict[int, np.ndarray]:
    """Drives down the approach (x = 160) into the zone."""
    return {start + k: box(160, y0 + speed * k, heading_deg=90) for k in range(frames)}


# --- rotated boxes and areas --------------------------------------------------------------


def test_polygon_area_and_rotated_iou():
    a = box(0, 0, 40, 20, 30)
    assert logic.polygon_area(a)[0] == pytest.approx(800)
    assert logic.rotated_iou(a, a) == pytest.approx(1.0)
    assert logic.rotated_iou(a, box(500, 500, 40, 20)) == 0.0


def test_drop_rotated_duplicates_keeps_the_most_confident():
    corners = np.array([box(50, 50), box(51, 50), box(150, 50)], dtype=np.float32)
    detections = sv.Detections(
        xyxy=np.hstack([corners.min(axis=1), corners.max(axis=1)]),
        confidence=np.array([0.5, 0.9, 0.8], dtype=np.float32),
        class_id=np.array([0, 1, 0]), data={CORNERS: corners})
    kept = logic.drop_rotated_duplicates(detections, 0.5)
    assert kept.confidence.tolist() == pytest.approx([0.9, 0.8])


def test_overlap_of_a_box_with_a_convex_zone_is_exact():
    zone = area()
    assert zone.convex
    assert zone.overlap(box(140, 120, 20, 10)) == pytest.approx(100)  # half of 20 x 10
    assert zone.overlap(box(100, 120, 20, 10)) == 0.0
    assert zone.in_approach((160, 50)) and not zone.in_approach((160, 120))


def test_overlap_with_a_concave_zone_counts_pixels():
    l_shape = np.array([[0, 0], [40, 0], [40, 20], [20, 20], [20, 40], [0, 40]], dtype=float)
    zone = logic.ConflictArea("L", l_shape, APPROACH)
    assert not zone.convex
    assert zone.overlap(box(10, 10, 10, 10)) == pytest.approx(121, abs=25)  # inside
    assert zone.overlap(box(32, 32, 10, 10)) == 0.0  # in the notch
    assert zone.overlap(box(30, 10, 10, 10)) > 80


def test_areas_need_unique_names_and_three_points():
    with pytest.raises(ValueError, match="unique"):
        logic.PetAnalyser([area("a"), area("a")], fps=10)
    with pytest.raises(ValueError, match="3 points"):
        logic.ConflictArea("x", ZONE[:2], APPROACH)


# --- visits and roles ---------------------------------------------------------------------


def test_circulating_then_entering_gives_one_interaction_with_its_pet():
    pet = analyser()
    feed(pet, {1: circulating(), 2: entering(16)}, range(50))
    pet.close()
    visits = {v.track_id: v for v in pet.visits}
    assert (visits[1].role, visits[1].decided_by) == (CIRCULATING, "history")
    assert (visits[2].role, visits[2].decided_by) == (ENTERING, "approach")
    # Circulating car: x = 20 + 8k with half-length 15 -> in the zone at frames 14..21.
    assert (visits[1].first_frame, visits[1].last_frame) == (14, 21)
    # Entering car: y = 22 + 6(k - 16), half-length 15 -> first in the zone at frame 27.
    assert visits[2].first_frame == 27
    [interaction] = pet.interactions()
    assert (interaction.first.track_id, interaction.second.track_id) == (1, 2)
    assert interaction.pet_frames == 6 and interaction.pet_s == pytest.approx(0.6)
    assert interaction.settled


def test_entering_then_circulating_also_counts():
    pet = analyser()
    feed(pet, {2: entering(0), 1: circulating(start=0, x0=-140)}, range(60))
    pet.close()
    [interaction] = pet.interactions()
    assert interaction.first.role == ENTERING and interaction.second.role == CIRCULATING
    assert interaction.pet_frames == interaction.second.first_frame - interaction.first.last_frame


def test_two_vehicles_of_the_same_stream_are_no_interaction():
    pet = analyser()
    feed(pet, {1: circulating(), 2: circulating(start=6)}, range(60))
    pet.close()
    assert [v.role for v in pet.visits] == [CIRCULATING, CIRCULATING]
    assert pet.interactions() == []


def test_each_arrival_pairs_with_the_last_of_the_other_stream_to_leave():
    pet = analyser(window_frames=100)
    # circulating 1, then entering 2 and 3 one after the other, then circulating 4
    tracks = {1: circulating(), 2: entering(16), 3: entering(26), 4: circulating(start=40)}
    feed(pet, tracks, range(90))
    pet.close()
    pairs = [(i.first.track_id, i.second.track_id) for i in pet.interactions()]
    assert pairs == [(1, 2), (1, 3), (3, 4)]


def test_pairs_further_apart_than_the_window_are_separate_traffic():
    pet = analyser(window_frames=5)
    feed(pet, {1: circulating(), 2: entering(16)}, range(50))  # PET = 6 frames
    pet.close()
    assert pet.interactions() == []


def test_both_in_the_area_at_once_gives_a_negative_pet():
    pet = analyser()
    feed(pet, {1: circulating(x0=-20, speed=5, frames=60), 2: entering(10)}, range(60))
    pet.close()
    [interaction] = pet.interactions()
    assert interaction.pet_frames < 0
    assert logic.near_misses([interaction], 1.0) == [interaction]


def test_a_detector_blink_inside_the_area_does_not_split_the_visit():
    pet = analyser(merge_frames=2)
    track = circulating()
    del track[16], track[17]  # two missed frames in the middle of the zone
    feed(pet, {1: track}, range(40))
    pet.close()
    assert [(v.first_frame, v.last_frame, v.frames) for v in pet.visits] == [(14, 21, 6)]


def test_a_graze_shorter_than_min_frames_is_dropped():
    pet = analyser(min_frames=3)
    graze = {k: box(160, 40 + 2 * k, heading_deg=90) for k in range(20)}  # never reaches 100
    graze[10] = box(160, 90, heading_deg=90)  # one frame dipping into the zone
    feed(pet, {1: graze}, range(20))
    pet.close()
    assert pet.visits == [] and pet.dropped == 1


def test_a_track_born_in_the_area_has_no_role_and_no_interaction():
    pet = analyser()
    newcomer = {k: box(160 + 4 * (k - 30), 120) for k in range(30, 40)}  # appears inside
    feed(pet, {1: circulating(), 2: newcomer}, range(45))
    pet.close()
    roles = {v.track_id: v.role for v in pet.visits}
    assert roles == {1: CIRCULATING, 2: UNKNOWN}
    assert pet.interactions() == []


def test_a_track_born_touching_the_area_with_its_centre_in_the_approach_is_entering():
    pet = analyser()
    late = {k: box(160, 88 + 6 * (k - 30), heading_deg=90) for k in range(30, 40)}
    feed(pet, {2: late}, range(40))
    pet.close()
    [visit] = pet.visits
    assert (visit.role, visit.decided_by) == (ENTERING, "approach")


def test_frame_indices_not_calls_set_the_clock():
    """On a live source frames are skipped: PET follows the frame index."""
    pet = analyser(merge_frames=4)
    tracks = {1: circulating(), 2: entering(16)}
    every_other = [f for f in range(50) if f % 2 == 0 or f in (21, 27)]
    for frame in every_other:
        ids = [t for t, boxes in tracks.items() if frame in boxes]
        pet.update(frame, ids, np.array([tracks[t][frame] for t in ids]).reshape(-1, 4, 2))
    pet.close()
    [interaction] = pet.interactions()
    assert interaction.pet_frames == 6


def test_role_of_and_corners_at():
    pet = analyser()
    tracks = {1: circulating()}
    feed(pet, tracks, range(16))
    assert pet.role_of(1) == CIRCULATING and pet.role_of(99) is None
    assert pet.corners_at(1, 15) == pytest.approx(tracks[1][15])
    assert pet.corners_at(99, 15) is None


def test_near_misses_are_ranked_and_the_threshold_is_strict():
    pet = analyser(window_frames=100)
    feed(pet, {1: circulating(), 2: entering(16), 3: entering(26), 4: circulating(start=40)},
         range(90))
    pet.close()
    interactions = pet.interactions()
    pets = sorted(i.pet_frames for i in interactions)
    ranked = logic.near_misses(interactions, threshold_s=100.0)
    assert [i.pet_frames for i in ranked] == pets
    at_threshold = pets[0] / 10.0
    assert all(i.pet_frames != pets[0] for i in logic.near_misses(interactions, at_threshold))
    rows = logic.area_rows(pet, interactions, threshold_s=1.0)
    assert [r["area"] for r in rows] == ["north", "ALL"]
    assert rows[0]["interactions"] == 3 and rows[0]["entering"] == 2
    assert rows[0]["min_pet_s"] == pytest.approx(pets[0] / 10.0)


# --- configuration ------------------------------------------------------------------------


def test_default_config_loads_and_the_drawing_tool_finds_every_polygon():
    config_path = PROJECTS_DIR / "near-miss" / "config.yaml"
    config = load_config(config_path, project.NearMissConfig)
    assert [c.name for c in config.conflicts] == ["north", "west", "south", "east"]
    assert config.model.backend == "yolo-obb" and config.pet.threshold_seconds == 1.0
    areas = project.build_areas(config.conflicts, 1280, 720)
    assert all(a.convex for a in areas)
    data = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    shapes = geometry.find_shapes(data)
    assert len([s for s in shapes if s.kind == "polygon"]) == 8
    assert "conflicts[0].zone" in {s.label for s in shapes}


def test_config_rejects_repeated_names_and_points_outside_the_frame(tmp_path: Path):
    shape = {"points": [[0.1, 0.1], [0.2, 0.1], [0.2, 0.2]]}
    base = {"source": str(tmp_path / "x.mp4"), "output_dir": str(tmp_path)}
    with pytest.raises(ValueError, match="unique"):
        project.NearMissConfig(**base, conflicts=[
            {"name": "a", "zone": shape, "approach": shape},
            {"name": "a", "zone": shape, "approach": shape}])
    config = project.NearMissConfig(**base, conflicts=[
        {"name": "a", "zone": {"points": [[0.1, 0.1], [1.5, 0.1], [0.2, 0.2]]},
         "approach": shape}])
    with pytest.raises(ValueError, match="within"):
        project.build_areas(config.conflicts, 100, 100)


def test_backend_is_registered():
    load_project_module("near-miss", "backend")
    assert "yolo-obb" in available_backends()


# --- end to end ---------------------------------------------------------------------------

WIDTH, HEIGHT, FPS, FRAMES = 320, 240, 10, 50


class RedBoxDetector(Segmenter):
    """Finds red rotated rectangles and reports them like the yolo-obb backend."""

    device = "cpu"

    @property
    def class_names(self) -> dict[int, str]:
        return {10: "small vehicle"}

    def predict(self, frame: np.ndarray) -> sv.Detections:
        blue, green, red = (frame[..., i].astype(int) for i in range(3))
        count, labels = cv2.connectedComponents(((red > 150) & (green < 100)).astype(np.uint8))
        boxes = []
        for label in range(1, count):
            ys, xs = np.nonzero(labels == label)
            if len(xs) >= 50:
                rect = cv2.minAreaRect(np.column_stack([xs, ys]).astype(np.float32))
                boxes.append(cv2.boxPoints(rect))
        corners = np.array(boxes, dtype=np.float32).reshape(-1, 4, 2)
        if len(corners) == 0:
            empty = sv.Detections.empty()
            empty.data[CORNERS] = corners
            return empty
        return sv.Detections(xyxy=np.hstack([corners.min(axis=1), corners.max(axis=1)]),
                             confidence=np.full(len(corners), 0.9, dtype=np.float32),
                             class_id=np.full(len(corners), 10), data={CORNERS: corners})


def write_video(path: Path) -> None:
    tracks = {1: circulating(), 2: entering(16)}
    with VideoWriter(path, fps=FPS, crf=18) as writer:
        for frame_index in range(FRAMES):
            frame = np.full((HEIGHT, WIDTH, 3), 60, dtype=np.uint8)
            for boxes in tracks.values():
                if frame_index in boxes:
                    cv2.fillPoly(frame, [np.rint(boxes[frame_index]).astype(np.int32)],
                                 (0, 0, 230))
            writer.write(frame)


def pixel_shape(points: np.ndarray) -> dict:
    return {"points": points.tolist(), "units": "pixel"}


def test_pipeline_end_to_end(tmp_path: Path):
    write_video(tmp_path / "roundabout.mp4")
    config = project.NearMissConfig(
        source=tmp_path / "roundabout.mp4", output_dir=tmp_path / "out",
        model=ModelConfig(backend="yolo-obb", weights="unused-obb.pt"),
        conflicts=[{"name": "north", "zone": pixel_shape(ZONE),
                    "approach": pixel_shape(APPROACH)}],
        pet={"min_frames": 2, "merge_seconds": 0.2, "min_history_seconds": 0.3})
    pipeline = project.NearMissPipeline(config, segmenter=RedBoxDetector())
    result = run_pipeline(pipeline, config.source, config.output_dir)

    assert result.frames == FRAMES
    north, total = result.table
    assert (north["area"], north["entering"], north["circulating"]) == ("north", 1, 1)
    assert (total["interactions"], total["near_misses"]) == (1, 1)
    assert total["min_pet_s"] == pytest.approx(0.6, abs=0.11)  # +-1 frame of rasterising

    summary = json.loads(result.summary_path.read_text(encoding="utf-8"))
    [event] = summary["ranked_near_misses"]
    assert (event["rank"], event["first_role"], event["second_role"]) == \
        (1, CIRCULATING, ENTERING)
    assert "shadow" in summary["pet_bias"]

    with result.extras["interactions"].open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 1 and rows[0]["near_miss"] == "yes" and "time_s" in rows[0]
    image = cv2.imread(str(result.extras["nearmiss_01"]))
    assert image is not None and image.shape[1] > image.shape[0]
    assert result.extras["visits"].read_text(encoding="utf-8").count("\n") == 3


def test_no_vehicles_gives_tables_with_only_their_headers(tmp_path: Path):
    with VideoWriter(tmp_path / "empty.mp4", fps=FPS, crf=18) as writer:
        for _ in range(5):
            writer.write(np.full((HEIGHT, WIDTH, 3), 60, dtype=np.uint8))
    config = project.NearMissConfig(
        source=tmp_path / "empty.mp4", output_dir=tmp_path / "out",
        conflicts=[{"name": "north", "zone": pixel_shape(ZONE),
                    "approach": pixel_shape(APPROACH)}])
    result = run_pipeline(project.NearMissPipeline(config, segmenter=RedBoxDetector()),
                          config.source, config.output_dir)
    header = result.extras["interactions"].read_text(encoding="utf-8").splitlines()
    assert header == [",".join(project.INTERACTION_COLUMNS)]
    assert result.summary["near_misses"] == 0 and result.summary["ranked_near_misses"] == []
