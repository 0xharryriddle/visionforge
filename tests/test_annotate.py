"""Drawing helpers: they must draw something, keep the frame shape, and not crash on edge cases."""

from __future__ import annotations

import numpy as np
import pytest
import supervision as sv
from conftest import make_detections

from core.annotate import (
    COCO_SKELETON,
    SceneAnnotator,
    draw_line,
    draw_panel,
    draw_polygon,
    draw_polygons,
    draw_skeleton,
    draw_tag,
    text_scale,
    track_labels,
)
from core.config import AnnotationConfig

NAMES = {2: "car", 7: "truck"}


def blank(width: int = 320, height: int = 240) -> np.ndarray:
    return np.full((height, width, 3), 40, dtype=np.uint8)


def with_masks(detections: sv.Detections, shape: tuple[int, int]) -> sv.Detections:
    masks = np.zeros((len(detections), *shape), dtype=bool)
    for index, (x1, y1, x2, y2) in enumerate(detections.xyxy.astype(int)):
        masks[index, y1:y2, x1:x2] = True
    detections.mask = masks
    return detections


def test_track_labels():
    tracked = make_detections({12: (50, 50, 2), 3: (100, 100, 7)})
    assert track_labels(tracked, NAMES) == ["#12 car", "#3 truck"]

    untracked = make_detections({1: (50, 50, 9)})
    untracked.tracker_id = None
    assert track_labels(untracked, NAMES) == ["9"]  # unknown class id, no tracker id
    assert track_labels(sv.Detections.empty(), NAMES) == []


def test_scene_annotator_draws_masks_and_labels_on_a_copy():
    frame = blank()
    detections = with_masks(make_detections({1: (80, 80, 2), 2: (200, 150, 7)}, box_size=40),
                            frame.shape[:2])
    annotator = SceneAnnotator.from_config((320, 240), AnnotationConfig(show_boxes=True,
                                                                        show_traces=True))
    scene = annotator.draw(frame, detections, track_labels(detections, NAMES))

    assert scene.shape == frame.shape
    assert (frame == 40).all(), "the input frame must not be modified"
    assert (scene[80, 80] != 40).any(), "the mask area should be tinted"
    assert (scene[10, 300] == 40).all(), "pixels away from any object stay untouched"


def test_scene_annotator_edge_cases():
    frame = blank()
    by_track = SceneAnnotator((320, 240))
    assert (by_track.draw(frame, sv.Detections.empty()) == frame).all()

    untracked = make_detections({1: (80, 80, 2)}, box_size=40)
    untracked.tracker_id = None
    with pytest.raises(ValueError, match="tracked"):
        by_track.draw(frame, untracked)

    by_class = SceneAnnotator((320, 240), color_by="class", show_boxes=True)
    scene = by_class.draw(frame, untracked, ["car"])  # no masks, no ids: boxes and labels only
    assert (scene != frame).any()


def test_color_index_picks_palette_colours_per_detection():
    """A project can colour by what only it knows (zone, team, state) through color_index."""
    frame = blank()
    detections = with_masks(make_detections({7: (60, 60, 2), 8: (200, 150, 2)}, box_size=40),
                            frame.shape[:2])
    annotator = SceneAnnotator((320, 240), palette=["#ff0000", "#0000ff"], mask_opacity=1.0,
                               show_labels=False)

    scene = annotator.draw(frame, detections, color_index=[1, 0])
    assert scene[60, 60].tolist() == [255, 0, 0], "first object: palette[1], blue (BGR)"
    assert scene[150, 200].tolist() == [0, 0, 255], "second object: palette[0], red (BGR)"

    untracked = with_masks(make_detections({1: (60, 60, 2)}, box_size=40), frame.shape[:2])
    untracked.tracker_id = None
    scene = annotator.draw(frame, untracked, color_index=[0])
    assert (scene != frame).any(), "color_index replaces the need for tracker ids"
    with pytest.raises(ValueError, match="one entry per detection"):
        annotator.draw(frame, detections, color_index=[0])


def test_draw_polygons_fills_every_zone_and_tags_it():
    frame = blank()
    left = np.array([[20, 40], [120, 40], [120, 200], [20, 200]])
    right = np.array([[180, 40], [300, 40], [300, 200], [180, 200]])

    assert draw_polygons(frame, [left, right], colors=[(0, 0, 255), (0, 255, 0)],
                         labels=["A", None], fill_opacity=0.5) is frame
    assert frame[190, 30, 2] > frame[190, 30, 1], "left zone is tinted red"
    assert frame[190, 290, 1] > frame[190, 290, 2], "right zone is tinted green"
    assert (frame[120, 150] == 40).all(), "the gap between the zones is untouched"
    assert frame[120, 70].tolist() != frame[190, 30].tolist(), "the tag sits on the left centroid"

    draw_polygons(frame, [left, right], colors=(0, 220, 255))  # one colour for all
    draw_polygons(frame, [])  # nothing to draw
    with pytest.raises(ValueError, match="colours"):
        draw_polygons(frame, [left, right], colors=[(0, 0, 255)])
    with pytest.raises(ValueError, match="labels"):
        draw_polygons(frame, [left, right], labels=["only one"])


def test_draw_tag_stays_inside_the_frame():
    frame = blank(120, 60)
    draw_tag(frame, "a long label", (118, 58), color=(255, 255, 255))  # centred on the corner
    assert frame.shape == (60, 120, 3)
    assert (frame == 255).any() and (frame == 0).any(), "white box with black text"


def test_draw_skeleton_skips_joints_it_is_not_sure_about():
    frame = blank()
    person = np.zeros((1, 17, 3))
    person[0, 5] = (60, 60, 0.9)     # left shoulder
    person[0, 7] = (60, 140, 0.9)    # left elbow
    person[0, 9] = (200, 140, 0.1)   # left wrist: too uncertain
    assert (5, 7) in COCO_SKELETON and (7, 9) in COCO_SKELETON

    assert draw_skeleton(frame, person, colors=(0, 255, 0)) is frame
    assert frame[100, 60].tolist() == [0, 255, 0], "the upper arm is drawn"
    assert (frame[140, 130] == 40).all(), "the forearm to the uncertain wrist is not"

    draw_skeleton(frame, np.zeros((0, 17, 3)))  # nobody in the frame
    with pytest.raises(ValueError, match="colours"):
        draw_skeleton(frame, np.zeros((2, 17, 3)), colors=[(0, 0, 255)])


@pytest.mark.parametrize("size", [(320, 240), (1280, 720), (3840, 2160)])
def test_line_polygon_and_panel_draw_in_place(size: tuple[int, int]):
    width, height = size
    frame = blank(width, height)

    assert draw_line(frame, (width // 10, height // 2), (width * 9 // 10, height // 2)) is frame
    assert (frame[height // 2, width // 2] != 40).any()

    polygon = np.array([[width // 4, height // 4], [width // 2, height // 4],
                        [width // 2, height * 3 // 4]])
    draw_polygon(frame, polygon, label="zone A")
    assert frame.shape == (height, width, 3)

    untouched = frame.copy()
    draw_panel(frame, [["car", 12, 3], ["truck", 0, 1]], title="Vehicle count",
               header=["class", "in", "out"], anchor="bottom-right")
    assert (frame != untouched).any()
    assert (frame[0, 0] == untouched[0, 0]).all(), "the panel stays in its corner"
    assert text_scale(frame) >= 0.4


def test_panel_fits_even_when_larger_than_a_tiny_frame():
    frame = blank(96, 64)
    rows = [[f"class-{i}", i, i] for i in range(12)]
    draw_panel(frame, rows, title="A long title that overflows", header=["class", "in", "out"])
    assert frame.shape == (64, 96, 3)
    draw_panel(frame, [])  # no rows at all


def test_smart_labels_move_overlapping_labels_apart():
    frame = np.zeros((240, 320, 3), np.uint8)
    detections = sv.Detections(
        xyxy=np.array([[100, 100, 160, 160], [104, 100, 164, 160]], dtype=np.float32),
        class_id=np.array([0, 0]), tracker_id=np.array([1, 2]),
    )
    options = {"show_masks": False, "show_boxes": False}
    stacked = SceneAnnotator((320, 240), **options).draw(frame, detections, ["one", "two"])
    spread = SceneAnnotator((320, 240), smart_labels=True, **options).draw(
        frame, detections, ["one", "two"])
    covered = [np.count_nonzero(scene.any(axis=2)) for scene in (stacked, spread)]
    assert covered[1] > covered[0], "labels that no longer overlap cover more pixels"
    assert SceneAnnotator.from_config((320, 240), AnnotationConfig(smart_labels=True))
