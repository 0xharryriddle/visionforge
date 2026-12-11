"""Line-crossing logic, exercised with synthetic tracks only (no model, no video)."""

from __future__ import annotations

import numpy as np
import pytest
from conftest import make_detections

from core.counting import Crossing, LineCounter, in_direction

CAR, TRUCK = 2, 7
NAMES = {CAR: "car", TRUCK: "truck"}

# A horizontal line drawn left to right across a 200 px wide scene, at y = 100.
START, END = (0, 100), (200, 100)


def feed(counter: LineCounter, tracks: dict[int, list[tuple[float, float, int] | None]]):
    """Feed per-track position lists frame by frame; ``None`` means "not seen this frame"."""
    events: list[Crossing] = []
    for frame in range(max(len(path) for path in tracks.values())):
        visible = {
            tracker_id: path[frame]
            for tracker_id, path in tracks.items()
            if frame < len(path) and path[frame] is not None
        }
        events += counter.update(make_detections(visible))
    return events


def moving(x: float, ys: list[float], class_id: int = CAR):
    return [(x, y, class_id) for y in ys]


# Both paths cross y = 100 between their 4th and 5th frame. With the left-to-right line
# above, moving up the image is "in" and moving down is "out" (see core.counting.in_direction).
DOWN = [65, 75, 85, 95, 105, 115, 125, 135]
UP = DOWN[::-1]


def test_counts_each_direction_separately():
    counter = LineCounter(START, END)
    events = feed(counter, {1: moving(50, DOWN), 2: moving(150, UP)})

    assert counter.in_count == 1
    assert counter.out_count == 1
    assert counter.total == 2
    assert {(event.tracker_id, event.direction) for event in events} == {(1, "out"), (2, "in")}


@pytest.mark.parametrize(
    ("start", "end"),
    [
        ((0, 100), (200, 100)),  # left to right
        ((200, 100), (0, 100)),  # right to left
        ((100, 0), (100, 200)),  # top to bottom
        ((100, 200), (100, 0)),  # bottom to top
        ((0, 0), (200, 200)),  # diagonal
    ],
)
def test_in_direction_helper_matches_the_counter(start, end):
    """Travelling along ``in_direction`` is "in"; the opposite way is "out"."""
    middle = (np.array(start, dtype=float) + np.array(end, dtype=float)) / 2
    normal = in_direction(start, end)
    steps = [-40, -30, -20, -10, 10, 20, 30, 40]

    forward = [(*(middle + normal * step), CAR) for step in steps]
    backward = forward[::-1]

    counter = LineCounter(start, end)
    feed(counter, {1: forward, 2: backward})
    assert counter.events == [
        Crossing(tracker_id=1, class_id=CAR, direction="in", frame_index=4),
        Crossing(tracker_id=2, class_id=CAR, direction="out", frame_index=4),
    ]


def test_left_to_right_line_counts_upward_motion_as_in():
    """The documented convention, stated without the helper."""
    counter = LineCounter((0, 100), (200, 100))
    feed(counter, {1: moving(60, UP), 2: moving(140, DOWN)})
    assert [(event.tracker_id, event.direction) for event in counter.events] == [
        (1, "in"),
        (2, "out"),
    ]


def test_same_id_is_never_counted_twice():
    """A vehicle that crosses, reverses back over the line and crosses again counts once."""
    counter = LineCounter(START, END)
    there_and_back = UP + DOWN[1:] + UP[1:]
    events = feed(counter, {1: moving(100, there_and_back)})

    assert len(events) == 1
    assert (counter.in_count, counter.out_count) == (1, 0)


def test_jitter_on_the_line_counts_once():
    counter = LineCounter(START, END)
    wobble = [90, 95, 105, 95, 105, 96, 104, 97, 103, 110, 120]
    feed(counter, {1: moving(100, wobble)})
    assert counter.total == 1


def test_different_ids_are_counted_separately():
    counter = LineCounter(START, END)
    feed(counter, {1: moving(40, UP), 2: moving(100, UP), 3: moving(160, UP)})
    assert counter.in_count == 3
    assert counter.counts["in"][CAR] == 3


def test_counts_are_split_by_class():
    counter = LineCounter(START, END)
    feed(
        counter,
        {
            1: moving(40, UP, CAR),
            2: moving(80, UP, TRUCK),
            3: moving(120, DOWN, CAR),
            4: moving(160, DOWN, TRUCK),
            5: moving(180, DOWN, TRUCK),
        },
    )
    assert counter.table(NAMES) == [
        {"class": "car", "in": 1, "out": 1, "total": 2},
        {"class": "truck", "in": 1, "out": 2, "total": 3},
    ]


def test_objects_that_do_not_cross_are_not_counted():
    counter = LineCounter(START, END)
    feed(
        counter,
        {
            1: [(x, 80, CAR) for x in range(20, 180, 20)],  # drives parallel to the line
            2: moving(100, [40, 60, 80, 90, 95]),  # approaches and stops short
            3: moving(100, [140, 150, 160]),  # first seen already past the line
        },
    )
    assert counter.total == 0
    assert counter.events == []


def test_crossing_beyond_the_ends_of_the_segment_is_not_counted():
    """The line is a segment, not an infinite line."""
    counter = LineCounter((0, 100), (100, 100))
    feed(counter, {1: moving(150, DOWN)})
    assert counter.total == 0


def test_track_lost_while_crossing_is_still_counted_once():
    """Occlusion: the object is missing for a few frames and reappears past the line."""
    counter = LineCounter(START, END)
    path = [(100, 140, CAR), (100, 115, CAR), None, None, (100, 80, CAR), (100, 60, CAR)]
    feed(counter, {1: path})
    assert (counter.in_count, counter.out_count) == (1, 0)


def test_min_frames_ignores_a_one_frame_flicker():
    counter = LineCounter(START, END, min_frames=3)
    flicker = [80, 90, 105, 90, 85, 80]  # one frame on the far side, then back
    feed(counter, {1: moving(100, flicker)})
    assert counter.total == 0

    steady = LineCounter(START, END, min_frames=3)
    feed(steady, {1: moving(100, [80, 90, 105, 115, 125, 135])})
    assert steady.total == 1


def test_anchor_decides_which_point_must_cross():
    """With a 20 px box, the bottom edge crosses two frames before the centre does."""
    path = moving(100, [70, 80, 85, 95, 105])
    centre = LineCounter(START, END, anchor="center")
    bottom = LineCounter(START, END, anchor="bottom_center")
    for counter in (centre, bottom):
        feed(counter, {1: path})
    assert centre.events[0].frame_index == 4
    assert bottom.events[0].frame_index == 3


def test_frame_index_and_summary_are_reported():
    counter = LineCounter(START, END)
    for frame_index, y in zip(range(10, 18), UP, strict=True):
        counter.update(make_detections({7: (100, y, TRUCK)}), frame_index=frame_index)

    assert counter.events == [Crossing(tracker_id=7, class_id=TRUCK, direction="in",
                                       frame_index=14)]
    summary = counter.summary(NAMES)
    assert summary["total"] == {"in": 1, "out": 0, "all": 1}
    assert summary["per_class"] == {
        "car": {"in": 0, "out": 0, "total": 0},
        "truck": {"in": 1, "out": 0, "total": 1},
    }
    assert summary["events"] == [
        {"tracker_id": 7, "class_id": TRUCK, "direction": "in", "frame_index": 14,
         "class": "truck"}
    ]


def test_empty_frames_are_fine_and_untracked_detections_are_rejected():
    counter = LineCounter(START, END)
    assert counter.update(make_detections({})) == []

    untracked = make_detections({1: (100, 50, CAR)})
    untracked.tracker_id = None
    with pytest.raises(ValueError, match="tracker_id"):
        counter.update(untracked)


def test_unknown_anchor_is_rejected():
    with pytest.raises(ValueError, match="Unknown anchor"):
        LineCounter(START, END, anchor="middle")
