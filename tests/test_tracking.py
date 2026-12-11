"""Tracker wrapper and class voting, with synthetic boxes (no model)."""

from __future__ import annotations

import numpy as np
import supervision as sv
from conftest import make_detections

from core.config import TrackerConfig
from core.tracking import ClassVoter, Tracker

CAR, TRUCK = 2, 7


def untracked(objects: dict[int, tuple[float, float, int]], box_size: float = 40.0):
    detections = make_detections(objects, box_size=box_size)
    detections.tracker_id = None
    return detections


def test_class_voter_keeps_the_majority_class():
    voter = ClassVoter()
    seen = [CAR, CAR, TRUCK, CAR, TRUCK, CAR]
    voted = [int(voter.update(make_detections({1: (0, 0, class_id)}))[0]) for class_id in seen]
    assert voted == [CAR] * len(seen)


def test_class_voter_weights_by_confidence_and_separates_tracks():
    voter = ClassVoter()
    voter.update(make_detections({1: (0, 0, CAR)}, confidence=0.3))
    voter.update(make_detections({1: (0, 0, CAR)}, confidence=0.3))
    voted = voter.update(make_detections({1: (0, 0, TRUCK), 2: (50, 50, TRUCK)}, confidence=0.9))
    assert voted.tolist() == [TRUCK, TRUCK]  # 0.9 > 0.3 + 0.3 for track 1

    voter.reset()
    assert voter.update(make_detections({1: (0, 0, CAR)})).tolist() == [CAR]


def test_tracker_keeps_one_id_per_moving_object():
    tracker = Tracker(fps=30, config=TrackerConfig(minimum_consecutive_frames=2))
    ids_per_frame = []
    for step in range(12):
        frame = untracked({0: (50 + 6 * step, 100, CAR), 1: (400 - 6 * step, 300, TRUCK)})
        tracked = tracker.update(frame)
        assert tracked.tracker_id is None or (tracked.tracker_id >= 0).all()
        ids_per_frame.append(sorted(tracked.tracker_id.tolist()) if len(tracked) else [])

    confirmed = [ids for ids in ids_per_frame if ids]
    assert confirmed, "tracks should be confirmed after a couple of frames"
    assert len(confirmed[-1]) == 2
    assert all(ids == confirmed[-1] for ids in confirmed[1:])


def test_tracker_carries_masks_and_stabilises_classes():
    tracker = Tracker(fps=30)
    classes = [CAR, CAR, CAR, TRUCK, CAR]
    for step, class_id in enumerate(classes):
        frame = untracked({0: (100 + 4 * step, 100, class_id)})
        mask = np.zeros((1, 200, 300), dtype=bool)
        mask[0, 80:120, 80:120] = True
        frame.mask = mask
        tracked = tracker.update(frame)
    assert len(tracked) == 1
    assert tracked.mask is not None and tracked.mask.shape == (1, 200, 300)
    assert int(tracked.class_id[0]) == CAR  # the one-frame "truck" flicker is voted away


def test_tracker_handles_empty_frames_and_reset():
    tracker = Tracker(fps=30)
    assert len(tracker.update(sv.Detections.empty())) == 0
    for step in range(4):
        tracker.update(untracked({0: (100 + 4 * step, 100, CAR)}))
    tracker.reset()
    assert len(tracker.update(sv.Detections.empty())) == 0


def test_empty_results_keep_the_per_object_data_keys():
    """A pose pipeline reads data["keypoints"] on every frame, people or not."""
    tracker = Tracker(fps=30.0, config=TrackerConfig())
    nobody = sv.Detections.empty()
    nobody.data = {"keypoints": np.zeros((0, 17, 3), np.float32), "tag": np.array([], str)}

    tracked = tracker.update(nobody)
    assert len(tracked) == 0 and tracked.mask is None
    assert tracked.data["keypoints"].shape == (0, 17, 3)
    assert set(tracked.data) == {"keypoints", "tag"}

    unconfirmed = make_detections({1: (50, 50, 0)})  # one frame: seen, but no track id yet
    unconfirmed.tracker_id = None
    unconfirmed.data = {"keypoints": np.ones((1, 17, 3), np.float32)}
    strict = Tracker(fps=30.0, config=TrackerConfig(minimum_consecutive_frames=3))
    first = strict.update(unconfirmed)
    assert len(first) == 0 and first.data["keypoints"].shape == (0, 17, 3)
