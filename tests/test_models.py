"""Model-layer logic that needs no weights: registry errors and duplicate suppression."""

from __future__ import annotations

import numpy as np
import pytest
import supervision as sv

from core.config import ModelConfig
from core.models import available_backends, build_segmenter, drop_duplicates

TRUCK, BUS, CAR = 7, 5, 2


def detections(boxes, confidences, class_ids) -> sv.Detections:
    return sv.Detections(
        xyxy=np.array(boxes, dtype=np.float32),
        confidence=np.array(confidences, dtype=np.float32),
        class_id=np.array(class_ids),
    )


def test_same_box_under_two_classes_is_kept_once():
    """Seen on the sample video: one lorry reported as truck (0.72) and bus (0.32)."""
    raw = detections(
        [[350, 453, 510, 583], [457, 541, 528, 588], [350, 453, 510, 583]],
        [0.72, 0.70, 0.32],
        [TRUCK, CAR, BUS],
    )
    kept = drop_duplicates(raw, iou_threshold=0.7)
    assert kept.class_id.tolist() == [TRUCK, CAR]
    assert kept.confidence.tolist() == pytest.approx([0.72, 0.70])


def test_the_more_confident_duplicate_wins_and_order_is_preserved():
    raw = detections(
        [[0, 0, 100, 100], [300, 300, 400, 400], [2, 2, 100, 100]],
        [0.4, 0.9, 0.8],
        [BUS, CAR, TRUCK],
    )
    kept = drop_duplicates(raw, iou_threshold=0.7)
    assert kept.class_id.tolist() == [CAR, TRUCK]


def test_distinct_and_partly_overlapping_objects_are_all_kept():
    raw = detections(
        [[0, 0, 100, 100], [60, 0, 160, 100], [300, 0, 400, 100]],  # first two: IoU 0.25
        [0.9, 0.8, 0.7],
        [CAR, CAR, CAR],
    )
    assert len(drop_duplicates(raw, iou_threshold=0.7)) == 3
    assert len(drop_duplicates(sv.Detections.empty(), iou_threshold=0.7)) == 0


def test_yolo_seg_rejects_options_it_does_not_understand():
    """Options meant for another backend (or a typo) must not be ignored silently."""
    with pytest.raises(ValueError, match=r"Unknown model.options \['synonyms'\]"):
        build_segmenter(ModelConfig(backend="yolo-seg", options={"synonyms": {"lemon": ["apple"]}}))


def test_pose_backend_is_registered_and_validates_options_before_loading_anything():
    assert {"yolo-seg", "yolo-pose"} <= set(available_backends())
    with pytest.raises(ValueError, match=r"options \['slice'\] for backend 'yolo-pose'"):
        build_segmenter(ModelConfig(backend="yolo-pose", weights="yolo26n-pose.pt",
                                    options={"slice": 640}))


def test_unknown_backend_lists_the_available_ones():
    with pytest.raises(ValueError, match="yolo-seg"):
        build_segmenter(ModelConfig(backend="does-not-exist"))
