"""Backend-independent clean-up of raw model output."""

from __future__ import annotations

import numpy as np
import supervision as sv


def drop_duplicates(detections: sv.Detections, iou_threshold: float) -> sv.Detections:
    """Class-agnostic non-maximum suppression on boxes.

    Detectors sometimes report one object twice under two classes (the same box as both
    "truck" and "bus"). Left in, each copy gets its own track and the object is counted
    twice. This keeps only the most confident detection of every group whose boxes overlap
    by more than ``iou_threshold``; the original order of the survivors is preserved.
    """
    if len(detections) < 2:
        return detections
    confidence = detections.confidence
    order = np.arange(len(detections)) if confidence is None else np.argsort(-confidence)
    iou = sv.box_iou_batch(detections.xyxy, detections.xyxy)
    kept: list[int] = []
    for index in order:
        if all(iou[index, other] <= iou_threshold for other in kept):
            kept.append(int(index))
    if len(kept) == len(detections):
        return detections
    return detections[np.array(sorted(kept))]
