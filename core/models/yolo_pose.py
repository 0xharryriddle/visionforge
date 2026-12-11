"""Ultralytics YOLO pose backend (``model.backend: yolo-pose``)."""

from __future__ import annotations

import numpy as np
import supervision as sv

from core.models.base import KEYPOINTS
from core.models.postprocess import drop_duplicates
from core.models.registry import register_backend
from core.models.yolo_seg import YoloSegmenter


@register_backend("yolo-pose")
class YoloPose(YoloSegmenter):
    """Wraps an Ultralytics ``*-pose`` checkpoint (``model.weights: yolo26n-pose.pt``).

    Returns one detection per person - box, confidence, no mask - with the 17 COCO joints in
    ``detections.data[KEYPOINTS]`` as an ``(N, 17, 3)`` float array of x, y and confidence.
    Joint order: nose, eyes, ears, shoulders, elbows, wrists, hips, knees, ankles (left before
    right); see ``core.annotate.COCO_SKELETON`` and ``draw_skeleton``.
    """

    task = "pose"
    weights_hint = "-pose.pt"

    def predict(self, frame: np.ndarray) -> sv.Detections:
        result = self._infer(frame)
        detections = sv.Detections.from_ultralytics(result)
        if len(detections) > 0 and result.keypoints is not None:
            keypoints = result.keypoints.data.cpu().numpy().astype(np.float32)
        else:
            keypoints = np.zeros((len(detections), 17, 3), dtype=np.float32)
        detections.data[KEYPOINTS] = keypoints
        if self.config.duplicate_iou is not None:
            detections = drop_duplicates(detections, self.config.duplicate_iou)
        return detections
