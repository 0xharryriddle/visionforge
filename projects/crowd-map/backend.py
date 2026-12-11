"""YOLO-seg people as boxes only: a ``core.models`` backend registered from this folder.

Registered as ``model.backend: yolo-seg-boxes`` - ``core/`` is not touched; importing this
module is enough. It runs the same ``*-seg.pt`` checkpoints as ``yolo-seg`` but leaves the masks
out of the result: the crowd map only needs each person's box (its bottom-centre is the feet
point), and turning 80 masks into frame-sized arrays costs more than the rest of the frame's
work together.
"""

from __future__ import annotations

import numpy as np
import supervision as sv

from core.models import drop_duplicates, register_backend
from core.models.yolo_seg import YoloSegmenter


@register_backend("yolo-seg-boxes")
class YoloSegBoxes(YoloSegmenter):
    """``yolo-seg`` without masks (``detections.mask`` is ``None``)."""

    def predict(self, frame: np.ndarray) -> sv.Detections:
        result = self._infer(frame)
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return sv.Detections.empty()
        detections = sv.Detections(
            xyxy=boxes.xyxy.cpu().numpy().astype(np.float32),
            confidence=boxes.conf.cpu().numpy().astype(np.float32),
            class_id=boxes.cls.cpu().numpy().astype(int),
        )
        if self.config.duplicate_iou is not None:
            detections = drop_duplicates(detections, self.config.duplicate_iou)
        return detections
