"""Ultralytics YOLO oriented-box detection as a ``core.models`` backend (``model.backend:
yolo-obb``).

Copied from ``projects/aerial-counting/backend.py`` (projects do not import each other); both
register the same name and behave the same, so whichever is imported last serves it.
Importing this module is enough to make the backend buildable by
``core.models.build_segmenter``.

Checkpoints: ``yolo26n-obb.pt`` (this project's default), ``yolo26s-obb.pt`` ... trained by
Ultralytics on DOTA v1 at 1024 px: 15 classes of objects photographed straight down from
aircraft and satellites, among them "small vehicle" and "large vehicle".
"""

from __future__ import annotations

import numpy as np
import supervision as sv
from logic import CORNERS, drop_rotated_duplicates
from supervision.config import CLASS_NAME_DATA_FIELD

from core.models import register_backend
from core.models.yolo_seg import YoloSegmenter


@register_backend("yolo-obb")
class YoloObb(YoloSegmenter):
    """Wraps an Ultralytics ``*-obb`` checkpoint.

    Returns boxes without masks: ``xyxy`` is the upright envelope of each rotated box (what
    ``core.tracking.Tracker`` works on) and the four rotated corners are in
    ``detections.data["xyxyxyxy"]`` as an ``(N, 4, 2)`` float array. ``model.duplicate_iou``
    is applied to the rotated boxes, across classes: YOLO26 checkpoints are end-to-end, so
    Ultralytics runs no NMS on them and ``model.iou`` has no effect.
    """

    task = "obb"
    weights_hint = "-obb.pt"

    def predict(self, frame: np.ndarray) -> sv.Detections:
        detections = sv.Detections.from_ultralytics(self._infer(frame))
        # The per-frame class names would go stale once the tracker votes on the class.
        detections.data.pop(CLASS_NAME_DATA_FIELD, None)
        if len(detections) == 0 or CORNERS not in detections.data:
            detections.data[CORNERS] = np.zeros((len(detections), 4, 2), dtype=np.float32)
        else:
            detections.data[CORNERS] = np.asarray(detections.data[CORNERS], dtype=np.float32)
        if self.config.duplicate_iou is not None:
            detections = drop_rotated_duplicates(detections, self.config.duplicate_iou)
        return detections
