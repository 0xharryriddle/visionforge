"""Model backends behind one interface.

>>> from core.config import ModelConfig
>>> from core.models import build_segmenter
>>> segmenter = build_segmenter(ModelConfig(classes=["car"]))   # doctest: +SKIP
>>> detections = segmenter.predict(frame)                       # doctest: +SKIP
"""

from core.models import yolo_pose as _yolo_pose  # noqa: F401  (registers "yolo-pose")
from core.models import yolo_seg as _yolo_seg  # noqa: F401  (registers "yolo-seg")
from core.models import yoloe_seg as _yoloe_seg  # noqa: F401  (registers "yoloe-seg")
from core.models.base import KEYPOINTS, Segmenter
from core.models.postprocess import drop_duplicates
from core.models.registry import available_backends, build_segmenter, register_backend

__all__ = [
    "KEYPOINTS",
    "Segmenter",
    "available_backends",
    "build_segmenter",
    "drop_duplicates",
    "register_backend",
]
