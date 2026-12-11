"""``model.backend: yolo-seg-retina`` - the core YOLO-seg backend with full-resolution masks.

The shared ``yolo-seg`` backend asks Ultralytics for masks at the network's resolution and
scales them up to the frame: at ``imgsz 640`` on a 1280x720 frame every mask pixel is a 2x2
block, and a matte shows the steps along every edge. ``retina_masks=True`` makes Ultralytics
upsample the mask prototypes straight to the frame size before thresholding, which gives
smooth outlines for a few milliseconds more. Everything else (classes, confidence, device,
weights download) is the core backend's.
"""

from __future__ import annotations

from core.models import register_backend
from core.models.yolo_seg import YoloSegmenter


@register_backend("yolo-seg-retina")
class RetinaSegmenter(YoloSegmenter):
    def _infer(self, frame):
        return self._model.predict(
            frame,
            conf=self.config.confidence,
            iou=self.config.iou,
            imgsz=self.config.imgsz,
            classes=self._class_ids,
            device=self.device,
            retina_masks=True,
            verbose=False,
        )[0]
