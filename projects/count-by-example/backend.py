"""YOLOE with visual prompts as a ``core.models`` backend: find every object that looks like the
examples boxed on a reference image.

Registered as ``model.backend: yoloe-visual`` from inside this project folder - ``core/`` is not
touched. Importing this module is enough to make the backend buildable by
``core.models.build_segmenter``.

How the prompt works (Ultralytics 8.4, ``ultralytics/models/yolo/model.py``, ``YOLOE.predict``):
the example boxes are drawn as masks on the reference image, the network's SAVPE module turns
the image features under those masks into one 512-number embedding per class, and that
embedding takes the place of a class name in the classifier. Boxes that share a class index
are merged into a single embedding, so several examples describe *one* kind of object. The
embedding is computed **once**, in :meth:`YoloeVisual.set_examples`; every later frame is a
plain forward pass that reuses it.

No text is involved anywhere: the backend never calls ``set_classes`` without an embedding,
which is the call that would download the 254 MB MobileCLIP text encoder and pip-install
Ultralytics' CLIP package. To make that a guarantee rather than a habit, the model's text
embedding method is replaced by one that raises.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import supervision as sv
from supervision.config import CLASS_NAME_DATA_FIELD

from core.config import ModelConfig
from core.device import select_device
from core.models import Segmenter, drop_duplicates, register_backend
from core.paths import resolve_weights

CLASS_NAME = "object0"
"""The name Ultralytics gives the first visual-prompt class; a label, never a text prompt."""


def text_prompts_refused(*_args, **_kwargs):
    raise RuntimeError(
        "count-by-example uses visual prompts only; text prompts (which need the MobileCLIP "
        "text encoder and the CLIP package) are not used by this project."
    )


def is_prompt_free(weights: str | Path) -> bool:
    """Prompt-free YOLOE checkpoints (``*-pf.pt``) have a fused vocabulary and take no prompts."""
    return Path(str(weights)).stem.lower().endswith("-pf")


def check_boxes(boxes_px: np.ndarray, width: int, height: int) -> np.ndarray:
    """Validate example boxes in pixels: ``(N, 4)`` x1, y1, x2, y2, inside the image, not empty."""
    boxes = np.asarray(boxes_px, dtype=np.float32).reshape(-1, 4)
    if len(boxes) == 0:
        raise ValueError("Give at least one example box.")
    boxes = np.column_stack([np.minimum(boxes[:, 0], boxes[:, 2]),
                             np.minimum(boxes[:, 1], boxes[:, 3]),
                             np.maximum(boxes[:, 0], boxes[:, 2]),
                             np.maximum(boxes[:, 1], boxes[:, 3])])
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, width - 1)
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, height - 1)
    small = (boxes[:, 2] - boxes[:, 0] < 2) | (boxes[:, 3] - boxes[:, 1] < 2)
    if small.any():
        raise ValueError(f"Example boxes must be at least 2 px wide and high inside the image, "
                         f"got {boxes[small].round(1).tolist()}")
    return boxes


@register_backend("yoloe-visual")
class YoloeVisual(Segmenter):
    """Ultralytics YOLOE segmentation (``yoloe-26n-seg.pt`` ...) prompted with example boxes.

    Call :meth:`set_examples` once with the reference image and the boxes before the first
    :meth:`predict`. Every detection gets class id ``0``.
    """

    def __init__(self, config: ModelConfig) -> None:
        if config.options:
            raise ValueError(f"Unknown model.options for yoloe-visual: {sorted(config.options)}; "
                             "it accepts none (the examples are set in the project config)")
        if is_prompt_free(config.weights):
            raise ValueError(f"{config.weights!r} is a prompt-free YOLOE checkpoint, which takes "
                             "no prompts; use yoloe-26n-seg.pt (or -s, -m, -l, -x).")

        from ultralytics import YOLOE  # imported lazily: heavy, and unused by the unit tests

        self.config = config
        self.device = select_device(config.device)
        self._model = YOLOE(str(resolve_weights(config.weights)))
        head = self._model.model.model[-1]
        if self._model.task != "segment" or not hasattr(head, "savpe"):
            raise ValueError(f"{config.weights!r} is not a YOLOE segmentation checkpoint that "
                             "takes visual prompts (expected a name like yoloe-26n-seg.pt).")
        self._model.model.get_text_pe = text_prompts_refused
        self._ready = False

    @property
    def class_names(self) -> dict[int, str]:
        return {0: CLASS_NAME}

    @property
    def ready(self) -> bool:
        """True once :meth:`set_examples` has computed the prompt embedding."""
        return self._ready

    @property
    def embedding(self) -> np.ndarray:
        """The prompt embedding in use, ``(512,)`` float32 (L2-normalised)."""
        if not self._ready:
            raise RuntimeError("No examples set yet.")
        return self._model.model.pe.detach().float().cpu().numpy().reshape(-1)

    def _args(self) -> dict:
        return {"conf": self.config.confidence, "iou": self.config.iou, "imgsz": self.config.imgsz,
                "device": self.device, "verbose": False}

    def set_examples(self, image: np.ndarray, boxes_px: np.ndarray) -> sv.Detections:
        """Compute the prompt embedding from ``boxes_px`` on ``image`` (BGR) and keep it.

        All boxes share class index 0, so Ultralytics merges them into one embedding. Returns
        the detections on ``image`` itself.
        """
        height, width = image.shape[:2]
        boxes = check_boxes(boxes_px, width, height)
        prompts = {"bboxes": boxes, "cls": np.zeros(len(boxes), dtype=np.int64)}
        result = self._model.predict(image, visual_prompts=prompts, refer_image=image,
                                     **self._args())[0]
        self._ready = True
        return self._detections(result)

    def predict(self, frame: np.ndarray) -> sv.Detections:
        if not self._ready:
            raise RuntimeError("Call set_examples(reference_image, boxes) before predict().")
        return self._detections(self._model.predict(frame, **self._args())[0])

    def _detections(self, result) -> sv.Detections:
        detections = sv.Detections.from_ultralytics(result)
        detections.data.pop(CLASS_NAME_DATA_FIELD, None)
        if len(detections) > 0:
            detections.class_id = np.zeros(len(detections), dtype=int)
        if self.config.duplicate_iou is not None:
            detections = drop_duplicates(detections, self.config.duplicate_iou)
        return detections
