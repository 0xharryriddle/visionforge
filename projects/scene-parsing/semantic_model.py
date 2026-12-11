"""Ultralytics YOLO semantic segmentation (``yolo26*-sem.pt``) as a per-pixel class-id map.

``core.models.Segmenter`` returns ``supervision.Detections`` (one mask per object), which does
not fit a model that labels every pixel of the frame. This project therefore owns a small
wrapper with its own interface::

    parser = SemanticParser(config.model)
    class_map = parser.predict(frame)     # (H, W) uint8, one class id per pixel
    parser.class_names                    # {0: "road", 1: "sidewalk", ...}

Anything with the same three members (``predict``, ``class_names``, ``device``) can be passed
to ``SceneParsingPipeline`` instead - the tests use a fake one.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np

from core.config import ModelConfig
from core.device import select_device
from core.paths import resolve_weights

TASK = "semantic"


class SceneParser(Protocol):
    """What the pipeline needs from a semantic segmentation model."""

    device: str

    @property
    def class_names(self) -> dict[int, str]: ...

    def predict(self, frame: np.ndarray) -> np.ndarray:
        """``(H, W)`` uint8 class-id map of a BGR frame, at the frame's resolution."""


class SemanticParser:
    """A YOLO semantic segmentation checkpoint (``yolo26n-sem.pt`` ...).

    Uses ``model.weights``, ``model.device`` and ``model.imgsz`` of the config; the other
    ``model`` keys (confidence, classes ...) mean nothing for per-pixel labelling.
    """

    def __init__(self, config: ModelConfig) -> None:
        from ultralytics import YOLO  # imported lazily: heavy, and unused by the unit tests

        self.config = config
        self.device = select_device(config.device)
        self._model = YOLO(str(resolve_weights(config.weights)))
        if self._model.task != TASK:
            raise ValueError(
                f"{config.weights!r} is a {self._model.task!r} checkpoint; scene parsing needs "
                f"a semantic segmentation one (task {TASK!r}), such as yolo26n-sem.pt."
            )
        self._class_names = {int(i): str(name) for i, name in self._model.names.items()}

    @property
    def class_names(self) -> dict[int, str]:
        return self._class_names

    def predict(self, frame: np.ndarray) -> np.ndarray:
        result = self._model.predict(frame, imgsz=self.config.imgsz, device=self.device,
                                     verbose=False)[0]
        class_map = result.semantic_mask.data
        if class_map.ndim == 3:  # defensive: (1, H, W)
            class_map = class_map[0]
        return class_map.to("cpu").numpy().astype(np.uint8, copy=False)
