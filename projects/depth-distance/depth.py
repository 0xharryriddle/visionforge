"""The monocular depth model, owned by this project (``core.models`` only covers segmenters).

``yolo26n-depth.pt`` is an Ultralytics YOLO26 depth-estimation checkpoint: one RGB frame in,
one depth value per pixel out. What it is and how far its numbers can be trusted on the sample
is in the README; the short version is that its raw output is *not* reliable metres on an
arbitrary camera, which is why the pipeline multiplies it by a fitted scale.

Anything with a ``device`` attribute and a ``predict(frame) -> (H, W) float array`` method can
stand in for :class:`DepthEstimator` (the tests use a fake).
"""

from __future__ import annotations

from typing import Protocol

import numpy as np

from core.device import select_device
from core.paths import resolve_weights


class DepthModel(Protocol):
    device: str

    def predict(self, frame: np.ndarray) -> np.ndarray:
        """Depth of every pixel of one BGR frame: ``(H, W)`` float32, model units."""


class DepthEstimator:
    """Wraps an Ultralytics ``*-depth.pt`` checkpoint. Weights download on first use.

    Args:
        weights: Checkpoint name (``yolo26n-depth.pt``, stored in ``weights/``) or path.
        imgsz: Network input size, one number or ``[height, width]``. The image is resized to
            it without letterbox (stretched when the shapes differ), as in training; the
            released weights were trained at 768 x 768.
        device: ``auto``, ``cpu``, ``cuda:0`` ...
    """

    def __init__(self, weights: str = "yolo26n-depth.pt",
                 imgsz: int | tuple[int, int] | list[int] = (416, 736),
                 device: str = "auto") -> None:
        from ultralytics import YOLO  # imported lazily: heavy, and unused by the unit tests

        self.weights = weights
        self.imgsz = imgsz if isinstance(imgsz, int) else list(imgsz)
        self.device = select_device(device)
        self._model = YOLO(str(resolve_weights(weights)))
        if self._model.task != "depth":
            raise ValueError(f"{weights!r} is a {self._model.task!r} checkpoint; a depth "
                             "checkpoint is needed (file name ending in -depth.pt).")

    def predict(self, frame: np.ndarray) -> np.ndarray:
        result = self._model.predict(frame, imgsz=self.imgsz, device=self.device,
                                     verbose=False)[0]
        return result.depth.data.float().cpu().numpy()
