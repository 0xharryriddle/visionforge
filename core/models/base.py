"""The one interface every model backend implements."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import supervision as sv

KEYPOINTS = "keypoints"
"""Key of ``sv.Detections.data`` holding an ``(N, K, 3)`` array: x, y, confidence per joint."""


class Segmenter(ABC):
    """An instance-segmentation backend.

    Projects only ever talk to this interface, so a backend can be swapped (YOLO-seg today,
    a detector with SAM 2 box prompts tomorrow) by changing ``model.backend`` in the config.

    Contract for :meth:`predict`:

    * input is one BGR ``uint8`` frame of shape ``(H, W, 3)``;
    * output is an ``sv.Detections`` holding, for ``N`` instances, ``xyxy`` in pixels,
      ``confidence``, ``class_id`` (keys of :attr:`class_names`) and ``mask`` as an
      ``(N, H, W)`` boolean array at frame resolution;
    * with no instances it returns an empty ``sv.Detections`` (``mask`` may then be ``None``);
    * ``tracker_id`` is left unset - tracking is a separate step.

    A backend for another task keeps the same shape: the ``yolo-pose`` backend returns people
    without masks and puts their joints in ``detections.data[KEYPOINTS]``. Per-object arrays
    in ``data`` survive tracking, so projects can read them from the tracked detections.
    """

    device: str

    @property
    @abstractmethod
    def class_names(self) -> dict[int, str]:
        """Class id to class name, restricted to the classes this instance can return."""

    @abstractmethod
    def predict(self, frame: np.ndarray) -> sv.Detections:
        """Segment one BGR frame."""
