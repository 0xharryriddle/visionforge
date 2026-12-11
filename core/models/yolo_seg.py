"""Ultralytics YOLO instance-segmentation backend (``model.backend: yolo-seg``)."""

from __future__ import annotations

import numpy as np
import supervision as sv

from core.config import ModelConfig
from core.device import select_device
from core.models.base import Segmenter
from core.models.postprocess import drop_duplicates
from core.models.registry import register_backend
from core.paths import resolve_weights


@register_backend("yolo-seg")
class YoloSegmenter(Segmenter):
    """Wraps an Ultralytics ``*-seg`` checkpoint. Weights download on first use."""

    #: Keys accepted under ``model.options``. A subclass that adds options lists them here.
    known_options: frozenset[str] = frozenset()
    #: Ultralytics task the checkpoint must have, and how such files are usually named.
    task: str = "segment"
    weights_hint: str = "-seg.pt"

    def __init__(self, config: ModelConfig) -> None:
        unknown = sorted(set(config.options) - self.known_options)
        if unknown:  # a typo or an option meant for another backend must not pass silently
            raise ValueError(
                f"Unknown model.options {unknown} for backend {config.backend!r}; "
                f"it accepts: {sorted(self.known_options) or 'none'}"
            )

        from ultralytics import YOLO  # imported lazily: heavy, and unused by the unit tests

        self.config = config
        self.device = select_device(config.device)
        self._model = YOLO(str(resolve_weights(config.weights)))
        if self._model.task != self.task:
            raise ValueError(
                f"{config.weights!r} is a {self._model.task!r} checkpoint; the "
                f"{config.backend} backend needs a {self.task!r} one "
                f"(file name ending in {self.weights_hint})."
            )

        names: dict[int, str] = dict(self._model.names)
        if config.classes:
            unknown = sorted(set(config.classes) - set(names.values()))
            if unknown:
                raise ValueError(
                    f"Classes {unknown} are not known to {config.weights!r}. "
                    f"Known classes: {sorted(names.values())}"
                )
            self._class_ids: list[int] | None = [
                class_id for class_id, name in names.items() if name in config.classes
            ]
            self._class_names = {class_id: names[class_id] for class_id in self._class_ids}
        else:
            self._class_ids = None
            self._class_names = names

    @property
    def class_names(self) -> dict[int, str]:
        return self._class_names

    def _infer(self, frame: np.ndarray):
        """Run the network on one frame and return the Ultralytics result."""
        return self._model.predict(
            frame,
            conf=self.config.confidence,
            iou=self.config.iou,
            imgsz=self.config.imgsz,
            classes=self._class_ids,
            device=self.device,
            verbose=False,
        )[0]

    def predict(self, frame: np.ndarray) -> sv.Detections:
        detections = sv.Detections.from_ultralytics(self._infer(frame))
        if self.config.duplicate_iou is not None:
            detections = drop_duplicates(detections, self.config.duplicate_iou)
        return detections
