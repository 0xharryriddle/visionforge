"""Opt-in tiled inference for small animals (``model.backend: yolo-seg-tiled``).

A nano model at 640 px sees a 1280x720 frame shrunk by half, so a sheep 40 px long becomes
20 px and is often missed. ``supervision.InferenceSlicer`` cuts the frame into overlapping
640 px tiles, runs the normal ``yolo-seg`` backend on each tile at full resolution, moves the
boxes and masks back to frame coordinates and merges them with non-max suppression.

By default the whole frame is also segmented once (``full_frame: true``) so that large animals
that span several tiles keep one whole mask; tile fragments lying inside a whole-frame mask are
removed by an IOS (intersection over the smaller area) suppression.

It costs one model call per tile (6 tiles plus the full frame for 1280x720, roughly 7-13x the
CPU time), so it is *not* the default: use it for elevated/drone footage of small animals, not
for close-up cattle (see the README for measurements). Options, under ``model.options``::

    slice: 640          # tile size in pixels
    overlap: 160        # overlap between neighbouring tiles in pixels
    full_frame: true    # also segment the whole frame and merge
    merge_ios: 0.6      # drop the less confident of two masks overlapping by more than this IOS

Importing this module registers the backend; ``pipeline.py`` imports it.
"""

from __future__ import annotations

import numpy as np
import supervision as sv

from core.config import ModelConfig
from core.models import register_backend
from core.models.yolo_seg import YoloSegmenter

DEFAULTS = {"slice": 640, "overlap": 160, "full_frame": True, "merge_ios": 0.6}


@register_backend("yolo-seg-tiled")
class TiledYoloSegmenter(YoloSegmenter):
    """``yolo-seg`` run on overlapping tiles (plus, optionally, the whole frame)."""

    known_options = frozenset(DEFAULTS)

    def __init__(self, config: ModelConfig) -> None:
        unknown = sorted(set(config.options) - set(DEFAULTS))
        if unknown:
            raise ValueError(f"Unknown yolo-seg-tiled options {unknown}; known: {sorted(DEFAULTS)}")
        super().__init__(config)
        options = {**DEFAULTS, **config.options}
        self.full_frame = bool(options["full_frame"])
        self.merge_ios = float(options["merge_ios"])
        self._slicer = sv.InferenceSlicer(
            callback=self._predict_tile,
            slice_wh=int(options["slice"]),
            overlap_wh=int(options["overlap"]),
            overlap_filter="non_max_suppression",
            iou_threshold=self.merge_ios,
            overlap_metric="IOS",  # a cut-off half of an animal lies *inside* the whole one
        )

    def _predict_tile(self, tile: np.ndarray) -> sv.Detections:
        return YoloSegmenter.predict(self, tile)

    def predict(self, frame: np.ndarray) -> sv.Detections:
        detections = self._slicer(frame)
        detections.metadata = {}  # the slicer attaches the source frame; do not keep it alive
        if self.full_frame:
            whole = YoloSegmenter.predict(self, frame)
            whole.metadata = {}
            detections = sv.Detections.merge([whole, detections])
            if len(detections) > 1:
                # Box overlap: mask NMS at frame resolution would cost more than a model call.
                detections = detections.with_nms(
                    threshold=self.merge_ios, class_agnostic=True, overlap_metric="IOS",
                    overlap_on="box",
                )
        return detections
