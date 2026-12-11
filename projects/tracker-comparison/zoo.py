"""Every tracker of Roboflow's ``trackers`` package behind the shape of ``core.tracking.Tracker``.

``core.tracking.Tracker`` wraps ByteTrack only. :class:`ComparedTracker` wraps any of the six
trackers the package exports (SORT, ByteTrack, OC-SORT, BoT-SORT, C-BIoU, McByte) the same way:
``update(detections) -> detections`` that keeps only confirmed tracks, with every returned row
taken from the input (masks, confidences and ``data`` stay aligned) and a per-track class vote.

Two settings per tracker:

* ``defaults`` - the library's own constructor defaults (only ``frame_rate`` is set);
* ``matched`` - the parameters that mean the same thing as a ``core.config.TrackerConfig``
  field are set from it, the rest stay at the library default (see :func:`tracker_kwargs`).

ReID (BoT-SORT's ``reid_model``) and McByte's SAM/Cutie mask manager stay off: both need extra
model weights. Not named ``trackers.py``: that would shadow the package.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import supervision as sv

from core.config import TrackerConfig
from core.tracking import ClassVoter

TrackerKind = Literal["bytetrack", "sort", "ocsort", "botsort", "cbiou", "mcbyte"]
Settings = Literal["matched", "defaults"]

KINDS: tuple[TrackerKind, ...] = ("bytetrack", "sort", "ocsort", "botsort", "cbiou", "mcbyte")
LABELS: dict[str, str] = {
    "bytetrack": "ByteTrack", "sort": "SORT", "ocsort": "OC-SORT", "botsort": "BoT-SORT",
    "cbiou": "C-BIoU", "mcbyte": "McByte",
}
_CLASSES = {
    "bytetrack": "ByteTrackTracker", "sort": "SORTTracker", "ocsort": "OCSORTTracker",
    "botsort": "BoTSORTTracker", "cbiou": "CBIoUTracker", "mcbyte": "McByteTracker",
}
_INDEX = "_tracker_comparison_index"  # each detection's row in the input, carried through


@dataclass(frozen=True)
class Mapping:
    """How the ``TrackerConfig`` fields map onto one tracker's constructor."""

    activation: str | None
    """Parameter for ``track_activation_threshold`` (minimum confidence to start a track)."""
    high_conf: str | None
    """Parameter for ``high_conf_det_threshold`` (two-stage split), if the tracker has one."""
    min_iou: str | None
    """Parameter for ``minimum_iou_threshold`` (plain IoU needed to match), if one means that."""
    first_frame_flag: bool
    """Has ``instant_first_frame_activation`` (set to False when matched: ByteTrack has none)."""
    no_counterpart: tuple[str, ...]
    """Parameters of this tracker that no ``TrackerConfig`` field corresponds to."""


MAPPINGS: dict[str, Mapping] = {
    "bytetrack": Mapping("track_activation_threshold", "high_conf_det_threshold",
                         "minimum_iou_threshold", False, ()),
    "sort": Mapping("track_activation_threshold", None, "minimum_iou_threshold", False, ()),
    # OC-SORT has no separate activation threshold: detections below high_conf_det_threshold
    # are dropped entirely (no low-score stage), the rest may start tracks.
    "ocsort": Mapping("high_conf_det_threshold", None, "minimum_iou_threshold", False,
                      ("direction_consistency_weight", "delta_t")),
    # The BoT-SORT family matches on IoU x score in three stages, not on one plain IoU.
    "botsort": Mapping("track_activation_threshold", "high_conf_det_threshold", None, True,
                       ("minimum_iou_threshold_first_assoc", "minimum_iou_threshold_second_assoc",
                        "minimum_iou_threshold_unconfirmed_assoc", "enable_cmc")),
    "cbiou": Mapping("track_activation_threshold", "high_conf_det_threshold", None, True,
                     ("minimum_iou_threshold_first_assoc", "minimum_iou_threshold_second_assoc",
                      "minimum_iou_threshold_unconfirmed_assoc", "buffer_ratio_first",
                      "buffer_ratio_second")),
    "mcbyte": Mapping("track_activation_threshold", "high_conf_det_threshold", None, True,
                      ("minimum_iou_threshold_first_assoc", "minimum_iou_threshold_second_assoc",
                       "minimum_iou_threshold_unconfirmed_assoc", "enable_cmc")),
}
"""Shared by every tracker and always matched: ``lost_track_buffer`` and
``minimum_consecutive_frames``."""


def tracker_class(kind: str) -> type:
    """The ``trackers`` class for ``kind``."""
    import trackers

    if kind not in _CLASSES:
        raise ValueError(f"Unknown tracker {kind!r}. Choose from {list(KINDS)}")
    return getattr(trackers, _CLASSES[kind])


def tracker_kwargs(kind: str, fps: float, settings: Settings,
                   config: TrackerConfig | None = None) -> dict[str, Any]:
    """Constructor arguments of ``kind`` for ``settings``.

    ``defaults`` only sets ``frame_rate``. ``matched`` also copies the ``TrackerConfig`` values
    whose meaning the tracker shares (:data:`MAPPINGS`)."""
    if kind not in MAPPINGS:
        raise ValueError(f"Unknown tracker {kind!r}. Choose from {list(KINDS)}")
    kwargs: dict[str, Any] = {"frame_rate": float(fps)}
    if settings == "defaults":
        return kwargs
    if settings != "matched":
        raise ValueError(f"settings must be 'matched' or 'defaults', got {settings!r}")
    config = config or TrackerConfig()
    mapping = MAPPINGS[kind]
    kwargs["lost_track_buffer"] = config.lost_track_buffer
    kwargs["minimum_consecutive_frames"] = config.minimum_consecutive_frames
    if mapping.activation:
        kwargs[mapping.activation] = config.track_activation_threshold
    if mapping.high_conf:
        kwargs[mapping.high_conf] = config.high_conf_det_threshold
    if mapping.min_iou:
        kwargs[mapping.min_iou] = config.minimum_iou_threshold
    if mapping.first_frame_flag:
        kwargs["instant_first_frame_activation"] = False
    return kwargs


def library_defaults(kind: str) -> dict[str, Any]:
    """The constructor defaults of ``kind`` that are plain numbers or flags (for the JSON)."""
    import inspect

    signature = inspect.signature(tracker_class(kind).__init__)
    return {name: parameter.default for name, parameter in signature.parameters.items()
            if isinstance(parameter.default, (bool, int, float, str))}


def _none_of(detections: sv.Detections) -> sv.Detections:
    """Zero rows that still carry the input's ``data`` keys (as ``core.tracking`` does)."""
    empty = sv.Detections.empty()
    empty.tracker_id = np.zeros(0, dtype=int)
    empty.data = {key: np.asarray(value)[:0] for key, value in detections.data.items()}
    return empty


class ComparedTracker:
    """One tracker of the package with the ``core.tracking.Tracker`` contract.

    :meth:`update` returns only confirmed tracks (``tracker_id >= 0``); masks, confidences
    and ``data`` are carried over row by row from the input, which is never modified.
    :attr:`last_ms` is the time of the library's own ``update`` call (the tracker only:
    camera-motion estimation included, the wrapper's bookkeeping not).
    """

    def __init__(self, kind: str, fps: float, settings: Settings = "matched",
                 config: TrackerConfig | None = None, *, stabilize_class: bool = True) -> None:
        self.kind = kind
        self.settings = settings
        self.kwargs = tracker_kwargs(kind, fps, settings, config)
        self._tracker = tracker_class(kind)(**self.kwargs)
        # Trackers with camera motion compensation need the frame; passing it to the others
        # makes them warn. CMC is on by default for BoT-SORT and McByte only.
        self.uses_frame = bool(getattr(self._tracker, "enable_cmc", False)
                               and getattr(self._tracker, "cmc", None) is not None)
        self._voter = ClassVoter() if stabilize_class else None
        self.last_ms = 0.0

    @property
    def label(self) -> str:
        return LABELS[self.kind]

    def update(self, detections: sv.Detections, frame: np.ndarray | None = None
               ) -> sv.Detections:
        """Assign track ids to one frame of detections (``frame``: BGR, used for CMC)."""
        # The tracker only sees boxes, scores and classes, plus each row's input position.
        slim = sv.Detections(
            xyxy=np.asarray(detections.xyxy, dtype=np.float32).reshape(-1, 4),
            confidence=detections.confidence,
            class_id=detections.class_id,
            data={_INDEX: np.arange(len(detections))},
        )
        started = time.perf_counter()
        if self.uses_frame:
            matched = self._tracker.update(slim, frame)
        else:
            matched = self._tracker.update(slim)
        self.last_ms = (time.perf_counter() - started) * 1000.0
        if len(detections) == 0 or matched.tracker_id is None or len(matched) == 0:
            return _none_of(detections)
        confirmed = matched.tracker_id >= 0
        tracked = detections[matched.data[_INDEX][confirmed]]
        tracked.tracker_id = np.asarray(matched.tracker_id[confirmed], dtype=int)
        if self._voter is not None and len(tracked) > 0 and tracked.class_id is not None:
            tracked.class_id = self._voter.update(tracked)
        return tracked

    def reset(self) -> None:
        self._tracker.reset()
        if self._voter is not None:
            self._voter.reset()
        self.last_ms = 0.0
