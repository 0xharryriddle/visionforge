"""Multi-object tracking: ByteTrack plus a per-track class vote.

ByteTrack comes from Roboflow's ``trackers`` package - the maintained home of the tracker
that used to ship as ``supervision.ByteTrack`` (removed in supervision 0.31). It consumes and
returns ``sv.Detections``, so it slots between any :class:`~core.models.Segmenter` and the
supervision zones/annotators.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import supervision as sv

from core.config import TrackerConfig

_INDEX = "_visionforge_index"  # carries each detection's original position through the tracker


class ClassVoter:
    """Gives each track one stable class: the confidence-weighted majority so far.

    A small detector often flips between similar classes (car/truck) from frame to frame;
    voting keeps labels and per-class counts consistent for the lifetime of a track.
    """

    def __init__(self) -> None:
        self._votes: dict[int, dict[int, float]] = defaultdict(lambda: defaultdict(float))

    def update(self, detections: sv.Detections) -> np.ndarray:
        """Record this frame's classes and return the voted class id per detection."""
        confidences = detections.confidence
        voted = np.empty(len(detections), dtype=int)
        for index, (tracker_id, class_id) in enumerate(
            zip(detections.tracker_id, detections.class_id, strict=True)
        ):
            weight = 1.0 if confidences is None else float(confidences[index])
            votes = self._votes[int(tracker_id)]
            votes[int(class_id)] += weight
            voted[index] = max(votes, key=votes.get)
        return voted

    def reset(self) -> None:
        self._votes.clear()


def _none_of(detections: sv.Detections) -> sv.Detections:
    """An empty result that still has the per-object ``data`` keys of ``detections``
    (keypoints, tags ...), each with zero rows, so callers can read them without a check."""
    empty = sv.Detections.empty()
    empty.data = {key: np.asarray(value)[:0] for key, value in detections.data.items()}
    return empty


class Tracker:
    """ByteTrack wrapper.

    :meth:`update` returns only confirmed tracks: every returned detection has a
    non-negative ``tracker_id``; masks, confidences and other fields are carried over.
    """

    def __init__(self, fps: float, config: TrackerConfig | None = None) -> None:
        from trackers import ByteTrackTracker

        self.config = config or TrackerConfig()
        self._tracker = ByteTrackTracker(
            lost_track_buffer=self.config.lost_track_buffer,
            frame_rate=fps,
            track_activation_threshold=self.config.track_activation_threshold,
            minimum_consecutive_frames=self.config.minimum_consecutive_frames,
            minimum_iou_threshold=self.config.minimum_iou_threshold,
            high_conf_det_threshold=self.config.high_conf_det_threshold,
        )
        self._voter = ClassVoter() if self.config.stabilize_class else None

    def update(self, detections: sv.Detections) -> sv.Detections:
        """Assign track ids to one frame of detections."""
        if len(detections) == 0:
            self._tracker.update(detections)  # still ages the existing tracks
            return _none_of(detections)

        # ByteTrack only needs boxes and scores. Tracking a mask-free view and selecting from
        # the original once avoids copying every full-resolution mask twice per frame.
        slim = sv.Detections(
            xyxy=detections.xyxy,
            confidence=detections.confidence,
            class_id=detections.class_id,
            data={_INDEX: np.arange(len(detections))},
        )
        matched = self._tracker.update(slim)
        if matched.tracker_id is None or len(matched) == 0:
            return _none_of(detections)
        confirmed = matched.tracker_id >= 0
        tracked = detections[matched.data[_INDEX][confirmed]]
        tracked.tracker_id = matched.tracker_id[confirmed]
        if self._voter is not None and len(tracked) > 0 and tracked.class_id is not None:
            tracked.class_id = self._voter.update(tracked)
        return tracked

    def reset(self) -> None:
        """Forget all tracks; call when switching to another video."""
        self._tracker.reset()
        if self._voter is not None:
            self._voter.reset()
