"""Zone membership and dwell-time bookkeeping - the model-free part that decides the numbers.

Vocabulary:

* **anchor** - the single point of a person's box tested against a zone. ``bottom_center``
  (the feet) is the default: a zone drawn on the floor then means "standing here", whatever
  the person's height or how much of the body overlaps a neighbouring zone.
* **visit** - one continuous stay of one track in one zone, from the first frame its anchor is
  inside to the last. Gaps of at most ``grace_frames`` (a detection dropout, a step outside the
  edge) do not end a visit; a longer absence does, and a return starts a new visit.
* **dwell** - the length of a visit: ``(exit_frame - enter_frame + 1) / fps`` seconds, so a gap
  bridged by the grace period counts as time spent in the zone.
* A visit shorter than ``min_dwell_frames`` is a pass-through: it is not reported as a visit
  and does not make its track a visitor (it is only tallied in ``short_visits``).
* **visitors** - distinct track ids with at least one reported visit. A tracker id switch
  therefore shows up as an extra visitor; see the README's limitations.

Everything here works on ``sv.Detections`` that already carry ``tracker_id`` and is unit-tested
on synthetic tracks (``tests/test_zone_dwell_time.py``).
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np
import supervision as sv

ANCHORS = {position.value.lower(): position for position in sv.Position}
"""Anchor names accepted in the config (``"bottom_center"``, ``"center"``, ...)."""


def seconds_to_frames(seconds: float, fps: float) -> int:
    """Convert a duration to a whole number of frames (rounded, never negative)."""
    return max(0, round(seconds * fps))


class Zone:
    """A named polygon that tells which detections stand inside it.

    Membership is ``supervision.PolygonZone``: a detection is inside when its ``anchor``
    point lies in the polygon (pixel coordinates). :meth:`contains` must be called exactly
    once per frame, as ``PolygonZone.trigger`` keeps per-frame state.
    """

    def __init__(self, name: str, polygon: np.ndarray, anchor: str = "bottom_center") -> None:
        if anchor not in ANCHORS:
            raise ValueError(f"Unknown anchor {anchor!r}. Choose from {sorted(ANCHORS)}")
        self.name = name
        self.polygon = np.asarray(polygon, dtype=np.int32).reshape(-1, 2)
        self.anchor = anchor
        self._zone = sv.PolygonZone(self.polygon, triggering_anchors=(ANCHORS[anchor],))

    def contains(self, detections: sv.Detections) -> np.ndarray:
        """Boolean array: which detections have their anchor inside the polygon."""
        if len(detections) == 0:
            self._zone.trigger(sv.Detections.empty())
            return np.zeros(0, dtype=bool)
        return self._zone.trigger(detections)


@dataclass
class Visit:
    """One stay of one track in one zone. Frames are 0-based video frame indices."""

    tracker_id: int
    zone: str
    enter_frame: int
    last_frame: int
    """Last frame on which the anchor was inside."""
    ongoing: bool = False
    """Still inside on the latest frame (at the end of a video: its dwell is a lower bound)."""

    @property
    def frames(self) -> int:
        return self.last_frame - self.enter_frame + 1

    def record(self, fps: float) -> dict:
        """JSON-ready description. Times are seconds from the start of the video;
        ``exit_time`` is the end of the last frame inside, so ``dwell = exit - enter``."""
        return {
            "tracker_id": self.tracker_id,
            "zone": self.zone,
            "enter_frame": self.enter_frame,
            "exit_frame": self.last_frame,
            "enter_time": round(self.enter_frame / fps, 2),
            "exit_time": round((self.last_frame + 1) / fps, 2),
            "dwell_seconds": round(self.frames / fps, 2),
            "in_progress_at_end": self.ongoing,
        }


class ZoneDwell:
    """Dwell bookkeeping for one zone.

    Feed it, once per frame, the tracker ids whose anchor is inside the zone (:meth:`update`).
    The read methods (:meth:`visits`, :meth:`stats`) are side-effect free and can be called on
    any frame; a visit still open is reported once it is long enough, flagged ``ongoing``
    when the track is inside on the latest frame.

    Args:
        name: Zone name, copied into every visit.
        fps: Video frame rate, to convert frames to seconds.
        grace_frames: Longest gap (frames not inside) that does not end a visit.
        min_dwell_frames: Shortest visit that is reported; shorter ones are pass-throughs.
    """

    def __init__(self, name: str, fps: float, grace_frames: int = 0,
                 min_dwell_frames: int = 1) -> None:
        if fps <= 0:
            raise ValueError("fps must be positive")
        self.name = name
        self.fps = fps
        self.grace_frames = max(0, int(grace_frames))
        self.min_dwell_frames = max(1, int(min_dwell_frames))
        self.open: dict[int, Visit] = {}
        self.closed: list[Visit] = []
        """Finished visits that reached ``min_dwell_frames``, in closing order."""
        self.short_visits = 0
        """Finished visits too short to report (people passing through)."""
        self.occupancy = 0
        """Tracks inside the zone on the last frame."""
        self.peak_occupancy = 0
        self._occupancy_sum = 0
        self._frames_seen = 0
        self._frame = -1

    def update(self, inside_ids: Iterable[int], frame_index: int) -> None:
        """Record which tracks are inside on ``frame_index`` (frame indices must increase)."""
        if frame_index <= self._frame:
            raise ValueError(f"frame_index must increase: got {frame_index} after {self._frame}")
        self._frame = frame_index
        inside = {int(tracker_id) for tracker_id in inside_ids}
        for tracker_id in inside:
            visit = self.open.get(tracker_id)
            if visit is None:
                self.open[tracker_id] = Visit(tracker_id, self.name, frame_index, frame_index)
            else:
                visit.last_frame = frame_index
        for tracker_id, visit in list(self.open.items()):
            if frame_index - visit.last_frame > self.grace_frames:
                self._close(tracker_id)
        self.occupancy = len(inside)
        self.peak_occupancy = max(self.peak_occupancy, self.occupancy)
        self._occupancy_sum += self.occupancy
        self._frames_seen += 1

    def _close(self, tracker_id: int) -> None:
        visit = self.open.pop(tracker_id)
        if visit.frames >= self.min_dwell_frames:
            self.closed.append(visit)
        else:
            self.short_visits += 1

    def current_dwell(self, tracker_id: int) -> float | None:
        """Seconds the track has spent in its current visit, or ``None`` when it has none."""
        visit = self.open.get(int(tracker_id))
        return None if visit is None else visit.frames / self.fps

    def visits(self) -> list[Visit]:
        """Reported visits so far: finished ones plus open ones already long enough."""
        ongoing = [
            Visit(visit.tracker_id, visit.zone, visit.enter_frame, visit.last_frame,
                  ongoing=visit.last_frame == self._frame)
            for visit in self.open.values()
            if visit.frames >= self.min_dwell_frames
        ]
        return sorted([*self.closed, *ongoing], key=lambda v: (v.enter_frame, v.tracker_id))

    def stats(self) -> dict:
        """Per-zone figures over the reported visits (seconds rounded to 0.1)."""
        visits = self.visits()
        dwell = [visit.frames / self.fps for visit in visits]
        return {
            "zone": self.name,
            "visitors": len({visit.tracker_id for visit in visits}),
            "visits": len(visits),
            "avg_dwell_s": round(float(np.mean(dwell)), 1) if dwell else 0.0,
            "max_dwell_s": round(max(dwell), 1) if dwell else 0.0,
            "total_dwell_s": round(float(sum(dwell)), 1),
            "peak_occupancy": self.peak_occupancy,
            "mean_occupancy": round(self._occupancy_sum / self._frames_seen, 2)
            if self._frames_seen else 0.0,
        }


class DwellAnalytics:
    """All zones of one camera: membership test plus dwell bookkeeping for each.

    Args:
        zones: ``(name, polygon_in_pixels)`` pairs; names must be unique.
        fps: Video frame rate.
        anchor: Box point tested against the polygons.
        grace_seconds: Gap that does not split a visit.
        min_dwell_seconds: Shortest stay reported as a visit.
    """

    def __init__(self, zones: Sequence[tuple[str, np.ndarray]], fps: float, *,
                 anchor: str = "bottom_center", grace_seconds: float = 1.0,
                 min_dwell_seconds: float = 1.0) -> None:
        names = [name for name, _ in zones]
        if not names:
            raise ValueError("at least one zone is needed")
        if len(set(names)) != len(names):
            raise ValueError(f"zone names must be unique, got {names}")
        self.fps = fps
        self.anchor = anchor
        self.grace_seconds = grace_seconds
        self.min_dwell_seconds = min_dwell_seconds
        self.zones = [Zone(name, polygon, anchor) for name, polygon in zones]
        grace = seconds_to_frames(grace_seconds, fps)
        min_dwell = max(1, seconds_to_frames(min_dwell_seconds, fps))
        self.dwell = {zone.name: ZoneDwell(zone.name, fps, grace, min_dwell)
                      for zone in self.zones}

    def update(self, detections: sv.Detections, frame_index: int) -> dict[str, np.ndarray]:
        """Feed one frame of tracked detections; return, per zone, who is inside."""
        if len(detections) and detections.tracker_id is None:
            raise ValueError("DwellAnalytics needs tracked detections (tracker_id set)")
        membership = {}
        for zone in self.zones:
            inside = zone.contains(detections)
            ids = detections.tracker_id[inside] if len(detections) else []
            self.dwell[zone.name].update(ids, frame_index)
            membership[zone.name] = inside
        return membership

    def table(self) -> list[dict]:
        """One row per zone, in config order."""
        return [self.dwell[zone.name].stats() for zone in self.zones]

    def visits(self) -> list[dict]:
        """Every reported visit in every zone, ordered by entry time."""
        visits = [visit for zone_dwell in self.dwell.values() for visit in zone_dwell.visits()]
        visits.sort(key=lambda v: (v.enter_frame, v.zone, v.tracker_id))
        return [visit.record(self.fps) for visit in visits]

    def summary(self) -> dict:
        return {
            "settings": {
                "anchor": self.anchor,
                "grace_seconds": self.grace_seconds,
                "min_dwell_seconds": self.min_dwell_seconds,
                "fps": round(self.fps, 3),
            },
            "zones": {
                zone.name: {
                    "polygon": zone.polygon.tolist(),
                    **{key: value for key, value in self.dwell[zone.name].stats().items()
                       if key != "zone"},
                    "short_visits_ignored": self.dwell[zone.name].short_visits,
                }
                for zone in self.zones
            },
            "visits": self.visits(),
        }
