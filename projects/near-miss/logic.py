"""Post-encroachment time at a roundabout - the model-free part that decides the numbers.

Vocabulary:

* **conflict area** - a named polygon where the traffic entering from one arm and the traffic
  already circulating share road (the merge patch just past the give-way line). Each one has
  an **approach**: a second polygon over that arm's inbound lane, before the give-way line.
* **visit** - a run of frames in which a vehicle's rotated box overlaps a conflict area. Runs
  shorter than ``min_frames`` are dropped (a box grazing a corner); a vehicle that drops out
  for at most ``merge_frames`` frames (the detector blinked) continues the same visit.
* **role** of a visit - **entering** when the centre of the vehicle's box was in that area's
  approach at some point in the ``lookback_frames`` before the visit started, or during the
  visit (a track that begins with the car already touching the area); **circulating** when
  it was seen for at least ``min_history_frames`` frames before the visit, all of them
  outside the approach. Otherwise (the track began at the area, outside the approach) the
  role is ``unknown`` and the visit takes part in no interaction. Deciding such visits from
  the direction of motion was tried and dropped: where an entering lane joins the circle
  at a shallow angle (the south arm of the sample) both streams cross the area in nearly
  the same direction, and it produced a false near miss.
* **interaction** - each visit by one stream (entering or circulating) is paired with the
  visit of the *other* stream that left the area last before this one arrived. Its
  **post-encroachment time (PET)** is the time from the last frame the first vehicle touched
  the area to the first frame the second one did: ``(second.first_frame -
  first.last_frame) / fps``. Zero or less means both were in the area at once (the area is
  bigger than one car). Pairs further apart than ``window_frames`` are separate traffic, not
  an interaction.
* **near miss** - an interaction with PET under the threshold (1 s by default).

Every quantity uses frame indices, so it stays right on a live source where frames are
skipped. Everything here is plain numpy/OpenCV and unit-tested without a model
(``tests/test_near_miss.py``).
"""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field

import cv2
import numpy as np
import supervision as sv
from supervision.config import ORIENTED_BOX_COORDINATES

CORNERS = ORIENTED_BOX_COORDINATES
"""Key of ``sv.Detections.data`` holding the ``(N, 4, 2)`` rotated-box corners."""

ENTERING = "entering"
CIRCULATING = "circulating"
UNKNOWN = "unknown"
PENDING = "pending"
"""Role not decided yet: the vehicle was seen too briefly before the visit. It becomes
entering if the vehicle's centre enters the approach during the visit, else unknown when the
visit closes."""
ROLES = (ENTERING, CIRCULATING, UNKNOWN)


def seconds_to_frames(seconds: float, fps: float) -> int:
    """A duration as a whole number of frames (rounded, never negative)."""
    return max(0, round(seconds * fps))


# --- rotated boxes (copied from projects/aerial-counting/logic.py; projects do not import
# --- each other) ---------------------------------------------------------------------------


def order_corners(corners: np.ndarray) -> np.ndarray:
    """Corners ``(..., 4, 2)`` sorted counter-clockwise around their centre, so consecutive
    points share a side whatever order they came in."""
    corners = np.asarray(corners, dtype=float)
    centre = corners.mean(axis=-2, keepdims=True)
    angles = np.arctan2(corners[..., 1] - centre[..., 1], corners[..., 0] - centre[..., 0])
    order = np.argsort(angles, axis=-1)
    return np.take_along_axis(corners, order[..., None], axis=-2)


def polygon_area(corners: np.ndarray) -> np.ndarray:
    """Area of each box ``(N, 4, 2)`` (shoelace formula on the ordered corners)."""
    boxes = order_corners(np.asarray(corners, dtype=float).reshape(-1, 4, 2))
    x, y = boxes[..., 0], boxes[..., 1]
    return 0.5 * np.abs(np.sum(x * np.roll(y, -1, axis=1) - np.roll(x, -1, axis=1) * y, axis=1))


def rotated_iou(a: np.ndarray, b: np.ndarray) -> float:
    """Intersection over union of two rotated boxes ``(4, 2)``."""
    a = order_corners(a).astype(np.float32)
    b = order_corners(b).astype(np.float32)
    area_a, area_b = float(polygon_area(a)[0]), float(polygon_area(b)[0])
    if area_a <= 0 or area_b <= 0:
        return 0.0
    inter, _ = cv2.intersectConvexConvex(a, b)
    inter = max(0.0, float(inter))
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def drop_rotated_duplicates(detections: sv.Detections, iou_threshold: float) -> sv.Detections:
    """Class-agnostic suppression on rotated boxes: keep the most confident of each group of
    boxes overlapping by more than ``iou_threshold``. Order of survivors is preserved.

    YOLO26 checkpoints are end-to-end (no NMS at inference), and now and then the same vehicle
    comes out twice, once per class ("small vehicle" and "large vehicle").
    """
    if len(detections) < 2 or CORNERS not in detections.data:
        return detections
    corners = np.asarray(detections.data[CORNERS], dtype=float)
    confidence = detections.confidence
    order = np.arange(len(detections)) if confidence is None else np.argsort(-confidence)
    envelope_iou = sv.box_iou_batch(detections.xyxy, detections.xyxy)
    kept: list[int] = []
    for index in order:
        if all(envelope_iou[index, other] == 0
               or rotated_iou(corners[index], corners[other]) <= iou_threshold
               for other in kept):
            kept.append(int(index))
    if len(kept) == len(detections):
        return detections
    return detections[np.array(sorted(kept))]


# --- conflict areas -----------------------------------------------------------------------


class ConflictArea:
    """One conflict area (``zone``) and the approach lane that feeds it, in pixels.

    The zone may be any simple polygon. Convex zones (the usual case) are intersected with
    the rotated boxes exactly; a concave one is rasterised once and boxes are counted in
    whole pixels.
    """

    def __init__(self, name: str, zone: np.ndarray, approach: np.ndarray) -> None:
        self.name = name
        self.zone = np.asarray(zone, dtype=np.float32).reshape(-1, 2)
        self.approach = np.asarray(approach, dtype=np.float32).reshape(-1, 2)
        for label, polygon in (("zone", self.zone), ("approach", self.approach)):
            if len(polygon) < 3:
                raise ValueError(f"conflict area {name!r}: the {label} needs at least 3 points")
        self.convex = bool(cv2.isContourConvex(self.zone.reshape(-1, 1, 2)))
        self._mask: np.ndarray | None = None
        self._origin = np.zeros(2, dtype=np.int32)
        if not self.convex:
            x0, y0 = np.floor(self.zone.min(axis=0)).astype(int) - 1
            x1, y1 = np.ceil(self.zone.max(axis=0)).astype(int) + 1
            self._origin = np.array([x0, y0], dtype=np.int32)
            self._mask = np.zeros((y1 - y0 + 1, x1 - x0 + 1), dtype=np.uint8)
            cv2.fillPoly(self._mask, [np.rint(self.zone - self._origin).astype(np.int32)], 1)

    def overlap(self, corners: np.ndarray) -> float:
        """Area (pixels) of one rotated box ``(4, 2)`` that lies inside the zone."""
        box = order_corners(np.asarray(corners, dtype=float).reshape(4, 2))
        if self._mask is None:
            area, _ = cv2.intersectConvexConvex(box.astype(np.float32), self.zone)
            return max(0.0, float(area))
        canvas = np.zeros_like(self._mask)
        cv2.fillConvexPoly(canvas, np.rint(box - self._origin).astype(np.int32), 1)
        return float(np.count_nonzero(canvas & self._mask))

    def in_approach(self, point: Sequence[float]) -> bool:
        return cv2.pointPolygonTest(self.approach, (float(point[0]), float(point[1])),
                                    False) >= 0


# --- visits and interactions --------------------------------------------------------------


@dataclass
class Visit:
    """One vehicle's stay in one conflict area."""

    area: int
    track_id: int
    first_frame: int
    last_frame: int
    frames: int = 1
    role: str = PENDING
    decided_by: str = ""
    """``approach`` or ``history``: which rule gave the role (empty while pending or
    unknown)."""
    first_centre: tuple[float, float] = (0.0, 0.0)
    last_centre: tuple[float, float] = (0.0, 0.0)
    open: bool = True

    @property
    def key(self) -> tuple[int, int, int]:
        return self.area, self.track_id, self.first_frame


@dataclass(frozen=True)
class Interaction:
    """A visit of one stream (``second``) and the last visit of the other stream to have left
    the same area before it arrived (``first``)."""

    area: int
    first: Visit
    second: Visit
    pet_frames: int
    fps: float

    @property
    def pet_s(self) -> float:
        return self.pet_frames / self.fps

    @property
    def key(self) -> tuple:
        return self.first.key, self.second.key

    @property
    def settled(self) -> bool:
        """Both ends are final: the first vehicle has left for good, so its last frame (and
        the PET) can no longer change."""
        return not self.first.open


@dataclass
class _Track:
    """Recent positions of one tracked vehicle: ``(frame, centre_x, centre_y, corners)``."""

    samples: deque = field(default_factory=deque)
    first_frame: int = 0
    last_frame: int = 0


class PetAnalyser:
    """Conflict-area visits of tracked vehicles and the interactions between the two streams.

    Feed it one frame at a time with :meth:`update`; read :meth:`interactions` at any time
    (open visits count with their provisional last frame) and call :meth:`close` at the end.

    Args:
        areas: The conflict areas.
        fps: Frame rate of the source.
        min_frames: Frames in an area before a visit counts.
        merge_frames: A vehicle back in the area within this many frames continues its visit.
        min_overlap: Fraction of the box area that must be inside the zone (0 = any overlap
            of at least one square pixel).
        lookback_frames: How far back the approach test looks before a visit starts.
        min_history_frames: Frames a vehicle must have been seen before a visit for its
            absence from the approach to make it circulating.
        window_frames: Pairs whose PET is longer than this are not interactions.
        keep_frames: How long a vehicle's positions are kept after it was last seen.
    """

    def __init__(self, areas: Sequence[ConflictArea], fps: float, *, min_frames: int = 3,
                 merge_frames: int = 6, min_overlap: float = 0.0, lookback_frames: int = 90,
                 min_history_frames: int = 6, window_frames: int = 90,
                 keep_frames: int = 150) -> None:
        if not areas:
            raise ValueError("at least one conflict area is needed")
        names = [area.name for area in areas]
        if len(set(names)) != len(names):
            raise ValueError(f"conflict area names must be unique, got {names}")
        if fps <= 0:
            raise ValueError("fps must be positive")
        self.areas = list(areas)
        self.fps = fps
        self.min_frames = max(1, min_frames)
        self.merge_frames = max(0, merge_frames)
        self.min_overlap = min_overlap
        self.lookback_frames = lookback_frames
        self.min_history_frames = min_history_frames
        self.window_frames = window_frames
        self.keep_frames = max(keep_frames, lookback_frames)
        self.tracks: dict[int, _Track] = {}
        self.open_visits: dict[tuple[int, int], Visit] = {}  # (area, track) -> visit
        self.visits: list[Visit] = []  # every visit that counts (open ones included)
        self.dropped = 0  # runs shorter than min_frames
        self.frame = -1

    # -- per frame --

    def update(self, frame: int, track_ids: Sequence[int], corners: np.ndarray) -> list[int]:
        """Feed one frame: tracker ids and ``(N, 4, 2)`` rotated corners. Returns, for each
        vehicle, the index of the area it is in (``-1`` for none; the largest overlap wins)."""
        self.frame = frame
        corners = np.asarray(corners, dtype=float).reshape(-1, 4, 2)
        if len(track_ids) != len(corners):
            raise ValueError(f"{len(track_ids)} ids but {len(corners)} boxes")
        inside: list[int] = []
        seen: set[tuple[int, int]] = set()
        box_areas = polygon_area(corners) if len(corners) else np.zeros(0)
        for row, track_id in enumerate(int(t) for t in track_ids):
            box = corners[row]
            centre = box.mean(axis=0)
            best, best_area = -1, 0.0
            needed = max(1.0, self.min_overlap * float(box_areas[row]))
            for index, area in enumerate(self.areas):
                overlap = area.overlap(box)
                if overlap >= needed and overlap > best_area:
                    best, best_area = index, overlap
                self._remember(track_id, frame, centre, box)
            if best >= 0:
                self._extend(best, track_id, frame, (float(centre[0]), float(centre[1])))
                seen.add((best, track_id))
            inside.append(best)
        for key, visit in list(self.open_visits.items()):
            if key not in seen and frame - visit.last_frame > self.merge_frames:
                self._close(key)
        self._forget(frame)
        return inside

    def _remember(self, track_id: int, frame: int, centre: np.ndarray, box: np.ndarray) -> None:
        track = self.tracks.get(track_id)
        if track is None:
            track = self.tracks[track_id] = _Track(first_frame=frame)
        track.samples.append((frame, float(centre[0]), float(centre[1]), box.copy()))
        track.last_frame = frame
        while track.samples and track.samples[0][0] < frame - self.keep_frames:
            track.samples.popleft()

    def _forget(self, frame: int) -> None:
        stale = [t for t, track in self.tracks.items()
                 if frame - track.last_frame > self.keep_frames]
        for track_id in stale:
            del self.tracks[track_id]

    def _extend(self, area: int, track_id: int, frame: int, centre: tuple[float, float]) -> None:
        key = (area, track_id)
        visit = self.open_visits.get(key)
        if visit is not None and frame - visit.last_frame <= self.merge_frames + 1:
            visit.last_frame = frame
            visit.frames += 1
            visit.last_centre = centre
            if visit.role == PENDING and self.areas[area].in_approach(centre):
                visit.role, visit.decided_by = ENTERING, "approach"
            if visit.frames == self.min_frames:
                self.visits.append(visit)
            return
        if visit is not None:
            self._close(key)
        visit = Visit(area, track_id, frame, frame, first_centre=centre, last_centre=centre)
        self._decide_by_history(visit)
        self.open_visits[key] = visit
        if self.min_frames == 1:
            self.visits.append(visit)

    def _close(self, key: tuple[int, int]) -> None:
        visit = self.open_visits.pop(key)
        visit.open = False
        if visit.frames < self.min_frames:
            self.dropped += 1
            return
        if visit.role == PENDING:
            visit.role = UNKNOWN

    def close(self) -> None:
        """End of the video: close every open visit."""
        for key in list(self.open_visits):
            self._close(key)

    # -- roles --

    def _decide_by_history(self, visit: Visit) -> None:
        track = self.tracks.get(visit.track_id)
        history = [] if track is None else [
            s for s in track.samples
            if visit.first_frame - self.lookback_frames <= s[0] <= visit.first_frame]
        area = self.areas[visit.area]
        if any(area.in_approach((x, y)) for _, x, y, _ in history):
            visit.role, visit.decided_by = ENTERING, "approach"
        elif len(history) > self.min_history_frames:  # the visit's own first frame is in
            visit.role, visit.decided_by = CIRCULATING, "history"

    def role_of(self, track_id: int) -> str | None:
        """Role of the vehicle's latest visit (any area), ``None`` before its first visit."""
        latest = None
        for visit in reversed(self.visits):
            if visit.track_id == track_id:
                latest = visit
                break
        for (_, track), visit in self.open_visits.items():
            if track == track_id and (latest is None or visit.first_frame > latest.first_frame):
                latest = visit
        return None if latest is None else latest.role

    def corners_at(self, track_id: int, frame: int) -> np.ndarray | None:
        """The vehicle's rotated box at ``frame`` (or the nearest frame kept), if known."""
        track = self.tracks.get(track_id)
        if track is None or not track.samples:
            return None
        nearest = min(track.samples, key=lambda s: abs(s[0] - frame))
        return nearest[3] if abs(nearest[0] - frame) <= self.merge_frames + 1 else None

    # -- results --

    def interactions(self) -> list[Interaction]:
        """Every interaction so far, in order of the second vehicle's arrival."""
        result = []
        known = [v for v in self.visits if v.role in (ENTERING, CIRCULATING)]
        by_area: dict[int, list[Visit]] = {}
        for visit in known:
            by_area.setdefault(visit.area, []).append(visit)
        for area, visits in by_area.items():
            for second in visits:
                candidates = [v for v in visits
                              if v.role != second.role and v.track_id != second.track_id
                              and v.first_frame < second.first_frame]
                if not candidates:
                    continue
                first = max(candidates, key=lambda v: (v.last_frame, v.first_frame))
                pet = second.first_frame - first.last_frame
                if pet <= self.window_frames:
                    result.append(Interaction(area, first, second, pet, self.fps))
        result.sort(key=lambda i: (i.second.first_frame, i.area))
        return result


def near_misses(interactions: Sequence[Interaction], threshold_s: float) -> list[Interaction]:
    """Interactions with PET under ``threshold_s``, smallest PET first (ties: earliest)."""
    flagged = [i for i in interactions if i.pet_s < threshold_s]
    return sorted(flagged, key=lambda i: (i.pet_frames, i.second.first_frame))


def area_rows(analyser: PetAnalyser, interactions: Sequence[Interaction],
              threshold_s: float) -> list[dict]:
    """One row per conflict area plus ALL: visits by role, interactions, near misses, PETs."""
    rows = []
    groups: list[tuple[str, int | None]] = [(a.name, i) for i, a in enumerate(analyser.areas)]
    groups.append(("ALL", None))
    for name, index in groups:
        visits = [v for v in analyser.visits if index is None or v.area == index]
        mine = [i for i in interactions if index is None or i.area == index]
        pets = [i.pet_s for i in mine]
        rows.append({
            "area": name,
            "entering": sum(v.role == ENTERING for v in visits),
            "circulating": sum(v.role == CIRCULATING for v in visits),
            "unknown": sum(v.role in (UNKNOWN, PENDING) for v in visits),
            "interactions": len(mine),
            "near_misses": sum(p < threshold_s for p in pets),
            "min_pet_s": round(min(pets), 2) if pets else "",
            "median_pet_s": round(float(np.median(pets)), 2) if pets else "",
        })
    return rows
