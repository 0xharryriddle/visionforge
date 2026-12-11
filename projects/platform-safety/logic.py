"""Platform-edge safety: the model-free part that decides every number.

Vocabulary:

* **edge** and **safety line** - two polylines on the platform floor, drawn once per camera:
  the platform edge (where the floor ends above the track) and the painted safety line (or the
  inner side of the tactile strip). The **danger strip** is the polygon between them.
* **foot point** - the one point of a person tested against the geometry: the bottom-centre of
  the box (``box``) or the lowest part of the mask (``mask``). A person stands where their feet
  are; the head of someone standing well behind the line can be drawn over the strip.
* **status** of a foot point on one frame - ``beyond`` (inside the danger strip), ``behind``
  (on the platform, behind the line), ``ignored`` (on the track, inside the train, on another
  platform: not counted at all) or ``hidden`` (the feet are cut off by the frame or covered by
  someone standing in front: no evidence either way, the previous decision is kept).
* **event** - one stay of one person beyond the line, debounced: it starts after
  ``enter_frames`` of net evidence (back-dated to the first frame of that evidence) and ends
  after ``leave_frames`` of net evidence of the person being behind the line again (its end is
  the last frame seen beyond). A track that is lost while beyond keeps its event open for
  ``rejoin_frames``; a new track that appears beyond the line within ``rejoin_distance``
  pixels of where it was lost in that time continues the same event (the tracker gave the same
  person a new id).
* **train state** - ``none``, ``arriving``, ``standing`` or ``departing``, from two measured
  signals in the track zone (is a train there, is it moving) with hysteresis and minimum
  durations; every state change is back-dated to the first frame of the evidence for it.
* **kind** of an event - ``boarding`` when every frame of it falls while the train stands
  (people step over the line to get on and off), ``violation`` otherwise.

Everything here is plain numpy / OpenCV over arrays and ``sv.Detections`` and is unit-tested
without a model in ``tests/test_platform_safety.py``.
"""

from __future__ import annotations

import bisect
from collections.abc import Sequence
from dataclasses import dataclass, field

import cv2
import numpy as np
import supervision as sv

TRAIN_STATES = ("none", "arriving", "standing", "departing")
BEYOND, BEHIND, IGNORED, HIDDEN = "beyond", "behind", "ignored", "hidden"
STATUSES = (BEYOND, BEHIND, IGNORED, HIDDEN)


def seconds_to_frames(seconds: float, fps: float) -> int:
    """A duration as a whole number of frames, at least 1."""
    return max(1, round(seconds * fps))


# --- geometry --------------------------------------------------------------------------------


def polyline_distance(points: np.ndarray, polyline: np.ndarray) -> np.ndarray:
    """Distance (pixels) from each of ``points`` ``(N, 2)`` to the nearest segment of
    ``polyline`` ``(M, 2)``, ``M >= 2``."""
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    line = np.asarray(polyline, dtype=float).reshape(-1, 2)
    if len(line) < 2:
        raise ValueError("a polyline needs at least two points")
    starts, ends = line[:-1], line[1:]
    seg = ends - starts                                       # (S, 2)
    length2 = np.maximum((seg ** 2).sum(axis=1), 1e-12)       # (S,)
    rel = points[:, None, :] - starts[None, :, :]             # (N, S, 2)
    t = np.clip((rel * seg[None]).sum(axis=2) / length2, 0.0, 1.0)
    nearest = starts[None] + t[..., None] * seg[None]
    return np.sqrt(((points[:, None, :] - nearest) ** 2).sum(axis=2)).min(axis=1)


def points_in_polygon(points: np.ndarray, polygon: np.ndarray | None) -> np.ndarray:
    """Booleans: which points lie inside (or on the border of) ``polygon``."""
    points = np.asarray(points, dtype=np.float32).reshape(-1, 2)
    if polygon is None:
        return np.zeros(len(points), dtype=bool)
    contour = np.asarray(polygon, dtype=np.float32).reshape(-1, 1, 2)
    return np.array([cv2.pointPolygonTest(contour, (float(x), float(y)), False) >= 0
                     for x, y in points], dtype=bool)


class PlatformGeometry:
    """The camera's platform layout in pixels.

    Args:
        edge: Polyline of the platform edge, ``(M, 2)``.
        safety_line: Polyline of the safety line, ``(K, 2)``, drawn in the same direction as
            ``edge`` (both left to right, say); the danger strip is the polygon between them.
        track: Optional polygon of the track (and the train on it): foot points inside are
            ignored - people inside the train, reflections in its windows.
        platform: Optional polygon of the platform area that is watched: foot points outside
            it (another platform, the concourse) are ignored. The strip always counts.
        strip_width_m: Optional real width of the strip (edge to line, in metres), to turn
            how far someone got into the strip into a distance from the edge.
    """

    def __init__(self, edge: np.ndarray, safety_line: np.ndarray, *,
                 track: np.ndarray | None = None, platform: np.ndarray | None = None,
                 strip_width_m: float | None = None) -> None:
        self.edge = np.asarray(edge, dtype=float).reshape(-1, 2)
        self.safety_line = np.asarray(safety_line, dtype=float).reshape(-1, 2)
        if len(self.edge) < 2 or len(self.safety_line) < 2:
            raise ValueError("the edge and the safety line need at least two points each")
        self.strip = np.vstack([self.edge, self.safety_line[::-1]])
        self.track = None if track is None else np.asarray(track, dtype=float).reshape(-1, 2)
        self.platform = (None if platform is None
                         else np.asarray(platform, dtype=float).reshape(-1, 2))
        if strip_width_m is not None and strip_width_m <= 0:
            raise ValueError("strip_width_m must be positive")
        self.strip_width_m = strip_width_m

    def locate(self, points: np.ndarray) -> np.ndarray:
        """Status per foot point: ``beyond``, ``behind`` or ``ignored`` (never ``hidden``)."""
        points = np.asarray(points, dtype=float).reshape(-1, 2)
        status = np.full(len(points), BEHIND, dtype=object)
        if self.platform is not None:
            status[~points_in_polygon(points, self.platform)] = IGNORED
        status[points_in_polygon(points, self.track)] = IGNORED
        status[points_in_polygon(points, self.strip)] = BEYOND  # the strip wins any overlap
        return status

    def depth(self, points: np.ndarray) -> np.ndarray:
        """How far each point is into the strip: 0 on the safety line, 1 on the edge.

        ``d_line / (d_line + d_edge)``, the distances to the two polylines in pixels. Under
        perspective this is the local fraction of the strip's width, a fair measure as long as
        the strip is narrow compared with the distance to the camera. Points behind the line
        get 0.
        """
        points = np.asarray(points, dtype=float).reshape(-1, 2)
        if len(points) == 0:
            return np.zeros(0)
        to_line = polyline_distance(points, self.safety_line)
        to_edge = polyline_distance(points, self.edge)
        depth = to_line / np.maximum(to_line + to_edge, 1e-9)
        inside = points_in_polygon(points, self.strip)
        return np.where(inside, np.clip(depth, 0.0, 1.0), 0.0)

    def edge_distance_m(self, depth: float) -> float | None:
        """Distance from the edge in metres for a ``depth``, when the strip width is known."""
        if self.strip_width_m is None:
            return None
        return round((1.0 - float(depth)) * self.strip_width_m, 2)


def foot_points(detections: sv.Detections, method: str = "box",
                band: float = 0.04) -> np.ndarray:
    """``(N, 2)`` foot point per detection.

    ``box``: bottom-centre of the box. ``mask``: the lowest mask pixel row, at the mean x of
    the mask pixels in the bottom ``band`` (fraction of the box height) - the feet themselves
    rather than the middle of a box widened by a bag or an outstretched arm. Falls back to the
    box when there is no mask.
    """
    if method not in ("box", "mask"):
        raise ValueError(f"foot point method must be 'box' or 'mask', got {method!r}")
    boxes = np.asarray(detections.xyxy, dtype=float).reshape(-1, 4)
    points = np.column_stack([(boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3]])
    if method == "box" or detections.mask is None:
        return points
    for i, mask in enumerate(detections.mask):
        rows = np.flatnonzero(mask.any(axis=1))
        if len(rows) == 0:
            continue
        bottom = rows[-1]
        top_of_band = bottom - max(1, round(band * (boxes[i, 3] - boxes[i, 1])))
        ys, xs = np.nonzero(mask[max(0, top_of_band):bottom + 1])
        points[i] = (xs.mean(), bottom + 1)
    return points


def feet_hidden(detections: sv.Detections, points: np.ndarray, frame_height: int, *,
                bottom_margin: float = 3.0, front_margin: float = 0.05) -> np.ndarray:
    """Booleans: whose feet cannot be seen, so their foot point is not where they stand.

    * the box touches the bottom of the frame (within ``bottom_margin`` pixels): the feet are
      cut off;
    * the foot point lies inside the box of another person whose own box ends lower in the
      image by more than ``front_margin`` of this person's height - that person stands in front
      (closer to a camera that looks down at the platform) and may cover the feet.
    """
    boxes = np.asarray(detections.xyxy, dtype=float).reshape(-1, 4)
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    hidden = boxes[:, 3] >= frame_height - bottom_margin
    heights = boxes[:, 3] - boxes[:, 1]
    for i, (x, y) in enumerate(points):
        if hidden[i]:
            continue
        in_front = boxes[:, 3] > boxes[i, 3] + front_margin * heights[i]
        covers = ((boxes[:, 0] <= x) & (x <= boxes[:, 2]) & (boxes[:, 1] <= y)
                  & (y <= boxes[:, 3]))
        covers[i] = False
        hidden[i] = bool((in_front & covers).any())
    return hidden


# --- people beyond the line ------------------------------------------------------------------


@dataclass
class Event:
    """One stay of one person beyond the line. Frames are video frame indices."""

    event_id: int
    track_ids: list[int]
    start_frame: int
    last_frame: int
    """Last frame on which the person was seen beyond the line."""
    max_depth: float = 0.0
    """Furthest into the strip (0 = on the line, 1 = on the edge)."""
    deepest_point: tuple[float, float] | None = None
    closed: bool = False

    @property
    def frames(self) -> int:
        return self.last_frame - self.start_frame + 1


@dataclass
class _Track:
    first_seen: int
    last_seen: int
    beyond: bool = False
    evidence: int = 0
    streak_start: int | None = None
    pending_depth: float = 0.0
    pending_point: tuple[float, float] | None = None
    last_point: tuple[float, float] | None = None
    event: Event | None = None


class LineWatch:
    """Per-track debounce of the foot-point status and the log of events.

    Each track keeps a leaky evidence counter: a frame whose status disagrees with the track's
    current decision adds one, a frame that agrees takes one away, a ``hidden`` or ``ignored``
    frame changes nothing. The decision flips when the counter reaches ``enter_frames``
    (behind -> beyond: an event starts, back-dated to the first frame of that evidence) or
    ``leave_frames`` (beyond -> behind: the event ends on the last frame seen beyond). A box
    jittering across the line therefore makes at most one event.

    Args:
        fps: Video frame rate.
        enter_frames: Net frames beyond the line before an event starts.
        leave_frames: Net frames behind it again before the event ends.
        rejoin_frames: How long the event of a lost track stays open for a new track to
            continue it; after that it ends on its last frame seen beyond.
        rejoin_distance: Pixels between where the lost track was last seen and where the new
            one appears for them to count as the same person.
    """

    def __init__(self, fps: float, *, enter_frames: int = 1, leave_frames: int = 1,
                 rejoin_frames: int = 0, rejoin_distance: float = 0.0) -> None:
        if fps <= 0:
            raise ValueError("fps must be positive")
        self.fps = float(fps)
        self.enter_frames = max(1, int(enter_frames))
        self.leave_frames = max(1, int(leave_frames))
        self.rejoin_frames = max(0, int(rejoin_frames))
        self.rejoin_distance = float(rejoin_distance)
        self.tracks: dict[int, _Track] = {}
        self.events: list[Event] = []
        self.frame = -1

    def update(self, frame_index: int, track_ids: Sequence[int], statuses: Sequence[str],
               points: np.ndarray, depths: Sequence[float]) -> np.ndarray:
        """Feed one frame; return, per detection, whether it is beyond the line (debounced)."""
        if frame_index <= self.frame:
            raise ValueError(f"frame_index must increase: got {frame_index} after {self.frame}")
        self.frame = frame_index
        points = np.asarray(points, dtype=float).reshape(-1, 2)
        seen = set()
        for tracker_id, status, point, depth in zip(track_ids, statuses, points, depths,
                                                     strict=True):
            if status not in STATUSES:
                raise ValueError(f"unknown status {status!r}")
            tracker_id = int(tracker_id)
            seen.add(tracker_id)
            track = self.tracks.get(tracker_id)
            if track is None:
                track = self.tracks[tracker_id] = _Track(frame_index, frame_index)
            track.last_seen = frame_index
            self._observe(tracker_id, track, status, (float(point[0]), float(point[1])),
                          float(depth))
        self._expire_lost(seen)
        return np.array([self.tracks[int(t)].beyond for t in track_ids], dtype=bool)

    def _observe(self, tracker_id: int, track: _Track, status: str,
                 point: tuple[float, float], depth: float) -> None:
        if status == BEYOND:
            if track.beyond:
                track.evidence = max(0, track.evidence - 1)
                self._extend(track.event, track, point, depth)
                return
            if track.evidence == 0:
                track.streak_start = self.frame
                track.pending_depth, track.pending_point = 0.0, None
            track.evidence += 1
            if depth >= track.pending_depth or track.pending_point is None:
                track.pending_depth, track.pending_point = depth, point
            track.last_point = point
            if self._rejoin(tracker_id, track, point):
                return
            if track.evidence >= self.enter_frames:
                event = Event(len(self.events) + 1, [tracker_id], int(track.streak_start),
                              self.frame, track.pending_depth, track.pending_point)
                self.events.append(event)
                self._flip(track, beyond=True, event=event)
            return
        if status == BEHIND:
            track.last_point = point
            if not track.beyond:
                track.evidence = max(0, track.evidence - 1)
                if track.evidence == 0:
                    track.streak_start = None
                return
            track.evidence += 1
            if track.evidence >= self.leave_frames:
                track.event.closed = True
                self._flip(track, beyond=False, event=None)
        # hidden / ignored: no evidence either way

    @staticmethod
    def _flip(track: _Track, *, beyond: bool, event: Event | None) -> None:
        track.beyond, track.event = beyond, event
        track.evidence, track.streak_start = 0, None

    def _extend(self, event: Event, track: _Track, point: tuple[float, float],
                depth: float) -> None:
        event.last_frame = self.frame
        track.last_point = point
        if depth > event.max_depth or event.deepest_point is None:
            event.max_depth, event.deepest_point = depth, point

    def _rejoin(self, tracker_id: int, track: _Track, point: tuple[float, float]) -> bool:
        """A new track appearing beyond the line next to where a track with an open event was
        lost continues that event."""
        if self.rejoin_frames == 0 or self.frame - track.first_seen > self.enter_frames:
            return False
        best, best_distance = None, self.rejoin_distance
        for other_id, other in self.tracks.items():
            if (other_id == tracker_id or other.event is None or other.event.closed
                    or other.last_seen >= self.frame or other.last_point is None):
                continue
            distance = float(np.hypot(point[0] - other.last_point[0],
                                      point[1] - other.last_point[1]))
            if distance <= best_distance:
                best, best_distance = other, distance
        if best is None:
            return False
        event = best.event
        best.event, best.beyond = None, False
        event.track_ids.append(tracker_id)
        self._flip(track, beyond=True, event=event)
        self._extend(event, track, point, track.pending_depth)
        return True

    def _expire_lost(self, seen: set[int]) -> None:
        """Close the events of tracks lost for longer than the rejoin window."""
        for tracker_id, track in self.tracks.items():
            if tracker_id in seen or track.event is None:
                continue
            if self.frame - track.last_seen > self.rejoin_frames:
                track.event.closed = True
                self._flip(track, beyond=False, event=None)

    def open_events(self) -> list[Event]:
        return [event for event in self.events if not event.closed]


# --- train state -----------------------------------------------------------------------------


class _Run:
    """Start of the current run of frames above ``high`` (``on``) or below ``low`` (``off``);
    a value between the two thresholds keeps both runs as they are (hysteresis band)."""

    def __init__(self, low: float, high: float) -> None:
        if low > high:
            raise ValueError("the low threshold must not exceed the high one")
        self.low, self.high = low, high
        self.on: int | None = None
        self.off: int | None = None

    def update(self, frame: int, value: float | None) -> None:
        if value is None:
            return
        if value >= self.high:
            self.on = self.on if self.on is not None else frame
            self.off = None
        elif value <= self.low:
            self.off = self.off if self.off is not None else frame
            self.on = None


class TrainStateMachine:
    """``none -> arriving -> standing -> departing -> none``, from two signals per frame.

    * ``presence`` - how much of the track zone a train covers (0-1), or ``None`` when unknown;
      a train is there after ``present_frames`` at or above ``present_threshold`` and gone
      after ``absent_frames`` at or below ``absent_threshold``.
    * ``motion`` - how much the train moves (any score, e.g. the share of its pixels that
      changed since the previous frame), or ``None``; it moves after ``moving_frames`` at or
      above ``moving_threshold`` and is still after ``still_frames`` at or below
      ``still_threshold``. Values between two thresholds keep the current run going.

    Transitions: a train that appears is ``arriving``; it is ``standing`` once still; a
    standing train that moves is ``departing`` (and ``standing`` again if it stops); a train
    that disappears leaves ``none``. A train already standing when the video starts is
    ``arriving`` for the first ``still_frames`` and then relabelled: every change is back-dated
    to the first frame of the run that confirmed it, and :meth:`segments` reports the
    back-dated history. The live :attr:`state` lags by the confirmation time.
    """

    def __init__(self, fps: float, *, present_threshold: float = 0.3,
                 absent_threshold: float = 0.1, present_frames: int = 1, absent_frames: int = 1,
                 moving_threshold: float = 0.1, still_threshold: float = 0.05,
                 moving_frames: int = 1, still_frames: int = 1) -> None:
        if fps <= 0:
            raise ValueError("fps must be positive")
        self.fps = float(fps)
        self.presence = _Run(absent_threshold, present_threshold)
        self.motion = _Run(still_threshold, moving_threshold)
        self.present_frames = max(1, int(present_frames))
        self.absent_frames = max(1, int(absent_frames))
        self.moving_frames = max(1, int(moving_frames))
        self.still_frames = max(1, int(still_frames))
        self.state = "none"
        self.state_start = 0
        self.frames: list[int] = []
        self.states: list[str] = []
        self.transitions: list[dict] = []
        self._runs: list[tuple[str, int, int]] = []
        self._runs_frames = 0

    def _confirmed(self, run_start: int | None, frames: int) -> int | None:
        """Back-dated start of a run long enough to count, not before the current state."""
        if run_start is None:
            return None
        start = max(run_start, self.state_start)
        return start if self.frames[-1] - start + 1 >= frames else None

    def update(self, frame_index: int, presence: float | None,
               motion: float | None) -> str:
        """Feed one frame's signals; return the (live) train state."""
        if self.frames and frame_index <= self.frames[-1]:
            raise ValueError("frame_index must increase")
        self.frames.append(frame_index)
        self.states.append(self.state)
        self.presence.update(frame_index, presence)
        self.motion.update(frame_index, motion)
        for _ in range(3):  # several back-dated changes can fall due on one frame
            change = self._next()
            if change is None:
                break
            self._move(*change)
        return self.state

    def _next(self) -> tuple[str, int] | None:
        gone = self._confirmed(self.presence.off, self.absent_frames)
        if self.state == "none":
            there = self._confirmed(self.presence.on, self.present_frames)
            return None if there is None else ("arriving", there)
        if gone is not None:
            return "none", gone
        if self.state in ("arriving", "departing"):
            still = self._confirmed(self.motion.off, self.still_frames)
            return None if still is None else ("standing", still)
        moving = self._confirmed(self.motion.on, self.moving_frames)  # standing
        return None if moving is None else ("departing", moving)

    def _move(self, state: str, start: int) -> None:
        first = bisect.bisect_left(self.frames, start)
        for i in range(first, len(self.states)):
            self.states[i] = state
        self._runs, self._runs_frames = [], 0   # history rewritten: rebuild the segments
        self.transitions.append({"frame": start, "time_s": round(start / self.fps, 2),
                                 "from": self.state, "to": state,
                                 "confirmed_frame": self.frames[-1]})
        self.state, self.state_start = state, start

    def segments(self) -> list[tuple[str, int, int]]:
        """Back-dated history as ``(state, first_frame, end_frame_exclusive)`` runs.

        Built incrementally (it is asked for on every frame): only frames added since the last
        call are folded in, and a back-dated change rebuilds it from scratch."""
        runs, done = self._runs, self._runs_frames
        if done > len(self.frames):
            runs, done = [], 0
        for i in range(max(done - 1, 0), len(self.frames)):
            frame, state = self.frames[i], self.states[i]
            end = self.frames[i + 1] if i + 1 < len(self.frames) else frame + 1
            if runs and runs[-1][0] == state and runs[-1][1] <= frame:
                runs[-1] = (state, runs[-1][1], end)
            else:
                runs.append((state, frame, end))
        self._runs, self._runs_frames = runs, len(self.frames)
        return list(runs)

    def frames_by_state(self, start: int, end_exclusive: int) -> dict[str, int]:
        """Frames of ``[start, end_exclusive)`` spent in each state (back-dated history)."""
        totals = dict.fromkeys(TRAIN_STATES, 0)
        for state, first, last in self.segments():
            overlap = min(last, end_exclusive) - max(first, start)
            if overlap > 0:
                totals[state] += overlap
        return totals

    def state_at(self, frame_index: int) -> str:
        """Back-dated state on ``frame_index`` (the last known one after the end)."""
        i = bisect.bisect_right(self.frames, frame_index) - 1
        return self.states[max(i, 0)] if self.states else "none"


# --- signals ---------------------------------------------------------------------------------


def coverage(masks: np.ndarray | None, region: np.ndarray) -> float:
    """Share of the boolean ``region`` covered by the union of ``masks`` ``(N, H, W)``."""
    area = int(region.sum())
    if area == 0 or masks is None or len(masks) == 0:
        return 0.0
    union = np.logical_or.reduce(np.asarray(masks, dtype=bool), axis=0)
    return float(np.count_nonzero(union & region)) / area


def motion_score(previous_gray: np.ndarray | None, gray: np.ndarray, region: np.ndarray,
                 threshold: int = 25, min_pixels: int = 50) -> float | None:
    """Share of ``region`` pixels whose grey level changed by more than ``threshold`` since
    the previous frame; ``None`` without a previous frame or with too small a region."""
    if previous_gray is None or int(region.sum()) < min_pixels:
        return None
    diff = cv2.absdiff(previous_gray, gray)
    return float(np.count_nonzero((diff > threshold) & region)) / int(region.sum())


# --- reporting -------------------------------------------------------------------------------


def event_record(event: Event, train: TrainStateMachine, geometry: PlatformGeometry | None,
                 fps: float) -> dict:
    """JSON/CSV-ready description of one event; times in seconds from the start."""
    frames = train.frames_by_state(event.start_frame, event.last_frame + 1)
    seconds = {state: round(count / fps, 2) for state, count in frames.items()}
    order = [state for state, first, last in train.segments()
             if min(last, event.last_frame + 1) > max(first, event.start_frame)]
    outside_standing = sum(count for state, count in frames.items() if state != "standing")
    record = {
        "event": event.event_id,
        "person": "+".join(f"#{tracker_id}" for tracker_id in event.track_ids),
        "start_s": round(event.start_frame / fps, 2),
        "end_s": round((event.last_frame + 1) / fps, 2),
        "seconds": round(event.frames / fps, 2),
        "train": ">".join(dict.fromkeys(order)) or "none",
        "kind": "boarding" if outside_standing == 0 else "violation",
        "closest_pct": round(100 * event.max_depth),
        **{f"s_{state}": seconds[state] for state in TRAIN_STATES},
        "in_progress_at_end": not event.closed,
    }
    distance = None if geometry is None else geometry.edge_distance_m(event.max_depth)
    if distance is not None:
        record["closest_edge_m"] = distance
    return record


def event_columns(metres: bool) -> list[str]:
    """The keys of :func:`event_record`, in order (``closest_edge_m`` only with ``metres``):
    the header of an event table without events."""
    columns = ["event", "person", "start_s", "end_s", "seconds", "train", "kind",
               "closest_pct", *(f"s_{state}" for state in TRAIN_STATES), "in_progress_at_end"]
    return [*columns, "closest_edge_m"] if metres else columns


def state_totals(events: Sequence[Event], train: TrainStateMachine, fps: float) -> list[dict]:
    """One row per train state plus ``TOTAL``: how long the video spent in it, how many
    events overlap it and how many person-seconds were spent beyond the line during it."""
    rows = []
    video = dict.fromkeys(TRAIN_STATES, 0)
    for state, first, last in train.segments():
        video[state] += last - first
    per_event = [train.frames_by_state(e.start_frame, e.last_frame + 1) for e in events]
    for state in TRAIN_STATES:
        rows.append({
            "train_state": state,
            "video_s": round(video[state] / fps, 2),
            "events": sum(1 for frames in per_event if frames[state] > 0),
            "person_s_beyond": round(sum(frames[state] for frames in per_event) / fps, 2),
        })
    rows.append({
        "train_state": "TOTAL",
        "video_s": round(sum(video.values()) / fps, 2),
        "events": len(events),
        "person_s_beyond": round(sum(e.frames for e in events) / fps, 2),
    })
    return rows


@dataclass
class Timeline:
    """Samples of the scene every ``every`` frames: train state and people counts."""

    every: int
    rows: list[dict] = field(default_factory=list)
    _next: int = 0

    def add(self, frame_index: int, fps: float, train_state: str, on_platform: int,
            beyond: int) -> None:
        if frame_index < self._next:
            return
        self.rows.append({"time_s": round(frame_index / fps, 2), "train_state": train_state,
                          "people_on_platform": on_platform, "people_beyond": beyond})
        self._next = frame_index + max(1, self.every)

    def with_backdated_states(self, train: TrainStateMachine, fps: float) -> list[dict]:
        """The rows with the train state replaced by the back-dated one."""
        return [{**row, "train_state": train.state_at(round(row["time_s"] * fps))}
                for row in self.rows]
