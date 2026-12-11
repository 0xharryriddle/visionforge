"""Queue length and service rate at a service point - the model-free part that decides the numbers.

One fixed camera looks at a **single-file** queue. Two floor polygons, in pixels, describe it:

* the **queue lane** - the floor area where people stand while they wait;
* the **service zone** - the area at the front where a person is served: the counter, the
  window, the gate, the door. Where the two overlap, the service zone wins.

What is measured, and how (times on the video clock, ``frame / fps``):

* **Queue length** - the number of people whose foot point is in the lane, averaged over the
  last ``smooth_seconds`` of frames and rounded. Nobody is followed: the count comes from the
  detections of each frame. The average smooths over a person missed for a few frames (hidden
  behind someone else) and a passer-by crossing the lane for a moment.
* **Served** - a tracker id that steps from the lane into the service zone counts once, at the
  frame it entered, when it has stayed there ``serve_seconds`` or vanished from there (through the
  door) and stayed gone for ``serve_seconds``. A brief touch of the service zone followed by a
  step back to the lane or off to the side is not counted, and neither is a detection missed for
  a frame or two. Identities are only needed for that one step, not for the whole wait.
* **Time per serve** - the mean of the last ``estimate_intervals`` times between serves.
* **Wait if you join now** - queue length x time per serve (queue length / service rate).
* **Little's law** - over the whole video, the mean wait is the mean queue length divided by
  the throughput (serves per second). It needs no identities either.

Everything here works on plain arrays (foot points, tracker ids) and is unit-tested on synthetic
data (``tests/test_queue_monitor.py``).
"""

from __future__ import annotations

import bisect
import math
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise

import cv2
import numpy as np

LANE, SERVICE, OUTSIDE = "lane", "service", "outside"


def seconds_to_frames(seconds: float, fps: float) -> int:
    """Convert a duration to a whole number of frames (rounded, never negative)."""
    return max(0, round(seconds * fps))


def inside_polygon(points: np.ndarray, polygon: np.ndarray) -> np.ndarray:
    """Boolean array: which ``(N, 2)`` points lie inside (or on the edge of) ``polygon``."""
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    contour = np.asarray(polygon, dtype=np.float32).reshape(-1, 1, 2)
    return np.array([cv2.pointPolygonTest(contour, (float(x), float(y)), False) >= 0
                     for x, y in points], dtype=bool)


def trailing_mean(values: Sequence[float], window: int) -> int:
    """Mean of the last ``window`` values, rounded half up (``0`` when empty)."""
    if window < 1:
        raise ValueError("window must be at least 1")
    recent = list(values)[-window:]
    return math.floor(sum(recent) / len(recent) + 0.5) if recent else 0


# --- service statistics ----------------------------------------------------------------------


def service_intervals(times: Sequence[float]) -> list[float]:
    """Seconds between consecutive serves (one fewer than the times)."""
    ordered = sorted(float(t) for t in times)
    return [later - earlier for earlier, later in pairwise(ordered)]


def recent_interval(times: Sequence[float], now: float, count: int) -> float | None:
    """Mean of the last ``count`` intervals between the serves up to ``now``.

    ``None`` until two people have been served: one serve gives no interval.
    """
    if count < 1:
        raise ValueError("count must be at least 1")
    between = service_intervals([t for t in times if t <= now])[-count:]
    return sum(between) / len(between) if between else None


def estimate_wait(queue_length: int, interval: float | None) -> float | None:
    """Wait for someone joining now: the people ahead of them times the time per serve.

    ``0`` for an empty queue (straight to the service point), ``None`` while no interval is known.
    """
    if queue_length <= 0:
        return 0.0
    return None if interval is None else queue_length * interval


def per_minute(count: int, seconds: float) -> float:
    return count * 60.0 / seconds if seconds > 0 else 0.0


def little_wait(mean_length: float, served: int, duration: float) -> float | None:
    """Little's law: mean wait = mean queue length / throughput (``served / duration``)."""
    if served <= 0 or duration <= 0:
        return None
    return mean_length * duration / served


# --- the monitor -----------------------------------------------------------------------------


@dataclass(frozen=True)
class Rules:
    """Smoothing and debouncing (seconds)."""

    smooth_seconds: float = 1.0
    """Queue length = mean lane count over this many seconds (the latest frame included)."""
    serve_seconds: float = 0.3
    """Time a tracker id must stay in the service zone to count as served, or stay gone after
    vanishing from it."""
    estimate_intervals: int = 5
    """Times between serves averaged for the time per serve."""

    def __post_init__(self) -> None:
        for name in ("smooth_seconds", "serve_seconds"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must not be negative")
        if self.estimate_intervals < 1:
            raise ValueError("estimate_intervals must be at least 1")


@dataclass(frozen=True)
class Serve:
    """One serve: the tracker id that crossed and the frame it entered the service zone."""

    track_id: int
    frame: int


class QueueMonitor:
    """Queue length and serves for one camera and one single-file queue.

    Feed it once per frame, in increasing frame order, with :meth:`update`. Read the state at
    any time with :meth:`queue_length`, :meth:`estimate`, :meth:`stats`, :meth:`frames` and
    :meth:`time_bins`; the read methods have no side effects.

    Args:
        lane: Queue lane polygon, ``(N, 2)`` pixels.
        service: Service zone polygon, ``(K, 2)`` pixels.
        fps: Video frame rate.
        rules: Thresholds, see :class:`Rules`.
    """

    def __init__(self, lane: np.ndarray, service: np.ndarray, fps: float,
                 rules: Rules | None = None) -> None:
        if fps <= 0:
            raise ValueError("fps must be positive")
        self.lane = np.asarray(lane, dtype=float).reshape(-1, 2)
        self.service = np.asarray(service, dtype=float).reshape(-1, 2)
        if len(self.lane) < 3 or len(self.service) < 3:
            raise ValueError("the queue lane and the service zone need at least 3 points each")
        self.fps = float(fps)
        self.rules = rules or Rules()
        self.smooth_frames = max(1, seconds_to_frames(self.rules.smooth_seconds, fps))
        self.serve_frames = max(1, seconds_to_frames(self.rules.serve_seconds, fps))
        self.counts: list[tuple[int, int]] = []
        """``(frame, people in the lane)`` on every frame."""
        self.lengths: list[tuple[int, int]] = []
        """``(frame, queue length)``: the smoothed count."""
        self.serves: list[Serve] = []
        """Serves in order of the frame they entered the service zone."""
        self._last_place: dict[int, str] = {}
        self._entered: dict[int, int] = {}
        """Tracks that stepped from the lane into the service zone: the frame they entered."""
        self._present: dict[int, int] = {}
        """Latest frame each of those tracks was seen in the service zone."""
        self._served_ids: set[int] = set()
        self.frame = -1
        self._first_frame: int | None = None

    # -- feeding ---------------------------------------------------------------------------

    def where(self, points: np.ndarray) -> list[str]:
        """``lane``, ``service`` or ``outside`` for each ``(N, 2)`` foot point."""
        points = np.asarray(points, dtype=float).reshape(-1, 2)
        in_service = inside_polygon(points, self.service)
        in_lane = inside_polygon(points, self.lane) & ~in_service
        return [SERVICE if s else LANE if q else OUTSIDE
                for s, q in zip(in_service, in_lane, strict=True)]

    def update(self, points: np.ndarray, frame_index: int,
               track_ids: Sequence[int] | np.ndarray = (),
               track_points: np.ndarray | None = None) -> list[Serve]:
        """Feed one frame.

        Args:
            points: Foot points of every person detected on the frame, ``(N, 2)``: they give
                the lane count.
            frame_index: Video frame index (must increase).
            track_ids, track_points: Tracker ids and foot points of the tracked people: they
                give the serves.

        Returns:
            The serves counted on this frame.
        """
        if frame_index <= self.frame:
            raise ValueError(f"frame_index must increase: got {frame_index} after {self.frame}")
        self.frame = f = int(frame_index)
        if self._first_frame is None:
            self._first_frame = f
        in_lane = sum(1 for place in self.where(points) if place == LANE)
        self.counts.append((f, in_lane))
        # The frames of the last smooth_seconds by index (a live source skips indices).
        recent = [c for g, c in self.counts[-self.smooth_frames:] if g > f - self.smooth_frames]
        self.lengths.append((f, trailing_mean(recent, self.smooth_frames)))
        ids = [int(tid) for tid in track_ids]
        track_points = np.zeros((0, 2)) if track_points is None else track_points
        if len(ids) != len(np.asarray(track_points).reshape(-1, 2)):
            raise ValueError("track_ids and track_points must have the same length")
        return self._count_serves(ids, self.where(track_points))

    def _count_serves(self, ids: list[int], places: list[str]) -> list[Serve]:
        seen = set(ids)
        for tid, place in zip(ids, places, strict=True):
            if place == OUTSIDE:
                # Walked off sideways from the service zone: not served. A lane -> outside step
                # keeps the lane as the last place (stepping around someone on the way).
                self._entered.pop(tid, None)
                continue
            if place == SERVICE:
                if self._last_place.get(tid) == LANE and tid not in self._served_ids:
                    self._entered.setdefault(tid, self.frame)
                if tid in self._entered:
                    self._present[tid] = self.frame
            else:
                self._entered.pop(tid, None)
            self._last_place[tid] = place
        new = []
        for tid, start in list(self._entered.items()):
            # Served: in the zone for serve_frames, or gone from it (through the door) for
            # serve_frames - a missed detection or two is not a vanish.
            if (self.frame - self._present[tid] >= self.serve_frames if tid not in seen
                    else self.frame - start + 1 >= self.serve_frames):
                del self._entered[tid]
                del self._present[tid]
                self._served_ids.add(tid)
                serve = Serve(tid, start)
                self.serves.insert(bisect.bisect_right([s.frame for s in self.serves], start),
                                   serve)
                new.append(serve)
        return new

    # -- reading ---------------------------------------------------------------------------

    def queue_length(self) -> int:
        return self.lengths[-1][1] if self.lengths else 0

    @property
    def now(self) -> float:
        """Time of the end of the latest frame, in seconds."""
        return (self.frame + 1) / self.fps if self.frame >= 0 else 0.0

    @property
    def duration(self) -> float:
        """Seconds of video fed so far."""
        if self._first_frame is None:
            return 0.0
        return (self.frame + 1 - self._first_frame) / self.fps

    @property
    def served_times(self) -> list[float]:
        return [serve.frame / self.fps for serve in self.serves]

    def time_per_serve(self, now: float | None = None) -> float | None:
        """Mean of the recent times between serves, up to ``now`` (default: the latest frame)."""
        return recent_interval(self.served_times, self.now if now is None else now,
                               self.rules.estimate_intervals)

    def estimate(self) -> float | None:
        """Estimated wait, in seconds, for someone joining the back of the queue now."""
        return estimate_wait(self.queue_length(), self.time_per_serve())

    def stats(self) -> dict:
        """Headline numbers (seconds rounded to 0.1)."""
        lengths = [length for _, length in self.lengths]
        queue_mean = sum(lengths) / len(lengths) if lengths else 0.0
        served = len(self.serves)
        little = little_wait(queue_mean, served, self.duration)
        estimate = self.estimate()
        between = service_intervals(self.served_times)
        interval = self.time_per_serve()
        return {
            "duration_s": round(self.duration, 2),
            "queue_now": self.queue_length(),
            "queue_mean": round(queue_mean, 2),
            "queue_max": max(lengths, default=0),
            "served": served,
            "served_per_min": round(per_minute(served, self.duration), 2),
            "mean_time_per_serve_s": round(sum(between) / len(between), 1) if between else None,
            "recent_time_per_serve_s": None if interval is None else round(interval, 1),
            "wait_if_you_join_now_s": None if estimate is None else round(estimate, 1),
            "little_mean_wait_s": None if little is None else round(little, 1),
        }

    def frames(self) -> list[dict]:
        """One row per frame: time, raw lane count, queue length, serves so far, estimate."""
        rows = []
        served_frames = [serve.frame for serve in self.serves]
        times = self.served_times
        for (frame, count), (_, length) in zip(self.counts, self.lengths, strict=True):
            t = frame / self.fps
            interval = recent_interval(times, t, self.rules.estimate_intervals)
            estimate = estimate_wait(length, interval)
            rows.append({
                "frame": frame,
                "time_s": round(t, 3),
                "in_lane": count,
                "queue_length": length,
                "served_so_far": bisect.bisect_right(served_frames, frame),
                "wait_if_you_join_now_s": None if estimate is None else round(estimate, 1),
            })
        return rows

    def time_bins(self, bin_seconds: float) -> list[dict]:
        """Queue length and serves per ``bin_seconds`` bin of the processed video."""
        if bin_seconds <= 0:
            raise ValueError("bin_seconds must be positive")
        if not self.lengths:
            return []
        start0 = (self._first_frame or 0) / self.fps
        end = self.now
        count = max(1, math.ceil((end - start0) / bin_seconds - 1e-9))
        result = []
        for index in range(count):
            start = start0 + index * bin_seconds
            stop = min(start + bin_seconds, end)
            lengths = [length for frame, length in self.lengths
                       if start <= frame / self.fps < stop]
            served = sum(1 for t in self.served_times if start <= t < stop)
            result.append({
                "start_s": round(start, 2),
                "end_s": round(stop, 2),
                "queue_mean": round(sum(lengths) / len(lengths), 2) if lengths else 0.0,
                "queue_max": max(lengths, default=0),
                "served": served,
                "served_per_min": round(per_minute(served, stop - start), 1),
            })
        return result
