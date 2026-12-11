"""Model-free throughput logic for a conveyor: rate, gaps, stoppages, time bins.

The pipeline counts each item once when it crosses the line (``core.counting.LineCounter``)
and hands the crossing *times* to this module, which turns them into what a line supervisor
reads off a throughput dashboard:

* :func:`rolling_rate` - items per minute over the last ``window`` seconds;
* :func:`gaps` - seconds between consecutive items;
* :func:`stoppages` - idle periods longer than a threshold ("line stopped / starved");
* :func:`time_bins` - items and rate per fixed-length bin, plus idle seconds in each bin;
* :class:`ThroughputMeter` - the live state drawn on every frame of the video.

Everything works on plain floats (seconds since the start of the video), so it is unit-tested
without a model (``tests/test_conveyor_counting.py``).
"""

from __future__ import annotations

import bisect
import math
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise

import supervision as sv


def drop_oversized(
    detections: sv.Detections, frame_wh: tuple[int, int], max_fraction: float | None
) -> sv.Detections:
    """Drop detections whose box covers more than ``max_fraction`` of the frame.

    A segmentation model looking for items sometimes returns one huge instance for the belt
    itself (on the sample, the whole feed belt as a "suitcase"); no single item is that large
    in a counting shot. ``None`` keeps everything.
    """
    if max_fraction is None or len(detections) == 0:
        return detections
    width, height = frame_wh
    return detections[detections.box_area <= max_fraction * width * height]


def _sorted(times: Sequence[float]) -> list[float]:
    values = [float(t) for t in times]
    if any(not math.isfinite(t) or t < 0 for t in values):
        raise ValueError("crossing times must be finite and non-negative")
    return sorted(values)


def rolling_rate(times: Sequence[float], now: float, window: float) -> float:
    """Items per minute over the ``window`` seconds that end at ``now``.

    Crossings in ``(now - window, now]`` are counted and divided by the whole window, even
    before a whole window has elapsed: the first ``window`` seconds under-report rather than
    extrapolate (one item 0.5 s into the video would otherwise read as 120 per minute).
    """
    if window <= 0:
        raise ValueError("window must be positive")
    ordered = _sorted(times)
    count = bisect.bisect_right(ordered, now) - bisect.bisect_right(ordered, now - window)
    return count * 60.0 / window


def peak_rate(times: Sequence[float], duration: float, window: float) -> float:
    """Highest :func:`rolling_rate` over full windows within ``[0, duration]``.

    The rolling count only goes up when an item crosses, so its maximum is reached at a
    crossing time (or at ``window``, the first moment a full window is available). When the
    video is shorter than one window, the mean rate over the whole video is returned.
    """
    if window <= 0:
        raise ValueError("window must be positive")
    if duration <= 0:
        return 0.0
    ordered = _sorted(times)
    if duration < window:
        return sum(1 for t in ordered if t <= duration) * 60.0 / duration
    candidates = [window, *(t for t in ordered if window <= t <= duration)]
    return max(rolling_rate(ordered, now, window) for now in candidates)


def gaps(times: Sequence[float]) -> list[float]:
    """Seconds between consecutive crossings (one fewer than the number of crossings)."""
    ordered = _sorted(times)
    return [later - earlier for earlier, later in pairwise(ordered)]


@dataclass(frozen=True)
class Stoppage:
    """An idle period: no item crossed between ``start_s`` and ``end_s``.

    ``start_s`` is the last crossing before the stop (or the start of the video), ``end_s``
    the next crossing (or the end of the video, then ``ongoing`` is true). The flag on the
    video goes up at ``flagged_at_s = start_s + threshold``.
    """

    start_s: float
    end_s: float
    flagged_at_s: float
    ongoing: bool

    @property
    def duration_s(self) -> float:
        return self.end_s - self.start_s

    def as_dict(self) -> dict:
        return {
            "start_s": round(self.start_s, 2),
            "end_s": round(self.end_s, 2),
            "duration_s": round(self.duration_s, 2),
            "flagged_at_s": round(self.flagged_at_s, 2),
            "ongoing": self.ongoing,
        }


def stoppages(times: Sequence[float], duration: float, threshold: float) -> list[Stoppage]:
    """Idle periods longer than ``threshold`` seconds within ``[0, duration]``.

    The period before the first item (the line is starved from the start) and after the last
    one (still stopped when the video ends) count too. With no crossings at all, the whole
    video is one stoppage if it is longer than ``threshold``.
    """
    if threshold <= 0:
        raise ValueError("threshold must be positive")
    ordered = [t for t in _sorted(times) if t <= duration]
    bounds = [0.0, *ordered, max(duration, 0.0)]
    found = []
    for index, (start, end) in enumerate(pairwise(bounds)):
        if end - start > threshold:
            ongoing = index == len(bounds) - 2
            found.append(Stoppage(start, end, start + threshold, ongoing))
    return found


def time_bins(
    times: Sequence[float],
    duration: float,
    bin_seconds: float,
    stopped: Sequence[Stoppage] = (),
) -> list[dict]:
    """Items, rate and idle time per ``bin_seconds`` bin over ``[0, duration]``.

    Every bin is present, even when empty; the last one may be shorter. ``rate_per_min`` is
    the bin's count divided by the bin's own length. ``stopped_s`` is how long the line was
    flagged as stopped within the bin (from each stoppage's ``flagged_at_s`` to its end).
    """
    if bin_seconds <= 0:
        raise ValueError("bin_seconds must be positive")
    if duration <= 0:
        return []
    count = max(1, math.ceil(duration / bin_seconds - 1e-9))
    rows = []
    for index in range(count):
        start = index * bin_seconds
        end = min((index + 1) * bin_seconds, duration)
        last = index == count - 1
        items = sum(1 for t in times if start <= t < end or (last and t == end))
        idle = sum(max(0.0, min(end, s.end_s) - max(start, s.flagged_at_s)) for s in stopped)
        length = end - start
        rows.append({
            "start_s": round(start, 3),
            "end_s": round(end, 3),
            "items": items,
            "rate_per_min": round(items * 60.0 / length, 1) if length > 0 else 0.0,
            "stopped_s": round(idle, 2),
        })
    return rows


@dataclass(frozen=True)
class MeterState:
    """What the live panel shows at one moment."""

    total: int
    rate_per_min: float
    since_last_s: float
    """Seconds since the last item crossed (since the start of the video before the first)."""
    stopped: bool


class ThroughputMeter:
    """Live throughput: feed it crossing times as they happen, ask for the state at ``now``.

    Args:
        window: Length of the rolling-rate window, in seconds.
        stop_after: Seconds without a crossing after which the line is flagged as stopped.
    """

    def __init__(self, window: float = 30.0, stop_after: float = 5.0) -> None:
        if window <= 0 or stop_after <= 0:
            raise ValueError("window and stop_after must be positive")
        self.window = window
        self.stop_after = stop_after
        self.times: list[float] = []

    def add(self, time_s: float) -> None:
        if self.times and time_s < self.times[-1]:
            raise ValueError("crossings must be added in time order")
        self.times.append(float(time_s))

    def state(self, now: float) -> MeterState:
        last = self.times[-1] if self.times else 0.0
        since = max(0.0, now - last)
        return MeterState(
            total=len(self.times),
            rate_per_min=rolling_rate(self.times, now, self.window),
            since_last_s=since,
            stopped=since > self.stop_after,
        )


def format_clock(seconds: float) -> str:
    """``75.0 -> "1:15"``; tenths are kept when there are any (``2.5 -> "0:02.5"``), so bins
    shorter than a second, or not whole seconds long, still get distinct labels."""
    tenths_total = round(max(0.0, float(seconds)) * 10)
    whole, tenths = divmod(tenths_total, 10)
    text = f"{whole // 60}:{whole % 60:02d}"
    return f"{text}.{tenths}" if tenths else text


def throughput_summary(
    times: Sequence[float], duration: float, window: float, stop_after: float
) -> dict:
    """Headline numbers for the JSON summary."""
    ordered = _sorted(times)
    between = gaps(ordered)
    stops = stoppages(ordered, duration, stop_after)
    longest = max(between, default=None)
    return {
        "total": len(ordered),
        "duration_s": round(duration, 2),
        "mean_rate_per_min": round(len(ordered) * 60.0 / duration, 2) if duration > 0 else 0.0,
        "peak_rate_per_min": round(peak_rate(ordered, duration, window), 2),
        "rate_window_s": window,
        "mean_gap_s": round(sum(between) / len(between), 2) if between else None,
        "longest_gap_s": None if longest is None else round(longest, 2),
        "first_item_s": round(ordered[0], 2) if ordered else None,
        "last_item_s": round(ordered[-1], 2) if ordered else None,
        "stop_after_s": stop_after,
        "stopped_s": round(sum(s.end_s - s.flagged_at_s for s in stops), 2),
        "stoppages": [s.as_dict() for s in stops],
    }
