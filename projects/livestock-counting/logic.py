"""Model-free logic that turns per-frame tracked detections into livestock numbers.

Everything here works on plain integers and ``sv.Detections`` with ``tracker_id`` and
``class_id``, so it is unit-tested on synthetic data (``tests/test_livestock_counting.py``).

* :class:`CountSmoother` - the raw per-frame count flickers as animals in a herd hide behind
  each other for a frame or two; a rolling median removes those one-frame dips and spikes.
* :class:`PeakTracker` - the largest smoothed count seen, and when it was first reached.
* :class:`SecondSeries` - the smoothed count averaged per second of video, for the JSON.
* :class:`UniqueTracks` - how many distinct track ids lived long enough to be believed.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict, deque
from collections.abc import Iterable, Mapping

import numpy as np
import supervision as sv

TOTAL = "total"


def frames_for(seconds: float, fps: float, *, odd: bool = False) -> int:
    """Convert a duration to a frame count (at least 1), optionally rounded up to odd.

    An odd window makes a median an actual sample, never the mean of two.
    """
    frames = max(1, round(seconds * fps))
    if odd and frames % 2 == 0:
        frames += 1
    return frames


def count_by_class(
    detections: sv.Detections, class_names: Mapping[int, str]
) -> dict[str, int]:
    """Number of detections of every class in ``class_names`` (zeros included)."""
    counts = dict.fromkeys(class_names.values(), 0)
    if len(detections) == 0 or detections.class_id is None:
        return counts
    for class_id in detections.class_id:
        name = class_names.get(int(class_id))
        if name is not None:
            counts[name] += 1
    return counts


def _median(values: Iterable[int]) -> int:
    # Round half up: for an even window, the median of (3, 4) reports 4, not banker's 4/3.
    return math.floor(float(np.median(list(values))) + 0.5)


class CountSmoother:
    """Rolling median of per-frame counts, one series per class plus the total.

    The total is the median of the raw totals, not the sum of the smoothed class counts,
    so it is itself robust (the two can differ by one when classes flicker).

    Args:
        window: Number of most recent video frames the median is taken over. ``1`` disables
            smoothing. The output lags the input by about ``window / 2`` frames.
    """

    def __init__(self, window: int) -> None:
        if window < 1:
            raise ValueError(f"window must be >= 1, got {window}")
        self.window = window
        self._history: dict[str, deque[tuple[int, int]]] = {}
        self._next_index = 0

    def update(self, counts: Mapping[str, int], frame_index: int | None = None
               ) -> dict[str, int]:
        """Add one frame of raw counts; return the smoothed counts (classes + ``total``).

        ``frame_index`` is the frame's index in the video (default: one more than the last).
        The median is over the frames fed whose index lies within the last ``window`` video
        frames, so on a live source that skips frames the window still spans the same time.
        """
        index = self._next_index if frame_index is None else int(frame_index)
        self._next_index = index + 1
        raw = {**counts, TOTAL: sum(counts.values())}
        for name in self._history.keys() - raw.keys():
            raw[name] = 0  # a class absent from this frame counts as zero
        smoothed = {}
        for name, value in raw.items():
            history = self._history.setdefault(name, deque())
            history.append((index, int(value)))
            while history[0][0] <= index - self.window:
                history.popleft()
            smoothed[name] = _median(count for _, count in history)
        return smoothed


class PeakTracker:
    """Largest value seen for each key, with the frame where it was first reached."""

    def __init__(self) -> None:
        self.peak: dict[str, int] = {}
        self.frame: dict[str, int] = {}

    def update(self, counts: Mapping[str, int], frame_index: int) -> None:
        for name, value in counts.items():
            if value > self.peak.get(name, -1):
                self.peak[name] = int(value)
                self.frame[name] = frame_index

    def get(self, name: str) -> int:
        return self.peak.get(name, 0)


class SecondSeries:
    """Per-second time series: the mean of the per-frame counts within each second.

    Frame ``i`` belongs to second ``floor(i / fps)``. Seconds with no frames (only
    possible at the end) are not reported.
    """

    def __init__(self, fps: float) -> None:
        if fps <= 0:
            raise ValueError(f"fps must be positive, got {fps}")
        self.fps = fps
        self._sums: dict[int, Counter[str]] = defaultdict(Counter)
        self._frames: Counter[int] = Counter()
        self._names: dict[str, None] = {}

    def update(self, counts: Mapping[str, int], frame_index: int) -> None:
        second = int(frame_index // self.fps)
        self._frames[second] += 1
        for name, value in counts.items():
            self._names.setdefault(name, None)
            self._sums[second][name] += value

    def rows(self, decimals: int = 1) -> list[dict[str, float | int]]:
        """``[{"second": 0, "cow": 4.2, ..., "total": 4.2}, ...]`` in time order."""
        rows = []
        for second in sorted(self._frames):
            frames = self._frames[second]
            row: dict[str, float | int] = {"second": second}
            for name in self._names:
                row[name] = round(self._sums[second][name] / frames, decimals)
            rows.append(row)
        return rows


class UniqueTracks:
    """Distinct tracked animals, ignoring ids that were seen for too few frames.

    A detector that fires on a rock for one frame, or a tracker that briefly spawns a second
    id on one animal, would otherwise inflate the count. Only ids observed on at least
    ``min_frames`` (video) frames are counted; each is assigned the class it was seen as most often.

    This is still an *estimate*: when the tracker loses an animal (long occlusion, the herd
    bunching up) and picks it up again under a new id, that animal is counted twice.
    """

    def __init__(self, min_frames: int = 1) -> None:
        if min_frames < 1:
            raise ValueError(f"min_frames must be >= 1, got {min_frames}")
        self.min_frames = min_frames
        self._frames: Counter[int] = Counter()
        self._classes: dict[int, Counter[int]] = defaultdict(Counter)
        self._first_frame: dict[int, int] = {}

    def update(self, detections: sv.Detections, frame_index: int, frames: int = 1) -> None:
        """Record the ids seen on frame ``frame_index``. ``frames`` is how many video frames
        this observation stands for: 1 on a file; on a live source that skips frames, the
        frames since the previous processed one, so ``min_frames`` is still video time."""
        if len(detections) == 0:
            return
        if detections.tracker_id is None or detections.class_id is None:
            raise ValueError("UniqueTracks needs detections with tracker_id and class_id")
        for tracker_id, class_id in zip(detections.tracker_id, detections.class_id, strict=True):
            tracker_id = int(tracker_id)
            self._frames[tracker_id] += max(1, int(frames))
            self._classes[tracker_id][int(class_id)] += 1
            self._first_frame.setdefault(tracker_id, frame_index)

    def confirmed(self) -> dict[int, int]:
        """``tracker_id -> class_id`` for every id seen on at least ``min_frames`` frames."""
        return {
            tracker_id: self._classes[tracker_id].most_common(1)[0][0]
            for tracker_id, frames in self._frames.items()
            if frames >= self.min_frames
        }

    def is_confirmed(self, tracker_id: int) -> bool:
        return self._frames.get(int(tracker_id), 0) >= self.min_frames

    def by_class(self, class_names: Mapping[int, str]) -> dict[str, int]:
        """Confirmed ids per class name (every class in ``class_names``, zeros included)."""
        counts = dict.fromkeys(class_names.values(), 0)
        for class_id in self.confirmed().values():
            name = class_names.get(class_id)
            if name is not None:
                counts[name] += 1
        return counts

    @property
    def total(self) -> int:
        return len(self.confirmed())

    @property
    def rejected(self) -> int:
        """Ids dropped as too short-lived."""
        return len(self._frames) - self.total
