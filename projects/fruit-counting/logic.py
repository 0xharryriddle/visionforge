"""Model-free counting logic for fruit: how many are in view, how many distinct ones were seen.

The line-crossing count (fruit on a conveyor or sorting line) is ``core.counting.LineCounter``.
:class:`FruitTally` adds the two numbers that make sense whatever the footage:

* **in view** - fruit visible on the current frame (and the peak over the video);
* **unique** - distinct tracks seen for at least ``min_frames`` frames. A track that lives for
  one or two frames is usually a false detection or a tracker id flicker, so it is ignored.

Each track's class is the latest class the tracker reported for it (``core.tracking.Tracker``
already reports a confidence-weighted majority class), so a fruit that is briefly
mislabelled still counts once, under its majority class.

Only ``numpy`` and ``supervision`` are needed, so this is unit-tested on synthetic detections.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping

import supervision as sv


def drop_oversized(
    detections: sv.Detections, frame_wh: tuple[int, int], max_fraction: float | None
) -> sv.Detections:
    """Drop detections whose box covers more than ``max_fraction`` of the frame.

    A segmentation model asked for "apple" sometimes returns one huge instance for a whole
    bin or belt full of apples; no single fruit is that large in a counting shot.
    """
    if max_fraction is None or len(detections) == 0:
        return detections
    width, height = frame_wh
    return detections[detections.box_area <= max_fraction * width * height]


class FruitTally:
    """Per-frame and unique-track counts per class.

    Args:
        min_frames: Frames a track must be seen in before it counts as a unique fruit.
    """

    def __init__(self, min_frames: int = 1) -> None:
        if min_frames < 1:
            raise ValueError("min_frames must be at least 1")
        self.min_frames = min_frames
        self.frames = 0
        self.current: Counter[int] = Counter()
        self.peak: Counter[int] = Counter()
        self.peak_total = 0
        self._track_frames: Counter[int] = Counter()
        self._track_class: dict[int, int] = {}

    def update(self, detections: sv.Detections) -> Counter[int]:
        """Feed one frame of tracked detections; return this frame's count per class."""
        self.frames += 1
        self.current = Counter()
        if len(detections) == 0:
            return self.current
        if detections.tracker_id is None or detections.class_id is None:
            raise ValueError("FruitTally needs detections with tracker_id and class_id")
        for tracker_id, class_id in zip(detections.tracker_id, detections.class_id, strict=True):
            tracker_id, class_id = int(tracker_id), int(class_id)
            self.current[class_id] += 1
            self._track_frames[tracker_id] += 1
            self._track_class[tracker_id] = class_id
        for class_id, count in self.current.items():
            self.peak[class_id] = max(self.peak[class_id], count)
        self.peak_total = max(self.peak_total, sum(self.current.values()))
        return self.current

    @property
    def confirmed_tracks(self) -> list[int]:
        """Tracker ids seen for at least ``min_frames`` frames, in first-seen order."""
        return [tid for tid, n in self._track_frames.items() if n >= self.min_frames]

    @property
    def unique(self) -> Counter[int]:
        """Distinct confirmed tracks per class."""
        return Counter(self._track_class[tid] for tid in self.confirmed_tracks)

    @property
    def unique_total(self) -> int:
        return len(self.confirmed_tracks)

    @property
    def current_total(self) -> int:
        return sum(self.current.values())

    def summary(self, class_names: Mapping[int, str]) -> dict:
        """JSON-serialisable totals and per-class numbers."""
        unique = self.unique
        return {
            "unique_min_frames": self.min_frames,
            "unique_total": self.unique_total,
            "peak_in_view_total": self.peak_total,
            "per_class_unique": {name: unique[cid] for cid, name in class_names.items()},
            "per_class_peak_in_view": {name: self.peak[cid] for cid, name in class_names.items()},
        }


def count_rows(
    class_names: Mapping[int, str],
    tally: FruitTally,
    crossed: Mapping[int, int] | None = None,
) -> list[dict[str, int | str]]:
    """Result table: one row per class plus TOTAL.

    Columns: ``crossed`` (line crossings, only when a counting line is used), ``unique``
    (distinct tracks) and ``peak_in_view`` (most seen on one frame). The TOTAL of
    ``peak_in_view`` is the peak of the per-frame total, not the sum of per-class peaks.
    """
    unique = tally.unique
    rows: list[dict[str, int | str]] = []
    for class_id, name in class_names.items():
        row: dict[str, int | str] = {"class": name}
        if crossed is not None:
            row["crossed"] = int(crossed.get(class_id, 0))
        row["unique"] = unique[class_id]
        row["peak_in_view"] = tally.peak[class_id]
        rows.append(row)
    total: dict[str, int | str] = {"class": "TOTAL"}
    if crossed is not None:
        total["crossed"] = int(sum(crossed.get(class_id, 0) for class_id in class_names))
    total["unique"] = tally.unique_total
    total["peak_in_view"] = tally.peak_total
    rows.append(total)
    return rows
