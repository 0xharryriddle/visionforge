"""Line-crossing counts: once per track, split by direction and by class.

Crossing detection itself is delegated to ``supervision.LineZone``. :class:`LineCounter`
adds what a counting application needs on top of it:

* an object (tracker id) is counted **at most once**, however often it wobbles over the line;
* counts are kept per direction and per class;
* every crossing is recorded as an event that can be exported.

This module depends only on ``numpy`` and ``supervision`` so it can be unit-tested with
synthetic tracks, without any model.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
from typing import Literal

import numpy as np
import supervision as sv

Direction = Literal["in", "out"]
DIRECTIONS: tuple[Direction, Direction] = ("in", "out")

_ANCHORS = {position.value.lower(): position for position in sv.Position}


@dataclass(frozen=True)
class Crossing:
    """One counted line crossing."""

    tracker_id: int
    class_id: int
    direction: Direction
    frame_index: int


def in_direction(start: tuple[float, float], end: tuple[float, float]) -> np.ndarray:
    """Unit vector of the travel direction that counts as ``"in"``.

    This is ``supervision.LineZone``'s convention: standing at ``start`` and looking towards
    ``end``, objects moving to your **left** go "in" and objects moving to your right go
    "out". For a line drawn left to right across the image, moving **up** the image is "in".
    Swap ``start`` and ``end`` to flip it.
    """
    direction = np.asarray(end, dtype=float) - np.asarray(start, dtype=float)
    normal = np.array([direction[1], -direction[0]])
    return normal / np.linalg.norm(normal)


class LineCounter:
    """Count tracked objects crossing the segment ``start -> end``.

    Args:
        start: First end point of the line, in pixels.
        end: Second end point of the line, in pixels.
        anchor: Box point that must cross (``"center"``, ``"bottom_center"``, ...).
        min_frames: Consecutive frames an object must be seen on the far side before the
            crossing counts; raise it to ignore jittery boxes sitting on the line.
    """

    def __init__(
        self,
        start: tuple[int, int],
        end: tuple[int, int],
        anchor: str = "center",
        min_frames: int = 1,
    ) -> None:
        if anchor not in _ANCHORS:
            raise ValueError(f"Unknown anchor {anchor!r}. Choose from {sorted(_ANCHORS)}")
        self.start = (int(start[0]), int(start[1]))
        self.end = (int(end[0]), int(end[1]))
        self.anchor = anchor
        self._zone = sv.LineZone(
            start=sv.Point(*self.start),
            end=sv.Point(*self.end),
            triggering_anchors=[_ANCHORS[anchor]],
            minimum_crossing_threshold=min_frames,
        )
        self._counted: dict[int, Direction] = {}
        self._frame_index = -1
        self.counts: dict[Direction, Counter[int]] = {"in": Counter(), "out": Counter()}
        self.events: list[Crossing] = []

    def update(self, detections: sv.Detections, frame_index: int | None = None) -> list[Crossing]:
        """Feed one frame of tracked detections; return the crossings counted on this frame.

        Detections must carry ``tracker_id`` and ``class_id``. ``frame_index`` defaults to a
        running counter of calls.
        """
        self._frame_index = self._frame_index + 1 if frame_index is None else frame_index
        if len(detections) == 0:
            return []
        if detections.tracker_id is None or detections.class_id is None:
            raise ValueError("LineCounter needs detections with tracker_id and class_id")

        crossed_in, crossed_out = self._zone.trigger(detections)
        new_events: list[Crossing] = []
        for index in np.flatnonzero(crossed_in | crossed_out):
            tracker_id = int(detections.tracker_id[index])
            if tracker_id in self._counted:
                continue  # this object has already been counted once
            direction: Direction = "in" if crossed_in[index] else "out"
            class_id = int(detections.class_id[index])
            self._counted[tracker_id] = direction
            self.counts[direction][class_id] += 1
            new_events.append(Crossing(tracker_id, class_id, direction, self._frame_index))
        self.events.extend(new_events)
        return new_events

    @property
    def in_count(self) -> int:
        return sum(self.counts["in"].values())

    @property
    def out_count(self) -> int:
        return sum(self.counts["out"].values())

    @property
    def total(self) -> int:
        return self.in_count + self.out_count

    def table(self, class_names: dict[int, str]) -> list[dict[str, int | str]]:
        """One row per class (every class in ``class_names``, including zero counts)."""
        return [
            {
                "class": name,
                "in": self.counts["in"][class_id],
                "out": self.counts["out"][class_id],
                "total": self.counts["in"][class_id] + self.counts["out"][class_id],
            }
            for class_id, name in class_names.items()
        ]

    def summary(self, class_names: dict[int, str]) -> dict:
        """JSON-serialisable totals, per-class counts and the list of crossing events."""
        return {
            "line": {"start": list(self.start), "end": list(self.end), "anchor": self.anchor},
            "total": {"in": self.in_count, "out": self.out_count, "all": self.total},
            "per_class": {
                row["class"]: {"in": row["in"], "out": row["out"], "total": row["total"]}
                for row in self.table(class_names)
            },
            "events": [
                {**asdict(event), "class": class_names.get(event.class_id, str(event.class_id))}
                for event in self.events
            ],
        }
