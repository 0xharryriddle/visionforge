"""Parking-slot occupancy: pure, model-free logic (unit-tested in tests/test_parking_occupancy.py).

Four steps per frame:

1. :func:`coverage_matrix` - for every (vehicle, slot) pair, the fraction of the slot's area
   covered by the vehicle's mask (or by its box when the model gives no masks);
2. :func:`anchor_matrix` - which slots each vehicle may occupy at all: those that contain its
   ground point (by default the bottom-centre of its box), within a small tolerance. Seen from
   an elevated, oblique camera a car's body hides part of the bays behind and beside it; the
   ground point is where it actually stands;
3. :func:`slot_scores` - one score per slot: the coverage by the vehicles allowed there, each
   vehicle counted for one slot only (the one it covers most);
4. :class:`OccupancyMonitor` - hysteresis on the score plus a leaky evidence counter, so a car
   driving across a bay or a detection missed for a few frames does not flip the state; it
   also keeps the statistics (occupied share, changes, events, free-count time series).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np
import supervision as sv


@dataclass(frozen=True)
class SlotRegion:
    """One parking slot rasterised once per video: a boolean mask over its bounding box."""

    name: str
    polygon: np.ndarray
    """``(N, 2)`` int32 pixel coordinates."""
    x0: int
    y0: int
    x1: int
    y1: int
    mask: np.ndarray
    """Boolean mask of shape ``(y1 - y0, x1 - x0)``: True inside the polygon."""

    @property
    def area(self) -> int:
        return int(self.mask.sum())

    @classmethod
    def from_polygon(cls, name: str, polygon: np.ndarray,
                     resolution_wh: tuple[int, int]) -> SlotRegion:
        width, height = resolution_wh
        points = np.asarray(polygon, dtype=np.int32).reshape(-1, 2)
        x0, y0 = np.clip(points.min(axis=0), 0, [width - 1, height - 1])
        x1, y1 = np.clip(points.max(axis=0) + 1, 1, [width, height])
        mask = np.zeros((int(y1 - y0), int(x1 - x0)), dtype=np.uint8)
        cv2.fillPoly(mask, [(points - [x0, y0]).astype(np.int32)], 1)
        if not mask.any():
            raise ValueError(f"slot {name!r} has no area inside the frame")
        return cls(name, points, int(x0), int(y0), int(x1), int(y1), mask.astype(bool))


def coverage_matrix(detections: sv.Detections, slots: Sequence[SlotRegion]) -> np.ndarray:
    """``(V, S)`` array: share of slot ``s``'s area covered by vehicle ``v`` (0-1).

    Uses the instance masks when present, otherwise the boxes.
    """
    coverage = np.zeros((len(detections), len(slots)), dtype=float)
    if len(detections) == 0 or not slots:
        return coverage
    masks = detections.mask
    boxes = np.asarray(detections.xyxy, dtype=float)
    for s, slot in enumerate(slots):
        area = slot.area
        # Only vehicles whose box reaches the slot's bounding box can cover it.
        near = np.flatnonzero(
            (boxes[:, 0] < slot.x1) & (boxes[:, 2] > slot.x0)
            & (boxes[:, 1] < slot.y1) & (boxes[:, 3] > slot.y0)
        )
        for v in near:
            if masks is not None:
                crop = masks[v, slot.y0:slot.y1, slot.x0:slot.x1]
            else:
                crop = _box_crop(boxes[v], slot)
            coverage[v, s] = np.count_nonzero(crop & slot.mask) / area
    return coverage


def _box_crop(box: np.ndarray, slot: SlotRegion) -> np.ndarray:
    """The part of an axis-aligned box that falls inside the slot's bounding box, as a mask."""
    height, width = slot.mask.shape
    crop = np.zeros((height, width), dtype=bool)
    x0 = int(np.clip(np.floor(box[0]) - slot.x0, 0, width))
    x1 = int(np.clip(np.ceil(box[2]) - slot.x0, 0, width))
    y0 = int(np.clip(np.floor(box[1]) - slot.y0, 0, height))
    y1 = int(np.clip(np.ceil(box[3]) - slot.y0, 0, height))
    crop[y0:y1, x0:x1] = True
    return crop


def anchor_matrix(
    points: np.ndarray, slots: Sequence[SlotRegion], tolerance: float = 0.0
) -> np.ndarray:
    """``(V, S)`` booleans: vehicle ``v``'s anchor point lies in slot ``s``.

    ``points`` is ``(V, 2)`` pixel coordinates; a point up to ``tolerance`` pixels outside the
    outline still counts (a car parked with its bumper just over the line).
    """
    points = np.asarray(points, dtype=np.float32).reshape(-1, 2)
    inside = np.zeros((len(points), len(slots)), dtype=bool)
    for s, slot in enumerate(slots):
        contour = slot.polygon.reshape(-1, 1, 2).astype(np.float32)
        for v, (x, y) in enumerate(points):
            distance = cv2.pointPolygonTest(contour, (float(x), float(y)), measureDist=True)
            inside[v, s] = distance >= -tolerance
    return inside


def slot_scores(
    coverage: np.ndarray, eligible: np.ndarray | None = None, exclusive: bool = True
) -> np.ndarray:
    """Occupancy score per slot (0-1) from a :func:`coverage_matrix`.

    ``eligible`` (same shape, booleans, e.g. from :func:`anchor_matrix`) restricts which slots
    each vehicle may count for; ``None`` allows all. With ``exclusive`` every vehicle then
    contributes only to the allowed slot it covers the largest share of. Contributions of
    several vehicles add up (two half-detections of one car), capped at 1.
    """
    vehicles, slots = coverage.shape
    if vehicles == 0 or slots == 0:
        return np.zeros(slots, dtype=float)
    if eligible is not None:
        coverage = np.where(eligible, coverage, 0.0)
    if exclusive:
        best = coverage.argmax(axis=1)
        kept = np.zeros_like(coverage)
        rows = np.arange(vehicles)
        kept[rows, best] = coverage[rows, best]
        coverage = kept
    return np.minimum(coverage.sum(axis=0), 1.0)


class OccupancyMonitor:
    """Turns noisy per-frame scores into stable slot states, and keeps the statistics.

    Hysteresis: a free slot needs a score of at least ``occupied_threshold`` to count as
    occupied in a frame; an occupied one stays occupied until its score drops below
    ``free_threshold``.

    Debounce: each slot keeps an evidence counter that grows by one in every frame whose raw
    decision disagrees with the current state and shrinks by one in every frame that agrees.
    The state flips only when the counter reaches ``occupy_frames`` (free -> occupied) or
    ``release_frames`` (occupied -> free). Because the counter leaks instead of resetting, a
    parked car the model misses every few frames still accumulates evidence, while a car that
    only drives across a bay for less than ``occupy_frames`` never occupies it.

    The very first frame sets the initial states directly, without debounce.

    Counts are in frames of the video clock: when ``frame_index`` jumps (a live source that
    skipped frames while the model was busy), a frame counts for the frames it stands for.
    """

    def __init__(
        self,
        names: Sequence[str],
        *,
        fps: float,
        occupied_threshold: float = 0.4,
        free_threshold: float = 0.25,
        occupy_frames: int = 30,
        release_frames: int = 30,
        timeline_every: int = 30,
    ) -> None:
        if not 0.0 <= free_threshold <= occupied_threshold <= 1.0:
            raise ValueError("need 0 <= free_threshold <= occupied_threshold <= 1")
        if len(set(names)) != len(names):
            raise ValueError("slot names must be unique")
        self.names = list(names)
        self.fps = float(fps)
        self.occupied_threshold = occupied_threshold
        self.free_threshold = free_threshold
        self.occupy_frames = max(1, int(occupy_frames))
        self.release_frames = max(1, int(release_frames))
        self.timeline_every = max(1, int(timeline_every))

        count = len(self.names)
        self.state = np.zeros(count, dtype=bool)
        self.initial = np.zeros(count, dtype=bool)
        self.evidence = np.zeros(count, dtype=int)
        self.frames_occupied = np.zeros(count, dtype=int)
        self.changes = np.zeros(count, dtype=int)
        self.frames = 0
        """Frames processed."""
        self.span = 0
        """Frames of the video clock covered so far (more than ``frames`` on a live source)."""
        self._last_index = -1
        self._next_timeline = 0
        self.events: list[dict] = []
        self.timeline: list[dict] = []

    @property
    def occupied_count(self) -> int:
        return int(self.state.sum())

    @property
    def free_count(self) -> int:
        return len(self.names) - self.occupied_count

    def raw_states(self, scores: np.ndarray) -> np.ndarray:
        """This frame's undebounced decision, with hysteresis around the current state."""
        scores = np.asarray(scores, dtype=float)
        threshold = np.where(self.state, self.free_threshold, self.occupied_threshold)
        return scores >= threshold

    def update(self, scores: np.ndarray, frame_index: int | None = None) -> np.ndarray:
        """Feed one frame of slot scores; return the (smoothed) occupied state per slot."""
        scores = np.asarray(scores, dtype=float)
        if scores.shape != self.state.shape:
            raise ValueError(f"expected {len(self.names)} scores, got {scores.shape}")
        index = self._last_index + 1 if frame_index is None else int(frame_index)
        step = 1 if self.frames == 0 else max(1, index - self._last_index)
        self._last_index = index

        if self.frames == 0:
            self.state = scores >= self.occupied_threshold
            self.initial = self.state.copy()
        else:
            raw = self.raw_states(scores)
            disagree = raw != self.state
            self.evidence = np.where(disagree, self.evidence + step,
                                     np.maximum(self.evidence - step, 0))
            needed = np.where(self.state, self.release_frames, self.occupy_frames)
            flip = disagree & (self.evidence >= needed)
            for s in np.flatnonzero(flip):
                self.state[s] = not self.state[s]
                self.evidence[s] = 0
                self.changes[s] += 1
                self.events.append({
                    "frame": index,
                    "time_s": round(index / self.fps, 2),
                    "slot": self.names[s],
                    "state": "occupied" if self.state[s] else "free",
                })

        self.frames_occupied += self.state * step
        self.span += step
        if index >= self._next_timeline:
            self._next_timeline = index + self.timeline_every
            self.timeline.append({
                "time_s": round(index / self.fps, 2),
                "free": self.free_count,
                "occupied": self.occupied_count,
            })
        self.frames += 1
        return self.state.copy()

    def occupied_ratio(self) -> np.ndarray:
        """Share of the time (frames of the video clock) each slot was occupied (0-1)."""
        return self.frames_occupied / max(1, self.span)

    def table(self) -> list[dict]:
        """One row per slot plus a TOTAL row."""
        ratio = self.occupied_ratio()
        rows = [
            {
                "slot": name,
                "initial": _word(self.initial[s]),
                "final": _word(self.state[s]),
                "changes": int(self.changes[s]),
                "occupied_ratio": round(float(ratio[s]), 3),
            }
            for s, name in enumerate(self.names)
        ]
        rows.append({
            "slot": "TOTAL",
            "initial": f"{int(self.initial.sum())}/{len(self.names)} occupied",
            "final": f"{self.occupied_count}/{len(self.names)} occupied",
            "changes": int(self.changes.sum()),
            "occupied_ratio": round(float(ratio.mean()) if len(ratio) else 0.0, 3),
        })
        return rows

    def summary(self) -> dict:
        ratio = self.occupied_ratio()
        return {
            "slots_total": len(self.names),
            "final": {"free": self.free_count, "occupied": self.occupied_count},
            "mean_occupancy": round(float(ratio.mean()) if len(ratio) else 0.0, 3),
            "per_slot": {
                name: {
                    "occupied_ratio": round(float(ratio[s]), 3),
                    "initial_state": _word(self.initial[s]),
                    "final_state": _word(self.state[s]),
                    "state_changes": int(self.changes[s]),
                }
                for s, name in enumerate(self.names)
            },
            "events": self.events,
            "free_timeline": self.timeline,
        }


def _word(occupied: bool) -> str:
    return "occupied" if occupied else "free"
