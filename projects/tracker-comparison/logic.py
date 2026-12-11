"""Model-free measures that compare trackers fed the same detections.

Nothing here needs box-level ground truth (which the repository's clips do not have):

* the **count** each tracker produces - line crossings, gate-to-gate movements, or distinct
  ids - against a count made by eye (:func:`truth_error`);
* **fragmentation**: how many ids, how long they live (:func:`length_stats`);
* ids that **start in the middle of the frame** (not at a border, not on the first frame, not
  in an area where objects legitimately appear) - a sign of a broken track;
* **probable breaks**: such a start that continues, in place and time, a track that ended in
  the middle of the frame shortly before (:func:`probable_breaks`);
* the tracker's own **time per frame** (:func:`timing_stats`).

Then the table: one row per tracker and settings, a ranking, and the tracker x clip table of
the benchmark. Everything works on plain arrays and ``supervision.Detections``.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import cv2
import numpy as np
import supervision as sv

from core.counting import LineCounter

_ANCHORS = {position.value.lower(): position for position in sv.Position}


# -- track table ---------------------------------------------------------------------------


class TrackTable:
    """Every observation of every track id: frame index and box, in the order seen."""

    def __init__(self) -> None:
        self._rows: dict[int, list[tuple[float, ...]]] = {}

    def add(self, frame_index: int, tracker_ids: Iterable[int], xyxy: np.ndarray) -> None:
        for tracker_id, box in zip(tracker_ids, np.asarray(xyxy, dtype=float).reshape(-1, 4),
                                   strict=True):
            self._rows.setdefault(int(tracker_id), []).append((float(frame_index), *box))

    def add_detections(self, frame_index: int, detections: sv.Detections) -> None:
        if len(detections):
            self.add(frame_index, detections.tracker_id, detections.xyxy)

    @property
    def ids(self) -> list[int]:
        return sorted(self._rows)

    def track(self, tracker_id: int) -> np.ndarray:
        """``(n, 5)`` array: frame, x1, y1, x2, y2."""
        return np.asarray(self._rows[tracker_id], dtype=float).reshape(-1, 5)

    def tracks(self) -> dict[int, np.ndarray]:
        return {tracker_id: self.track(tracker_id) for tracker_id in self.ids}

    def __len__(self) -> int:
        return len(self._rows)


def anchor_points(boxes: np.ndarray, anchor: str = "center") -> np.ndarray:
    """The ``anchor`` point (``center``, ``bottom_center`` ...) of ``(n, 4)`` boxes."""
    if anchor not in _ANCHORS:
        raise ValueError(f"Unknown anchor {anchor!r}. Choose from {sorted(_ANCHORS)}")
    boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
    return sv.Detections(xyxy=boxes).get_anchors_coordinates(_ANCHORS[anchor]) if len(boxes) \
        else np.zeros((0, 2))


# -- what is counted -----------------------------------------------------------------------


def gate_index(point: Sequence[float], gates: Sequence[np.ndarray]) -> int:
    """Index of the first polygon that contains ``point`` (edge included), or -1."""
    for index, polygon in enumerate(gates):
        contour = np.asarray(polygon, dtype=np.float32).reshape(-1, 1, 2)
        if cv2.pointPolygonTest(contour, (float(point[0]), float(point[1])), False) >= 0:
            return index
    return -1


def gate_visits(gate_per_frame: Sequence[int], min_frames: int = 1) -> list[int]:
    """Gates visited by one track, in order: runs of at least ``min_frames`` consecutive
    observations in the same gate; a gate visited again right after itself (a wobble out of
    it and back) is one visit."""
    visits: list[int] = []
    run_gate, run_length = -1, 0
    for gate in [*gate_per_frame, -2]:  # sentinel closes the last run
        if gate == run_gate:
            run_length += 1
            continue
        if run_gate >= 0 and run_length >= min_frames and (not visits or visits[-1] != run_gate):
            visits.append(run_gate)
        run_gate, run_length = gate, 1
    return visits


def movements(table: TrackTable, gates: Sequence[np.ndarray], anchor: str = "bottom_center",
              min_frames: int = 3) -> dict[int, tuple[int, int]]:
    """``tracker_id -> (origin gate, destination gate)`` for every id that visits at least
    two gates. No linking of ids: a vehicle whose id breaks inside the junction is lost, which
    is exactly what this measures."""
    result = {}
    for tracker_id, rows in table.tracks().items():
        points = anchor_points(rows[:, 1:5], anchor)
        visits = gate_visits([gate_index(point, gates) for point in points], min_frames)
        if len(visits) >= 2:
            result[tracker_id] = (visits[0], visits[-1])
    return result


def distinct_ids(table: TrackTable, min_frames: int) -> list[int]:
    """Ids observed on at least ``min_frames`` frames (shorter ones are flicker)."""
    return [tracker_id for tracker_id in table.ids if len(table.track(tracker_id)) >= min_frames]


class CountKeeper:
    """The count one tracker produces, updated frame by frame.

    ``kind`` is ``line`` (crossings, once per id, via ``core.counting.LineCounter``), ``gates``
    (ids that go from one gate to another) or ``distinct`` (ids seen on at least
    ``min_frames`` frames). It keeps the track table the other measures are computed from.
    """

    def __init__(self, kind: str, *, line: tuple[tuple[int, int], tuple[int, int]] | None = None,
                 line_anchor: str = "center", line_min_frames: int = 1,
                 gates: Sequence[np.ndarray] = (), gate_anchor: str = "bottom_center",
                 gate_min_frames: int = 3, distinct_min_frames: int = 5) -> None:
        if kind not in ("line", "gates", "distinct"):
            raise ValueError(f"count kind must be line, gates or distinct, got {kind!r}")
        if kind == "line" and line is None:
            raise ValueError("a line count needs a line")
        if kind == "gates" and len(gates) < 2:
            raise ValueError("a gate count needs at least two gates")
        self.kind = kind
        self.counter = (LineCounter(line[0], line[1], anchor=line_anchor,
                                    min_frames=line_min_frames) if kind == "line" else None)
        self.gates = [np.asarray(gate, dtype=float) for gate in gates]
        self.gate_anchor = gate_anchor
        self.gate_min_frames = gate_min_frames
        self.distinct_min_frames = distinct_min_frames
        self.table = TrackTable()
        self._gate_runs: dict[int, list[int]] = {}

    def update(self, tracked: sv.Detections, frame_index: int) -> None:
        self.table.add_detections(frame_index, tracked)
        if self.counter is not None:
            self.counter.update(tracked, frame_index=frame_index)
        elif self.kind == "gates" and len(tracked):
            points = anchor_points(tracked.xyxy, self.gate_anchor)
            for tracker_id, point in zip(tracked.tracker_id, points, strict=True):
                self._gate_runs.setdefault(int(tracker_id), []).append(
                    gate_index(point, self.gates))

    @property
    def total(self) -> int:
        if self.counter is not None:
            return self.counter.total
        if self.kind == "gates":
            return len(self.completed())
        return len(distinct_ids(self.table, self.distinct_min_frames))

    @property
    def directions(self) -> dict[str, int] | None:
        """In / out split of a line count (``None`` for the other kinds)."""
        if self.counter is None:
            return None
        return {"in": self.counter.in_count, "out": self.counter.out_count}

    def completed(self) -> dict[int, tuple[int, int]]:
        """Gate count: ``tracker_id -> (origin, destination)``."""
        result = {}
        for tracker_id, runs in self._gate_runs.items():
            visits = gate_visits(runs, self.gate_min_frames)
            if len(visits) >= 2:
                result[tracker_id] = (visits[0], visits[-1])
        return result

    def events(self) -> list[dict]:
        """What was counted: one entry per crossing / movement / distinct id."""
        if self.counter is not None:
            return [{"tracker_id": e.tracker_id, "frame_index": e.frame_index,
                     "direction": e.direction} for e in self.counter.events]
        if self.kind == "gates":
            return [{"tracker_id": tracker_id, "origin": origin, "destination": destination}
                    for tracker_id, (origin, destination) in sorted(self.completed().items())]
        return [{"tracker_id": tracker_id} for tracker_id in
                distinct_ids(self.table, self.distinct_min_frames)]


# -- broken tracks -------------------------------------------------------------------------


def touches_border(box: Sequence[float], width: int, height: int, margin: float) -> bool:
    """Is the box within ``margin`` (fraction of the frame's shorter side) of a border?"""
    pixels = margin * min(width, height)
    x1, y1, x2, y2 = box
    return x1 <= pixels or y1 <= pixels or x2 >= width - 1 - pixels or y2 >= height - 1 - pixels


@dataclass(frozen=True)
class TrackEnds:
    """Where and when one track starts and ends, and whether that happens mid-frame."""

    tracker_id: int
    first_frame: int
    last_frame: int
    frames: int
    mid_start: bool
    mid_end: bool


def track_ends(table: TrackTable, width: int, height: int, *, first_frame: int = 0,
               last_frame: int | None = None, margin: float = 0.03,
               entry_zones: Sequence[np.ndarray] = (), anchor: str = "center",
               grace_frames: int = 3) -> list[TrackEnds]:
    """Start and end of every track. A start is *mid-frame* when it happens after the first
    ``grace_frames`` of the video, away from the border and outside every entry zone (an area
    where objects legitimately appear, such as the far end of a road). An end is mid-frame
    under the same rules, before the last ``grace_frames``."""
    tracks = table.tracks()
    if last_frame is None:
        last_frame = int(max((rows[-1, 0] for rows in tracks.values()), default=first_frame))
    result = []
    for tracker_id, rows in tracks.items():
        start, end = int(rows[0, 0]), int(rows[-1, 0])

        def inside(box: np.ndarray) -> bool:
            point = anchor_points(box, anchor)[0]
            return (touches_border(box, width, height, margin)
                    or gate_index(point, entry_zones) >= 0)

        result.append(TrackEnds(
            tracker_id=tracker_id, first_frame=start, last_frame=end, frames=len(rows),
            mid_start=start >= first_frame + grace_frames and not inside(rows[0, 1:5]),
            mid_end=end <= last_frame - grace_frames and not inside(rows[-1, 1:5]),
        ))
    return result


@dataclass(frozen=True)
class Break:
    """A track that ended mid-frame and a new id that starts where it would be."""

    old_id: int
    new_id: int
    gap_frames: int
    distance: float
    """Distance from the old track's extrapolated position, in old-box diagonals."""
    frame_index: int
    """First frame of the new id."""


def probable_breaks(table: TrackTable, ends: Sequence[TrackEnds], *, max_gap_frames: int,
                    max_distance: float = 1.0, velocity_frames: int = 5) -> list[Break]:
    """Pair each mid-frame start with a mid-frame end that it plausibly continues.

    The old track's centre is extrapolated over the gap with its velocity over its last
    ``velocity_frames`` observations; a new id starting within ``max_distance`` box diagonals
    of that point, 1 to ``max_gap_frames`` frames later, is a probable break (an id switch or
    a lost and re-found object). Each old track continues at most one new id; closest first.
    """
    by_id = {end.tracker_id: end for end in ends}
    starts = [end for end in ends if end.mid_start]
    finished = [end for end in ends if end.mid_end]
    candidates = []
    for new in starts:
        new_rows = table.track(new.tracker_id)
        new_centre = anchor_points(new_rows[:1, 1:5])[0]
        for old in finished:
            gap = new.first_frame - old.last_frame
            if old.tracker_id == new.tracker_id or not 1 <= gap <= max_gap_frames:
                continue
            rows = table.track(old.tracker_id)
            centres = anchor_points(rows[:, 1:5])
            tail = slice(max(0, len(rows) - velocity_frames), len(rows))
            span = rows[tail, 0][-1] - rows[tail, 0][0]
            velocity = ((centres[tail][-1] - centres[tail][0]) / span) if span > 0 \
                else np.zeros(2)
            predicted = centres[-1] + velocity * gap
            x1, y1, x2, y2 = rows[-1, 1:5]
            diagonal = max(1.0, math.hypot(x2 - x1, y2 - y1))
            distance = float(np.linalg.norm(new_centre - predicted)) / diagonal
            if distance <= max_distance:
                candidates.append((distance, gap, old.tracker_id, new.tracker_id))
    used_old: set[int] = set()
    used_new: set[int] = set()
    result = []
    for distance, gap, old_id, new_id in sorted(candidates):
        if old_id in used_old or new_id in used_new:
            continue
        used_old.add(old_id)
        used_new.add(new_id)
        result.append(Break(old_id, new_id, int(gap), round(distance, 3),
                            by_id[new_id].first_frame))
    return sorted(result, key=lambda item: item.frame_index)


# -- summaries -----------------------------------------------------------------------------


def length_stats(lengths: Sequence[float]) -> dict[str, float | int | None]:
    """Count, min, quartiles, max and mean of track lengths (any unit)."""
    if len(lengths) == 0:
        return {"tracks": 0, "min": None, "p25": None, "median": None, "p75": None,
                "max": None, "mean": None}
    values = np.asarray(lengths, dtype=float)
    p25, median, p75 = np.percentile(values, [25, 50, 75])
    return {"tracks": int(len(values)), "min": round(float(values.min()), 2),
            "p25": round(float(p25), 2), "median": round(float(median), 2),
            "p75": round(float(p75), 2), "max": round(float(values.max()), 2),
            "mean": round(float(values.mean()), 2)}


def timing_stats(milliseconds: Sequence[float]) -> dict[str, float | None]:
    """Mean, median and 95th percentile of per-frame times."""
    if len(milliseconds) == 0:
        return {"mean_ms": None, "median_ms": None, "p95_ms": None}
    values = np.asarray(milliseconds, dtype=float)
    return {"mean_ms": round(float(values.mean()), 3),
            "median_ms": round(float(np.median(values)), 3),
            "p95_ms": round(float(np.percentile(values, 95)), 3)}


def truth_error(count: int, truth: Sequence[int] | None) -> int | None:
    """0 when ``count`` lies in the by-eye range ``(low, high)``, else the signed distance to
    the nearest end of it (negative: too few). ``None`` without a truth."""
    if truth is None:
        return None
    low, high = truth
    if low > high:
        raise ValueError(f"truth range must be (low, high), got {tuple(truth)}")
    if count < low:
        return count - low
    if count > high:
        return count - high
    return 0


def format_truth(truth: Sequence[int] | None) -> str:
    if truth is None:
        return "-"
    low, high = truth
    return str(low) if low == high else f"{low}-{high}"


def rank_rows(rows: list[dict], error_key: str = "error", tie_keys: Sequence[str] = (
        "breaks", "ids")) -> list[dict]:
    """Add a ``rank`` (1 = best) to every row: smallest absolute count error first (rows
    without a truth last), then fewest probable breaks, then fewest ids. Equal rows share a
    rank. Returns the rows in their original order."""
    def key(row: dict) -> tuple:
        error = row.get(error_key)
        return (error is None, abs(error) if error is not None else 0,
                *(row.get(name) or 0 for name in tie_keys))

    order = sorted(range(len(rows)), key=lambda index: key(rows[index]))
    ranks: dict[int, int] = {}
    previous = None
    for position, index in enumerate(order, start=1):
        current = key(rows[index])
        ranks[index] = position if current != previous else ranks[order[position - 2]]
        previous = current
    return [{**row, "rank": ranks[index]} for index, row in enumerate(rows)]


def match_events(reference: Sequence[int], other: Sequence[int], tolerance: int
                 ) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    """Match two lists of event frames (crossings) within ``tolerance`` frames, nearest first.

    Returns the matched pairs ``(reference frame, other frame)``, the reference frames with no
    partner (the other tracker missed them) and the other frames with no partner (extra)."""
    pairs = sorted((abs(a - b), i, j) for i, a in enumerate(reference)
                   for j, b in enumerate(other) if abs(a - b) <= tolerance)
    used_a: set[int] = set()
    used_b: set[int] = set()
    matched = []
    for _, i, j in pairs:
        if i in used_a or j in used_b:
            continue
        used_a.add(i)
        used_b.add(j)
        matched.append((int(reference[i]), int(other[j])))
    missing = [int(frame) for i, frame in enumerate(reference) if i not in used_a]
    extra = [int(frame) for j, frame in enumerate(other) if j not in used_b]
    return sorted(matched), missing, extra



def unmatched_events(reference: Sequence[dict], other: Sequence[dict], tolerance: int
                     ) -> tuple[list[dict], list[dict]]:
    """The events (dicts with ``frame_index``) of ``reference`` that ``other`` misses and the
    ones ``other`` has in excess, matched by :func:`match_events`. Two events in one frame
    stay two: each frame's events are handed out in order, the matched ones first."""
    pairs, missing, extra = match_events([e["frame_index"] for e in reference],
                                         [e["frame_index"] for e in other], tolerance)
    ref_by_frame, other_by_frame = _by_frame(reference), _by_frame(other)
    for a, b in pairs:
        ref_by_frame[a].pop(0)
        other_by_frame[b].pop(0)
    return ([ref_by_frame[frame].pop(0) for frame in missing],
            [other_by_frame[frame].pop(0) for frame in extra])


def _by_frame(events: Sequence[dict]) -> dict[int, list[dict]]:
    grouped: dict[int, list[dict]] = {}
    for event in events:
        grouped.setdefault(int(event["frame_index"]), []).append(event)
    return grouped

def benchmark_rows(results: dict[str, list[dict]], clips: Sequence[str]) -> list[dict]:
    """The tracker x clip table: one row per (tracker, settings), a count and an error column
    per clip, the summed absolute error over the clips that have a truth, and a rank.

    ``results`` maps a clip name to that clip's table rows (``tracker``, ``settings``,
    ``count``, ``error``, ``breaks``, ``ids`` ...)."""
    keys: list[tuple[str, str]] = []
    for clip in clips:
        for row in results.get(clip, []):
            key = (row["tracker"], row["settings"])
            if key not in keys:
                keys.append(key)
    rows = []
    for tracker, settings in keys:
        row: dict = {"tracker": tracker, "settings": settings}
        total_error, breaks, ids, scored = 0, 0, 0, False
        for clip in clips:
            match = next((r for r in results.get(clip, [])
                          if (r["tracker"], r["settings"]) == (tracker, settings)), None)
            row[f"{clip}"] = None if match is None else match["count"]
            row[f"{clip}_error"] = None if match is None else match["error"]
            if match is not None:
                breaks += match.get("breaks") or 0
                ids += match.get("ids") or 0
                if match["error"] is not None:
                    total_error += abs(match["error"])
                    scored = True
        row["abs_error"] = total_error if scored else None
        row["breaks"] = breaks
        row["ids"] = ids
        rows.append(row)
    return rank_rows(rows, error_key="abs_error")
