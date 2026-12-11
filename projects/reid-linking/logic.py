"""Re-identification linking: the model-free part that decides every number.

A tracker gives a person a new id when it loses them for a moment. This module repairs that
offline, once the whole video has been tracked:

* **tracks** - every observation of every tracker id (:class:`TrackTable`);
* **crop selection** - which frames of a track are worth showing to the appearance encoder:
  large, unoccluded, confident, away from the border (:func:`covered_fractions`,
  :func:`crop_quality`, :class:`CropSelector`), taken from the *last* seconds of a track that
  ended and the *first* seconds of a track that started, i.e. the person at the break;
* **embeddings** - pooled per track side (:func:`pool`) and compared (:func:`cosine`);
* **candidates** - a track that ended and a track that started 1 to N frames later, near
  where the old one would be by then (:func:`candidates`, :func:`predicted_position`);
* **linkers** - ``none``, ``motion`` (time gap and distance only, the rule of turning-counts)
  and ``appearance`` (time gap and distance as a gate, then appearance similarity above a
  threshold), each a one-to-one assignment (:func:`assign`), so a track continues at most one
  track and is continued by at most one; chains of links form identities
  (:func:`identities`);
* **dwell** - visits per zone before (one visitor per tracker id) and after linking (one per
  identity), with the visit rule of zone-dwell-time (:func:`visits`, :func:`dwell_rows`);
* **evaluation** - precision and recall of links against pairs labelled by eye
  (:func:`precision_recall`), and similarity histograms (:func:`histogram`).

Nothing here loads a model or reads a video; the tests use synthetic tracks and embeddings.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

# -- tracks ---------------------------------------------------------------------------------


def seconds_to_frames(seconds: float, fps: float) -> int:
    """A duration as a whole number of frames (rounded, never negative)."""
    return max(0, round(seconds * fps))


class TrackTable:
    """Every observation of every tracker id: frame index and box ``x1, y1, x2, y2``."""

    def __init__(self) -> None:
        self._rows: dict[int, list[tuple[float, ...]]] = {}

    def add(self, frame_index: int, tracker_ids: Iterable[int], xyxy: np.ndarray) -> None:
        boxes = np.asarray(xyxy, dtype=float).reshape(-1, 4)
        for tracker_id, box in zip(tracker_ids, boxes, strict=True):
            self._rows.setdefault(int(tracker_id), []).append((float(frame_index), *box))

    @property
    def ids(self) -> list[int]:
        return sorted(self._rows)

    def track(self, tracker_id: int) -> np.ndarray:
        """``(n, 5)`` array: frame, x1, y1, x2, y2, in the order observed."""
        return np.asarray(self._rows[tracker_id], dtype=float).reshape(-1, 5)

    def first_frame(self, tracker_id: int) -> int:
        return int(self._rows[tracker_id][0][0])

    def last_frame(self, tracker_id: int) -> int:
        return int(self._rows[tracker_id][-1][0])

    def __len__(self) -> int:
        return len(self._rows)

    def __contains__(self, tracker_id: object) -> bool:
        return tracker_id in self._rows


def centres(boxes: np.ndarray) -> np.ndarray:
    boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
    return np.column_stack([(boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2])


def anchors(boxes: np.ndarray, anchor: str = "bottom_center") -> np.ndarray:
    """``center`` or ``bottom_center`` (the feet) of ``(n, 4)`` boxes."""
    boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
    if anchor == "center":
        return centres(boxes)
    if anchor == "bottom_center":
        return np.column_stack([(boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3]])
    raise ValueError(f"anchor must be center or bottom_center, got {anchor!r}")


def predicted_position(rows: np.ndarray, frame: int, history: int = 5) -> np.ndarray:
    """Where a track's box centre would be at ``frame`` if it kept the velocity of its last
    ``history`` observations (turning-counts' ``Vehicle.predicted``, on box centres)."""
    recent = np.asarray(rows, dtype=float)[-history:]
    points = centres(recent[:, 1:5])
    span = recent[-1, 0] - recent[0, 0]
    if span <= 0:
        return points[-1]
    velocity = (points[-1] - points[0]) / span
    return points[-1] + velocity * (frame - recent[-1, 0])


# -- which frames to embed ------------------------------------------------------------------


def covered_fractions(boxes: np.ndarray, others: np.ndarray | None = None) -> np.ndarray:
    """For each box: the fraction of its area covered by the *other* boxes of the frame
    (sum of the intersections, capped at 1). ``others`` defaults to ``boxes`` (each box then
    skips only itself); in a separate ``others``, a box equal to the one measured is skipped."""
    boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
    same_set = others is None
    others = boxes if others is None else np.asarray(others, dtype=float).reshape(-1, 4)
    result = np.zeros(len(boxes))
    for i, box in enumerate(boxes):
        x1 = np.maximum(box[0], others[:, 0])
        y1 = np.maximum(box[1], others[:, 1])
        x2 = np.minimum(box[2], others[:, 2])
        y2 = np.minimum(box[3], others[:, 3])
        inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
        if same_set:
            inter[i] = 0.0  # itself
        else:
            inter[np.all(np.isclose(others, box), axis=1)] = 0.0  # itself
        area = max((box[2] - box[0]) * (box[3] - box[1]), 1e-9)
        result[i] = min(1.0, float(inter.sum()) / area)
    return result


def crop_quality(box: Sequence[float], confidence: float, covered: float,
                 frame_wh: tuple[int, int], *, min_height: float = 0.0,
                 max_covered: float = 0.15, min_confidence: float = 0.4,
                 border_margin: float = 4.0) -> tuple[bool, float]:
    """``(good, score)`` of one observation as a crop for the appearance encoder.

    Good: not within ``border_margin`` pixels of the frame border (cut off), at most
    ``max_covered`` of the box under other boxes (occluded), detector confidence at least
    ``min_confidence``, at least ``min_height`` pixels tall. Score, to rank crops:
    ``height x confidence x (1 - covered)`` - large, sure and visible first.
    """
    x1, y1, x2, y2 = (float(v) for v in box)
    width, height = frame_wh
    at_border = (x1 <= border_margin or y1 <= border_margin or x2 >= width - 1 - border_margin
                 or y2 >= height - 1 - border_margin)
    box_height = max(0.0, y2 - y1)
    score = box_height * float(confidence) * (1.0 - float(covered))
    good = (not at_border and covered < max_covered and confidence >= min_confidence
            and box_height >= min_height)
    return good, score


@dataclass(order=True)
class Offer:
    """One candidate crop of a track: its rank key first, so offers sort by quality."""

    good: bool
    score: float
    frame: int
    payload: Any = field(compare=False)


class CropSelector:
    """Keeps, for every track, the best crops of its first and of its last ``window``
    observations (frames on which the tracker reported it).

    Offer every observation as it comes (:meth:`offer`); :meth:`select` then returns the
    ``k`` best of each side. Only good crops (see :func:`crop_quality`) are used when a side
    has any; a side with none gets its ``k`` least bad ones. Memory per track is one window
    of offers (the last window is not known until the track ends); :meth:`compact` shrinks
    the tracks that can no longer continue.
    """

    def __init__(self, window: int, k: int = 3) -> None:
        if window < 1 or k < 1:
            raise ValueError("window and k must be at least 1")
        self.window = int(window)
        self.k = int(k)
        self._count: dict[int, int] = {}
        self._first: dict[int, list[Offer]] = {}
        self._last: dict[int, deque[Offer]] = {}

    def offer(self, track_id: int, frame: int, good: bool, score: float, payload: Any) -> None:
        item = Offer(bool(good), float(score), int(frame), payload)
        seen = self._count.get(track_id, 0)
        self._count[track_id] = seen + 1
        if seen < self.window:
            kept = self._first.setdefault(track_id, [])
            kept.append(item)
            kept[:] = self._best(kept)
        last = self._last.get(track_id)
        if last is None or last.maxlen is None:
            last = deque(last or (), maxlen=self.window)
            self._last[track_id] = last
        last.append(item)

    def select(self, track_id: int) -> tuple[list[Offer], list[Offer]]:
        """The ``k`` best offers of the first window and of the last window, best first: only
        good ones when the window has any, otherwise the least bad."""
        return (self._best(self._first.get(track_id, [])),
                self._best(self._last.get(track_id, ())))

    def compact(self, frame: int, stale_frames: int) -> None:
        """Shrink the last window of every track not seen for more than ``stale_frames``
        frames to its selection. Exact when ``stale_frames`` is at least the tracker's lost
        buffer: such a track can no longer be continued by the tracker. Call it now and then
        to bound memory on long videos."""
        for track_id, last in self._last.items():
            if last.maxlen is not None and frame - last[-1].frame > stale_frames:
                self._last[track_id] = deque(self._best(last), maxlen=None)

    def _best(self, offers: Iterable[Offer]) -> list[Offer]:
        offers = list(offers)
        good = [offer for offer in offers if offer.good]
        return sorted(good or offers, key=lambda o: o.score, reverse=True)[:self.k]

    @property
    def track_ids(self) -> list[int]:
        return sorted(self._count)


# -- appearance -----------------------------------------------------------------------------


def normalise(vectors: np.ndarray) -> np.ndarray:
    vectors = np.asarray(vectors, dtype=np.float64)
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return vectors / np.maximum(norms, 1e-12)


def pool(embeddings: np.ndarray) -> np.ndarray:
    """One appearance vector for a set of crops: the mean of the unit vectors, re-normalised."""
    embeddings = np.asarray(embeddings, dtype=np.float64)
    if embeddings.ndim != 2 or len(embeddings) == 0:
        raise ValueError("pool needs a non-empty (n, d) array")
    return normalise(normalise(embeddings).mean(axis=0))


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity of two vectors (1 = same direction, 0 = unrelated)."""
    return float(normalise(a) @ normalise(b))


# -- candidates and linkers -----------------------------------------------------------------


@dataclass(frozen=True)
class Candidate:
    """A track that ended (``old``) and a track that started after it (``new``)."""

    old: int
    new: int
    gap_frames: int
    """Frames from the old track's last observation to the new track's first (>= 1)."""
    distance: float
    """Distance of the new track's first box centre from where the old one would be, as a
    fraction of the frame width."""


def candidates(table: TrackTable, *, frame_width: int, max_gap_frames: int,
               max_distance: float, min_track_frames: int = 3,
               history: int = 5) -> list[Candidate]:
    """Every (ended track, later track) pair within ``max_gap_frames`` and ``max_distance``.

    Tracks with fewer than ``min_track_frames`` observations take no part (flicker).
    """
    if frame_width <= 0:
        raise ValueError("frame_width must be positive")
    tracks = {tid: table.track(tid) for tid in table.ids
              if len(table.track(tid)) >= min_track_frames}
    result = []
    for old, old_rows in tracks.items():
        last = int(old_rows[-1, 0])
        for new, new_rows in tracks.items():
            gap = int(new_rows[0, 0]) - last
            if new == old or not 1 <= gap <= max_gap_frames:
                continue
            start = centres(new_rows[:1, 1:5])[0]
            distance = float(np.linalg.norm(start - predicted_position(
                old_rows, int(new_rows[0, 0]), history))) / frame_width
            if distance <= max_distance:
                result.append(Candidate(old, new, gap, round(distance, 4)))
    return sorted(result, key=lambda c: (c.old, c.new))


@dataclass(frozen=True)
class Link:
    """``new`` continues ``old`` (the same person after a break)."""

    old: int
    new: int
    gap_frames: int
    distance: float
    similarity: float | None = None


def assign(scores: Mapping[tuple[int, int], float], *, maximize: bool = True
           ) -> list[tuple[int, int]]:
    """One-to-one assignment of ``(old, new)`` pairs: as many pairs as possible, and among
    those the best total score.

    Only the pairs in ``scores`` are allowed; every old and every new id is used at most once.
    Solved with the Hungarian method (``scipy.optimize.linear_sum_assignment``).
    """
    if not scores:
        return []
    from scipy.optimize import linear_sum_assignment

    olds = sorted({old for old, _ in scores})
    news = sorted({new for _, new in scores})
    row = {old: i for i, old in enumerate(olds)}
    col = {new: j for j, new in enumerate(news)}
    values = np.array(list(scores.values()), dtype=float)
    span = float(values.max() - values.min()) + 1.0
    forbidden = (values.min() - 1e3 * span) if maximize else (values.max() + 1e3 * span)
    matrix = np.full((len(olds), len(news)), forbidden)
    for (old, new), value in scores.items():
        matrix[row[old], col[new]] = value
    rows, cols = linear_sum_assignment(matrix, maximize=maximize)
    return sorted((olds[r], news[c]) for r, c in zip(rows, cols, strict=True)
                  if (olds[r], news[c]) in scores)


def link_motion(cands: Sequence[Candidate], *, max_gap_frames: int, max_distance: float
                ) -> list[Link]:
    """Motion only: candidates within the time gap and distance, in a one-to-one assignment
    (as many links as possible, then the smallest total distance)."""
    allowed = {(c.old, c.new): c for c in cands
               if c.gap_frames <= max_gap_frames and c.distance <= max_distance}
    pairs = assign({key: c.distance for key, c in allowed.items()}, maximize=False)
    return [Link(old, new, allowed[old, new].gap_frames, allowed[old, new].distance)
            for old, new in pairs]


def link_appearance(cands: Sequence[Candidate], similarity: Mapping[tuple[int, int], float],
                    *, threshold: float, max_gap_frames: int, max_distance: float
                    ) -> list[Link]:
    """Appearance + motion: candidates within the time gap and distance (the gate) whose
    appearance similarity reaches ``threshold``, in a one-to-one assignment (as many links as
    possible, then the largest total similarity). A pair without a similarity is never linked."""
    allowed = {(c.old, c.new): c for c in cands
               if c.gap_frames <= max_gap_frames and c.distance <= max_distance
               and similarity.get((c.old, c.new), -np.inf) >= threshold}
    pairs = assign({key: float(similarity[key]) for key in allowed}, maximize=True)
    return [Link(old, new, allowed[old, new].gap_frames, allowed[old, new].distance,
                 round(float(similarity[old, new]), 4)) for old, new in pairs]


def identities(track_ids: Iterable[int], links: Iterable[Link]) -> dict[int, int]:
    """Tracker id -> identity: the first tracker id of its chain of links (``#12`` again).

    Links must be one-to-one (each old and each new id at most once), as the linkers return
    them; a chain A -> B -> C makes B and C identity A.
    """
    parent: dict[int, int] = {}
    for link in links:
        if link.new in parent:
            raise ValueError(f"track {link.new} continues two tracks")
        parent[link.new] = link.old
    result = {}
    for track_id in track_ids:
        root, seen = track_id, set()
        while root in parent:
            if root in seen:
                raise ValueError(f"links form a cycle through track {root}")
            seen.add(root)
            root = parent[root]
        result[int(track_id)] = int(root)
    return result


# -- dwell (zone-dwell-time's visit rule, offline) -------------------------------------------


def zone_of(points: np.ndarray, polygons: Sequence[np.ndarray]) -> np.ndarray:
    """Index of the first polygon (pixels) containing each point, edge included; -1 for none.
    With no polygons every point is in zone 0, "in view"."""
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    if not polygons:
        return np.zeros(len(points), dtype=int)
    import cv2

    result = np.full(len(points), -1, dtype=int)
    for index in reversed(range(len(polygons))):
        contour = np.asarray(polygons[index], dtype=np.float32).reshape(-1, 1, 2)
        for row, (x, y) in enumerate(points):
            if cv2.pointPolygonTest(contour, (float(x), float(y)), False) >= 0:
                result[row] = index
    return result


@dataclass(frozen=True)
class Visit:
    """One stay of one person (tracker id or identity) in one zone."""

    key: int
    zone: int
    enter_frame: int
    last_frame: int

    @property
    def frames(self) -> int:
        return self.last_frame - self.enter_frame + 1


def visits(samples: Mapping[int, Sequence[tuple[int, int]]], *, grace_frames: int,
           min_dwell_frames: int, zones: int) -> list[Visit]:
    """Visits per person and zone from ``key -> [(frame, zone index or -1), ...]``.

    The rule of zone-dwell-time's ``ZoneDwell``, applied after the fact: a visit continues
    while the person is seen inside again at most ``grace_frames`` frames after the last frame
    inside (``next - last - 1 <= grace``), and is reported when it lasts at least
    ``min_dwell_frames`` (``last - enter + 1``). A person who is in no zone on a frame, or not
    seen, simply is not inside on that frame.
    """
    result = []
    for key, rows in samples.items():
        for zone in range(zones):
            inside = sorted({int(frame) for frame, z in rows if z == zone})
            if not inside:
                continue
            enter = last = inside[0]
            for frame in [*inside[1:], None]:
                if frame is not None and frame - last - 1 <= grace_frames:
                    last = frame
                    continue
                if last - enter + 1 >= min_dwell_frames:
                    result.append(Visit(int(key), zone, enter, last))
                if frame is not None:
                    enter = last = frame
    return sorted(result, key=lambda v: (v.enter_frame, v.zone, v.key))


def identity_samples(track_samples: Mapping[int, Sequence[tuple[int, int]]],
                     identity_of: Mapping[int, int], links: Iterable[Link]
                     ) -> dict[int, list[tuple[int, int]]]:
    """Merge the samples of linked tracks into one list per identity.

    At a link whose two sides are in the same zone (last sample of the old track, first of the
    new one), the frames of the break are filled in as inside that zone: the person was hidden
    there, not gone. A link across zones, or out of all zones, fills nothing.
    """
    merged: dict[int, list[tuple[int, int]]] = {}
    for track_id, rows in track_samples.items():
        merged.setdefault(identity_of.get(track_id, track_id), []).extend(
            (int(f), int(z)) for f, z in rows)
    for link in links:
        old_rows, new_rows = track_samples.get(link.old), track_samples.get(link.new)
        if not old_rows or not new_rows:
            continue
        (last_frame, last_zone), (first_frame, first_zone) = old_rows[-1], new_rows[0]
        if last_zone >= 0 and last_zone == first_zone:
            merged[identity_of.get(link.old, link.old)].extend(
                (frame, last_zone) for frame in range(int(last_frame) + 1, int(first_frame)))
    return {key: sorted(rows) for key, rows in merged.items()}


def dwell_stats(found: Sequence[Visit], zone: int, fps: float) -> dict[str, float | int]:
    """Visitors, visits and dwell statistics (seconds, rounded to 0.1) of one zone."""
    seconds = [v.frames / fps for v in found if v.zone == zone]
    return {
        "visitors": len({v.key for v in found if v.zone == zone}),
        "visits": len(seconds),
        "median_dwell_s": round(float(np.median(seconds)), 1) if seconds else 0.0,
        "mean_dwell_s": round(float(np.mean(seconds)), 1) if seconds else 0.0,
        "max_dwell_s": round(float(max(seconds)), 1) if seconds else 0.0,
        "total_dwell_s": round(float(sum(seconds)), 1),
    }


def dwell_rows(results: Mapping[str, Sequence[Visit]], zone_names: Sequence[str], fps: float
               ) -> list[dict]:
    """One row per (linker, zone): ``results`` maps a linker name to its visits."""
    return [{"linker": linker, "zone": name, **dwell_stats(found, index, fps)}
            for linker, found in results.items() for index, name in enumerate(zone_names)]


# -- evaluation -----------------------------------------------------------------------------


def precision_recall(scores: Sequence[float], same: Sequence[bool],
                     thresholds: Sequence[float]) -> list[dict]:
    """For each threshold: the pairs that would be linked (score >= threshold), how many are
    right (labelled the same person) and wrong, precision (right / linked) and recall (right /
    all same-person pairs). Precision is ``None`` when nothing is linked."""
    scores = np.asarray(scores, dtype=float)
    same = np.asarray(same, dtype=bool)
    if scores.shape != same.shape:
        raise ValueError("scores and labels must have the same length")
    positives = int(same.sum())
    rows = []
    for threshold in thresholds:
        linked = scores >= threshold
        right = int((linked & same).sum())
        wrong = int((linked & ~same).sum())
        rows.append({
            "threshold": round(float(threshold), 3), "right": right, "wrong": wrong,
            "precision": round(right / (right + wrong), 3) if right + wrong else None,
            "recall": round(right / positives, 3) if positives else None,
        })
    return rows


def histogram(values: Sequence[float], bins: Sequence[float]) -> list[int]:
    """Counts of ``values`` per bin (``numpy.histogram``; the last bin includes its edge)."""
    counts, _ = np.histogram(np.asarray(values, dtype=float), bins=np.asarray(bins, dtype=float))
    return [int(c) for c in counts]


def describe(values: Sequence[float]) -> dict[str, float | int | None]:
    """Count, min, median, max of a list of similarities (rounded to 0.01)."""
    if not values:
        return {"n": 0, "min": None, "median": None, "max": None}
    array = np.asarray(values, dtype=float)
    return {"n": int(len(array)), "min": round(float(array.min()), 2),
            "median": round(float(np.median(array)), 2), "max": round(float(array.max()), 2)}


def key_of(pair: tuple[Hashable, Hashable]) -> str:
    """``"31->12"``-style text key of an ``(old, new)`` pair, for JSON."""
    return f"{pair[0]}->{pair[1]}"
