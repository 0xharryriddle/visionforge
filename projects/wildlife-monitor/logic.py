"""Model-free camera-trap logic: from per-frame detections to a log of visits.

A trail camera records mostly empty footage. This module turns the frames in which the model
saw an animal into **visits**:

* a visit starts on the first frame with an animal and goes on while animals keep
  reappearing within ``gap_seconds``; a longer gap, or a **cut** to the next clip of the
  memory card (:class:`CutDetector`), ends it;
* a visit shorter than ``min_seconds`` is not a visit but a false trigger (one frame of a
  shadow or a leaf called "animal"), kept in a separate list with the reason;
* its **species** is a confidence-weighted vote over every detection of every frame
  (:func:`species_vote`); generic names such as "animal" mark presence but name nothing;
* **most at once** is the highest number of animals seen together for at least
  ``hold_seconds`` (:func:`peak_count`), so a one-frame double detection does not count;
* the **best snapshot** is the frame whose best animal scores highest on size, confidence,
  sharpness and being fully inside the picture (:func:`snapshot_score`).

Everything here works on numbers, strings and numpy arrays, and is unit-tested without a
model or a video.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field

import cv2
import numpy as np

# --- clips ---------------------------------------------------------------------------------


def thumbnail(frame: np.ndarray, size: tuple[int, int] = (64, 36)) -> np.ndarray:
    """A small grey version of ``frame`` (float32, 0-1) for comparing frames cheaply."""
    grey = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.resize(grey, size, interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0


def frame_change(previous: np.ndarray, current: np.ndarray) -> float:
    """Median absolute difference between two thumbnails (0 = identical, 1 = black/white).

    The median, not the mean: on a fixed camera an animal moving between two frames changes
    only the pixels it covers, while a cut to another clip (another time of day, another
    camera) changes nearly all of them.
    """
    return float(np.median(np.abs(current - previous)))


class CutDetector:
    """Finds the cuts between the clips of a reel (a camera's memory card played in a row).

    Args:
        threshold: :func:`frame_change` above which a frame starts a new clip; ``None``
            turns cut detection off (one continuous recording).
    """

    def __init__(self, threshold: float | None = 0.05) -> None:
        self.threshold = threshold
        self._previous: np.ndarray | None = None
        self.last_change = 0.0

    def update(self, frame: np.ndarray) -> bool:
        """Feed the next frame; return True when it is the first frame of a new clip."""
        if self.threshold is None:
            return False
        current = thumbnail(frame)
        previous, self._previous = self._previous, current
        if previous is None:
            return False
        self.last_change = frame_change(previous, current)
        return self.last_change > self.threshold


# --- the picture: black bars, burned-in status bar ------------------------------------------


def content_bounds(frame: np.ndarray, threshold: int = 16, step: int = 4) -> tuple[int, int,
                                                                                    int, int]:
    """``(x0, y0, x1, y1)`` of the picture inside black bars (letterbox or pillarbox).

    A 4:3 trail camera clip shown in a 16:9 frame has black bars at the sides; an animal
    touching a bar is cut off just as one touching the frame edge. Rows and columns whose
    brightest pixel (on a grid of every ``step``-th pixel) stays at or below ``threshold``
    count as bar. A frame that is black all over returns the whole frame.
    """
    height, width = frame.shape[:2]
    grid = frame[::step, ::step]
    if grid.ndim == 3:
        grid = grid.max(axis=2)
    columns = np.flatnonzero(grid.max(axis=0) > threshold)
    rows = np.flatnonzero(grid.max(axis=1) > threshold)
    if len(columns) == 0 or len(rows) == 0:
        return 0, 0, width, height
    return (int(columns[0] * step), int(rows[0] * step),
            int(min(width, (columns[-1] + 1) * step)), int(min(height, (rows[-1] + 1) * step)))


def polygon_mask(polygons: Iterable[np.ndarray], width: int, height: int) -> np.ndarray:
    """Boolean ``(height, width)`` mask of the union of pixel polygons."""
    mask = np.zeros((height, width), dtype=np.uint8)
    for points in polygons:
        cv2.fillPoly(mask, [np.asarray(points, dtype=np.int32).reshape(-1, 1, 2)], 1)
    return mask.astype(bool)


def is_cut_off(
    box: Sequence[float],
    picture: tuple[int, int, int, int],
    margin: float,
    ignore_mask: np.ndarray | None = None,
) -> bool:
    """True when ``box`` (x0, y0, x1, y1) is within ``margin`` pixels of the picture's edge
    or touches an ignored region (the camera's status bar is the picture's real bottom edge)
    - the animal is probably only partly visible."""
    x0, y0, x1, y1 = (float(value) for value in box)
    px0, py0, px1, py1 = picture
    if x0 <= px0 + margin or y0 <= py0 + margin or x1 >= px1 - margin or y1 >= py1 - margin:
        return True
    if ignore_mask is not None and ignore_mask.any():
        height, width = ignore_mask.shape
        m = int(np.ceil(margin))
        left, top = max(0, int(x0) - m), max(0, int(y0) - m)
        right, bottom = min(width, int(np.ceil(x1)) + m), min(height, int(np.ceil(y1)) + m)
        return bool(ignore_mask[top:bottom, left:right].any())
    return False


# --- best snapshot -------------------------------------------------------------------------


def sharpness(image: np.ndarray, box: Sequence[float] | None = None, size: int = 128) -> float:
    """Variance of the Laplacian of the (boxed part of the) image, resized so its longer side
    is ``size`` pixels: high for a crisp animal, low for motion blur or a soft IR frame."""
    crop = image
    if box is not None:
        x0, y0, x1, y1 = (int(round(float(v))) for v in box)
        crop = image[max(0, y0):max(0, y1), max(0, x0):max(0, x1)]
    if crop.size == 0 or min(crop.shape[:2]) < 2:
        return 0.0
    if crop.ndim == 3:
        crop = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    scale = size / max(crop.shape[:2])
    crop = cv2.resize(crop, (max(2, round(crop.shape[1] * scale)),
                             max(2, round(crop.shape[0] * scale))), interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(crop, cv2.CV_64F).var())


def snapshot_score(
    area_fraction: float,
    confidence: float,
    sharp: float,
    cut_off: bool,
    *,
    full_size: float = 0.1,
    sharp_reference: float = 100.0,
    cut_off_factor: float = 0.4,
) -> float:
    """How good a picture of one animal is, from 0 to 1.

    The product of four terms: size (``sqrt(area / full_size)``, capped at 1: an animal
    covering ``full_size`` of the picture is big enough), the model's confidence, sharpness
    (``s / (s + sharp_reference)``) and ``cut_off_factor`` when the animal touches the edge.
    """
    size = min(1.0, max(0.0, area_fraction) / full_size) ** 0.5
    crisp = sharp / (sharp + sharp_reference) if sharp > 0 else 0.0
    return size * float(confidence) * crisp * (cut_off_factor if cut_off else 1.0)


# --- visits --------------------------------------------------------------------------------


def peak_count(counts: Sequence[int], hold: int = 1,
               indices: Sequence[int] | None = None) -> int:
    """The most animals seen together for at least ``hold`` frames in a row.

    The largest ``n`` such that frames with ``n`` or more animals cover ``hold`` frames
    without a frame of fewer (but at least one) animals in between: a count of 3 on one frame
    among 2s is a double detection, not a third animal. Frames with no animal inside a visit
    are detection dropouts: they neither count nor break the run, so an animal the model only
    finds on every other frame is still one animal. ``indices`` are the frames' video indices
    (default ``0, 1, 2 ...``); each count stands for the frames up to the next one fed, so a
    live source that skips frames holds a count for as long in video time. When the frames
    with an animal cover fewer than ``hold`` frames, they all are the window.
    """
    values = np.asarray(counts, dtype=int)
    seen = values > 0
    if not seen.any():
        return 0
    frames = np.arange(len(values)) if indices is None else np.asarray(indices, dtype=int)
    if len(frames) != len(values):
        raise ValueError("one index per count")
    spans = np.append(np.diff(frames), 1)
    hold = max(1, min(int(hold), int(spans[seen].sum())))
    for level in sorted(set(values[seen].tolist()), reverse=True):
        held = 0
        for value, span in zip(values, spans, strict=True):
            if value == 0:
                continue
            held = held + span if value >= level else 0
            if held >= hold:
                return int(level)
    return int(values[seen].min())  # not reached: the lowest level holds over every frame


@dataclass(frozen=True)
class Vote:
    """Outcome of :func:`species_vote`."""

    species: str
    identified: bool
    """False when the evidence only says "animal" (or no species got enough of it)."""
    share: float
    """The winner's share of all votes, generic names included (0-1)."""
    shares: dict[str, float]
    """Every name's share of all votes, largest first."""


def species_vote(
    votes: Mapping[str, float], generic: Iterable[str] = (), min_share: float = 0.25,
    unknown: str = "animal",
) -> Vote:
    """Name a visit from its confidence-weighted votes (summed confidences per name).

    The species is the name with most votes among the specific (non-generic) names, provided
    the specific names together hold at least ``min_share`` of all votes; otherwise the
    model mostly said "animal", and the visit is reported under the generic name with most
    votes, as unidentified.
    """
    generic_names = {name.lower() for name in generic}
    total = float(sum(max(0.0, value) for value in votes.values()))
    if total <= 0:
        return Vote(unknown, False, 0.0, {})
    shares = {name: max(0.0, value) / total
              for name, value in sorted(votes.items(), key=lambda item: -item[1])}
    specific = {name: share for name, share in shares.items()
                if name.lower() not in generic_names and share > 0}
    if specific and sum(specific.values()) >= min_share:
        species = max(specific, key=specific.get)
        return Vote(species, True, shares[species], shares)
    generic_seen = {name: share for name, share in shares.items()
                    if name.lower() in generic_names and share > 0}
    species = max(generic_seen, key=generic_seen.get) if generic_seen else unknown
    return Vote(species, False, shares.get(species, 0.0), shares)


@dataclass
class Visit:
    """One visit (or a rejected, too-short one) as it is being recorded."""

    uid: int
    """Serial number of every candidate, accepted or not (keys snapshots while recording)."""
    clip: int
    first_index: int
    last_index: int
    fps: float
    counts: list[int] = field(default_factory=list)
    indices: list[int] = field(default_factory=list)
    """Video index of each entry of :attr:`counts`."""
    votes: Counter[str] = field(default_factory=Counter)
    frames_with_animal: int = 0
    best_score: float = -1.0
    best_index: int | None = None
    number: int | None = None
    """1, 2, 3 ... once accepted; ``None`` while open or when rejected."""
    end_reason: str | None = None
    reject_reason: str | None = None
    vote: Vote | None = None
    most_at_once: int = 0

    @property
    def start_s(self) -> float:
        return self.first_index / self.fps

    @property
    def end_s(self) -> float:
        """End of the last frame with an animal."""
        return (self.last_index + 1) / self.fps

    @property
    def duration_s(self) -> float:
        return self.end_s - self.start_s

    @property
    def snapshot_s(self) -> float | None:
        return None if self.best_index is None else self.best_index / self.fps


END_LEFT = "left view"
"""No animal for longer than ``gap_seconds``."""
END_CUT = "clip ended"
"""The next clip of the reel started."""
END_VIDEO = "video ended"
"""Still in view on the last frame."""


class VisitLog:
    """Turns a stream of per-frame detections into visits.

    Feed every processed frame with :meth:`update` (the names and confidences of the animals
    found on it), call :meth:`finish` once at the end, then read :attr:`visits` (accepted, in
    order) and :attr:`rejected` (too short to be a visit).

    Args:
        fps: Frames per second of the footage; ``index / fps`` is a frame's time.
        gap_seconds: A visit goes on while animals reappear within this long.
        min_seconds: Shorter visits are rejected as false triggers.
        hold_seconds: How long a number of animals must be held to count as "at once".
        generic: Names that mark presence but do not name a species ("animal", "bird").
        min_species_share: See :func:`species_vote`.
    """

    def __init__(
        self,
        fps: float,
        *,
        gap_seconds: float = 5.0,
        min_seconds: float = 1.0,
        hold_seconds: float = 0.5,
        generic: Iterable[str] = (),
        min_species_share: float = 0.25,
    ) -> None:
        if fps <= 0:
            raise ValueError("fps must be positive")
        if gap_seconds < 0 or min_seconds < 0 or hold_seconds < 0:
            raise ValueError("gap_seconds, min_seconds and hold_seconds must be >= 0")
        self.fps = fps
        self.gap_frames = gap_seconds * fps
        self.min_seconds = min_seconds
        self.hold_frames = max(1, round(hold_seconds * fps))
        self.generic = tuple(generic)
        self.min_species_share = min_species_share
        self.visits: list[Visit] = []
        self.rejected: list[Visit] = []
        self.open: Visit | None = None
        self.clip = 1
        self.clip_starts: list[int] = [0]
        self.timeline: list[tuple[int, int]] = []
        """``(index, animals in view)`` for every frame fed, for the timeline image."""
        self.last_index = -1
        self._uid = 0

    def update(
        self,
        index: int,
        names: Sequence[str],
        confidences: Sequence[float],
        *,
        cut: bool = False,
        score: float = 0.0,
    ) -> Visit | None:
        """Record frame ``index``; return the visit open after it (``None`` if none).

        ``cut`` marks the first frame of a new clip. ``score`` is this frame's snapshot
        score: the visit's best frame is the one with the highest score.
        """
        if len(names) != len(confidences):
            raise ValueError("one confidence per name")
        if index <= self.last_index:
            raise ValueError(f"frame indices must increase ({index} after {self.last_index})")
        if cut and self.last_index >= 0:
            self.clip += 1
            self.clip_starts.append(index)
            if self.open is not None:
                self._close(END_CUT)
        self.last_index = index
        count = len(names)
        self.timeline.append((index, count))
        visit = self.open
        # More than gap_seconds since the last sighting (on an empty frame, or on a live
        # source whose skipped frames jump over the gap): that visit is over.
        if visit is not None and index - visit.last_index > self.gap_frames:
            self._close(END_LEFT)
            visit = None
        if count == 0:
            if visit is not None:
                visit.counts.append(0)
                visit.indices.append(index)
            return visit
        if visit is None:
            self._uid += 1
            visit = self.open = Visit(self._uid, self.clip, index, index, self.fps)
        visit.last_index = index
        visit.counts.append(count)
        visit.indices.append(index)
        visit.frames_with_animal += 1
        for name, confidence in zip(names, confidences, strict=True):
            visit.votes[str(name)] += float(confidence)
        if score > visit.best_score:
            visit.best_score, visit.best_index = float(score), index
        return visit

    def finish(self) -> None:
        """Close the visit still open at the end of the footage."""
        if self.open is not None:
            self._close(END_VIDEO)

    def _close(self, reason: str) -> None:
        visit, self.open = self.open, None
        if visit is None:
            return
        # Trailing frames without an animal after the last sighting are not part of it.
        while visit.counts and visit.counts[-1] == 0:
            visit.counts.pop()
            visit.indices.pop()
        visit.end_reason = reason
        visit.vote = species_vote(visit.votes, self.generic, self.min_species_share)
        visit.most_at_once = peak_count(visit.counts, self.hold_frames, visit.indices)
        if visit.duration_s + 1e-9 < self.min_seconds:
            visit.reject_reason = (f"too short: {visit.duration_s:.1f} s < "
                                   f"{self.min_seconds:g} s")
            self.rejected.append(visit)
            return
        visit.number = len(self.visits) + 1
        self.visits.append(visit)

    @property
    def footage_seconds(self) -> float:
        """Length of the footage seen so far (up to the end of the last frame)."""
        return (self.last_index + 1) / self.fps

    def clips(self) -> list[tuple[int, float, float]]:
        """``(clip number, start s, end s)`` of every clip so far."""
        ends = [*self.clip_starts[1:], self.last_index + 1]
        return [(number, start / self.fps, end / self.fps)
                for number, (start, end) in enumerate(zip(self.clip_starts, ends, strict=True),
                                                      start=1)]


def empty_share(visits: Iterable[Visit], footage_seconds: float) -> float:
    """Share of the footage (0-1) outside every visit: what a person would not need to
    watch. Short gaps inside a visit count as part of it."""
    if footage_seconds <= 0:
        return 0.0
    busy = sum(visit.duration_s for visit in visits)
    return max(0.0, 1.0 - busy / footage_seconds)


def clock(seconds: float) -> str:
    """``75.25`` -> ``"1:15.2"``; ``h:mm:ss`` from an hour on.

    Rounded to tenths first, so ``59.96`` is ``"1:00.0"``, not ``"0:60.0"``."""
    seconds = round(max(0.0, float(seconds)), 1)
    if seconds >= 3600:
        hours, rest = divmod(int(seconds), 3600)
        return f"{hours}:{rest // 60:02d}:{rest % 60:02d}"
    minutes, rest = divmod(seconds, 60)
    return f"{int(minutes)}:{rest:04.1f}"


def vote_text(vote: Vote | None, top: int = 3) -> str:
    """``"moose 48% / animal 43% / bison 8%"``."""
    if vote is None or not vote.shares:
        return ""
    return " / ".join(f"{name} {share:.0%}" for name, share in list(vote.shares.items())[:top])


def species_label(visit: Visit) -> str:
    """The species, with ``?`` when the model only said "animal"."""
    if visit.vote is None:
        return "?"
    return visit.vote.species if visit.vote.identified else f"{visit.vote.species}?"


VISIT_COLUMNS = ["visit", "clip", "species", "start_s", "end_s", "duration_s", "most_at_once",
                 "ended", "snapshot_s", "votes", "snapshot"]
"""The columns of :func:`visit_rows` (with snapshot files), also for a log with no visit."""


def visit_rows(visits: Iterable[Visit], snapshot_files: Mapping[int, str] | None = None
               ) -> list[dict]:
    """The visit log as flat rows (CSV and on-screen table)."""
    rows = []
    for visit in visits:
        vote = visit.vote
        rows.append({
            "visit": visit.number,
            "clip": visit.clip,
            "species": species_label(visit),
            "start_s": round(visit.start_s, 1),
            "end_s": round(visit.end_s, 1),
            "duration_s": round(visit.duration_s, 1),
            "most_at_once": visit.most_at_once,
            "ended": visit.end_reason,
            "snapshot_s": None if visit.snapshot_s is None else round(visit.snapshot_s, 1),
            "votes": vote_text(vote),
            **({"snapshot": snapshot_files.get(visit.uid, "")} if snapshot_files is not None
               else {}),
        })
    return rows


def species_totals(visits: Iterable[Visit]) -> dict[str, dict[str, float]]:
    """Visits and seconds per reported species."""
    totals: dict[str, dict[str, float]] = {}
    for visit in visits:
        entry = totals.setdefault(species_label(visit), {"visits": 0, "seconds": 0.0})
        entry["visits"] += 1
        entry["seconds"] = round(entry["seconds"] + visit.duration_s, 1)
    return totals
