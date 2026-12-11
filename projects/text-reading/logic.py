"""Text reading: the model-free part. Turn per-frame word readings into a text log.

A text spotter reads words frame by frame, and the same physical text (a container code, a
sign) is read again on every frame it is visible on - sometimes with a character wrong, now
and then not at all, and once in a while as garbage. This module merges those readings into one
entry per physical text:

1. **Normalise** every string (:func:`normalise`) and derive a matching key that ignores case,
   accents, spaces and punctuation (:func:`match_key`: ``"Hamburg Süd"`` -> ``"HAMBURGSUD"``).
2. **Link** each reading to an entry seen recently (:class:`TextLog`): its box must overlap
   the entry's last box or lie within a short distance of it, and its key must be similar to
   the entry's (edit-distance similarity, :func:`similarity`).
3. **Vote** over the readings of an entry (:func:`vote`): the most common length wins, then
   every character position is decided by a confidence-weighted majority - a single
   flickering character (``5O4274`` once among ``504274``) is outvoted.
4. **Confirm** an entry only once it has been read on enough frames (``min_readings``), which
   drops one-frame garbage, and drop fragments of a longer entry (:func:`fragments`).
5. **Search** the log for a word, with a little tolerance for misreadings (:func:`find`).

Everything here works on plain Python values and NumPy arrays and is unit-tested without a
model.
"""

from __future__ import annotations

import re
import unicodedata
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

import numpy as np

# -- strings ---------------------------------------------------------------------------------


def normalise(text: str) -> str:
    """Unicode-normalise (NFKC: full-width and ligature forms become plain letters) and collapse
    whitespace. Case, accents and punctuation are kept: this is the text that is reported."""
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", str(text))).strip()


def fold_accents(text: str) -> str:
    """``"SÜD"`` -> ``"SUD"``: decompose and drop combining marks. Letters without an ASCII
    decomposition (``ß``, ``Ø``, CJK) are kept."""
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(char for char in decomposed if not unicodedata.combining(char))


def match_key(text: str) -> str:
    """The form texts are compared in: upper case, no accents, letters and digits only."""
    folded = fold_accents(normalise(text)).upper()
    return "".join(char for char in folded if char.isalnum())


def to_ascii(text: str) -> str:
    """Printable form for OpenCV's ASCII-only fonts: accents folded, anything else ``?``."""
    folded = fold_accents(normalise(text))
    return "".join(char if 32 <= ord(char) < 127 else "?" for char in folded)


def levenshtein(a: str, b: str) -> int:
    """Edit distance (insertions, deletions, substitutions)."""
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, char_a in enumerate(a, 1):
        current = [i]
        for j, char_b in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1,
                               previous[j - 1] + (char_a != char_b)))
        previous = current
    return previous[-1]


def similarity(a: str, b: str) -> float:
    """``1 - edit distance / longer length`` of two match keys: 1 = equal, 0 = nothing alike."""
    if not a or not b:
        return 0.0
    return 1.0 - levenshtein(a, b) / max(len(a), len(b))


def best_window_similarity(query: str, key: str) -> float:
    """How well ``query`` matches somewhere inside ``key`` (both match keys): the best
    :func:`similarity` of ``query`` against every substring of ``key`` of about its length."""
    if not query or not key:
        return 0.0
    if query in key:
        return 1.0
    if len(key) <= len(query):
        return similarity(query, key)
    best = 0.0
    for length in {len(query) - 1, len(query), len(query) + 1} - {0}:
        for start in range(0, len(key) - length + 1):
            best = max(best, similarity(query, key[start:start + length]))
    return best


def vote(texts: Sequence[str], weights: Sequence[float] | None = None) -> tuple[str, float]:
    """Combine several readings of one text into one string; return it with its agreement.

    The length (after :func:`normalise`) with the largest total weight wins; among the
    readings of that length every character position is decided by a weighted majority (ties:
    the first reading's character). Agreement is the share of the total weight of readings
    whose match key equals the result's.

    >>> vote(["504274", "5O4274", "504274"])
    ('504274', 0.666...)
    """
    texts = [normalise(text) for text in texts]
    weights = [1.0] * len(texts) if weights is None else [max(float(w), 1e-6) for w in weights]
    if len(weights) != len(texts):
        raise ValueError(f"{len(texts)} texts but {len(weights)} weights")
    pairs = [(text, weight) for text, weight in zip(texts, weights, strict=True) if text]
    if not pairs:
        return "", 0.0
    by_length: dict[int, float] = defaultdict(float)
    for text, weight in pairs:
        by_length[len(text)] += weight
    length = max(by_length, key=lambda n: (by_length[n], n))
    same = [(text, weight) for text, weight in pairs if len(text) == length]
    chars = []
    for position in range(length):
        tally: dict[str, float] = {}
        for text, weight in same:
            tally[text[position]] = tally.get(text[position], 0.0) + weight
        chars.append(max(tally, key=lambda char: tally[char]))  # first-seen wins a tie
    result = "".join(chars)
    key = match_key(result)
    total = sum(weight for _, weight in pairs)
    agreeing = sum(weight for text, weight in pairs if match_key(text) == key)
    return result, agreeing / total


# -- boxes -----------------------------------------------------------------------------------


def box_iou(a: Sequence[float], b: Sequence[float]) -> float:
    """Intersection over union of two ``xyxy`` boxes."""
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    if width <= 0 or height <= 0:
        return 0.0
    inter = width * height
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return float(inter / union) if union > 0 else 0.0


def containment(inner: Sequence[float], outer: Sequence[float]) -> float:
    """Share of ``inner``'s area that lies inside ``outer`` (``xyxy`` boxes)."""
    width = min(inner[2], outer[2]) - max(inner[0], outer[0])
    height = min(inner[3], outer[3]) - max(inner[1], outer[1])
    area = (inner[2] - inner[0]) * (inner[3] - inner[1])
    if width <= 0 or height <= 0 or area <= 0:
        return 0.0
    return float(width * height / area)


def centre_shift(a: Sequence[float], b: Sequence[float]) -> float:
    """Distance between the centres of two ``xyxy`` boxes, in heights of the taller one."""
    dx = (a[0] + a[2] - b[0] - b[2]) / 2
    dy = (a[1] + a[3] - b[1] - b[3]) / 2
    height = max(a[3] - a[1], b[3] - b[1], 1e-6)
    return float(np.hypot(dx, dy) / height)


def shift_box(box: Sequence[float], shift: tuple[float, float]
              ) -> tuple[float, float, float, float]:
    """An ``xyxy`` box moved by ``(dx, dy)``."""
    dx, dy = shift
    return (box[0] + dx, box[1] + dy, box[2] + dx, box[3] + dy)


def estimate_shift(boxes: Sequence[Sequence[float]], previous: Sequence[Sequence[float]],
                   max_shift: float = 4.0, min_pairs: int = 2) -> tuple[float, float]:
    """How far the whole picture moved since ``previous`` (a camera pan), from boxes alone.

    Every box is paired with the nearest previous box of about the same size (width and height
    within a factor 1.5) whose centre is at most ``max_shift`` box heights away; the median
    displacement of the pairs is the shift. Fewer than ``min_pairs`` pairs: ``(0, 0)``.
    The median ignores the few texts that move on their own (a truck driving off).
    """
    moves = []
    for box in boxes:
        width, height = box[2] - box[0], box[3] - box[1]
        best = None
        for other in previous:
            other_w, other_h = other[2] - other[0], other[3] - other[1]
            if min(width, other_w) <= 0 or min(height, other_h) <= 0:
                continue
            if max(width / other_w, other_w / width) > 1.5 or \
                    max(height / other_h, other_h / height) > 1.5:
                continue
            distance = centre_shift(box, other)
            if distance <= max_shift and (best is None or distance < best[0]):
                best = (distance, other)
        if best is not None:
            other = best[1]
            moves.append(((box[0] + box[2] - other[0] - other[2]) / 2,
                          (box[1] + box[3] - other[1] - other[3]) / 2))
    if len(moves) < min_pairs:
        return 0.0, 0.0
    dx, dy = np.median(np.array(moves), axis=0)
    return float(dx), float(dy)


def point_in_polygon(point: Sequence[float], polygon: np.ndarray) -> bool:
    """Ray casting; ``polygon`` is ``(N, 2)``."""
    x, y = point
    inside = False
    points = np.asarray(polygon, dtype=float)
    for (x0, y0), (x1, y1) in zip(points, np.roll(points, -1, axis=0), strict=True):
        if (y0 > y) != (y1 > y) and x < x0 + (y - y0) * (x1 - x0) / (y1 - y0):
            inside = not inside
    return inside


# -- the log ---------------------------------------------------------------------------------


@dataclass(frozen=True)
class Reading:
    """One word read on one frame."""

    time_s: float
    frame: int
    text: str
    confidence: float
    box: tuple[float, float, float, float]
    """Axis-aligned bounds ``x0, y0, x1, y1`` in pixels."""
    corners: tuple[tuple[float, float], ...] = ()
    """The rotated box, four ``(x, y)`` corners (optional; used for drawing)."""
    read: bool = True
    """``False`` for a *sighting*: the box was detected where a settled entry already is and
    was not read again (see :meth:`TextLog.settled_matches`). Sightings extend the time an
    entry is seen but do not vote."""

    @property
    def key(self) -> str:
        return match_key(self.text)


@dataclass
class TextEntry:
    """One physical text and every reading (and sighting) linked to it."""

    id: int
    readings: list[Reading] = field(default_factory=list)
    """In time order; sightings (``read=False``) included."""
    _voted: tuple[str, float] | None = field(default=None, repr=False, compare=False)

    def add(self, reading: Reading) -> None:
        if not self.readings and not reading.read:
            raise ValueError("an entry starts with a real reading, not a sighting")
        self.readings.append(reading)
        if reading.read:
            self._voted = None

    @property
    def reads(self) -> list[Reading]:
        """The readings that were really read (sightings left out)."""
        return [reading for reading in self.readings if reading.read]

    @property
    def first(self) -> Reading:
        return self.readings[0]

    @property
    def last(self) -> Reading:
        return self.readings[-1]

    @property
    def last_read(self) -> Reading:
        return next(r for r in reversed(self.readings) if r.read)

    @property
    def best(self) -> Reading:
        """The most confident reading (the first of equals)."""
        return max(self.reads, key=lambda r: r.confidence)

    def voted(self) -> tuple[str, float]:
        if self._voted is None:
            reads = self.reads
            self._voted = vote([r.text for r in reads], [r.confidence for r in reads])
        return self._voted

    @property
    def text(self) -> str:
        return self.voted()[0]

    @property
    def key(self) -> str:
        return match_key(self.text)

    def variants(self, limit: int = 3) -> list[str]:
        """The distinct raw readings, most frequent first (ties: earliest)."""
        counts: dict[str, int] = {}
        for reading in self.reads:
            text = normalise(reading.text)
            counts[text] = counts.get(text, 0) + 1
        return sorted(counts, key=lambda text: -counts[text])[:limit]


@dataclass(frozen=True)
class LinkSettings:
    min_similarity: float = 0.6
    """Smallest :func:`similarity` of match keys for a reading to join an entry."""
    min_iou: float = 0.2
    """A reading joins an entry whose last box it overlaps at least this much ..."""
    max_shift: float = 2.0
    """... or whose last box centre is at most this many box heights away (camera or object
    moved between two read frames)."""
    max_gap_s: float = 4.0
    """An entry not seen for longer than this is closed; the same text later becomes a new
    entry."""


@dataclass(frozen=True)
class SettleSettings:
    """When a text is known well enough to stop reading it on every frame.

    The recognizer is the slow part. An entry with ``min_reads`` readings that agree at least
    ``min_agreement`` is *settled*: a detected box that overlaps its last box by ``min_iou``
    or more is taken as the same text again without reading it - unless the entry has not
    been read for ``reread_after_s`` seconds, so a settled text is still checked regularly
    (and a different text that takes its place is noticed). An entry read ``max_reads`` times
    is settled whatever its agreement: a text that keeps flickering between two readings
    (``45G1`` / ``4561``) would otherwise be read on every frame without the vote changing.
    """

    enabled: bool = True
    min_reads: int = 4
    min_agreement: float = 0.75
    max_reads: int = 12
    min_iou: float = 0.6
    reread_after_s: float = 1.0


class FailedReads:
    """Places where the recognizer could not read a word (nothing, or not sure enough).

    A box at such a place is usually a logo, a pattern or text too blurred to read, and it
    tends to stay so for a while: :meth:`covers` lets the caller skip it for ``within_s``
    seconds instead of reading it again on every read frame.
    """

    def __init__(self) -> None:
        self.places: list[tuple[float, tuple[float, float, float, float], tuple[float, float]]]
        self.places = []

    def add(self, time_s: float, box: Sequence[float],
            camera: tuple[float, float] = (0.0, 0.0)) -> None:
        self.places.append((time_s, tuple(float(v) for v in box), camera))

    def covers(self, box: Sequence[float], time_s: float, within_s: float, min_iou: float,
               camera: tuple[float, float] = (0.0, 0.0)) -> bool:
        """Whether ``box`` is at a place (moved with the camera since) that failed less than
        ``within_s`` seconds before ``time_s``; older places are forgotten."""
        self.places = [p for p in self.places if time_s - p[0] < within_s]
        for _, place, then in self.places:
            moved = shift_box(place, (camera[0] - then[0], camera[1] - then[1]))
            if box_iou(box, moved) >= min_iou:
                return True
        return False


class TextLog:
    """Links readings across frames into :class:`TextEntry` objects.

    Call :meth:`update` once per read frame with that frame's readings, in time order. With a
    moving camera, call :meth:`follow` first with all the boxes detected on that frame.
    """

    def __init__(self, settings: LinkSettings | None = None) -> None:
        self.settings = settings or LinkSettings()
        self.entries: list[TextEntry] = []
        self.camera: tuple[float, float] = (0.0, 0.0)
        """How far the picture has moved since the start (sum of :meth:`follow` steps)."""
        self._camera_at: dict[int, tuple[float, float]] = {}

    def follow(self, boxes: Sequence[Sequence[float]], time_s: float) -> tuple[float, float]:
        """Estimate how far the camera moved the picture since the last read frame from this
        frame's ``boxes`` (:func:`estimate_shift` against the active entries' last boxes) and
        add it to :attr:`camera`; returns the step."""
        previous = [shift_box(entry.last.box, self.shift_of(entry))
                    for entry in self.active(time_s)]
        step = estimate_shift(boxes, previous)
        self.camera = (self.camera[0] + step[0], self.camera[1] + step[1])
        return step

    def shift_of(self, entry: TextEntry) -> tuple[float, float]:
        """How far the camera moved the picture since ``entry`` was last seen."""
        then = self._camera_at.get(entry.id, self.camera)
        return self.camera[0] - then[0], self.camera[1] - then[1]

    def known_place(self, box: Sequence[float], time_s: float, min_iou: float) -> bool:
        """Whether ``box`` overlaps (at least ``min_iou``) the last box of an active entry,
        moved with the camera."""
        return any(box_iou(box, shift_box(entry.last.box, self.shift_of(entry))) >= min_iou
                   for entry in self.active(time_s))

    def _add(self, entry: TextEntry, reading: Reading) -> None:
        entry.add(reading)
        self._camera_at[entry.id] = self.camera

    def active(self, time_s: float) -> list[TextEntry]:
        """Entries that a reading at ``time_s`` may still join (not yet seen at that time)."""
        return [entry for entry in self.entries
                if time_s - entry.last.time_s <= self.settings.max_gap_s
                and entry.last.time_s < time_s]

    def is_settled(self, entry: TextEntry, time_s: float, settle: SettleSettings) -> bool:
        reads = entry.reads
        return (settle.enabled and len(reads) >= settle.min_reads
                and (entry.voted()[1] >= settle.min_agreement or len(reads) >= settle.max_reads)
                and time_s - reads[-1].time_s < settle.reread_after_s)

    def settled_matches(self, boxes: Sequence[Sequence[float]], time_s: float,
                        settle: SettleSettings) -> dict[int, TextEntry]:
        """Which detected boxes need not be read: ``{box index: settled entry}``.

        Each settled, active entry takes at most one box (the one it overlaps most, at least
        ``settle.min_iou``, after moving the entry's last box with the camera), and
        each box at most one entry.
        """
        candidates = [entry for entry in self.active(time_s)
                      if self.is_settled(entry, time_s, settle)]
        pairs = []
        for b_index, box in enumerate(boxes):
            for e_index, entry in enumerate(candidates):
                iou = box_iou(box, shift_box(entry.last.box, self.shift_of(entry)))
                if iou >= settle.min_iou:
                    pairs.append((iou, b_index, e_index))
        matched: dict[int, TextEntry] = {}
        taken: set[int] = set()
        for _, b_index, e_index in sorted(pairs, key=lambda p: (-p[0], p[1], p[2])):
            if b_index in matched or e_index in taken:
                continue
            matched[b_index] = candidates[e_index]
            taken.add(e_index)
        return matched

    def sight(self, entry: TextEntry, time_s: float, frame: int,
              box: Sequence[float], corners: Sequence[Sequence[float]] = ()) -> Reading:
        """Record that ``entry`` was seen again (not read) in ``box``."""
        sighting = Reading(time_s=time_s, frame=frame, text=entry.text,
                           confidence=entry.best.confidence,
                           box=tuple(float(v) for v in box),
                           corners=tuple((float(x), float(y)) for x, y in corners), read=False)
        self._add(entry, sighting)
        return sighting

    def link_score(self, reading: Reading, entry: TextEntry) -> float | None:
        """How well ``reading`` fits ``entry``; ``None`` = it does not fit at all.

        Position is compared twice - with the entry's last box where it was and moved with the
        camera (:meth:`shift_of`) - and the better of the two counts, so a wrong camera
        estimate cannot break a link that holds without it.
        """
        settings = self.settings
        last = entry.last.box
        moved = shift_box(last, self.shift_of(entry))
        iou = max(box_iou(reading.box, last), box_iou(reading.box, moved))
        distance = min(centre_shift(reading.box, last), centre_shift(reading.box, moved))
        if iou < settings.min_iou and distance > settings.max_shift:
            return None
        key = reading.key
        alike = max(similarity(key, entry.key), similarity(key, entry.last_read.key))
        if alike < settings.min_similarity:
            return None
        return alike + iou

    def update(self, readings: Iterable[Reading]) -> list[int]:
        """Add one frame's readings; return the entry id given to each, in order."""
        readings = list(readings)
        if not readings:
            return []
        time_s = readings[0].time_s
        if any(reading.time_s != time_s for reading in readings):
            raise ValueError("update() takes the readings of one frame at a time")
        if not all(reading.read for reading in readings):
            raise ValueError("update() takes real readings; record sightings with sight()")
        candidates = self.active(time_s)
        pairs = []
        for r_index, reading in enumerate(readings):
            for e_index, entry in enumerate(candidates):
                score = self.link_score(reading, entry)
                if score is not None:
                    pairs.append((score, r_index, e_index))
        assigned: dict[int, TextEntry] = {}
        taken: set[int] = set()
        for _, r_index, e_index in sorted(pairs, key=lambda p: (-p[0], p[1], p[2])):
            if r_index in assigned or e_index in taken:
                continue
            assigned[r_index] = candidates[e_index]
            taken.add(e_index)
        ids = []
        for r_index, reading in enumerate(readings):
            entry = assigned.get(r_index)
            if entry is None:
                entry = TextEntry(id=len(self.entries) + 1)
                self.entries.append(entry)
            self._add(entry, reading)
            ids.append(entry.id)
        return ids

    def confirmed(self, min_readings: int = 2, min_length: int = 2,
                  drop_fragments: bool = True) -> list[TextEntry]:
        """Entries that count: read on at least ``min_readings`` frames, with at least
        ``min_length`` letters or digits, and (optionally) not a fragment of a longer entry."""
        entries = [entry for entry in self.entries
                   if len(entry.reads) >= min_readings and len(entry.key) >= min_length]
        if drop_fragments:
            dropped = {entry.id for entry in fragments(entries)}
            entries = [entry for entry in entries if entry.id not in dropped]
        return entries


def overlap_in_time(a: TextEntry, b: TextEntry) -> bool:
    return a.first.time_s <= b.last.time_s and b.first.time_s <= a.last.time_s


def fragments(entries: Sequence[TextEntry], min_containment: float = 0.7,
              min_similarity: float = 0.8) -> list[TextEntry]:
    """Entries that are a piece of a longer entry: their text matches part of its text
    (``"HAMB"`` inside ``"HAMBURG"``) and their box lies (mostly) inside the longer one's - on
    at least half of the frames where both were seen, or, if they never were on the same
    frame, at the time of the small entry's best reading. This happens when the detector
    boxes a whole word on some frames and a piece of it on others, or both on the same frame.
    """
    found = []
    for small in entries:
        for big in entries:
            if big is small or len(big.key) <= len(small.key) or not overlap_in_time(small, big):
                continue
            if best_window_similarity(small.key, big.key) < min_similarity:
                continue
            if _inside_share(small, big, min_containment) >= 0.5:
                found.append(small)
                break
    return found


def _inside_share(small: TextEntry, big: TextEntry, min_containment: float) -> float:
    """Share of the frames both entries were seen on where ``small``'s box is inside ``big``'s
    (1 or 0 by the best reading's time if they share no frame)."""
    big_boxes = {reading.frame: reading.box for reading in big.readings}
    shared = [(reading.box, big_boxes[reading.frame]) for reading in small.readings
              if reading.frame in big_boxes]
    if not shared:
        near = min(big.readings, key=lambda r: abs(r.time_s - small.best.time_s)).box
        return float(containment(small.best.box, near) >= min_containment)
    inside = sum(containment(box, other) >= min_containment for box, other in shared)
    return inside / len(shared)


# -- search ----------------------------------------------------------------------------------


def find(entries: Iterable[TextEntry], word: str, min_similarity: float = 0.8
         ) -> list[tuple[TextEntry, float]]:
    """Entries whose text contains ``word`` (compared as match keys, so case, accents, spaces
    and punctuation do not matter), allowing small misreadings: the best match of ``word``
    inside the entry's text must reach ``min_similarity``. Sorted by first appearance."""
    hits = []
    for entry in entries:
        score = match_score(word, entry.text)
        if score >= min_similarity:
            hits.append((entry, score))
    return sorted(hits, key=lambda hit: (hit[0].first.time_s, hit[0].id))


def match_score(word: str, text: str) -> float:
    """How well ``word`` occurs in ``text`` (0-1), ignoring case, accents, spaces and
    punctuation; 1 = it occurs exactly."""
    query = match_key(word)
    if not query:
        raise ValueError(f"Nothing to search for in {word!r} (no letters or digits).")
    return best_window_similarity(query, match_key(text))


def format_clock(seconds: float) -> str:
    """``75.3`` -> ``"1:15.3"``; rounded to tenths first, so ``59.96`` is ``"1:00.0"``."""
    minutes, rest = divmod(round(max(0.0, float(seconds)), 1), 60)
    return f"{int(minutes)}:{rest:04.1f}"


def relative_box(box: Sequence[float], width: int, height: int) -> list[float]:
    """``xyxy`` pixels -> fractions of the frame, rounded to 3 decimals."""
    return [round(box[0] / width, 3), round(box[1] / height, 3), round(box[2] / width, 3),
            round(box[3] / height, 3)]


def describe_position(box: Sequence[float], width: int, height: int) -> str:
    """A coarse place in the frame for a human: ``"top left"``, ``"centre"``, ``"bottom right"``."""
    x = (box[0] + box[2]) / 2 / width
    y = (box[1] + box[3]) / 2 / height
    row = "top" if y < 1 / 3 else "bottom" if y > 2 / 3 else "middle"
    column = "left" if x < 1 / 3 else "right" if x > 2 / 3 else "centre"
    if row == "middle":
        return "centre" if column == "centre" else column
    return row if column == "centre" else f"{row} {column}"
