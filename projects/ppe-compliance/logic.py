"""PPE compliance decisions, without a model: which item on a person crop is the head, whether
it is a hard hat, whether the torso shows high-visibility colours, the per-track debounce, the
violation log with its snapshots, the compliance share over time and the scene-cut detector.

The pipeline feeds these functions what the models found; everything here is plain numpy and
OpenCV on arrays, so ``tests/test_ppe_compliance.py`` checks every rule on synthetic input.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

import cv2
import numpy as np

YES, NO, UNKNOWN = "yes", "no", "unknown"
HARD_HAT, VEST = "hard_hat", "vest"
ITEMS = (HARD_HAT, VEST)
ITEM_LABELS = {HARD_HAT: "hard hat", VEST: "vest"}

COMPLIANT, VIOLATION, PENDING, TOO_SMALL = "compliant", "violation", "pending", "too small"
"""Status of a person at one moment: every required item worn; at least one required item
missing (debounced); not decided yet (or not visible); too small in the frame to judge."""

Box = tuple[float, float, float, float]


# --------------------------------------------------------------------------- hard hat


@dataclass(frozen=True)
class Item:
    """One thing the open-vocabulary model found on a person crop, in frame pixels."""

    name: str
    confidence: float
    box: Box


@dataclass(frozen=True)
class HatRules:
    """How the head item of a person is chosen and read (see README "How it decides")."""

    hat_names: tuple[str, ...] = ("safety helmet", "helmet")
    head_names: tuple[str, ...] = ("safety helmet", "helmet", "baseball hat", "cap", "hair")
    head_band: tuple[float, float] = (-0.1, 0.3)
    """An item is on the head when its centre lies in this band of the person box's height,
    measured from the top of the box (-0.1 = a little above it, 0.3 = 30 % down)."""
    min_coverage: float = 0.1
    """Share of the item's box the person's own mask must cover (and no other person's more)."""
    min_confidence: float = 0.1
    """A hat name below this confidence reads as no hat."""


def box_coverage(mask: np.ndarray, box: Box) -> float:
    """Share of ``box`` (frame pixels) covered by a full-frame boolean ``mask``."""
    height, width = mask.shape[:2]
    x0, y0 = max(0, int(round(box[0]))), max(0, int(round(box[1])))
    x1, y1 = min(width, int(round(box[2]))), min(height, int(round(box[3])))
    if x1 <= x0 or y1 <= y0:
        return 0.0
    return float(mask[y0:y1, x0:x1].mean())


def pick_head_item(items: Sequence[Item], person_box: Box, own_cover: Sequence[float],
                   other_cover: Sequence[float], rules: HatRules) -> Item | None:
    """The item that decides the hat question: the most confident head-type item whose centre
    is in the head band of ``person_box`` and that belongs to this person - its box is covered
    by this person's mask at least ``min_coverage``, and by no other person's mask more.

    ``own_cover[i]`` / ``other_cover[i]`` are item ``i``'s coverage by this person's mask and
    the largest coverage by any other person's mask.
    """
    _, top, _, bottom = person_box
    height = bottom - top
    low, high = top + rules.head_band[0] * height, top + rules.head_band[1] * height
    head_names = {name.lower() for name in rules.head_names}
    best: Item | None = None
    for item, own, other in zip(items, own_cover, other_cover, strict=True):
        centre_y = (item.box[1] + item.box[3]) / 2
        if item.name.lower() not in head_names or not low <= centre_y <= high:
            continue
        if own < rules.min_coverage or own < other:
            continue
        if best is None or item.confidence > best.confidence:
            best = item
    return best


def read_hat(item: Item | None, rules: HatRules) -> tuple[str, float]:
    """``(yes / no / unknown, confidence)`` for the head item: no head item is unknown (the
    head may be hidden or out of the frame), a hat name at ``min_confidence`` or more is yes,
    any other head item (cap, hair, a weak helmet) is no."""
    if item is None:
        return UNKNOWN, 0.0
    hat_names = {name.lower() for name in rules.hat_names}
    if item.name.lower() in hat_names and item.confidence >= rules.min_confidence:
        return YES, float(item.confidence)
    return NO, float(item.confidence)


# --------------------------------------------------------------------------- vest


@dataclass(frozen=True)
class VestRules:
    """High-visibility colours on the torso (OpenCV HSV: hue 0-180, saturation and value 0-255)."""

    yellow_hue: tuple[int, int] = (24, 45)
    """Fluorescent yellow to lime (48-90 degrees)."""
    yellow_min_s: int = 60
    yellow_min_v: int = 140
    orange_hue: tuple[int, int] = (172, 18)
    """Fluorescent orange-red, wrapping through 0 (344-36 degrees)."""
    orange_min_s: int = 120
    orange_min_v: int = 120
    torso_band: tuple[float, float] = (0.15, 0.55)
    """Rows of the person box searched, as fractions of its height from the top."""
    min_share: float = 0.05
    """Share of the person's mask pixels in the band that must be high-visibility."""
    min_pixels: int = 100
    """Fewer mask pixels in the band: unknown."""


def hivis_pixels(hsv: np.ndarray, rules: VestRules) -> np.ndarray:
    """Boolean map of high-visibility yellow/lime and orange pixels in an HSV image."""
    hue, sat, val = (hsv[..., i].astype(np.int16) for i in range(3))
    yellow = ((hue >= rules.yellow_hue[0]) & (hue <= rules.yellow_hue[1])
              & (sat >= rules.yellow_min_s) & (val >= rules.yellow_min_v))
    orange = (((hue >= rules.orange_hue[0]) | (hue <= rules.orange_hue[1]))
              & (sat >= rules.orange_min_s) & (val >= rules.orange_min_v))
    return yellow | orange


def hivis_share(frame: np.ndarray, mask: np.ndarray, box: Box, rules: VestRules) -> float | None:
    """Share of high-visibility pixels among the person's mask pixels in the torso band of
    ``box``; ``None`` when the band holds fewer than ``min_pixels`` mask pixels."""
    height, width = mask.shape[:2]
    top, bottom = box[1], box[3]
    y0 = max(0, int(top + rules.torso_band[0] * (bottom - top)))
    y1 = min(height, int(top + rules.torso_band[1] * (bottom - top)))
    x0, x1 = max(0, int(box[0])), min(width, int(np.ceil(box[2])))
    if y1 <= y0 or x1 <= x0:
        return None
    region = mask[y0:y1, x0:x1]
    count = int(region.sum())
    if count < rules.min_pixels:
        return None
    hsv = cv2.cvtColor(np.ascontiguousarray(frame[y0:y1, x0:x1]), cv2.COLOR_BGR2HSV)
    return float(hivis_pixels(hsv, rules)[region].mean())


def read_vest(share: float | None, rules: VestRules) -> tuple[str, float]:
    """``(yes / no / unknown, share)``."""
    if share is None:
        return UNKNOWN, 0.0
    return (YES if share >= rules.min_share else NO), float(share)


# --------------------------------------------------------------------------- debounce


@dataclass(frozen=True)
class DebounceRules:
    """How single readings become a decided state per person and item."""

    window_s: float = 1.5
    """Readings older than this are forgotten."""
    min_votes: int = 3
    """Known readings (yes or no) needed in the window before a state is decided."""
    agree: float = 0.6
    """Share of those readings that must agree to set (or change) the state."""
    check_every_s: float = 0.4
    """Time between two readings of one person (the models run at this rate per person)."""
    lost_s: float = 2.0
    """A person not seen for this long has left: an open violation is closed."""


class ItemState:
    """Debounced yes / no / unknown for one item of one person.

    The state only changes when ``agree`` of at least ``min_votes`` known readings within the
    last ``window_s`` say so; unknown readings never change it. ``no_since`` is the time of the
    first "no" reading since the last "yes" one - where a violation is taken to start.
    """

    def __init__(self, rules: DebounceRules) -> None:
        self.rules = rules
        self.readings: deque[tuple[float, str]] = deque()
        self.state = UNKNOWN
        self.no_since: float | None = None

    def observe(self, t: float, reading: str) -> str:
        if reading == NO and self.no_since is None:
            self.no_since = t
        elif reading == YES:
            self.no_since = None
        self.readings.append((t, reading))
        while self.readings and self.readings[0][0] < t - self.rules.window_s - 1e-9:
            self.readings.popleft()
        known = [r for _, r in self.readings if r != UNKNOWN]
        if len(known) >= self.rules.min_votes:
            for value in (YES, NO):
                if known.count(value) / len(known) >= self.rules.agree:
                    self.state = value
        return self.state


# --------------------------------------------------------------------------- people, violations


@dataclass
class Snapshot:
    """A crop of the person at one reading, kept as evidence for a violation."""

    t: float
    area: float
    crop: np.ndarray
    missing: tuple[str, ...]


@dataclass
class Violation:
    """One episode of a person missing at least one required item."""

    number: int
    person_id: int
    shot: int
    start_s: float
    confirmed_s: float
    missing: list[str]
    end_s: float | None = None
    ended_by: str = ""
    snapshot: Snapshot | None = None

    @property
    def duration_s(self) -> float:
        return (self.end_s if self.end_s is not None else self.confirmed_s) - self.start_s


@dataclass
class Person:
    """A tracked person within one shot, with debounced item states and accumulated time."""

    person_id: int
    shot: int
    tracker_id: int
    first_s: float
    rules: DebounceRules
    last_s: float = 0.0
    last_check_s: float | None = None
    readings: int = 0
    items: dict[str, ItemState] = field(default_factory=dict)
    seconds: dict[str, float] = field(default_factory=dict)
    item_seconds: dict[str, dict[str, float]] = field(default_factory=dict)
    small: bool = False
    candidates: deque = field(default_factory=deque)
    violation: Violation | None = None
    violations: list[Violation] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.last_s = self.first_s
        self.items = {item: ItemState(self.rules) for item in ITEMS}
        self.seconds = {s: 0.0 for s in (COMPLIANT, VIOLATION, PENDING, TOO_SMALL)}
        self.item_seconds = {item: {YES: 0.0, NO: 0.0, UNKNOWN: 0.0} for item in ITEMS}

    def status(self, required: Sequence[str]) -> str:
        if self.small:
            return TOO_SMALL
        states = [self.items[item].state for item in required]
        if NO in states:
            return VIOLATION
        if states and all(state == YES for state in states):
            return COMPLIANT
        return PENDING

    def verdict(self, item: str) -> str:
        """The state this person held for most of their decided time (yes / no / unknown)."""
        seconds = self.item_seconds[item]
        if seconds[YES] == 0 and seconds[NO] == 0:
            return UNKNOWN
        return YES if seconds[YES] >= seconds[NO] else NO


def snapshot_area(box: Box) -> float:
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


class ComplianceMonitor:
    """Follows every person through the video and keeps the violation log.

    Per frame the pipeline calls :meth:`seen` for each tracked person; when :meth:`due` says
    so it measures the person and calls :meth:`observe` with the readings. :meth:`new_shot`
    (scene cut), :meth:`expire` and :meth:`finish` close what is open.
    """

    def __init__(self, required: Sequence[str] = ITEMS,
                 rules: DebounceRules | None = None) -> None:
        unknown = sorted(set(required) - set(ITEMS))
        if unknown or not required:
            raise ValueError(f"required must be a non-empty subset of {list(ITEMS)}, "
                             f"got {list(required)}")
        self.required = tuple(item for item in ITEMS if item in required)
        self.rules = rules or DebounceRules()
        self.shot = 1
        self.shot_starts = [0.0]
        self.active: dict[int, Person] = {}
        self.people: list[Person] = []
        self.violations: list[Violation] = []

    # ------------------------------------------------------------------ per frame

    def person(self, tracker_id: int, t: float) -> Person:
        person = self.active.get(tracker_id)
        if person is None:
            person = Person(len(self.people) + 1, self.shot, tracker_id, t, self.rules)
            self.active[tracker_id] = person
            self.people.append(person)
        return person

    def seen(self, tracker_id: int, t: float, dt: float, *, small: bool = False) -> Person:
        """Record that a tracked person is in view at ``t`` (for ``dt`` seconds of video)."""
        person = self.person(tracker_id, t)
        person.last_s = t
        person.small = small
        person.seconds[person.status(self.required)] += dt
        if not small:
            for item in ITEMS:
                person.item_seconds[item][person.items[item].state] += dt
        return person

    def due(self, tracker_id: int, t: float) -> bool:
        """Whether this person should be measured now: never yet, or ``check_every_s`` ago."""
        person = self.active.get(tracker_id)
        if person is None or person.last_check_s is None:
            return True
        return t - person.last_check_s >= self.rules.check_every_s - 1e-6

    def observe(self, tracker_id: int, t: float, readings: dict[str, str], *,
                box: Box | None = None, crop: np.ndarray | None = None) -> Person:
        """Feed one set of readings (``{item: yes/no/unknown}``) of a person at ``t``.

        ``crop`` (with ``box``, for its size) is kept as a candidate snapshot when a required
        item reads "no"; a violation keeps the largest such crop.
        """
        person = self.person(tracker_id, t)
        person.last_check_s = t
        person.readings += 1
        for item, reading in readings.items():
            person.items[item].observe(t, reading)
        missing_now = tuple(item for item in self.required if readings.get(item) == NO)
        if crop is not None and missing_now:
            area = snapshot_area(box) if box is not None else float(crop.shape[0] * crop.shape[1])
            person.candidates.append(Snapshot(t, area, crop, missing_now))
        while person.candidates and person.candidates[0].t < t - self.rules.window_s - 1e-9:
            person.candidates.popleft()
        self._update_violation(person, t)
        return person

    def _update_violation(self, person: Person, t: float) -> None:
        missing = [item for item in self.required if person.items[item].state == NO]
        if person.violation is None and missing:
            starts = [person.items[item].no_since for item in missing]
            start = min((s for s in starts if s is not None), default=t)
            self.open_violation(person, start, t, missing)
        elif person.violation is not None:
            if not missing:
                self.close_violation(person, t, "complied")
                return
            for item in missing:
                if item not in person.violation.missing:
                    person.violation.missing.append(item)
        if person.violation is not None:
            for candidate in person.candidates:
                if not set(candidate.missing) & set(person.violation.missing):
                    continue
                if person.violation.snapshot is None or \
                        candidate.area > person.violation.snapshot.area:
                    person.violation.snapshot = candidate

    def open_violation(self, person: Person, start: float, confirmed: float,
                       missing: list[str]) -> Violation:
        violation = Violation(len(self.violations) + 1, person.person_id, person.shot, start,
                              confirmed, [m for m in self.required if m in missing])
        person.violation = violation
        person.violations.append(violation)
        self.violations.append(violation)
        return violation

    def close_violation(self, person: Person, end: float, reason: str) -> None:
        if person.violation is not None:
            person.violation.end_s = max(end, person.violation.start_s)
            person.violation.ended_by = reason
            person.violation = None

    def expire(self, t: float) -> None:
        """Close the violations of people not seen for ``lost_s`` (they left the view)."""
        for person in self.active.values():
            if person.violation is not None and t - person.last_s > self.rules.lost_s:
                self.close_violation(person, person.last_s, "left view")

    def new_shot(self, t: float) -> None:
        """A scene cut: everyone of the previous shot is gone; ids start again."""
        for person in self.active.values():
            self.close_violation(person, person.last_s, "scene cut")
        self.active.clear()
        self.shot += 1
        self.shot_starts.append(t)

    def finish(self) -> None:
        for person in self.active.values():
            self.close_violation(person, person.last_s, "video end")

    # ------------------------------------------------------------------ results

    def open_count(self) -> int:
        return sum(person.violation is not None for person in self.active.values())

    def compliance_share(self, people: Iterable[Person] | None = None) -> float | None:
        """Compliant share of the person-seconds whose status was decided (compliant or in
        violation); ``None`` when nothing was decided."""
        people = self.people if people is None else list(people)
        good = sum(p.seconds[COMPLIANT] for p in people)
        bad = sum(p.seconds[VIOLATION] for p in people)
        return good / (good + bad) if good + bad > 0 else None


# --------------------------------------------------------------------------- over time


class Timeline:
    """Person-seconds per status in fixed time bins: the compliance share over time."""

    def __init__(self, bin_s: float = 1.0) -> None:
        if bin_s <= 0:
            raise ValueError("bin_s must be positive")
        self.bin_s = bin_s
        self.bins: dict[int, dict[str, float]] = {}

    def add(self, t: float, statuses: Sequence[str], dt: float) -> None:
        """Add one frame at ``t`` lasting ``dt`` seconds with these people's statuses."""
        row = self.bins.setdefault(int(t // self.bin_s), {"seconds": 0.0, COMPLIANT: 0.0,
                                                           VIOLATION: 0.0, PENDING: 0.0,
                                                           TOO_SMALL: 0.0})
        row["seconds"] += dt
        for status in statuses:
            row[status] += dt

    def rows(self) -> list[dict]:
        rows = []
        for index in sorted(self.bins):
            row = self.bins[index]
            span = row["seconds"] or self.bin_s
            decided = row[COMPLIANT] + row[VIOLATION]
            rows.append({
                "time_s": round(index * self.bin_s, 2),
                "people": round((decided + row[PENDING]) / span, 2),
                "compliant": round(row[COMPLIANT] / span, 2),
                "in_violation": round(row[VIOLATION] / span, 2),
                "pending": round(row[PENDING] / span, 2),
                "too_small": round(row[TOO_SMALL] / span, 2),
                "compliance_pct": round(100 * row[COMPLIANT] / decided, 1) if decided else "",
            })
        return rows


# --------------------------------------------------------------------------- scene cuts


@dataclass(frozen=True)
class CutRules:
    threshold: float = 0.3
    """Bhattacharyya distance between the colour histograms of consecutive frames (0 = same
    colours, 1 = no overlap) from which the picture counts as a new shot."""
    min_gap_s: float = 1.0
    """No second cut within this time (a fade or a flash is one event)."""


class SceneCutDetector:
    """Finds hard cuts between shots from the colour histogram of a small copy of each frame.

    Camera motion and people moving change the histogram little; a cut to another place
    changes most of it.
    """

    SIZE = (96, 54)
    BINS = (12, 6, 6)

    def __init__(self, rules: CutRules | None = None) -> None:
        self.rules = rules or CutRules()
        self.previous: np.ndarray | None = None
        self.last_cut: float | None = None
        self.last_distance = 0.0

    def histogram(self, frame: np.ndarray) -> np.ndarray:
        small = cv2.resize(frame, self.SIZE, interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1, 2], None, list(self.BINS), [0, 180, 0, 256, 0, 256])
        return cv2.normalize(hist, hist).flatten()

    def update(self, frame: np.ndarray, t: float) -> bool:
        """True when ``frame`` starts a new shot."""
        hist = self.histogram(frame)
        previous, self.previous = self.previous, hist
        if previous is None:
            self.last_distance = 0.0
            return False
        self.last_distance = float(cv2.compareHist(previous, hist, cv2.HISTCMP_BHATTACHARYYA))
        if self.last_distance < self.rules.threshold:
            return False
        if self.last_cut is not None and t - self.last_cut < self.rules.min_gap_s:
            return False
        self.last_cut = t
        return True


# --------------------------------------------------------------------------- labels


def person_label(person: Person, required: Sequence[str]) -> str:
    """Short ASCII tag for the video: ``#3 hat NO vest ok``."""
    if person.small:
        return f"#{person.person_id} too small"
    words = {YES: "ok", NO: "NO", UNKNOWN: "?"}
    short = {HARD_HAT: "hat", VEST: "vest"}
    parts = [f"{short[item]} {words[person.items[item].state]}" for item in required]
    return f"#{person.person_id} " + " ".join(parts)


def missing_text(missing: Sequence[str]) -> str:
    return ", ".join(f"no {ITEM_LABELS[item]}" for item in missing)
