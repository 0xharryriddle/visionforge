"""Lifting posture from body pose - pure, model-free logic.

The chain for one person, frame by frame:

1. :func:`select_side` picks the side of the body (left or right shoulder + hip) the model
   sees most confidently. In a side view the far shoulder is hidden behind the torso and the
   model tends to put it on the upper back, so the midpoint of both shoulders reads the trunk
   too upright; the near side alone does not.
2. :func:`trunk_angle` measures trunk flexion: the hip -> shoulder line of that side against
   the vertical, joint to joint (0 upright, 90 horizontal) - not the curve of the back.
   :func:`knee_angle` measures the hip-knee-ankle angle of the straighter confident leg
   (180 = straight; while walking one leg is always bent, while lifting both bend together).
3. :func:`shoulder_ratio` is the view check: the horizontal distance between the shoulders
   divided by the torso length. Seen from the side it is near 0, from three-quarters about
   0.3-0.5, from the front or the back about 0.6 or more. A trunk or knee angle measured in the
   image is only the real one when the body bends roughly across the image, so in a
   **frontal** view (:class:`View`) no angle is reported and the time is counted as frontal.
4. :class:`Smoother` takes a running median of every signal on the video clock.
5. :class:`BendDetector` turns the angles into bends with hysteresis: a bend starts when the
   trunk passes ``enter_trunk_deg`` or the knee goes below ``enter_knee_deg``, and ends when
   both are back past their exit thresholds; bends closer together than ``merge_seconds`` are
   one bend, and bends shorter than ``min_bend_seconds`` are dropped. Each bend gets its peak
   trunk angle and the knee angle **at its deepest point** (the frame where trunk flexion plus
   knee flexion is largest), which names its class (:func:`classify_bend`): bent back (stoop,
   knees nearly straight), semi-squat, or bent knees (squat).

:class:`PostureAnalytics` runs one chain per tracked person, counts the time spent in each
trunk band (0-20, 20-60, over 60 degrees by default) and the risky time (trunk over 60 with
straight knees), starts over at a cut between two shots (:class:`CutDetector`), and builds the
tables and the JSON summary.

This is a demonstration of what pose estimation can measure, not a medical or occupational
safety assessment.
"""

from __future__ import annotations

from collections import Counter, deque
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import StrEnum

import cv2
import numpy as np

SHOULDERS = (5, 6)
HIPS = (11, 12)
LEGS = ((11, 13, 15), (12, 14, 16))   # hip, knee, ankle: left, right
SIDES = ("left", "right")

#: Columns of the per-bend table (:meth:`PostureAnalytics.bend_rows`).
BEND_COLUMNS = ("bend", "person", "class", "start_s", "end_s", "duration_s", "peak_trunk_deg",
                "peak_s", "deepest_s", "trunk_at_deepest_deg", "knee_at_deepest_deg",
                "over_60_s", "risky_s", "view", "start_frame", "end_frame")
#: Columns of the per-frame table (:meth:`PostureAnalytics.angle_rows`).
ANGLE_COLUMNS = ("frame", "time_s", "person", "track", "view", "shoulder_ratio", "side",
                 "trunk_deg", "knee_deg", "band", "bending")


class View(StrEnum):
    """From where the camera sees a person (smoothed shoulder ratio)."""

    UNKNOWN = "unknown"            # shoulders or hips not found
    SIDE = "side"
    THREE_QUARTER = "three-quarter"
    FRONTAL = "frontal"            # facing the camera or facing away: angles not valid


class BendClass(StrEnum):
    BENT_BACK = "bent_back"        # stoop: trunk flexed, knees nearly straight
    SEMI_SQUAT = "semi_squat"
    BENT_KNEES = "bent_knees"      # squat
    UNKNOWN = "unknown"            # the knees were never measured during the bend


# ---------------------------------------------------------------- per-frame measurements


def joint_angle(a: Sequence[float], b: Sequence[float], c: Sequence[float]) -> float:
    """Angle ABC at ``b`` in degrees (0-180); NaN if a limb has zero length.

    Copied from ``projects/exercise-counter/logic.py`` (projects do not import each other).
    """
    first = np.asarray(a, dtype=float)[:2] - np.asarray(b, dtype=float)[:2]
    second = np.asarray(c, dtype=float)[:2] - np.asarray(b, dtype=float)[:2]
    norms = np.linalg.norm(first) * np.linalg.norm(second)
    if norms == 0 or not np.isfinite(norms):
        return float("nan")
    cosine = float(np.dot(first, second) / norms)
    return float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))


def select_side(keypoints: np.ndarray, min_confidence: float, previous: str | None = None,
                margin: float = 0.05) -> str | None:
    """The side whose shoulder and hip are the most confidently detected, or ``None``.

    A side's score is the lower confidence of its shoulder and hip. A side under
    ``min_confidence`` is never used. The ``previous`` side is kept unless the other one is
    better by more than ``margin``, so the trunk line does not jump between the two sides.
    """
    joints = np.asarray(keypoints, dtype=float)
    scores = {side: float(min(joints[SHOULDERS[i], 2], joints[HIPS[i], 2]))
              for i, side in enumerate(SIDES)}
    usable = {side: score for side, score in scores.items() if score >= min_confidence}
    if not usable:
        return None
    best = max(usable, key=usable.get)
    if previous in usable and usable[best] - usable[previous] <= margin:
        return previous
    return best


def trunk_angle(keypoints: np.ndarray, side: str, min_length: float = 4.0) -> float | None:
    """Angle of the hip -> shoulder line of ``side`` from straight up, in degrees.

    0 is upright, 90 is horizontal, above 90 the shoulder is lower than the hip. The angle is
    unsigned: bending towards or away from the camera's left gives the same value. ``None``
    when the trunk is shorter than ``min_length`` pixels (seen end-on).
    """
    joints = np.asarray(keypoints, dtype=float)
    i = SIDES.index(side)
    vector = joints[SHOULDERS[i], :2] - joints[HIPS[i], :2]
    length = float(np.linalg.norm(vector))
    if length < min_length or not np.isfinite(length):
        return None
    # Image y grows downwards: "up" is (0, -1).
    return float(np.degrees(np.arccos(np.clip(-vector[1] / length, -1.0, 1.0))))


def straighter_leg(keypoints: np.ndarray, min_confidence: float) -> tuple[float, int] | None:
    """``(knee angle, leg index into LEGS)`` of the straighter confidently detected leg."""
    joints = np.asarray(keypoints, dtype=float)
    best = None
    for number, leg in enumerate(LEGS):
        if joints[list(leg), 2].min() >= min_confidence:
            angle = joint_angle(*(joints[i] for i in leg))
            if np.isfinite(angle) and (best is None or angle > best[0]):
                best = (angle, number)
    return best


def knee_angle(keypoints: np.ndarray, min_confidence: float) -> float | None:
    """Hip-knee-ankle angle of the straighter of the legs whose three joints are confident.

    The straighter leg, because while walking one leg is always bent; bending down to lift
    bends both. ``None`` when no leg is confident. Adapted from
    ``projects/fall-detection/logic.py``.
    """
    leg = straighter_leg(keypoints, min_confidence)
    return None if leg is None else leg[0]


def shoulder_ratio(keypoints: np.ndarray, min_confidence: float = 0.3,
                   min_length: float = 4.0) -> float | None:
    """Horizontal shoulder distance / torso length: the view check.

    Torso length is the distance between the shoulder midpoint and the hip midpoint. Seen
    from the side the shoulders are on top of each other (ratio near 0), from the front or the
    back they are about two thirds of a torso apart. ``None`` without all four joints.
    """
    joints = np.asarray(keypoints, dtype=float)
    if joints[list(SHOULDERS + HIPS), 2].min() < min_confidence:
        return None
    shoulders, hips = joints[list(SHOULDERS), :2], joints[list(HIPS), :2]
    torso = float(np.linalg.norm(shoulders.mean(axis=0) - hips.mean(axis=0)))
    if torso < min_length or not np.isfinite(torso):
        return None
    return float(abs(shoulders[0, 0] - shoulders[1, 0]) / torso)


def classify_view(ratio: float | None, previous: View = View.UNKNOWN, *,
                  three_quarter: float = 0.30, frontal: float = 0.58,
                  frontal_exit: float = 0.52) -> View:
    """Side / three-quarter / frontal from a (smoothed) shoulder ratio.

    Hysteresis on the frontal flag: a frontal view only ends once the ratio is back under
    ``frontal_exit``, so a person turning slowly does not flicker between the two.
    """
    if ratio is None or not np.isfinite(ratio):
        return View.UNKNOWN
    limit = frontal_exit if previous is View.FRONTAL else frontal
    if ratio >= limit:
        return View.FRONTAL
    return View.THREE_QUARTER if ratio >= three_quarter else View.SIDE


def trunk_band(angle: float, edges: Sequence[float] = (20.0, 60.0)) -> int:
    """Index of the trunk band: with edges (20, 60), 0 for <20, 1 for 20-60, 2 for >60."""
    lower, upper = edges
    if angle < lower:
        return 0
    return 1 if angle <= upper else 2


def band_names(edges: Sequence[float] = (20.0, 60.0)) -> tuple[str, str, str]:
    lower, upper = (f"{value:g}" for value in edges)
    return f"0-{lower}", f"{lower}-{upper}", f"over_{upper}"


def classify_bend(knee: float | None, straight_knee_deg: float = 135.0,
                  bent_knee_deg: float = 90.0) -> BendClass:
    """Name a bend from the knee angle at its deepest point (180 = straight)."""
    if knee is None or not np.isfinite(knee):
        return BendClass.UNKNOWN
    if knee >= straight_knee_deg:
        return BendClass.BENT_BACK
    if knee <= bent_knee_deg:
        return BendClass.BENT_KNEES
    return BendClass.SEMI_SQUAT


class Smoother:
    """Running median over the values of the last ``window`` frames of the video clock.

    The window is in frame *indices*, not calls: on a live source frames are skipped and the
    window then holds fewer values instead of reaching further back. Adapted from
    ``AngleSmoother`` in ``projects/exercise-counter/logic.py``.
    """

    def __init__(self, window: int) -> None:
        if window < 1:
            raise ValueError("window must be >= 1")
        self.window = window
        self._values: deque[tuple[int, float]] = deque()

    def update(self, value: float, index: int) -> float:
        self._values.append((int(index), float(value)))
        while self._values[0][0] <= index - self.window:
            self._values.popleft()
        return float(np.median([v for _, v in self._values]))

    def reset(self) -> None:
        self._values.clear()


# ---------------------------------------------------------------- cuts between shots


def thumbnail(frame: np.ndarray, size: tuple[int, int] = (64, 36)) -> np.ndarray:
    """A small grey version of ``frame`` (float32, 0-1).

    Copied from ``projects/wildlife-monitor/logic.py``.
    """
    grey = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.resize(grey, size, interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0


class CutDetector:
    """Finds the cuts between the shots of an edited video.

    The median absolute grey-level change between two frames' thumbnails: a person moving or
    a hand-held camera changes part of the picture, a cut to another shot nearly all of it.
    Adapted from ``projects/wildlife-monitor/logic.py``. ``threshold=None`` turns it off.
    """

    def __init__(self, threshold: float | None = 0.1) -> None:
        self.threshold = threshold
        self._previous: np.ndarray | None = None
        self.last_change = 0.0

    def update(self, frame: np.ndarray) -> bool:
        """Feed the next frame; True when it is the first frame of a new shot."""
        if self.threshold is None:
            return False
        current = thumbnail(frame)
        previous, self._previous = self._previous, current
        if previous is None:
            return False
        self.last_change = float(np.median(np.abs(current - previous)))
        return self.last_change > self.threshold


# ---------------------------------------------------------------- bends


@dataclass(frozen=True)
class Sample:
    """One measured frame of a person, as the bend detector sees it."""

    frame: int
    trunk: float
    knee: float | None
    view: View
    weight: int = 1
    """Video-clock frames this sample stands for (more than 1 when a live source skipped)."""


@dataclass(frozen=True)
class Bend:
    """One bend (or lift) of one person. Times are seconds from the start of the video."""

    person: int
    start_frame: int
    end_frame: int
    fps: float
    peak_trunk: float
    peak_frame: int
    deepest_frame: int
    trunk_at_deepest: float
    knee_at_deepest: float | None
    kind: BendClass
    over_60_frames: int
    risky_frames: int
    view: View

    @property
    def start_s(self) -> float:
        return self.start_frame / self.fps

    @property
    def end_s(self) -> float:
        return self.end_frame / self.fps

    @property
    def duration_s(self) -> float:
        return (self.end_frame - self.start_frame + 1) / self.fps


@dataclass(frozen=True)
class BendSettings:
    """Thresholds of :class:`BendDetector` and :func:`classify_bend`."""

    enter_trunk_deg: float = 30.0
    exit_trunk_deg: float = 25.0
    enter_knee_deg: float = 110.0
    exit_knee_deg: float = 120.0
    min_bend_seconds: float = 0.3
    merge_seconds: float = 0.3
    max_gap_seconds: float = 0.5
    straight_knee_deg: float = 135.0
    bent_knee_deg: float = 90.0
    risky_trunk_deg: float = 60.0

    def __post_init__(self) -> None:
        if self.exit_trunk_deg > self.enter_trunk_deg:
            raise ValueError("exit_trunk_deg must not be above enter_trunk_deg")
        if self.exit_knee_deg < self.enter_knee_deg:
            raise ValueError("exit_knee_deg must not be below enter_knee_deg")
        if self.bent_knee_deg >= self.straight_knee_deg:
            raise ValueError("bent_knee_deg must be below straight_knee_deg")


class BendDetector:
    """Bends of one person, with hysteresis, merging and a minimum duration."""

    def __init__(self, person: int, fps: float, settings: BendSettings) -> None:
        if fps <= 0:
            raise ValueError("fps must be positive")
        self.person = person
        self.fps = float(fps)
        self.settings = settings
        self.min_frames = max(1, round(settings.min_bend_seconds * fps))
        self.merge_frames = max(0, round(settings.merge_seconds * fps))
        self.max_gap_frames = max(1, round(settings.max_gap_seconds * fps))
        self.active: list[Sample] | None = None    # samples of the bend under way
        self.pending: list[Sample] | None = None   # ended, but a new bend may still merge in
        self.bends: list[Bend] = []
        self.dropped = 0                            # bends shorter than min_bend_seconds

    @property
    def bending(self) -> bool:
        return self.active is not None

    def _is_bent(self, trunk: float, knee: float | None, enter: bool) -> bool:
        s = self.settings
        trunk_limit = s.enter_trunk_deg if enter else s.exit_trunk_deg
        knee_limit = s.enter_knee_deg if enter else s.exit_knee_deg
        return trunk >= trunk_limit or (knee is not None and knee <= knee_limit)

    def _close_active(self) -> None:
        if self.active is not None:
            self.pending, self.active = self.active, None

    def _expire(self, index: int) -> Bend | None:
        """End the open bend after a long gap; finalise the pending one past the merge time."""
        if self.active is not None and index - self.active[-1].frame > self.max_gap_frames:
            self._close_active()
        if self.pending is not None and self.active is None \
                and index - self.pending[-1].frame > self.merge_frames:
            return self._finalise()
        return None

    def update(self, sample: Sample) -> Bend | None:
        """Feed one measured (smoothed) frame; return a bend finalised on this frame, if any."""
        done = self._expire(sample.frame)
        if self.active is not None:
            if self._is_bent(sample.trunk, sample.knee, enter=False):
                self.active.append(sample)
            else:
                self._close_active()
        elif self._is_bent(sample.trunk, sample.knee, enter=True):
            if self.pending is not None:   # within merge_seconds of the last bend: same bend
                self.active, self.pending = self.pending, None
                self.active.append(sample)
            else:
                self.active = [sample]
        return done

    def idle(self, index: int) -> Bend | None:
        """A frame without a measurement (not seen, frontal view, joints too uncertain)."""
        return self._expire(index)

    def finish(self) -> Bend | None:
        """End of the video or of the shot: close and finalise whatever is open."""
        self._close_active()
        return self._finalise() if self.pending is not None else None

    def _finalise(self) -> Bend | None:
        samples, self.pending = self.pending, None
        if not samples:
            return None
        start, end = samples[0].frame, samples[-1].frame
        if end - start + 1 < self.min_frames:
            self.dropped += 1
            return None
        s = self.settings
        peak = max(samples, key=lambda x: x.trunk)
        with_knee = [x for x in samples if x.knee is not None]
        # Deepest point: where the body is folded most, at the hips and knees together.
        deepest = max(with_knee, key=lambda x: x.trunk + (180.0 - x.knee)) if with_knee \
            else peak
        over = sum(x.weight for x in samples if x.trunk > s.risky_trunk_deg)
        risky = sum(x.weight for x in samples if x.trunk > s.risky_trunk_deg
                    and x.knee is not None and x.knee >= s.straight_knee_deg)
        view = Counter(x.view for x in samples).most_common(1)[0][0]
        bend = Bend(
            person=self.person, start_frame=start, end_frame=end, fps=self.fps,
            peak_trunk=peak.trunk, peak_frame=peak.frame, deepest_frame=deepest.frame,
            trunk_at_deepest=deepest.trunk, knee_at_deepest=deepest.knee,
            kind=classify_bend(deepest.knee, s.straight_knee_deg, s.bent_knee_deg),
            over_60_frames=over, risky_frames=risky, view=view)
        self.bends.append(bend)
        return bend


# ---------------------------------------------------------------- people


@dataclass
class PersonState:
    """Everything known about one person (one track within one shot)."""

    number: int
    shot: int
    track: int
    detector: BendDetector
    trunk_smoother: Smoother
    knee_smoother: Smoother
    ratio_smoother: Smoother
    first_frame: int
    last_frame: int
    side: str | None = None
    view: View = View.UNKNOWN
    last_measured: int | None = None
    trunk: float | None = None
    knee: float | None = None
    # Time in frames of the VIDEO CLOCK (frames a live source skipped count too).
    frames_seen: int = 0
    frames_frontal: int = 0
    frames_unmeasured: int = 0
    band_frames: list[int] = field(default_factory=lambda: [0, 0, 0])
    risky_frames: int = 0
    peak_trunk: float | None = None

    @property
    def frames_measured(self) -> int:
        return sum(self.band_frames)


@dataclass(frozen=True)
class Measurement:
    """What the pipeline needs to draw one person on one frame."""

    person: int
    track: int
    view: View
    ratio: float | None        # smoothed shoulder ratio (the view check)
    side: str | None
    trunk: float | None        # smoothed; None when not measured on this frame
    knee: float | None
    band: int | None
    bending: bool
    risky: bool
    bends: int


class PostureAnalytics:
    """Per-person trunk and knee angles, bends and time per trunk band over a video.

    Args:
        fps: Frame rate, to turn frames into seconds.
        bends: Bend thresholds (:class:`BendSettings`).
        min_confidence: Joints below this are not used for angles.
        smoothing_seconds: Window of the running medians.
        band_edges: The two trunk angles that split the three bands.
        three_quarter_ratio / frontal_ratio / frontal_exit_ratio: View check thresholds on the
            shoulder ratio (:func:`classify_view`).
        min_track_seconds: People measured for less than this, without a bend, are left out
            of the tables (tracker flicker, people passing at the edge).
    """

    def __init__(
        self,
        fps: float,
        bends: BendSettings | None = None,
        *,
        min_confidence: float = 0.5,
        smoothing_seconds: float = 0.125,
        band_edges: Sequence[float] = (20.0, 60.0),
        three_quarter_ratio: float = 0.30,
        frontal_ratio: float = 0.58,
        frontal_exit_ratio: float = 0.52,
        min_track_seconds: float = 1.0,
    ) -> None:
        if fps <= 0:
            raise ValueError("fps must be positive")
        if not 0 < band_edges[0] < band_edges[1]:
            raise ValueError("band_edges must be two increasing positive angles")
        if not three_quarter_ratio < frontal_exit_ratio <= frontal_ratio:
            raise ValueError("need three_quarter_ratio < frontal_exit_ratio <= frontal_ratio")
        self.fps = float(fps)
        self.settings = bends or BendSettings()
        self.min_confidence = min_confidence
        self.window = max(1, round(smoothing_seconds * fps))
        self.band_edges = (float(band_edges[0]), float(band_edges[1]))
        self.view_thresholds = {"three_quarter": three_quarter_ratio, "frontal": frontal_ratio,
                                "frontal_exit": frontal_exit_ratio}
        self.max_gap_frames = max(1, round(self.settings.max_gap_seconds * fps))
        self.min_track_frames = max(1, round(min_track_seconds * fps))
        self.people: dict[int, PersonState] = {}
        self._by_track: dict[tuple[int, int], int] = {}
        self.shot = 0
        self.cuts: list[int] = []      # first frame of every shot after the first
        self.last_index = -1
        self.rows: list[dict] = []     # one per person per frame (angle_rows)

    # ------------------------------------------------------------------ updates

    def cut(self, index: int) -> None:
        """A cut to another shot on frame ``index``: everyone so far is finished."""
        for person in self.people.values():
            if person.shot == self.shot:
                person.detector.finish()
        self.shot += 1
        self.cuts.append(int(index))

    def _person(self, track: int, index: int) -> PersonState:
        key = (self.shot, int(track))
        if key not in self._by_track:
            number = len(self.people) + 1
            self._by_track[key] = number
            self.people[number] = PersonState(
                number=number, shot=self.shot, track=int(track),
                detector=BendDetector(number, self.fps, self.settings),
                trunk_smoother=Smoother(self.window), knee_smoother=Smoother(self.window),
                ratio_smoother=Smoother(self.window), first_frame=index, last_frame=index)
        return self.people[self._by_track[key]]

    def _elapsed(self, previous: int | None, index: int) -> int:
        """Video-clock frames since ``previous``; a gap longer than max_gap counts as one."""
        if previous is None:
            return 1
        step = index - previous
        return step if 0 < step <= self.max_gap_frames else 1

    def update(self, tracks: Sequence[int], keypoints: np.ndarray,
               index: int) -> list[Measurement]:
        """Process one frame: ``keypoints`` is ``(N, 17, 3)``, one row per tracked person."""
        self.last_index = index
        keypoints = np.asarray(keypoints, dtype=float).reshape(len(tracks), -1, 3) \
            if len(tracks) else np.zeros((0, 17, 3))
        seen = set()
        measurements = []
        for track, joints in zip(tracks, keypoints, strict=True):
            person = self._person(int(track), index)
            seen.add(person.number)
            measurement = self._update_person(person, joints, index)
            measurements.append(measurement)
            self.rows.append(angle_row(index, self.fps, measurement, self.band_edges))
        for person in self.people.values():   # people not seen on this frame
            if person.shot == self.shot and person.number not in seen:
                person.detector.idle(index)
        return measurements

    def _update_person(self, person: PersonState, joints: np.ndarray,
                       index: int) -> Measurement:
        new = person.frames_seen == 0
        dt = self._elapsed(None if new else person.last_frame, index)
        if person.last_measured is not None and index - person.last_measured > \
                self.max_gap_frames:
            for smoother in (person.trunk_smoother, person.knee_smoother):
                smoother.reset()
        if not new and index - person.last_frame > self.max_gap_frames:
            person.ratio_smoother.reset()
        person.frames_seen += dt
        person.last_frame = index

        ratio = shoulder_ratio(joints)
        smoothed_ratio = person.ratio_smoother.update(ratio, index) if ratio is not None \
            else None
        person.view = classify_view(smoothed_ratio, person.view, **self.view_thresholds)

        trunk = knee = None
        side = select_side(joints, self.min_confidence, previous=person.side)
        if person.view is View.FRONTAL:
            person.frames_frontal += dt
            side = None
        elif side is not None and (raw := trunk_angle(joints, side)) is not None:
            if side != person.side and person.side is not None:
                person.trunk_smoother.reset()   # the other side: do not mix the two series
            trunk = person.trunk_smoother.update(raw, index)
            raw_knee = knee_angle(joints, self.min_confidence)
            knee = person.knee_smoother.update(raw_knee, index) if raw_knee is not None \
                else None
        if trunk is None:
            if person.view is not View.FRONTAL:
                person.frames_unmeasured += dt
            person.detector.idle(index)
            person.trunk = person.knee = None
            return Measurement(person.number, person.track, person.view, smoothed_ratio, None,
                               None, None, None, person.detector.bending, False,
                               len(person.detector.bends))

        person.side, person.trunk, person.knee, person.last_measured = side, trunk, knee, index
        band = trunk_band(trunk, self.band_edges)
        person.band_frames[band] += dt
        risky = trunk > self.settings.risky_trunk_deg and knee is not None \
            and knee >= self.settings.straight_knee_deg
        if risky:
            person.risky_frames += dt
        person.peak_trunk = trunk if person.peak_trunk is None else max(person.peak_trunk,
                                                                          trunk)
        person.detector.update(Sample(index, trunk, knee, person.view, dt))
        return Measurement(person.number, person.track, person.view, smoothed_ratio, side,
                           trunk, knee, band, person.detector.bending, risky,
                           len(person.detector.bends))

    def finish(self) -> None:
        """End of the video: close every open bend."""
        for person in self.people.values():
            person.detector.finish()

    # ------------------------------------------------------------------ results

    def reported_people(self) -> list[int]:
        """People measured long enough, or with at least one bend."""
        return sorted(number for number, person in self.people.items()
                      if person.detector.bends
                      or person.frames_measured >= self.min_track_frames)

    def bends(self) -> list[Bend]:
        reported = set(self.reported_people())
        return sorted((bend for person in self.people.values() if person.number in reported
                       for bend in person.detector.bends),
                      key=lambda bend: (bend.start_frame, bend.person))

    def person_row(self, number: int) -> dict:
        person = self.people[number]
        kinds = Counter(bend.kind for bend in person.detector.bends)
        names = band_names(self.band_edges)
        return {
            "person": number,
            "shot": person.shot + 1,
            "bends": len(person.detector.bends),
            "bent_back": kinds[BendClass.BENT_BACK],
            "semi_squat": kinds[BendClass.SEMI_SQUAT],
            "bent_knees": kinds[BendClass.BENT_KNEES],
            "peak_trunk_deg": _round(person.peak_trunk, 1),
            **{f"trunk_{name}_s": _round(frames / self.fps)
               for name, frames in zip(names, person.band_frames, strict=True)},
            "risky_s": _round(person.risky_frames / self.fps),
            "frontal_s": _round(person.frames_frontal / self.fps),
            "not_measured_s": _round(person.frames_unmeasured / self.fps),
            "seen_s": _round(person.frames_seen / self.fps),
            "first_seen_s": _round(person.first_frame / self.fps),
        }

    def table(self) -> list[dict]:
        return [self.person_row(number) for number in self.reported_people()]

    def bend_rows(self) -> list[dict]:
        rows = []
        for number, bend in enumerate(self.bends(), start=1):
            rows.append({
                "bend": number,
                "person": bend.person,
                "class": str(bend.kind),
                "start_s": _round(bend.start_s),
                "end_s": _round(bend.end_s),
                "duration_s": _round(bend.duration_s),
                "peak_trunk_deg": _round(bend.peak_trunk, 1),
                "peak_s": _round(bend.peak_frame / self.fps),
                "deepest_s": _round(bend.deepest_frame / self.fps),
                "trunk_at_deepest_deg": _round(bend.trunk_at_deepest, 1),
                "knee_at_deepest_deg": _round(bend.knee_at_deepest, 1),
                "over_60_s": _round(bend.over_60_frames / self.fps),
                "risky_s": _round(bend.risky_frames / self.fps),
                "view": str(bend.view),
                "start_frame": bend.start_frame,
                "end_frame": bend.end_frame,
            })
        return rows

    def angle_rows(self) -> list[dict]:
        """The per-frame rows of the reported people."""
        reported = set(self.reported_people())
        return [row for row in self.rows if row["person"] in reported]

    def summary(self) -> dict:
        people = self.table()
        bends = self.bend_rows()
        names = band_names(self.band_edges)
        kinds = Counter(row["class"] for row in bends)
        return {
            "total_bends": len(bends),
            "bent_back": kinds[BendClass.BENT_BACK],
            "semi_squat": kinds[BendClass.SEMI_SQUAT],
            "bent_knees": kinds[BendClass.BENT_KNEES],
            "unknown_knees": kinds[BendClass.UNKNOWN],
            **{f"trunk_{name}_s": _round(sum(row[f"trunk_{name}_s"] for row in people))
               for name in names},
            "risky_s": _round(sum(row["risky_s"] for row in people)),
            "frontal_s": _round(sum(row["frontal_s"] for row in people)),
            "cuts_s": [_round(index / self.fps) for index in self.cuts],
            "dropped_short_bends": sum(self.people[n].detector.dropped
                                       for n in self.reported_people()),
            "people": people,
            "bends": bends,
        }


def angle_row(index: int, fps: float, m: Measurement,
              band_edges: Sequence[float] = (20.0, 60.0)) -> dict:
    """One row of the per-frame table (:data:`ANGLE_COLUMNS`)."""
    names = band_names(band_edges)
    return {
        "frame": index,
        "time_s": _round(index / fps, 3),
        "person": m.person,
        "track": m.track,
        "view": str(m.view),
        "shoulder_ratio": _round(m.ratio, 2),
        "side": m.side,
        "trunk_deg": _round(m.trunk, 1),
        "knee_deg": _round(m.knee, 1),
        "band": names[m.band] if m.band is not None else None,
        "bending": int(m.bending),
    }


def _round(value: float | None, digits: int = 2) -> float | None:
    return None if value is None or not np.isfinite(value) else round(float(value), digits)
