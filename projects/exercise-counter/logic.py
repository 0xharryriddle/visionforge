"""Repetition counting from body-pose keypoints - pure, model-free logic.

The chain for one person, frame by frame:

1. :func:`select_side` picks the left or right limb whose three joints are detected most
   confidently (in a side view the far limb is hidden), or none if both are too uncertain -
   that frame is then skipped instead of feeding a garbage angle to the counter.
2. :func:`joint_angle` measures the angle at the middle joint (knee for a squat, elbow for a
   push-up), 180 degrees = straight.
3. :class:`AngleSmoother` takes a running median, which removes single-frame keypoint jumps.
4. :class:`RepStateMachine` counts a repetition for every full cycle
   *extended -> flexed -> extended*, with hysteresis: the angle has to go below
   ``flexed_angle`` and come back above ``extended_angle``; wobbling around one threshold or a
   half repetition never counts, and a cycle faster than ``min_rep_seconds`` is rejected.
   Exercises that rest bent (a jumping jack starts with the arms down) count
   *flexed -> extended -> flexed* instead (``rest="flexed"``).

:class:`ExerciseAnalytics` runs one such chain per tracked person and turns the results into
the per-person table, the per-repetition table and the JSON summary.
"""

from __future__ import annotations

from collections import Counter, deque
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import StrEnum

import numpy as np

#: COCO keypoint indices (left, right) of the joints an exercise can be measured on.
JOINTS: dict[str, tuple[int, int]] = {
    "shoulder": (5, 6),
    "elbow": (7, 8),
    "wrist": (9, 10),
    "hip": (11, 12),
    "knee": (13, 14),
    "ankle": (15, 16),
}
SIDES = ("left", "right")
#: Columns of the per-repetition table (:meth:`ExerciseAnalytics.rep_rows`).
REP_COLUMNS = ("person", "rep", "start_s", "end_s", "duration_s", "deepest_deg", "rest_deg",
               "rom_deg", "start_frame", "end_frame")


def joint_indices(joints: Sequence[str]) -> dict[str, tuple[int, int, int]]:
    """``["hip", "knee", "ankle"]`` -> ``{"left": (11, 13, 15), "right": (12, 14, 16)}``."""
    unknown = [name for name in joints if name not in JOINTS]
    if unknown or len(joints) != 3:
        raise ValueError(f"need three joints out of {sorted(JOINTS)}, got {list(joints)}")
    return {side: tuple(JOINTS[name][i] for name in joints) for i, side in enumerate(SIDES)}


def joint_angle(a: Sequence[float], b: Sequence[float], c: Sequence[float]) -> float:
    """Angle ABC at ``b`` in degrees (0-180); NaN if a limb has zero length."""
    first = np.asarray(a, dtype=float)[:2] - np.asarray(b, dtype=float)[:2]
    second = np.asarray(c, dtype=float)[:2] - np.asarray(b, dtype=float)[:2]
    norms = np.linalg.norm(first) * np.linalg.norm(second)
    if norms == 0 or not np.isfinite(norms):
        return float("nan")
    cosine = float(np.dot(first, second) / norms)
    return float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))


def select_side(
    keypoints: np.ndarray,
    indices: dict[str, tuple[int, int, int]],
    min_confidence: float,
    previous: str | None = None,
    margin: float = 0.1,
) -> str | None:
    """The side whose three joints are the most confidently detected, or ``None``.

    A side's score is the *lowest* confidence of its three joints: one hidden joint makes the
    angle meaningless. A side scoring under ``min_confidence`` is never used. The ``previous``
    side is kept unless the other one is better by more than ``margin``, so the measured limb
    does not flip back and forth when both are similarly visible.
    """
    joints = np.asarray(keypoints, dtype=float)
    scores = {side: float(joints[list(indices[side]), 2].min()) for side in SIDES}
    usable = {side: score for side, score in scores.items() if score >= min_confidence}
    if not usable:
        return None
    best = max(usable, key=usable.get)
    if previous in usable and usable[best] - usable[previous] <= margin:
        return previous
    return best


class AngleSmoother:
    """Running median over the angles of the last ``window`` frames of the video clock.

    The window is measured in frame *indices*, not in calls: on a live source the pipeline
    skips frames it had no time for, and a window of 3 frames then holds one or two values
    instead of reaching 9 frames back. Without ``index`` the calls are taken as consecutive
    frames. ``reset`` after a long gap so that angles from before the gap do not leak into
    the new ones.
    """

    def __init__(self, window: int) -> None:
        if window < 1:
            raise ValueError("window must be >= 1")
        self.window = window
        self._values: deque[tuple[int, float]] = deque()
        self._calls = 0

    def update(self, angle: float, index: int | None = None) -> float:
        index = self._calls if index is None else int(index)
        self._calls = index + 1
        self._values.append((index, float(angle)))
        while self._values[0][0] <= index - self.window:
            self._values.popleft()
        return float(np.median([value for _, value in self._values]))

    def reset(self) -> None:
        self._values.clear()


class Phase(StrEnum):
    """Where a person is in the repetition cycle (hysteresis: kept until the other threshold)."""

    UNKNOWN = "unknown"     # no rest position seen yet
    EXTENDED = "extended"   # last crossed extended_angle upwards
    FLEXED = "flexed"       # last crossed flexed_angle downwards


@dataclass(frozen=True)
class Rep:
    """One counted repetition. Times are seconds from the start of the video."""

    number: int
    start_frame: int
    end_frame: int
    start_time: float
    end_time: float
    deepest_angle: float
    """The angle furthest from the rest position: the bottom of a squat (lowest knee angle),
    the top of a jumping jack (highest arm angle)."""
    rest_angle: float
    """The most extreme angle of the rest position the repetition started from."""

    @property
    def duration(self) -> float:
        return self.end_time - self.start_time

    @property
    def range_of_motion(self) -> float:
        return abs(self.rest_angle - self.deepest_angle)


class RepStateMachine:
    """Two-threshold (hysteresis) repetition counter for one person.

    With ``rest="extended"`` (squat, push-up, pull-up) a repetition is the cycle
    *extended -> flexed -> extended*:

    * it **starts** at the last frame the angle was above ``extended_angle`` before going down;
    * it is **armed** when the angle drops below ``flexed_angle``;
    * it is **counted** when the angle is back above ``extended_angle``, provided it lasted at
      least ``min_rep_seconds`` (shorter cycles are keypoint glitches, not repetitions).

    With ``rest="flexed"`` (a jumping jack rests with the arms down, a small shoulder angle)
    the roles swap: *flexed -> extended -> flexed*.

    Angles between the two thresholds change nothing, so noise around either threshold cannot
    count twice, and a repetition that does not reach the far threshold (a half repetition) is
    not counted. Before the first rest position is seen nothing is counted either - a video
    that starts at the bottom of a squat only counts from the next full cycle - and a
    repetition still under way when the video ends is not counted.
    """

    def __init__(self, extended_angle: float, flexed_angle: float, fps: float,
                 min_rep_seconds: float = 0.0, rest: str = "extended") -> None:
        if not extended_angle > flexed_angle:
            raise ValueError(f"extended_angle ({extended_angle}) must be greater than "
                             f"flexed_angle ({flexed_angle})")
        if fps <= 0:
            raise ValueError("fps must be positive")
        if rest not in ("extended", "flexed"):
            raise ValueError(f"rest must be 'extended' or 'flexed', got {rest!r}")
        self.extended_angle = float(extended_angle)
        self.flexed_angle = float(flexed_angle)
        self.fps = float(fps)
        self.min_rep_seconds = float(min_rep_seconds)
        self.rest = rest
        # Work on a signed angle so that "rest" is always the high side: s = sign * angle.
        self._sign = 1.0 if rest == "extended" else -1.0
        self._rest_threshold = self._sign * (extended_angle if rest == "extended"
                                             else flexed_angle)
        self._away_threshold = self._sign * (flexed_angle if rest == "extended"
                                             else extended_angle)
        self._rest_phase = Phase.EXTENDED if rest == "extended" else Phase.FLEXED
        self._away_phase = Phase.FLEXED if rest == "extended" else Phase.EXTENDED
        self._state = "unknown"     # unknown -> rest <-> away
        self.reps: list[Rep] = []
        self.rejected = 0           # full cycles dropped for being too short
        self._rest_frame: int | None = None   # last frame in the rest position
        self._rest_extreme = float("nan")     # signed, most extreme value of the rest stretch
        self._away_extreme = float("-inf")    # signed, furthest point away from rest (negated)

    @property
    def phase(self) -> Phase:
        return {"unknown": Phase.UNKNOWN, "rest": self._rest_phase,
                "away": self._away_phase}[self._state]

    @property
    def count(self) -> int:
        return len(self.reps)

    def update(self, angle: float, frame_index: int) -> Rep | None:
        """Feed one (smoothed) angle; return the repetition completed on this frame, if any."""
        if not np.isfinite(angle):
            return None
        signed = self._sign * float(angle)
        if self._state in ("unknown", "rest"):
            if signed >= self._rest_threshold:
                # Most extreme value of this rest stretch: where the next repetition starts from.
                self._rest_extreme = signed if self._state == "unknown" \
                    else max(self._rest_extreme, signed)
                self._state = "rest"
                self._rest_frame = frame_index
            elif signed <= self._away_threshold and self._state == "rest":
                self._state = "away"
                self._away_extreme = -signed
            return None

        # AWAY: track the far point, wait to be back at rest.
        self._away_extreme = max(self._away_extreme, -signed)
        if signed < self._rest_threshold:
            return None
        assert self._rest_frame is not None
        start, end = self._rest_frame, frame_index
        rest_extreme = max(self._rest_extreme, signed)
        away_extreme = self._away_extreme
        self._state = "rest"
        self._rest_frame, self._rest_extreme = frame_index, signed
        self._away_extreme = float("-inf")
        if (end - start) / self.fps < self.min_rep_seconds:
            self.rejected += 1
            return None
        rep = Rep(number=self.count + 1, start_frame=start, end_frame=end,
                  start_time=start / self.fps, end_time=end / self.fps,
                  deepest_angle=-away_extreme * self._sign,
                  rest_angle=rest_extreme * self._sign)
        self.reps.append(rep)
        return rep


@dataclass
class PersonState:
    """Everything known about one tracked person."""

    counter: RepStateMachine
    smoother: AngleSmoother
    first_frame: int
    last_frame: int
    side: str | None = None
    angle: float | None = None          # smoothed angle of the last measured frame
    last_measured: int | None = None    # frame of the last confident measurement
    # Time tracked / measured, in frames of the VIDEO CLOCK: frames a live source skipped
    # between two updates count too (gaps longer than max_gap_seconds do not).
    frames_seen: int = 0
    frames_measured: int = 0
    sides: Counter = field(default_factory=Counter)


@dataclass(frozen=True)
class Measurement:
    """What the pipeline needs to draw one person on one frame."""

    tracker_id: int
    side: str | None            # None: joints too uncertain on this frame
    joints: tuple[int, int, int] | None
    angle: float | None         # smoothed; None when not measured on this frame
    phase: Phase
    reps: int


class ExerciseAnalytics:
    """Per-person repetition counting over a video.

    Args:
        joints: The three joint names whose middle angle is measured, e.g.
            ``("hip", "knee", "ankle")``.
        extended_angle / flexed_angle: Hysteresis thresholds in degrees.
        fps: Frame rate, to turn frames into seconds.
        min_rep_seconds: Shortest cycle that counts as a repetition.
        rest: ``"extended"`` if a repetition starts and ends with the joint straight (squat,
            push-up, pull-up), ``"flexed"`` if it starts bent (jumping jack: arms down).
        min_confidence: Joints below this confidence are not trusted; a frame where neither
            side has three trusted joints is skipped.
        smoothing_frames: Window of the running median, in frames of the video clock.
        max_gap_seconds: After a gap in confident measurements longer than this, the
            smoother restarts (the repetition state is kept).
        min_track_seconds: People measured for less than this, and never counting a
            repetition, are left out of the tables (tracker flicker, reflections, passers-by).
    """

    def __init__(
        self,
        joints: Sequence[str],
        extended_angle: float,
        flexed_angle: float,
        fps: float,
        *,
        min_rep_seconds: float = 0.5,
        rest: str = "extended",
        min_confidence: float = 0.5,
        smoothing_frames: int = 5,
        max_gap_seconds: float = 1.0,
        min_track_seconds: float = 1.0,
    ) -> None:
        self.indices = joint_indices(joints)
        self.joints = tuple(joints)
        self.extended_angle = extended_angle
        self.flexed_angle = flexed_angle
        self.fps = fps
        self.min_rep_seconds = min_rep_seconds
        self.rest = rest
        self.min_confidence = min_confidence
        self.smoothing_frames = smoothing_frames
        self.max_gap_frames = max(1, round(max_gap_seconds * fps))
        self.min_track_frames = max(1, round(min_track_seconds * fps))
        self._new_counter()  # validate the thresholds early
        self.people: dict[int, PersonState] = {}

    def _new_counter(self) -> RepStateMachine:
        return RepStateMachine(self.extended_angle, self.flexed_angle, self.fps,
                               self.min_rep_seconds, rest=self.rest)

    def _person(self, tracker_id: int, frame_index: int) -> PersonState:
        if tracker_id not in self.people:
            self.people[tracker_id] = PersonState(
                counter=self._new_counter(),
                smoother=AngleSmoother(self.smoothing_frames),
                first_frame=frame_index,
                last_frame=frame_index,
            )
        return self.people[tracker_id]

    def update(self, tracker_ids: Sequence[int], keypoints: np.ndarray,
               frame_index: int) -> list[Measurement]:
        """Process one frame: ``keypoints`` is ``(N, 17, 3)``, one row per tracked person."""
        keypoints = np.asarray(keypoints, dtype=float).reshape(len(tracker_ids), -1, 3) \
            if len(tracker_ids) else np.zeros((0, 17, 3))
        measurements = []
        for tracker_id, joints in zip(tracker_ids, keypoints, strict=True):
            tracker_id = int(tracker_id)
            new = tracker_id not in self.people
            person = self._person(tracker_id, frame_index)
            previous = None if new else person.last_frame   # this person's previous update
            person.frames_seen += 1 if previous is None \
                else self._elapsed(previous, frame_index)
            person.last_frame = frame_index
            side = select_side(joints, self.indices, self.min_confidence, previous=person.side)
            if side is None:
                measurements.append(Measurement(tracker_id, None, None, None,
                                                person.counter.phase, person.counter.count))
                continue
            a, b, c = (joints[i] for i in self.indices[side])
            raw = joint_angle(a, b, c)
            if not np.isfinite(raw):
                measurements.append(Measurement(tracker_id, None, None, None,
                                                person.counter.phase, person.counter.count))
                continue
            if person.last_measured is not None and \
                    frame_index - person.last_measured > self.max_gap_frames:
                person.smoother.reset()
            if side != person.side and person.side is not None:
                person.smoother.reset()  # the other limb: do not mix the two angle series
            angle = person.smoother.update(raw, frame_index)
            person.counter.update(angle, frame_index)
            # measured time only bridges back to the previous update if that one was measured
            person.frames_measured += self._elapsed(previous, frame_index) \
                if previous is not None and person.last_measured == previous else 1
            person.side, person.angle, person.last_measured = side, angle, frame_index
            person.sides[side] += 1
            measurements.append(Measurement(tracker_id, side, self.indices[side], angle,
                                            person.counter.phase, person.counter.count))
        return measurements

    def _elapsed(self, previous: int, frame_index: int) -> int:
        """Video-clock frames since ``previous``; a gap longer than max_gap counts as one."""
        step = frame_index - previous
        return step if 0 < step <= self.max_gap_frames else 1

    # ------------------------------------------------------------------ results

    def reported_people(self) -> list[int]:
        """Ids worth reporting: measured long enough, or with at least one repetition.

        A track whose exercise joints were (almost) never measurable - a reflection in a
        mirror, a leg at the edge of the frame, tracker flicker - is left out.
        """
        return sorted(
            tracker_id for tracker_id, person in self.people.items()
            if person.counter.count > 0 or person.frames_measured >= self.min_track_frames
        )

    def ever_measured(self, tracker_id: int) -> bool:
        person = self.people.get(int(tracker_id))
        return person is not None and person.frames_measured > 0

    @property
    def total_reps(self) -> int:
        return sum(person.counter.count for person in self.people.values())

    def person_row(self, tracker_id: int) -> dict:
        person = self.people[tracker_id]
        reps = person.counter.reps
        return {
            "person": tracker_id,
            "reps": len(reps),
            "mean_rep_s": _round(np.mean([rep.duration for rep in reps])) if reps else None,
            "mean_rom_deg": _round(np.mean([rep.range_of_motion for rep in reps]), 1)
            if reps else None,
            "deepest_deg": _round((min if self.rest == "extended" else max)(
                rep.deepest_angle for rep in reps), 1) if reps else None,
            "side": person.sides.most_common(1)[0][0] if person.sides else None,
            "seen_s": _round(person.frames_seen / self.fps),
            "measured_s": _round(person.frames_measured / self.fps),
            "first_seen_s": _round(person.first_frame / self.fps),
        }

    def table(self) -> list[dict]:
        """One row per reported person."""
        return [self.person_row(tracker_id) for tracker_id in self.reported_people()]

    def rep_rows(self) -> list[dict]:
        """One row per counted repetition, in time order."""
        rows = []
        for tracker_id in self.reported_people():
            for rep in self.people[tracker_id].counter.reps:
                rows.append({
                    "person": tracker_id,
                    "rep": rep.number,
                    "start_s": _round(rep.start_time),
                    "end_s": _round(rep.end_time),
                    "duration_s": _round(rep.duration),
                    "deepest_deg": _round(rep.deepest_angle, 1),
                    "rest_deg": _round(rep.rest_angle, 1),
                    "rom_deg": _round(rep.range_of_motion, 1),
                    "start_frame": rep.start_frame,
                    "end_frame": rep.end_frame,
                })
        return sorted(rows, key=lambda row: (row["start_s"], row["person"]))

    def summary(self) -> dict:
        people = self.table()
        all_reps = [rep for tracker_id in self.reported_people()
                    for rep in self.people[tracker_id].counter.reps]
        return {
            "total_reps": sum(row["reps"] for row in people),
            "mean_rep_s": _round(np.mean([rep.duration for rep in all_reps]))
            if all_reps else None,
            "mean_rom_deg": _round(np.mean([rep.range_of_motion for rep in all_reps]), 1)
            if all_reps else None,
            "rejected_short_cycles": sum(self.people[i].counter.rejected
                                         for i in self.reported_people()),
            "people": people,
            "reps": self.rep_rows(),
        }


def _round(value: float, digits: int = 2) -> float:
    return round(float(value), digits)
