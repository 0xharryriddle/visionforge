"""Fall detection from body pose - pure, model-free logic.

The chain for one person, frame by frame:

1. :func:`measure` turns a box and 17 COCO joints into :class:`Features`: the torso angle
   from vertical (shoulder midpoint to hip midpoint, only when those joints are confident),
   the box aspect ratio (width / height), the knee angle and the hip -> ankle direction, the
   height of the hips in the image, and - optionally - the box height relative to the
   person's own standing height (:class:`StandingReference`, learned while they are upright).
2. :func:`classify_posture` turns the features into a posture - ``up``, ``low`` (kneeling,
   sitting, crouching, or on the way down) or ``down`` (lying) - and names the signal that
   decided it. The torso angle leads when the joints are confident; otherwise the box
   carries the decision.
3. :class:`FallStateMachine` debounces the postures into states
   *upright -> low -> down -> upright again* and opens an event when someone is confirmed
   lying. The event is a **fall** when the descent - from the last frame of the last confirmed
   upright stretch to the first frame on the ground - took at most ``fall_max_seconds`` and the
   hips came down by at least ``min_drop`` body heights; otherwise it is **got down** (lying
   down on purpose, or a deep bow from kneeling). Someone first seen on the ground gives
   **found down**. The event records how long the person stayed down, whether they sat up or
   got up, and the alarm once they have been lying for ``alert_seconds``.

:class:`FallAnalytics` runs one machine per person and links a track that breaks during a
fall: a track that ends, followed within ``link_seconds`` by a new track that starts close by
and not upright, is the same person. It also keeps the per-frame signal rows and builds the
tables and the JSON summary.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

import numpy as np

SHOULDERS = (5, 6)
HIPS = (11, 12)
ANKLES = (15, 16)
LEGS = ((11, 13, 15), (12, 14, 16))   # hip, knee, ankle: left, right

#: Columns of the event table (:meth:`FallAnalytics.event_rows`).
EVENT_COLUMNS = ("event", "person", "kind", "start_s", "down_s", "descent_s", "drop",
                 "time_down_s", "recovered", "end_s", "status", "alert", "alert_s", "signal",
                 "linked", "tracks")
#: Columns of the per-frame signal table (:meth:`FallAnalytics.signal_rows`).
SIGNAL_COLUMNS = ("frame", "time_s", "person", "track", "torso_deg", "aspect", "knee_deg",
                  "height_ratio", "posture", "signal", "state")


class Posture(StrEnum):
    """What one frame says about a person, before any debouncing."""

    UP = "up"
    LOW = "low"        # neither clearly upright nor on the ground: crouching, sitting, falling
    DOWN = "down"      # on the ground


class State(StrEnum):
    """Debounced state of one person."""

    UNKNOWN = "unknown"     # not yet seen upright or down for long enough
    UPRIGHT = "upright"
    LOW = "low"             # left the upright posture, not (yet) on the ground
    DOWN = "down"


class Kind(StrEnum):
    FALL = "fall"               # fast descent to the ground
    GOT_DOWN = "got_down"       # slow descent: sat or lay down on purpose
    FOUND_DOWN = "found_down"   # already on the ground when first seen: no descent observed


# ---------------------------------------------------------------- per-frame features


@dataclass(frozen=True)
class Features:
    """Measurements of one person on one frame (pixels, degrees, ratios)."""

    torso_deg: float | None
    """Angle of the hip -> shoulder line from straight up: 0 upright, 90 lying, 180 upside
    down. ``None`` when no confident shoulder and hip were found."""
    aspect: float
    """Box width / height: about 0.3-0.5 for a standing person, above 1 for one lying across
    the image."""
    box_height: float
    centre: tuple[float, float]
    hip_y: float | None = None
    """Image y of the midpoint of the confident hips; ``None`` without a confident hip."""
    leg_deg: float | None = None
    """Angle of the hip-midpoint -> ankle-midpoint line from straight down: near 0 standing,
    near 90 sitting on the floor with the legs out in front. ``None`` without a confident
    hip and ankle."""
    knee_deg: float | None = None
    """Hip-knee-ankle angle of the straighter confident leg: about 160-180 standing or
    walking, under 100 kneeling, sitting on the heels or crouching. ``None`` when neither leg
    has three confident joints."""
    height_ratio: float | None = None
    """Box height / the person's standing height; ``None`` until a standing height is known."""


def torso_angle(keypoints: np.ndarray, min_confidence: float,
                min_length: float = 4.0) -> float | None:
    """Angle of the hip-midpoint -> shoulder-midpoint vector from vertical, in degrees.

    Uses the confident shoulders and hips (at least one of each); with both sides confident
    the midpoints are used, otherwise the one side that is. Returns ``None`` when a shoulder
    or a hip is missing, or the torso is shorter than ``min_length`` pixels (seen end-on, the
    direction is noise).
    """
    joints = np.asarray(keypoints, dtype=float)
    shoulders = [joints[i, :2] for i in SHOULDERS if joints[i, 2] >= min_confidence]
    hips = [joints[i, :2] for i in HIPS if joints[i, 2] >= min_confidence]
    if not shoulders or not hips:
        return None
    vector = np.mean(shoulders, axis=0) - np.mean(hips, axis=0)
    length = float(np.linalg.norm(vector))
    if length < min_length or not np.isfinite(length):
        return None
    # Image y grows downwards: "up" is (0, -1).
    cosine = float(-vector[1] / length)
    return float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))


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


def knee_angle(keypoints: np.ndarray, min_confidence: float) -> float | None:
    """Hip-knee-ankle angle of the straighter of the legs whose three joints are confident.

    The straighter leg, because while walking one leg is always bent; a person kneeling or
    sitting on their heels has both legs folded. ``None`` when no leg is confident.
    """
    joints = np.asarray(keypoints, dtype=float)
    angles = []
    for leg in LEGS:
        if joints[list(leg), 2].min() >= min_confidence:
            angle = joint_angle(*(joints[i] for i in leg))
            if np.isfinite(angle):
                angles.append(angle)
    return max(angles) if angles else None


def measure(box: Sequence[float], keypoints: np.ndarray, min_confidence: float,
            standing_height: float | None = None) -> Features:
    """:class:`Features` of one person from their ``xyxy`` box and ``(17, 3)`` joints."""
    x0, y0, x1, y1 = (float(v) for v in box)
    width, height = max(x1 - x0, 1e-6), max(y1 - y0, 1e-6)
    ratio = height / standing_height if standing_height else None
    joints = np.asarray(keypoints, dtype=float)
    hips = [joints[i, :2] for i in HIPS if joints[i, 2] >= min_confidence]
    ankles = [joints[i, :2] for i in ANKLES if joints[i, 2] >= min_confidence]
    leg = None
    if hips and ankles:
        down = np.mean(ankles, axis=0) - np.mean(hips, axis=0)
        length = float(np.linalg.norm(down))
        if length >= 4.0:
            leg = float(np.degrees(np.arccos(np.clip(down[1] / length, -1.0, 1.0))))
    return Features(
        torso_deg=torso_angle(keypoints, min_confidence),
        aspect=width / height,
        box_height=height,
        centre=((x0 + x1) / 2, (y0 + y1) / 2),
        hip_y=float(np.mean([hip[1] for hip in hips])) if hips else None,
        leg_deg=leg,
        knee_deg=knee_angle(keypoints, min_confidence),
        height_ratio=ratio,
    )


@dataclass(frozen=True)
class PostureThresholds:
    """Where each signal says "upright" and where it says "on the ground".

    Values between the two thresholds of a signal are "low" (no decision); the gap between
    them is the hysteresis that keeps a borderline posture from flickering.
    """

    torso_up_deg: float = 35.0
    torso_down_deg: float = 60.0
    aspect_up: float = 0.75
    aspect_down: float = 1.2
    knee_folded_deg: float = 110.0
    """Below this the legs are folded (kneeling, sitting on the heels, crouching): not
    upright, whatever the torso does."""
    legs_out_deg: float = 55.0
    """Hip -> ankle line further than this from straight down: the legs are out in front
    (sitting on the floor) - not upright either."""
    use_height: bool = False
    """Let the box height against the standing height vote. Off by default: it only means
    something with a fixed camera that does not zoom."""
    height_up: float = 0.75
    height_down: float = 0.45

    def __post_init__(self) -> None:
        if not self.torso_up_deg < self.torso_down_deg:
            raise ValueError("torso_up_deg must be below torso_down_deg")
        if not self.aspect_up < self.aspect_down:
            raise ValueError("aspect_up must be below aspect_down")
        if not self.height_down < self.height_up:
            raise ValueError("height_down must be below height_up")


def _vote(value: float | None, up: float, down: float, *, higher_is_down: bool
          ) -> Posture | None:
    if value is None:
        return None
    if higher_is_down:
        return Posture.UP if value <= up else Posture.DOWN if value >= down else Posture.LOW
    return Posture.UP if value >= up else Posture.DOWN if value <= down else Posture.LOW


def classify_posture(features: Features, thresholds: PostureThresholds
                     ) -> tuple[Posture, str]:
    """The posture on one frame and the signal(s) that decided it.

    The signals:

    * ``torso`` - the torso angle, when the shoulders and hips were confident. It leads:
      upright, between the thresholds, or lying.
    * ``aspect`` - the box aspect ratio. With a torso angle it can only turn "low" into
      "down" (a body lying across the image whose joints are placed half-way); without
      one it decides alone. It never overrules an upright torso: a standing person with
      the arms stretched out has a wide box too.
    * ``height`` - the box height against the standing height (``use_height``), used like
      the aspect ratio.
    * ``legs`` - folded legs (knee angle under ``knee_folded_deg``) or legs out in front
      (hip -> ankle line beyond ``legs_out_deg`` from vertical) turn "up" into "low":
      kneeling, sitting on the heels and sitting on the floor keep the torso upright but
      are not standing.

    The returned signal names the signal(s) behind the result, joined with ``+``.
    """
    torso = _vote(features.torso_deg, thresholds.torso_up_deg, thresholds.torso_down_deg,
                  higher_is_down=True)
    box = {"aspect": _vote(features.aspect, thresholds.aspect_up, thresholds.aspect_down,
                           higher_is_down=True)}
    if thresholds.use_height:
        box["height"] = _vote(features.height_ratio, thresholds.height_up,
                              thresholds.height_down, higher_is_down=False)
    box = {name: vote for name, vote in box.items() if vote is not None}
    box_down = [name for name, vote in box.items() if vote is Posture.DOWN]

    if torso is Posture.DOWN:
        return Posture.DOWN, "+".join(["torso", *box_down])
    if torso is Posture.LOW:
        if box_down:
            return Posture.DOWN, "+".join(box_down)
        return Posture.LOW, "torso"
    if torso is None:
        if box_down:
            return Posture.DOWN, "+".join(box_down)
        low = [name for name, vote in box.items() if vote is Posture.LOW]
        if low:
            return Posture.LOW, "+".join(low)
    folded = features.knee_deg is not None and features.knee_deg < thresholds.knee_folded_deg
    out = features.leg_deg is not None and features.leg_deg > thresholds.legs_out_deg
    if folded or out:
        return Posture.LOW, "legs"
    return Posture.UP, "torso" if torso is Posture.UP else "box"


class StandingReference:
    """A person's standing height: the median box height over their last upright frames.

    Only frames classified upright feed it, so it holds still while the person is low or on
    the ground; the window (in frames of the video clock) lets it follow someone walking
    towards or away from the camera.
    """

    def __init__(self, window: int) -> None:
        if window < 1:
            raise ValueError("window must be >= 1")
        self.window = window
        self._heights: deque[tuple[int, float]] = deque()

    def update(self, height: float, index: int) -> None:
        self._heights.append((int(index), float(height)))
        while self._heights[0][0] <= index - self.window:
            self._heights.popleft()

    @property
    def height(self) -> float | None:
        if not self._heights:
            return None
        return float(np.median([value for _, value in self._heights]))

    def copy_from(self, other: StandingReference) -> None:
        self._heights = deque(other._heights)


# ---------------------------------------------------------------- state machine


@dataclass
class FallEvent:
    """One time a person went down (fall, got down or found down) and what happened next.

    Frames are indices of the video clock. ``end_frame`` is the first frame of the stretch
    that ended the time on the ground - standing up (``recovered``) or sitting / kneeling
    up (``sat_up``) - or the last frame considered (``down_at_end``, ``lost``).
    """

    number: int
    person: int
    kind: Kind
    start_frame: int            # last upright frame (first frame seen for found_down)
    down_frame: int             # first frame of the confirmed stretch on the ground
    signal: str                 # signal(s) that voted "down" on the confirming frame
    drop: float | None          # how far the hips came down, in upright body heights
    end_frame: int
    recovered: bool = False     # stood up again (possibly after sitting up first)
    status: str = "down"        # down -> recovered | sat_up | down_at_end | lost
    alert_frame: int | None = None
    linked: bool = False        # the person's track broke during the descent or on the ground
    tracks: tuple[int, ...] = ()

    @property
    def descent_frames(self) -> int:
        return self.down_frame - self.start_frame


@dataclass
class _Mark:
    """Where a person's body was on a frame: hips and box centre (image y), box height."""

    hip_y: float | None
    centre_y: float
    height: float


class FallStateMachine:
    """Debounced posture states of one person, and the events they produce.

    A confirmed stretch on the ground opens an event. It is a **fall** when the descent from
    the last upright frame took at most ``fall_max_seconds`` *and* the body really came
    down - the hips (the box centre when the hips are not confident) dropped by at least
    ``min_drop`` upright body heights. A fast descent without that drop (a deep bow from
    kneeling, where the torso tips but the hips stay on the heels) and every slower descent
    are **got down**; someone first seen on the ground is **found down**.

    The time on the ground ends when the person stands up (``confirm_up_seconds`` upright:
    ``recovered``) or sits / kneels up (``confirm_sit_seconds`` of not lying: ``sat_up``;
    standing up later still marks the event recovered). The alert is raised once the person
    has been lying for ``alert_seconds``.

    Args:
        fps: Frame rate, to turn frames into seconds.
        fall_max_seconds: Longest descent that can be a fall.
        min_drop: Smallest hip drop of a fall, in upright body heights (box height on the
            last upright frame). Standing to lying drops the hips by about 0.45.
        confirm_down_seconds: The posture must say "down" this long before the person counts
            as on the ground (removes one-frame keypoint glitches).
        confirm_up_seconds: An upright stretch must last this long to count: to leave the
            unknown state, to recover from the ground, and to define the "last upright
            frame" a descent is measured from.
        confirm_sit_seconds: Not lying (but not upright) this long ends the time on the
            ground; longer than ``confirm_up_seconds`` because a lying body's torso angle
            wanders into the in-between band.
        alert_seconds: Lying this long raises the alert.
    """

    def __init__(self, fps: float, *, fall_max_seconds: float = 1.0, min_drop: float = 0.05,
                 confirm_down_seconds: float = 0.2, confirm_up_seconds: float = 0.3,
                 confirm_sit_seconds: float = 1.0, alert_seconds: float = 3.0) -> None:
        if fps <= 0:
            raise ValueError("fps must be positive")
        self.fps = float(fps)
        self.fall_max_frames = fall_max_seconds * fps
        self.min_drop = min_drop
        self.confirm_down_frames = max(0, round(confirm_down_seconds * fps))
        self.confirm_up_frames = max(0, round(confirm_up_seconds * fps))
        self.confirm_sit_frames = max(0, round(confirm_sit_seconds * fps))
        self.alert_frames = alert_seconds * fps
        self.state = State.UNKNOWN
        self.event: FallEvent | None = None     # the open event while DOWN
        self.closed: list[FallEvent] = []
        # Runs of identical postures: first frame of the current run, its posture.
        self._run_posture: Posture | None = None
        self._run_start = 0
        self._run_signal = ""
        self._off_ground_start: int | None = None   # first frame of the current non-DOWN run
        self.last_upright: int | None = None        # last frame of a confirmed upright run
        self._upright_mark: _Mark | None = None     # the body on that frame
        self._lowest_hip: float | None = None       # largest hip y since then
        self._lowest_centre: float | None = None    # largest box-centre y since then
        self.first_frame: int | None = None

    def _drop(self) -> float | None:
        mark = self._upright_mark
        if mark is None or mark.height <= 0:
            return None
        if mark.hip_y is not None and self._lowest_hip is not None:
            return (self._lowest_hip - mark.hip_y) / mark.height
        if self._lowest_centre is not None:
            return (self._lowest_centre - mark.centre_y) / mark.height
        return None

    def update(self, posture: Posture, signal: str, frame_index: int, *,
               mark: _Mark | None = None, number: int = 0, person: int = 0
               ) -> FallEvent | None:
        """Feed one frame's posture; return the event opened on this frame, if any.

        ``mark`` is where the body is on this frame (hips, box centre, box height); without
        it the drop is unknown and a fall is decided by the descent time alone.
        """
        if self.first_frame is None:
            self.first_frame = frame_index
        if posture is not self._run_posture:
            self._run_posture, self._run_start = posture, frame_index
            self._run_signal = signal
        if posture is Posture.DOWN:
            self._off_ground_start = None
        elif self._off_ground_start is None:
            self._off_ground_start = frame_index
        run_frames = frame_index - self._run_start
        if mark is not None:
            if mark.hip_y is not None:
                self._lowest_hip = max(self._lowest_hip or mark.hip_y, mark.hip_y)
            self._lowest_centre = max(self._lowest_centre or mark.centre_y, mark.centre_y)

        if posture is Posture.UP and run_frames >= self.confirm_up_frames:
            self.last_upright = frame_index
            self._upright_mark = mark
            self._lowest_hip = None if mark is None else mark.hip_y
            self._lowest_centre = None if mark is None else mark.centre_y
            if self.state is State.DOWN and self.event is not None:
                self.event.recovered, self.event.status = True, "recovered"
                self.event.end_frame = self._off_ground_start
                self.closed.append(self.event)
                self.event = None
            elif self.closed and self.closed[-1].status == "sat_up":
                self.closed[-1].recovered, self.closed[-1].status = True, "recovered"
            self.state = State.UPRIGHT
            return None

        if self.state is State.DOWN:
            assert self.event is not None
            off = self._off_ground_start
            if off is not None and posture is not Posture.UP and \
                    frame_index - off >= self.confirm_sit_frames:
                self.event.status, self.event.end_frame = "sat_up", off
                self.closed.append(self.event)
                self.event = None
                self.state = State.LOW
                return None
            self.event.end_frame = frame_index
            if self.event.alert_frame is None and posture is Posture.DOWN and \
                    frame_index - self.event.down_frame >= self.alert_frames:
                self.event.alert_frame = frame_index
            return None

        if posture is Posture.DOWN and run_frames >= self.confirm_down_frames:
            down = self._run_start
            if self.last_upright is None:
                kind, start, drop = Kind.FOUND_DOWN, self.first_frame, None
            else:
                start, drop = self.last_upright, self._drop()
                fast = down - start <= self.fall_max_frames
                kind = Kind.FALL if fast and (drop is None or drop >= self.min_drop) \
                    else Kind.GOT_DOWN
            self.event = FallEvent(number=number, person=person, kind=kind, start_frame=start,
                                   down_frame=down, signal=self._run_signal, drop=drop,
                                   end_frame=frame_index)
            self.state = State.DOWN
            if frame_index - down >= self.alert_frames:
                self.event.alert_frame = frame_index
            return self.event

        if self.state is State.UPRIGHT and posture is not Posture.UP:
            self.state = State.LOW
        return None

    def down_seconds(self, frame_index: int) -> float:
        """Seconds on the ground so far (0 when not down)."""
        if self.event is None:
            return 0.0
        return max(0, frame_index - self.event.down_frame) / self.fps

    def close(self, last_frame: int, status: str) -> None:
        """End of the video (``down_at_end``) or the track was lost (``lost``)."""
        if self.event is not None:
            self.event.status = status
            self.event.end_frame = last_frame
            self.closed.append(self.event)
            self.event = None

    def lose(self, last_frame: int) -> None:
        """The person has not been seen for too long while down: close the event as ``lost``
        (ending on ``last_frame``, the last frame they were seen) and start over, so that if
        the same person comes back their posture is judged afresh."""
        self.close(last_frame, "lost")
        self.state = State.UNKNOWN
        self._run_posture, self._run_signal = None, ""
        self._off_ground_start = None
        self.last_upright, self._upright_mark = None, None
        self._lowest_hip = self._lowest_centre = None
        self.first_frame = None

    @property
    def events(self) -> list[FallEvent]:
        """Every event, the open one included."""
        return [*self.closed, *([self.event] if self.event is not None else [])]


# ---------------------------------------------------------------- per-person analytics


@dataclass
class PersonState:
    """Everything known about one person (one or several linked tracks)."""

    person: int
    machine: FallStateMachine
    reference: StandingReference
    tracks: list[int]
    first_frame: int
    last_frame: int
    last_centre: tuple[float, float]
    last_height: float
    posture: Posture = Posture.LOW
    signal: str = ""
    features: Features | None = None
    frames_seen: int = 0
    frames_with_torso: int = 0
    linked_pending: bool = False    # a track break since the last upright stretch


@dataclass(frozen=True)
class Measurement:
    """What the pipeline needs to draw one tracked detection on one frame."""

    tracker_id: int
    person: int
    features: Features
    posture: Posture
    signal: str
    state: State
    down_seconds: float
    alert: bool
    kind: Kind | None           # kind of the open event (while down)


@dataclass(frozen=True)
class Link:
    """A track that broke and was joined to an earlier person."""

    person: int
    old_track: int
    new_track: int
    frame: int
    gap_frames: int
    distance: float             # in standing heights


class FallAnalytics:
    """Fall detection over a video, one :class:`FallStateMachine` per person.

    Args:
        fps: Frame rate.
        thresholds: Posture thresholds (see :class:`PostureThresholds`).
        min_confidence: Joints below this are not used (torso, legs, hips).
        fall_max_seconds, min_drop, confirm_down_seconds, confirm_up_seconds,
            confirm_sit_seconds, alert_seconds: see :class:`FallStateMachine`.
        reference_seconds: Window of upright frames the standing height is the median of.
        link_seconds: A new track can continue a person whose track ended at most this long
            before (``0`` disables linking).
        link_distance: ... if it starts within this many standing heights of where that
            person was last seen.
        lost_seconds: A person on the ground who has not been seen for this long is
            reported as ``lost`` rather than ``down_at_end``. The event is closed as soon as
            the gap exceeds this (and ``link_seconds``, so a broken track can still be linked
            back); if the person comes back, they start over.
        min_track_seconds: Tracks seen for less than this, without an event, are not reported.
    """

    def __init__(self, fps: float, thresholds: PostureThresholds | None = None, *,
                 min_confidence: float = 0.4, fall_max_seconds: float = 1.0,
                 min_drop: float = 0.05, confirm_down_seconds: float = 0.2,
                 confirm_up_seconds: float = 0.3, confirm_sit_seconds: float = 1.0,
                 alert_seconds: float = 3.0, reference_seconds: float = 3.0,
                 link_seconds: float = 1.0, link_distance: float = 1.5,
                 lost_seconds: float = 1.0, min_track_seconds: float = 1.0) -> None:
        if fps <= 0:
            raise ValueError("fps must be positive")
        self.fps = float(fps)
        self.thresholds = thresholds or PostureThresholds()
        self.min_confidence = min_confidence
        self.machine_options = {
            "fall_max_seconds": fall_max_seconds, "min_drop": min_drop,
            "confirm_down_seconds": confirm_down_seconds,
            "confirm_up_seconds": confirm_up_seconds,
            "confirm_sit_seconds": confirm_sit_seconds, "alert_seconds": alert_seconds}
        FallStateMachine(fps, **self.machine_options)  # validate early
        self.alert_seconds = alert_seconds
        self.reference_frames = max(1, round(reference_seconds * fps))
        self.link_frames = round(link_seconds * fps)
        self.link_distance = link_distance
        self.lost_frames = round(lost_seconds * fps)
        self.min_track_frames = max(1, round(min_track_seconds * fps))
        self.people: dict[int, PersonState] = {}
        self.track_to_person: dict[int, int] = {}
        self.links: list[Link] = []
        self.rows: list[dict] = []
        self._next_event = 1
        self.last_frame = -1

    # -------------------------------------------------------------- updating

    def _new_person(self, tracker_id: int, frame_index: int, box: Sequence[float]
                    ) -> PersonState:
        number = 1 + max(self.people, default=0)
        x0, y0, x1, y1 = (float(v) for v in box)
        person = PersonState(
            person=number, machine=FallStateMachine(self.fps, **self.machine_options),
            reference=StandingReference(self.reference_frames), tracks=[tracker_id],
            first_frame=frame_index, last_frame=frame_index,
            last_centre=((x0 + x1) / 2, (y0 + y1) / 2), last_height=y1 - y0)
        self.people[number] = person
        return person

    def _link_candidate(self, box: Sequence[float], keypoints: np.ndarray, frame_index: int,
                        active: set[int]) -> tuple[PersonState, float] | None:
        """The person a brand-new track continues, if any (see the class docstring)."""
        if self.link_frames <= 0:
            return None
        x0, y0, x1, y1 = (float(v) for v in box)
        centre = np.array([(x0 + x1) / 2, (y0 + y1) / 2])
        best: tuple[PersonState, float] | None = None
        for person in self.people.values():
            gap = frame_index - person.last_frame
            if person.person in active or not 0 < gap <= self.link_frames:
                continue
            standing = person.reference.height or person.last_height
            distance = float(np.linalg.norm(centre - np.array(person.last_centre))) / standing
            if distance > self.link_distance:
                continue
            features = measure(box, keypoints, self.min_confidence, person.reference.height)
            posture, _ = classify_posture(features, self.thresholds)
            if posture is Posture.UP:
                continue  # a new track that starts upright is a new person (or a re-entry)
            if person.machine.state is State.DOWN and posture is not Posture.DOWN:
                continue  # someone lying continues lying; the partner kneeling by them is not them
            if best is None or distance < best[1]:
                best = (person, distance)
        return best

    def update(self, tracker_ids: Sequence[int], boxes: np.ndarray, keypoints: np.ndarray,
               frame_index: int) -> list[Measurement]:
        """Process one frame: ``boxes`` is ``(N, 4)`` xyxy, ``keypoints`` ``(N, 17, 3)``."""
        boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
        keypoints = np.asarray(keypoints, dtype=float).reshape(len(boxes), -1, 3) \
            if len(boxes) else np.zeros((0, 17, 3))
        self.last_frame = max(self.last_frame, frame_index)
        # Someone down who has been unseen too long (and can no longer be linked) is lost:
        # close the event now, not only at the end, so a live view does not keep showing them
        # as down (e.g. they got up and the tracker gave them a new number).
        lost_after = max(self.lost_frames, self.link_frames)
        for person in self.people.values():
            if person.machine.event is not None and \
                    frame_index - person.last_frame > lost_after:
                person.machine.lose(person.last_frame)
        items = [(int(t), box, joints)
                 for t, box, joints in zip(tracker_ids, boxes, keypoints, strict=True)]

        def current(tracker_id: int) -> bool:
            number = self.track_to_person.get(tracker_id)
            return number is not None and self.people[number].tracks[-1] == tracker_id

        # Tracks that already belong to someone first, so that a new track is only linked
        # to a person whose own track is really gone on this frame.
        order = sorted(range(len(items)), key=lambda i: not current(items[i][0]))
        active: set[int] = set()
        results: dict[int, Measurement] = {}
        for i in order:
            tracker_id, box, joints = items[i]
            if current(tracker_id):
                person = self.people[self.track_to_person[tracker_id]]
            elif tracker_id in self.track_to_person:
                # A track that was continued by a newer one came back. If that person's newer
                # track is not on this frame, the tracker has swapped back: the old id is the
                # person again. Otherwise the tracker has put the old number on someone else
                # (often the partner kneeling next to the one on the ground): a new person.
                owner = self.people[self.track_to_person[tracker_id]]
                if owner.person not in active and owner.last_frame < frame_index:
                    person = owner
                    person.tracks.append(tracker_id)
                else:
                    person = self._new_person(tracker_id, frame_index, box)
            else:
                candidate = self._link_candidate(box, joints, frame_index, active)
                if candidate is not None:
                    person, distance = candidate
                    self.links.append(Link(person.person, person.tracks[-1], tracker_id,
                                           frame_index, frame_index - person.last_frame,
                                           round(distance, 2)))
                    person.tracks.append(tracker_id)
                    if person.machine.event is not None:
                        person.machine.event.linked = True
                    person.linked_pending = True
                else:
                    person = self._new_person(tracker_id, frame_index, box)
            self.track_to_person[tracker_id] = person.person
            if person.person in active:
                continue  # two tracks of one person on the same frame: keep the first
            active.add(person.person)
            results[i] = self._update_person(person, tracker_id, box, joints, frame_index)
        return [results[i] for i in sorted(results)]

    def _update_person(self, person: PersonState, tracker_id: int, box: np.ndarray,
                       joints: np.ndarray, frame_index: int) -> Measurement:
        features = measure(box, joints, self.min_confidence, person.reference.height)
        posture, signal = classify_posture(features, self.thresholds)
        if posture is Posture.UP:
            person.reference.update(features.box_height, frame_index)
        gap = frame_index - person.last_frame
        person.frames_seen += gap if 0 < gap <= max(1, self.lost_frames) else 1
        person.last_frame, person.last_centre = frame_index, features.centre
        person.last_height = features.box_height
        person.posture, person.signal, person.features = posture, signal, features
        person.frames_with_torso += features.torso_deg is not None
        machine = person.machine
        mark = _Mark(features.hip_y, features.centre[1], features.box_height)
        event = machine.update(posture, signal, frame_index, mark=mark,
                               number=self._next_event, person=person.person)
        if event is not None:
            self._next_event += 1
            event.tracks = tuple(person.tracks)
            event.linked = person.linked_pending and event.kind is not Kind.FOUND_DOWN
        if machine.state is State.UPRIGHT:
            person.linked_pending = False
        if machine.event is not None:
            machine.event.tracks = tuple(dict.fromkeys(
                [*machine.event.tracks, tracker_id]))
        self.rows.append({
            "frame": frame_index,
            "time_s": _round(frame_index / self.fps),
            "person": person.person,
            "track": tracker_id,
            "torso_deg": None if features.torso_deg is None else _round(features.torso_deg, 1),
            "aspect": _round(features.aspect),
            "knee_deg": None if features.knee_deg is None else _round(features.knee_deg, 1),
            "height_ratio": None if features.height_ratio is None
            else _round(features.height_ratio),
            "posture": posture.value,
            "signal": signal,
            "state": machine.state.value,
        })
        open_event = machine.event
        return Measurement(
            tracker_id=tracker_id, person=person.person, features=features, posture=posture,
            signal=signal, state=machine.state, down_seconds=machine.down_seconds(frame_index),
            alert=open_event is not None and open_event.alert_frame is not None,
            kind=open_event.kind if open_event is not None else None)

    def finish(self, last_frame: int | None = None) -> None:
        """Close the events still open at the end of the video."""
        last = self.last_frame if last_frame is None else last_frame
        for person in self.people.values():
            if person.machine.event is None:
                continue
            if last - person.last_frame > self.lost_frames:
                person.machine.close(person.last_frame, "lost")
            else:
                event = person.machine.event
                if event.alert_frame is None and last - event.down_frame >= \
                        self.alert_seconds * self.fps:
                    event.alert_frame = last
                person.machine.close(last, "down_at_end")

    # -------------------------------------------------------------- results

    @property
    def events(self) -> list[FallEvent]:
        events = [event for person in self.people.values()
                  for event in person.machine.events]
        return sorted(events, key=lambda event: (event.down_frame, event.person))

    def person_of(self, tracker_id: int) -> int | None:
        return self.track_to_person.get(int(tracker_id))

    def reported_people(self) -> list[int]:
        """People seen long enough, or with at least one event."""
        return sorted(number for number, person in self.people.items()
                      if person.machine.events or person.frames_seen >= self.min_track_frames)

    def event_rows(self) -> list[dict]:
        rows = []
        for event in self.events:
            down_s = event.down_frame / self.fps
            rows.append({
                "event": event.number,
                "person": event.person,
                "kind": event.kind.value,
                "start_s": _round(event.start_frame / self.fps),
                "down_s": _round(down_s),
                "descent_s": None if event.kind is Kind.FOUND_DOWN
                else _round(event.descent_frames / self.fps),
                "drop": None if event.drop is None else _round(event.drop),
                "time_down_s": _round((event.end_frame - event.down_frame) / self.fps),
                "recovered": event.recovered,
                "end_s": _round(event.end_frame / self.fps),
                "status": event.status,
                "alert": event.alert_frame is not None,
                "alert_s": None if event.alert_frame is None
                else _round(event.alert_frame / self.fps),
                "signal": event.signal,
                "linked": event.linked,
                "tracks": " ".join(str(t) for t in event.tracks),
            })
        return rows

    def person_row(self, number: int) -> dict:
        person = self.people[number]
        events = person.machine.events
        kinds = [event.kind for event in events]
        return {
            "person": number,
            "tracks": " ".join(str(t) for t in person.tracks),
            "falls": kinds.count(Kind.FALL),
            "got_down": kinds.count(Kind.GOT_DOWN),
            "found_down": kinds.count(Kind.FOUND_DOWN),
            "recovered": sum(event.recovered for event in events),
            "alerts": sum(event.alert_frame is not None for event in events),
            "longest_down_s": _round(max(((e.end_frame - e.down_frame) / self.fps
                                          for e in events), default=0.0)),
            "state": person.machine.state.value,
            "seen_s": _round(person.frames_seen / self.fps),
            "torso_share": _round(person.frames_with_torso / max(1, person.frames_seen)),
            "first_seen_s": _round(person.first_frame / self.fps),
        }

    def table(self) -> list[dict]:
        return [self.person_row(number) for number in self.reported_people()]

    def signal_rows(self) -> list[dict]:
        return list(self.rows)

    def summary(self) -> dict:
        events = self.event_rows()
        kinds = [row["kind"] for row in events]
        return {
            "falls": kinds.count(Kind.FALL.value),
            "got_down": kinds.count(Kind.GOT_DOWN.value),
            "found_down": kinds.count(Kind.FOUND_DOWN.value),
            "recovered": sum(row["recovered"] for row in events),
            "alerts": sum(row["alert"] for row in events),
            "track_links": len(self.links),
            "links": [{"person": link.person, "old_track": link.old_track,
                       "new_track": link.new_track, "time_s": _round(link.frame / self.fps),
                       "gap_s": _round(link.gap_frames / self.fps),
                       "distance": link.distance} for link in self.links],
            "people": self.table(),
            "events": events,
        }


def _round(value: float, digits: int = 2) -> float:
    return round(float(value), digits)
