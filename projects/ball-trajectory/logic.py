"""Ball trajectory logic: which detection is the ball, its path, and where it was hit.

No model and no video here - plain numbers in, plain numbers out - so every rule is
unit-tested on made-up detections (``tests/test_ball_trajectory.py``).

Coordinates come in two kinds. *Image* coordinates are pixels of the frame the ball was seen
in. *Reference* coordinates (``rx``, ``ry``) are the same point mapped onto the first frame of
its shot by the camera-motion homography (``motion.py``), so a ball standing still in the hall
keeps its reference position while the camera tilts and zooms. Linking and flight fitting use
reference coordinates; drawing maps them back into each frame.

The steps, in order:

1. :func:`in_foot_zone` - a candidate in the bottom part of a player's box is a shoe (bright
   shoes look like a ball to the model);
2. :func:`static_candidates` - a candidate that keeps coming back at the same reference spot
   is part of the hall (a lamp, a ball on the bench), not the ball in play;
3. :func:`link_tracklets` - greedy frame-to-frame linking with a constant-velocity prediction,
   in short pieces (*tracklets*); a global best path over the whole video was tried first and
   locked onto heads and the net, so linking stays local;
4. :func:`choose_ball` - one ball per frame: the point of the strongest tracklet present,
   among tracklets that are long enough, move, and are not mostly inside a player's box;
5. :func:`split_runs` - the path is split where the ball is lost for long (or at a cut);
6. :func:`segment_flights`, :func:`build_flights` - each run is cut into pieces that are each
   well described by a parabola in time (what a ball in free flight draws, also in a
   perspective view over a short time); the cuts are the contacts, and frames inside a flight
   where the ball was not found are filled from its parabola;
7. :func:`attach_players`, :func:`merge_unclaimed` - who was nearest the ball at each
   contact; a "contact" with nobody in reach is joined back into one flight;
8. :func:`apex_height_m` - with a time scale, the apex height from the flight time.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np

G = 9.81
"""Gravity, m/s^2."""

# Kinds of flight ends. Only "contact" is a change of direction found in the path; the others
# say why the path stops there, so the flight time measured to them is a lower bound.
CONTACT = "contact"
APPEARS = "appears"
LOST = "lost"
CUT = "cut"
VIDEO_START = "video start"
VIDEO_END = "video end"


@dataclass
class Candidate:
    """One ball detection: image position, reference position, confidence."""

    frame: int
    x: float
    y: float
    rx: float
    ry: float
    conf: float
    size: float = 0.0
    in_person: bool = False
    """The centre lies inside a person's box (a hand, a head, a knee - or the ball at a
    contact)."""


@dataclass
class BallPoint:
    """The ball on one frame: detected, or filled in between two detections."""

    frame: int
    x: float
    y: float
    rx: float
    ry: float
    detected: bool
    conf: float = 0.0
    tracklet: int = -1


@dataclass
class FlightEnd:
    """Where a flight starts or ends, and who was nearest the ball there."""

    frame: int
    kind: str
    x: float
    y: float
    player: int | None = None
    """Tracker id of the nearest person if within reach, else None."""
    distance_px: float | None = None
    """Distance from the ball to that person's box (0 inside it), image pixels."""


@dataclass
class Flight:
    """The ball between two ends; ``points`` are its frames, detected and filled."""

    number: int
    shot: int
    start: FlightEnd
    end: FlightEnd
    points: list[BallPoint] = field(default_factory=list)
    rms_px: float = 0.0
    """Root-mean-square distance of the detections from the fitted parabola."""

    @property
    def frames(self) -> int:
        return self.end.frame - self.start.frame

    @property
    def complete(self) -> bool:
        """Both ends are contacts: the measured time is the real time between them."""
        return self.start.kind == CONTACT and self.end.kind == CONTACT

    def apex(self) -> BallPoint:
        """The highest point on screen, judged in reference coordinates (camera motion
        removed): smallest ``ry``."""
        return min(self.points, key=lambda p: p.ry)


# -- 1 and 2: rejecting candidates ---------------------------------------------------------

def in_foot_zone(x: float, y: float, boxes: np.ndarray, fraction: float) -> bool:
    """True if ``(x, y)`` lies in the bottom ``fraction`` of any person box (or just below
    it, by 3 % of its height): shoes, not the ball."""
    if fraction <= 0:
        return False
    for x1, y1, x2, y2 in np.asarray(boxes, dtype=float).reshape(-1, 4):
        height = y2 - y1
        if x1 <= x <= x2 and y2 - fraction * height <= y <= y2 + 0.03 * height:
            return True
    return False


def static_candidates(candidates: Sequence[Candidate], radius: float, min_frames: int,
                      ) -> np.ndarray:
    """Boolean mask: candidates whose reference position is matched (within ``radius``) by
    candidates on at least ``min_frames`` different frames - a fixed thing in the hall.

    Give the candidates of one shot only (reference coordinates differ between shots).
    A ball in flight passes a spot in a frame or two; only a ball held still for longer than
    ``min_frames`` frames would be dropped, and it is not in flight then.
    """
    n = len(candidates)
    static = np.zeros(n, dtype=bool)
    if n == 0:
        return static
    points = np.array([(c.rx, c.ry) for c in candidates], dtype=float)
    frames = np.array([c.frame for c in candidates])
    for start in range(0, n, 512):
        chunk = points[start:start + 512]
        near = np.hypot(chunk[:, None, 0] - points[None, :, 0],
                        chunk[:, None, 1] - points[None, :, 1]) <= radius
        for row, hits in enumerate(near):
            static[start + row] = len(np.unique(frames[hits])) >= min_frames
    return static


# -- 3 to 5: one ball path -----------------------------------------------------------------

def _velocity(track: list[Candidate], span: int) -> tuple[float, float] | None:
    """Velocity (reference px per frame) from the last point and the most recent point at
    least ``span`` frames before it. Measuring over a few frames instead of the last pair
    matters on videos with repeated frames, where the last step is often zero."""
    if len(track) < 2:
        return None
    last = track[-1]
    earlier = next((c for c in reversed(track[:-1]) if last.frame - c.frame >= span), track[0])
    dt = last.frame - earlier.frame
    if dt <= 0:
        return None
    return (last.rx - earlier.rx) / dt, (last.ry - earlier.ry) / dt


def link_tracklets(frames: Sequence[Sequence[Candidate]], *, max_gap: int, gate_px: float,
                   gate_speed: float, start_gate: float, velocity_span: int = 3,
                   ) -> list[list[Candidate]]:
    """Link candidates into tracklets, greedily, frame by frame (one shot, time order).

    A tracklet with two or more points predicts its next position at constant velocity and
    accepts a candidate within ``gate_px + gate_speed * speed * dt`` of the prediction; a
    tracklet of one point accepts anything within ``start_gate * dt``. Closest pairs are
    matched first; a candidate that matches nothing starts a tracklet; a tracklet unmatched
    for more than ``max_gap`` frames is closed.
    """
    tracklets: list[list[Candidate]] = []
    active: list[list[Candidate]] = []
    for candidates in frames:
        if not candidates:
            continue
        frame = candidates[0].frame
        pairs = []
        for k, track in enumerate(active):
            last = track[-1]
            dt = frame - last.frame
            velocity = _velocity(track, velocity_span)
            if velocity is None:
                px, py, gate = last.rx, last.ry, start_gate * dt
            else:
                vx, vy = velocity
                px, py = last.rx + vx * dt, last.ry + vy * dt
                gate = gate_px + gate_speed * float(np.hypot(vx, vy)) * dt
            for j, c in enumerate(candidates):
                distance = float(np.hypot(c.rx - px, c.ry - py))
                if distance <= gate:
                    pairs.append((distance, k, j))
        used_tracks, used_candidates = set(), set()
        for _, k, j in sorted(pairs):
            if k in used_tracks or j in used_candidates:
                continue
            active[k].append(candidates[j])
            used_tracks.add(k)
            used_candidates.add(j)
        for j, c in enumerate(candidates):
            if j not in used_candidates:
                track = [c]
                tracklets.append(track)
                active.append(track)
        active = [t for t in active if frame - t[-1].frame <= max_gap]
    return tracklets


def extent(track: Sequence[Candidate]) -> float:
    """Largest side of the bounding box of a tracklet's reference positions."""
    xs = [c.rx for c in track]
    ys = [c.ry for c in track]
    return max(max(xs) - min(xs), max(ys) - min(ys))


def inside_share(track: Sequence[Candidate]) -> float:
    """Share of a tracklet's points that lie inside a person's box."""
    return sum(c.in_person for c in track) / len(track) if track else 0.0


def choose_ball(tracklets: Sequence[Sequence[Candidate]], *, min_points: int,
                min_extent: float, max_inside: float = 1.0) -> dict[int, BallPoint]:
    """One ball per frame. Tracklets shorter than ``min_points``, moving less than
    ``min_extent`` reference pixels (flickers, things that stay put) or with more than
    ``max_inside`` of their points inside people's boxes (a head, a hand or a knee moving with
    its player; the ball spends most of its time in the air between players) are dropped. On
    a frame claimed by several tracklets the one with the larger score (points x mean
    confidence) wins."""
    best: dict[int, tuple[float, BallPoint]] = {}
    for number, track in enumerate(tracklets):
        if (len(track) < min_points or extent(track) < min_extent
                or inside_share(track) > max_inside):
            continue
        score = len(track) * float(np.mean([c.conf for c in track]))
        for c in track:
            if c.frame not in best or score > best[c.frame][0]:
                best[c.frame] = (score, BallPoint(c.frame, c.x, c.y, c.rx, c.ry, True, c.conf,
                                                  number))
    return {frame: point for frame, (_, point) in sorted(best.items())}


def split_runs(ball: Mapping[int, BallPoint], frames: Sequence[int],
               shot_of: Mapping[int, int], max_gap: int) -> list[list[BallPoint]]:
    """Split the ball path into runs: a new run starts at a new shot, or when the ball was not
    seen for more than ``max_gap`` frames (it left the picture, or was lost for long)."""
    runs: list[list[BallPoint]] = []
    current: list[BallPoint] = []
    for f in sorted(frames):
        point = ball.get(f)
        if point is None:
            continue
        if current and (shot_of.get(f) != shot_of.get(current[-1].frame)
                        or f - current[-1].frame > max_gap):
            runs.append(current)
            current = []
        current.append(point)
    if current:
        runs.append(current)
    return runs


# -- 6: flights ----------------------------------------------------------------------------

def _suffix_fit_costs(t: np.ndarray, x: np.ndarray, y: np.ndarray, end: int, first: int,
                      ) -> np.ndarray:
    """Sum of squared residuals of a least-squares parabola (x(t), y(t) separately) for every
    segment ``i..end`` with ``first <= i <= end``; returns an array indexed by ``i - first``.

    Computed from suffix sums of the moments, centred on the end point for accuracy.
    """
    tau = (t[first:end + 1] - t[end]) / 30.0
    dx = x[first:end + 1] - x[end]
    dy = y[first:end + 1] - y[end]
    powers = np.stack([tau ** p for p in range(5)])            # (5, m)

    def suffix(values: np.ndarray) -> np.ndarray:
        return np.cumsum(values[..., ::-1], axis=-1)[..., ::-1]

    moments = suffix(powers)                                   # (5, m): sum over i..end
    a = np.stack([np.stack([moments[r + c] for c in range(3)], -1) for r in range(3)], -2)
    a = a + np.eye(3) * 1e-9                                   # (m, 3, 3)
    costs = np.zeros(len(tau))
    for values in (dx, dy):
        b = suffix(powers[:3] * values).T                      # (m, 3)
        sq = suffix(values ** 2)
        coef = np.linalg.solve(a, b[..., None])[..., 0]
        costs += np.maximum(sq - np.einsum("mk,mk->m", coef, b), 0.0)
    return costs


def segment_flights(t: Sequence[float], x: Sequence[float], y: Sequence[float], *,
                    penalty: float, min_points: int, max_points: int = 400) -> list[int]:
    """Cut a path into pieces that are each close to a parabola in time; return the indices
    of the cut points, first and last point included (``[0, ..., n - 1]``).

    Neighbouring pieces share their cut point: the contact is the end of one flight and the
    start of the next. The cuts minimise (sum of squared residuals + ``penalty`` per piece)
    exactly, by dynamic programming over all cut positions; a piece has at least
    ``min_points`` points (and at most ``max_points``). ``penalty`` is in squared pixels:
    roughly, a cut is made where it removes more squared error than that.
    """
    t = np.asarray(t, dtype=float)
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n = len(t)
    if n < 2 * min_points - 1:
        return [0, n - 1] if n > 1 else [0]
    best = np.full(n, np.inf)
    previous = np.full(n, -1)
    best[0] = 0.0
    for end in range(min_points - 1, n):
        first = max(0, end - max_points + 1)
        last = end - min_points + 1
        costs = _suffix_fit_costs(t, x, y, end, first)[: last - first + 1]
        totals = best[first:last + 1] + costs + penalty
        k = int(np.argmin(totals))
        best[end], previous[end] = totals[k], first + k
    if not np.isfinite(best[n - 1]):
        return [0, n - 1]
    cuts = [n - 1]
    while cuts[-1] > 0:
        cuts.append(int(previous[cuts[-1]]))
    return cuts[::-1]


def fit_parabola(t: Sequence[float], x: Sequence[float], y: Sequence[float],
                 ) -> tuple[np.ndarray, np.ndarray, float]:
    """Least-squares parabolas x(t), y(t) (``np.polyval`` coefficients, ``t`` relative to
    ``t[0]``; a straight line with fewer than 4 points) and the RMS distance of the points."""
    t = np.asarray(t, dtype=float) - t[0]
    degree = 2 if len(t) >= 4 else 1 if len(t) >= 2 else 0
    cx = np.polyfit(t, x, degree)
    cy = np.polyfit(t, y, degree)
    residual = (np.asarray(x) - np.polyval(cx, t)) ** 2 + (np.asarray(y) - np.polyval(cy, t)) ** 2
    return cx, cy, float(np.sqrt(np.mean(residual)))


def fit_rms(t: Sequence[float], x: Sequence[float], y: Sequence[float]) -> float:
    """RMS distance of points from their least-squares parabola in time."""
    return fit_parabola(t, x, y)[2] if len(t) >= 2 else 0.0


def nearest_person(x: float, y: float, boxes: np.ndarray, ids: Sequence[int],
                   ) -> tuple[int | None, float, float]:
    """The person box nearest to ``(x, y)``: ``(id, distance to the box in px - 0 inside it,
    box height)``; ``(None, inf, 0)`` without boxes."""
    boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
    if len(boxes) == 0:
        return None, float("inf"), 0.0
    dx = np.maximum(np.maximum(boxes[:, 0] - x, 0), x - boxes[:, 2])
    dy = np.maximum(np.maximum(boxes[:, 1] - y, 0), y - boxes[:, 3])
    distance = np.hypot(dx, dy)
    k = int(np.argmin(distance))
    return int(ids[k]), float(distance[k]), float(boxes[k, 3] - boxes[k, 1])


def _end_kind(frame: int, at_start: bool, processed: Sequence[int], shot_bounds: tuple[int, int],
              max_gap: int) -> str:
    """Why a run starts or ends where it does: close to the start/end of its shot it is the
    video's start/end or a cut, otherwise the ball appeared or was lost."""
    if at_start:
        if frame - shot_bounds[0] <= max_gap:
            return VIDEO_START if shot_bounds[0] == processed[0] else CUT
        return APPEARS
    if shot_bounds[1] - frame <= max_gap:
        return VIDEO_END if shot_bounds[1] == processed[-1] else CUT
    return LOST


def build_flights(runs: Sequence[Sequence[BallPoint]], *, shot_of: Mapping[int, int],
                  frames: Sequence[int], penalty: float, min_points: int, max_gap: int,
                  to_image: Callable[[int, float, float], tuple[float, float]] | None = None,
                  ) -> list[Flight]:
    """Cut every run into flights and label their ends (a contact, or why the path stops).

    Frames inside a flight where the ball was not detected are filled from the flight's own
    parabola (``detected=False``), mapped into each frame with ``to_image(frame, rx, ry)``
    (without it, the reference position is used)."""
    processed = sorted(frames)
    bounds: dict[int, list[int]] = {}
    for f in processed:
        bounds.setdefault(shot_of[f], [f, f])[1] = f
    flights: list[Flight] = []
    for run in runs:
        detected = [p for p in run if p.detected]
        if len(detected) < 2:
            continue
        shot = shot_of[run[0].frame]
        t = [p.frame for p in detected]
        cuts = segment_flights(t, [p.rx for p in detected], [p.ry for p in detected],
                               penalty=penalty, min_points=min_points)
        for k in range(len(cuts) - 1):
            used = detected[cuts[k]:cuts[k + 1] + 1]
            first, last = used[0], used[-1]
            start_kind = (CONTACT if k > 0 else
                          _end_kind(first.frame, True, processed, bounds[shot], max_gap))
            end_kind = (CONTACT if k < len(cuts) - 2 else
                        _end_kind(last.frame, False, processed, bounds[shot], max_gap))
            cx, cy, rms = fit_parabola([p.frame for p in used], [p.rx for p in used],
                                       [p.ry for p in used])
            have = {p.frame: p for p in run if first.frame <= p.frame <= last.frame}
            points = []
            for f in processed:
                if f < first.frame or f > last.frame:
                    continue
                if f in have:
                    points.append(have[f])
                    continue
                rx = float(np.polyval(cx, f - first.frame))
                ry = float(np.polyval(cy, f - first.frame))
                x, y = to_image(f, rx, ry) if to_image is not None else (rx, ry)
                points.append(BallPoint(f, x, y, rx, ry, False))
            flights.append(Flight(
                number=len(flights) + 1, shot=shot,
                start=FlightEnd(first.frame, start_kind, first.x, first.y),
                end=FlightEnd(last.frame, end_kind, last.x, last.y),
                points=points, rms_px=rms,
            ))
    return flights


def attach_players(flights: Sequence[Flight], people: Mapping[int, tuple[np.ndarray, list[int]]],
                   reach: float) -> None:
    """Set the nearest person at every contact: within ``reach`` x the person's box height of
    the box, else no player (the ball hit the floor, the net, or someone not detected)."""
    for flight in flights:
        for end in (flight.start, flight.end):
            if end.kind != CONTACT:
                continue
            boxes, ids = people.get(end.frame, (np.empty((0, 4)), []))
            player, distance, height = nearest_person(end.x, end.y, boxes, ids)
            if player is not None and distance <= reach * height:
                end.player, end.distance_px = player, round(distance, 1)


def merge_unclaimed(flights: Sequence[Flight]) -> list[Flight]:
    """Join the two flights on either side of a contact that has no player near it, and
    renumber.

    A ball in the air changes course only when something touches it; a cut with nobody in
    reach is more often the parabola fit giving up on a long flight seen in perspective (or
    while the camera zooms) than a real contact. The cost: a touch by a player who was not
    detected, or the ball hitting the net, is merged too.
    """
    merged: list[Flight] = []
    for flight in flights:
        last = merged[-1] if merged else None
        if (last is not None and last.end.kind == CONTACT and last.end.player is None
                and last.end.frame == flight.start.frame and last.shot == flight.shot):
            points = last.points + [p for p in flight.points if p.frame > last.end.frame]
            detected = [p for p in points if p.detected]
            last.points = points
            last.end = flight.end
            last.rms_px = fit_rms([p.frame for p in detected], [p.rx for p in detected],
                                  [p.ry for p in detected])
            continue
        merged.append(flight)
    for number, flight in enumerate(merged, start=1):
        flight.number = number
    return merged


# -- 8: physics, only with a time scale ----------------------------------------------------

def real_seconds(video_seconds: float, time_scale: float | None) -> float | None:
    """Real time from video time: ``time_scale`` real seconds per video second (0.25 for
    4x slow motion, 1.0 for real time, None = unknown)."""
    return None if time_scale is None else video_seconds * time_scale


def apex_height_m(flight_seconds: float) -> float:
    """Height of the apex above the start/end height for a ball in free flight that starts
    and ends at the same height: up for T/2 and down for T/2, so h = g (T/2)^2 / 2 = g T^2/8.
    Air drag is ignored (it lowers the real apex a little for a given time)."""
    return G * flight_seconds ** 2 / 8.0
