"""Team assignment by kit colour, without training. Pure numpy/OpenCV: no model, unit-tested.

The chain, one tracked player at a time:

1. :func:`kit_pixels` - the pixels inside the player's instance mask, restricted to a band of
   the box below the head (the shirt). Shorts, socks, legs and the grass between them stay out.
2. :func:`colour_feature` - those pixels in CIE Lab (perceptual: distances roughly match how
   different two colours look), grass-green pixels dropped, then the per-channel median of the
   more saturated half of the pixels. The median ignores the shirt number, a bit of arm or a
   patch of shadow; keeping the saturated half stops haze, shadow and mixed edge pixels from
   washing a red shirt out towards grey (a white kit stays white: all its pixels are grey).
   Lightness is down-weighted so that the same shirt in sun and in shade stays close.
3. :func:`fit_teams` - k-means with two clusters (numpy, k-means++ seeding, fixed seed) on the
   features of the first seconds of the video; a cluster too small to be a team (a referee in a
   loud colour) is set aside, then far-out samples are trimmed and the fit is refined, so a
   referee or a goalkeeper does not drag a kit centre. Clusters are ordered by lightness, so
   "team A" is always the lighter kit, whatever order k-means found them in.
4. :meth:`TeamModel.assign` - nearest kit centre, or ``OTHER`` when the feature is far from both
   (referee, goalkeepers, coaches, spectators).
5. :class:`TeamVoter` - every track keeps the majority of its per-frame assignments, so a player
   who is mislabelled on a few frames (overlap, motion blur) does not flip teams.

:class:`TeamAssigner` runs steps 3-5 over a video: a provisional fit while it warms up, one
final fit at the end of the warm-up, then fixed kit centres for the rest of the video.
"""

from __future__ import annotations

import math
from collections import Counter, deque
from collections.abc import Sequence
from dataclasses import dataclass, field

import cv2
import numpy as np

TEAM_A, TEAM_B, OTHER, UNKNOWN = 0, 1, 2, 3
"""Team codes. They double as palette indices when drawing (``color_index``)."""
TEAM_NAMES = {TEAM_A: "A", TEAM_B: "B", OTHER: "other", UNKNOWN: "?"}


# -- colour feature -------------------------------------------------------------------------


def kit_pixels(frame: np.ndarray, mask: np.ndarray | None, box: Sequence[float],
               band: tuple[float, float] = (0.15, 0.5)) -> np.ndarray:
    """BGR pixels of the shirt: inside ``mask`` and within ``band`` of the box height.

    ``band`` is measured from the top of the box: ``(0.15, 0.5)`` skips the head and stops at
    the waist of a standing player. Without a mask, the central half of the band is used.
    Returns an ``(N, 3)`` uint8 array (possibly empty).
    """
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = (float(v) for v in box)
    box_h = max(1.0, y2 - y1)
    top = int(np.clip(math.floor(y1 + band[0] * box_h), 0, height))
    bottom = int(np.clip(math.ceil(y1 + band[1] * box_h), 0, height))
    left = int(np.clip(math.floor(x1), 0, width))
    right = int(np.clip(math.ceil(x2), 0, width))
    if bottom <= top or right <= left:
        return np.empty((0, 3), dtype=np.uint8)
    region = frame[top:bottom, left:right]
    if mask is None:
        quarter = (right - left) // 4
        return region[:, quarter:max(quarter + 1, right - left - quarter)].reshape(-1, 3)
    return region[mask[top:bottom, left:right].astype(bool)]


def to_lab(pixels_bgr: np.ndarray) -> np.ndarray:
    """``(N, 3)`` BGR uint8 -> ``(N, 3)`` float Lab (L in 0-100, a and b roughly -128..127)."""
    pixels = np.asarray(pixels_bgr, dtype=np.float32).reshape(-1, 1, 3) / 255.0
    if len(pixels) == 0:
        return np.empty((0, 3), dtype=np.float32)
    return cv2.cvtColor(pixels, cv2.COLOR_BGR2LAB).reshape(-1, 3)


def lab_to_bgr(lab: Sequence[float]) -> tuple[int, int, int]:
    """One Lab colour -> a BGR uint8 tuple (clipped to the displayable range)."""
    pixel = np.asarray(lab, dtype=np.float32).reshape(1, 1, 3)
    bgr = np.clip(cv2.cvtColor(pixel, cv2.COLOR_LAB2BGR).reshape(3) * 255.0, 0, 255)
    return tuple(int(round(float(v))) for v in bgr)  # type: ignore[return-value]


GRASS_HUES = (112.0, 175.0)
"""Lab hue angles (degrees) of pitch grass, sunlit or shaded. Yellow is ~100, cyan ~200."""


def is_grass(lab: np.ndarray, min_chroma: float = 10.0) -> np.ndarray:
    """Pixels that are clearly green (pitch grass, also in shade); yellow kits are kept."""
    a, b = lab[:, 1], lab[:, 2]
    hue = np.degrees(np.arctan2(b, a)) % 360
    return (np.hypot(a, b) > min_chroma) & (hue >= GRASS_HUES[0]) & (hue <= GRASS_HUES[1])


def colour_feature(pixels_bgr: np.ndarray, *, drop_green: bool = True,
                   lightness_weight: float = 0.5, min_pixels: int = 12) -> np.ndarray | None:
    """Kit colour of one player on one frame: ``[w * L, a, b]``, or ``None``.

    The per-channel median of the more saturated half of the usable pixels (chroma at or above
    the median chroma). ``None`` when fewer than ``min_pixels`` usable pixels remain (a tiny or
    hidden player): such a frame casts no vote. ``drop_green`` removes grass seen through the
    mask edges; turn it off when a team plays in green.
    """
    lab = to_lab(pixels_bgr)
    if drop_green and len(lab):
        lab = lab[~is_grass(lab)]
    if len(lab) < min_pixels:
        return None
    chroma = np.hypot(lab[:, 1], lab[:, 2])
    median = np.median(lab[chroma >= np.median(chroma)], axis=0)
    return np.array([median[0] * lightness_weight, median[1], median[2]], dtype=float)


def feature_to_lab(feature: Sequence[float], lightness_weight: float = 0.5) -> np.ndarray:
    """Undo the lightness weighting of :func:`colour_feature`."""
    feature = np.asarray(feature, dtype=float)
    return np.array([feature[0] / lightness_weight, feature[1], feature[2]])


def colour_name(lab: Sequence[float]) -> str:
    """A plain colour word for a Lab colour (white, black, grey, red, blue ...)."""
    lightness, a, b = (float(v) for v in lab)
    chroma = math.hypot(a, b)
    if chroma < 12:
        return "white" if lightness > 75 else "black" if lightness < 30 else "grey"
    hue = math.degrees(math.atan2(b, a)) % 360
    for limit, name in ((15, "pink" if lightness > 65 else "red"), (50, "red"),
                        (75, "orange"), (115, "yellow"), (170, "green"), (225, "cyan"),
                        (315, "blue"), (345, "purple"), (360, "pink" if lightness > 65 else "red")):
        if hue < limit:
            return name
    return "red"  # unreachable


FALLBACK_COLOURS: tuple[tuple[int, int, int], ...] = (
    (0, 110, 255),   # orange
    (230, 100, 20),  # blue
    (200, 40, 220),  # magenta
    (150, 150, 0),   # teal
    (40, 40, 220),   # red
)
"""Vivid BGR colours for a team whose kit has no hue (white, grey, black)."""


def _hue(lab: Sequence[float]) -> float:
    return math.degrees(math.atan2(float(lab[2]), float(lab[1]))) % 360


def _hue_gap(first: float, second: float) -> float:
    gap = abs(first - second) % 360
    return min(gap, 360 - gap)


def display_colour(lab: Sequence[float], *, lightness: float = 50.0, min_chroma: float = 55.0
                   ) -> tuple[int, int, int]:
    """A vivid BGR version of a kit colour, dark enough for white label text."""
    _, a, b = (float(v) for v in lab)
    chroma = math.hypot(a, b)
    scale = max(1.0, min_chroma / chroma) if chroma > 0 else 0.0
    return lab_to_bgr((lightness, a * scale, b * scale))


def team_display_colours(kits: Sequence[Sequence[float]], *, min_chroma: float = 12.0,
                         min_hue_gap: float = 50.0, avoid: Sequence[float] = ()
                         ) -> list[tuple[int, int, int]]:
    """Drawing colours for the teams (BGR), one per Lab kit colour.

    A kit with a clear hue is drawn in a vivid version of that hue, so red players get red
    masks. A white, grey or black kit (or a second kit whose hue is too close to the first)
    gets the fallback colour whose hue is farthest from the colours already used and from
    ``avoid`` (hues in degrees, e.g. the colour of "other"): masks must tell teams apart.
    """
    colours: list[tuple[int, int, int] | None] = []
    used: list[float] = list(avoid)
    for kit in kits:
        chroma = math.hypot(float(kit[1]), float(kit[2]))
        hue = _hue(kit)
        if chroma >= min_chroma and all(_hue_gap(hue, other) >= min_hue_gap for other in used):
            colours.append(display_colour(kit))
            used.append(hue)
        else:
            colours.append(None)
    for index, colour in enumerate(colours):
        if colour is None:
            def distance(candidate: tuple[int, int, int]) -> float:
                hue = _hue(to_lab(np.array([candidate], dtype=np.uint8))[0])
                return min((_hue_gap(hue, other) for other in used), default=180.0)

            best = max(FALLBACK_COLOURS, key=distance)
            colours[index] = best
            used.append(_hue(to_lab(np.array([best], dtype=np.uint8))[0]))
    return [colour for colour in colours if colour is not None]


def bgr_to_hex(bgr: Sequence[int]) -> str:
    blue, green, red = (int(v) for v in bgr)
    return f"#{red:02x}{green:02x}{blue:02x}"


# -- clustering -----------------------------------------------------------------------------


def _assign(points: np.ndarray, centres: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    distances = np.linalg.norm(points[:, None, :] - centres[None, :, :], axis=2)
    labels = np.argmin(distances, axis=1)
    return labels, distances[np.arange(len(points)), labels]


def _lloyd(points: np.ndarray, centres: np.ndarray, iterations: int) -> np.ndarray:
    centres = centres.copy()
    for _ in range(iterations):
        labels, _ = _assign(points, centres)
        updated = centres.copy()
        for cluster in range(len(centres)):
            members = points[labels == cluster]
            if len(members):
                updated[cluster] = members.mean(axis=0)
        if np.allclose(updated, centres):
            break
        centres = updated
    return centres


def kmeans(points: np.ndarray, k: int = 2, *, iterations: int = 100, attempts: int = 8,
           seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Plain k-means with k-means++ seeding; the best of ``attempts`` runs (lowest inertia).

    Deterministic for a given ``seed``. Returns ``(centres (k, D), labels (N,))``.
    """
    points = np.asarray(points, dtype=float)
    if len(points) < k:
        raise ValueError(f"k-means needs at least {k} points, got {len(points)}")
    rng = np.random.default_rng(seed)
    best: tuple[float, np.ndarray] | None = None
    for _ in range(attempts):
        centres = [points[rng.integers(len(points))]]
        for _ in range(1, k):
            _, nearest = _assign(points, np.array(centres))
            weights = nearest ** 2
            if weights.sum() <= 0:  # all points identical to the chosen centres
                centres.append(points[rng.integers(len(points))])
            else:
                centres.append(points[rng.choice(len(points), p=weights / weights.sum())])
        fitted = _lloyd(points, np.array(centres), iterations)
        _, distances = _assign(points, fitted)
        inertia = float((distances ** 2).sum())
        if best is None or inertia < best[0]:
            best = (inertia, fitted)
    assert best is not None
    labels, _ = _assign(points, best[1])
    return best[1], labels


def order_centres(centres: np.ndarray) -> np.ndarray:
    """Index order that makes team naming independent of k-means: lightest kit first
    (then by a, then by b), so the same video always gives the same "A" and "B"."""
    centres = np.round(np.asarray(centres, dtype=float), 6)
    return np.lexsort((centres[:, 2], centres[:, 1], -centres[:, 0]))


@dataclass(frozen=True)
class TeamModel:
    """Two kit centres in feature space and how far from them a player may be."""

    centres: np.ndarray
    """``(2, 3)`` features of team A (lighter kit) and team B."""
    radii: np.ndarray
    """``(2,)`` typical spread of each team (median distance of its members to the centre)."""
    outlier_factor: float = 3.5
    min_radius: float = 5.0

    def distances(self, features: np.ndarray) -> np.ndarray:
        features = np.asarray(features, dtype=float).reshape(-1, self.centres.shape[1])
        return np.linalg.norm(features[:, None, :] - self.centres[None, :, :], axis=2)

    def thresholds(self) -> np.ndarray:
        """Distance beyond which a feature is ``OTHER``, per team."""
        return self.outlier_factor * np.maximum(self.radii, self.min_radius)

    def outlier_distances(self, features: np.ndarray) -> np.ndarray:
        """``(N, 2)`` distance to each centre, not counting the part that lies *beyond* the
        centre on the far side from the other kit.

        A red shirt in full sun is redder than the red kit centre (learned mostly on smaller,
        hazier players): it is even less like the blue team, so moving further that way must
        not make it "other". A referee in white sits between or beside the two kits, and his
        whole distance counts.
        """
        features = np.asarray(features, dtype=float).reshape(-1, self.centres.shape[1])
        axis = self.centres[1] - self.centres[0]
        length = float(np.linalg.norm(axis))
        result = np.empty((len(features), 2))
        for team, outward in ((0, -1.0), (1, 1.0)):
            offset = features - self.centres[team]
            if length == 0:
                result[:, team] = np.linalg.norm(offset, axis=1)
                continue
            unit = axis / length
            along = offset @ unit
            perpendicular = offset - along[:, None] * unit
            along_counted = np.where(along * outward > 0, 0.0, along)
            result[:, team] = np.hypot(np.linalg.norm(perpendicular, axis=1), along_counted)
        return result

    def assign(self, features: np.ndarray) -> np.ndarray:
        """``TEAM_A`` / ``TEAM_B`` for the nearest centre, ``OTHER`` when too far from both
        (by :meth:`outlier_distances`)."""
        distances = self.distances(features)
        if len(distances) == 0:
            return np.empty(0, dtype=int)
        nearest = np.argmin(distances, axis=1)
        rows = np.arange(len(nearest))
        far = self.outlier_distances(features)[rows, nearest] > self.thresholds()[nearest]
        return np.where(far, OTHER, nearest).astype(int)


def fit_teams(features: np.ndarray, *, outlier_factor: float = 3.5, min_radius: float = 5.0,
              min_share: float = 0.2, trim_factor: float = 2.0, trim_rounds: int = 2,
              radius_percentile: float = 50.0, seed: int = 0) -> TeamModel:
    """Learn the two kit colours from a set of per-frame features (rows).

    1. k-means with two clusters. A referee in a loud colour is often farther from both teams
       than the teams are from each other, so k-means would split "referee" from "everyone
       else". A cluster holding less than ``min_share`` of the samples is therefore not a team:
       its samples are set aside and k-means runs again (up to three times).
    2. ``trim_rounds`` times: drop samples further than ``trim_factor`` x the median member
       distance of their cluster (goalkeepers, badly segmented frames) and refit from the
       current centres.

    The spread of each team is the ``radius_percentile`` percentile of its members' distances
    to the centre - the median by default, which a few referee samples cannot inflate.
    """
    points = np.asarray(features, dtype=float)
    kept = points
    centres, labels = kmeans(kept, 2, seed=seed)
    for _ in range(3):
        shares = np.bincount(labels, minlength=2) / len(labels)
        small = int(np.argmin(shares))
        if shares[small] >= min_share or len(kept) - np.sum(labels == small) < 2:
            break
        remaining = kept[labels != small]
        if len(np.unique(np.round(remaining, 6), axis=0)) < 2:
            break
        kept = remaining
        centres, labels = kmeans(kept, 2, seed=seed)
    for _ in range(trim_rounds):
        labels, distances = _assign(kept, centres)
        limit = np.array([np.median(distances[labels == c]) if np.any(labels == c) else 0.0
                          for c in range(2)])
        keep = distances <= trim_factor * np.maximum(limit, min_radius / 2)[labels]
        # Never trim a cluster away entirely.
        if keep.sum() < 2 or len(set(labels[keep].tolist())) < 2:
            break
        kept = kept[keep]
        centres = _lloyd(kept, centres, 100)
    labels, distances = _assign(kept, centres)
    radii = np.array([np.percentile(distances[labels == c], radius_percentile)
                      if np.any(labels == c) else 0.0 for c in range(2)])
    order = order_centres(centres)
    return TeamModel(centres=centres[order], radii=radii[order], outlier_factor=outlier_factor,
                     min_radius=min_radius)


# -- per-track vote -------------------------------------------------------------------------


@dataclass
class TeamVoter:
    """Each track's team is the majority of its per-frame votes (``TEAM_A``, ``TEAM_B``,
    ``OTHER``). A tie keeps the team shown before, so a track never flips on a tie.

    With ``window > 0`` an identity switch is recognised: when at least ``switch_share`` of
    the track's last ``window`` votes agree on another team than its majority - the tracker
    has moved the id onto another person, typically in a ruck or a crowd - the old votes are
    dropped and the track restarts from that window. A few wrong frames never do this.
    """

    votes: dict[int, Counter] = field(default_factory=dict)
    shown: dict[int, int] = field(default_factory=dict)
    changed: set[int] = field(default_factory=set)
    """Tracks whose majority team changed at least once while :attr:`recording`."""
    recording: bool = False
    window: int = 0
    switch_share: float = 0.8
    recent: dict[int, deque] = field(default_factory=dict)
    switches: dict[int, list[tuple[int, int]]] = field(default_factory=dict)
    """Per track, ``(frame the new person starts, team before)`` for every identity switch."""

    def add(self, track_id: int, label: int, at: int = -1) -> None:
        """One vote; ``at`` (the frame index) dates identity switches."""
        track_id, label = int(track_id), int(label)
        counts = self.votes.setdefault(track_id, Counter())
        counts[label] += 1
        if self.window <= 0:
            return
        recent = self.recent.setdefault(track_id, deque(maxlen=self.window))
        recent.append((label, int(at)))
        if len(recent) == self.window:
            leader, count = Counter(lab for lab, _ in recent).most_common(1)[0]
            before = self.team(track_id)
            if count >= self.switch_share * self.window and leader != before:
                start = next(at for lab, at in recent if lab == leader)  # first vote for it
                self.switches.setdefault(track_id, []).append((start, before))
                self.votes[track_id] = Counter(lab for lab, _ in recent)

    def team_at(self, track_id: int, at: int) -> int:
        """The team of the person the track followed at frame ``at`` (its final team unless
        an identity switch happened after ``at``)."""
        for switch_at, before in self.switches.get(int(track_id), ()):
            if at < switch_at:
                return before
        return self.team(track_id)

    def team(self, track_id: int) -> int:
        """The track's majority team, ``UNKNOWN`` before its first vote."""
        counts = self.votes.get(int(track_id))
        if not counts:
            return UNKNOWN
        top = max(counts.values())
        leaders = [label for label, count in counts.items() if count == top]
        previous = self.shown.get(int(track_id))
        if previous in leaders:
            return previous
        return min(leaders)

    def show(self, track_id: int) -> int:
        """:meth:`team`, remembered; records a change of the shown team."""
        team = self.team(track_id)
        previous = self.shown.get(int(track_id))
        if self.recording and previous is not None and team != previous and team != UNKNOWN \
                and previous != UNKNOWN:
            self.changed.add(int(track_id))
        if team != UNKNOWN:
            self.shown[int(track_id)] = team
        return team

    def reset(self) -> None:
        self.votes.clear()
        self.shown.clear()
        self.changed.clear()
        self.recent.clear()
        self.switches.clear()


class TeamAssigner:
    """Team per tracked player over a video: warm-up, fit, then fixed kit centres.

    During the first ``fit_frames`` frames every feature is kept; the kit colours are refitted
    once per ``refit_every`` frames of the video clock (provisional, so the video is coloured
    from the start) and all kept features re-vote. At the end of the warm-up - or later, once
    ``min_samples`` features from ``min_tracks`` tracks exist - the model is fitted one last
    time and frozen. With fewer people than that, it is frozen anyway after ``max_fit_frames``
    (default three times ``fit_frames``) once a model exists, so the kept sample and the cost
    of refitting do not grow for ever. From then on each new feature is assigned and added to
    its track's vote. Frames are indices of the video clock (a live source skips some).
    """

    def __init__(self, fit_frames: int, *, min_samples: int = 40, min_tracks: int = 4,
                 refit_every: int = 5, outlier_factor: float = 3.5, min_radius: float = 5.0,
                 min_share: float = 0.2, switch_window: int = 0, seed: int = 0,
                 max_fit_frames: int | None = None) -> None:
        self.fit_frames = max(1, int(fit_frames))
        self.max_fit_frames = max(self.fit_frames, int(max_fit_frames)
                                  if max_fit_frames is not None else 3 * self.fit_frames)
        self.min_samples = min_samples
        self.min_tracks = min_tracks
        self.refit_every = max(1, refit_every)
        self.outlier_factor = outlier_factor
        self.min_radius = min_radius
        self.min_share = min_share
        self.seed = seed
        self.model: TeamModel | None = None
        self.frozen = False
        self.frozen_at: int | None = None
        self.voter = TeamVoter(window=switch_window)
        self._samples: list[tuple[int, int, np.ndarray]] = []  # frame, track, feature
        self._refit_period: int | None = None  # frame_index // refit_every of the last refit

    @property
    def samples(self) -> int:
        return len(self._samples)

    def observe(self, frame_index: int, track_ids: Sequence[int],
                features: Sequence[np.ndarray | None]) -> list[int]:
        """Add one frame of per-track features; return the team of every track (in order)."""
        if len(track_ids) != len(features):
            raise ValueError("one feature (or None) per track id is needed")
        valid = [(int(t), f) for t, f in zip(track_ids, features, strict=True) if f is not None]
        if self.frozen:
            assert self.model is not None
            if valid:
                labels = self.model.assign(np.array([f for _, f in valid]))
                for (track_id, _), label in zip(valid, labels, strict=True):
                    self.voter.add(track_id, int(label), frame_index)
        else:
            self._samples.extend((frame_index, t, f) for t, f in valid)
            enough = (len(self._samples) >= self.min_samples
                      and len({t for _, t, _ in self._samples}) >= self.min_tracks)
            timed_out = self.model is not None and frame_index + 1 >= self.max_fit_frames
            if (enough and frame_index + 1 >= self.fit_frames) or timed_out:
                self._refit()
                self.frozen, self.frozen_at = True, frame_index
                self.voter.recording = True
            elif self.model is None or frame_index // self.refit_every != self._refit_period:
                # Once per refit period, by index (a skipped frame must not skip the refit).
                self._refit_period = frame_index // self.refit_every
                self._refit()  # re-votes every kept feature, this frame's included
            elif valid:  # between refits: vote with the provisional model
                labels = self.model.assign(np.array([f for _, f in valid]))
                for (track_id, _), label in zip(valid, labels, strict=True):
                    self.voter.add(track_id, int(label), frame_index)
        return [self.voter.show(t) for t in track_ids]

    def _refit(self) -> None:
        points = np.array([f for _, _, f in self._samples])
        if len(np.unique(np.round(points, 3), axis=0)) < 2:
            return
        self.model = fit_teams(points, outlier_factor=self.outlier_factor,
                               min_radius=self.min_radius, min_share=self.min_share,
                               seed=self.seed)
        labels = self.model.assign(points)
        shown = dict(self.voter.shown)
        self.voter.reset()
        self.voter.shown.update(shown)  # keeps tie-breaking stable across refits
        for (frame_index, track_id, _), label in zip(self._samples, labels, strict=True):
            self.voter.add(track_id, int(label), frame_index)

    def teams(self) -> dict[int, int]:
        """Final team of every track that ever voted."""
        return {track_id: self.voter.team(track_id) for track_id in self.voter.votes}

    def team_at(self, track_id: int, frame_index: int) -> int:
        """Team of the person a track followed at ``frame_index`` (see
        :meth:`TeamVoter.team_at`); ``UNKNOWN`` for a track that never voted."""
        if int(track_id) not in self.voter.votes:
            return UNKNOWN
        return self.voter.team_at(track_id, frame_index)

    @property
    def changed_tracks(self) -> int:
        """Tracks whose majority team changed after the kit colours were fixed."""
        return len(self.voter.changed)


# -- where each team played -----------------------------------------------------------------


class PositionMap:
    """Per-team occupancy of the frame: feet positions accumulated on a coarse grid."""

    def __init__(self, width: int, height: int, teams: int = 2, downscale: int = 4) -> None:
        self.width, self.height, self.downscale = width, height, max(1, downscale)
        self.grid = np.zeros((teams, -(-height // self.downscale), -(-width // self.downscale)),
                             dtype=np.float64)

    def add(self, points: np.ndarray, teams: Sequence[int], weight: float = 1.0) -> None:
        """Add one frame: ``points`` ``(N, 2)`` in pixels, ``teams`` one code per point."""
        for (x, y), team in zip(np.asarray(points, dtype=float).reshape(-1, 2), teams,
                                strict=True):
            if 0 <= team < len(self.grid) and 0 <= x < self.width and 0 <= y < self.height:
                self.grid[team, int(y) // self.downscale, int(x) // self.downscale] += weight

    def density(self, team: int, sigma: float) -> np.ndarray:
        """Smoothed map of ``team`` at frame resolution, scaled to [0, 1]."""
        grid = self.grid[team].astype(np.float32)
        if sigma > 0:
            grid = cv2.GaussianBlur(grid, (0, 0), sigmaX=max(0.5, sigma / self.downscale))
        heat = cv2.resize(grid, (self.width, self.height), interpolation=cv2.INTER_LINEAR)
        peak = float(heat.max())
        return heat / peak if peak > 0 else heat


def tint(image: np.ndarray, density: np.ndarray, colour: Sequence[int], *,
         max_opacity: float = 0.85, gamma: float = 0.6, min_level: float = 0.04) -> np.ndarray:
    """Blend ``colour`` over ``image`` in place, opacity rising with ``density`` (0-1)."""
    level = np.power(np.clip(density, 0, 1), gamma)
    alpha = (np.where(level >= min_level, level, 0) * max_opacity)[..., None]
    paint = np.empty_like(image, dtype=np.float32)
    paint[:] = np.asarray(colour, dtype=np.float32)
    image[:] = np.clip(image * (1 - alpha) + paint * alpha, 0, 255).astype(np.uint8)
    return image
