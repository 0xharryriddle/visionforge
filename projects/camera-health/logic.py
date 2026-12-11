"""Model-free camera health: is the picture still usable?

Every other project in this repository assumes the camera is fine. This module watches the
camera itself, frame by frame, with classical image measures (OpenCV and numpy only):

* **frozen** - the stream repeats one picture: consecutive frames are identical (to well under
  one grey level on average) for ``frozen_seconds``. One repeated frame is not a freeze (the
  vehicle-counting sample repeats every sixth frame: 25 fps footage stored at 30 fps). On a
  live source, a jump of the frame index of ``frozen_seconds`` or more (the stream delivered
  nothing new meanwhile) is frozen too, from the previous frame to the next one.
* **scene cut** - the picture is suddenly another place: two consecutive frames differ by more
  than any brightness change can explain (:func:`mapping_residual`), over most of the picture,
  the new picture still has texture (a sudden flat cover is *blocked*), and the two cannot be
  registered onto each other (a knocked camera is *moved*).
* **blocked** - part of the view went flat: the share of textured grid cells whose contrast
  collapsed (to under ``collapse_ratio`` of the cell's baseline) *rose suddenly* by
  ``blocked_on`` of the textured cells. A slow rise (a parked truck driving away and revealing
  sky) moves the reference share along instead.
* **too dark / washed out** - the brightness of the cells that kept their texture, against
  their baseline, or the mean brightness against fixed limits.
* **blurred** - the median, over the cells that kept their texture, of a contrast-free
  sharpness (fine-scale Laplacian energy over coarse-scale gradient energy) against its
  baseline. Traffic moves a few cells, not the median.
* **moved** - the view shifted or rotated against a reference image (the median of the first
  seconds, so moving traffic is gone), estimated from corners tracked with pyramidal
  Lucas-Kanade and a RANSAC similarity fit (a consensus of static structure, not frame
  differences). A view that cannot be registered at all, while the picture still looks
  normal and differs from the reference, also counts as moved. Once the camera has been
  steady at a new position for ``settle_seconds``, that view is accepted as the new reference
  and the event ends ("new view").

The baselines are learned over the first ``learn_seconds`` and then follow slow changes
(clouds, dusk) with time constants of tens of seconds, but only while nothing is wrong, so a
fault is never learned as normal. Each kind has a debounced state with hysteresis
(:class:`Debouncer`): it must hold for ``hold_seconds`` to raise an alarm, and be clear for
``release_seconds`` to end it; events are dated from when the condition began.

Time is video time (frame index / fps), as everywhere in the repository.

The second half of the module is the **fault injector** (:class:`FaultInjector`), which
degrades frames before the detector sees them (simulated faults with exact ground truth), and
:func:`match_faults`, which compares the detected events with the scripted faults.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

import cv2
import numpy as np

KINDS = ("frozen", "cut", "blocked", "dark", "bright", "blur", "moved")
"""Detected kinds, in the order they take precedence on screen."""

LABELS = {"frozen": "frozen", "cut": "scene cut", "blocked": "blocked", "dark": "too dark",
          "bright": "washed out", "blur": "blurred", "moved": "moved"}

WORST = {"frozen": "max", "cut": "max", "blocked": "max", "dark": "min", "bright": "max",
         "blur": "min", "moved": "max"}
"""Whether the worst value of an event is its largest or its smallest measure."""

UNITS = {"frozen": "s without a new frame", "cut": "picture change (0-1)",
         "blocked": "share of textured cells gone flat", "dark": "mean grey level (0-255)",
         "bright": "mean grey level (0-255)", "blur": "sharpness x baseline",
         "moved": "px displacement (-1: view lost)"}

LOST = -1.0
"""``shift_px`` value of a view that could not be registered at all."""


@dataclass(frozen=True)
class Thresholds:
    """Every setting of :class:`CameraHealth`; ``config.yaml`` documents each."""

    long_side: int = 640
    cell_px: int = 40
    learn_seconds: float = 2.0
    hold_seconds: float = 0.5
    release_seconds: float = 1.0
    adapt_brightness_s: float = 30.0
    adapt_texture_s: float = 10.0
    adapt_sharpness_s: float = 60.0
    # blocked
    min_texture: float = 0.03
    collapse_ratio: float = 0.35
    blocked_on: float = 0.2
    blocked_off: float = 0.12
    blocked_onset_s: float = 2.0
    # blurred
    blur_on: float = 0.55
    blur_off: float = 0.7
    # exposure
    dark_on: float = 0.5
    dark_off: float = 0.6
    dark_level: float = 25.0
    bright_on: float = 1.6
    bright_off: float = 1.4
    bright_level: float = 220.0
    clipped_on: float = 0.1
    clipped_off: float = 0.05
    # frozen
    still_level: float = 0.02
    frozen_seconds: float = 1.0
    # scene cut
    cut_residual: float = 0.035
    cut_follow: float = 0.3
    cut_unchanged: float = 0.35
    cut_texture: float = 0.4
    # moved
    moved_on_px: float = 10.0
    moved_off_px: float = 6.0
    lost_change: float = 0.03
    min_points: int = 12
    settle_seconds: float = 5.0
    steady_px: float = 4.0


# --------------------------------------------------------------------------- events


@dataclass
class Event:
    kind: str
    start_s: float
    """When the condition began (the event is dated back to it)."""
    raised_s: float
    """When the alarm went on: ``start_s`` plus the hold time (or ``frozen_seconds``)."""
    end_s: float | None = None
    worst: float | None = None
    note: str = ""
    open: bool = False
    """Still going when the video ended."""

    @property
    def duration_s(self) -> float:
        return 0.0 if self.end_s is None else max(0.0, self.end_s - self.start_s)

    def row(self) -> dict:
        return {"kind": self.kind, "label": LABELS[self.kind], "start_s": round(self.start_s, 3),
                "raised_s": round(self.raised_s, 3),
                "end_s": None if self.end_s is None else round(self.end_s, 3),
                "duration_s": round(self.duration_s, 3),
                "worst": None if self.worst is None else round(float(self.worst), 3),
                "unit": UNITS[self.kind], "note": self.note, "open": self.open}


def _worse(kind: str, a: float | None, b: float | None) -> float | None:
    if a is None:
        return b
    if b is None:
        return a
    return max(a, b) if WORST[kind] == "max" else min(a, b)


class Debouncer:
    """One kind's state: raw condition -> alarm with a hold time, released after a clear time.

    ``update(t, raw, value)`` once per analysed frame. The alarm goes on once ``raw`` has held
    for ``hold_s`` and is dated from when it began; it goes off once ``raw`` has been false for
    ``release_s`` and is dated to when it stopped. Hysteresis on the measure itself is the
    caller's: it passes ``raw`` computed with the "on" threshold while :attr:`active` is false
    and with the "off" threshold while it is true. A gap shorter than ``release_s`` therefore
    never splits an event in two.
    """

    def __init__(self, kind: str, hold_s: float, release_s: float) -> None:
        self.kind, self.hold_s, self.release_s = kind, hold_s, release_s
        self.event: Event | None = None
        self.events: list[Event] = []
        self._raw_since: float | None = None
        self._pending_worst: float | None = None
        self._clear_since: float | None = None

    @property
    def active(self) -> bool:
        return self.event is not None

    def update(self, t: float, raw: bool, value: float | None = None,
               since: float | None = None) -> bool:
        """``since``: when the condition began, if known better than "this frame"."""
        if self.event is None:
            if not raw:
                self._raw_since = None
                return False
            if self._raw_since is None:
                self._raw_since = t if since is None else since
                self._pending_worst = None
            self._pending_worst = _worse(self.kind, self._pending_worst, value)
            if t - self._raw_since >= self.hold_s - 1e-9:
                self.event = Event(self.kind, self._raw_since, t, worst=self._pending_worst)
                self._clear_since = None
            return self.active
        if raw:
            self._clear_since = None
            self.event.worst = _worse(self.kind, self.event.worst, value)
        else:
            if self._clear_since is None:
                self._clear_since = t
            if t - self._clear_since >= self.release_s - 1e-9:
                self.close(self._clear_since)
        return self.active

    def close(self, t: float, note: str = "", open_: bool = False) -> None:
        """End the current event at ``t`` (no-op without one) and reset."""
        if self.event is not None:
            self.event.end_s = max(t, self.event.start_s)
            self.event.note = note
            self.event.open = open_
            self.events.append(self.event)
        self.event = None
        self._raw_since = None
        self._clear_since = None


# --------------------------------------------------------------------------- measures


def cell_stats(grey: np.ndarray, tiny: np.ndarray, grid: tuple[int, int]
               ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per grid cell: mean brightness, contrast and sharpness, each ``(rows, cols)`` float32.

    ``grey`` is the analysis image (640 px on the long side), ``tiny`` the same at a quarter
    of that size; ``grid`` is ``(cols, rows)``.

    * contrast = standard deviation / (mean + 10) on ``tiny`` - a gain change leaves it
      nearly unchanged, a flat cover drives it to 0;
    * sharpness = mean |Laplacian| of ``grey`` / (mean |gradient| of ``tiny`` + 2) - blur
      removes the fine scale first, so this falls with blur but not with contrast.
    """
    small = tiny.astype(np.float32)
    mean = cv2.resize(small, grid, interpolation=cv2.INTER_AREA)
    square = cv2.resize(small * small, grid, interpolation=cv2.INTER_AREA)
    std = np.sqrt(np.maximum(square - mean * mean, 0.0))
    contrast = std / (mean + 10.0)
    fine = cv2.resize(np.abs(cv2.Laplacian(grey, cv2.CV_32F, ksize=3)), grid,
                      interpolation=cv2.INTER_AREA)
    gradient = (np.abs(cv2.Sobel(small, cv2.CV_32F, 1, 0, ksize=3))
                + np.abs(cv2.Sobel(small, cv2.CV_32F, 0, 1, ksize=3)))
    coarse = cv2.resize(gradient, grid, interpolation=cv2.INTER_AREA)
    return mean, contrast, fine / (coarse + 2.0)


def colour_thumbnail(frame: np.ndarray, size: tuple[int, int] = (64, 36)) -> np.ndarray:
    """``(W*H, 3)`` float32 colours in 0-1 of a small version of ``frame``."""
    small = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
    if small.ndim == 2:
        small = np.repeat(small[..., None], 3, axis=2)
    return small.reshape(-1, 3).astype(np.float32) / 255.0


def grey_thumbnail(grey: np.ndarray, size: tuple[int, int] = (64, 36)) -> np.ndarray:
    """``(W*H, 1)`` float32 grey levels in 0-1 of a small version of a grey image."""
    small = cv2.resize(grey, size, interpolation=cv2.INTER_AREA)
    return small.reshape(-1, 1).astype(np.float32) / 255.0


def _one_way_residual(source: np.ndarray, target: np.ndarray) -> float:
    residuals = []
    for channel in range(source.shape[1]):
        order = np.argsort(source[:, channel], kind="stable")
        mapped = np.empty_like(target[:, channel])
        mapped[order] = np.sort(target[:, channel])
        residuals.append(float(np.median(np.abs(mapped - target[:, channel]))))
    return float(np.mean(residuals))


def mapping_residual(previous: np.ndarray, current: np.ndarray) -> float:
    """How much of the change between two thumbnails no brightness change can explain.

    Each colour channel of one thumbnail is mapped onto the other by the monotone mapping that
    matches their histograms (rank to rank); the residual is the median difference left,
    averaged over the channels, taken in the direction that explains more (clipped highlights
    can be mapped one way only). A gain, an offset, a gamma or clipping leaves ~0; another
    place leaves a large residual; a pan of a few pixels a small one.
    """
    return min(_one_way_residual(previous, current), _one_way_residual(current, previous))


LK_PARAMS = {"winSize": (21, 21), "maxLevel": 3,
             "criteria": (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03)}


@dataclass(frozen=True)
class Registration:
    """Result of registering a frame onto a reference."""

    shift_px: float
    """Largest displacement of the frame's corners and centre, in pixels of the input
    frame, or :data:`LOST` when no consensus was found."""
    inliers: int
    matrix: np.ndarray | None = None
    """2x3 similarity mapping reference pixels to frame pixels (input-frame scale)."""
    fraction: float = 0.0
    """Inliers / corners of the reference."""

    @property
    def lost(self) -> bool:
        return self.shift_px < 0


class Reference:
    """A reference view: corners to track (``goodFeaturesToTrack``) on a grey image."""

    def __init__(self, image: np.ndarray, scale: float = 1.0, max_points: int = 400,
                 min_points: int = 12, min_spread: float = 0.05) -> None:
        self.image = image
        self.scale = scale
        self.min_points = min_points
        self.min_spread = min_spread
        height, width = image.shape[:2]
        margin = int(0.04 * max(width, height))
        mask = np.zeros_like(image)
        mask[margin:height - margin, margin:width - margin] = 255
        points = cv2.goodFeaturesToTrack(image, maxCorners=max_points, qualityLevel=0.01,
                                         minDistance=10, blockSize=7, mask=mask)
        self.points = (np.zeros((0, 1, 2), np.float32) if points is None
                       else points.reshape(-1, 1, 2).astype(np.float32))
        self.corners = np.array([[0, 0], [width, 0], [width, height], [0, height],
                                 [width / 2, height / 2]], np.float32)
        self.thumbnail = grey_thumbnail(image)
        self.mean = float(image.mean())

    @property
    def usable(self) -> bool:
        """False for a view with too little structure to register (fog, a blank wall)."""
        return len(self.points) >= self.min_points

    def change(self, grey: np.ndarray) -> float:
        """:func:`mapping_residual` between this view and ``grey``: 0 for the same view under
        other light, large for another view."""
        return mapping_residual(self.thumbnail, grey_thumbnail(grey))

    def register(self, grey: np.ndarray) -> Registration:
        if not self.usable:
            return Registration(LOST, 0)
        mean = float(grey.mean())
        if mean > 1 and abs(mean / max(self.mean, 1.0) - 1) > 0.05:
            # Lucas-Kanade assumes constant brightness: undo a global gain change first.
            grey = cv2.convertScaleAbs(grey, alpha=self.mean / mean)
        moved, status, _ = cv2.calcOpticalFlowPyrLK(self.image, grey, self.points, None,
                                                    **LK_PARAMS)
        back, status_back, _ = cv2.calcOpticalFlowPyrLK(grey, self.image, moved, None,
                                                        **LK_PARAMS)
        error = np.linalg.norm((back - self.points).reshape(-1, 2), axis=1)
        good = (status.ravel() == 1) & (status_back.ravel() == 1) & (error < 1.0)
        if good.sum() < self.min_points:
            return Registration(LOST, int(good.sum()))
        matrix, inliers = cv2.estimateAffinePartial2D(
            self.points.reshape(-1, 2)[good], moved.reshape(-1, 2)[good],
            method=cv2.RANSAC, ransacReprojThreshold=1.5)
        count = 0 if inliers is None else int(inliers.sum())
        fraction = count / len(self.points)
        if matrix is None or count < self.min_points:
            return Registration(LOST, count, fraction=fraction)
        # A consensus packed into a strip (a burned-in clock, a tree line) is not the view.
        kept = self.points.reshape(-1, 2)[good][inliers.ravel() == 1]
        low, high = np.percentile(kept, [10, 90], axis=0)
        height, width = self.image.shape[:2]
        if (high[0] - low[0]) * (high[1] - low[1]) < self.min_spread * width * height:
            return Registration(LOST, count, fraction=fraction)
        displaced = self.corners @ matrix[:, :2].T + matrix[:, 2]
        shift = float(np.max(np.linalg.norm(displaced - self.corners, axis=1))) * self.scale
        full = matrix.copy()
        full[:, 2] *= self.scale
        return Registration(shift, count, full, fraction)


@dataclass
class Measures:
    """What :meth:`CameraHealth.update` measured on one frame (one row of the per-frame CSV)."""

    time_s: float
    frame: int
    analysed: bool = True
    """False for a frame identical to the previous one: nothing new to measure."""
    learning: bool = False
    luma: float | None = None
    brightness: float | None = None
    """Mean brightness of the cells that kept their texture, x their baseline."""
    clipped: float | None = None
    """Share of the textured cells gone flat and white (clipped highlights)."""
    sharpness: float | None = None
    blocked: float | None = None
    """Share of the textured cells whose contrast collapsed."""
    blocked_new: float | None = None
    """... minus the slowly moving reference share: what the blocked alarm tests."""
    shift_px: float | None = None
    inliers: int | None = None
    change: float | None = None
    """:func:`mapping_residual` against the previous frame."""
    still_s: float = 0.0
    state: tuple[str, ...] = ()
    matrix: np.ndarray | None = field(default=None, repr=False)
    collapsed: np.ndarray | None = field(default=None, repr=False)

    def row(self) -> dict:
        def r(value, digits=3):
            return None if value is None else round(float(value), digits)

        return {"time_s": round(self.time_s, 3), "frame": self.frame,
                "state": "+".join(self.state) or ("learning" if self.learning else "ok"),
                "analysed": self.analysed, "luma": r(self.luma, 1),
                "brightness": r(self.brightness), "clipped": r(self.clipped),
                "sharpness": r(self.sharpness),
                "blocked": r(self.blocked), "blocked_new": r(self.blocked_new),
                "shift_px": r(self.shift_px, 2), "inliers": self.inliers,
                "change": r(self.change, 4), "still_s": r(self.still_s)}


class CameraHealth:
    """Per-frame camera health monitor; see the module docstring for the measures."""

    def __init__(self, width: int, height: int, fps: float,
                 thresholds: Thresholds | None = None) -> None:
        self.th = th = thresholds or Thresholds()
        self.fps = fps
        factor = th.long_side / max(width, height)
        self.work = (max(8, round(width * factor)), max(8, round(height * factor)))
        self.scale = max(width, height) / max(self.work)
        self.tiny = (max(2, self.work[0] // 4), max(2, self.work[1] // 4))
        self.grid = (max(1, round(self.work[0] / th.cell_px)),
                     max(1, round(self.work[1] / th.cell_px)))
        self.states = {kind: Debouncer(kind, th.hold_seconds, th.release_seconds)
                       for kind in KINDS if kind not in ("frozen", "cut")}
        self.states["frozen"] = Debouncer("frozen", 0.0, 0.0)
        self.cuts: list[Event] = []
        self.last_time = 0.0
        self._last_seen: float | None = None
        """Time of the previous frame fed, new or repeated."""
        self._previous: tuple[float, np.ndarray, np.ndarray, np.ndarray] | None = None
        self._still_since: float | None = None
        self._restart(0.0, None)

    # ------------------------------------------------------------------ learning

    def _restart(self, t: float, grey: np.ndarray | None) -> None:
        """Forget the baselines and learn them again from ``t`` (start, cut, new view)."""
        self.learn_start = t
        self._samples: dict[str, list[np.ndarray]] = {"mean": [], "contrast": [], "sharp": []}
        self._greys: list[np.ndarray] = []
        self.base: dict[str, np.ndarray] | None = None
        self.reference = None if grey is None else Reference(grey, self.scale,
                                                             min_points=self.th.min_points)
        self._candidate: tuple[Reference, float] | None = None
        self._share_ref: float | None = None

    @property
    def learning(self) -> bool:
        return self.base is None

    def _learn(self, t: float, grey: np.ndarray, stats: tuple[np.ndarray, ...]) -> None:
        for key, value in zip(("mean", "contrast", "sharp"), stats, strict=True):
            self._samples[key].append(value)
        if len(self._samples["mean"]) % 3 == 1 and len(self._greys) < 30:
            self._greys.append(grey)
        if t - self.learn_start < self.th.learn_seconds - 1e-9 or len(self._samples["mean"]) < 3:
            return
        self.base = {key: np.median(np.stack(values), axis=0).astype(np.float32)
                     for key, values in self._samples.items()}
        median = np.median(np.stack(self._greys), axis=0).astype(np.uint8)
        self.reference = Reference(median, self.scale, min_points=self.th.min_points)
        self._samples = {}
        self._greys = []

    # ------------------------------------------------------------------ per frame

    def update(self, frame: np.ndarray, index: int) -> Measures:
        """Measure one BGR frame (``index / fps`` is its time) and update every state."""
        th = self.th
        t = index / self.fps
        self.last_time = t
        seen_before, self._last_seen = self._last_seen, t
        small = cv2.resize(frame, self.work, interpolation=cv2.INTER_AREA)
        grey = small if small.ndim == 2 else cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        tiny = cv2.resize(grey, self.tiny, interpolation=cv2.INTER_AREA)
        out = Measures(t, index)

        # Frozen: nothing changed since the previous frame.
        previous = self._previous
        if previous is not None:
            difference = float(np.mean(cv2.absdiff(tiny, previous[2])))
            if difference <= th.still_level:
                if self._still_since is None:
                    self._still_since = previous[0]
            else:
                self._still_since = None
        still = 0.0 if self._still_since is None else t - self._still_since
        out.still_s = still
        if (seen_before is not None and self._still_since is None
                and t - seen_before >= th.frozen_seconds - 1e-9):
            # A live source that delivered no new frame for this long: the frame index jumped
            # over the gap. Frozen from the previous frame until this (new) one.
            self.states["frozen"].update(t, True, t - seen_before, since=seen_before)
        self.states["frozen"].update(t, still >= th.frozen_seconds - 1e-9, still,
                                     since=self._still_since)
        if self._still_since is not None:  # the same picture again: nothing new to measure
            out.analysed = False
            out.learning = self.learning
            out.state = self.active_kinds()
            return out

        # Scene cut: most of the picture changed, in a way no brightness change explains,
        # the new picture still has texture (a sudden flat cover is not another scene) and
        # too few corners follow one motion (a knocked camera is not another scene either).
        stats = cell_stats(grey, tiny, self.grid)
        mean, contrast, sharp = stats
        thumb = colour_thumbnail(small)
        if previous is not None:
            out.change = mapping_residual(previous[3], thumb)
            if out.change > th.cut_residual and self._looks_like_cut(previous, grey, thumb,
                                                                     contrast):
                self._cut(t, out.change)
                self._previous = (t, grey, tiny, thumb)
                out.learning = True
                out.state = self.active_kinds()
                return out
        self._previous = (t, grey, tiny, thumb)
        if self.reference is None:
            self.reference = Reference(grey, self.scale, min_points=th.min_points)

        out.luma = luma = float(grey.mean())
        moving = self.states["moved"].active

        # Brightness against the baseline, on the cells that kept their texture.
        textured = collapsed = live = None
        ratio, clipped = 1.0, 0.0
        if self.base is not None:
            base = self.base
            textured = base["contrast"] >= th.min_texture
            collapsed = textured & (contrast < th.collapse_ratio * base["contrast"])
            live = textured & ~collapsed
            cells = live if live.sum() >= max(3, 0.1 * textured.sum()) else np.ones_like(live)
            ratio = float(mean[cells].sum() / max(float(base["mean"][cells].sum()), 1e-6))
            # Highlights clipped to white lose their texture: the brightest cells drop out of
            # the ratio, so the share of textured cells gone flat *and* white counts as well.
            clipped = float((collapsed & (mean >= 235)).sum() / max(int(textured.sum()), 1))
            if moving:
                ratio, clipped = 1.0, 0.0  # another view: says nothing about the exposure
            out.brightness, out.clipped = ratio, clipped
        dark_on, bright_on = self.states["dark"].active, self.states["bright"].active
        raw_dark = (ratio < (th.dark_off if dark_on else th.dark_on)
                    or luma < th.dark_level + (10 if dark_on else 0))
        raw_bright = (ratio > (th.bright_off if bright_on else th.bright_on)
                      or clipped >= (th.clipped_off if bright_on else th.clipped_on)
                      or luma > th.bright_level - (10 if bright_on else 0))
        exposure = raw_dark or raw_bright
        self.states["dark"].update(t, raw_dark, luma)
        self.states["bright"].update(t, raw_bright, luma)

        # Moved: register on the reference first; the other measures need the same view.
        raw_moved = False
        registration = None
        share = jump = 0.0
        under_sharp = over_blocked = False
        if self.base is not None:
            excluded = np.zeros_like(collapsed)
            if raw_bright:
                excluded |= mean >= 235
            if raw_dark:
                excluded |= mean <= 20
            share = float((collapsed & ~excluded).sum() / max(int(textured.sum()), 1))
            if self._share_ref is None:
                self._share_ref = share
            jump = share - self._share_ref
            blocked_on = self.states["blocked"].active
            over_blocked = jump >= (th.blocked_off if blocked_on else th.blocked_on)
            out.blocked, out.blocked_new = share, jump
            out.collapsed = collapsed & ~excluded
            if live.sum() >= max(4, 0.2 * textured.sum()):
                out.sharpness = float(np.median(sharp[live] / np.maximum(base["sharp"][live],
                                                                         1e-6)))
                blur_on = self.states["blur"].active
                under_sharp = out.sharpness < (th.blur_off if blur_on else th.blur_on)
        if not exposure and self.reference is not None and self.reference.usable:
            registration = self.reference.register(grey)
            out.shift_px, out.inliers, out.matrix = (registration.shift_px, registration.inliers,
                                                     registration.matrix)
            if registration.lost:
                # Lost: moved only if the picture still looks normal and is another view.
                raw_moved = (not under_sharp and share < 0.6
                             and self.reference.change(grey) > th.lost_change)
            else:
                limit = th.moved_off_px if moving else th.moved_on_px
                raw_moved = registration.shift_px > limit
        self.states["moved"].update(t, raw_moved,
                                    None if registration is None else registration.shift_px)
        if self.states["moved"].active:
            self._settle(t, grey)

        if self.base is None or self.learning:
            if raw_moved or self.states["moved"].active:
                if self.base is None:  # the camera moves while learning: start again
                    self._samples = {"mean": [], "contrast": [], "sharp": []}
                    self._greys = []
                    self.learn_start = t
            elif not exposure:
                self._learn(t, grey, stats)
            out.learning = True
            out.state = self.active_kinds()
            return out

        suspended = exposure or raw_moved or self.states["moved"].active
        raw_blocked = over_blocked and not suspended
        raw_blur = under_sharp and not suspended and not raw_blocked
        self.states["blocked"].update(t, raw_blocked, share)
        self.states["blur"].update(t, raw_blur, out.sharpness)

        if not (exposure or raw_moved or over_blocked or under_sharp
                or any(self.states[k].active for k in ("blocked", "blur", "moved"))):
            self._adapt(stats, share)
        out.state = self.active_kinds()
        return out

    def _looks_like_cut(self, previous: tuple, grey: np.ndarray, thumb: np.ndarray,
                        contrast: np.ndarray) -> bool:
        th = self.th
        unchanged = float(np.mean(np.all(np.abs(thumb - previous[3]) < 0.03, axis=1)))
        if unchanged >= th.cut_unchanged:
            return False
        if float(np.mean(contrast >= th.min_texture)) < th.cut_texture:
            return False
        if any(float(np.mean(image >= 250)) > 0.4 for image in (previous[1], grey)):
            return False  # mostly clipped white: the structure a cut is judged by is gone
        follow = Reference(previous[1], self.scale, min_points=th.min_points).register(grey)
        return follow.lost or follow.fraction < th.cut_follow

    def _adapt(self, stats: tuple[np.ndarray, ...], share: float) -> None:
        dt = 1.0 / self.fps
        for key, value, tau in zip(("mean", "contrast", "sharp"), stats,
                                   (self.th.adapt_brightness_s, self.th.adapt_texture_s,
                                    self.th.adapt_sharpness_s), strict=True):
            self.base[key] += min(1.0, dt / tau) * (value - self.base[key])
        if self._share_ref is not None:
            self._share_ref += min(1.0, dt / self.th.blocked_onset_s) * (share - self._share_ref)

    def _settle(self, t: float, grey: np.ndarray) -> None:
        """While moved: accept the new view once it has been steady for ``settle_seconds``."""
        if self._candidate is None:
            self._candidate = (Reference(grey, self.scale, min_points=self.th.min_points), t)
            return
        candidate, since = self._candidate
        check = candidate.register(grey)
        if check.lost or check.shift_px > self.th.steady_px:
            self._candidate = (Reference(grey, self.scale, min_points=self.th.min_points), t)
        elif t - since >= self.th.settle_seconds - 1e-9:
            self.states["moved"].close(t, note="new view accepted")
            self._restart(t, grey)

    def _cut(self, t: float, change: float) -> None:
        for kind, state in self.states.items():
            if kind != "frozen":
                state.close(t, note="scene cut")
        self.cuts.append(Event("cut", t, t, end_s=t, worst=change))
        self._restart(t, None)

    # ------------------------------------------------------------------ results

    def active_kinds(self) -> tuple[str, ...]:
        """The kinds whose alarm is on now (a cut shows for one second), most urgent first."""
        active = {kind for kind, state in self.states.items() if state.active}
        if self.cuts and self.last_time - self.cuts[-1].start_s < 1.0:
            active.add("cut")
        return tuple(kind for kind in KINDS if kind in active)

    def events(self, final: bool = True) -> list[Event]:
        """Every event so far, by start time; ``final`` closes the open ones at the last frame
        (marked ``open``) - call it once, after the last frame."""
        if final:
            for state in self.states.values():
                if state.active:
                    state.close(self.last_time, note="still on at the end", open_=True)
        found = [*self.cuts, *(e for state in self.states.values() for e in state.events)]
        if not final:
            found += [state.event for state in self.states.values() if state.active]
        return sorted(found, key=lambda e: (e.start_s, KINDS.index(e.kind)))


# --------------------------------------------------------------------------- simulated faults

FAULT_KINDS = ("blur", "cover", "shift", "dark", "bright", "freeze")
EXPECTED = {"blur": "blur", "cover": "blocked", "shift": "moved", "dark": "dark",
            "bright": "bright", "freeze": "frozen"}
"""The detected kind each simulated fault should raise."""
DEFAULT_STRENGTH = {"blur": 4.0, "cover": 0.3, "shift": 20.0, "dark": 0.3, "bright": 2.5,
                    "freeze": 1.0}
STRENGTH_UNITS = {"blur": "Gaussian sigma, px", "cover": "share of the frame",
                  "shift": "px", "dark": "gain", "bright": "gain", "freeze": "-"}


@dataclass
class Fault:
    """One simulated fault, active for ``start <= t < end`` (seconds of video time).

    ``strength``: blur - Gaussian sigma in pixels of the input frame; cover - share of the
    frame covered; shift - pixels of translation; dark / bright - brightness gain (below /
    above 1); freeze - unused. ``ramp`` seconds to reach full strength; cover ``opacity`` (1 =
    opaque) and ``corner``; shift ``direction_deg`` (0 = right, 90 = down) and
    ``rotation_deg`` (about the centre).
    """

    kind: str
    start: float
    end: float
    strength: float | None = None
    ramp: float = 0.0
    opacity: float = 1.0
    corner: str = "bottom-left"
    direction_deg: float = 30.0
    rotation_deg: float = 0.0

    def __post_init__(self) -> None:
        if self.kind not in FAULT_KINDS:
            raise ValueError(f"unknown fault kind {self.kind!r}; use one of {FAULT_KINDS}")
        if self.end <= self.start:
            raise ValueError(f"fault {self.kind}: end ({self.end}) must be after start "
                             f"({self.start})")
        if self.strength is None:
            self.strength = DEFAULT_STRENGTH[self.kind]

    @property
    def expected(self) -> str:
        return EXPECTED[self.kind]

    def describe(self) -> str:
        text = {"blur": f"blur sigma {self.strength:g} px", "cover":
                f"cover {self.strength:.0%}" + (f" at {self.opacity:.0%} opacity"
                                                if self.opacity < 1 else ""),
                "shift": f"shift {self.strength:g} px"
                + (f" + {self.rotation_deg:g} deg" if self.rotation_deg else ""),
                "dark": f"darken x{self.strength:g}", "bright": f"brighten x{self.strength:g}",
                "freeze": "frozen picture"}[self.kind]
        return text + (f", {self.ramp:g} s ramp" if self.ramp else "")


def cover_box(width: int, height: int, share: float, corner: str) -> tuple[int, int, int, int]:
    """``(x0, y0, x1, y1)`` of a rectangle of the frame's aspect covering ``share`` of it."""
    share = min(max(share, 0.0), 1.0)
    box_w, box_h = round(width * math.sqrt(share)), round(height * math.sqrt(share))
    x0 = 0 if "left" in corner else width - box_w
    y0 = height - box_h if "bottom" in corner else 0
    if corner == "centre":
        x0, y0 = (width - box_w) // 2, (height - box_h) // 2
    return x0, y0, x0 + box_w, y0 + box_h


class FaultInjector:
    """Degrades frames as the scripted faults say, before the detector sees them."""

    COVER_GREY = 45

    def __init__(self, faults: Iterable[Fault]) -> None:
        self.faults = sorted(faults, key=lambda f: f.start)
        self._held: dict[int, np.ndarray] = {}

    def active(self, t: float) -> list[Fault]:
        return [f for f in self.faults if f.start <= t < f.end]

    def apply(self, frame: np.ndarray, t: float) -> tuple[np.ndarray, list[Fault]]:
        """Return the degraded frame (``frame`` itself when no fault is on) and the faults on."""
        active = self.active(t)
        for number, fault in enumerate(self.faults):
            if fault not in active:
                self._held.pop(number, None)
        out = frame
        for fault in active:
            number = self.faults.index(fault)
            level = 1.0 if fault.ramp <= 0 else min(1.0, (t - fault.start) / fault.ramp)
            out = self._apply_one(out, fault, level, number)
        return out, active

    def _apply_one(self, frame: np.ndarray, fault: Fault, level: float,
                   number: int) -> np.ndarray:
        height, width = frame.shape[:2]
        strength = float(fault.strength)
        if fault.kind == "blur":
            sigma = strength * level
            return cv2.GaussianBlur(frame, (0, 0), sigma) if sigma > 0.1 else frame
        if fault.kind == "cover":
            x0, y0, x1, y1 = cover_box(width, height, strength * level, fault.corner)
            out = frame.copy()
            region = out[y0:y1, x0:x1]
            grey = np.full_like(region, self.COVER_GREY)
            out[y0:y1, x0:x1] = cv2.addWeighted(grey, fault.opacity, region,
                                                1.0 - fault.opacity, 0)
            return out
        if fault.kind == "shift":
            angle = math.radians(fault.direction_deg)
            matrix = cv2.getRotationMatrix2D((width / 2, height / 2),
                                             fault.rotation_deg * level, 1.0)
            matrix[0, 2] += strength * level * math.cos(angle)
            matrix[1, 2] += strength * level * math.sin(angle)
            return cv2.warpAffine(frame, matrix, (width, height),
                                  borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        if fault.kind in ("dark", "bright"):
            gain = 1.0 + (strength - 1.0) * level
            return cv2.convertScaleAbs(frame, alpha=gain)
        # freeze: hold the first frame of the fault
        if number not in self._held:
            self._held[number] = frame.copy()
        return self._held[number]


def match_faults(events: Sequence[Event], faults: Sequence[Fault],
                 tolerance_s: float = 1.0) -> tuple[list[dict], list[Event]]:
    """Compare detected events with the scripted faults.

    A fault is **found** when an event of its expected kind overlaps it (raised before the
    fault's end + ``tolerance_s``). For each fault: the delay of the alarm (``raised_s`` -
    start), the dated onset error (``start_s`` - start), the detected duration (sum of its
    events) and, as ``also``, events of other kinds during the fault that no fault explains.
    Returns the rows and the events that match no fault (false alarms, or real events of the
    clip).
    """
    def end(event: Event) -> float:
        return event.end_s if event.end_s is not None else math.inf

    hits_of = [[i for i, e in enumerate(events) if e.kind == fault.expected
                and e.raised_s <= fault.end + tolerance_s and end(e) >= fault.start]
               for fault in faults]
    explained = {i for hits in hits_of for i in hits}
    matched = set(explained)
    rows = []
    for fault, hits in zip(faults, hits_of, strict=True):
        # Other kinds that began while this fault was on (side effects of the fault).
        window = [i for i, e in enumerate(events) if i not in explained
                  and e.start_s <= fault.end + tolerance_s and end(e) >= fault.start]
        matched.update(window)
        row = {"fault": fault.kind, "what": fault.describe(), "from_s": round(fault.start, 3),
               "to_s": round(fault.end, 3), "expected": LABELS[fault.expected],
               "found": bool(hits), "delay_s": None, "onset_error_s": None,
               "detected_s": None, "fault_s": round(fault.end - fault.start, 3),
               "worst": None, "also": " ".join(sorted({events[i].kind for i in window}))}
        if hits:
            first = events[hits[0]]
            row["delay_s"] = round(first.raised_s - fault.start, 3)
            row["onset_error_s"] = round(first.start_s - fault.start, 3)
            row["detected_s"] = round(sum(events[i].duration_s for i in hits), 3)
            worst = None
            for i in hits:
                worst = _worse(fault.expected, worst, events[i].worst)
            row["worst"] = None if worst is None else round(float(worst), 3)
        rows.append(row)
    unmatched = [e for i, e in enumerate(events) if i not in matched]
    return rows, unmatched
