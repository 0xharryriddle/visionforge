"""Model-free logic of the footfall heatmap: heat accumulation, colouring and time bins.

Everything here works on plain numbers and arrays, so it is unit-tested without a model
(``tests/test_footfall_heatmap.py``):

* :class:`HeatAccumulator` adds a Gaussian "footprint" at every feet position, frame after
  frame. One stamp of weight ``1 / fps`` per person per frame makes the peak value of the map
  read as *person-seconds spent here*.
* :func:`normalise`, :func:`colourise` and :func:`blend_heat` turn the raw map into a colour
  overlay whose opacity follows the intensity; pixels nobody walked on stay untouched.
* :func:`time_bins` turns crossing events and per-frame head counts into a time series.
* :func:`median_background` builds a people-free background image for the final heatmap.

Why not ``supervision.HeatMapAnnotator``? It accumulates and draws in one call, stamps flat
discs, normalises by the maximum only and blends the whole heated area at one fixed opacity,
so a single person standing still flattens every walkway to the same pale blue. Here
accumulation is separate from drawing (so the same map is rendered on the video and in the
final PNG), stamps are Gaussian, the colour scale saturates at a percentile and the opacity
grows with the heat.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence

import cv2
import numpy as np


def gaussian_kernel(sigma: float) -> np.ndarray:
    """Square 2-D Gaussian truncated at 3 sigma, scaled so its peak is exactly 1."""
    if sigma <= 0:
        raise ValueError("sigma must be positive")
    radius = max(1, math.ceil(3 * sigma))
    axis = np.arange(-radius, radius + 1, dtype=np.float32)
    profile = np.exp(-(axis**2) / (2 * sigma**2))
    return np.outer(profile, profile).astype(np.float32)


class HeatAccumulator:
    """Accumulates presence at image positions into a heat map.

    Args:
        width, height: Frame size in pixels.
        sigma: Standard deviation of the Gaussian footprint, in frame pixels.
        downscale: The map is kept at ``1 / downscale`` of the frame resolution (cheaper to
            update and colour); :meth:`normalised` upsamples it back to the frame size.
    """

    def __init__(self, width: int, height: int, sigma: float, downscale: int = 1) -> None:
        if width <= 0 or height <= 0:
            raise ValueError("width and height must be positive")
        if downscale < 1:
            raise ValueError("downscale must be >= 1")
        self.width, self.height = int(width), int(height)
        self.downscale = int(downscale)
        self.heat = np.zeros(
            (math.ceil(height / downscale), math.ceil(width / downscale)), dtype=np.float32
        )
        self._kernel = gaussian_kernel(sigma / downscale)
        self._radius = self._kernel.shape[0] // 2

    def add(self, points: np.ndarray | Sequence[Sequence[float]], weight: float = 1.0) -> int:
        """Stamp one footprint of peak ``weight`` at every ``(x, y)`` frame-pixel position.

        Points outside the frame are ignored; footprints near the border are clipped.
        Returns the number of points added.
        """
        points = np.asarray(points, dtype=float).reshape(-1, 2)
        grid_h, grid_w = self.heat.shape
        radius = self._radius
        added = 0
        for x, y in points:
            if not (0 <= x < self.width and 0 <= y < self.height):
                continue
            col, row = int(x // self.downscale), int(y // self.downscale)
            top, bottom = max(0, row - radius), min(grid_h, row + radius + 1)
            left, right = max(0, col - radius), min(grid_w, col + radius + 1)
            kernel = self._kernel[
                top - row + radius : bottom - row + radius,
                left - col + radius : right - col + radius,
            ]
            self.heat[top:bottom, left:right] += weight * kernel
            added += 1
        return added

    @property
    def peak(self) -> float:
        return float(self.heat.max())

    def normalised(self, percentile: float = 99.0, gamma: float = 0.5) -> np.ndarray:
        """The map scaled to ``[0, 1]`` at full frame resolution (see :func:`normalise`)."""
        values = normalise(self.heat, percentile=percentile, gamma=gamma)
        if self.downscale == 1:
            return values
        upsampled = cv2.resize(
            values, (self.heat.shape[1] * self.downscale, self.heat.shape[0] * self.downscale),
            interpolation=cv2.INTER_LINEAR,
        )
        return upsampled[: self.height, : self.width]

    def reset(self) -> None:
        self.heat[:] = 0


def normalise(heat: np.ndarray, percentile: float = 99.0, gamma: float = 0.5) -> np.ndarray:
    """Scale ``heat`` to ``[0, 1]``.

    The scale saturates at the ``percentile``-th percentile of the heated (non-zero) cells
    rather than at the maximum, so one person who stood still for a long time does not wash
    out every walkway. ``gamma < 1`` lifts faint paths. Zero stays exactly zero.
    """
    if not 0 < percentile <= 100:
        raise ValueError("percentile must be in (0, 100]")
    if gamma <= 0:
        raise ValueError("gamma must be positive")
    heat = np.asarray(heat, dtype=np.float32)
    positive = heat[heat > 0]
    if positive.size == 0:
        return np.zeros_like(heat)
    reference = float(np.percentile(positive, percentile))
    if reference <= 0:
        return np.zeros_like(heat)
    values = np.clip(heat / reference, 0.0, 1.0)
    return values**gamma if gamma != 1 else values


def colourise(values: np.ndarray, colormap: int = cv2.COLORMAP_TURBO) -> np.ndarray:
    """Map ``[0, 1]`` values to BGR colours with an OpenCV colormap."""
    levels = np.clip(np.rint(np.asarray(values) * 255), 0, 255).astype(np.uint8)
    return cv2.applyColorMap(levels, colormap)


def blend_heat(
    frame: np.ndarray,
    values: np.ndarray,
    *,
    max_opacity: float = 0.6,
    min_level: float = 0.02,
    colormap: int = cv2.COLORMAP_TURBO,
) -> np.ndarray:
    """Draw the heat ``values`` (``[0, 1]``, frame-sized) over ``frame``, in place.

    Each pixel is blended with opacity ``max_opacity * value``; pixels below ``min_level``
    are left exactly as they were, so the video is untouched where nobody walked.
    """
    if values.shape != frame.shape[:2]:
        raise ValueError(f"heat shape {values.shape} does not match frame {frame.shape[:2]}")
    active = values >= max(min_level, 1e-6)
    if not active.any():
        return frame
    rows, cols = np.nonzero(active.any(axis=1))[0], np.nonzero(active.any(axis=0))[0]
    window = (slice(rows[0], rows[-1] + 1), slice(cols[0], cols[-1] + 1))
    region, level, mask = frame[window], values[window], active[window]
    colours = colourise(level, colormap)
    alpha = (np.clip(level, 0.0, 1.0) * max_opacity)[..., None]
    blended = region.astype(np.float32) * (1 - alpha) + colours.astype(np.float32) * alpha
    region[mask] = np.rint(blended[mask]).astype(np.uint8)
    return frame


def colour_bar(width: int, height: int, colormap: int = cv2.COLORMAP_TURBO) -> np.ndarray:
    """A horizontal BGR gradient from "no heat" (left) to "most heat" (right)."""
    ramp = np.linspace(0.0, 1.0, max(2, width), dtype=np.float32)[None, :]
    return np.repeat(colourise(ramp, colormap), max(1, height), axis=0)


def median_background(frames: Sequence[np.ndarray]) -> np.ndarray:
    """Per-pixel median of frames from a fixed camera: people walking by disappear."""
    if not frames:
        raise ValueError("need at least one frame")
    return np.median(np.stack(frames), axis=0).astype(np.uint8)


def format_clock(seconds: float) -> str:
    """``75.0 -> "1:15"``."""
    whole = int(round(seconds))
    return f"{whole // 60}:{whole % 60:02d}"


def time_bins(
    events: Iterable[tuple[int, str]],
    fps: float,
    bin_seconds: float,
    frames: int,
    visible: Sequence[int] | None = None,
    indices: Sequence[int] | None = None,
) -> list[dict]:
    """Aggregate crossing events and head counts into fixed-length time bins.

    Args:
        events: ``(frame_index, direction)`` pairs, direction ``"in"`` or ``"out"``.
        fps: Frame rate of the video (frame index -> seconds).
        bin_seconds: Length of a bin.
        frames: Length of the run in frames (frame indices ``0 .. frames - 1``); the last bin
            ends there (it may be shorter).
        visible: Optional people visible on each processed frame; adds each bin's
            ``peak_visible``.
        indices: Frame index of each ``visible`` entry, when they are not ``0, 1, 2 ...`` (a
            live source skips frames).

    Returns one dict per bin, in time order, every bin present even when empty:
    ``{"start_s", "end_s", "in", "out", "total"[, "peak_visible"]}``.
    """
    if fps <= 0 or bin_seconds <= 0:
        raise ValueError("fps and bin_seconds must be positive")
    duration = frames / fps
    count = max(1, math.ceil(duration / bin_seconds - 1e-9)) if frames > 0 else 0
    rows = [
        {
            "start_s": round(index * bin_seconds, 3),
            "end_s": round(min((index + 1) * bin_seconds, duration), 3),
            "in": 0,
            "out": 0,
            "total": 0,
        }
        for index in range(count)
    ]

    def bin_of(frame_index: int) -> int:
        return min(count - 1, max(0, int(frame_index / fps / bin_seconds + 1e-9)))

    for frame_index, direction in events:
        if direction not in ("in", "out"):
            raise ValueError(f"unknown direction {direction!r}")
        if count == 0 or not 0 <= frame_index < frames:
            continue
        row = rows[bin_of(frame_index)]
        row[direction] += 1
        row["total"] += 1

    if visible is not None:
        for row in rows:
            row["peak_visible"] = 0
        for frame_index, people in zip(range(len(visible)) if indices is None else indices,
                                       visible, strict=True):
            if not 0 <= frame_index < frames:
                continue
            row = rows[bin_of(frame_index)]
            row["peak_visible"] = max(row["peak_visible"], int(people))
    return rows
