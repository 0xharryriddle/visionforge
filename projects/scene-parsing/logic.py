"""Model-free logic of scene parsing: class shares of a class-id map, groups, time bins, stats.

Everything here works on plain arrays and numbers, so it is unit-tested without a model
(``tests/test_scene_parsing.py``):

* :func:`class_shares` - the share of the analysed pixels that each class covers, optionally
  leaving out ignore regions (the car's dashboard or bonnet, a burnt-in timestamp).
* :func:`resolve_groups` / :func:`group_shares` - named groups of classes ("green" =
  vegetation + terrain) and their combined share.
* :func:`moving_average` - optional temporal smoothing of a per-frame series.
* :func:`series_stats` - mean, minimum and maximum of a series, with the time of the extremes.
* :func:`time_bins` - mean share per fixed-length time bin.
* :func:`colour_overlay` and :func:`render_chart` - drawing with OpenCV only.

Shares are fractions in ``[0, 1]``; the pipeline turns them into percentages for people.
"""

from __future__ import annotations

import difflib
import math
from collections.abc import Mapping, Sequence

import cv2
import numpy as np

IGNORE_ID = 255
"""Class id Ultralytics uses for "no class" (void) pixels; never counted as a class."""


# -- shares of one frame -------------------------------------------------------------------


def region_mask(polygons_px: Sequence[np.ndarray], width: int, height: int) -> np.ndarray:
    """Boolean ``(height, width)`` mask, true inside any of the polygons (pixel coordinates).

    An empty sequence gives an all-false mask (nothing ignored).
    """
    mask = np.zeros((height, width), dtype=np.uint8)
    shapes = [np.rint(np.asarray(polygon, dtype=float)).astype(np.int32).reshape(-1, 1, 2)
              for polygon in polygons_px]
    if shapes:
        cv2.fillPoly(mask, shapes, 1)
    return mask.astype(bool)


def class_shares(
    class_map: np.ndarray, num_classes: int, ignore: np.ndarray | None = None
) -> np.ndarray:
    """Share of the analysed pixels covered by each class, as a ``(num_classes,)`` array.

    ``ignore`` is a boolean mask of pixels to leave out entirely (they are neither counted
    nor part of the denominator). Pixels whose id is not a class (``255`` = void) stay in the
    denominator but belong to no class, so the shares then sum to less than 1.
    """
    class_map = np.asarray(class_map)
    if class_map.ndim != 2:
        raise ValueError(f"class_map must be 2-D, got shape {class_map.shape}")
    if num_classes <= 0:
        raise ValueError("num_classes must be positive")
    if ignore is not None:
        if ignore.shape != class_map.shape:
            raise ValueError(f"ignore mask {ignore.shape} does not match {class_map.shape}")
        values = class_map[~ignore]
    else:
        values = class_map.ravel()
    if values.size == 0:
        return np.zeros(num_classes, dtype=np.float64)
    ids = values.astype(np.int64, copy=False)
    counts = np.bincount(ids, minlength=max(num_classes, int(ids.max()) + 1))
    return counts[:num_classes] / values.size


def resolve_groups(
    groups: Mapping[str, Sequence[str]], class_names: Mapping[int, str]
) -> dict[str, list[int]]:
    """Translate ``{group: [class name, ...]}`` into ``{group: [class id, ...]}``.

    Names are matched case-insensitively. Unknown names raise ``ValueError`` listing every
    problem with the closest known names, so a typo in ``config.yaml`` fails loudly.
    """
    by_name = {str(name).lower(): int(class_id) for class_id, name in class_names.items()}
    resolved: dict[str, list[int]] = {}
    problems = []
    for group, names in groups.items():
        ids: list[int] = []
        for name in names:
            class_id = by_name.get(str(name).lower())
            if class_id is None:
                close = difflib.get_close_matches(str(name).lower(), list(by_name), n=3)
                hint = f" (closest: {', '.join(close)})" if close else ""
                problems.append(f"{group}: {name!r}{hint}")
            elif class_id not in ids:
                ids.append(class_id)
        resolved[group] = ids
    if problems:
        raise ValueError("Unknown class names in groups: " + "; ".join(problems)
                         + f". Known classes: {', '.join(class_names.values())}.")
    return resolved


def group_shares(shares: np.ndarray, groups: Mapping[str, Sequence[int]]) -> dict[str, float]:
    """Combined share of each group (sum of its classes' shares)."""
    shares = np.asarray(shares, dtype=float)
    return {group: float(shares[list(ids)].sum()) if ids else 0.0
            for group, ids in groups.items()}


# -- series over time ----------------------------------------------------------------------


def moving_average(values: np.ndarray, window: int) -> np.ndarray:
    """Centred moving average along the first axis; the window shrinks at both ends.

    ``window <= 1`` returns the values unchanged. Works on ``(T,)`` and ``(T, K)`` arrays.
    """
    values = np.asarray(values, dtype=float)
    if window <= 1 or len(values) == 0:
        return values.copy()
    half = window // 2
    padded = np.concatenate([np.zeros((1, *values.shape[1:])), np.cumsum(values, axis=0)])
    index = np.arange(len(values))
    lo = np.clip(index - half, 0, len(values))
    hi = np.clip(index + (window - 1 - half) + 1, 0, len(values))
    counts = (hi - lo).reshape(-1, *([1] * (values.ndim - 1)))
    return (padded[hi] - padded[lo]) / counts


def series_stats(values: Sequence[float], times: Sequence[float]) -> dict:
    """Mean, minimum and maximum of a series, with the time of the minimum and maximum.

    The first occurrence wins on ties. An empty series gives ``None`` everywhere.
    """
    values = np.asarray(values, dtype=float)
    times = np.asarray(times, dtype=float)
    if values.shape != times.shape:
        raise ValueError("values and times must have the same length")
    if values.size == 0:
        return {"mean": None, "min": None, "min_time_s": None, "max": None, "max_time_s": None}
    low, high = int(values.argmin()), int(values.argmax())
    return {
        "mean": float(values.mean()),
        "min": float(values[low]),
        "min_time_s": float(times[low]),
        "max": float(values[high]),
        "max_time_s": float(times[high]),
    }


def time_bins(
    times: Sequence[float], values: np.ndarray, bin_seconds: float, duration: float
) -> list[dict]:
    """Mean of ``values`` (``(T, K)``: one row per analysed frame) per time bin.

    Args:
        times: Time of each analysed frame in seconds (``frame_index / fps``).
        values: Per-frame values, one row per entry of ``times``.
        bin_seconds: Length of a bin.
        duration: Length of the analysed video in seconds; the last bin ends there and may
            be shorter.

    Returns one dict per bin in time order: ``{"start_s", "end_s", "frames", "mean"}``,
    where ``mean`` is a ``(K,)`` array (``None`` for a bin with no analysed frame, which
    can happen on a live source that skipped frames).
    """
    if bin_seconds <= 0:
        raise ValueError("bin_seconds must be positive")
    times = np.asarray(times, dtype=float)
    values = np.asarray(values, dtype=float)
    if len(times) != len(values):
        raise ValueError("one row of values per time is needed")
    if duration <= 0 or len(times) == 0:
        return []
    count = max(1, math.ceil(duration / bin_seconds - 1e-9))
    which = np.clip((times / bin_seconds + 1e-9).astype(int), 0, count - 1)
    rows = []
    for index in range(count):
        selected = values[which == index]
        rows.append({
            "start_s": round(index * bin_seconds, 3),
            "end_s": round(min((index + 1) * bin_seconds, duration), 3),
            "frames": int(len(selected)),
            "mean": selected.mean(axis=0) if len(selected) else None,
        })
    return rows


def flicker(values: np.ndarray) -> float:
    """Mean absolute change of a series from one frame to the next (same unit as values)."""
    values = np.asarray(values, dtype=float)
    if len(values) < 2:
        return 0.0
    return float(np.abs(np.diff(values, axis=0)).mean())


def format_clock(seconds: float) -> str:
    """``75.0 -> "1:15"``; tenths are kept below a minute bin (``"0:02.5"``)."""
    whole = int(seconds)
    tenths = round((seconds - whole) * 10)
    if tenths == 10:
        whole, tenths = whole + 1, 0
    text = f"{whole // 60}:{whole % 60:02d}"
    return f"{text}.{tenths}" if tenths else text


# -- drawing -------------------------------------------------------------------------------


def hex_to_bgr(color: str) -> tuple[int, int, int]:
    """``"#6b8e23"`` -> ``(35, 142, 107)``."""
    text = color.strip().lstrip("#")
    if len(text) != 6:
        raise ValueError(f"expected a colour like '#6b8e23', got {color!r}")
    red, green, blue = (int(text[i:i + 2], 16) for i in (0, 2, 4))
    return blue, green, red


def colour_lut(colours: Sequence[tuple[int, int, int]]) -> np.ndarray:
    """A ``(256, 3)`` BGR lookup table: entry ``i`` is the colour of class ``i``.

    Ids without a colour (``255`` = void, or beyond the palette) are black; the overlay leaves
    those pixels untouched anyway.
    """
    lut = np.zeros((256, 3), dtype=np.uint8)
    for class_id, colour in enumerate(colours[:256]):
        lut[class_id] = colour
    return lut


def colour_overlay(
    frame: np.ndarray,
    class_map: np.ndarray,
    lut: np.ndarray,
    *,
    opacity: float = 0.5,
    num_classes: int | None = None,
    skip: np.ndarray | None = None,
) -> np.ndarray:
    """Blend the class colours over ``frame`` and return the result (a new array).

    Pixels whose id is ``>= num_classes`` (void) and pixels in ``skip`` (the ignore regions)
    keep their original colour.
    """
    if class_map.shape != frame.shape[:2]:
        raise ValueError(f"class map {class_map.shape} does not match frame {frame.shape[:2]}")
    colours = lut[class_map]
    blended = cv2.addWeighted(frame, 1.0 - opacity, colours, opacity, 0)
    keep = np.zeros(class_map.shape, dtype=bool)
    if num_classes is not None:
        keep |= class_map >= num_classes
    if skip is not None:
        keep |= skip
    if keep.any():
        blended[keep] = frame[keep]
    return blended


def nice_ceiling(value: float) -> float:
    """Upper end of a percentage axis: the next multiple of 10 above ``value`` (at most 100)."""
    return float(min(100, max(10, math.ceil(value / 10 + 1e-9) * 10)))


def render_chart(
    times: Sequence[float],
    series: Mapping[str, Sequence[float]],
    colours: Mapping[str, tuple[int, int, int]],
    *,
    size: tuple[int, int] = (1280, 560),
    title: str = "Share of the view over time",
    y_label: str = "% of analysed pixels",
) -> np.ndarray:
    """Line chart of several percentage series over time, drawn with OpenCV (BGR image).

    ``series`` maps a name to one value (0-100) per entry of ``times``.
    """
    width, height = size
    image = np.full((height, width, 3), 255, dtype=np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    dark, grid = (40, 40, 40), (225, 225, 225)
    left, right, top, bottom = 80, 190, 56, 60
    plot_w, plot_h = width - left - right, height - top - bottom
    cv2.putText(image, title, (left, 34), font, 0.75, dark, 2, cv2.LINE_AA)

    times = np.asarray(times, dtype=float)
    peak = max((max(values, default=0) for values in series.values()), default=0)
    y_max = nice_ceiling(peak)
    t_max = float(times[-1]) if len(times) and times[-1] > 0 else 1.0

    def to_px(t: np.ndarray, v: np.ndarray) -> np.ndarray:
        x = left + t / t_max * plot_w
        y = top + plot_h - np.asarray(v, dtype=float) / y_max * plot_h
        return np.stack([x, y], axis=-1)

    # Horizontal grid + y labels every 10 % (every 20 % above 60 %).
    step = 10 if y_max <= 60 else 20
    for level in range(0, int(y_max) + 1, step):
        y = round(top + plot_h - level / y_max * plot_h)
        cv2.line(image, (left, y), (left + plot_w, y), grid, 1, cv2.LINE_AA)
        label = f"{level}"
        (text_w, text_h), _ = cv2.getTextSize(label, font, 0.5, 1)
        cv2.putText(image, label, (left - 10 - text_w, y + text_h // 2), font, 0.5, dark, 1,
                    cv2.LINE_AA)
    # Vertical grid + time labels at a readable step.
    tick = next((s for s in (1, 2, 5, 10, 15, 30, 60, 120, 300, 600) if t_max / s <= 12), 1200)
    for second in np.arange(0, t_max + 1e-9, tick):
        x = round(left + second / t_max * plot_w)
        cv2.line(image, (x, top), (x, top + plot_h), grid, 1, cv2.LINE_AA)
        label = format_clock(float(second))
        (text_w, _), _ = cv2.getTextSize(label, font, 0.5, 1)
        cv2.putText(image, label, (x - text_w // 2, top + plot_h + 22), font, 0.5, dark, 1,
                    cv2.LINE_AA)
    cv2.rectangle(image, (left, top), (left + plot_w, top + plot_h), dark, 1, cv2.LINE_AA)
    cv2.putText(image, "time (m:ss)", (left + plot_w // 2 - 45, height - 12), font, 0.55, dark,
                1, cv2.LINE_AA)
    # Rotated y-axis label.
    (label_w, label_h), _ = cv2.getTextSize(y_label, font, 0.55, 1)
    label_img = np.full((label_h + 10, label_w + 4, 3), 255, dtype=np.uint8)
    cv2.putText(label_img, y_label, (2, label_h + 3), font, 0.55, dark, 1, cv2.LINE_AA)
    label_img = cv2.rotate(label_img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    y0 = max(0, top + (plot_h - label_img.shape[0]) // 2)
    image[y0:y0 + label_img.shape[0], 8:8 + label_img.shape[1]] = label_img[: height - y0]

    # Lines, then the legend with each series' mean.
    shift = 4  # sub-pixel precision for smooth anti-aliased lines
    for name, values in series.items():
        values = np.asarray(values, dtype=float)
        if len(values) == 0:
            continue
        points = np.rint(to_px(times, values) * (1 << shift)).astype(np.int32)
        cv2.polylines(image, [points.reshape(-1, 1, 2)], False, colours[name], 2, cv2.LINE_AA,
                      shift)
    legend_x, legend_y = left + plot_w + 18, top + 10
    for name, values in series.items():
        mean = float(np.mean(values)) if len(values) else 0.0
        cv2.line(image, (legend_x, legend_y), (legend_x + 26, legend_y), colours[name], 3,
                 cv2.LINE_AA)
        cv2.putText(image, f"{name} {mean:4.1f}%", (legend_x + 34, legend_y + 6), font, 0.55,
                    dark, 1, cv2.LINE_AA)
        legend_y += 28
    cv2.putText(image, "(mean)", (legend_x + 34, legend_y + 4), font, 0.45, (120, 120, 120), 1,
                cv2.LINE_AA)
    return image
