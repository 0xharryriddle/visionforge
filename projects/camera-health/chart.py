"""The measures over time as a PNG, drawn with OpenCV (no plotting library needed).

Five strips share one time axis - sharpness, newly blocked share, brightness, shift and the
seconds without a new frame - each with its alarm threshold as a dashed line. Above them, one
lane shows the simulated faults (grey, hatched) and one the detected events (a colour per
kind, labelled); each event is also shaded faintly across the strips. Text helpers follow
``projects/traffic-state/chart.py`` (copied, not imported).
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import cv2
import numpy as np
from logic import KINDS, LABELS, LOST, Thresholds

FONT = cv2.FONT_HERSHEY_SIMPLEX
INK = (25, 25, 25)          # #191919
MUTED = (102, 102, 102)     # #666666
GRID = (225, 225, 225)
FAULT = (150, 150, 150)
WIDTH, HEIGHT = 1280, 720

# One categorical hue per kind, in the fixed order of logic.KINDS (BGR of the reference
# palette's slots 1-7: blue, orange, aqua, yellow, magenta, green, violet).
KIND_BGR = dict(zip(KINDS, [(224, 125, 37), (48, 114, 244), (148, 184, 0), (0, 166, 242),
                            (172, 127, 238), (23, 138, 0), (226, 76, 106)], strict=True))


def _text(image: np.ndarray, text: str, origin: tuple[float, float], *, scale: float = 0.45,
          colour: tuple[int, int, int] = INK, bold: bool = False, align: str = "left") -> None:
    thickness = 2 if bold else 1
    (width, _), _ = cv2.getTextSize(text, FONT, scale, thickness)
    x, y = origin
    if align == "right":
        x -= width
    elif align == "centre":
        x -= width / 2
    cv2.putText(image, text, (round(x), round(y)), FONT, scale, colour, thickness, cv2.LINE_AA)


def _dashed(image, y: int, x0: int, x1: int, colour, step: int = 8) -> None:
    for x in range(x0, x1, step):
        cv2.line(image, (x, y), (min(x1, x + step // 2), y), colour, 1, cv2.LINE_AA)


def _hatch(image, x0: int, y0: int, x1: int, y1: int, colour) -> None:
    cv2.rectangle(image, (x0, y0), (x1, y1), colour, 1)
    for offset in range(-(y1 - y0), x1 - x0, 7):
        a = (x0 + offset, y1)
        b = (x0 + offset + (y1 - y0), y0)
        clipped, p, q = cv2.clipLine((x0, y0, x1 - x0 + 1, y1 - y0 + 1), a, b)
        if clipped:
            cv2.line(image, p, q, colour, 1, cv2.LINE_AA)


def draw_chart(rows: Sequence[dict], events: Sequence[dict], faults: Sequence[dict],
               thresholds: Thresholds, duration_s: float, title: str) -> np.ndarray:
    """``rows``: per-frame measures (``Measures.row()``); ``events``: ``Event.row()``;
    ``faults``: ``{"what", "from_s", "to_s"}`` of the simulated faults."""
    image = np.full((HEIGHT, WIDTH, 3), 255, np.uint8)
    left, right = 190, WIDTH - 40
    duration = max(duration_s, 1e-6)

    def x_at(t: float) -> int:
        return round(left + min(max(t, 0.0), duration) / duration * (right - left))

    _text(image, title, (40, 34), scale=0.7, bold=True)
    _text(image, "Grey hatched: simulated faults (injected on purpose). Coloured: what the "
                 "detector reported. Dashed: alarm thresholds.", (40, 58), colour=MUTED)

    # Lanes: simulated faults, detected events.
    lane_top = 80
    _text(image, "simulated faults", (left - 12, lane_top + 15), align="right", colour=MUTED)
    _text(image, "detected events", (left - 12, lane_top + 41), align="right", colour=MUTED)
    for fault in faults:
        a, b = x_at(fault["from_s"]), x_at(fault["to_s"])
        _hatch(image, a, lane_top + 2, max(a + 2, b), lane_top + 22, FAULT)
        _text(image, fault["what"], (a + 3, lane_top + 16), scale=0.38)
    strips_top, strips_bottom = lane_top + 66, HEIGHT - 50
    for event in events:
        colour = KIND_BGR[event["kind"]]
        a = x_at(event["start_s"])
        b = max(a + 3, x_at(event["end_s"] if event["end_s"] is not None else duration))
        cv2.rectangle(image, (a, lane_top + 28), (b, lane_top + 48), colour, -1)
        overlay = image.copy()
        cv2.rectangle(overlay, (a, strips_top), (b, strips_bottom), colour, -1)
        cv2.addWeighted(overlay, 0.10, image, 0.90, 0, dst=image)
        label = LABELS[event["kind"]]
        (width, _), _ = cv2.getTextSize(label, FONT, 0.38, 1)
        if b - a > width + 6:
            _text(image, label, (a + 3, lane_top + 43), scale=0.38, colour=(255, 255, 255))
        else:
            _text(image, label, (b + 3, lane_top + 43), scale=0.38)

    times = np.array([r["time_s"] for r in rows], float)

    def series(key: str) -> np.ndarray:
        return np.array([np.nan if r.get(key) is None else r[key] for r in rows], float)

    shift = series("shift_px")
    lost = shift == LOST
    shift[lost] = np.nan
    still = series("still_s")

    def top(values: np.ndarray, at_least: float) -> float:
        """A round upper limit that keeps the largest value in view."""
        finite = values[np.isfinite(values)]
        return max(at_least, math.ceil(float(finite.max()) * 1.1)) if finite.size else at_least

    strips = [
        ("sharpness", "x baseline", series("sharpness"), (0.0, 1.5), [thresholds.blur_on],
         "blurred below"),
        ("newly blocked", "share of cells", series("blocked_new"), (0.0, 1.0),
         [thresholds.blocked_on], "blocked above"),
        ("brightness", "x baseline, log", series("brightness"), (0.25, 4.0),
         [thresholds.dark_on, thresholds.bright_on], "dark below / washed out above"),
        ("shift", "px vs reference", shift,
         (0.0, top(shift, 40.0)),
         [thresholds.moved_on_px], "moved above"),
        ("no new frame", "seconds", still, (0.0, top(still, 2.0)),
         [thresholds.frozen_seconds], "frozen above"),
    ]
    height = (strips_bottom - strips_top) / len(strips)
    for number, (name, unit, values, (low, high), limits, meaning) in enumerate(strips):
        top = round(strips_top + number * height + 6)
        bottom = round(strips_top + (number + 1) * height - 8)
        log = name == "brightness"

        def y_at(v: float, low=low, high=high, top=top, bottom=bottom, log=log) -> int:
            if log:
                v, lo, hi = math.log(max(v, 1e-3)), math.log(low), math.log(high)
            else:
                lo, hi = low, high
            v = min(max(v, lo), hi)
            return round(bottom - (v - lo) / (hi - lo) * (bottom - top))

        cv2.line(image, (left, bottom), (right, bottom), GRID, 1)
        cv2.line(image, (left, top), (left, bottom), GRID, 1)
        _text(image, name, (left - 12, top + 14), align="right", bold=True, scale=0.45)
        _text(image, unit, (left - 12, top + 31), align="right", colour=MUTED, scale=0.38)
        for limit in limits:
            _dashed(image, y_at(limit), left, right, (61, 60, 220))
        _text(image, meaning, (right, top + 10), align="right", colour=MUTED, scale=0.36)
        for tick in ((low, high) if not log else (0.5, 1.0, 2.0)):
            _text(image, f"{tick:.3g}", (left - 4, y_at(tick) + 4), align="right", colour=MUTED,
                  scale=0.33)
        # Break the line where a gap (frames not analysed, learning) is longer than 0.5 s.
        segment: list[tuple[int, int]] = []
        last_t = None
        for t, v in zip(times, values, strict=True):
            if not np.isfinite(v):
                continue
            if last_t is not None and t - last_t > 0.5:
                if len(segment) > 1:
                    cv2.polylines(image, [np.array(segment, np.int32)], False, INK, 1,
                                  cv2.LINE_AA)
                segment = []
            segment.append((x_at(t), y_at(v)))
            last_t = t
        if len(segment) > 1:
            cv2.polylines(image, [np.array(segment, np.int32)], False, INK, 1, cv2.LINE_AA)
        if name == "shift" and lost.any():
            for t in times[lost]:
                cv2.line(image, (x_at(t), top), (x_at(t), top + 5), INK, 1)
            _text(image, "ticks at the top: view could not be registered", (left + 4, top + 16),
                  colour=MUTED, scale=0.36)

    axis_y = strips_bottom + 18
    step = 1 if duration <= 12 else 2 if duration <= 30 else 5 if duration <= 80 else 10
    for t in np.arange(0, duration + 1e-9, step):
        _text(image, f"{t:.0f} s", (x_at(t), axis_y), colour=MUTED, align="centre", scale=0.38)
    return image
