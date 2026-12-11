"""Pictures of a search: boxes, the contact sheet, the timeline. OpenCV and numpy only.

Everything here draws from :mod:`logic` objects (moments, search results) and video frames;
nothing loads a model.
"""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np
from logic import Moment, SearchResult

FONT = cv2.FONT_HERSHEY_SIMPLEX
WHITE, BLACK, GREY = (255, 255, 255), (0, 0, 0), (120, 120, 120)
DARK, LIGHT = (40, 40, 40), (230, 230, 230)
Bgr = tuple[int, int, int]
# Okabe-Ito-like colours (BGR) that stay apart for colour-blind readers.
PALETTE: list[Bgr] = [(178, 114, 0), (0, 159, 230), (115, 158, 0), (167, 121, 204),
                      (0, 94, 213), (233, 180, 86), (66, 228, 240), (60, 60, 200)]
STATUS_TEXT = {"not found": "not found", "unknown": "not in the vocabulary",
               "denied": "not searchable (describes people)", "empty index": "empty index"}


def colour(position: int) -> Bgr:
    return PALETTE[position % len(PALETTE)]


def clock(seconds: float) -> str:
    """``75.25`` -> ``"1:15.2"``."""
    minutes, rest = divmod(max(0.0, seconds), 60.0)
    return f"{int(minutes)}:{rest:04.1f}"


def text(image: np.ndarray, line: str, origin: tuple[int, int], scale: float,
         color: Bgr = WHITE, thickness: int = 1, outline: bool = False) -> None:
    if outline:
        cv2.putText(image, line, origin, FONT, scale, BLACK, thickness + 2, cv2.LINE_AA)
    cv2.putText(image, line, origin, FONT, scale, color, thickness, cv2.LINE_AA)


def draw_box(image: np.ndarray, box: Sequence[float], color: Bgr, label: str = "",
             thickness: int = 2, label_scale: float = 1.0) -> None:
    """A box with a black outline and, above it, a filled label (``label_scale`` enlarges
    the label for pictures that will be shown small)."""
    x0, y0, x1, y1 = (int(round(float(v))) for v in box)
    cv2.rectangle(image, (x0, y0), (x1, y1), BLACK, thickness + 2, cv2.LINE_AA)
    cv2.rectangle(image, (x0, y0), (x1, y1), color, thickness, cv2.LINE_AA)
    if label:
        scale = max(0.45, image.shape[1] / 1280 * 0.55) * label_scale
        weight = max(1, round(label_scale))
        (width, height), base = cv2.getTextSize(label, FONT, scale, weight)
        top = max(0, y0 - height - base - 4)
        cv2.rectangle(image, (x0, top), (x0 + width + 6, top + height + base + 4), color, -1)
        luminance = 0.114 * color[0] + 0.587 * color[1] + 0.299 * color[2]
        text(image, label, (x0 + 3, top + height + 2), scale,
             BLACK if luminance > 140 else WHITE, weight)


def caption(image: np.ndarray, lines: Sequence[str]) -> np.ndarray:
    """A copy with a dark bar on top holding ``lines``."""
    out = image.copy()
    scale = max(0.5, out.shape[1] / 1280 * 0.75)
    step = round(34 * scale / 0.75)
    bar = step * len(lines) + 10
    out[:bar] = (out[:bar] * 0.35).astype(np.uint8)
    for number, line in enumerate(lines):
        text(out, line, (12, step * (number + 1) - 4), scale, WHITE, max(1, round(scale * 2)))
    return out


def moment_title(result_query: str, number: int, moment: Moment) -> str:
    return (f"{result_query} #{number}  {clock(moment.start_s)}-{clock(moment.end_s)} "
            f"({moment.duration_s:.1f} s)")


def moment_details(moment: Moment) -> str:
    names = " / ".join(f"{name} {count}" for name, count in list(moment.names.items())[:2])
    return (f"peak {moment.peak_conf:.2f}, {moment.most_at_once} at once, "
            f"{moment.where}; as {names}")


def best_frame_picture(frame: np.ndarray, moment: Moment, color: Bgr) -> np.ndarray:
    """The moment's best frame: its other hits thin, the best hit thick and labelled."""
    image = frame.copy()
    for detection in moment.frame_hits.get(moment.best_frame, []):
        if detection.box != moment.best_box:
            draw_box(image, detection.box, color, thickness=2)
    draw_box(image, moment.best_box, color, f"{moment.best_name} {moment.best_conf:.2f}", 5,
             label_scale=2.2)
    return image


def contact_sheet(tiles: Sequence[tuple[str, str, np.ndarray, Bgr]], *, columns: int = 4,
                  tile_width: int = 400, title: str = "") -> np.ndarray:
    """One tile per moment: picture, then two caption lines; a coloured bar marks the query."""
    columns = max(1, min(columns, len(tiles) or 1))
    tile_height = round(tile_width * 9 / 16)
    caption_h, pad, header = 46, 10, 40 if title else 0
    rows = max(1, -(-len(tiles) // columns))
    sheet = np.full((header + pad + rows * (tile_height + caption_h + pad),
                     pad + columns * (tile_width + pad), 3), 28, dtype=np.uint8)
    if title:
        text(sheet, title, (pad, 28), 0.65, WHITE, 2)
    if not tiles:
        text(sheet, "no moments found", (pad, header + 40), 0.7, LIGHT)
    for position, (line1, line2, image, color) in enumerate(tiles):
        row, column = divmod(position, columns)
        x = pad + column * (tile_width + pad)
        y = header + pad + row * (tile_height + caption_h + pad)
        height, width = image.shape[:2]
        scale = min(tile_width / width, tile_height / height)
        thumb = cv2.resize(image, (round(width * scale), round(height * scale)),
                           interpolation=cv2.INTER_AREA)
        ox, oy = x + (tile_width - thumb.shape[1]) // 2, y + (tile_height - thumb.shape[0]) // 2
        sheet[oy:oy + thumb.shape[0], ox:ox + thumb.shape[1]] = thumb
        cv2.rectangle(sheet, (x, y + tile_height + 4), (x + 6, y + tile_height + caption_h - 4),
                      color, -1)
        text(sheet, line1, (x + 12, y + tile_height + 20), 0.5, WHITE)
        text(sheet, line2, (x + 12, y + tile_height + 39), 0.42, LIGHT)
    return sheet


def _tick_step(seconds: float) -> float:
    for step in (1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 900, 1800, 3600):
        if seconds / step <= 12:
            return float(step)
    return 7200.0


def timeline(duration_s: float, results: Sequence[SearchResult],
             hit_times: Sequence[Sequence[float]], step_s: float, *, width: int = 1600,
             title: str = "") -> np.ndarray:
    """One row per query: its moments as coloured bars, each sampled frame with a hit as a
    tick under them; a query without moments says why."""
    left, right, top, row_h, gap = 190, 30, 48, 34, 12
    rows = max(1, len(results))
    height = top + rows * (row_h + gap) + 44
    image = np.full((height, width, 3), 255, dtype=np.uint8)
    span = max(duration_s, 1e-6)
    plot_w = width - left - right

    def x_of(seconds: float) -> int:
        return left + round(min(max(seconds, 0.0), span) / span * plot_w)

    text(image, title or f"{len(results)} queries over {clock(duration_s)} of video",
         (left, 30), 0.65, DARK, 2)
    for number, result in enumerate(results):
        y = top + number * (row_h + gap)
        color = colour(number)
        label = result.query if len(result.query) <= 18 else result.query[:17] + "."
        text(image, label, (12, y + 22), 0.55, DARK, 1)
        cv2.rectangle(image, (left, y), (left + plot_w, y + row_h), (243, 243, 243), -1)
        for moment in result.moments:
            x0, x1 = x_of(moment.start_s), max(x_of(moment.end_s), x_of(moment.start_s) + 2)
            cv2.rectangle(image, (x0, y), (x1, y + row_h - 9), color, -1)
        times = hit_times[number] if number < len(hit_times) else []
        for seconds in times:
            x0 = x_of(seconds)
            cv2.rectangle(image, (x0, y + row_h - 6), (max(x0 + 1, x_of(seconds + step_s) - 1),
                                                       y + row_h), DARK, -1)
        if not result.moments:
            status = STATUS_TEXT.get(result.status, result.status)
            text(image, status, (left + 10, y + 22), 0.5, GREY, 1)
    y_axis = top + rows * (row_h + gap) - gap + 6
    cv2.line(image, (left, y_axis), (left + plot_w, y_axis), GREY, 1)
    step = _tick_step(span)
    tick = 0.0
    while tick <= span + 1e-9:
        x = x_of(tick)
        cv2.line(image, (x, y_axis), (x, y_axis + 6), DARK, 1)
        text(image, clock(tick).removesuffix(".0"), (x - 14, y_axis + 24), 0.45, DARK)
        tick += step
    return image
