"""Images of the visit log: a captioned snapshot per visit, a contact sheet, a timeline.

Drawn with OpenCV only (ASCII text), from the :class:`logic.Visit` objects; no model needed.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import cv2
import numpy as np
from logic import Visit, clock, species_label, vote_text

FONT = cv2.FONT_HERSHEY_SIMPLEX
WHITE, BLACK, GREY = (255, 255, 255), (0, 0, 0), (110, 110, 110)
DARK, LIGHT = (40, 40, 40), (235, 235, 235)
DEFAULT_COLOR = (180, 180, 180)
Bgr = tuple[int, int, int]


def visit_title(visit: Visit) -> str:
    """``"#2 moose  0:08.0-0:16.9 (8.9 s)  most at once: 1"``."""
    return (f"#{visit.number} {species_label(visit)}  {clock(visit.start_s)}-"
            f"{clock(visit.end_s)} ({visit.duration_s:.1f} s)  most at once: "
            f"{visit.most_at_once}")


def _text(image: np.ndarray, text: str, origin: tuple[int, int], scale: float,
          color: Bgr = WHITE, thickness: int = 1) -> None:
    cv2.putText(image, text, origin, FONT, scale, color, thickness, cv2.LINE_AA)


def box_animal(frame: np.ndarray, box: Sequence[float] | None, color: Bgr = DEFAULT_COLOR
               ) -> np.ndarray:
    """A copy of ``frame`` with ``box`` (x0, y0, x1, y1) drawn round the animal."""
    image = frame.copy()
    if box is not None:
        thickness = max(1, round(image.shape[1] / 1280 * 1.4))
        x0, y0, x1, y1 = (int(round(float(v))) for v in box)
        cv2.rectangle(image, (x0, y0), (x1, y1), BLACK, thickness + 3, cv2.LINE_AA)
        cv2.rectangle(image, (x0, y0), (x1, y1), color, thickness + 1, cv2.LINE_AA)
    return image


def caption_snapshot(frame: np.ndarray, visit: Visit) -> np.ndarray:
    """A copy of ``frame`` (the visit's best frame) with a caption bar on top."""
    image = frame.copy()
    height, width = image.shape[:2]
    scale = max(0.45, width / 1280 * 0.7)
    thickness = max(1, round(scale * 2))
    bar = round(44 * scale / 0.7)
    cv2.addWeighted(np.zeros_like(image[:bar]), 0.65, image[:bar], 0.35, 0, dst=image[:bar])
    _text(image, visit_title(visit), (round(12 * scale / 0.7), round(bar * 0.66)), scale,
          WHITE, thickness)
    snapshot = "" if visit.snapshot_s is None else f"frame at {clock(visit.snapshot_s)}"
    note = f"{snapshot}   votes: {vote_text(visit.vote)}"
    (note_w, _), _ = cv2.getTextSize(note, FONT, scale * 0.75, 1)
    if note_w < width - 24:
        _text(image, note, (12, bar + round(26 * scale / 0.7)), scale * 0.75, BLACK, 3)
        _text(image, note, (12, bar + round(26 * scale / 0.7)), scale * 0.75, WHITE, 1)
    return image


def contact_sheet(snapshots: Sequence[tuple[Visit, np.ndarray]], *, columns: int = 3,
                  tile_width: int = 420, title: str = "") -> np.ndarray:
    """One tile per visit: its snapshot, scaled, with the visit's title underneath."""
    columns = max(1, min(columns, len(snapshots) or 1))
    tile_height = round(tile_width * 9 / 16)
    caption_height, pad, header = 46, 10, 40 if title else 0
    rows = max(1, -(-len(snapshots) // columns))
    sheet = np.full((header + pad + rows * (tile_height + caption_height + pad),
                     pad + columns * (tile_width + pad), 3), 28, dtype=np.uint8)
    if title:
        _text(sheet, title, (pad, 28), 0.7, WHITE, 2)
    if not snapshots:
        _text(sheet, "no visits", (pad, header + 40), 0.7, LIGHT, 1)
    for position, (visit, image) in enumerate(snapshots):
        row, column = divmod(position, columns)
        x = pad + column * (tile_width + pad)
        y = header + pad + row * (tile_height + caption_height + pad)
        height, width = image.shape[:2]
        scale = min(tile_width / width, tile_height / height)
        thumb = cv2.resize(image, (round(width * scale), round(height * scale)),
                           interpolation=cv2.INTER_AREA)
        ox, oy = x + (tile_width - thumb.shape[1]) // 2, y + (tile_height - thumb.shape[0]) // 2
        sheet[oy:oy + thumb.shape[0], ox:ox + thumb.shape[1]] = thumb
        line1 = f"#{visit.number} {species_label(visit)}   most at once: {visit.most_at_once}"
        line2 = f"{clock(visit.start_s)}-{clock(visit.end_s)}  ({visit.duration_s:.1f} s)"
        _text(sheet, line1, (x, y + tile_height + 19), 0.55, WHITE, 1)
        _text(sheet, line2, (x, y + tile_height + 39), 0.5, LIGHT, 1)
    return sheet


def _tick_step(seconds: float) -> float:
    for step in (1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 900, 1800, 3600):
        if seconds / step <= 12:
            return float(step)
    return 7200.0


def timeline(
    footage_seconds: float,
    clips: Sequence[tuple[int, float, float]],
    visits: Sequence[Visit],
    counts: Sequence[tuple[int, int]],
    fps: float,
    *,
    rejected: Sequence[Visit] = (),
    colors: Mapping[str, Bgr] | None = None,
    empty_pct: float | None = None,
    width: int = 1600,
) -> np.ndarray:
    """The whole footage on one strip: clips, visits by species, animals in view per frame,
    rejected false triggers (grey ticks), and the empty share."""
    colors = colors or {}
    left, right, top = 120, 30, 46
    clip_h, visit_h, count_h, gap = 26, 40, 80, 14
    height = top + clip_h + gap + visit_h + gap + count_h + 56
    image = np.full((height, width, 3), 255, dtype=np.uint8)
    span = max(footage_seconds, 1e-6)
    plot_w = width - left - right

    def x_of(seconds: float) -> int:
        return left + round(min(max(seconds, 0.0), span) / span * plot_w)

    title = f"{len(visits)} visits in {clock(footage_seconds)} of footage"
    if empty_pct is not None:
        title += f" - {empty_pct:.0f} % without an animal"
    if rejected:
        title += f" - {len(rejected)} false trigger(s) rejected"
    _text(image, title, (left, 28), 0.7, DARK, 2)

    y_clip = top
    _text(image, "clips", (12, y_clip + 18), 0.5, DARK, 1)
    for number, start, end in clips:
        shade = (225, 225, 225) if number % 2 else (200, 200, 200)
        cv2.rectangle(image, (x_of(start), y_clip), (x_of(end), y_clip + clip_h), shade, -1)
        _text(image, f"clip {number}", (x_of(start) + 4, y_clip + 18), 0.45, DARK, 1)
        if number > 1:
            cv2.line(image, (x_of(start), top), (x_of(start), height - 40), GREY, 1)

    y_visit = y_clip + clip_h + gap
    _text(image, "visits", (12, y_visit + 25), 0.5, DARK, 1)
    cv2.rectangle(image, (left, y_visit), (left + plot_w, y_visit + visit_h), (245, 245, 245),
                  -1)
    for visit in rejected:
        x = x_of(visit.start_s)
        cv2.line(image, (x, y_visit + visit_h - 10), (x, y_visit + visit_h), GREY, 2)
    for visit in visits:
        name = visit.vote.species if visit.vote else "animal"
        color = colors.get(name, DEFAULT_COLOR)
        x0, x1 = x_of(visit.start_s), max(x_of(visit.end_s), x_of(visit.start_s) + 2)
        cv2.rectangle(image, (x0, y_visit), (x1, y_visit + visit_h), color, -1)
        label = f"#{visit.number} {species_label(visit)}"
        (label_w, _), _ = cv2.getTextSize(label, FONT, 0.45, 1)
        if label_w + 8 <= x1 - x0:
            luminance = 0.114 * color[0] + 0.587 * color[1] + 0.299 * color[2]
            _text(image, label, (x0 + 4, y_visit + 25), 0.45,
                  BLACK if luminance > 140 else WHITE, 1)

    y_count = y_visit + visit_h + gap
    peak = max((count for _, count in counts), default=0)
    scale_max = max(1, peak)
    _text(image, "in view", (12, y_count + count_h // 2 + 5), 0.5, DARK, 1)
    _text(image, str(scale_max), (left - 22, y_count + 12), 0.45, GREY, 1)
    _text(image, "0", (left - 16, y_count + count_h), 0.45, GREY, 1)
    cv2.line(image, (left, y_count + count_h), (left + plot_w, y_count + count_h), GREY, 1)
    for index, count in counts:
        if count <= 0:
            continue
        x0, x1 = x_of(index / fps), x_of((index + 1) / fps)
        y = y_count + count_h - round(count / scale_max * count_h)
        cv2.rectangle(image, (x0, y), (max(x0, x1 - 1), y_count + count_h), (90, 90, 90), -1)

    y_axis = y_count + count_h + 6
    step = _tick_step(span)
    tick = 0.0
    while tick <= span + 1e-9:
        x = x_of(tick)
        cv2.line(image, (x, y_axis), (x, y_axis + 6), DARK, 1)
        label = clock(tick).removesuffix(".0") if step >= 1 else clock(tick)
        _text(image, label, (x - 14, y_axis + 24), 0.45, DARK, 1)
        tick += step
    return image
