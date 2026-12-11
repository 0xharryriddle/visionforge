"""Pictures of the result, drawn with OpenCV: the contact sheet (one crop per counted vehicle)
and the colour mix per direction. No decisions here - they are made in ``logic.py``."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np
from logic import DISPLAY_BGR, NAMES, UNKNOWN, ascii_text

FONT = cv2.FONT_HERSHEY_SIMPLEX
INK = (40, 40, 40)
MUTED = (110, 110, 110)
SURFACE = (255, 255, 255)
GRID = (225, 225, 225)
MATCH = (0, 200, 255)


@dataclass(frozen=True)
class Tile:
    """One counted vehicle on the contact sheet."""

    crop: np.ndarray | None
    title: str
    detail: str
    swatch: tuple[int, int, int] | None
    highlight: bool = False


def _fit(image: np.ndarray, width: int, height: int, detail: int = 140) -> np.ndarray:
    """Scale down (never up) to fit ``width`` x ``height``, keeping at most ``detail`` pixels
    along the crop's long side.

    The detail cap is the plate rule: a number plate is about a quarter of a car's width or
    less, so at 140 px for the whole vehicle it gets at most ~35 px for 7-8 characters -
    a smudge, whatever the camera's resolution. A crop is never shown larger than filmed.
    """
    h, w = image.shape[:2]
    scale = min(1.0, width / w, height / h)
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    coarse = min(1.0, detail / max(w, h))
    if coarse < scale:  # resample through the coarse size, then show at the tile size
        small = cv2.resize(image, (max(1, round(w * coarse)), max(1, round(h * coarse))),
                           interpolation=cv2.INTER_AREA)
        return cv2.resize(small, size, interpolation=cv2.INTER_LINEAR)
    if scale < 1.0:
        image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    return image


def contact_sheet(tiles: Sequence[Tile], columns: int = 6, crop_wh: tuple[int, int] = (200, 120),
                  title: str = "") -> np.ndarray:
    """A grid of tiles: the crop on a light background, a swatch of the measured colour, the
    vehicle's label and one line of detail. Highlighted tiles (query matches) get a frame."""
    crop_w, crop_h = crop_wh
    pad, text_h = 8, 44
    tile_w, tile_h = crop_w + 2 * pad, crop_h + text_h + 2 * pad
    columns = max(1, min(columns, len(tiles) or 1))
    rows = max(1, -(-len(tiles) // columns))
    head = 36 if title else 0
    sheet = np.full((head + rows * tile_h, columns * tile_w, 3), 246, dtype=np.uint8)
    if title:
        cv2.putText(sheet, ascii_text(title), (pad, 24), FONT, 0.6, INK, 1, cv2.LINE_AA)
    if not tiles:
        cv2.putText(sheet, "no counted vehicles", (pad, head + 30), FONT, 0.5, MUTED, 1,
                    cv2.LINE_AA)
        return sheet
    for index, tile in enumerate(tiles):
        x0 = (index % columns) * tile_w
        y0 = head + (index // columns) * tile_h
        cv2.rectangle(sheet, (x0 + 2, y0 + 2), (x0 + tile_w - 3, y0 + tile_h - 3), SURFACE, -1)
        if tile.highlight:
            cv2.rectangle(sheet, (x0 + 2, y0 + 2), (x0 + tile_w - 3, y0 + tile_h - 3), MATCH, 3)
        if tile.crop is not None and tile.crop.size:
            crop = _fit(tile.crop, crop_w, crop_h)
            cx = x0 + pad + (crop_w - crop.shape[1]) // 2
            cy = y0 + pad + (crop_h - crop.shape[0]) // 2
            sheet[cy:cy + crop.shape[0], cx:cx + crop.shape[1]] = crop
        ty = y0 + pad + crop_h + 6
        swatch = tile.swatch or DISPLAY_BGR[UNKNOWN]
        cv2.rectangle(sheet, (x0 + pad, ty), (x0 + pad + 16, ty + 16), swatch, -1)
        cv2.rectangle(sheet, (x0 + pad, ty), (x0 + pad + 16, ty + 16), MUTED, 1)
        cv2.putText(sheet, ascii_text(tile.title), (x0 + pad + 22, ty + 13), FONT, 0.45, INK, 1,
                    cv2.LINE_AA)
        cv2.putText(sheet, ascii_text(tile.detail), (x0 + pad, ty + 34), FONT, 0.38, MUTED, 1,
                    cv2.LINE_AA)
    return sheet


def colour_mix_chart(counts: dict[str, dict[str, int]], groups: Sequence[str],
                     title: str = "Colour of the counted vehicles, by direction") -> np.ndarray:
    """One horizontal stacked bar per direction (group), a segment per colour name in the
    vocabulary's order, painted in that name's swatch, with its count; a legend below.

    ``counts`` is :func:`logic.colour_counts`'s ``{colour: {group: n}}``.
    """
    colours = [c for c in (*NAMES, UNKNOWN) if c in counts]
    width, left, right = 900, 150, 40
    bar_h, gap = 34, 18
    top = 56
    legend_rows = max(1, -(-len(colours) // 4))
    height = top + len(groups) * (bar_h + gap) + 40 + legend_rows * 26 + 16
    image = np.full((height, width, 3), 255, dtype=np.uint8)
    cv2.putText(image, ascii_text(title), (16, 30), FONT, 0.62, INK, 1, cv2.LINE_AA)
    totals = [sum(counts[c].get(g, 0) for c in colours) for g in groups]
    scale_max = max(totals + [1])
    span = width - left - right
    for step in range(0, scale_max + 1, max(1, scale_max // 5)):  # recessive count grid
        x = left + round(span * step / scale_max)
        cv2.line(image, (x, top - 8), (x, top + len(groups) * (bar_h + gap) - gap + 4), GRID, 1)
        cv2.putText(image, str(step), (x - 5, top + len(groups) * (bar_h + gap) + 12), FONT,
                    0.4, MUTED, 1, cv2.LINE_AA)
    for row, group in enumerate(groups):
        y = top + row * (bar_h + gap)
        cv2.putText(image, ascii_text(f"{group} ({totals[row]})"), (16, y + bar_h // 2 + 5),
                    FONT, 0.5, INK, 1, cv2.LINE_AA)
        x = left
        for colour in colours:
            n = counts[colour].get(group, 0)
            if not n:
                continue
            w = round(span * n / scale_max)
            colour_bgr = DISPLAY_BGR[colour]
            cv2.rectangle(image, (x, y), (x + w - 2, y + bar_h), colour_bgr, -1)  # 2 px gap
            if colour in ("white",):  # keep a white segment visible on the white surface
                cv2.rectangle(image, (x, y), (x + w - 2, y + bar_h), (190, 190, 190), 1)
            luminance = 0.114 * colour_bgr[0] + 0.587 * colour_bgr[1] + 0.299 * colour_bgr[2]
            if w >= 22:
                label = str(n)
                (tw, _), _ = cv2.getTextSize(label, FONT, 0.5, 1)
                cv2.putText(image, label, (x + (w - 2 - tw) // 2, y + bar_h // 2 + 5), FONT, 0.5,
                            INK if luminance > 140 else SURFACE, 1, cv2.LINE_AA)
            x += w
    ly = top + len(groups) * (bar_h + gap) + 34
    for index, colour in enumerate(colours):
        lx = 16 + (index % 4) * 215
        y = ly + (index // 4) * 26
        cv2.rectangle(image, (lx, y), (lx + 16, y + 16), DISPLAY_BGR[colour], -1)
        cv2.rectangle(image, (lx, y), (lx + 16, y + 16), MUTED, 1)
        total = counts[colour]["total"] if "total" in counts[colour] else sum(
            counts[colour].get(g, 0) for g in groups)
        cv2.putText(image, ascii_text(f"{colour} ({total})"), (lx + 24, y + 13), FONT, 0.45, INK,
                    1, cv2.LINE_AA)
    return image
