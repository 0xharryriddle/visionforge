"""Drawing of routes: the arrows on the video and the routes picture (a PNG drawn with OpenCV,
so no plotting library is needed).

The picture is a frame of the video, dimmed, with every usable track as a faint grey line,
the trajectories flagged as unusual as dashed red lines, each route's medoid as a bold arrow in
its own colour with its letter, and a legend: objects, share and typical speed per route, then
the flagged trajectories with their reasons.
"""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np
from logic import Route, Verdict

FONT = cv2.FONT_HERSHEY_SIMPLEX
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
GREY = (170, 170, 170)
RED = (90, 59, 235)        # #eb3b5a
UNDECIDED = (158, 158, 158)


def bgr(hex_colour: str) -> tuple[int, int, int]:
    value = hex_colour.lstrip("#")
    red, green, blue = (int(value[i:i + 2], 16) for i in (0, 2, 4))
    return blue, green, red


def route_colours(count: int, palette: Sequence[str]) -> list[tuple[int, int, int]]:
    """BGR colour of each route, in order (the palette wraps around)."""
    return [bgr(palette[i % len(palette)]) for i in range(count)]


def draw_label(image: np.ndarray, text: str, centre: tuple[int, int],
               colour: tuple[int, int, int], scale: float = 0.7, thickness: int = 2) -> None:
    """``text`` on a filled box of ``colour`` centred at ``centre`` (kept inside the image)."""
    (width, height), baseline = cv2.getTextSize(text, FONT, scale, thickness)
    pad = max(3, round(6 * scale))
    h, w = image.shape[:2]
    x0 = min(max(0, centre[0] - width // 2 - pad), max(0, w - width - 2 * pad))
    y0 = min(max(0, centre[1] - height // 2 - pad), max(0, h - height - baseline - 2 * pad))
    cv2.rectangle(image, (x0, y0), (x0 + width + 2 * pad, y0 + height + baseline + 2 * pad),
                  colour, -1)
    luminance = 0.114 * colour[0] + 0.587 * colour[1] + 0.299 * colour[2]
    cv2.putText(image, text, (x0 + pad, y0 + pad + height), FONT, scale,
                BLACK if luminance > 140 else WHITE, thickness, cv2.LINE_AA)


def draw_route(image: np.ndarray, path: np.ndarray, colour: tuple[int, int, int],
               thickness: int, label: str | None = None, label_scale: float = 0.7) -> None:
    """A route in place: outlined polyline, an arrow head at its end, its letter at the
    middle."""
    path = np.asarray(path, dtype=np.float64).reshape(-1, 2)
    points = np.rint(path).astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(image, [points], False, BLACK, thickness + 3, cv2.LINE_AA)
    cv2.polylines(image, [points], False, colour, thickness, cv2.LINE_AA)
    head = path[-1]
    tail = path[max(0, len(path) - 3)]
    length = float(np.hypot(*(head - tail)))
    if length > 0:
        back = head - (head - tail) / length * (7 * thickness)
        start = tuple(int(v) for v in np.rint(back))
        tip = tuple(int(v) for v in np.rint(head))
        cv2.arrowedLine(image, start, tip, BLACK, thickness + 3, cv2.LINE_AA, tipLength=0.8)
        cv2.arrowedLine(image, start, tip, colour, thickness, cv2.LINE_AA, tipLength=0.8)
    if label:
        middle = path[len(path) // 2]
        draw_label(image, label, (int(middle[0]), int(middle[1])), colour, label_scale,
                   max(1, round(label_scale * 2.5)))


class RoutesOverlay:
    """Every route as a translucent arrow with its letter, drawn once and blended onto each
    frame only where it has pixels (cheaper than blending whole frames)."""

    def __init__(self, shape: tuple[int, int], routes: Sequence[Route],
                 colours: Sequence[tuple[int, int, int]], opacity: float = 0.65) -> None:
        height, width = shape[:2]
        scale = min(height, width) / 720
        thickness = max(2, round(4 * scale))
        layer = np.zeros((height, width, 3), np.uint8)
        drawn = np.zeros((height, width), np.uint8)
        for route, colour in zip(routes, colours, strict=True):
            draw_route(layer, route.path, colour, thickness)
            points = np.rint(route.path).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(drawn, [points], False, 255, thickness + 3, cv2.LINE_AA)
            head, tail = route.path[-1], route.path[max(0, len(route.path) - 3)]
            length = float(np.hypot(*(head - tail)))
            if length > 0:
                back = head - (head - tail) / length * (7 * thickness)
                cv2.arrowedLine(drawn, tuple(int(v) for v in np.rint(back)),
                                tuple(int(v) for v in np.rint(head)), 255, thickness + 3,
                                cv2.LINE_AA, tipLength=0.8)
        self.where = np.nonzero(drawn)
        self.pixels = layer[self.where].astype(np.float32)
        self.opacity = float(opacity)
        self.labels = [(route.name, route.path[len(route.path) // 2], colour)
                       for route, colour in zip(routes, colours, strict=True)]
        self.label_scale = 0.6 * max(1.0, scale)
        self.label_thickness = max(1, round(1.5 * scale))

    def draw(self, frame: np.ndarray) -> np.ndarray:
        """A copy of ``frame`` with the routes on it."""
        scene = frame.copy()
        if len(self.where[0]):
            under = scene[self.where].astype(np.float32)
            scene[self.where] = (self.opacity * self.pixels + (1 - self.opacity) * under
                                 ).astype(np.uint8)
        for name, middle, colour in self.labels:  # letters stay opaque
            draw_label(scene, name, (int(middle[0]), int(middle[1])), colour, self.label_scale,
                       self.label_thickness)
        return scene


def dashed(image: np.ndarray, points: np.ndarray, colour: tuple[int, int, int],
           thickness: int, dash: float = 12.0) -> None:
    """A dashed polyline in place."""
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if len(points) < 2:
        return
    travelled = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    for i in range(len(points) - 1):
        if int(travelled[i] // dash) % 2 == 0:
            a = tuple(int(v) for v in np.rint(points[i]))
            b = tuple(int(v) for v in np.rint(points[i + 1]))
            cv2.line(image, a, b, colour, thickness, cv2.LINE_AA)


def draw_routes_image(background: np.ndarray, routes: Sequence[Route],
                      tracks: Sequence[np.ndarray], verdicts: Sequence[Verdict],
                      palette: Sequence[str], title: str, *, max_flagged: int = 10
                      ) -> np.ndarray:
    """The routes PNG. ``tracks`` are the (smoothed) point arrays of every usable track."""
    image = (background.astype(np.float32) * 0.45).astype(np.uint8)
    scale = max(1.0, min(image.shape[:2]) / 720)
    thin = max(1, round(scale))
    for points in tracks:
        polyline = np.rint(np.asarray(points)).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(image, [polyline], False, GREY, thin, cv2.LINE_AA)
    for verdict in verdicts:
        if verdict.flags:
            dashed(image, verdict.track.points, RED, 2 * thin)
    colours = route_colours(len(routes), palette)
    for route, colour in zip(routes, colours, strict=True):
        draw_route(image, route.path, colour, 4 * thin, route.name, 0.7 * scale)

    lines: list[tuple[str, str | None, tuple[int, int, int]]] = [(title, None, WHITE)]
    for route, colour in zip(routes, colours, strict=True):
        speed = "-" if route.speed is None else f"{route.speed:.0f} px/s"
        lines.append((route.name, f"{route.count} objects   {100 * route.share:.0f} %   {speed}",
                      colour))
    if not routes:
        lines.append(("no routes", "no group of tracks was large enough", GREY))
    flagged = [v for v in verdicts if v.flags]
    lines.append((f"unusual: {len(flagged)}", "(dashed red)" if flagged else None, RED))
    for verdict in flagged[:max_flagged]:
        ids = "+".join(str(i) for i in verdict.track.tracker_ids)
        reasons = ", ".join(dict.fromkeys(f.reason.replace("_", " ") for f in verdict.flags))
        lines.append((f"#{ids}", reasons, RED))
    if len(flagged) > max_flagged:
        lines.append((f"... {len(flagged) - max_flagged} more", None, RED))
    _legend(image, lines, scale)
    return image


def _legend(image: np.ndarray, lines: Sequence[tuple[str, str | None, tuple[int, int, int]]],
            scale: float) -> None:
    font_scale = 0.55 * scale
    thickness = max(1, round(scale))
    line_height = round(24 * scale)
    pad = round(10 * scale)
    swatch = round(20 * scale)
    width = 0
    for name, text, _ in lines:
        full = name + ("   " + text if text else "")
        width = max(width, cv2.getTextSize(full, FONT, font_scale, thickness)[0][0] + swatch)
    height = line_height * len(lines) + pad
    region = image[0:min(image.shape[0], height + pad), 0:min(image.shape[1], width + 3 * pad)]
    cv2.addWeighted(np.zeros_like(region), 0.65, region, 0.35, 0, dst=region)
    y = pad + round(16 * scale)
    for index, (name, text, colour) in enumerate(lines):
        x = pad
        if index > 0 and colour not in (WHITE, GREY, RED):
            cv2.rectangle(image, (x, y - round(13 * scale)), (x + round(14 * scale), y + 1),
                          colour, -1)
            x += swatch
        cv2.putText(image, name, (x, y), FONT, font_scale, colour if index else WHITE,
                    thickness + (1 if index == 0 else 0), cv2.LINE_AA)
        if text:
            offset = cv2.getTextSize(name + "   ", FONT, font_scale, thickness)[0][0]
            cv2.putText(image, text, (x + offset, y), FONT, font_scale, WHITE, thickness,
                        cv2.LINE_AA)
        y += line_height
