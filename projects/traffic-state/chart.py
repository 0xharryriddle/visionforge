"""The summary chart (a PNG drawn with OpenCV, so no plotting library is needed).

Three panels: flow against density per through lane with rays of constant speed (q = k * v),
the headways of every lane as dots, and the state of each carriageway over the clip.
Colours: one categorical hue per carriageway (the annotation palette), the state colours of
the video for the states; every mark also carries a text label.
"""

from __future__ import annotations

import cv2
import numpy as np
from logic import StateThresholds, round_sig

FONT = cv2.FONT_HERSHEY_SIMPLEX
INK = (25, 25, 25)          # #191919
MUTED = (102, 102, 102)     # #666666
GRID = (225, 225, 225)
STATE_BGR = {"free flow": (35, 172, 10), "dense": (21, 179, 251), "queueing": (61, 60, 220)}
WIDTH, HEIGHT = 1280, 720


def _bgr(hex_colour: str) -> tuple[int, int, int]:
    value = hex_colour.lstrip("#")
    red, green, blue = (int(value[i:i + 2], 16) for i in (0, 2, 4))
    return blue, green, red


def _text(image: np.ndarray, text: str, origin: tuple[float, float], *, scale: float = 0.45,
          colour: tuple[int, int, int] = INK, bold: bool = False, align: str = "left") -> None:
    thickness = 2 if bold else 1
    (width, height), _ = cv2.getTextSize(text, FONT, scale, thickness)
    x, y = origin
    if align == "right":
        x -= width
    elif align == "centre":
        x -= width / 2
    cv2.putText(image, text, (round(x), round(y)), FONT, scale, colour, thickness, cv2.LINE_AA)


def _nice_max(value: float, step: float) -> float:
    return max(step, float(np.ceil(value / step) * step))


def draw_chart(results: dict[str, dict], palette: list[str], thresholds: StateThresholds,
               tailgating_s: float, duration_s: float) -> np.ndarray:
    """``results``: per carriageway, as in the pipeline's summary (bins, lanes, timeline)."""
    image = np.full((HEIGHT, WIDTH, 3), 255, np.uint8)
    colours = {name: _bgr(palette[i]) for i, name in enumerate(results)}
    _text(image, "Flow, density and speed per carriageway", (40, 38), scale=0.75, bold=True)
    _text(image, f"{duration_s:.0f} s of video: hourly rates are extrapolations; the vehicle "
                 "count behind each one is shown.", (40, 62), colour=MUTED)
    _flow_density(image, results, colours, thresholds, (70, 135, 610, 620))
    _headways(image, results, colours, tailgating_s, (760, 135, 1240, 420))
    _timeline(image, results, duration_s, (760, 510, 1240, 640))
    return image


def _flow_density(image, results, colours, thresholds, box) -> None:
    left, top, right, bottom = box
    points = []
    for group in results.values():
        lanes = group["through_lanes"]
        for entry in group["bins"]:
            if entry["density_veh_km"] is not None:
                points.append((entry["density_veh_km"] / lanes, entry["flow_veh_h"] / lanes))
        points.append(((group["density_veh_km"] or 0) / lanes, (group["flow_veh_h"] or 0) / lanes))
    k_max = _nice_max(max([p[0] for p in points] + [thresholds.queue_density]) * 1.1, 10)
    q_max = _nice_max(max([p[1] for p in points] + [1000]) * 1.1, 500)

    def at(k: float, q: float) -> tuple[int, int]:
        return (round(left + k / k_max * (right - left)),
                round(bottom - q / q_max * (bottom - top)))

    _text(image, "Flow vs density, per through lane", (left - 40, top - 30), scale=0.55, bold=True)
    for q in np.arange(0, q_max + 1, 500):
        cv2.line(image, at(0, q), at(k_max, q), GRID, 1)
        _text(image, f"{q:.0f}", (left - 8, at(0, q)[1] + 4), colour=MUTED, align="right",
              scale=0.4)
    for k in np.arange(0, k_max + 1, 10):
        _text(image, f"{k:.0f}", (at(k, 0)[0], bottom + 18), colour=MUTED, align="centre",
              scale=0.4)
    cv2.line(image, at(0, 0), at(k_max, 0), MUTED, 1)
    cv2.line(image, at(0, 0), at(0, q_max), MUTED, 1)
    _text(image, "density, vehicles per km and lane (stretch)", ((left + right) / 2, bottom + 40),
          colour=MUTED, align="centre")
    _text(image, "flow, veh/h and lane (measuring line)", (left - 40, top - 10), colour=MUTED,
          scale=0.4)
    # Rays of constant speed: q = k * v.
    for speed in (thresholds.queue_kmh, thresholds.free_kmh, 110):
        k_end = min(k_max, q_max / speed)
        start, end = at(0, 0), at(k_end, k_end * speed)
        cv2.line(image, start, end, (190, 190, 190), 1, cv2.LINE_AA)
        _text(image, f"{speed:g} km/h", (end[0] - 4, end[1] + (14 if k_end < k_max else -6)),
              colour=MUTED, align="right", scale=0.4)
    for density, label in ((thresholds.dense_density, "dense"),
                           (thresholds.queue_density, "queueing")):
        x = at(density, 0)[0]
        for y in range(top, bottom, 8):
            cv2.line(image, (x, y), (x, min(bottom, y + 4)), (170, 170, 170), 1)
        _text(image, f"{label} from {density:g}", (x + 4, bottom - 8), colour=MUTED, scale=0.38)
    # Marks: small rings = 5 s bins, big dot = the whole clip, direct label.
    for name, group in results.items():
        lanes, colour = group["through_lanes"], colours[name]
        for entry in group["bins"]:
            if entry["density_veh_km"] is None:
                continue
            centre = at(entry["density_veh_km"] / lanes, entry["flow_veh_h"] / lanes)
            cv2.circle(image, centre, 6, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(image, centre, 5, colour, 2, cv2.LINE_AA)
        k = round_sig((group["density_veh_km"] or 0) / lanes, 2) or 0.0
        q = round_sig((group["flow_veh_h"] or 0) / lanes, 2) or 0.0
        centre = at(k, q)
        cv2.circle(image, centre, 11, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(image, centre, 9, colour, -1, cv2.LINE_AA)
        speed = group["space_mean_speed_kmh"]
        label = [f"{name} ({group['vehicles_at_line']} veh in {group['seconds']:.0f} s)",
                 f"{q:.0f} veh/h/lane, {k:g} veh/km/lane, "
                 + ("-" if speed is None else f"{speed:.0f} km/h")]
        flip = centre[0] > (left + right) / 2
        for row, text in enumerate(label):
            _text(image, text, (centre[0] + (-16 if flip else 16), centre[1] - 4 + 18 * row),
                  bold=row == 0, align="right" if flip else "left", scale=0.45)
    counts = [entry["vehicles"] for group in results.values() for entry in group["bins"]]
    seconds = max((entry["seconds"] for group in results.values() for entry in group["bins"]),
                  default=0)
    if counts:
        _text(image, f"rings: {seconds:g} s bins ({min(counts)}-{max(counts)} vehicles each); "
                     "dots: whole clip", (left, bottom + 62), colour=MUTED, scale=0.4)


def _headways(image, results, colours, tailgating_s, box) -> None:
    left, top, right, bottom = box
    lanes = [(name, lane, values) for name, group in results.items()
             for lane, values in group["lanes"].items()]
    longest = max([h for _, _, v in lanes for h in v["headways_s"]] + [8.0])
    h_max = _nice_max(longest * 1.05, 2)
    _text(image, "Headways at the line, per lane", (left - 40, top - 32), scale=0.55, bold=True)
    row_h = (bottom - top - 30) / max(1, len(lanes))

    def x_at(h: float) -> int:
        return round(left + h / h_max * (right - left - 120))

    axis_y = round(top + row_h * len(lanes) + 6)
    for h in np.arange(0, h_max + 0.1, 2):
        cv2.line(image, (x_at(h), top), (x_at(h), axis_y), GRID, 1)
        _text(image, f"{h:.0f}", (x_at(h), axis_y + 16), colour=MUTED, align="centre", scale=0.4)
    _text(image, "seconds, front to front (towards) / rear to rear (away)",
          ((x_at(0) + x_at(h_max)) / 2, axis_y + 36), colour=MUTED, align="centre", scale=0.4)
    x = x_at(tailgating_s)
    cv2.line(image, (x, top), (x, axis_y), (61, 60, 220), 1, cv2.LINE_AA)
    _text(image, f"short: below {tailgating_s:g} s", (x, top - 8), colour=MUTED, scale=0.38,
          align="centre")
    for row, (name, lane, values) in enumerate(lanes):
        y = round(top + row_h * (row + 0.5))
        _text(image, lane, (left - 12, y + 5), align="right", bold=True)
        cv2.line(image, (x_at(0), y), (x_at(h_max), y), GRID, 1)
        placed: list[tuple[int, int]] = []
        for h in sorted(values["headways_s"]):
            # Dots closer than their size are stacked above/below the row (a small beeswarm).
            # (kept inside the row; a dot overlaps only when all five places are taken)
            for offset in (0, -9, 9, -18, 18):
                if all(abs(x_at(h) - px) >= 10 or offset != po for px, po in placed):
                    break
            placed.append((x_at(h), offset))
            cv2.circle(image, (x_at(h), y + offset), 5, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(image, (x_at(h), y + offset), 4, colours[name], -1, cv2.LINE_AA)
        stats = values["headway"]
        note = (f"{stats['below_threshold']} of {stats['headways']} short"
                if stats["headways"] else f"{values['vehicles_at_line']} veh, no gap")
        _text(image, note, (x_at(h_max) + 10, y + 5), colour=MUTED, scale=0.4)


def _timeline(image, results, duration_s, box) -> None:
    left, top, right, bottom = box
    _text(image, "State of each carriageway over the clip", (left - 40, top - 16),
          scale=0.55, bold=True)
    names = list(results)
    bar_h = min(40, (bottom - top - 40) / max(1, len(names)))

    def x_at(t: float) -> int:
        return round(left + t / max(duration_s, 1e-9) * (right - left))

    for row, name in enumerate(names):
        y0 = round(top + row * (bar_h + 14))
        _text(image, name, (left - 12, y0 + bar_h / 2 + 5), align="right", bold=True)
        for segment in results[name]["state_timeline"]:
            a, b = x_at(segment["from_s"]), x_at(segment["to_s"])
            if b <= a:
                continue
            colour = STATE_BGR[segment["state"]]
            cv2.rectangle(image, (a + 1, y0), (b - 1, round(y0 + bar_h)), colour, -1)
            if b - a > 60:
                _text(image, segment["state"], ((a + b) / 2, y0 + bar_h / 2 + 5),
                      align="centre", bold=True,
                      colour=INK if segment["state"] == "dense" else (255, 255, 255))
    axis_y = round(top + len(names) * (bar_h + 14))
    for t in np.arange(0, duration_s + 1e-9, 5):
        _text(image, f"{t:.0f} s", (x_at(t), axis_y + 12), colour=MUTED, align="centre",
              scale=0.4)
    starts = [results[name]["state_timeline"][0]["from_s"] for name in names
              if results[name]["state_timeline"]]
    if starts and min(starts) > 0:
        _text(image, f"no state in the first {min(starts):.1f} s, while the window fills",
              (left, axis_y + 34), colour=MUTED, scale=0.4)
