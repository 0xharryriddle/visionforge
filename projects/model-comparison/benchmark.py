"""The benchmark over several clips: one model x clip table, its JSON, and a chart.

The chart is drawn with OpenCV (no plotting library; the layout follows tracker-comparison's
``benchmark.py``): one row per clip, with each model's count against the count by eye (a grey
band) on the left and its time per frame on the right.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from logic import benchmark_rows

from core.runner import RunResult, write_table

INK = (25, 25, 25)
MUTED = (102, 102, 102)
BAND = (215, 215, 215)
SURFACE = (255, 255, 255)
MODEL_COLOURS = [(224, 125, 37), (48, 114, 244), (112, 160, 30), (150, 80, 180),
                 (60, 60, 200), (120, 120, 120)]  # BGR: blue, orange, green, purple, red, grey
FONT = cv2.FONT_HERSHEY_SIMPLEX


def write_benchmark(results: dict[str, RunResult], output_dir: Path
                    ) -> tuple[dict[str, Path], list[dict]]:
    clips = list(results)
    per_clip = {clip: result.table for clip, result in results.items()}
    rows = benchmark_rows(per_clip, clips)
    output_dir = Path(output_dir)
    table_path = write_table(output_dir / "benchmark.csv", rows)
    summary = {
        "clips": {clip: {"truth": result.summary["truth"], "frames": result.frames,
                         "seconds": round(result.seconds, 1),
                         "device": result.summary["device"],
                         "rows": per_clip[clip]}
                  for clip, result in results.items()},
        "table": rows,
    }
    json_path = output_dir / "benchmark.json"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    chart = draw_chart({clip: (results[clip].summary["truth"], per_clip[clip])
                        for clip in clips}, device=results[clips[0]].summary["device"])
    chart_path = output_dir / "benchmark_chart.png"
    cv2.imwrite(str(chart_path), chart)
    return {"table": table_path, "summary": json_path, "chart": chart_path}, rows


def _text(image, text, origin, scale=0.45, colour=INK, thickness=1, align="left"):
    (width, height), _ = cv2.getTextSize(text, FONT, scale, thickness)
    x, y = origin
    if align == "right":
        x -= width
    elif align == "center":
        x -= width // 2
    cv2.putText(image, text, (int(x), int(y + height / 2)), FONT, scale, colour, thickness,
                cv2.LINE_AA)


def _nice_top(largest: float) -> tuple[float, float]:
    """A round axis end above ``largest`` and its tick step (about five ticks)."""
    for step in (0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000):
        if largest / step <= 5:
            return step * np.ceil(largest * 1.1 / step), step
    return largest * 1.1, largest / 5


def _axis(image, x0, x1, bottom, top, step):
    scale = (x1 - x0) / top
    tick = 0.0
    while tick <= top + 1e-9:
        tx = round(x0 + tick * scale)
        cv2.line(image, (tx, bottom), (tx, bottom + 4), MUTED, 1)
        _text(image, f"{tick:g}", (tx, bottom + 14), 0.38, MUTED, align="center")
        tick += step
    return scale


def draw_chart(clips: dict[str, tuple[dict | None, list[dict]]], *, device: str = "",
               label_w: int = 150, panel_w: int = 330) -> np.ndarray:
    """One row per clip: horizontal bars of every model's count with the by-eye range as a
    grey band (left), and of its median model time per frame (right). Returns a BGR image."""
    names = list(clips)
    models = list(dict.fromkeys(row["model"] for _, rows in clips.values() for row in rows))
    bar_h, gap = 11, 3
    row_h = 34 + len(models) * (bar_h + gap) + 26
    header = 84
    width = label_w + 2 * panel_w + 40
    image = np.full((header + len(names) * row_h + 10, width, 3), SURFACE, np.uint8)
    _text(image, "Same clip, same tracker and counting rule, bigger model", (16, 20), 0.62,
          INK, 2)
    x = 16
    for index, model in enumerate(models):
        colour = MODEL_COLOURS[index % len(MODEL_COLOURS)]
        cv2.rectangle(image, (x, 44), (x + 14, 54), colour, -1)
        _text(image, model, (x + 20, 49), 0.45, MUTED)
        x += 40 + cv2.getTextSize(model, FONT, 0.45, 1)[0][0]
    cv2.rectangle(image, (x, 42), (x + 14, 56), BAND, -1)
    _text(image, "count by eye", (x + 20, 49), 0.45, MUTED)
    left_x0, right_x0 = label_w, label_w + panel_w + 20
    _text(image, "count", (left_x0, 72), 0.45, MUTED)
    timing = f"model time per frame, ms (median{', ' + device if device else ''})"
    _text(image, timing, (right_x0, 72), 0.45, MUTED)

    largest_ms = max([float(row["ms_model"] or 0) for _, rows in clips.values()
                      for row in rows] + [1.0])
    ms_top, ms_step = _nice_top(largest_ms)
    for position, name in enumerate(names):
        truth, rows = clips[name]
        oy = header + position * row_h
        plot_top, plot_bottom = oy + 18, oy + row_h - 30
        _text(image, name, (16, (plot_top + plot_bottom) // 2), 0.5, INK, 1)
        # Left: counts against the by-eye band.
        low, high = (truth or {}).get("count") or (None, None)
        largest = max([row["count"] for row in rows] + [high or 0, 1])
        top, step = _nice_top(largest)
        x0, x1 = left_x0, left_x0 + panel_w - 30
        scale = _axis(image, x0, x1, plot_bottom, top, step)
        if low is not None:
            band_x0, band_x1 = round(x0 + low * scale), round(x0 + high * scale)
            pad = max(0, 6 - (band_x1 - band_x0)) // 2
            cv2.rectangle(image, (band_x0 - pad, plot_top - 4), (band_x1 + pad, plot_bottom),
                          BAND, -1)
            label = f"by eye {low}" if low == high else f"by eye {low}-{high}"
            _text(image, label, ((band_x0 + band_x1) // 2, plot_top - 10), 0.36, MUTED,
                  align="center")
        cv2.line(image, (x0, plot_top), (x0, plot_bottom), MUTED, 1)
        # Right: time per frame.
        rx0, rx1 = right_x0, right_x0 + panel_w - 30
        ms_scale = _axis(image, rx0, rx1, plot_bottom, ms_top, ms_step)
        cv2.line(image, (rx0, plot_top), (rx0, plot_bottom), MUTED, 1)
        y = plot_top + 4
        for index, model in enumerate(models):
            colour = MODEL_COLOURS[index % len(MODEL_COLOURS)]
            row = next((r for r in rows if r["model"] == model), None)
            if row is not None:
                width_px = round(row["count"] * scale)
                if width_px > 0:
                    cv2.rectangle(image, (x0 + 1, y), (x0 + width_px, y + bar_h - 1), colour, -1)
                _text(image, str(row["count"]), (x0 + width_px + 5, y + bar_h // 2), 0.38,
                      MUTED)
                ms = float(row["ms_model"] or 0)
                width_px = round(ms * ms_scale)
                if width_px > 0:
                    cv2.rectangle(image, (rx0 + 1, y), (rx0 + width_px, y + bar_h - 1), colour,
                                  -1)
                ratio = row.get("x_reference")
                text = f"{ms:.0f}" + (f"  x{float(ratio):.1f}" if ratio not in (None, "") and
                                      index > 0 else "")
                _text(image, text, (rx0 + width_px + 5, y + bar_h // 2), 0.38, MUTED)
            y += bar_h + gap
    return image
