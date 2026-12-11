"""The benchmark over several clips: one tracker x clip table, its JSON, and a chart.

The chart is drawn with OpenCV (no plotting library): one panel per clip, one pair of bars per
tracker (matched settings, library defaults), the count by eye as a grey band.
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
GRID = (225, 225, 225)
BAND = (215, 215, 215)
SURFACE = (255, 255, 255)
SETTINGS_COLOURS = {"matched": (224, 125, 37), "defaults": (48, 114, 244)}  # BGR #257de0 #f47230
FONT = cv2.FONT_HERSHEY_SIMPLEX


def clip_rows(summary: dict) -> list[dict]:
    """One row per (tracker, settings) of one clip's summary JSON."""
    return [{"tracker": run["label"], "settings": run["settings"], "count": run["count"],
             "error": run["error"], "breaks": len(run["probable_breaks"]), "ids": run["ids"],
             "ms": run["timing"]["mean_ms"]}
            for run in summary["runs"]]


def write_benchmark(results: dict[str, RunResult], output_dir: Path
                    ) -> tuple[dict[str, Path], list[dict]]:
    clips = list(results)
    per_clip = {clip: clip_rows(result.summary) for clip, result in results.items()}
    rows = benchmark_rows(per_clip, clips)
    output_dir = Path(output_dir)
    table_path = write_table(output_dir / "benchmark.csv",
                             [{k: ("" if v is None else v) for k, v in row.items()}
                              for row in rows])
    summary = {
        "clips": {clip: {"truth": result.summary["truth"], "frames": result.frames,
                         "seconds": round(result.seconds, 1),
                         "device": result.summary["model"]["device"],
                         "rows": per_clip[clip]}
                  for clip, result in results.items()},
        "table": rows,
    }
    json_path = output_dir / "benchmark.json"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    chart = draw_chart({clip: (results[clip].summary["truth"], per_clip[clip]) for clip in clips})
    chart_path = output_dir / "benchmark_chart.png"
    cv2.imwrite(str(chart_path), chart)
    return {"table": table_path, "summary": json_path, "chart": chart_path}, \
        [{k: ("" if v is None else v) for k, v in row.items()} for row in rows]


def _text(image, text, origin, scale=0.45, colour=INK, thickness=1, align="left"):
    (width, height), _ = cv2.getTextSize(text, FONT, scale, thickness)
    x, y = origin
    if align == "right":
        x -= width
    elif align == "center":
        x -= width // 2
    cv2.putText(image, text, (int(x), int(y + height / 2)), FONT, scale, colour, thickness,
                cv2.LINE_AA)


def draw_chart(clips: dict[str, tuple[dict | None, list[dict]]], *, panel_w: int = 420,
               columns: int = 3) -> np.ndarray:
    """Small multiples: per clip, horizontal bars of each tracker's count (matched and
    defaults), with the by-eye range as a grey band. Returns a BGR image."""
    names = list(clips)
    trackers = list(dict.fromkeys(row["tracker"] for _, rows in clips.values() for row in rows))
    settings = [s for s in ("matched", "defaults")
                if any(row["settings"] == s for _, rows in clips.values() for row in rows)]
    bar_h, pair_gap, label_w = 9, 9, 82
    panel_h = 62 + len(trackers) * (len(settings) * bar_h + 2 + pair_gap) + 30
    rows_n = -(-len(names) // columns)
    header = 74
    image = np.full((header + rows_n * panel_h + 12, columns * panel_w, 3), SURFACE, np.uint8)
    _text(image, "Same detections, six trackers: count vs count by eye", (16, 20), 0.62, INK, 2)
    x = 16
    for setting in settings:
        cv2.rectangle(image, (x, 44), (x + 14, 54), SETTINGS_COLOURS[setting], -1)
        label = "matched settings" if setting == "matched" else "library defaults"
        _text(image, label, (x + 20, 49), 0.45, MUTED)
        x += 40 + cv2.getTextSize(label, FONT, 0.45, 1)[0][0]
    cv2.rectangle(image, (x, 42), (x + 14, 56), BAND, -1)
    _text(image, "count by eye", (x + 20, 49), 0.45, MUTED)

    for position, name in enumerate(names):
        truth, rows = clips[name]
        ox = (position % columns) * panel_w
        oy = header + (position // columns) * panel_h
        low, high = (truth or {}).get("count") or (None, None)
        largest = max([row["count"] for row in rows] + [high or 0, 1])
        step = next(s for s in (1, 2, 5, 10, 20, 50, 100, 200, 500) if largest / s <= 5)
        top = step * int(np.ceil(largest * 1.12 / step))
        x0, x1 = ox + 16 + label_w, ox + panel_w - 24
        scale = (x1 - x0) / top
        _text(image, name, (ox + 16, oy + 12), 0.52, INK, 1)
        plot_top, plot_bottom = oy + 40, oy + panel_h - 30
        if low is not None:  # at least 6 px wide, so a single value stays visible
            band_x0, band_x1 = round(x0 + low * scale), round(x0 + high * scale)
            pad = max(0, 6 - (band_x1 - band_x0)) // 2
            cv2.rectangle(image, (band_x0 - pad, plot_top - 4), (band_x1 + pad, plot_bottom),
                          BAND, -1)
            label = f"by eye {low}" if low == high else f"by eye {low}-{high}"
            _text(image, label, ((band_x0 + band_x1) // 2, plot_top - 12), 0.36, MUTED,
                  align="center")
        for tick in range(0, top + 1, step):
            tx = round(x0 + tick * scale)
            cv2.line(image, (tx, plot_bottom), (tx, plot_bottom + 4), MUTED, 1)
            _text(image, str(tick), (tx, plot_bottom + 14), 0.38, MUTED, align="center")
        cv2.line(image, (x0, plot_top), (x0, plot_bottom), MUTED, 1)
        y = plot_top + 6
        for tracker in trackers:
            _text(image, tracker, (x0 - 8, y + (len(settings) * bar_h) // 2), 0.42, INK,
                  align="right")
            for setting in settings:
                row = next((r for r in rows if r["tracker"] == tracker
                            and r["settings"] == setting), None)
                if row is not None:
                    width = round(row["count"] * scale)
                    if width > 0:
                        cv2.rectangle(image, (x0 + 1, y), (x0 + width, y + bar_h - 1),
                                      SETTINGS_COLOURS[setting], -1)
                    _text(image, str(row["count"]), (x0 + width + 5, y + bar_h // 2), 0.36,
                          MUTED)
                y += bar_h + 1
            y += pair_gap
    return image
