"""Charts and the clip x degradation benchmark table.

The chart is drawn with OpenCV (no plotting library; the drawing code follows
``projects/tracker-comparison/benchmark.py``): one small panel per clip and degradation, the
count at each level as a line, the clean count with its tolerance band and the count by eye as
reference lines, and the breaking level marked.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from logic import DEGRADATIONS, axis_label, benchmark_rows, format_level

from core.runner import write_table

INK = (25, 25, 25)
MUTED = (110, 110, 110)
GRID = (230, 230, 230)
BAND = (222, 236, 222)       # tolerance around the clean count
SURFACE = (255, 255, 255)
SERIES = (196, 114, 37)      # BGR of #2572c4
TRUTH = (60, 150, 60)
BROKEN = (60, 60, 215)
FONT = cv2.FONT_HERSHEY_SIMPLEX


def _text(image, text, origin, scale=0.42, colour=INK, thickness=1, align="left"):
    (width, height), _ = cv2.getTextSize(text, FONT, scale, thickness)
    x, y = origin
    if align == "right":
        x -= width
    elif align == "center":
        x -= width // 2
    cv2.putText(image, text, (int(x), int(y + height / 2)), FONT, scale, colour, thickness,
                cv2.LINE_AA)


def _dashed(image, start, end, colour, dash=6, thickness=1):
    (x1, y1), (x2, y2) = start, end
    length = max(1.0, float(np.hypot(x2 - x1, y2 - y1)))
    for offset in np.arange(0, length, 2 * dash):
        a = offset / length
        b = min(1.0, (offset + dash) / length)
        cv2.line(image, (round(x1 + (x2 - x1) * a), round(y1 + (y2 - y1) * a)),
                 (round(x1 + (x2 - x1) * b), round(y1 + (y2 - y1) * b)), colour, thickness,
                 cv2.LINE_AA)


def draw_curves(panels: list[dict], *, columns: int = 3, panel_w: int = 330,
                panel_h: int = 230, title: str | None = None) -> np.ndarray:
    """Small multiples of count against level. Each panel is a dict with ``title``,
    ``labels`` (x axis, ``clean`` first), ``counts``, optional ``spread`` (``(min, max)`` per
    level over seeds), ``clean``, ``truth`` (``[low, high]`` or ``None``) and
    ``breaking_index`` (position in ``labels`` or ``None``). Returns a BGR image."""
    columns = max(1, min(columns, len(panels)))
    rows = -(-len(panels) // columns)
    width = columns * panel_w
    legend = ((SERIES, "count (seed 0; bar: other seeds)", "line"), (MUTED, "clean run", "thin"),
              (BAND, "tolerance", "band"), (TRUTH, "count by eye", "dash"),
              (BROKEN, "first broken level", "line"))
    lines, x = 1, 14
    for _, label, _ in legend:  # how many legend lines fit in the width
        step = 40 + cv2.getTextSize(label, FONT, 0.4, 1)[0][0]
        if x + step > width - 8:
            lines, x = lines + 1, 14
        x += step
    header = 44 + 20 * lines
    image = np.full((header + rows * panel_h + 8, width, 3), SURFACE, np.uint8)
    _text(image, title or "Count against degradation level", (14, 16), 0.58, INK, 2)
    x, y = 14, 43
    for colour, label, kind in legend:
        step = 40 + cv2.getTextSize(label, FONT, 0.4, 1)[0][0]
        if x + step > width - 8:
            x, y = 14, y + 20
        if kind == "band":
            cv2.rectangle(image, (x, y - 5), (x + 18, y + 5), colour, -1)
        elif kind == "dash":
            _dashed(image, (x, y), (x + 18, y), colour, dash=4, thickness=2)
        else:
            cv2.line(image, (x, y), (x + 18, y), colour, 1 if kind == "thin" else 2,
                     cv2.LINE_AA)
        _text(image, label, (x + 24, y), 0.4, MUTED)
        x += step
    for position, panel in enumerate(panels):
        ox = (position % columns) * panel_w
        oy = header + (position // columns) * panel_h
        _draw_panel(image, panel, ox, oy, panel_w, panel_h)
    return image


def _draw_panel(image, panel, ox, oy, panel_w, panel_h):
    labels, counts = panel["labels"], panel["counts"]
    spread = panel.get("spread") or [(count, count) for count in counts]
    clean, truth = panel["clean"], panel.get("truth")
    tolerance = max(1.0, 0.1 * clean)
    top_value = max([*counts, *(high for _, high in spread), clean + tolerance,
                     *(truth or []), 1])
    step = next(s for s in (1, 2, 5, 10, 20, 50, 100, 200) if top_value / s <= 5)
    top = step * int(np.ceil(top_value * 1.1 / step))
    x0, x1 = ox + 44, ox + panel_w - 16
    y0, y1 = oy + 34, oy + panel_h - 42  # plot top / bottom

    def px(i):
        return round(x0 + (x1 - x0) * i / max(1, len(labels) - 1))

    def py(value):
        return round(y1 - (y1 - y0) * value / top)

    _text(image, panel["title"], (ox + 12, oy + 12), 0.46, INK, 1)
    for tick in range(0, top + 1, step):
        cv2.line(image, (x0, py(tick)), (x1, py(tick)), GRID, 1)
        _text(image, str(tick), (x0 - 6, py(tick)), 0.36, MUTED, align="right")
    cv2.rectangle(image, (x0, py(clean + tolerance)), (x1, py(max(0, clean - tolerance))),
                  BAND, -1)
    cv2.line(image, (x0, py(clean)), (x1, py(clean)), MUTED, 1, cv2.LINE_AA)
    if truth:
        low, high = truth
        _dashed(image, (x0, py(low)), (x1, py(low)), TRUTH, dash=4, thickness=2)
        if high != low:
            _dashed(image, (x0, py(high)), (x1, py(high)), TRUTH, dash=4, thickness=2)
    breaking = panel.get("breaking_index")
    if breaking is not None:
        bx = px(breaking)
        _dashed(image, (bx, y0 - 4), (bx, y1), BROKEN, dash=4)
        _text(image, "breaks", (bx, y0 - 10), 0.36, BROKEN, align="center")
    else:
        _text(image, "did not break it", (x1, y0 - 10), 0.38, TRUTH, align="right")
    points = [(px(i), py(count)) for i, count in enumerate(counts)]
    for (a, b) in zip(points, points[1:], strict=False):
        cv2.line(image, a, b, SERIES, 2, cv2.LINE_AA)
    for i, ((x, y), (low, high)) in enumerate(zip(points, spread, strict=True)):
        if high != low:
            cv2.line(image, (x, py(low)), (x, py(high)), SERIES, 1, cv2.LINE_AA)
            for value in (low, high):
                cv2.line(image, (x - 3, py(value)), (x + 3, py(value)), SERIES, 1)
        broken = abs(counts[i] - clean) > tolerance + 1e-9
        cv2.circle(image, (x, y), 4, BROKEN if broken else SERIES, -1, cv2.LINE_AA)
        (tw, th), _ = cv2.getTextSize(str(counts[i]), FONT, 0.36, 1)
        cv2.rectangle(image, (x - tw // 2 - 2, y - 11 - th // 2 - 3),
                      (x + tw // 2 + 2, y - 11 + th // 2 + 3), SURFACE, -1)
        _text(image, str(counts[i]), (x, y - 11), 0.36, INK, align="center")
    cv2.line(image, (x0, y1), (x1, y1), MUTED, 1)
    for i, label in enumerate(labels):
        _text(image, label, (px(i), y1 + 12), 0.34, MUTED, align="center")
    unit = panel.get("unit")
    if unit:
        _text(image, unit, ((x0 + x1) // 2, y1 + 30), 0.36, MUTED, align="center")


# -- the benchmark ------------------------------------------------------------------------


def panel_from_summary(summary: dict) -> dict:
    """The chart panel of one clip and degradation, from its summary (seed 0 as the line, the
    other seeds as a spread)."""
    name = summary["degradation"]["name"]
    spec = DEGRADATIONS[name]
    curve = curve_from_summary(summary)
    values = curve["levels"]
    first_seed = min(curve["breaking"]) if curve["breaking"] else 0
    level = curve["breaking"].get(first_seed)
    clean = curve["clean"]
    return {
        "title": f"{summary.get('clip') or summary.get('source', '?')}: {name}",
        "degradation": name,
        "labels": ["clean"] + [axis_label(name, value) for value in values],
        "counts": [clean, *curve["counts"]],
        "spread": [(clean, clean), *(tuple(pair) for pair in curve["spread"])],
        "unit": f"{spec.parameter} ({spec.unit})",
        "clean": clean,
        "truth": curve["truth"],
        "breaking_index": None if level is None else values.index(level) + 1,
    }


def curve_from_summary(summary: dict) -> dict:
    """The inputs of ``logic.benchmark_rows`` for one clip and degradation, from its summary
    JSON."""
    levels = [row for row in summary["levels"] if not row["clean"]]
    values = list(dict.fromkeys(row["value"] for row in levels))
    seeds = sorted({row["seed"] for row in levels})
    counts, spread = [], []
    for value in values:
        same = [row["count"] for row in levels if row["value"] == value]
        counts.append(next(row["count"] for row in levels
                           if row["value"] == value and row["seed"] == seeds[0]))
        spread.append([min(same), max(same)])
    return {
        "clean": summary["clean_count"],
        "truth": (summary["truth"] or {}).get("count"),
        "levels": values,
        "counts": counts,
        "spread": spread,
        "breaking": {int(seed): value["level"] for seed, value in summary["breaking"].items()},
    }


def write_benchmark(summaries: list[dict], output_dir: Path, *, columns: int | None = None
                    ) -> tuple[dict[str, Path], list[dict]]:
    """``summaries``: the summary JSON of every clip x degradation run. Writes
    ``benchmark.csv`` / ``benchmark.json`` (one row per clip and degradation) and
    ``benchmark_chart.png`` (one panel each: a row per clip, a column per degradation)."""
    output_dir = Path(output_dir)
    results = {(summary.get("clip") or summary["source"], summary["degradation"]["name"]):
               summary for summary in summaries}
    curves: dict[str, dict[str, dict]] = {}
    for (clip, name), summary in results.items():
        curves.setdefault(clip, {})[name] = curve_from_summary(summary)
    rows = benchmark_rows(curves)
    table_path = write_table(output_dir / "benchmark.csv", rows)
    json_path = output_dir / "benchmark.json"
    json_path.write_text(json.dumps({
        "rule": "a level breaks the count when it differs from the clean run by more than "
                "max(1, 10 % of the clean count) events",
        "runs": {f"{clip}/{name}": {
            "curve": curves[clip][name],
            "labels": [format_level(name, value) for value in curves[clip][name]["levels"]],
            "frames": summary["frames_processed"],
            "device": summary["model"]["device"],
            "processing_fps": summary["processing_fps"],
        } for (clip, name), summary in results.items()},
        "table": rows,
    }, indent=2), encoding="utf-8")
    names = list(dict.fromkeys(name for _, name in results))
    chart = draw_curves([panel_from_summary(summary) for summary in results.values()],
                        columns=columns or len(names),
                        title="Count against degradation level, per clip (seed 0; bars: "
                              "spread over seeds)")
    chart_path = output_dir / "benchmark_chart.png"
    cv2.imwrite(str(chart_path), chart)
    return {"table": table_path, "summary": json_path, "chart": chart_path}, rows


def main(argv: list[str] | None = None) -> None:
    """Rebuild the benchmark files from the summary JSONs of earlier runs (for instance one
    process per clip): ``python projects/stress-test/benchmark.py DIR [DIR ...]``; the files
    are written to the first folder."""
    import argparse

    parser = argparse.ArgumentParser(description=main.__doc__.splitlines()[0])
    parser.add_argument("folders", nargs="+", type=Path)
    args = parser.parse_args(argv)
    summaries = []
    for folder in args.folders:
        for path in sorted(folder.glob("*_summary.json")):
            summary = json.loads(path.read_text(encoding="utf-8"))
            if "degradation" in summary and "clean_count" in summary:
                summaries.append(summary)
    if not summaries:
        parser.error("no stress-test summaries found")
    # A row per clip (in the order the folders were given), the degradations in the README's
    # order, not the file names'.
    clips = list(dict.fromkeys(s.get("clip") or s["source"] for s in summaries))
    order = list(DEGRADATIONS)
    summaries.sort(key=lambda s: (clips.index(s.get("clip") or s["source"]),
                                  order.index(s["degradation"]["name"])))
    files, _ = write_benchmark(summaries, args.folders[0])
    for label, path in files.items():
        print(f"{label:<8} {path}")


if __name__ == "__main__":
    main()
