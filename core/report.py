"""Turn a run's output folder into one HTML page that can be sent to someone.

Every project writes the same kind of results into its output folder: an annotated video
(``<stem>_annotated.mp4``), a JSON summary (``<stem>_summary.json``), CSV tables and sometimes
PNG charts. This module reads such a folder, without knowing the project, and writes a single
self-contained page: the run's facts, the video, the summary as tables, every CSV as a table,
a line chart for each numeric column of a table that runs over time, and the images. Nothing
is loaded from the network, so the file opens anywhere.

    python -m core.report outputs/vehicle-counting
    python -m core.report --project traffic-state

It needs no model and no GUI. Everything read from the files is treated as text and escaped.
"""

from __future__ import annotations

import argparse
import base64
import csv
import datetime as dt
import html
import json
import math
import os
import urllib.parse
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

VideoMode = Literal["auto", "embed", "link", "none"]

SUMMARY_SUFFIX = "_summary.json"
VIDEO_SUFFIX = "_annotated.mp4"

#: ``--video auto`` embeds the video up to this size and links to it beyond.
EMBED_VIDEO_BYTES = 16 * 1024 * 1024
#: Images above this size are linked, not embedded.
EMBED_IMAGE_BYTES = 4 * 1024 * 1024
#: Rows of a table shown on the page; the CSV file has them all.
MAX_ROWS = 200
#: Line charts drawn for one table, and the points drawn per chart.
MAX_CHARTS = 6
MAX_POINTS = 600
#: Values of a plain list shown in one cell.
MAX_LIST_ITEMS = 40
#: A table needs this many rows before a line over time says more than the table itself.
MIN_CHART_ROWS = 8

#: Summary keys shown as the run's facts at the top instead of in the summary section.
_FACT_KEYS = ("source", "video", "frames_processed", "processing_fps", "model")
#: Columns that count or name things: a line through them means nothing.
_ID_COLUMNS = {"frame", "frames", "index", "id", "event", "person", "track", "bin"}


# ---------------------------------------------------------------------------------------
# Finding the files of a run
# ---------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Run:
    """The result files of one run: everything in ``folder`` that starts with ``stem``."""

    folder: Path
    stem: str
    summary: Path | None
    video: Path | None
    tables: tuple[Path, ...]
    images: tuple[Path, ...]

    @property
    def files(self) -> tuple[Path, ...]:
        first = [path for path in (self.video, self.summary) if path is not None]
        return (*first, *self.tables, *self.images)


def find_runs(folder: str | Path) -> list[Run]:
    """The runs in an output folder, newest first.

    A run is recognised by its ``<stem>_summary.json`` or ``<stem>_annotated.mp4``; its tables
    and images are the ``<stem>_*.csv`` and ``<stem>_*.png`` files beside it.
    """
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"Not a folder: {folder}")
    stems: dict[str, float] = {}
    for path in folder.iterdir():
        for suffix in (SUMMARY_SUFFIX, VIDEO_SUFFIX):
            if path.is_file() and path.name.endswith(suffix):
                stem = path.name[: -len(suffix)]
                stems[stem] = max(stems.get(stem, 0.0), path.stat().st_mtime)
    runs = []
    # A longer stem first, so that "sample_2" does not lose its files to "sample".
    claimed: set[Path] = set()
    for stem in sorted(stems, key=len, reverse=True):
        own = sorted(path for path in folder.glob(f"{glob_escape(stem)}_*")
                     if path.is_file() and path not in claimed)
        claimed.update(own)
        summary = folder / f"{stem}{SUMMARY_SUFFIX}"
        video = folder / f"{stem}{VIDEO_SUFFIX}"
        tables = [path for path in own if path.suffix.lower() == ".csv"]
        # The summary table first: it is the one the project prints.
        tables.sort(key=lambda path: (path.name != f"{stem}_summary.csv", path.name))
        runs.append(Run(
            folder=folder, stem=stem,
            summary=summary if summary.is_file() else None,
            video=video if video.is_file() else None,
            tables=tuple(tables),
            images=tuple(path for path in own if path.suffix.lower() in {".png", ".jpg", ".jpeg"}),
        ))
    runs.sort(key=lambda run: stems[run.stem], reverse=True)
    return runs


def glob_escape(text: str) -> str:
    """``text`` with the characters ``glob`` treats specially made literal."""
    return "".join(f"[{char}]" if char in "*?[" else char for char in text)


# ---------------------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Table:
    """A CSV file as text: column names and rows of strings."""

    columns: tuple[str, ...]
    rows: tuple[tuple[str, ...], ...]

    def column(self, name: str) -> list[str]:
        index = self.columns.index(name)
        return [row[index] if index < len(row) else "" for row in self.rows]


def read_table(path: str | Path) -> Table:
    with Path(path).open(newline="", encoding="utf-8-sig") as handle:
        rows = [tuple(row) for row in csv.reader(handle) if row]
    if not rows:
        return Table((), ())
    return Table(rows[0], tuple(rows[1:]))


def to_number(text: object) -> float | None:
    """``text`` as a finite number, or ``None`` (empty cells, words, ``True``, ``nan``)."""
    if isinstance(text, bool):
        return None
    if isinstance(text, (int, float)):
        value = float(text)
    else:
        try:
            value = float(str(text).strip())
        except ValueError:
            return None
    return value if math.isfinite(value) else None


def time_column(table: Table) -> str | None:
    """The column a table runs along, if it is a series over time.

    That is the first column named like a time (``time_s``, ``t``, ``start_s``, ``second``
    ...) whose values are numbers that only increase; a ``frame`` column serves when there
    is no time. A table with several rows per moment (one per person and frame, say) is not
    a series and gets no charts.
    """
    def named(low: str) -> bool:
        return (low in {"t", "time", "second", "seconds"}
                or low.startswith(("time_", "start_", "t_")) or low.endswith("_time"))

    candidates = [name for name in table.columns if named(name.lower())]
    candidates += [name for name in table.columns if name.lower() in {"frame", "frame_index"}]
    for name in candidates:
        values = [to_number(cell) for cell in table.column(name)]
        if any(value is None for value in values):
            continue
        if all(later > earlier for earlier, later in zip(values, values[1:], strict=False)):
            return name
    return None


def chart_columns(table: Table, time: str) -> list[str]:
    """The columns worth a line over ``time``: numeric, not constant, not ids or other times."""
    chosen = []
    for name in table.columns:
        low = name.lower()
        if name == time or low in _ID_COLUMNS or low.endswith(("_id", "_ids")):
            continue
        if low.startswith(("start_", "end_")) or low in {"time_s", "time", "frame"}:
            continue
        cells = table.column(name)
        values = [to_number(cell) for cell in cells]
        filled = [value for value in values if value is not None]
        # Every non-empty cell must be a number, and most cells must be filled.
        if len(filled) != sum(1 for cell in cells if cell.strip()):
            continue
        if len(filled) < max(MIN_CHART_ROWS, len(cells) // 2) or min(filled) == max(filled):
            continue
        chosen.append(name)
    return chosen[:MAX_CHARTS]


def thin(points: Sequence[tuple[float, float]], limit: int = MAX_POINTS
         ) -> list[tuple[float, float]]:
    """At most about ``limit`` points, keeping the low and the high of every stretch dropped."""
    if len(points) <= limit:
        return list(points)
    size = math.ceil(len(points) / (limit / 2))
    kept: list[tuple[float, float]] = []
    for start in range(0, len(points), size):
        chunk = points[start:start + size]
        low = min(chunk, key=lambda point: point[1])
        high = max(chunk, key=lambda point: point[1])
        kept.extend(sorted({low, high}))
    return kept


def nice_ticks(low: float, high: float, count: int = 4) -> list[float]:
    """Round tick values covering ``low`` to ``high`` (about ``count`` intervals)."""
    if not math.isfinite(low) or not math.isfinite(high):
        return [0.0, 1.0]
    if high < low:
        low, high = high, low
    if high == low:
        pad = abs(low) * 0.5 or 1.0
        low, high = low - pad, high + pad
    raw = (high - low) / max(count, 1)
    power = 10 ** math.floor(math.log10(raw))
    step = next(m * power for m in (1, 2, 2.5, 5, 10) if m * power >= raw)
    first = math.floor(low / step) * step
    ticks = []
    value = first
    while value < high + step * 0.999:
        ticks.append(round(value, 10) + 0.0)
        value += step
    return ticks


def format_number(value: float) -> str:
    """A number for a label: no trailing zeros, thousands separated, short."""
    if value == int(value) and abs(value) < 1e15:
        return f"{int(value):,}"
    magnitude = abs(value)
    digits = 0 if magnitude >= 1000 else 1 if magnitude >= 100 else 2 if magnitude >= 1 else 3
    text = f"{value:,.{digits}f}"
    return text.rstrip("0").rstrip(".") if "." in text else text


#: Unit suffixes the projects use in column and key names.
_UNITS = {"s": "s", "ms": "ms", "m": "m", "px": "px", "kmh": "km/h", "pct": "%", "deg": "°",
          "fps": "fps"}


def words(name: str) -> str:
    """A name as a label: ``queue_mean`` -> ``Queue mean``, ``time_s`` -> ``Time (s)``."""
    parts = [part for part in str(name).strip().split("_") if part]
    unit = ""
    if len(parts) > 1 and parts[-1].lower() in _UNITS:
        unit = f" ({_UNITS[parts.pop().lower()]})"
    text = " ".join(parts)
    return (text[:1].upper() + text[1:] if text else text) + unit


# ---------------------------------------------------------------------------------------
# HTML pieces
# ---------------------------------------------------------------------------------------

def esc(value: object) -> str:
    return html.escape(str(value), quote=True)


def cell_text(value: object) -> str:
    """A JSON value as the text of one table cell."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return format_number(value) if math.isfinite(value) else ""
    if isinstance(value, int):
        return str(value)
    if isinstance(value, str):
        return value
    if isinstance(value, Sequence) and all(_is_scalar(item) for item in value):
        shown = ", ".join(cell_text(item) for item in value[:MAX_LIST_ITEMS])
        more = len(value) - MAX_LIST_ITEMS
        return f"{shown}, ... ({more} more)" if more > 0 else shown
    return json.dumps(value, ensure_ascii=False)


def _is_scalar(value: object) -> bool:
    return value is None or isinstance(value, (str, int, float, bool))


def _is_short_list(value: object) -> bool:
    """A list of plain values, which fits in one cell (long ones are cut by ``cell_text``)."""
    return (isinstance(value, Sequence) and not isinstance(value, str)
            and all(_is_scalar(item) for item in value))


def _numeric(text: str) -> bool:
    return to_number(text.replace(",", "")) is not None


def html_table(columns: Sequence[str], rows: Sequence[Sequence[str]], *, total: int | None = None,
               source: str | None = None) -> str:
    """A table. ``total`` is the full number of rows when ``rows`` is only the first part."""
    numeric = [bool(rows) and all(_numeric(row[i]) for row in rows if i < len(row) and row[i])
               and any(i < len(row) and row[i] for row in rows) for i in range(len(columns))]
    head = "".join(f'<th{" class=num" if num else ""}>{esc(name)}</th>'
                   for name, num in zip(columns, numeric, strict=True))
    body = []
    for row in rows:
        cells = "".join(
            f'<td{" class=num" if numeric[i] else ""}>{esc(row[i] if i < len(row) else "")}</td>'
            for i in range(len(columns)))
        body.append(f"<tr>{cells}</tr>")
    note = ""
    if total is not None and total > len(rows):
        where = f" The file {esc(source)} has them all." if source else ""
        note = (f'<p class="note">The first {len(rows):,} of {total:,} rows.{where}</p>')
    return (f'<div class="scroll"><table><thead><tr>{head}</tr></thead>'
            f'<tbody>{"".join(body)}</tbody></table></div>{note}')


def key_value_table(pairs: Sequence[tuple[str, str]]) -> str:
    rows = "".join(f"<tr><th>{esc(key)}</th><td>{esc(value)}</td></tr>" for key, value in pairs)
    return f'<div class="scroll"><table class="kv"><tbody>{rows}</tbody></table></div>'


def render_value(key: str, value: object, level: int = 3, max_rows: int = MAX_ROWS) -> str:
    """One entry of the summary as HTML: a heading and the table that fits its shape."""
    heading = f"<h{level}>{esc(words(key))}</h{level}>"
    deeper = min(level + 1, 6)
    if isinstance(value, Mapping):
        if not value:
            return ""
        items = list(value.items())
        # A mapping of records with the same fields: one row per record.
        if all(isinstance(item, Mapping) and item for _, item in items):
            columns = list(dict.fromkeys(k for _, item in items for k in item))
            if all(_is_scalar(item.get(k)) or _is_short_list(item.get(k))
                   for _, item in items for k in columns):
                rows = [[str(name), *(cell_text(item.get(k)) for k in columns)]
                        for name, item in items]
                return heading + html_table(["", *columns], rows[:max_rows], total=len(rows))
        simple = [(k, v) for k, v in items if _is_scalar(v) or _is_short_list(v)]
        nested = [(k, v) for k, v in items if not (_is_scalar(v) or _is_short_list(v))]
        parts = [heading]
        if simple:
            parts.append(key_value_table([(words(k), cell_text(v)) for k, v in simple]))
        parts.extend(render_value(k, v, deeper, max_rows) for k, v in nested)
        return "".join(parts)
    if isinstance(value, Sequence) and not isinstance(value, str):
        if not value:
            return ""
        if all(isinstance(item, Mapping) for item in value):
            columns = list(dict.fromkeys(k for item in value for k in item))
            rows = [[cell_text(item.get(k)) for k in columns] for item in value]
            return heading + html_table(columns, rows[:max_rows], total=len(rows))
        return heading + f"<p>{esc(cell_text(value))}</p>"
    return heading + f"<p>{esc(cell_text(value))}</p>"


def summary_html(summary: Mapping[str, Any], max_rows: int = MAX_ROWS) -> str:
    """The summary without the run's facts: top-level values first, then one block per entry."""
    rest = {key: value for key, value in summary.items() if key not in _FACT_KEYS}
    simple = [(k, v) for k, v in rest.items() if _is_scalar(v) or _is_short_list(v)]
    parts = []
    if simple:
        parts.append(key_value_table([(words(k), cell_text(v)) for k, v in simple]))
    parts.extend(render_value(k, v, 3, max_rows) for k, v in rest.items()
                 if not (_is_scalar(v) or _is_short_list(v)))
    return "".join(parts)


def run_facts(summary: Mapping[str, Any]) -> list[tuple[str, str]]:
    """The few facts every run has, as (label, value): source, video, frames, speed, model."""
    facts: list[tuple[str, str]] = []
    if _is_scalar(summary.get("source")) and summary.get("source"):
        facts.append(("Source", str(summary["source"])))
    video = summary.get("video")
    size = ([to_number(video.get(key)) for key in ("width", "height")]
            if isinstance(video, Mapping) else [None, None])
    if size[0] and size[1]:
        text = f"{int(size[0])} × {int(size[1])}"
        fps = to_number(video.get("fps"))
        if fps:
            text += f" at {format_number(fps)} fps"
        facts.append(("Video", text))
    frames = to_number(summary.get("frames_processed"))
    if frames is not None:
        text = f"{int(frames):,}"
        fps = to_number(video.get("fps")) if isinstance(video, Mapping) else None
        skipped = to_number(summary.get("frames_skipped")) or 0  # live sources skip frames
        if skipped:
            text += f" of {int(frames + skipped):,}"
        if fps:
            text += f" ({format_number(round((frames + skipped) / fps, 1))} s)"
        facts.append(("Frames processed", text))
    speed = to_number(summary.get("processing_fps"))
    if speed is not None:
        facts.append(("Processing speed", f"{format_number(round(speed, 1))} fps"))
    model = summary.get("model")
    if isinstance(model, Mapping) and model.get("weights"):
        text = str(model["weights"])
        if model.get("device"):
            text += f' on {model["device"]}'
        facts.append(("Model", text))
    return facts


# ---------------------------------------------------------------------------------------
# Charts: one measure per chart, drawn as SVG
# ---------------------------------------------------------------------------------------

def line_chart_svg(points: Sequence[tuple[float, float]], *, title: str, x_label: str,
                   width: int = 520, height: int = 200) -> str:
    """One measure over time as an SVG line chart with its own y-axis.

    A single series, so no legend: the title says what is plotted. The points are also put
    on the element as JSON so that the page's script can show the value under the pointer.
    """
    points = [(float(x), float(y)) for x, y in points]
    if len(points) < 2:
        return ""
    left, right, top, bottom = 52, 14, 12, 34
    plot_w, plot_h = width - left - right, height - top - bottom
    x_end, y_end = width - right, top + plot_h
    xs = [x for x, _ in points]
    ys = [y for _, y in points]
    y_ticks = nice_ticks(min(ys), max(ys))
    y_low, y_high = y_ticks[0], y_ticks[-1]
    x_low, x_high = xs[0], xs[-1]
    x_span = (x_high - x_low) or 1.0
    y_span = (y_high - y_low) or 1.0

    def px(x: float) -> float:
        return left + (x - x_low) / x_span * plot_w

    def py(y: float) -> float:
        return top + (1 - (y - y_low) / y_span) * plot_h

    grid = "".join(
        f'<line class="grid" x1="{left}" x2="{x_end}" y1="{py(t):.1f}" y2="{py(t):.1f}"/>'
        f'<text class="tick" x="{left - 8}" y="{py(t) + 4:.1f}" text-anchor="end">'
        f"{esc(format_number(t))}</text>" for t in y_ticks)
    x_ticks = [t for t in nice_ticks(x_low, x_high, 5) if x_low <= t <= x_high]
    x_axis = "".join(
        f'<text class="tick" x="{px(t):.1f}" y="{y_end + 16}" text-anchor="middle">'
        f"{esc(format_number(t))}</text>" for t in x_ticks)
    path = " ".join(f"{px(x):.1f},{py(y):.1f}" for x, y in points)
    end_x, end_y = points[-1]
    data = json.dumps({"x": xs, "y": ys, "xl": x_low, "xh": x_high, "yl": y_low, "yh": y_high,
                       "box": [left, top, plot_w, plot_h]}, separators=(",", ":"))
    label = f"{title} over {x_label}: from {format_number(ys[0])} to {format_number(ys[-1])}, " \
            f"lowest {format_number(min(ys))}, highest {format_number(max(ys))}"
    return (
        f'<figure class="chart"><figcaption>{esc(title)}</figcaption>'
        f'<svg viewBox="0 0 {width} {height}" role="img" tabindex="0" aria-label="{esc(label)}" '
        f'data-series="{esc(data)}" data-name="{esc(title)}" data-x="{esc(x_label)}">'
        f"{grid}"
        f'<line class="axis" x1="{left}" x2="{x_end}" y1="{y_end}" y2="{y_end}"/>'
        f"{x_axis}"
        f'<text class="tick" x="{x_end}" y="{height - 4}" text-anchor="end">'
        f"{esc(x_label)}</text>"
        f'<polyline class="line" points="{path}"/>'
        f'<circle class="dot" cx="{px(end_x):.1f}" cy="{py(end_y):.1f}" r="4"/>'
        f'<line class="cross" y1="{top}" y2="{y_end}" x1="0" x2="0" visibility="hidden"/>'
        f'<circle class="dot hover" r="4" cx="0" cy="0" visibility="hidden"/>'
        f"</svg></figure>"
    )


def charts_html(table: Table) -> str:
    """Small multiples for a table over time: one chart, with its own axis, per numeric column."""
    if len(table.rows) < MIN_CHART_ROWS:
        return ""
    time = time_column(table)
    if time is None:
        return ""
    times = [to_number(cell) for cell in table.column(time)]
    charts = []
    for name in chart_columns(table, time):
        values = [to_number(cell) for cell in table.column(name)]
        points = [(t, v) for t, v in zip(times, values, strict=True)
                  if t is not None and v is not None]
        charts.append(line_chart_svg(thin(points), title=words(name), x_label=words(time)))
    charts = [chart for chart in charts if chart]
    return f'<div class="charts">{"".join(charts)}</div>' if charts else ""


# ---------------------------------------------------------------------------------------
# The page
# ---------------------------------------------------------------------------------------

_STYLE = """
:root{color-scheme:light;--page:#f9f9f9;--surface:#ffffff;--ink:#191919;--ink2:#666666;
--grid:#e7e7e7;--axis:#c2c2c2;--border:rgba(11,11,11,0.10);--series:#257de0;--head:#f3f3f3}
@media (prefers-color-scheme:dark){:root{color-scheme:dark;--page:#0b0b0b;--surface:#191919;
--ink:#efefef;--ink2:#9c9c9c;--grid:#303030;--axis:#474747;--border:rgba(255,255,255,0.10);
--series:#338ced;--head:#222222}}
*{box-sizing:border-box}
body{margin:0;background:var(--page);color:var(--ink);
font:15px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif}
main{max-width:1120px;margin:0 auto;padding:28px 20px 56px}
h1{font-size:26px;margin:0 0 4px}h2{font-size:19px;margin:36px 0 12px}
h3{font-size:15px;margin:22px 0 8px}h4,h5,h6{font-size:14px;margin:16px 0 6px;color:var(--ink2)}
p{margin:6px 0}.sub,.note,footer{color:var(--ink2);font-size:13px}
a{color:inherit}
.facts{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px;margin:20px 0}
.fact{background:var(--surface);border:1px solid var(--border);border-radius:8px;padding:12px 14px}
.fact .label{color:var(--ink2);font-size:12px}.fact .value{font-size:17px;font-weight:600;
overflow-wrap:anywhere}
video,img.result{display:block;max-width:100%;border-radius:8px;border:1px solid var(--border);
background:#000}
img.result{background:var(--surface)}
.scroll{overflow-x:auto;background:var(--surface);border:1px solid var(--border);border-radius:8px}
table{border-collapse:collapse;width:100%;font-size:13px}
th,td{padding:6px 10px;text-align:left;border-bottom:1px solid var(--grid);white-space:nowrap}
tbody tr:last-child th,tbody tr:last-child td{border-bottom:0}
thead th{background:var(--head);font-weight:600;position:sticky;top:0}
td.num,th.num{text-align:right;font-variant-numeric:tabular-nums}
table.kv th{font-weight:400;color:var(--ink2);width:1%;padding-right:24px}
table.kv td{white-space:normal;overflow-wrap:anywhere}
.charts{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:12px;
margin:0 0 12px}
figure.chart{margin:0;background:var(--surface);border:1px solid var(--border);border-radius:8px;
padding:12px 12px 6px;position:relative}
figcaption{font-size:13px;font-weight:600;margin:0 0 4px 4px}
svg{display:block;width:100%;height:auto;overflow:visible}
svg:focus-visible{outline:2px solid var(--series);outline-offset:2px;border-radius:4px}
.grid{stroke:var(--grid);stroke-width:1}.axis,.cross{stroke:var(--axis);stroke-width:1}
.tick{fill:var(--ink2);font-size:11px;font-variant-numeric:tabular-nums}
.line{fill:none;stroke:var(--series);stroke-width:2;stroke-linejoin:round;stroke-linecap:round}
.dot{fill:var(--series);stroke:var(--surface);stroke-width:2}
.tip{position:absolute;pointer-events:none;background:var(--surface);border:1px solid var(--border);
border-radius:6px;padding:5px 9px;font-size:12px;box-shadow:0 2px 10px rgba(0,0,0,.14);
white-space:nowrap;transform:translate(-50%,-100%)}
.tip b{font-size:13px;margin-right:6px}.tip span{color:var(--ink2)}
details{margin:8px 0}summary{cursor:pointer;color:var(--ink2);font-size:13px;margin-bottom:8px}
ul.files{padding-left:18px;margin:6px 0}footer{margin-top:44px;border-top:1px solid var(--grid);
padding-top:14px}
"""

# Hover and keyboard read-out for the charts. Text goes in with textContent only.
_SCRIPT = """
(function(){
function fmt(v){var a=Math.abs(v);var d=a>=1000?0:a>=100?1:a>=1?2:3;
  return v.toLocaleString('en-US',{maximumFractionDigits:d});}
document.querySelectorAll('svg[data-series]').forEach(function(svg){
  var s=JSON.parse(svg.getAttribute('data-series')),box=s.box,fig=svg.parentNode;
  var cross=svg.querySelector('.cross'),dot=svg.querySelector('.dot.hover');
  var tip=document.createElement('div');tip.className='tip';tip.hidden=true;
  var val=document.createElement('b'),lab=document.createElement('span');
  tip.appendChild(val);tip.appendChild(lab);fig.appendChild(tip);
  var at=-1;
  function show(i){
    at=Math.max(0,Math.min(s.x.length-1,i));
    var x=box[0]+(s.x[at]-s.xl)/((s.xh-s.xl)||1)*box[2];
    var y=box[1]+(1-(s.y[at]-s.yl)/((s.yh-s.yl)||1))*box[3];
    cross.setAttribute('x1',x);cross.setAttribute('x2',x);cross.setAttribute('visibility','visible');
    dot.setAttribute('cx',x);dot.setAttribute('cy',y);dot.setAttribute('visibility','visible');
    val.textContent=fmt(s.y[at]);
    lab.textContent=svg.getAttribute('data-name')+' - '+svg.getAttribute('data-x')+' '+fmt(s.x[at]);
    var r=svg.getBoundingClientRect(),f=fig.getBoundingClientRect();
    var k=r.width/svg.viewBox.baseVal.width;
    tip.style.left=Math.max(70,Math.min(f.width-70,r.left-f.left+x*k))+'px';
    tip.style.top=(r.top-f.top+y*k-10)+'px';tip.hidden=false;
  }
  function hide(){cross.setAttribute('visibility','hidden');dot.setAttribute('visibility','hidden');
    tip.hidden=true;at=-1;}
  svg.addEventListener('pointermove',function(e){
    var r=svg.getBoundingClientRect(),k=svg.viewBox.baseVal.width/r.width;
    var x=s.xl+((e.clientX-r.left)*k-box[0])/box[2]*(s.xh-s.xl),best=0,d=Infinity;
    for(var i=0;i<s.x.length;i++){var c=Math.abs(s.x[i]-x);if(c<d){d=c;best=i;}}
    show(best);});
  svg.addEventListener('pointerleave',hide);svg.addEventListener('blur',hide);
  svg.addEventListener('focus',function(){show(s.x.length-1);});
  svg.addEventListener('keydown',function(e){
    if(e.key==='ArrowLeft'){show((at<0?s.x.length:at)-1);e.preventDefault();}
    else if(e.key==='ArrowRight'){show(at+1);e.preventDefault();}
    else if(e.key==='Escape'){hide();}});
});})();
"""


def _data_uri(path: Path, mime: str) -> str:
    return f"data:{mime};base64,{base64.b64encode(path.read_bytes()).decode('ascii')}"


def _link(path: Path, base: Path) -> str:
    """A relative URL from the report's folder to ``path`` (absolute when there is none, as
    for a file on another Windows drive)."""
    try:
        relative = os.path.relpath(path, base).replace(os.sep, "/")
    except ValueError:
        return Path(path).resolve().as_uri()
    return urllib.parse.quote(relative)


def _size(count: int) -> str:
    if count >= 1024 * 1024:
        return f"{count / 1024 / 1024:.1f} MB"
    if count >= 1024:
        return f"{count / 1024:.0f} KB"
    return f"{count} B"


def build_report(run: Run, *, title: str | None = None, video: VideoMode = "auto",
                 max_rows: int = MAX_ROWS, base: Path | None = None,
                 generated: dt.datetime | None = None) -> str:
    """The HTML page for one run.

    ``base`` is the folder the page will be saved in; links to files that are not embedded
    are written relative to it. ``video`` says whether the annotated video is embedded in
    the page (one file to send, but large), linked (the page must travel with the video),
    or left out; ``auto`` embeds it up to 16 MB.
    """
    if video not in ("auto", "embed", "link", "none"):
        raise ValueError(f"video must be auto, embed, link or none, not {video!r}")
    base = Path(base) if base is not None else run.folder
    summary: dict[str, Any] = {}
    if run.summary is not None:
        loaded = json.loads(run.summary.read_text(encoding="utf-8"))
        if isinstance(loaded, Mapping):
            summary = dict(loaded)
    title = title or f"{words(run.folder.name.replace('-', ' '))} - results"
    generated = generated or dt.datetime.now()

    parts = [f"<h1>{esc(title)}</h1>",
             f'<p class="sub">Run "{esc(run.stem)}" in {esc(run.folder.name)}/ - report made on '
             f'{generated:%Y-%m-%d %H:%M}</p>']
    facts = run_facts(summary)
    if facts:
        tiles = "".join(f'<div class="fact"><div class="label">{esc(label)}</div>'
                        f'<div class="value">{esc(value)}</div></div>' for label, value in facts)
        parts.append(f'<div class="facts">{tiles}</div>')

    if run.video is not None and video != "none":
        size = run.video.stat().st_size
        embed = video == "embed" or (video == "auto" and size <= EMBED_VIDEO_BYTES)
        source = _data_uri(run.video, "video/mp4") if embed else _link(run.video, base)
        parts.append("<h2>Annotated video</h2>"
                     f'<video controls preload="metadata" src="{esc(source)}"></video>')
        if not embed:
            parts.append(f'<p class="note">The video ({_size(size)}) is not inside this page: '
                         f"keep {esc(run.video.name)} beside it, or make the report with "
                         "<code>--video embed</code>.</p>")

    body = summary_html(summary, max_rows)
    if body:
        parts.append(f"<h2>Summary</h2>{body}")

    for path in run.tables:
        table = read_table(path)
        if not table.columns:
            continue
        name = path.name[len(run.stem) + 1:] if path.name.startswith(run.stem + "_") else path.name
        label = words(Path(name).stem)
        parts.append(f"<h2>{esc('Summary table' if label == 'Summary' else label)}</h2>")
        charts = charts_html(table)
        rows_html = html_table(table.columns, table.rows[:max_rows], total=len(table.rows),
                               source=path.name)
        if charts:
            # The table is the charts' table view: every plotted value can be read in it.
            parts.append(charts)
            parts.append(f"<details><summary>The numbers ({len(table.rows):,} rows)</summary>"
                         f"{rows_html}</details>")
        else:
            parts.append(rows_html)

    if run.images:
        parts.append("<h2>Images</h2>")
        for path in run.images:
            mime = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
            small = path.stat().st_size <= EMBED_IMAGE_BYTES
            source = _data_uri(path, mime) if small else _link(path, base)
            parts.append(f"<h3>{esc(path.name)}</h3>"
                         f'<img class="result" alt="{esc(path.name)}" src="{esc(source)}">')

    files = "".join(f'<li><a href="{esc(_link(path, base))}">{esc(path.name)}</a> '
                    f'<span class="note">{_size(path.stat().st_size)}</span></li>'
                    for path in run.files)
    parts.append(f'<h2>Files</h2><ul class="files">{files}</ul>'
                 '<p class="note">The links work while this page stays in or beside the output '
                 "folder.</p>")
    parts.append("<footer>Made with visionforge (<code>python -m core.report</code>). The "
                 "annotated video and the images derive from the source video and follow its "
                 "licence; the numbers are what the model saw, not a count checked by a "
                 "person.</footer>")

    script = f"<script>{_SCRIPT}</script>" if 'data-series="' in "".join(parts) else ""
    return ("<!DOCTYPE html>\n"
            '<html lang="en"><head><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width, initial-scale=1">'
            f"<title>{esc(title)}</title><style>{_STYLE}</style></head>"
            f'<body><main>{"".join(parts)}</main>{script}</body></html>\n')


def write_report(folder: str | Path, out: str | Path | None = None, *, stem: str | None = None,
                 title: str | None = None, video: VideoMode = "auto",
                 max_rows: int = MAX_ROWS) -> Path:
    """Write the report for a run in ``folder`` and return its path.

    The newest run is used unless ``stem`` names one. The default target is
    ``<folder>/<stem>_report.html``.
    """
    runs = find_runs(folder)
    if not runs:
        raise FileNotFoundError(
            f"No run found in {folder}: expected a *{SUMMARY_SUFFIX} or *{VIDEO_SUFFIX} file. "
            "Run the project first.")
    if stem is None:
        run = runs[0]
    else:
        matches = [run for run in runs if run.stem == stem]
        if not matches:
            known = ", ".join(run.stem for run in runs)
            raise FileNotFoundError(f"No run called {stem!r} in {folder} (found: {known})")
        run = matches[0]
    target = Path(out) if out is not None else run.folder / f"{run.stem}_report.html"
    target.parent.mkdir(parents=True, exist_ok=True)
    page = build_report(run, title=title, video=video, max_rows=max_rows,
                        base=target.resolve().parent)
    target.write_bytes(page.encode("utf-8"))
    return target


def project_output_dir(project: str) -> Path:
    """The output folder a project's ``config.yaml`` names (relative to the project folder)."""
    import yaml

    from core.projects import PROJECTS_DIR

    folder = PROJECTS_DIR / project
    config = yaml.safe_load((folder / "config.yaml").read_text(encoding="utf-8")) or {}
    return (folder / str(config.get("output_dir", f"../../outputs/{project}"))).resolve()


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m core.report", description=__doc__.splitlines()[0],
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("folder", nargs="?",
                        help="output folder of a run, e.g. outputs/vehicle-counting")
    parser.add_argument("--project", help="use this project's default output folder instead")
    parser.add_argument("--stem", help="which run of the folder (default: the newest)")
    parser.add_argument("--out",
                        help="where to write the page (default: <folder>/<stem>_report.html)")
    parser.add_argument("--title", help="heading of the page")
    parser.add_argument("--video", choices=["auto", "embed", "link", "none"], default="auto",
                        help="embed the annotated video in the page, link to it, or leave it out; "
                             "auto embeds up to 16 MB")
    parser.add_argument("--max-rows", type=int, default=MAX_ROWS,
                        help="rows shown per table (the CSV files keep all of them)")
    args = parser.parse_args(argv)
    if bool(args.folder) == bool(args.project):
        parser.error("give an output folder or --project NAME (one of the two)")
    title = args.title
    if args.project:
        from core.projects import list_projects, project_title

        if args.project not in list_projects():
            known = ", ".join(list_projects())
            parser.error(f"unknown project {args.project!r}; choose from: {known}")
        folder = project_output_dir(args.project)
        title = title or f"{project_title(args.project)} - results"
    else:
        folder = Path(args.folder)
    try:
        target = write_report(folder, args.out, stem=args.stem, title=title, video=args.video,
                              max_rows=args.max_rows)
    except FileNotFoundError as error:
        parser.exit(1, f"{error}\n")
    print(f"report  {target}  ({_size(target.stat().st_size)})")


if __name__ == "__main__":
    main()
