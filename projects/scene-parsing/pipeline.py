"""Scene parsing: label every pixel (road, building, vegetation, sky ...) -> shares over time.

The model wrapper lives in ``semantic_model.py`` and the model-free maths in ``logic.py``; this
file wires them together and decides what the result looks like.
"""

from __future__ import annotations

import colorsys
from pathlib import Path

import cv2
import numpy as np
from logic import (
    class_shares,
    colour_lut,
    colour_overlay,
    flicker,
    format_clock,
    group_shares,
    hex_to_bgr,
    moving_average,
    region_mask,
    render_chart,
    resolve_groups,
    series_stats,
    time_bins,
)
from pydantic import Field, field_validator
from semantic_model import SceneParser, SemanticParser

from core.annotate import FONT, WHITE, draw_panel, text_scale
from core.config import PolygonConfig, ProjectConfig, StrictModel
from core.runner import write_table
from core.video import VideoInfo

# The official Cityscapes colours, so the overlay reads like every Cityscapes figure.
CITYSCAPES_COLOURS = {
    "road": "#804080", "sidewalk": "#f423e8", "building": "#464646", "wall": "#66669c",
    "fence": "#be9999", "pole": "#999999", "traffic light": "#faaa1e",
    "traffic sign": "#dcdc00", "vegetation": "#6b8e23", "terrain": "#98fb98",
    "sky": "#4682b4", "person": "#dc143c", "rider": "#ff0000", "car": "#00008e",
    "truck": "#000046", "bus": "#003c64", "train": "#005064", "motorcycle": "#0000e6",
    "bicycle": "#770b20",
}


def _check_hex(value: str) -> str:
    hex_to_bgr(value)  # raises ValueError for anything that is not "#rrggbb"
    return value


class GroupConfig(StrictModel):
    """A named group of classes whose shares are added up (``green = vegetation + terrain``)."""

    classes: list[str] = Field(min_length=1)
    color: str | None = None
    """Colour of the group's line in the chart (``#rrggbb``); ``null`` picks one."""

    @field_validator("color")
    @classmethod
    def _check_color(cls, value: str | None) -> str | None:
        return None if value is None else _check_hex(value)


class OverlayConfig(StrictModel):
    """How the class map is drawn on the video."""

    opacity: float = Field(0.5, ge=0.0, le=1.0)
    show_legend: bool = True
    """A strip at the bottom of the frame with the colour of every class."""
    colors: dict[str, str] = Field(default_factory=dict)
    """Per-class colour overrides (``{car: "#ff8800"}``); the rest use the Cityscapes colours."""

    @field_validator("colors")
    @classmethod
    def _check_colors(cls, value: dict[str, str]) -> dict[str, str]:
        for colour in value.values():
            _check_hex(colour)
        return value


class SceneParsingConfig(ProjectConfig):
    """``config.yaml`` schema: the shared project fields plus groups, bins and ignore regions."""

    ignore_regions: list[PolygonConfig] = Field(default_factory=list)
    """Parts of the frame left out of every share (the car's dashboard, a sticker on the
    windscreen, a timestamp); ``[]`` or ``null`` analyses the whole frame."""
    groups: dict[str, GroupConfig] = Field(min_length=1)
    bin_seconds: float = Field(2.0, gt=0)
    """Length of one time bin of the timeline CSV, in seconds."""
    smoothing_seconds: float = Field(0.0, ge=0)
    """Centred moving average applied to the per-frame series before taking minimum, maximum
    and drawing the chart (0 = off). Means and time bins always use the raw values."""
    overlay: OverlayConfig = Field(default_factory=OverlayConfig)

    @field_validator("ignore_regions", mode="before")
    @classmethod
    def _null_means_none(cls, value):
        return [] if value is None else value


def _fallback_colour(index: int, value: float = 0.95) -> str:
    """A distinct colour for the ``index``-th class or group (golden-ratio hues)."""
    red, green, blue = colorsys.hsv_to_rgb((index * 0.618034) % 1.0, 0.75, value)
    return f"#{round(red * 255):02x}{round(green * 255):02x}{round(blue * 255):02x}"


def class_colours(class_names: dict[int, str], overrides: dict[str, str]) -> list[str]:
    """Hex colour of every class id ``0 .. max id``: override, Cityscapes, or a generated one."""
    count = max(class_names, default=-1) + 1
    lowered = {name.lower(): colour for name, colour in overrides.items()}
    colours = []
    for class_id in range(count):
        name = class_names.get(class_id, str(class_id)).lower()
        colours.append(lowered.get(name) or CITYSCAPES_COLOURS.get(name)
                       or _fallback_colour(class_id))
    return colours


def pct(value: float | None) -> float | None:
    return None if value is None else round(100.0 * value, 2)


class SceneParsingPipeline:
    """Implements ``core.runner.FramePipeline`` (with ``finish`` for the timeline and chart)."""

    def __init__(self, config: SceneParsingConfig, parser: SceneParser | None = None) -> None:
        self.config = config
        self.parser = parser or SemanticParser(config.model)
        self.class_names = dict(sorted(self.parser.class_names.items()))
        self.num_classes = max(self.class_names) + 1
        self.groups = resolve_groups(
            {name: group.classes for name, group in config.groups.items()}, self.class_names)
        self.group_colours = {
            name: hex_to_bgr(group.color or _fallback_colour(position, value=0.75))
            for position, (name, group) in enumerate(config.groups.items())}
        colours = class_colours(self.class_names, config.overlay.colors)
        self.colours_bgr = [hex_to_bgr(colour) for colour in colours]
        self.lut = colour_lut(self.colours_bgr)
        self.group_of = {class_id: name for name, ids in self.groups.items() for class_id in ids}

    # -- FramePipeline -------------------------------------------------------------------

    def start(self, info: VideoInfo) -> None:
        self.info = info
        self.ignore_px = [region.to_pixels(info.width, info.height)
                          for region in self.config.ignore_regions]
        mask = region_mask(self.ignore_px, info.width, info.height)
        self.ignore_share = float(mask.mean())
        if self.ignore_share >= 1.0:
            raise ValueError("The ignore regions cover the whole frame: nothing left to analyse.")
        self.ignore = mask if self.ignore_px else None  # None: skip the masking work
        self.times: list[float] = []
        self.shares: list[np.ndarray] = []
        self._running_sum = np.zeros(self.num_classes)

    def process(self, frame: np.ndarray, index: int) -> np.ndarray:
        class_map = self.parser.predict(frame)
        if class_map.shape != frame.shape[:2]:
            raise ValueError(f"The model returned a {class_map.shape} class map for a "
                             f"{frame.shape[:2]} frame.")
        shares = class_shares(class_map, self.num_classes, self.ignore)
        self.times.append(index / self.info.fps)
        self.shares.append(shares)
        self._running_sum += shares

        scene = colour_overlay(frame, class_map, self.lut, opacity=self.config.overlay.opacity,
                               num_classes=self.num_classes, skip=self.ignore)
        if self.ignore is not None:
            self._draw_ignore_regions(scene)
        if self.config.overlay.show_legend:
            self._draw_legend(scene)
        now = group_shares(shares, self.groups)
        mean = group_shares(self._running_sum / len(self.shares), self.groups)
        rows = [[name, f"{100 * now[name]:.1f}%", f"{100 * mean[name]:.1f}%"]
                for name in self.groups]
        draw_panel(scene, rows, title="Share of view", header=["group", "now", "mean"])
        return scene

    def table(self) -> list[dict]:
        """One row per class: its group, mean, minimum and maximum share (percent)."""
        values = self._matrix()
        smoothed = self._smoothed(values)
        rows = []
        for class_id, name in self.class_names.items():
            stats = series_stats(smoothed[:, class_id], self.times)
            rows.append({
                "class": name,
                "group": self.group_of.get(class_id, ""),
                "mean_pct": pct(float(values[:, class_id].mean()) if len(values) else None),
                "min_pct": pct(stats["min"]),
                "max_pct": pct(stats["max"]),
            })
        return rows

    def summary(self) -> dict:
        values = self._matrix()
        smoothed = self._smoothed(values)
        group_values = self._group_matrix(values)
        group_smoothed = self._group_matrix(smoothed)
        groups = {}
        for position, (name, ids) in enumerate(self.groups.items()):
            stats = series_stats(group_smoothed[:, position], self.times)
            groups[name] = {
                "classes": [self.class_names[i] for i in ids],
                "mean_pct": pct(float(group_values[:, position].mean()) if len(values)
                                else None),
                "min_pct": pct(stats["min"]),
                "min_time_s": _round(stats["min_time_s"]),
                "max_pct": pct(stats["max"]),
                "max_time_s": _round(stats["max_time_s"]),
                "flicker_pct_per_frame": round(100 * flicker(group_values[:, position]), 3),
            }
        classes = {row["class"]: {key: row[key] for key in ("mean_pct", "min_pct", "max_pct")}
                   for row in self.table()}
        headline = {key: groups[name]["mean_pct"]
                    for key, name in (("green_view_index_pct", "green"), ("sky_view_pct", "sky"),
                                      ("road_pct", "road")) if name in groups}
        model = self.config.model
        return {
            "model": {"weights": model.weights, "imgsz": model.imgsz,
                      "device": self.parser.device, "classes": len(self.class_names)},
            "frames_analysed": len(self.times),
            "duration_s": round(self._duration(), 3),
            "shares_of": "analysed pixels (the frame minus the ignore regions)",
            "ignore_regions": {
                "share_of_frame_pct": pct(self.ignore_share),
                "regions": [{"name": region.name, "points": [list(p) for p in region.points],
                             "units": region.units} for region in self.config.ignore_regions],
            },
            "unlabelled_pct": pct(float(1 - values.sum(axis=1).mean()) if len(values)
                                  else None),
            "smoothing_seconds": self.config.smoothing_seconds,
            "bin_seconds": self.config.bin_seconds,
            "headline": headline,
            "groups": groups,
            "classes": classes,
        }

    # -- extras --------------------------------------------------------------------------

    def finish(self, output_dir: Path, stem: str) -> dict[str, Path]:
        """This project's extra outputs: the per-time-bin table and the chart."""
        output_dir = Path(output_dir)
        timeline = write_table(output_dir / f"{stem}_timeline.csv", self.timeline())
        chart = output_dir / f"{stem}_chart.png"
        if not cv2.imwrite(str(chart), self.render_chart()):
            raise OSError(f"Could not write {chart}")
        return {"timeline": timeline, "chart": chart}

    def timeline(self) -> list[dict]:
        """One row per time bin: the mean share of every group and every class (percent)."""
        values = self._matrix()
        class_columns = values[:, list(self.class_names)]  # ids need not be 0..N-1
        columns = np.hstack([self._group_matrix(values), class_columns])
        # Prefixed, so a group and a class with the same name ("sky") get separate columns.
        keys = [f"group_{name}_pct" for name in self.groups]
        keys += [f"class_{name}_pct" for name in self.class_names.values()]
        keys = [key.replace(" ", "_") for key in keys]
        rows = []
        for row in time_bins(self.times, columns, self.config.bin_seconds, self._duration()):
            entry = {"time": f"{format_clock(row['start_s'])}-{format_clock(row['end_s'])}",
                     "start_s": row["start_s"], "end_s": row["end_s"], "frames": row["frames"]}
            for position, key in enumerate(keys):
                entry[key] = None if row["mean"] is None else pct(float(row["mean"][position]))
            rows.append(entry)
        return rows

    def render_chart(self) -> np.ndarray:
        """Group shares over time as a BGR line chart."""
        group_values = self._group_matrix(self._smoothed(self._matrix()))
        series = {name: 100 * group_values[:, position]
                  for position, name in enumerate(self.groups)}
        smoothing = self.config.smoothing_seconds
        title = "Share of the view by group" + (
            f" ({smoothing:g} s moving average)" if smoothing > 0 else " (per frame)")
        return render_chart(self.times, series, self.group_colours, title=title)

    # -- helpers -------------------------------------------------------------------------

    def _matrix(self) -> np.ndarray:
        if not self.shares:
            return np.zeros((0, self.num_classes))
        return np.vstack(self.shares)

    def _group_matrix(self, values: np.ndarray) -> np.ndarray:
        if len(values) == 0:
            return np.zeros((0, len(self.groups)))
        return np.stack([values[:, ids].sum(axis=1) if ids else np.zeros(len(values))
                         for ids in self.groups.values()], axis=1)

    def _smoothed(self, values: np.ndarray) -> np.ndarray:
        window = round(self.config.smoothing_seconds * self.info.fps)
        return moving_average(values, window) if window > 1 else values

    def _duration(self) -> float:
        """Seconds covered by the analysed frames (up to the end of the last one)."""
        return (self.times[-1] + 1 / self.info.fps) if self.times else 0.0

    def _draw_ignore_regions(self, scene: np.ndarray) -> None:
        region = scene[self.ignore]
        scene[self.ignore] = (region * 0.45).astype(np.uint8)  # darkened: not analysed
        thickness = max(1, round(min(scene.shape[:2]) / 360))
        polygons = [polygon.reshape(-1, 1, 2) for polygon in self.ignore_px]
        cv2.polylines(scene, polygons, True, (200, 200, 200), thickness, cv2.LINE_AA)

    def _draw_legend(self, scene: np.ndarray) -> None:
        """Two rows of colour swatches and class names along the bottom of the frame."""
        height, width = scene.shape[:2]
        scale = text_scale(scene) * 0.75
        thickness = max(1, round(scale * 1.6))
        names = list(self.class_names.items())
        per_row = (len(names) + 1) // 2
        (_, text_h), _ = cv2.getTextSize("Ag", FONT, scale, thickness)
        pad = max(4, round(text_h * 0.6))
        row_h = text_h + 2 * pad
        cell_w = width // per_row
        top = height - 2 * row_h
        strip = scene[top:height]
        cv2.addWeighted(np.zeros_like(strip), 0.6, strip, 0.4, 0, dst=strip)
        swatch = text_h + 2
        for position, (class_id, name) in enumerate(names):
            row, column = divmod(position, per_row)
            x = column * cell_w + pad
            y = top + row * row_h + pad
            colour = self.colours_bgr[class_id]
            cv2.rectangle(scene, (x, y), (x + swatch, y + swatch), colour, -1)
            cv2.rectangle(scene, (x, y), (x + swatch, y + swatch), WHITE, 1)
            label = name
            max_w = cell_w - swatch - 3 * pad
            while label and cv2.getTextSize(label, FONT, scale, thickness)[0][0] > max_w:
                label = label[:-1]
            cv2.putText(scene, label, (x + swatch + pad, y + text_h), FONT, scale, WHITE,
                        thickness, cv2.LINE_AA)


def _round(value: float | None) -> float | None:
    return None if value is None else round(value, 2)
