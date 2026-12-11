"""Zone dwell time: segment people -> track -> who stands in which zone, and for how long.

Everything heavy lives in ``core``; the numbers are decided in ``logic.py``. This file wires
the blocks together and decides what the output video looks like.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

import cv2
import numpy as np
import supervision as sv
import yaml
from logic import ANCHORS, DwellAnalytics
from pydantic import Field, TypeAdapter, field_validator

from core.annotate import (
    BLACK,
    FONT,
    WHITE,
    PanelAnchor,
    SceneAnnotator,
    draw_panel,
    draw_polygon,
    text_scale,
)
from core.config import AnchorName, PolygonConfig, ProjectConfig, StrictModel
from core.models import Segmenter, build_segmenter
from core.tracking import Tracker
from core.video import VideoInfo

# Zone colours, as indices into supervision's default palette (the palette the mask and label
# annotators use), so a zone outline and the masks of the people standing in it match.
# Dark enough for the white label text drawn on them.
ZONE_PALETTE_INDICES = (3, 9, 18, 15, 1, 11, 5, 0)
OUTSIDE_PALETTE_INDEX = 13  # navy: people who are in no zone
PALETTE = sv.ColorPalette.DEFAULT


class DwellConfig(StrictModel):
    """How membership and visits are decided (see ``logic.py``)."""

    anchor: AnchorName = "bottom_center"
    """Box point tested against the zones; the feet for people seen from the side."""
    grace_seconds: float = Field(1.0, ge=0.0)
    """A gap up to this long (dropout, brief step out) does not split a visit."""
    min_dwell_seconds: float = Field(1.0, ge=0.0)
    """Shorter stays are pass-throughs: not reported as visits or visitors."""


class ZoneDwellConfig(ProjectConfig):
    """``config.yaml`` schema: the shared project fields plus the zones."""

    zones: list[PolygonConfig] = Field(min_length=1)
    dwell: DwellConfig = Field(default_factory=DwellConfig)
    panel: PanelAnchor = "bottom-left"
    """Corner of the statistics panel (top-left, top-right, bottom-left, bottom-right)."""

    @field_validator("zones")
    @classmethod
    def _unique_names(cls, zones: list[PolygonConfig]) -> list[PolygonConfig]:
        names = [zone.name for zone in zones]
        duplicates = sorted({name for name in names if names.count(name) > 1})
        if duplicates:
            raise ValueError(f"zone names must be unique; repeated: {duplicates}")
        return zones


_ZONES = TypeAdapter(list[PolygonConfig])


def parse_zones(text: str) -> list[PolygonConfig]:
    """Read zones from YAML or JSON text: a list of zones, or a mapping with a ``zones`` key.

    Raises ``ValueError`` (pydantic's ``ValidationError`` is one) with a readable message.
    """
    try:
        data: Any = yaml.safe_load(text)  # JSON is valid YAML
    except yaml.YAMLError as error:
        raise ValueError(f"not valid YAML/JSON: {error}") from None
    if isinstance(data, dict) and "zones" in data:
        data = data["zones"]
    if not isinstance(data, list) or not data:
        raise ValueError("expected a non-empty list of zones (each with a name and points)")
    zones = _ZONES.validate_python(data)
    ZoneDwellConfig._unique_names(zones)
    return zones


def zones_to_yaml(zones: Sequence[PolygonConfig]) -> str:
    """Inverse of :func:`parse_zones`, one zone per block and one point per flow pair.

    Names are quoted (JSON strings are valid YAML), so ``#``, ``:`` or a name like ``1`` survive,
    and points are written exactly (``repr`` of the float), so nothing moves on the way back.
    """
    lines = []
    for zone in zones:
        points = ", ".join(json.dumps([float(x), float(y)]) for x, y in zone.points)
        lines.append(f"- name: {json.dumps(zone.name, ensure_ascii=False)}\n"
                     f"  points: [{points}]")
        if zone.units != "relative":
            lines.append(f"  units: {zone.units}")
    return "\n".join(lines) + "\n"


def zone_color(index: int) -> sv.Color:
    return PALETTE.by_idx(ZONE_PALETTE_INDICES[index % len(ZONE_PALETTE_INDICES)])


def draw_zones(frame: np.ndarray, polygons: Sequence[np.ndarray], names: Sequence[str],
               counts: Sequence[int] | None = None, *, outlines: bool = True,
               labels: bool = True) -> np.ndarray:
    """Draw every zone in its colour, in place: a lightly filled outline and a name tag
    (with the live count when ``counts`` is given) just below its bottom-left corner.

    The pipeline draws outlines before the people and tags after them, so tags stay readable.
    """
    for index, (polygon, name) in enumerate(zip(polygons, names, strict=True)):
        colour = zone_color(index).as_bgr()
        if outlines:
            draw_polygon(frame, polygon, color=colour, fill_opacity=0.12)
        if labels:
            text = name if counts is None else f"{name}: {counts[index]}"
            _zone_tag(frame, polygon, text, colour)
    return frame


def _zone_tag(frame: np.ndarray, polygon: np.ndarray, text: str,
              colour: tuple[int, int, int]) -> None:
    """White text on a box of the zone colour, under the polygon's bottom-left corner
    (above it if there is no room below), kept inside the frame."""
    scale = text_scale(frame)
    thickness = max(1, round(scale * 1.6))
    (width, height), baseline = cv2.getTextSize(text, FONT, scale, thickness)
    pad = max(3, round(5 * scale))
    box_w, box_h = width + 2 * pad, height + baseline + 2 * pad
    frame_h, frame_w = frame.shape[:2]
    points = np.asarray(polygon).reshape(-1, 2)
    x, y = points[int(np.argmax(points[:, 1] - points[:, 0]))]
    x0 = int(min(max(0, x), frame_w - box_w))
    y0 = int(y) + pad if int(y) + pad + box_h <= frame_h else int(y) - pad - box_h
    y0 = int(min(max(0, y0), frame_h - box_h))
    cv2.rectangle(frame, (x0, y0), (x0 + box_w, y0 + box_h), colour, -1)
    cv2.rectangle(frame, (x0, y0), (x0 + box_w, y0 + box_h), BLACK, 1)
    cv2.putText(frame, text, (x0 + pad, y0 + pad + height), FONT, scale, WHITE, thickness,
                cv2.LINE_AA)


class ZoneDwellPipeline:
    """Implements ``core.runner.FramePipeline``."""

    def __init__(self, config: ZoneDwellConfig, segmenter: Segmenter | None = None) -> None:
        self.config = config
        self.segmenter = segmenter or build_segmenter(config.model)
        self.class_names = self.segmenter.class_names

    def start(self, info: VideoInfo) -> None:
        self.fps = info.fps
        self.zone_names = [zone.name for zone in self.config.zones]
        self.polygons = [zone.to_pixels(info.width, info.height) for zone in self.config.zones]
        dwell = self.config.dwell
        self.analytics = DwellAnalytics(
            list(zip(self.zone_names, self.polygons, strict=True)), info.fps,
            anchor=dwell.anchor, grace_seconds=dwell.grace_seconds,
            min_dwell_seconds=dwell.min_dwell_seconds,
        )
        self.tracker = Tracker(info.fps, self.config.tracker)
        self.annotator = SceneAnnotator.from_config(info.resolution_wh, self.config.annotation)
        self.dot_radius = max(3, round(min(info.width, info.height) / 160))

    def process(self, frame: np.ndarray, index: int) -> np.ndarray:
        detections = self.segmenter.predict(frame)
        tracked = self.tracker.update(detections)
        membership = self.analytics.update(tracked, index)
        zone_of = self._zone_of(tracked, membership)

        # Zones first, so masks and labels are drawn on top of them and stay readable.
        counts = [self.analytics.dwell[name].occupancy for name in self.zone_names]
        scene = draw_zones(frame.copy(), self.polygons, self.zone_names, labels=False)
        scene = self.annotator.draw(scene, self._colour_by_zone(tracked, zone_of),
                                    self._labels(tracked, zone_of))
        self._draw_anchors(scene, tracked, zone_of)
        draw_zones(scene, self.polygons, self.zone_names, counts, outlines=False)
        rows = [[row["zone"], self.analytics.dwell[row["zone"]].occupancy, row["visitors"],
                 f"{row['avg_dwell_s']:.1f}", f"{row['max_dwell_s']:.1f}"]
                for row in self.analytics.table()]
        draw_panel(scene, rows, title=f"Dwell time   t = {index / self.fps:.1f} s",
                   header=["zone", "now", "visitors", "avg s", "max s"],
                   anchor=self.config.panel)
        return scene

    def _zone_of(self, tracked: sv.Detections, membership: dict[str, np.ndarray]) -> np.ndarray:
        """Index of the first zone (config order) each detection stands in, or -1."""
        zone_of = np.full(len(tracked), -1, dtype=int)
        for zone_index, name in reversed(list(enumerate(self.zone_names))):
            zone_of[membership[name]] = zone_index
        return zone_of

    def _colour_by_zone(self, tracked: sv.Detections, zone_of: np.ndarray) -> sv.Detections:
        """With ``annotation.color_by: class``, colour each person like the zone they are in."""
        if self.config.annotation.color_by != "class" or len(tracked) == 0:
            return tracked
        recoloured = tracked[np.arange(len(tracked))]  # copy; the tracker keeps the original
        recoloured.class_id = np.array(
            [ZONE_PALETTE_INDICES[z % len(ZONE_PALETTE_INDICES)] if z >= 0
             else OUTSIDE_PALETTE_INDEX for z in zone_of], dtype=int)
        return recoloured

    def _labels(self, tracked: sv.Detections, zone_of: np.ndarray) -> list[str]:
        """``#7 12.4s`` while the person is inside a zone, ``#7`` otherwise."""
        labels: list[str] = []
        if len(tracked) == 0:
            return labels
        for tracker_id, zone_index in zip(tracked.tracker_id, zone_of, strict=True):
            label = f"#{int(tracker_id)}"
            if zone_index >= 0:
                seconds = self.analytics.dwell[self.zone_names[zone_index]].current_dwell(
                    int(tracker_id))
                if seconds is not None:
                    label += f" {seconds:.1f}s"
            labels.append(label)
        return labels

    def _draw_anchors(self, scene: np.ndarray, tracked: sv.Detections,
                      zone_of: np.ndarray) -> None:
        """A dot on the point that is tested against the zones (the feet by default)."""
        if len(tracked) == 0:
            return
        points = tracked.get_anchors_coordinates(ANCHORS[self.config.dwell.anchor])
        for (x, y), zone_index in zip(points, zone_of, strict=True):
            colour = (zone_color(zone_index) if zone_index >= 0
                      else PALETTE.by_idx(OUTSIDE_PALETTE_INDEX)).as_bgr()
            centre = (round(float(x)), round(float(y)))
            cv2.circle(scene, centre, self.dot_radius + 2, BLACK, -1, cv2.LINE_AA)
            cv2.circle(scene, centre, self.dot_radius, colour, -1, cv2.LINE_AA)

    def table(self) -> list[dict]:
        return self.analytics.table()

    def summary(self) -> dict:
        return {
            "model": {
                "backend": self.config.model.backend,
                "weights": self.config.model.weights,
                "confidence": self.config.model.confidence,
                "device": self.segmenter.device,
            },
            **self.analytics.summary(),
        }
