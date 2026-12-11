"""Parking occupancy: segment vehicles -> measure how much of each slot they cover -> smooth.

No tracking: a slot's state depends only on how much of it is covered, frame after frame, so
vehicle identities add nothing. The decision logic lives in ``logic.py``; this file wires it
to the model, the drawing and the outputs.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np
import supervision as sv
import yaml
from logic import OccupancyMonitor, SlotRegion, anchor_matrix, coverage_matrix, slot_scores
from pydantic import Field, TypeAdapter, model_validator

from core.annotate import (
    BLACK,
    FONT,
    GREEN,
    RED,
    WHITE,
    YELLOW,
    draw_panel,
    draw_polygon,
    text_scale,
)
from core.config import AnchorName, PolygonConfig, ProjectConfig, StrictModel
from core.models import Segmenter, build_segmenter
from core.video import VideoInfo


class OccupancySettings(StrictModel):
    """When does a slot count as occupied (see ``logic.OccupancyMonitor``)."""

    occupied_coverage: float = Field(0.2, ge=0.0, le=1.0)
    """A free slot turns occupied when vehicles cover at least this share of it..."""
    free_coverage: float = Field(0.1, ge=0.0, le=1.0)
    """...and an occupied slot turns free when the covered share drops below this."""
    occupy_seconds: float = Field(2.0, ge=0.0)
    """Evidence needed (net seconds of "occupied" frames) before a free slot flips."""
    release_seconds: float = Field(1.0, ge=0.0)
    """Evidence needed (net seconds of "free" frames) before an occupied slot flips."""
    anchor: AnchorName | None = "bottom_center"
    """Box point that must lie in a slot for the vehicle to occupy it; null = no such rule."""
    anchor_tolerance: float = Field(0.02, ge=0.0)
    """How far (fraction of the frame height) the anchor may be outside the outline."""
    exclusive: bool = True
    """Each vehicle only counts for the slot it covers most (no double occupancy)."""
    timeline_seconds: float = Field(1.0, gt=0.0)
    """Interval of the free-count time series in the JSON summary."""

    @model_validator(mode="after")
    def _validate(self) -> OccupancySettings:
        if self.free_coverage > self.occupied_coverage:
            raise ValueError("occupancy.free_coverage must not exceed occupied_coverage")
        return self


class ParkingOccupancyConfig(ProjectConfig):
    """``config.yaml`` schema: the shared project fields plus the slots and thresholds."""

    slots: list[PolygonConfig] = Field(min_length=1)
    occupancy: OccupancySettings = Field(default_factory=OccupancySettings)

    @model_validator(mode="after")
    def _unique_names(self) -> ParkingOccupancyConfig:
        names = [slot.name for slot in self.slots]
        duplicates = sorted({name for name in names if names.count(name) > 1})
        if duplicates:
            raise ValueError(f"slot names must be unique, repeated: {duplicates}")
        return self


_SLOT_LIST = TypeAdapter(list[PolygonConfig])


def parse_slots(text: str) -> list[PolygonConfig]:
    """Parse slots written as YAML or JSON (JSON is valid YAML).

    Accepts either a list of slots or a mapping with a ``slots`` key, so a slot file and
    a full ``config.yaml`` both work. Each slot is ``{name, points, units}``.
    """
    data = yaml.safe_load(text)
    if isinstance(data, dict):
        data = data.get("slots")
    if not isinstance(data, list) or not data:
        raise ValueError("expected a non-empty list of slots, or a mapping with a 'slots' list")
    slots = _SLOT_LIST.validate_python(data)
    names = [slot.name for slot in slots]
    if len(set(names)) != len(names):
        raise ValueError("slot names must be unique")
    return slots


def slots_to_yaml(slots: Sequence[PolygonConfig]) -> str:
    """Compact YAML for a slot list: one flow-style line per slot, easy to edit by hand.

    Names are quoted (JSON strings are valid YAML), so ``#``, ``:`` or a name like ``1`` survive,
    and points are written exactly (``repr`` of the float): :func:`parse_slots` gives the same
    slots back.
    """
    lines = []
    for slot in slots:
        points = ", ".join(json.dumps([float(x), float(y)]) for x, y in slot.points)
        units = "" if slot.units == "relative" else f", units: {slot.units}"
        name = json.dumps(slot.name, ensure_ascii=False)
        lines.append(f"- {{name: {name}, points: [{points}]{units}}}")
    return "\n".join(lines) + "\n"


def load_slots_file(path: str | Path) -> list[PolygonConfig]:
    return parse_slots(Path(path).read_text(encoding="utf-8"))


def slot_regions(
    slots: Sequence[PolygonConfig], resolution_wh: tuple[int, int]
) -> list[SlotRegion]:
    width, height = resolution_wh
    return [SlotRegion.from_polygon(slot.name, slot.to_pixels(width, height), resolution_wh)
            for slot in slots]


MASK_COLOR = sv.Color(r=70, g=160, b=255)
"""Vehicle masks: one neutral blue, so they never read as a slot state (green/red)."""


def draw_slots(
    frame: np.ndarray,
    polygons: Sequence[np.ndarray],
    names: Sequence[str],
    occupied: Sequence[bool] | None = None,
    fill_opacity: float = 0.2,
) -> np.ndarray:
    """Outline every slot with its name, in place: green free, red occupied, yellow unknown."""
    if occupied is None:
        colors = [YELLOW] * len(polygons)
    else:
        colors = [RED if state else GREEN for state in occupied]
    # One blend for all fills (cheaper than one per slot), then outlines and name tags.
    overlay = frame.copy()
    for polygon, color in zip(polygons, colors, strict=True):
        cv2.fillPoly(overlay, [np.asarray(polygon, dtype=np.int32).reshape(-1, 1, 2)], color)
    cv2.addWeighted(overlay, fill_opacity, frame, 1 - fill_opacity, 0, dst=frame)
    for polygon, name, color in zip(polygons, names, colors, strict=True):
        draw_polygon(frame, polygon, color=color, fill_opacity=0)
        _name_tag(frame, name, np.asarray(polygon).reshape(-1, 2).mean(axis=0), color)
    return frame


def _name_tag(
    frame: np.ndarray, text: str, centre: np.ndarray, color: tuple[int, int, int]
) -> None:
    """The name on a small box of the slot's colour, centred on ``centre``."""
    blue, green, red = color
    ink = BLACK if 0.114 * blue + 0.587 * green + 0.299 * red > 160 else WHITE  # yellow: black
    scale = text_scale(frame)
    thickness = max(1, round(scale * 2))
    (width, height), baseline = cv2.getTextSize(text, FONT, scale, thickness)
    pad = max(2, round(4 * scale))
    x0, y0 = round(centre[0] - width / 2) - pad, round(centre[1] - height / 2) - pad
    x1, y1 = x0 + width + 2 * pad, y0 + height + baseline + pad
    cv2.rectangle(frame, (x0, y0), (x1, y1), color, -1)
    cv2.rectangle(frame, (x0, y0), (x1, y1), BLACK, 1)
    cv2.putText(frame, text, (x0 + pad, y0 + pad + height), FONT, scale, ink, thickness,
                cv2.LINE_AA)


class ParkingOccupancyPipeline:
    """Implements ``core.runner.FramePipeline``."""

    def __init__(self, config: ParkingOccupancyConfig, segmenter: Segmenter | None = None) -> None:
        self.config = config
        self.segmenter = segmenter or build_segmenter(config.model)
        self.class_names = self.segmenter.class_names

    def start(self, info: VideoInfo) -> None:
        settings = self.config.occupancy
        self.frame_height = info.height
        self.regions = slot_regions(self.config.slots, info.resolution_wh)
        self.monitor = OccupancyMonitor(
            [slot.name for slot in self.config.slots],
            fps=info.fps,
            occupied_threshold=settings.occupied_coverage,
            free_threshold=settings.free_coverage,
            occupy_frames=round(settings.occupy_seconds * info.fps),
            release_frames=round(settings.release_seconds * info.fps),
            timeline_every=round(settings.timeline_seconds * info.fps),
        )
        annotation = self.config.annotation
        self.masks = (sv.MaskAnnotator(color=MASK_COLOR, opacity=annotation.mask_opacity)
                      if annotation.show_masks else None)

    def scores(self, detections: sv.Detections) -> np.ndarray:
        """This frame's raw occupancy score per slot (before smoothing)."""
        settings = self.config.occupancy
        coverage = coverage_matrix(detections, self.regions)
        eligible = None
        if settings.anchor is not None and len(detections) > 0:
            points = detections.get_anchors_coordinates(sv.Position[settings.anchor.upper()])
            eligible = anchor_matrix(points, self.regions,
                                     settings.anchor_tolerance * self.frame_height)
        return slot_scores(coverage, eligible, exclusive=settings.exclusive)

    def process(self, frame: np.ndarray, index: int) -> np.ndarray:
        detections = self.segmenter.predict(frame)
        occupied = self.monitor.update(self.scores(detections), frame_index=index)

        # Masks first (faint), then the slot outlines and ids on top so they stay readable.
        scene = frame.copy()
        if self.masks is not None and len(detections) > 0 and detections.mask is not None:
            scene = self.masks.annotate(scene, detections)
        draw_slots(scene, [region.polygon for region in self.regions],
                   self.monitor.names, occupied)
        monitor = self.monitor
        draw_panel(
            scene,
            [["free", monitor.free_count], ["occupied", monitor.occupied_count],
             ["total", len(monitor.names)]],
            title="Parking slots",
        )
        return scene

    def table(self) -> list[dict]:
        return self.monitor.table()

    def summary(self) -> dict:
        settings = self.config.occupancy
        return {
            "model": {
                "backend": self.config.model.backend,
                "weights": self.config.model.weights,
                "confidence": self.config.model.confidence,
                "device": self.segmenter.device,
            },
            "occupancy_settings": settings.model_dump(),
            **self.monitor.summary(),
        }
