"""Vehicle attributes: segment -> track -> count exactly as the source project counts (a line,
as in vehicle-counting, or junction gates, as in turning-counts) -> give every counted vehicle
a colour measured from its mask pixels -> searchable log.

Everything heavy lives in ``core``; the colour decisions and the search are in ``logic.py``,
the junction counting in ``turning.py`` (a copy of turning-counts' logic). This file wires the
blocks together and decides what the outputs look like.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np
import supervision as sv
from chart import Tile, colour_mix_chart, contact_sheet
from logic import (
    DISPLAY_BGR,
    UNKNOWN,
    ColourPool,
    ColourResult,
    ColourRules,
    Query,
    ascii_text,
    colour_counts,
    parse_query,
    vehicle_label,
)
from pydantic import Field, field_validator, model_validator
from turning import Gates, TurningCounter

from core.annotate import (
    YELLOW,
    PanelAnchor,
    draw_line,
    draw_panel,
    draw_polygons,
    draw_tag,
    text_scale,
)
from core.config import AnchorName, LineConfig, PolygonConfig, ProjectConfig, StrictModel
from core.counting import LineCounter
from core.models import Segmenter, build_segmenter
from core.runner import write_table
from core.tracking import Tracker
from core.video import VideoInfo

VEHICLE_COLUMNS = ("time_s", "id", "tracker_ids", "direction", "class", "colour",
                   "colour_confidence", "measured_colour", "colour_share", "L", "a", "b",
                   "rgb_hex", "light_l", "dark_l", "frames_pooled", "paint_px_per_frame",
                   "road_reference_share", "matches")
GATE_COLOURS = [(222, 134, 46), (107, 191, 32), (90, 59, 235), (49, 183, 247), (208, 84, 136)]
UNCOUNTED = (150, 150, 150)
ANCHORS = {position.value.lower(): position for position in sv.Position}


# --------------------------------------------------------------------------- config


class ColourConfig(StrictModel):
    """How the colour is measured and named; see ``logic.ColourRules`` for each number."""

    frames: int = Field(5, ge=1)
    max_occlusion: float = Field(0.1, ge=0.0, le=1.0)
    erode_fraction: float = Field(0.05, ge=0.0, lt=0.5)
    bottom_fraction: float = Field(0.2, ge=0.0, lt=1.0)
    specular_l: float = Field(97.0, gt=0.0, le=100.0)
    reference: str = "road"
    chroma: float = Field(20.0, gt=0.0)
    colour_share: float = Field(0.25, gt=0.0, lt=1.0)
    white_l: float = Field(84.0, gt=0.0, le=100.0)
    black_l: float = Field(33.0, gt=0.0, le=100.0)
    unknown_below: float = Field(0.4, ge=0.0, le=1.0)
    min_pixels: float = Field(150.0, ge=1.0)

    @field_validator("reference")
    @classmethod
    def _reference(cls, value: str) -> str:
        if value not in ("road", "none"):
            raise ValueError(f"reference must be 'road' or 'none', got {value!r}")
        return value

    @model_validator(mode="after")
    def _order(self) -> ColourConfig:
        if self.black_l >= self.white_l:
            raise ValueError("black_l must be below white_l")
        return self

    def rules(self) -> ColourRules:
        return ColourRules(**self.model_dump(exclude={"frames", "max_occlusion"}))


class TurningConfig(StrictModel):
    """Junction counting settings, copied from turning-counts' ``TurningConfig``."""

    anchor: AnchorName = "bottom_center"
    min_frames: int = Field(3, ge=1)
    merge_seconds: float = Field(1.0, ge=0.0)
    uturn_distance: float = Field(0.08, gt=0.0)
    link_seconds: float = Field(1.5, ge=0.0)
    link_distance: float = Field(0.1, ge=0.0)
    min_track_seconds: float = Field(0.3, ge=0.0)
    end_seconds: float = Field(0.5, ge=0.0)


class VehicleAttributesConfig(ProjectConfig):
    """``config.yaml`` schema: the shared fields, ONE way of counting (``line`` or ``gates``),
    the colour rules and the search."""

    line: LineConfig | None = None
    gates: list[PolygonConfig] | None = None
    turning: TurningConfig = Field(default_factory=TurningConfig)
    query: str = ""
    colour: ColourConfig = Field(default_factory=ColourConfig)
    panel: PanelAnchor = "top-left"
    sheet_columns: int = Field(6, ge=1)

    @model_validator(mode="after")
    def _one_count(self) -> VehicleAttributesConfig:
        if (self.line is None) == (self.gates is None):
            raise ValueError("give either a counting line (line) or junction gates (gates), "
                             "not both and not neither (--set line=null to drop the line)")
        if self.gates is not None:
            names = [gate.name for gate in self.gates]
            if len(names) < 2 or len(set(names)) != len(names):
                raise ValueError("gates need at least two polygons with unique names")
        return self

    @property
    def mode(self) -> str:
        return "line" if self.line is not None else "gates"


# --------------------------------------------------------------------------- records


@dataclass
class Counted:
    """One counted vehicle: the counting event and the tracks its pixels come from."""

    vehicle_id: int
    tracker_ids: list[int]
    frame: int
    direction: str
    class_id: int
    colour: ColourResult | None = None
    extra: dict = field(default_factory=dict)


def directions_for(config: VehicleAttributesConfig) -> list[str]:
    """The values ``direction=`` can take: in/out on a line, every movement at a junction."""
    if config.mode == "line":
        return ["in", "out"]
    names = [gate.name for gate in config.gates or []]
    return [f"{a}->{b}" for a in names for b in names]


class VehicleAttributesPipeline:
    """Implements ``core.runner.FramePipeline``."""

    def __init__(self, config: VehicleAttributesConfig,
                 segmenter: Segmenter | None = None) -> None:
        self.config = config
        self.segmenter = segmenter or build_segmenter(config.model)
        self.class_names = self.segmenter.class_names
        self.query: Query = parse_query(config.query, directions_for(config),
                                        list(self.class_names.values()))

    # ------------------------------------------------------------------ setup

    def start(self, info: VideoInfo) -> None:
        self.info = info
        self.fps = info.fps
        self.tracker = Tracker(info.fps, self.config.tracker)
        self.pool = ColourPool(self.config.colour.rules(), self.config.colour.frames,
                               self.config.colour.max_occlusion)
        self.counted: dict[int, Counted] = {}
        self.last_index = -1
        if self.config.mode == "line":
            line = self.config.line
            start, end = line.to_pixels(info.width, info.height)
            self.counter = LineCounter(start, end, anchor=line.anchor, min_frames=line.min_frames)
        else:
            turning = self.config.turning
            self.gate_names = [gate.name for gate in self.config.gates]
            self.polygons = [gate.to_pixels(info.width, info.height) for gate in self.config.gates]
            self.counter = TurningCounter(
                Gates(self.gate_names, self.polygons), info.fps,
                min_frames=turning.min_frames, merge_seconds=turning.merge_seconds,
                uturn_distance=turning.uturn_distance * info.width,
                link_seconds=turning.link_seconds,
                link_distance=turning.link_distance * info.width,
                min_track_frames=max(1, round(turning.min_track_seconds * info.fps)),
            )

    # ------------------------------------------------------------------ per frame

    def process(self, frame: np.ndarray, index: int) -> np.ndarray:
        tracked = self.tracker.update(self.segmenter.predict(frame))
        self.last_index = index
        vehicle_of = self._count(tracked, index)
        self.pool.observe(index, frame, tracked)
        return self._draw(frame, tracked, vehicle_of, index)

    def _count(self, tracked: sv.Detections, index: int) -> list[int | None]:
        """Update the counter; return the counted vehicle id of each detection (or None)."""
        ids = [int(t) for t in tracked.tracker_id] if len(tracked) else []
        if self.config.mode == "line":
            for event in self.counter.update(tracked, frame_index=index):
                self.counted[event.tracker_id] = Counted(event.tracker_id, [event.tracker_id],
                                                         event.frame_index, event.direction,
                                                         event.class_id)
            return [t if t in self.counted else None for t in ids]
        if ids:
            anchors = tracked.get_anchors_coordinates(ANCHORS[self.config.turning.anchor])
            vehicles = self.counter.update(index, ids, tracked.class_id, anchors)
        else:
            vehicles = []
            self.counter.update(index, [], [], np.zeros((0, 2)))
        result = []
        for vehicle in vehicles:
            movement = self.counter.movement(vehicle)
            record = self.counted.get(vehicle.vehicle_id)
            if movement.complete:
                direction = (f"{self.gate_names[movement.origin]}->"
                             f"{self.gate_names[movement.destination]}")
                if record is None:
                    record = Counted(vehicle.vehicle_id, vehicle.tracker_ids,
                                     movement.exit_frame, direction, vehicle.class_id)
                    self.counted[vehicle.vehicle_id] = record
                record.tracker_ids, record.direction = vehicle.tracker_ids, direction
                record.frame, record.class_id = movement.exit_frame, vehicle.class_id
            result.append(vehicle.vehicle_id if record is not None else None)
        return result

    # ------------------------------------------------------------------ drawing

    def _class_name(self, class_id: int) -> str:
        return self.class_names.get(int(class_id), str(class_id))

    def _matches(self, record: Counted, colour: ColourResult) -> bool:
        return self.query.matches(colour.name, record.direction, self._class_name(record.class_id),
                                  record.frame / self.fps)

    def _draw(self, frame: np.ndarray, tracked: sv.Detections, vehicle_of: list[int | None],
              index: int) -> np.ndarray:
        scene = frame.copy()
        if self.config.mode == "line":
            draw_line(scene, self.counter.start, self.counter.end)
        else:
            colours = [GATE_COLOURS[i % len(GATE_COLOURS)] for i in range(len(self.polygons))]
            draw_polygons(scene, self.polygons, colors=colours, labels=self.gate_names,
                          fill_opacity=0.12)
        if len(tracked) and tracked.mask is not None:
            overlay = scene.copy()
            labels = []
            for row, vehicle_id in enumerate(vehicle_of):
                record = self.counted.get(vehicle_id) if vehicle_id is not None else None
                colour = UNCOUNTED
                if record is not None:
                    result = self.pool.result(record.tracker_ids)
                    if self._matches(record, result):
                        colour = result.bgr or DISPLAY_BGR[UNKNOWN]
                        labels.append((row, record, result))
                x0, y0, x1, y1 = (int(v) for v in tracked.xyxy[row])
                x0, y0 = max(0, x0), max(0, y0)
                region = tracked.mask[row][y0:y1 + 1, x0:x1 + 1]
                overlay[y0:y1 + 1, x0:x1 + 1][region] = colour
            opacity = self.config.annotation.mask_opacity
            cv2.addWeighted(overlay, opacity, scene, 1 - opacity, 0, dst=scene)
            scale = text_scale(scene) * 0.8
            for row, record, result in labels:
                x0, y0, x1, _ = tracked.xyxy[row]
                if not self.query.empty:
                    cv2.rectangle(scene, (int(x0), int(y0)), (int(x1), int(tracked.xyxy[row][3])),
                                  YELLOW, 2, cv2.LINE_AA)
                text = ascii_text(f"#{record.vehicle_id} "
                                  f"{vehicle_label(result, self._class_name(record.class_id))}")
                swatch = result.bgr or DISPLAY_BGR[UNKNOWN]
                centre = (round((x0 + x1) / 2), max(12, round(y0) - 14))
                draw_tag(scene, text, centre, color=swatch, scale=scale)
        self._draw_panel(scene, index)
        return scene

    def _draw_panel(self, scene: np.ndarray, index: int) -> None:
        records = list(self.counted.values())
        groups = self._groups(records)
        pairs = [(self.pool.result(r.tracker_ids).name, r.direction) for r in records]
        counts = colour_counts(pairs, groups)
        if self.config.mode == "line":
            header = ["colour", *groups]
            rows = [[name, *(entry[g] for g in groups)] for name, entry in counts.items()]
        else:
            header = ["colour", "vehicles"]
            rows = [[name, entry["total"]] for name, entry in counts.items()]
        title = f"Counted {len(records)}   t = {index / self.fps:.1f} s"
        if not self.query.empty:
            matching = sum(self._matches(r, self.pool.result(r.tracker_ids)) for r in records)
            title += f"   match: {matching}"
            rows.append([ascii_text(f"where {self.query.text}"[:64]), *[""] * (len(header) - 1)])
        draw_panel(scene, rows or [["-", *[""] * (len(header) - 1)]], title=title,
                   header=header, anchor=self.config.panel)

    # ------------------------------------------------------------------ results

    def _groups(self, records: list[Counted]) -> list[str]:
        if self.config.mode == "line":
            return ["in", "out"]
        return list(dict.fromkeys(r.direction for r in sorted(records, key=lambda r: r.frame)))

    def final_records(self) -> list[Counted]:
        """The counted vehicles in time order, each with its final colour. On a junction the
        movements are re-read at the end, as turning-counts does (a vehicle seen until the end
        is in progress, not counted)."""
        if self.config.mode == "gates" and self.last_index >= 0:
            end = round(self.config.turning.end_seconds * self.fps)
            records = []
            for vehicle, movement in self.counter.results(self.last_index, end):
                if not movement.complete:
                    continue
                records.append(Counted(
                    vehicle.vehicle_id, list(vehicle.tracker_ids), movement.exit_frame,
                    f"{self.gate_names[movement.origin]}->{self.gate_names[movement.destination]}",
                    vehicle.class_id))
        else:
            records = [Counted(r.vehicle_id, list(r.tracker_ids), r.frame, r.direction,
                               r.class_id) for r in self.counted.values()]
        for record in records:
            record.colour = self.pool.result(record.tracker_ids)
        return sorted(records, key=lambda r: (r.frame, r.vehicle_id))

    def vehicle_rows(self) -> list[dict]:
        rows = []
        for record in self.final_records():
            colour = record.colour
            lab = colour.lab or (None, None, None)
            rows.append({
                "time_s": round(record.frame / self.fps, 2),
                "id": record.vehicle_id,
                "tracker_ids": "+".join(str(t) for t in record.tracker_ids),
                "direction": record.direction,
                "class": self._class_name(record.class_id),
                "colour": colour.name,
                "colour_confidence": colour.confidence,
                "measured_colour": colour.measured_name or "",
                "colour_share": colour.share,
                "L": lab[0], "a": lab[1], "b": lab[2],
                "rgb_hex": colour.hex or "",
                "light_l": colour.light_l, "dark_l": colour.dark_l,
                "frames_pooled": colour.frames,
                "paint_px_per_frame": round(colour.pixels_per_frame),
                "road_reference_share": round(self.pool.referenced_share(record.tracker_ids), 2),
                "matches": self._matches(record, colour),
            })
        return rows

    def table(self) -> list[dict]:
        """Colour mix of the counted vehicles: one row per colour, a column per direction."""
        rows = self.vehicle_rows()
        records = self.final_records()
        groups = self._groups(records)
        counts = colour_counts([(r["colour"], r["direction"]) for r in rows], groups)
        table = []
        for name, entry in counts.items():
            row = {"colour": name, **{g: entry[g] for g in groups}, "total": entry["total"]}
            if not self.query.empty:
                row["match"] = sum(1 for r in rows if r["colour"] == name and r["matches"])
            table.append(row)
        total = {"colour": "TOTAL", **{g: sum(r["direction"] == g for r in rows) for g in groups},
                 "total": len(rows)}
        if not self.query.empty:
            total["match"] = sum(r["matches"] for r in rows)
        table.append(total)
        return table

    def summary(self) -> dict:
        rows = self.vehicle_rows()
        records = self.final_records()
        groups = self._groups(records)
        if self.config.mode == "line":
            count = {"rule": "line crossing, once per track (vehicle-counting's LineCounter)",
                     "line": {"start": list(self.counter.start), "end": list(self.counter.end),
                              "anchor": self.config.line.anchor}}
        else:
            count = {"rule": ("complete origin -> destination movement through junction gates "
                              "(turning-counts' TurningCounter, copied)"),
                     "gates": [{"name": n, "points_px": p.tolist()}
                               for n, p in zip(self.gate_names, self.polygons, strict=True)],
                     "turning": self.config.turning.model_dump()}
        return {
            "model": {
                "backend": self.config.model.backend,
                "weights": self.config.model.weights,
                "confidence": self.config.model.confidence,
                "imgsz": self.config.model.imgsz,
                "device": self.segmenter.device,
            },
            "count": count,
            "colour_rules": {**asdict(self.config.colour.rules()),
                             "frames": self.config.colour.frames,
                             "max_occlusion": self.config.colour.max_occlusion},
            "query": {"text": self.query.text, "matches": sum(r["matches"] for r in rows)},
            "vehicles_counted": len(rows),
            "colours": colour_counts([(r["colour"], r["direction"]) for r in rows], groups),
            "vehicles": rows,
            "note": ("Colours are measured from mask pixels and named from a fixed vocabulary; "
                     "white/silver-grey and black/dark-grey are neighbours this method confuses. "
                     "No number plate is read, no make or model is claimed and nobody is "
                     "identified. The label on the video is the colour measured so far; this "
                     "file uses every frame of each vehicle."),
        }

    def finish(self, output_dir: Path, stem: str) -> dict[str, Path]:
        """Per-vehicle table, contact sheet and colour-mix chart next to the standard outputs."""
        output_dir = Path(output_dir)
        rows = self.vehicle_rows()
        vehicles = output_dir / f"{stem}_vehicles.csv"
        if rows:
            write_table(vehicles, rows)
        else:
            vehicles.write_text(",".join(VEHICLE_COLUMNS) + "\n", encoding="utf-8")
        tiles = []
        for record, row in zip(self.final_records(), rows, strict=True):
            snapshot = self.pool.snapshot(record.tracker_ids)
            tiles.append(Tile(
                crop=None if snapshot is None else snapshot.crop,
                title=f"#{record.vehicle_id} {vehicle_label(record.colour, row['class'])}",
                detail=(f"{row['direction']}  {row['time_s']:.1f} s  "
                        f"conf {row['colour_confidence']:.2f}"),
                swatch=record.colour.bgr,
                highlight=not self.query.empty and row["matches"],
            ))
        title = f"{len(rows)} counted vehicles"
        if not self.query.empty:
            title += f" - framed: where {self.query.text}"
        sheet = output_dir / f"{stem}_sheet.png"
        cv2.imwrite(str(sheet), contact_sheet(tiles, self.config.sheet_columns, title=title))
        groups = self._groups(self.final_records())
        chart = output_dir / f"{stem}_colours.png"
        counts = colour_counts([(r["colour"], r["direction"]) for r in rows], groups)
        cv2.imwrite(str(chart), colour_mix_chart(counts, groups))
        return {"vehicles": vehicles, "sheet": sheet, "colours": chart}

