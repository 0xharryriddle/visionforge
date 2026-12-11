"""Near miss: rotated boxes from above -> track -> visits to each conflict area of a
roundabout -> post-encroachment time (PET) between entering and circulating vehicles.

The model is the project's ``yolo-obb`` backend (``backend.py``); tracking, drawing helpers and
the runner come from ``core``; visits, roles and PET are decided in ``logic.py``. This file
wires them together and decides what the outputs look like, including one frame pair per
near miss (the first vehicle leaving the area, the second one arriving).
"""

from __future__ import annotations

import csv
from collections import deque
from collections.abc import Sequence
from pathlib import Path

import backend  # noqa: F401  (registers the "yolo-obb" backend with core.models)
import cv2
import numpy as np
from logic import (
    CIRCULATING,
    CORNERS,
    ENTERING,
    ConflictArea,
    Interaction,
    PetAnalyser,
    Visit,
    area_rows,
    near_misses,
    seconds_to_frames,
)
from pydantic import Field, field_validator

from core.annotate import (
    BLACK,
    FONT,
    WHITE,
    draw_panel,
    draw_polygons,
    draw_tag,
    text_scale,
)
from core.config import Point2, ProjectConfig, StrictModel, Units, scale_points
from core.models import Segmenter, build_segmenter
from core.runner import write_table
from core.tracking import Tracker
from core.video import VideoInfo

ROLE_COLOURS = {ENTERING: (26, 159, 255), CIRCULATING: (255, 229, 0)}
"""BGR: entering orange, circulating cyan; anything else is drawn grey."""
GREY = (190, 190, 190)
RED = (40, 40, 235)
AREA_COLOUR = (60, 220, 60)
APPROACH_COLOUR = (200, 200, 200)
FLASH_SECONDS = 2.5
"""How long a new interaction's PET stays written next to its area."""
INTERACTION_COLUMNS = ("time_s", "area", "pet_s", "near_miss", "rank", "first_id", "first_role",
                       "first_leaves_s", "second_id", "second_role", "second_arrives_s")
VISIT_COLUMNS = ("area", "id", "role", "decided_by", "enters_s", "leaves_s", "frames")


# --- configuration ------------------------------------------------------------------------


class Shape(StrictModel):
    """A polygon without a name of its own (it belongs to a conflict area)."""

    points: list[Point2] = Field(min_length=3)
    units: Units = "relative"

    def to_pixels(self, width: int, height: int) -> np.ndarray:
        if self.units == "relative":
            for x, y in self.points:
                if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
                    raise ValueError(f"relative coordinates must be within [0, 1], got ({x}, "
                                     f"{y}); set units: pixel to use pixel coordinates")
        return scale_points(self.points, self.units, width, height)


class ConflictConfig(StrictModel):
    """One entry arm: its conflict area and its approach lane."""

    name: str
    zone: Shape
    approach: Shape


class PetConfig(StrictModel):
    """How visits become interactions (see ``logic.py``)."""

    threshold_seconds: float = Field(1.0, gt=0.0)
    """A near miss: PET under this."""
    window_seconds: float = Field(3.0, gt=0.0)
    """Pairs further apart are separate traffic, not an interaction."""
    min_frames: int = Field(3, ge=1)
    merge_seconds: float = Field(1.0, ge=0.0)
    min_overlap: float = Field(0.0, ge=0.0, le=1.0)
    lookback_seconds: float = Field(3.0, gt=0.0)
    min_history_seconds: float = Field(0.2, ge=0.0)


class NearMissConfig(ProjectConfig):
    """``config.yaml`` schema: shared project fields, the conflict areas, the PET rules."""

    conflicts: list[ConflictConfig] = Field(min_length=1)
    pet: PetConfig = Field(default_factory=PetConfig)
    snapshots: bool = True
    """Write one frame pair per near miss (``<stem>_nearmiss_NN.jpg``)."""

    @field_validator("conflicts")
    @classmethod
    def _unique_names(cls, conflicts: list[ConflictConfig]) -> list[ConflictConfig]:
        names = [c.name for c in conflicts]
        repeated = sorted({n for n in names if names.count(n) > 1})
        if repeated:
            raise ValueError(f"conflict area names must be unique; repeated: {repeated}")
        return conflicts


def build_areas(conflicts: Sequence[ConflictConfig], width: int, height: int
                ) -> list[ConflictArea]:
    return [ConflictArea(c.name, c.zone.to_pixels(width, height),
                         c.approach.to_pixels(width, height)) for c in conflicts]


def draw_areas(frame: np.ndarray, areas: Sequence[ConflictArea],
               labels: Sequence[str] | None = None) -> np.ndarray:
    """Approach lanes as thin outlines, conflict areas lightly filled, a tag per area."""
    thickness = max(1, round(min(frame.shape[:2]) / 600))
    for area in areas:
        cv2.polylines(frame, [np.rint(area.approach).astype(np.int32)], True, APPROACH_COLOUR,
                      thickness, cv2.LINE_AA)
    draw_polygons(frame, [np.rint(a.zone).astype(np.int32) for a in areas],
                  colors=AREA_COLOUR, fill_opacity=0.25)
    for area, label in zip(areas, labels or [a.name for a in areas], strict=True):
        centre = area.zone.mean(axis=0)
        draw_tag(frame, label, (round(centre[0]), round(centre[1])), color=AREA_COLOUR,
                 scale=text_scale(frame) * 0.75)
    return frame


def draw_box(frame: np.ndarray, corners: np.ndarray, colour: tuple[int, int, int],
             thickness: int, label: str | None = None) -> None:
    """One rotated box with a dark outline, and an optional small label above it."""
    polygon = np.rint(np.asarray(corners).reshape(-1, 1, 2)).astype(np.int32)
    cv2.polylines(frame, [polygon], True, BLACK, thickness + 2, cv2.LINE_AA)
    cv2.polylines(frame, [polygon], True, colour, thickness, cv2.LINE_AA)
    if label:
        scale = text_scale(frame) * 0.7
        thick = max(1, round(scale * 2))
        x, y = polygon.reshape(-1, 2).min(axis=0)
        origin = (int(x), max(14, int(y) - 5))
        cv2.putText(frame, label, origin, FONT, scale, BLACK, thick + 2, cv2.LINE_AA)
        cv2.putText(frame, label, origin, FONT, scale, colour, thick, cv2.LINE_AA)


def draw_legend(frame: np.ndarray, items: Sequence[tuple[str, tuple[int, int, int]]]
                ) -> np.ndarray:
    """Colour key in the bottom-left corner, in place: one swatch and name per line."""
    scale = text_scale(frame) * 0.8
    thickness = max(1, round(scale * 1.6))
    sizes = [cv2.getTextSize(name, FONT, scale, thickness)[0] for name, _ in items]
    line = round(max(h for _, h in sizes) * 2.0)
    swatch = round(line * 0.6)
    pad = round(10 * scale)
    width = swatch + pad * 3 + max(w for w, _ in sizes)
    height = line * len(items) + pad
    margin = round(12 * text_scale(frame))
    x0, y0 = margin, max(0, frame.shape[0] - height - margin)
    region = frame[y0:y0 + height, x0:x0 + width]
    cv2.addWeighted(np.zeros_like(region), 0.65, region, 0.35, 0, dst=region)
    for i, (name, colour) in enumerate(items):
        top = y0 + pad // 2 + i * line + (line - swatch) // 2
        cv2.rectangle(frame, (x0 + pad, top), (x0 + pad + swatch, top + swatch), colour, -1)
        cv2.putText(frame, name, (x0 + 2 * pad + swatch, top + swatch), FONT, scale, WHITE,
                    thickness, cv2.LINE_AA)
    return frame


def write_csv(path: Path, rows: list[dict], columns: Sequence[str]) -> Path:
    """``core.runner.write_table``, but an empty table still gets its header."""
    if rows:
        return write_table(path, rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        csv.writer(handle).writerow(columns)
    return path


# --- snapshots ----------------------------------------------------------------------------


class SnapshotBuffer:
    """The last few seconds of every conflict area, cropped and JPEG-encoded, so the frame
    pair of a near miss can be cut out after both of its ends are known."""

    def __init__(self, areas: Sequence[ConflictArea], frame_wh: tuple[int, int],
                 keep_frames: int) -> None:
        width, height = frame_wh
        self.regions = []
        for area in areas:
            low, high = area.zone.min(axis=0), area.zone.max(axis=0)
            margin = max(60.0, 0.9 * float(max(high - low)))
            x0, y0 = np.maximum(np.floor(low - margin), 0).astype(int)
            x1 = int(min(width, np.ceil(high[0] + margin)))
            y1 = int(min(height, np.ceil(high[1] + margin)))
            self.regions.append((int(x0), int(y0), x1, y1))
        self.frames: list[deque] = [deque(maxlen=max(1, keep_frames)) for _ in areas]

    def add(self, frame: np.ndarray, index: int) -> None:
        for (x0, y0, x1, y1), store in zip(self.regions, self.frames, strict=True):
            ok, data = cv2.imencode(".jpg", frame[y0:y1, x0:x1], [cv2.IMWRITE_JPEG_QUALITY, 92])
            if ok:
                store.append((index, data))

    def crop(self, area: int, index: int) -> np.ndarray | None:
        """The area's crop at frame ``index`` (or the nearest one kept)."""
        store = self.frames[area]
        if not store:
            return None
        nearest = min(store, key=lambda item: abs(item[0] - index))
        return cv2.imdecode(nearest[1], cv2.IMREAD_COLOR)


# --- the pipeline -------------------------------------------------------------------------


class NearMissPipeline:
    """Implements ``core.runner.FramePipeline``."""

    def __init__(self, config: NearMissConfig, segmenter: Segmenter | None = None) -> None:
        self.config = config
        self.segmenter = segmenter or build_segmenter(config.model)
        self.class_names = self.segmenter.class_names

    def start(self, info: VideoInfo) -> None:
        self.info = info
        self.fps = info.fps
        pet = self.config.pet
        self.areas = build_areas(self.config.conflicts, info.width, info.height)
        self.analyser = PetAnalyser(
            self.areas, info.fps, min_frames=pet.min_frames,
            merge_frames=seconds_to_frames(pet.merge_seconds, info.fps),
            min_overlap=pet.min_overlap,
            lookback_frames=seconds_to_frames(pet.lookback_seconds, info.fps),
            min_history_frames=seconds_to_frames(pet.min_history_seconds, info.fps),
            window_frames=seconds_to_frames(pet.window_seconds, info.fps),
        )
        self.tracker = Tracker(info.fps, self.config.tracker)
        keep = seconds_to_frames(pet.window_seconds + 3.0, info.fps)
        self.snapshots = SnapshotBuffer(self.areas, info.resolution_wh, keep) \
            if self.config.snapshots else None
        self.pairs: dict[tuple, dict] = {}  # interaction key -> the two crops and boxes
        self.interactions: list[Interaction] = []
        self.thickness = max(2, round(min(info.width, info.height) / 360))
        self.last_index = -1
        self.closed = False

    # ------------------------------------------------------------------ per frame

    def process(self, frame: np.ndarray, index: int) -> np.ndarray:
        tracked = self.tracker.update(self.segmenter.predict(frame))
        self.last_index = index
        ids = [int(t) for t in tracked.tracker_id] if len(tracked) else []
        corners = (np.asarray(tracked.data[CORNERS], dtype=float).reshape(-1, 4, 2)
                   if ids else np.zeros((0, 4, 2)))
        self.analyser.update(index, ids, corners)
        self.interactions = self.analyser.interactions()
        if self.snapshots is not None:
            self.snapshots.add(frame, index)
            self._take_snapshots(final=False)

        scene = draw_areas(frame.copy(), self.areas)
        for track_id, box in zip(ids, corners, strict=True):
            colour = ROLE_COLOURS.get(self.analyser.role_of(track_id), GREY)
            label = f"#{track_id}" if self.config.annotation.show_labels else None
            draw_box(scene, box, colour, self.thickness, label)
        self._draw_flashes(scene, index)
        self._draw_panels(scene, index)
        return scene

    def _draw_flashes(self, scene: np.ndarray, index: int) -> None:
        """A new interaction's PET next to its area for a moment: red for a near miss."""
        horizon = index - FLASH_SECONDS * self.fps
        threshold = self.config.pet.threshold_seconds
        scale = text_scale(scene) * 0.9
        for interaction in self.interactions:
            if not horizon <= interaction.second.first_frame <= index:
                continue
            area = self.areas[interaction.area]
            centre = area.zone.mean(axis=0)
            height = float(np.ptp(area.zone[:, 1]))
            near = interaction.pet_s < threshold
            text = f"PET {interaction.pet_s:.2f} s" + ("  NEAR MISS" if near else "")
            draw_tag(scene, text, (round(centre[0]), round(centre[1] - 0.5 * height - 22 * scale)),
                     color=RED if near else WHITE, scale=scale)

    def _draw_panels(self, scene: np.ndarray, index: int) -> None:
        threshold = self.config.pet.threshold_seconds
        rows = []
        for row in area_rows(self.analyser, self.interactions, threshold):
            rows.append([row["area"], row["interactions"], row["near_misses"],
                         "-" if row["min_pet_s"] == "" else f"{row['min_pet_s']:.2f}"])
        draw_panel(scene, rows, title=f"PET   t = {index / self.fps:.1f} s",
                   header=["area", "pairs", f"<{threshold:g}s", "min s"], anchor="top-left")
        ranked = near_misses(self.interactions, threshold)[:5]
        lines = [[f"{r + 1}. {self.areas[i.area].name}", f"{i.pet_s:.2f} s",
                  f"t {i.second.first_frame / self.fps:.1f}"] for r, i in enumerate(ranked)]
        draw_panel(scene, lines or [["none yet", "", ""]],
                   title=f"Smallest PET (near miss < {threshold:g} s)", anchor="bottom-right")
        draw_legend(scene, [("entering", ROLE_COLOURS[ENTERING]),
                            ("circulating", ROLE_COLOURS[CIRCULATING]),
                            ("no role yet", GREY)])

    # ------------------------------------------------------------------ snapshots

    def _take_snapshots(self, final: bool) -> None:
        """Cut the frame pair of every near miss whose first vehicle has left for good."""
        threshold = self.config.pet.threshold_seconds
        for interaction in self.interactions:
            if interaction.pet_s >= threshold or interaction.key in self.pairs:
                continue
            if not (interaction.settled or final):
                continue
            first, second = interaction.first, interaction.second
            self.pairs[interaction.key] = {
                "leave": self.snapshots.crop(interaction.area, first.last_frame),
                "arrive": self.snapshots.crop(interaction.area, second.first_frame),
                "boxes_leave": self._boxes_at(first, second, first.last_frame),
                "boxes_arrive": self._boxes_at(first, second, second.first_frame),
            }

    def _boxes_at(self, first: Visit, second: Visit, frame: int) -> list:
        boxes = []
        for visit in (first, second):
            corners = self.analyser.corners_at(visit.track_id, frame)
            if corners is not None:
                boxes.append((corners, ROLE_COLOURS.get(visit.role, GREY)))
        return boxes

    def pair_image(self, interaction: Interaction, rank: int) -> np.ndarray | None:
        """Two crops side by side: the first vehicle's last frame in the area, the second
        vehicle's first frame in it, with the area and both boxes drawn and a caption."""
        pair = self.pairs.get(interaction.key)
        if pair is None or pair["leave"] is None or pair["arrive"] is None:
            return None
        area = self.areas[interaction.area]
        x0, y0, _, _ = self.snapshots.regions[interaction.area]
        offset = np.array([x0, y0], dtype=float)
        first, second = interaction.first, interaction.second
        tiles = []
        for crop, boxes, text in (
                (pair["leave"], pair["boxes_leave"],
                 f"#{first.track_id} {first.role} leaves  t={first.last_frame / self.fps:.2f} s"),
                (pair["arrive"], pair["boxes_arrive"],
                 f"#{second.track_id} {second.role} arrives  "
                 f"t={second.first_frame / self.fps:.2f} s")):
            tile = crop.copy()
            cv2.polylines(tile, [np.rint(area.zone - offset).astype(np.int32)], True,
                          AREA_COLOUR, 2, cv2.LINE_AA)
            for corners, colour in boxes:
                draw_box(tile, np.asarray(corners) - offset, colour, 2)
            scale = 2 if max(tile.shape[:2]) < 420 else 1
            tile = cv2.resize(tile, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
            tiles.append(self._captioned(tile, text))
        height = max(t.shape[0] for t in tiles)
        tiles = [cv2.copyMakeBorder(t, 0, height - t.shape[0], 0, 0, cv2.BORDER_CONSTANT)
                 for t in tiles]
        gap = np.zeros((height, 8, 3), dtype=np.uint8)
        body = np.hstack([tiles[0], gap, tiles[1]])
        title = (f"Near miss {rank}: {area.name}, PET {interaction.pet_s:.2f} s "
                 f"({interaction.pet_frames} frames)")
        return self._captioned(body, title, scale=0.7)

    @staticmethod
    def _captioned(image: np.ndarray, text: str, scale: float = 0.55) -> np.ndarray:
        bar = np.zeros((round(34 * scale / 0.55), image.shape[1], 3), dtype=np.uint8)
        cv2.putText(bar, text, (8, bar.shape[0] - round(11 * scale / 0.55)), FONT, scale, WHITE,
                    1, cv2.LINE_AA)
        return np.vstack([bar, image])

    # ------------------------------------------------------------------ results

    def _finalise(self) -> None:
        """End of the video: close the open visits and settle the last interactions."""
        if self.closed:
            return
        self.closed = True
        self.analyser.close()
        self.interactions = self.analyser.interactions()
        if self.snapshots is not None:
            self._take_snapshots(final=True)

    def ranked(self) -> list[Interaction]:
        self._finalise()
        return near_misses(self.interactions, self.config.pet.threshold_seconds)

    def table(self) -> list[dict]:
        """One row per conflict area plus ALL."""
        self._finalise()
        return area_rows(self.analyser, self.interactions, self.config.pet.threshold_seconds)

    def interaction_rows(self) -> list[dict]:
        self._finalise()
        ranks = {i.key: r + 1 for r, i in enumerate(self.ranked())}
        rows = []
        for i in self.interactions:
            rank = ranks.get(i.key)
            rows.append({
                "time_s": round(i.second.first_frame / self.fps, 2),
                "area": self.areas[i.area].name,
                "pet_s": round(i.pet_s, 2),
                "near_miss": "yes" if rank else "no",
                "rank": rank or "",
                "first_id": i.first.track_id,
                "first_role": i.first.role,
                "first_leaves_s": round(i.first.last_frame / self.fps, 2),
                "second_id": i.second.track_id,
                "second_role": i.second.role,
                "second_arrives_s": round(i.second.first_frame / self.fps, 2),
            })
        return rows

    def visit_rows(self) -> list[dict]:
        self._finalise()
        visits = sorted(self.analyser.visits, key=lambda v: (v.first_frame, v.area))
        return [{"area": self.areas[v.area].name, "id": v.track_id, "role": v.role,
                 "decided_by": v.decided_by, "enters_s": round(v.first_frame / self.fps, 2),
                 "leaves_s": round(v.last_frame / self.fps, 2), "frames": v.frames}
                for v in visits]

    def summary(self) -> dict:
        self._finalise()
        model, pet = self.config.model, self.config.pet
        rows = {row["area"]: row for row in self.table()}
        total = rows.pop("ALL")
        ranked = [row for row in self.interaction_rows() if row["near_miss"] == "yes"]
        ranked.sort(key=lambda row: row["rank"])
        return {
            "model": {
                "backend": model.backend,
                "weights": model.weights,
                "imgsz": model.imgsz,
                "confidence": model.confidence,
                "classes": list(self.class_names.values()),
                "device": self.segmenter.device,
            },
            "settings": pet.model_dump(),
            "pet_definition": (
                "post-encroachment time: from the last frame the first vehicle's rotated box "
                "touches a conflict area to the first frame the second vehicle's does; each "
                "arrival is paired with the last vehicle of the other stream (entering vs "
                "circulating) to leave the area"),
            "pet_bias": (
                "the rotated boxes include part of each car's shadow, so a box touches the "
                "area a little before / after the car body does and PET reads short"),
            "areas": [{"name": a.name,
                       "zone_px": np.round(a.zone.astype(float), 1).tolist(),
                       "approach_px": np.round(a.approach.astype(float), 1).tolist()}
                      for a in self.areas],
            "visits": {"entering": total["entering"], "circulating": total["circulating"],
                       "unknown_role": total["unknown"],
                       "dropped_short": self.analyser.dropped},
            "interactions": total["interactions"],
            "near_misses": total["near_misses"],
            "min_pet_s": total["min_pet_s"],
            "median_pet_s": total["median_pet_s"],
            "per_area": rows,
            "ranked_near_misses": ranked,
        }

    def finish(self, output_dir: Path, stem: str) -> dict[str, Path]:
        self._finalise()
        extras = {
            "interactions": write_csv(output_dir / f"{stem}_interactions.csv",
                                      self.interaction_rows(), INTERACTION_COLUMNS),
            "visits": write_csv(output_dir / f"{stem}_visits.csv", self.visit_rows(),
                                VISIT_COLUMNS),
        }
        for old in output_dir.glob(f"{stem}_nearmiss_*.jpg"):
            old.unlink()  # from an earlier run with more near misses
        if self.snapshots is not None:
            for rank, interaction in enumerate(self.ranked(), start=1):
                image = self.pair_image(interaction, rank)
                if image is None:
                    continue
                path = output_dir / f"{stem}_nearmiss_{rank:02d}.jpg"
                cv2.imwrite(str(path), image, [cv2.IMWRITE_JPEG_QUALITY, 90])
                extras[f"nearmiss_{rank:02d}"] = path
        return extras
