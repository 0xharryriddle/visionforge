"""Wildlife monitor: camera-trap footage -> a log of animal visits.

Per frame: the camera's burned-in status bar (and any other ``ignore`` region) is blanked, the
open-vocabulary ``yoloe-seg`` model looks for the configured animal names, and the frame's
animals go to :class:`logic.VisitLog`, which groups them into visits (species by vote, most
animals at once, best snapshot). Cuts between the clips of a memory card are found by
:class:`logic.CutDetector` and end a visit. At the end the visits are written as a table, one
captioned snapshot per visit, a contact sheet and a timeline (:mod:`report`).
"""

from __future__ import annotations

import csv
import re
from pathlib import Path

import cv2
import numpy as np
import supervision as sv
from logic import (
    VISIT_COLUMNS,
    CutDetector,
    VisitLog,
    clock,
    content_bounds,
    empty_share,
    is_cut_off,
    polygon_mask,
    sharpness,
    snapshot_score,
    species_label,
    species_totals,
    species_vote,
    visit_rows,
    vote_text,
)
from pydantic import Field
from report import box_animal, caption_snapshot, contact_sheet, timeline

from core.annotate import SceneAnnotator, draw_panel, draw_polygons, draw_tag
from core.config import PolygonConfig, ProjectConfig, StrictModel
from core.models import Segmenter, build_segmenter
from core.video import VideoInfo


class VisitConfig(StrictModel):
    """How detections become visits."""

    gap_seconds: float = Field(5.0, ge=0.0)
    """A visit goes on while an animal reappears within this long."""
    min_seconds: float = Field(1.0, ge=0.0)
    """Shorter visits are false triggers and are listed apart."""
    hold_seconds: float = Field(0.5, ge=0.0)
    """A number of animals counts as "at once" when it holds this long."""
    generic: list[str] = Field(default_factory=lambda: ["animal", "bird"])
    """Class names that mean "some animal": they make a visit but do not name its species."""
    min_species_share: float = Field(0.25, ge=0.0, le=1.0)
    """Specific names need this share of a visit's votes, else it is reported as "animal?"."""
    cut_threshold: float | None = Field(0.05, gt=0.0, le=1.0)
    """Median grey-level change between two frames that marks a cut to the next clip; null
    for one continuous recording."""
    min_box_area: float = Field(0.0, ge=0.0, le=1.0)
    """Ignore detections smaller than this fraction of the frame."""
    max_box_area: float | None = Field(None, gt=0.0, le=1.0)
    """Ignore detections larger than this fraction of the frame (null: no limit)."""


class SnapshotConfig(StrictModel):
    """How the best frame of a visit is chosen (see ``logic.snapshot_score``)."""

    full_size: float = Field(0.1, gt=0.0, le=1.0)
    sharp_reference: float = Field(100.0, gt=0.0)
    cut_off_factor: float = Field(0.4, ge=0.0, le=1.0)
    edge_margin: float = Field(0.01, ge=0.0, le=0.5)
    """Fraction of the frame's shorter side: closer to the edge counts as cut off."""
    columns: int = Field(3, ge=1, le=8)
    """Tiles per row of the contact sheet."""


class WildlifeMonitorConfig(ProjectConfig):
    """``config.yaml`` schema."""

    ignore: list[PolygonConfig] = Field(default_factory=list)
    """Regions blanked before the model sees the frame (the camera's status bar)."""
    visits: VisitConfig = Field(default_factory=VisitConfig)
    snapshots: SnapshotConfig = Field(default_factory=SnapshotConfig)


def file_part(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "-", text).strip("-").lower() or "animal"


class WildlifeMonitorPipeline:
    """Implements ``core.runner.FramePipeline``."""

    def __init__(self, config: WildlifeMonitorConfig, segmenter: Segmenter | None = None
                 ) -> None:
        self.config = config
        self.segmenter = segmenter or build_segmenter(config.model)
        self.class_names = self.segmenter.class_names
        hexes = config.annotation.palette
        palette = sv.ColorPalette.from_hex(list(hexes)) if hexes else sv.ColorPalette.DEFAULT
        self.colors = {name: palette.by_idx(class_id).as_bgr()
                       for class_id, name in self.class_names.items()}

    # --- runner contract -------------------------------------------------------------------

    def start(self, info: VideoInfo) -> None:
        width, height = info.resolution_wh
        visits = self.config.visits
        self.info = info
        self.frame_area = float(width * height)
        self.ignore_polygons = [zone.to_pixels(width, height) for zone in self.config.ignore]
        self.ignore_mask = polygon_mask(self.ignore_polygons, width, height)
        self.cuts = CutDetector(visits.cut_threshold)
        self.log = VisitLog(info.fps, gap_seconds=visits.gap_seconds,
                            min_seconds=visits.min_seconds, hold_seconds=visits.hold_seconds,
                            generic=visits.generic, min_species_share=visits.min_species_share)
        self.annotator = SceneAnnotator.from_config(info.resolution_wh, self.config.annotation)
        self.margin = self.config.snapshots.edge_margin * min(width, height)
        self.snapshots: dict[int, tuple[bytes, np.ndarray]] = {}
        self._purged = 0
        self._cut_shown_until = -1.0
        self._finished = False

    def process(self, frame: np.ndarray, index: int) -> np.ndarray:
        cut = self.cuts.update(frame)
        picture = content_bounds(frame)
        model_input = frame
        if self.ignore_polygons:
            model_input = frame.copy()
            model_input[self.ignore_mask] = 0
        detections = self.select(self.segmenter.predict(model_input))
        names = [self.class_names[int(class_id)] for class_id in detections.class_id] \
            if len(detections) else []
        confidences = [float(c) for c in detections.confidence] if len(detections) else []
        scores = self.scores(frame, detections, picture)
        best = int(np.argmax(scores)) if len(scores) else None
        visit = self.log.update(index, names, confidences, cut=cut,
                                score=scores[best] if best is not None else 0.0)
        if visit is not None and best is not None and visit.best_index == index:
            ok, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
            if ok:
                self.snapshots[visit.uid] = (jpeg.tobytes(), detections.xyxy[best].copy())
        self._purge_rejected()
        return self.draw(frame, index, detections, names, confidences, cut)

    def table(self) -> list[dict]:
        self._finalize()
        return visit_rows(self.log.visits, self.snapshot_files())

    def summary(self) -> dict:
        self._finalize()
        model = self.config.model
        log = self.log
        footage = log.footage_seconds
        empty = empty_share(log.visits, footage)
        files = self.snapshot_files()
        return {
            "model": {
                "backend": model.backend,
                "weights": model.weights,
                "classes": list(self.class_names.values()),
                "generic": list(self.config.visits.generic),
                "confidence": model.confidence,
                "device": self.segmenter.device,
            },
            "settings": {
                **self.config.visits.model_dump(),
                "ignore": [zone.name for zone in self.config.ignore],
            },
            "footage": {
                "seconds": round(footage, 2),
                "clips": [{"clip": number, "start_s": round(start, 2), "end_s": round(end, 2)}
                          for number, start, end in log.clips()],
                "visits": len(log.visits),
                "seconds_in_visits": round(footage * (1 - empty), 2),
                "empty_pct": round(100 * empty, 1),
                "false_triggers": len(log.rejected),
            },
            "species": species_totals(log.visits),
            "visits": [
                {
                    "visit": visit.number,
                    "clip": visit.clip,
                    "species": visit.vote.species if visit.vote else None,
                    "identified": bool(visit.vote and visit.vote.identified),
                    "vote_share": round(visit.vote.share, 3) if visit.vote else 0.0,
                    "votes": {name: round(share, 3)
                              for name, share in (visit.vote.shares if visit.vote else {}).items()},
                    "start_s": round(visit.start_s, 2),
                    "end_s": round(visit.end_s, 2),
                    "duration_s": round(visit.duration_s, 2),
                    "frames_with_animal": visit.frames_with_animal,
                    "most_at_once": visit.most_at_once,
                    "ended": visit.end_reason,
                    "snapshot_s": None if visit.snapshot_s is None
                    else round(visit.snapshot_s, 2),
                    "snapshot": files.get(visit.uid),
                }
                for visit in log.visits
            ],
            "rejected": [
                {
                    "clip": visit.clip,
                    "start_s": round(visit.start_s, 2),
                    "end_s": round(visit.end_s, 2),
                    "reason": visit.reject_reason,
                    "votes": vote_text(visit.vote),
                }
                for visit in log.rejected
            ],
        }

    def finish(self, output_dir: Path, stem: str) -> dict[str, Path]:
        """Write the snapshots, the contact sheet and the timeline."""
        self._finalize()
        folder = output_dir / f"{stem}_snapshots"
        folder.mkdir(parents=True, exist_ok=True)
        for old in folder.glob("visit_*.jpg"):  # from an earlier run into the same folder
            old.unlink()
        files = self.snapshot_files()
        tiles = []
        for visit in self.log.visits:
            stored = self.snapshots.get(visit.uid)
            if stored is None:
                continue
            jpeg, box = stored
            frame = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
            name = visit.vote.species if visit.vote else "animal"
            boxed = box_animal(frame, box, self.colors.get(name, (200, 200, 200)))
            cv2.imwrite(str(folder / files[visit.uid]), caption_snapshot(boxed, visit),
                        [cv2.IMWRITE_JPEG_QUALITY, 90])
            tiles.append((visit, boxed))
        log = self.log
        empty_pct = 100 * empty_share(log.visits, log.footage_seconds)
        sheet_path = output_dir / f"{stem}_contact_sheet.png"
        title = (f"{stem}: {len(log.visits)} visits, {clock(log.footage_seconds)} of footage, "
                 f"{empty_pct:.0f} % without an animal")
        cv2.imwrite(str(sheet_path), contact_sheet(tiles, columns=self.config.snapshots.columns,
                                                   title=title))
        timeline_path = output_dir / f"{stem}_timeline.png"
        cv2.imwrite(str(timeline_path), timeline(
            log.footage_seconds, log.clips(), log.visits, log.timeline, log.fps,
            rejected=log.rejected, colors=self.colors, empty_pct=empty_pct))
        if not log.visits:
            # The runner derives the CSV's columns from the rows: with no visit it wrote an
            # empty file. Give it the header, so it still says what it would contain.
            with (output_dir / f"{stem}_summary.csv").open("w", newline="",
                                                           encoding="utf-8") as handle:
                csv.writer(handle).writerow(VISIT_COLUMNS)
        return {"sheet": sheet_path, "timeline": timeline_path, "snapshots": folder}

    # --- helpers ---------------------------------------------------------------------------

    def select(self, detections: sv.Detections) -> sv.Detections:
        """Drop detections outside the configured size range."""
        visits = self.config.visits
        if len(detections) == 0:
            return detections
        area = detections.box_area / self.frame_area
        keep = area >= visits.min_box_area
        if visits.max_box_area is not None:
            keep &= area <= visits.max_box_area
        return detections[keep]

    def scores(self, frame: np.ndarray, detections: sv.Detections,
               picture: tuple[int, int, int, int]) -> list[float]:
        """Snapshot score of every detection (see ``logic.snapshot_score``)."""
        if len(detections) == 0:
            return []
        settings = self.config.snapshots
        grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        x0, y0, x1, y1 = picture
        picture_area = float(max(1, (x1 - x0) * (y1 - y0)))
        return [
            snapshot_score(
                float(area) / picture_area, float(confidence), sharpness(grey, box),
                is_cut_off(box, picture, self.margin,
                           self.ignore_mask if self.ignore_polygons else None),
                full_size=settings.full_size, sharp_reference=settings.sharp_reference,
                cut_off_factor=settings.cut_off_factor,
            )
            for box, confidence, area in zip(detections.xyxy, detections.confidence,
                                             detections.box_area, strict=True)
        ]

    def snapshot_files(self) -> dict[int, str]:
        """File name of each accepted visit's snapshot, by visit uid."""
        return {visit.uid: f"visit_{visit.number:02d}_{file_part(species_label(visit))}.jpg"
                for visit in self.log.visits if visit.uid in self.snapshots}

    def _purge_rejected(self) -> None:
        for visit in self.log.rejected[self._purged:]:
            self.snapshots.pop(visit.uid, None)
        self._purged = len(self.log.rejected)

    def _finalize(self) -> None:
        if not self._finished:
            self.log.finish()
            self._purge_rejected()
            self._finished = True

    def draw(self, frame: np.ndarray, index: int, detections: sv.Detections,
             names: list[str], confidences: list[float], cut: bool) -> np.ndarray:
        scene = frame.copy()
        if self.ignore_polygons:
            draw_polygons(scene, self.ignore_polygons, colors=(128, 128, 128), fill_opacity=0.3)
        labels = [f"{name} {confidence:.2f}" for name, confidence in zip(names, confidences,
                                                                         strict=True)]
        # Coloured by class, as on the timeline (nothing is tracked, so never by track).
        scene = self.annotator.draw(scene, detections, labels,
                                    color_index=detections.class_id if len(detections) else None)

        log = self.log
        seconds = index / log.fps
        visit = log.open
        if visit is not None and visit.duration_s + 1e-9 >= log.min_seconds:
            vote = species_vote(visit.votes, log.generic, log.min_species_share)
            species = vote.species if vote.identified else f"{vote.species}?"
            current = f"#{len(log.visits) + 1} {species}"
            busy = sum(v.duration_s for v in log.visits) + visit.duration_s
        else:  # nothing in view, or not yet long enough to be a visit
            visit, current = None, "-"
            busy = sum(v.duration_s for v in log.visits)
        elapsed = (index + 1) / log.fps
        rows = [
            ["clip", str(log.clip)],
            ["time", clock(seconds)],
            ["in view", str(len(names))],
            ["visit", current],
            ["visits so far", str(len(log.visits) + (1 if visit is not None else 0))],
            ["empty so far", f"{max(0.0, 100 * (1 - busy / elapsed)):.0f} %"],
        ]
        draw_panel(scene, rows, title="Camera trap")
        if cut:
            self._cut_shown_until = seconds + 1.0
        if seconds <= self._cut_shown_until:
            draw_tag(scene, f"clip {log.clip}", (scene.shape[1] // 2, 40))
        return scene
