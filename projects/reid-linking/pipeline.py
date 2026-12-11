"""Re-identification linking: track people, then repair broken tracks with appearance.

Two passes over the video, both inside this project (``core`` is unchanged):

1. :meth:`ReidLinkingPipeline.analyse` - detector + ByteTrack exactly as the source project
   runs them, the best crops of the first and last seconds of every track, the appearance
   encoder on the crops of the tracks that take part in a candidate pair (in batches), then
   the three linkers (``none``, ``motion``, ``appearance``) and the dwell times before and
   after. Boxes, ids and masks (cut to their box, bit-packed) are cached in memory.
2. The ``core.runner.FramePipeline`` methods (``start`` / ``process`` / ``summary`` /
   ``table`` / ``finish``), driven by ``core.runner.run_pipeline``: the video is decoded again
   and every frame drawn from the cache with the *final* identities - something a single
   forward pass cannot do, because a link is only known once the new track has been seen.

The decisions live in ``logic.py``; the encoder in ``reid_model.py``.
"""

from __future__ import annotations

import copy
import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
import supervision as sv
from logic import (
    CropSelector,
    Link,
    TrackTable,
    anchors,
    candidates,
    centres,
    cosine,
    covered_fractions,
    crop_quality,
    describe,
    dwell_rows,
    histogram,
    identities,
    identity_samples,
    link_appearance,
    link_motion,
    pool,
    seconds_to_frames,
    visits,
    zone_of,
)
from pydantic import Field, model_validator
from reid_model import AppearanceEncoder, ReidConfig, ReidEncoder, person_crop

from core.annotate import (
    BLACK,
    FONT,
    WHITE,
    PanelAnchor,
    SceneAnnotator,
    draw_panel,
    draw_polygons,
    draw_tag,
)
from core.config import PolygonConfig, ProjectConfig, StrictModel
from core.models import Segmenter, build_segmenter
from core.runner import write_table
from core.tracking import Tracker
from core.video import LiveSource, VideoInfo, open_frames

LINKERS = ("none", "motion", "appearance")
Linker = Literal["none", "motion", "appearance"]
PALETTE = sv.ColorPalette.DEFAULT
BINS = [round(0.05 * i, 2) for i in range(-4, 21)]   # similarity histogram, -0.2 .. 1.0
LIVE_REFUSAL = ("Linking is an offline pass over a whole video; a live source (webcam, "
                "stream) cannot be processed. Record it to a file first.")
ProgressFn = Callable[[int, int | None], None]


class SelectionConfig(StrictModel):
    """Which observations of a track are embedded (see ``logic.crop_quality``)."""

    window_seconds: float = Field(1.5, gt=0)
    """The first / last seconds of a track that describe the person at a break (counted in
    observations: ``window_seconds x fps`` frames on which the tracker reported it)."""
    frames: int = Field(3, ge=1)
    """Crops per side of a track, pooled into one vector."""
    min_height: float = Field(0.0, ge=0)
    """Shortest box (pixels) that is a good crop."""
    max_covered: float = Field(0.15, ge=0, le=1)
    """Largest share of the box under other people's boxes for a good crop."""
    min_confidence: float = Field(0.4, ge=0, le=1)
    border_margin: float = Field(4.0, ge=0)
    """A box this close to the frame border (pixels) is cut off: not a good crop."""


class LinkConfig(StrictModel):
    """How tracks are linked (see ``logic.link_motion`` / ``logic.link_appearance``)."""

    linker: Linker = "appearance"
    """The linker drawn in the video and written as the main result (all three are
    measured)."""
    threshold: float = Field(0.6, ge=-1, le=1)
    """Appearance: cosine similarity a pair needs to be linked."""
    max_gap_seconds: float = Field(2.5, gt=0)
    """Appearance: longest break that can be linked."""
    max_distance: float = Field(0.2, gt=0)
    """Appearance: farthest (fraction of the frame width) the new track may start from where
    the old one would be."""
    motion_gap_seconds: float = Field(1.5, gt=0)
    """Motion only (turning-counts' ``link_seconds``)."""
    motion_distance: float = Field(0.1, gt=0)
    """Motion only (turning-counts' ``link_distance``)."""
    min_track_frames: int = Field(3, ge=1)
    """Shorter tracks take no part in linking (flicker)."""


class DwellConfig(StrictModel):
    """zone-dwell-time's visit rule."""

    anchor: Literal["bottom_center", "center"] = "bottom_center"
    grace_seconds: float = Field(1.0, ge=0)
    min_dwell_seconds: float = Field(1.0, ge=0)


def _deep_merge(base: dict, top: dict) -> dict:
    merged = copy.deepcopy(base)
    for key, value in top.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


class ReidLinkingConfig(ProjectConfig):
    """``config.yaml`` schema. ``clips`` holds one entry per sample (source, model, tracker,
    zones); ``clip`` picks one and its entry is merged under the top-level keys (as in
    tracker-comparison), so ``--set model.imgsz=640`` still overrides the clip. A ``source``
    given on top (``--source``) is another video: the clip's zones are dropped."""

    clip: str | None = None
    clips: dict[str, dict[str, Any]] = Field(default_factory=dict)
    from_project: str | None = None
    """The project whose sample and settings the clip uses (for the credit)."""
    zones: list[PolygonConfig] = Field(default_factory=list)
    """Dwell zones; none = one zone, the whole frame ("in view")."""
    reid: ReidConfig = Field(default_factory=ReidConfig)
    selection: SelectionConfig = Field(default_factory=SelectionConfig)
    link: LinkConfig = Field(default_factory=LinkConfig)
    dwell: DwellConfig = Field(default_factory=DwellConfig)
    flash_seconds: float = Field(1.5, ge=0)
    """How long the video shows a new link (line, ring and tag)."""
    contact_sheet: bool = True
    """Write ``<stem>_links.jpg``: the crops on both sides of every link."""
    panel: PanelAnchor = "top-left"

    @model_validator(mode="before")
    @classmethod
    def _apply_clip(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        name = data.get("clip")
        clips = data.get("clips") or {}
        if name is None:
            return data
        if name not in clips:
            raise ValueError(f"unknown clip {name!r}; choose from {sorted(clips)}")
        merged = _deep_merge(clips[name], dict(data))
        if "source" in data:   # another video: the clip's zones and credit do not apply
            merged["zones"] = data.get("zones") or []
            merged["from_project"] = data.get("from_project")
        return merged

    @property
    def zone_names(self) -> list[str]:
        return [zone.name for zone in self.zones] or ["in view"]


@dataclass
class FrameCache:
    """What pass 2 needs to draw one frame without the model."""

    tracker_ids: np.ndarray
    xyxy: np.ndarray
    confidence: np.ndarray
    masks: list[tuple[int, int, int, int, np.ndarray] | None]
    """Per detection: left, top, height, width of the box window and its bit-packed mask."""


@dataclass
class Analysis:
    """Everything pass 1 found."""

    info: VideoInfo
    frames: list[FrameCache]
    table: TrackTable
    selections: dict[tuple[int, str], list]
    candidates: list
    similarity: dict[tuple[int, int], float]
    links: dict[str, list[Link]]
    identity: dict[str, dict[int, int]]
    visits: dict[str, list]
    timing: dict[str, float | int]
    embedded_tracks: int = 0
    crops_embedded: int = 0
    samples: dict[int, list[tuple[int, int]]] = field(default_factory=dict)


def pack_mask(mask: np.ndarray, box: np.ndarray) -> tuple[int, int, int, int, np.ndarray]:
    height, width = mask.shape
    left, top = max(0, int(box[0])), max(0, int(box[1]))
    right, bottom = min(width, int(np.ceil(box[2]))), min(height, int(np.ceil(box[3])))
    part = mask[top:bottom, left:right]
    return left, top, part.shape[0], part.shape[1], np.packbits(part)


def unpack_mask(packed: tuple[int, int, int, int, np.ndarray], frame_hw: tuple[int, int]
                ) -> np.ndarray:
    left, top, height, width, bits = packed
    full = np.zeros(frame_hw, dtype=bool)
    if height and width:
        full[top:top + height, left:left + width] = np.unpackbits(
            bits, count=height * width).reshape(height, width).astype(bool)
    return full


class ReidLinkingPipeline:
    """Pass 1 (:meth:`analyse`) and pass 2 (``core.runner.FramePipeline``)."""

    def __init__(self, config: ReidLinkingConfig, segmenter: Segmenter | None = None,
                 encoder: AppearanceEncoder | None = None) -> None:
        self.config = config
        self.segmenter = segmenter or build_segmenter(config.model)
        self.class_names = self.segmenter.class_names
        self.encoder = encoder or ReidEncoder.from_config(config.reid, self.segmenter.device)
        self.analysis: Analysis | None = None

    # -- pass 1 ----------------------------------------------------------------------------

    def analyse(self, source: str | Path, max_frames: int | None = None,
                progress: ProgressFn | None = None) -> Analysis:
        """Detect, track, select crops, embed, link and measure dwell over the whole video."""
        if isinstance(source, LiveSource):
            raise ValueError(LIVE_REFUSAL)
        config = self.config
        started = time.perf_counter()
        info, stream = open_frames(Path(source), max_frames)
        total = info.total_frames if max_frames is None or info.total_frames is None \
            else min(info.total_frames, max_frames)
        width, height = info.resolution_wh
        fps = info.fps
        tracker = Tracker(fps, config.tracker)
        selection = config.selection
        window = max(1, seconds_to_frames(selection.window_seconds, fps))
        selector = CropSelector(window, selection.frames)
        # A track unseen for longer than the tracker's lost buffer (frames at 30 fps, scaled
        # to the video) cannot continue: its crops can be shrunk to the selection.
        stale = 2 * math.ceil(config.tracker.lost_track_buffer * fps / 30) + 1
        table = TrackTable()
        frames: list[FrameCache] = []
        fill = config.reid.fill if config.reid.crop == "mask" else None
        try:
            for index, frame in enumerate(stream):
                detections = self.segmenter.predict(frame)
                tracked = tracker.update(detections)
                ids = np.asarray(tracked.tracker_id if len(tracked) else [], dtype=int)
                boxes = np.asarray(tracked.xyxy, dtype=float).reshape(-1, 4)
                scores = np.asarray(tracked.confidence if tracked.confidence is not None
                                    else np.ones(len(tracked)), dtype=float)
                table.add(index, ids, boxes)
                covered = covered_fractions(boxes)   # by the other tracked people
                masks: list = []
                for k, track_id in enumerate(ids):
                    mask = tracked.mask[k] if tracked.mask is not None else None
                    good, score = crop_quality(
                        boxes[k], scores[k], covered[k], (width, height),
                        min_height=selection.min_height, max_covered=selection.max_covered,
                        min_confidence=selection.min_confidence,
                        border_margin=selection.border_margin)
                    cut = person_crop(frame, boxes[k], mask if fill is not None else None, fill)
                    selector.offer(int(track_id), index, good, score, cut)
                    masks.append(pack_mask(mask, boxes[k]) if mask is not None else None)
                frames.append(FrameCache(ids, boxes, scores, masks))
                if index % 50 == 0:
                    selector.compact(index, stale)
                if progress is not None:
                    progress(index + 1, total)
        finally:
            stream.close()
        if not frames:
            raise RuntimeError(f"No frames could be read from {source}")
        detect_seconds = time.perf_counter() - started

        # Candidates: the wider of the two gates, each linker applies its own.
        link = config.link
        max_gap = max(seconds_to_frames(link.max_gap_seconds, fps),
                      seconds_to_frames(link.motion_gap_seconds, fps))
        cands = candidates(table, frame_width=width, max_gap_frames=max_gap,
                           max_distance=max(link.max_distance, link.motion_distance),
                           min_track_frames=link.min_track_frames)

        # Embed only the sides that take part in a candidate pair, in batches.
        sides = sorted({(c.old, "last") for c in cands} | {(c.new, "first") for c in cands})
        selections: dict[tuple[int, str], list] = {}
        crops, owners = [], []
        for track_id, side in sides:
            first, last = selector.select(track_id)
            chosen = last if side == "last" else first
            selections[track_id, side] = chosen
            for offer in chosen:
                crops.append(offer.payload)
                owners.append((track_id, side))
        embed_started = time.perf_counter()
        vectors = self.encoder(crops) if crops else np.zeros((0, 1))
        embed_seconds = time.perf_counter() - embed_started
        pooled = {}
        for key in sides:
            rows = [i for i, owner in enumerate(owners) if owner == key]
            if rows:
                pooled[key] = pool(vectors[rows])
        similarity = {(c.old, c.new): round(cosine(pooled[c.old, "last"],
                                                   pooled[c.new, "first"]), 4)
                      for c in cands if (c.old, "last") in pooled and (c.new, "first") in pooled}

        links = {
            "none": [],
            "motion": link_motion(cands,
                                  max_gap_frames=seconds_to_frames(link.motion_gap_seconds, fps),
                                  max_distance=link.motion_distance),
            "appearance": link_appearance(cands, similarity, threshold=link.threshold,
                                          max_gap_frames=seconds_to_frames(link.max_gap_seconds,
                                                                           fps),
                                          max_distance=link.max_distance),
        }
        track_ids = table.ids
        identity = {name: identities(track_ids, found) for name, found in links.items()}

        # Dwell: every observation's zone (the anchor point), then visits per linker.
        polygons = [zone.to_pixels(width, height) for zone in config.zones]
        samples = {}
        for track_id in track_ids:
            rows = table.track(track_id)
            zones = zone_of(anchors(rows[:, 1:5], config.dwell.anchor), polygons)
            samples[track_id] = [(int(f), int(z)) for f, z in zip(rows[:, 0], zones, strict=True)]
        rule = {"grace_frames": seconds_to_frames(config.dwell.grace_seconds, fps),
                "min_dwell_frames": max(1, seconds_to_frames(config.dwell.min_dwell_seconds,
                                                             fps)),
                "zones": len(config.zone_names)}
        found_visits = {name: visits(identity_samples(samples, identity[name], links[name]),
                                     **rule) for name in LINKERS}

        self.analysis = Analysis(
            info=info, frames=frames, table=table, selections=selections, candidates=cands,
            similarity=similarity, links=links, identity=identity, visits=found_visits,
            timing={"seconds": round(time.perf_counter() - started, 2),
                    "detect_track_seconds": round(detect_seconds, 2),
                    "embed_seconds": round(embed_seconds, 3),
                    "ms_per_crop": round(1000 * embed_seconds / len(crops), 2) if crops else None},
            embedded_tracks=len({key[0] for key in pooled}), crops_embedded=len(crops),
            samples=samples)
        return self.analysis

    # -- pass 2: core.runner.FramePipeline --------------------------------------------------

    def start(self, info: VideoInfo) -> None:
        if self.analysis is None:
            raise RuntimeError("Call analyse(source) before running the pipeline: linking "
                               "needs the whole video first.")
        if info.resolution_wh != self.analysis.info.resolution_wh:
            raise ValueError("The video differs from the one analysed.")
        self.info = info
        self.linker = self.config.link.linker
        self.ident = self.analysis.identity[self.linker]
        width, height = info.resolution_wh
        self.polygons = [zone.to_pixels(width, height) for zone in self.config.zones]
        self.annotator = SceneAnnotator.from_config(info.resolution_wh, self.config.annotation)
        palette = self.config.annotation.palette
        self.palette = sv.ColorPalette.from_hex(palette) if palette else PALETTE
        self.flash = max(1, seconds_to_frames(self.config.flash_seconds, info.fps))
        self.link_at = {}
        for found in self.analysis.links[self.linker]:
            self.link_at[found.new] = found
        self.seen_ids: set[int] = set()
        self.seen_people: set[int] = set()
        self.links_shown = 0

    def _label(self, track_id: int) -> str:
        root = self.ident.get(track_id, track_id)
        return f"#{root}" if root == track_id else f"#{root} (#{track_id})"

    def process(self, frame: np.ndarray, index: int) -> np.ndarray:
        analysis = self.analysis
        assert analysis is not None
        scene = frame.copy()
        if self.polygons:
            draw_polygons(scene, self.polygons, colors=(0, 200, 255), fill_opacity=0.08,
                          labels=[zone.name for zone in self.config.zones])
        if index >= len(analysis.frames):
            return scene
        cache = analysis.frames[index]
        ids = [int(t) for t in cache.tracker_ids]
        roots = [self.ident.get(t, t) for t in ids]
        self.seen_ids.update(ids)
        self.seen_people.update(roots)
        if ids:
            masks = None
            if all(m is not None for m in cache.masks):
                masks = np.array([unpack_mask(m, frame.shape[:2]) for m in cache.masks])
            detections = sv.Detections(xyxy=cache.xyxy.astype(np.float32), mask=masks,
                                       confidence=cache.confidence.astype(np.float32),
                                       class_id=np.zeros(len(ids), dtype=int),
                                       tracker_id=np.array(ids))
            scene = self.annotator.draw(scene, detections, [self._label(t) for t in ids],
                                        color_index=roots)
        self._draw_links(scene, index, ids, cache)
        draw_panel(scene, [["tracker ids", len(self.seen_ids)],
                           ["people", len(self.seen_people)],
                           ["links", self.links_shown]],
                   title=f"{self.linker} linking   t = {index / self.info.fps:.1f} s",
                   anchor=self.config.panel)
        return scene

    def _draw_links(self, scene: np.ndarray, index: int, ids: list[int],
                    cache: FrameCache) -> None:
        analysis = self.analysis
        assert analysis is not None
        thickness = max(2, round(min(scene.shape[:2]) / 300))
        for row, track_id in enumerate(ids):
            found = self.link_at.get(track_id)
            if found is None:
                continue
            start = analysis.table.first_frame(track_id)
            if index == start:
                self.links_shown += 1
            if not 0 <= index - start < self.flash:
                continue
            root = self.ident.get(track_id, track_id)
            colour = self.palette.by_idx(root).as_bgr()
            old_rows = analysis.table.track(found.old)
            old_point = centres(old_rows[-1:, 1:5])[0].round().astype(int)
            new_point = centres(cache.xyxy[row:row + 1])[0].round().astype(int)
            cv2.line(scene, tuple(old_point), tuple(new_point), BLACK, thickness + 2,
                     cv2.LINE_AA)
            cv2.line(scene, tuple(old_point), tuple(new_point), colour, thickness, cv2.LINE_AA)
            cv2.circle(scene, tuple(old_point), thickness * 3, colour, -1, cv2.LINE_AA)
            x1, y1, x2, y2 = cache.xyxy[row].round().astype(int)
            if (index - start) % 6 < 4:   # the flash: a blinking white ring
                cv2.rectangle(scene, (x1 - 4, y1 - 4), (x2 + 4, y2 + 4), WHITE, thickness + 1,
                              cv2.LINE_AA)
            text = f"#{track_id} = #{root}"
            if found.similarity is not None:
                text += f", {found.similarity:.2f}"
            middle = (old_point + new_point) // 2   # the tag sits on the link line
            draw_tag(scene, text, (int(middle[0]), int(middle[1])), color=colour)

    # -- results ---------------------------------------------------------------------------

    def _people(self, linker: str) -> int:
        assert self.analysis is not None
        return len(set(self.analysis.identity[linker].values()))

    def table(self) -> list[dict]:
        """One row per linker and zone: ids, people, links, and the dwell figures."""
        analysis = self.analysis
        assert analysis is not None
        fps = analysis.info.fps
        rows = dwell_rows(analysis.visits, self.config.zone_names, fps)
        for row in rows:
            name = row["linker"]
            row_head = {"linker": name, "ids": len(analysis.table),
                        "people": self._people(name), "links": len(analysis.links[name])}
            row.update({**row_head, **{k: v for k, v in row.items() if k not in row_head}})
        return [{key: row[key] for key in ("linker", "ids", "people", "links", "zone",
                                           "visitors", "visits", "median_dwell_s",
                                           "mean_dwell_s", "max_dwell_s", "total_dwell_s")}
                for row in rows]

    def link_rows(self) -> list[dict]:
        analysis = self.analysis
        assert analysis is not None
        fps = analysis.info.fps
        rows = []
        for name in ("motion", "appearance"):
            for found in analysis.links[name]:
                start = analysis.table.first_frame(found.new)
                rows.append({
                    "linker": name, "old_id": found.old, "new_id": found.new,
                    "person": analysis.identity[name][found.new], "frame": start,
                    "time_s": round(start / fps, 2), "gap_s": round(found.gap_frames / fps, 2),
                    "distance": found.distance,
                    "similarity": analysis.similarity.get((found.old, found.new), ""),
                })
        return rows

    def candidate_rows(self) -> list[dict]:
        analysis = self.analysis
        assert analysis is not None
        fps = analysis.info.fps
        link = self.config.link
        motion = {(f.old, f.new) for f in analysis.links["motion"]}
        appearance = {(f.old, f.new) for f in analysis.links["appearance"]}
        rows = []
        for c in analysis.candidates:
            rows.append({
                "old_id": c.old, "new_id": c.new,
                "old_last_frame": analysis.table.last_frame(c.old),
                "new_first_frame": analysis.table.first_frame(c.new),
                "gap_s": round(c.gap_frames / fps, 2), "distance": c.distance,
                "similarity": analysis.similarity.get((c.old, c.new), ""),
                "in_motion_gate": int(c.gap_frames <= seconds_to_frames(
                    link.motion_gap_seconds, fps) and c.distance <= link.motion_distance),
                "in_appearance_gate": int(c.gap_frames <= seconds_to_frames(
                    link.max_gap_seconds, fps) and c.distance <= link.max_distance),
                "motion_link": int((c.old, c.new) in motion),
                "appearance_link": int((c.old, c.new) in appearance),
            })
        return rows

    def visit_rows(self) -> list[dict]:
        analysis = self.analysis
        assert analysis is not None
        fps = analysis.info.fps
        names = self.config.zone_names
        rows = []
        for name in LINKERS:
            members: dict[int, list[int]] = {}
            for track_id, root in analysis.identity[name].items():
                members.setdefault(root, []).append(track_id)
            for v in analysis.visits[name]:
                rows.append({
                    "linker": name, "person": v.key, "zone": names[v.zone],
                    "tracker_ids": " ".join(str(t) for t in sorted(members.get(v.key, [v.key]))),
                    "enter_time": round(v.enter_frame / fps, 2),
                    "exit_time": round((v.last_frame + 1) / fps, 2),
                    "dwell_s": round(v.frames / fps, 2),
                })
        return rows

    def similarity_split(self) -> tuple[list[float], list[float]]:
        """Similarities of candidates inside the appearance gate: linked and rejected."""
        rows = [r for r in self.candidate_rows() if r["in_appearance_gate"]
                and r["similarity"] != ""]
        linked = [float(r["similarity"]) for r in rows if r["appearance_link"]]
        rejected = [float(r["similarity"]) for r in rows if not r["appearance_link"]]
        return linked, rejected

    def summary(self) -> dict:
        analysis = self.analysis
        assert analysis is not None
        config = self.config
        linked, rejected = self.similarity_split()
        fps = analysis.info.fps
        return {
            "clip": config.clip if config.from_project else None,   # None: --source video
            "from_project": config.from_project,
            "model": {"backend": config.model.backend, "weights": config.model.weights,
                      "confidence": config.model.confidence, "imgsz": config.model.imgsz,
                      "device": self.segmenter.device},
            "tracker": config.tracker.model_dump(),
            "reid": {**config.reid.model_dump(), "imgsz": self.encoder.imgsz,
                     "device": self.encoder.device,
                     "tracks_embedded": analysis.embedded_tracks,
                     "crops_embedded": analysis.crops_embedded,
                     "ms_per_crop": analysis.timing["ms_per_crop"]},
            "analysis": {**analysis.timing,
                         "fps": round(len(analysis.frames) / analysis.timing["seconds"], 2)},
            "settings": {"selection": config.selection.model_dump(),
                         "link": config.link.model_dump(), "dwell": config.dwell.model_dump(),
                         "zones": config.zone_names},
            "linker_shown": config.link.linker,
            "tracker_ids": len(analysis.table),
            "candidates": len(analysis.candidates),
            "people": {name: self._people(name) for name in LINKERS},
            "links": {name: [{"old_id": f.old, "new_id": f.new,
                              "time_s": round(analysis.table.first_frame(f.new) / fps, 2),
                              "gap_s": round(f.gap_frames / fps, 2), "distance": f.distance,
                              "similarity": analysis.similarity.get((f.old, f.new))}
                             for f in analysis.links[name]] for name in LINKERS},
            "similarity": {"linked": describe(linked), "rejected": describe(rejected),
                           "bins": BINS, "linked_histogram": histogram(linked, BINS),
                           "rejected_histogram": histogram(rejected, BINS)},
            "dwell": dwell_rows(analysis.visits, config.zone_names, fps),
        }

    def finish(self, output_dir: Path, stem: str) -> dict[str, Path]:
        files = {}
        for label, rows, columns in (
                ("links", self.link_rows(), ["linker", "old_id", "new_id", "person", "frame",
                                              "time_s", "gap_s", "distance", "similarity"]),
                ("candidates", self.candidate_rows(), ["old_id", "new_id", "old_last_frame",
                                                       "new_first_frame", "gap_s", "distance",
                                                       "similarity"]),
                ("visits", self.visit_rows(), ["linker", "person", "zone", "tracker_ids",
                                                "enter_time", "exit_time", "dwell_s"])):
            path = output_dir / f"{stem}_{label}.csv"
            if rows:
                write_table(path, rows)
            else:
                path.write_text(",".join(columns) + "\n", encoding="utf-8")
            files[label] = path
        chart = output_dir / f"{stem}_similarity.png"
        cv2.imwrite(str(chart), similarity_chart(*self.similarity_split(),
                                                 self.config.link.threshold))
        files["chart"] = chart
        if self.config.contact_sheet and self.analysis and self.analysis.links[self.linker]:
            sheet = output_dir / f"{stem}_links.jpg"
            cv2.imwrite(str(sheet), self.contact_sheet(), [cv2.IMWRITE_JPEG_QUALITY, 90])
            files["contact_sheet"] = sheet
        return files

    def contact_sheet(self, height: int = 180, per_row: int = 3) -> np.ndarray:
        """For every link of the linker shown: the best crop of the old track's last seconds
        next to the best crop of the new track's first seconds, as the encoder saw them (mask
        cut), and the similarity."""
        analysis = self.analysis
        assert analysis is not None
        fps = analysis.info.fps
        tiles = []
        for found in analysis.links[self.linker]:
            pair = []
            for track_id, side in ((found.old, "last"), (found.new, "first")):
                chosen = analysis.selections.get((track_id, side)) or []
                crop = chosen[0].payload if chosen else np.zeros((height, 60, 3), np.uint8)
                scale = height / max(1, crop.shape[0])
                pair.append(cv2.resize(crop, (max(1, round(crop.shape[1] * scale)), height)))
            body = np.hstack([pair[0], np.full((height, 6, 3), 255, np.uint8), pair[1]])
            tile_w = max(body.shape[1], 230)
            tile = np.zeros((height + 44, tile_w, 3), np.uint8)
            tile[:height, :body.shape[1]] = body
            root = analysis.identity[self.linker][found.new]
            sim = "" if found.similarity is None else f"  {found.similarity:.2f}"
            cv2.putText(tile, f"#{found.new} = #{root}{sim}", (4, height + 18), FONT, 0.5,
                        WHITE, 1, cv2.LINE_AA)
            cv2.putText(tile, f"t {analysis.table.first_frame(found.new) / fps:.1f} s  gap "
                              f"{found.gap_frames / fps:.1f} s", (4, height + 38), FONT, 0.45,
                        (200, 200, 200), 1, cv2.LINE_AA)
            tiles.append(tile)
        width = max(t.shape[1] for t in tiles)
        tiles = [np.hstack([t, np.zeros((t.shape[0], width - t.shape[1], 3), np.uint8)])
                 for t in tiles]
        rows = []
        for start in range(0, len(tiles), per_row):
            row = tiles[start:start + per_row]
            row += [np.zeros_like(tiles[0])] * (per_row - len(row))
            rows.append(np.hstack([np.hstack([t, np.full((t.shape[0], 8, 3), 40, np.uint8)])
                                   for t in row]))
        return np.vstack(rows)


def similarity_chart(linked: list[float], rejected: list[float], threshold: float,
                     size: tuple[int, int] = (720, 360)) -> np.ndarray:
    """Histogram of the similarities of the candidates inside the appearance gate: linked
    (green) and rejected (grey), with the threshold."""
    width, height = size
    image = np.full((height, width, 3), 255, np.uint8)
    left, right, top, bottom = 50, width - 20, 40, height - 45
    bins = np.array(BINS)
    a, b = np.array(histogram(linked, BINS)), np.array(histogram(rejected, BINS))
    peak = max(1, int((a + b).max()))
    bar = (right - left) / len(a)

    def x_of(value: float) -> int:
        return round(left + (value - bins[0]) / (bins[-1] - bins[0]) * (right - left))

    for i, (n_linked, n_rejected) in enumerate(zip(a, b, strict=True)):
        x0 = round(left + i * bar) + 1
        x1 = round(left + (i + 1) * bar) - 1
        h_rej = round(n_rejected / peak * (bottom - top))
        h_link = round(n_linked / peak * (bottom - top))
        cv2.rectangle(image, (x0, bottom - h_rej), (x1, bottom), (170, 170, 170), -1)
        cv2.rectangle(image, (x0, bottom - h_rej - h_link), (x1, bottom - h_rej),
                      (90, 170, 40), -1)
    cv2.line(image, (left, bottom), (right, bottom), (60, 60, 60), 1)
    for value in (-0.2, 0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
        x = x_of(value)
        cv2.line(image, (x, bottom), (x, bottom + 4), (60, 60, 60), 1)
        cv2.putText(image, f"{value:.1f}", (x - 12, bottom + 18), FONT, 0.4, (60, 60, 60), 1,
                    cv2.LINE_AA)
    x = x_of(threshold)
    cv2.line(image, (x, top - 10), (x, bottom), (40, 40, 200), 2)
    cv2.putText(image, f"threshold {threshold:.2f}", (x + 4, top), FONT, 0.45, (40, 40, 200), 1,
                cv2.LINE_AA)
    cv2.putText(image, f"Candidates in the gate: linked {len(linked)} (green), rejected "
                       f"{len(rejected)} (grey); max per bar {peak}", (left, 22), FONT, 0.45,
                (30, 30, 30), 1, cv2.LINE_AA)
    cv2.putText(image, "appearance similarity (cosine)", (left + 200, height - 8), FONT, 0.45,
                (60, 60, 60), 1, cv2.LINE_AA)
    return image
