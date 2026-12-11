"""Video search, indexing stage: run the prompt-free YOLOE model over every Nth frame and keep
everything it sees, under every name it gives, in a compact index file.

No query is needed here. The model's whole built-in vocabulary (4,585 names, minus the names
that describe people by gender, age, ethnicity, religion or appearance: ``logic.DENIED``)
competes for every box; each kept box is stored with its time, name, confidence and a link to
the same object in the previous sampled frame (``logic.TrackLinker``). The ``finish`` hook
writes ``<stem>_index.json`` and ``<stem>_names.csv``; searching happens later, from the
index alone (:mod:`results`).

The module imports nothing heavy at load time (the model and supervision are imported when a
pipeline is built), so ``run.py --search-only`` can use the config schema below and still
answer in a fraction of a second.
"""

from __future__ import annotations

import zlib
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import numpy as np
from logic import (
    DENIED,
    Detection,
    MomentSettings,
    TrackLinker,
    VideoIndex,
    Vocabulary,
    name_rows,
)
from pydantic import Field
from report import PALETTE, clock, draw_box

from core.config import ProjectConfig, StrictModel
from core.runner import write_table

if TYPE_CHECKING:
    from core.models import Segmenter
    from core.video import VideoInfo


class IndexConfig(StrictModel):
    """How the video is sampled and drawn while indexing."""

    every_s: float = Field(0.25, gt=0.0)
    """Run the model on one frame every this many seconds (rounded to whole frames)."""
    link_iou: float = Field(0.3, ge=0.0, le=1.0)
    """Overlap with a box of the previous sampled frame that makes it the same object."""
    draw_confidence: float = Field(0.3, ge=0.0, le=1.0)
    """Boxes drawn on the indexing video (everything above ``model.confidence`` is stored)."""
    max_draw_area: float = Field(0.5, gt=0.0, le=1.0)
    """Boxes covering more of the frame are scene names ("city square", "harbor"): stored,
    not drawn."""
    top_names: int = Field(15, ge=1)
    """Names in the on-screen summary table (``<stem>_names.csv`` has all of them)."""


class SearchConfig(StrictModel):
    """How queries become moments and what is written."""

    queries: list[str] = Field(default_factory=lambda: ["person", "bus", "trash can", "dog"])
    """Example queries run by the default command (``--query`` replaces them)."""
    confidence: float = Field(0.3, ge=0.0, le=1.0)
    """Detections below this are ignored by a search (the index keeps everything above
    ``model.confidence``, so it can be lowered without indexing again)."""
    gap_s: float = Field(1.0, ge=0.0)
    """Hits closer than this belong to one moment (bridges a flickering name)."""
    min_hits: int = Field(2, ge=1)
    """Sampled frames with a hit that a moment needs (drops one-frame flickers)."""
    follow_tracks: float | None = Field(None, gt=0.0, le=1.0)
    """Opt-in: when this share of a linked object's detections carry a searched name, its
    other detections count too, whatever the model called them (``logic.MomentSettings``)."""
    video: Literal["none", "moments", "full"] = "moments"
    """Result video: only the moments, the whole video with matches boxed, or none."""
    pad_s: float = Field(0.5, ge=0.0)
    """Seconds of video kept before and after each moment in the moments video."""
    columns: int = Field(4, ge=1, le=8)
    """Tiles per row of the contact sheet."""
    list_limit: int = Field(40, ge=1)
    """Names printed by ``--list``."""

    def moment_settings(self) -> MomentSettings:
        return MomentSettings(self.confidence, self.gap_s, self.min_hits, self.follow_tracks)


class VideoSearchConfig(ProjectConfig):
    """``config.yaml`` schema."""

    index: IndexConfig = Field(default_factory=IndexConfig)
    search: SearchConfig = Field(default_factory=SearchConfig)


def index_vocabulary(classes: list[str], vocabulary: Vocabulary) -> list[str]:
    """Names the model may use: ``model.classes`` when set, else the whole vocabulary; never
    a denied name.

    Each class is normalised the way the model backend normalises prompts (spaces trimmed
    and collapsed) before the deny check, and must be a name of the vocabulary: a free-text
    prompt such as "old man" would let a text-prompt model look for people by appearance.
    """
    if not classes:
        return [name for name in vocabulary.names if name.lower() not in DENIED]
    names: list[str] = []
    unknown: list[str] = []
    for raw in classes:
        name = " ".join(str(raw).split())
        if name.lower() in DENIED:
            continue
        spelling = vocabulary.spelling(name)
        if spelling is None:
            unknown.append(name)
        elif spelling not in names:
            names.append(spelling)
    if unknown:
        raise ValueError(f"model.classes must be names of the vocabulary; not in it: "
                         f"{', '.join(unknown)}")
    return names


def name_colour(name: str) -> tuple[int, int, int]:
    return PALETTE[zlib.crc32(name.encode("utf-8")) % len(PALETTE)]


class VideoSearchPipeline:
    """Implements ``core.runner.FramePipeline``: the indexing pass."""

    def __init__(self, config: VideoSearchConfig, segmenter: Segmenter | None = None) -> None:
        self.config = config
        self.denied_left_out = 0
        if segmenter is None:
            from core.models import build_segmenter  # heavy: imports supervision, ultralytics

            if (config.model.options or {}).get("synonyms"):
                raise ValueError("video-search takes no model.options.synonyms: they would send "
                                 "prompts past the deny-list (use the search-side synonym "
                                 "table instead).")
            vocabulary = Vocabulary.from_file()
            names = index_vocabulary(list(config.model.classes), vocabulary)
            self.denied_left_out = len(config.model.classes or vocabulary.names) - len(names)
            segmenter = build_segmenter(config.model.model_copy(update={"classes": names}))
        self.segmenter = segmenter
        self.class_names = segmenter.class_names

    # --- runner contract -------------------------------------------------------------------

    def start(self, info: VideoInfo) -> None:
        self.info = info
        self.every_frames = max(1, round(info.fps * self.config.index.every_s))
        self.next_frame = 0
        self.linker = TrackLinker(self.config.index.link_iou)
        self.index = VideoIndex(source=self.source_name(), width=info.width,
                                height=info.height, fps=info.fps,
                                frames=info.total_frames or 0, sampled=[], detections=[],
                                model=self.model_info())
        self.last: list = []
        self.frames_seen = 0
        self.frame_area = float(info.width * info.height)

    def process(self, frame: np.ndarray, index: int) -> np.ndarray:
        self.frames_seen = index + 1
        if index >= self.next_frame:
            self.last = self.sample(frame, index)
            self.next_frame = index + self.every_frames
        return self.draw(frame, index)

    def table(self) -> list[dict]:
        self._close()
        rows = name_rows(self.index, self.config.index.draw_confidence,
                         self.config.index.top_names)
        return [{key: row[key] for key in ("name", "frames", "share_pct", "first_s",
                                           "last_s", "peak_conf")} for row in rows]

    def summary(self) -> dict:
        self._close()
        index = self.index
        names = {d.name for d in index.detections}
        return {
            "model": self.model_info(),
            "sampling": {"every_s": round(self.every_frames / index.fps, 4),
                         "every_frames": self.every_frames,
                         "sampled_frames": len(index.sampled)},
            "index": {"detections": len(index.detections), "names": len(names),
                      "objects_linked": len({d.track for d in index.detections}),
                      "seconds": round(index.duration_s, 2)},
        }

    def finish(self, output_dir: Path, stem: str) -> dict[str, Path]:
        """Write the index and the full list of names seen."""
        self._close()
        index_path = self.index.save(output_dir / f"{stem}_index.json")
        names_path = write_table(output_dir / f"{stem}_names.csv",
                                 name_rows(self.index, self.config.model.confidence))
        return {"index": index_path, "names": names_path}

    # --- helpers ---------------------------------------------------------------------------

    def source_name(self) -> str:
        source = self.config.source
        return getattr(source, "name", str(source))

    def model_info(self) -> dict:
        model = self.config.model
        return {"backend": model.backend, "weights": model.weights, "imgsz": model.imgsz,
                "min_confidence": model.confidence, "iou": model.iou,
                "duplicate_iou": model.duplicate_iou,
                "device": getattr(self.segmenter, "device", "?"),
                "names_offered": len(self.class_names),
                "denied_left_out": self.denied_left_out,
                "every_s": self.config.index.every_s, "link_iou": self.config.index.link_iou}

    def sample(self, frame: np.ndarray, index: int) -> list:
        detections = self.segmenter.predict(frame)
        self.index.sampled.append(index)
        if len(detections) == 0:
            self.linker.update([])
            return []
        boxes = detections.xyxy.astype(float).tolist()
        names = [self.class_names[int(class_id)] for class_id in detections.class_id]
        confidences = [float(c) for c in detections.confidence]
        keep = [i for i, name in enumerate(names) if name.lower() not in DENIED]
        boxes = [boxes[i] for i in keep]
        tracks = self.linker.update(boxes)
        stored = [Detection(index, names[i], confidences[i], tuple(box), track)
                  for i, box, track in zip(keep, boxes, tracks, strict=True)]
        self.index.detections.extend(stored)
        return stored

    def draw(self, frame: np.ndarray, index: int) -> np.ndarray:
        settings = self.config.index
        scene = frame.copy()
        shown = 0
        for d in sorted(self.last, key=lambda d: d.conf):
            area = (d.box[2] - d.box[0]) * (d.box[3] - d.box[1]) / self.frame_area
            if d.conf < settings.draw_confidence or area > settings.max_draw_area:
                continue
            draw_box(scene, d.box, name_colour(d.name), f"{d.name} {d.conf:.2f}", 2)
            shown += 1
        from core.annotate import draw_panel  # imported here: it pulls in supervision

        names = {d.name for d in self.index.detections
                 if d.conf >= settings.draw_confidence}
        draw_panel(scene, [["time", clock(index / self.info.fps)],
                           ["frames looked at", str(len(self.index.sampled))],
                           ["objects in view", str(shown)],
                           ["names so far", str(len(names))]], title="Indexing")
        return scene

    def _close(self) -> None:
        """Set the frame count to the frames processed (``--max-frames``, live sources)."""
        self.index.frames = self.frames_seen or self.index.frames
        if self.index.model.get("device") != getattr(self.segmenter, "device", "?"):
            self.index.model = self.model_info()
