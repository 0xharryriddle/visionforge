"""Text reading: spot and read words every few frames -> link the readings of the same text
across frames -> vote -> a text log (one entry per physical text) and a word search.

The model wrapper lives in ``text_model.py`` and the merging, voting and search in
``logic.py``; this file wires them together and decides what the result looks like.
"""

from __future__ import annotations

import csv
from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np
from logic import (
    FailedReads,
    LinkSettings,
    Reading,
    SettleSettings,
    TextEntry,
    TextLog,
    describe_position,
    find,
    format_clock,
    match_key,
    point_in_polygon,
    relative_box,
    to_ascii,
)
from pydantic import Field, field_validator
from text_model import RecognizerConfig, TextModel, TextSpotter

from core.annotate import BLACK, FONT, draw_panel, text_scale
from core.config import PolygonConfig, ProjectConfig, StrictModel
from core.runner import write_table
from core.video import VideoInfo

CONFIRMED = (80, 200, 80)      # BGR: green - an entry of the text log
PENDING = (170, 170, 170)      # grey - read, but not on enough frames yet
FOUND = (230, 60, 230)         # magenta - matches a search word
IGNORED = (90, 90, 90)

TABLE_COLUMNS = ["id", "text", "first_seen", "last_seen", "first_seen_s", "last_seen_s",
                 "readings", "sightings", "best_confidence", "mean_confidence", "agreement",
                 "where", "best_frame", "x0", "y0", "x1", "y1"]
"""Columns of :meth:`TextReadingPipeline.table` (``<stem>_summary.csv``)."""
READING_COLUMNS = ["frame", "time_s", "entry", "confirmed", "read", "text", "confidence",
                   "x0", "y0", "x1", "y1"]
"""Columns of :meth:`TextReadingPipeline.reading_rows` (``<stem>_readings.csv``)."""


def write_csv(path: Path, rows: list[dict], columns: list[str]) -> Path:
    """``core.runner.write_table``, but an empty table still gets its header ``columns``
    (``write_table`` takes the columns from the rows)."""
    if rows:
        return write_table(path, rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        csv.writer(handle).writerow(columns)
    return path


class LinkConfig(StrictModel):
    """How readings on different frames are joined into one text (see ``logic.TextLog``)."""

    min_similarity: float = Field(0.6, ge=0.0, le=1.0)
    min_iou: float = Field(0.2, ge=0.0, le=1.0)
    max_shift: float = Field(2.0, ge=0.0)
    max_gap_s: float = Field(4.0, gt=0)
    follow_camera: bool = True
    """Estimate how far a moving camera shifted the picture (``logic.estimate_shift``) and
    allow for it when matching positions."""


class SettleConfig(StrictModel):
    """Stop reading a text on every read frame once it is known (see ``logic.SettleSettings``)."""

    enabled: bool = True
    min_reads: int = Field(4, ge=1)
    min_agreement: float = Field(0.75, ge=0.0, le=1.0)
    max_reads: int = Field(12, ge=1)
    min_iou: float = Field(0.6, ge=0.0, le=1.0)
    reread_after_s: float = Field(1.0, ge=0.0)
    skip_unreadable: bool = True
    """A box at a place that could not be read (nothing, or below ``min_text_confidence``) is
    not read again there for ``reread_after_s`` seconds (``logic.FailedReads``) - unless a
    text of the log is at that place."""


class OverlayConfig(StrictModel):
    """What is drawn on the video."""

    show_pending: bool = True
    """Draw words that are not (yet) confirmed, in grey."""
    log_rows: int = Field(8, ge=0)
    """Rows of the on-screen text log (most recently seen first); 0 hides it."""


class TextReadingConfig(ProjectConfig):
    """``config.yaml`` schema: the shared project fields plus reading, linking and search."""

    recognizer: RecognizerConfig = Field(default_factory=RecognizerConfig)
    read_every: int = Field(3, ge=1)
    """Run the models on every N-th frame; the last reading stays on screen in between."""
    min_text_height: float = Field(8, ge=0)
    """Word boxes less tall than this (pixels) are not read: too small to read reliably."""
    min_text_confidence: float = Field(0.5, ge=0.0, le=1.0)
    """Readings below this recognizer confidence are dropped before linking."""
    link: LinkConfig = Field(default_factory=LinkConfig)
    settle: SettleConfig = Field(default_factory=SettleConfig)
    min_readings: int = Field(3, ge=1)
    """An entry counts once it has been read on this many frames."""
    min_length: int = Field(1, ge=1)
    """... and has at least this many letters or digits."""
    drop_fragments: bool = True
    """Drop an entry that is a piece of a longer one ("HAMB" inside "HAMBURG")."""
    find: list[str] = Field(default_factory=list)
    """Words to search the log for; hits are highlighted on the video and listed in the JSON."""
    find_similarity: float = Field(0.8, ge=0.0, le=1.0)
    """1 = exact (ignoring case, accents, spaces, punctuation); lower allows misreadings."""
    ignore_regions: list[PolygonConfig] = Field(default_factory=list)
    """Parts of the frame that are not read and are blurred in the output video (a number
    plate, a screen); ``[]`` reads everything."""
    overlay: OverlayConfig = Field(default_factory=OverlayConfig)

    @field_validator("ignore_regions", "find", mode="before")
    @classmethod
    def _null_means_none(cls, value):
        return [] if value is None else value

    @field_validator("find")
    @classmethod
    def _check_find(cls, value: list[str]) -> list[str]:
        for word in value:
            if not match_key(str(word)):
                raise ValueError(f"find: {word!r} has no letters or digits")
        return [str(word) for word in value]


class TextReadingPipeline:
    """Implements ``core.runner.FramePipeline`` (with ``finish`` for the extra files)."""

    def __init__(self, config: TextReadingConfig, model: TextModel | None = None) -> None:
        self.config = config
        self.model = model or TextSpotter(config.model, config.recognizer)

    # -- FramePipeline -------------------------------------------------------------------

    def start(self, info: VideoInfo) -> None:
        self.info = info
        link = self.config.link
        self.log = TextLog(LinkSettings(**link.model_dump(exclude={"follow_camera"})))
        self.shifts: list[tuple[float, float]] = []
        self.settle = SettleSettings(**self.config.settle.model_dump(
            exclude={"skip_unreadable"}))
        self.failed = FailedReads()
        self.ignore_px = [region.to_pixels(info.width, info.height)
                          for region in self.config.ignore_regions]
        self.ignore_mask = None
        if self.ignore_px:
            self.ignore_mask = np.zeros((info.height, info.width), np.uint8)
            cv2.fillPoly(self.ignore_mask, [p.reshape(-1, 1, 2) for p in self.ignore_px], 255)
        self.last_read: int | None = None
        self.on_screen: list[tuple[Reading, int]] = []
        self.crops: dict[int, np.ndarray] = {}
        self.frames_read = 0
        self.words_detected = 0
        self.words_recognised = 0
        self.not_read = 0
        self.not_read_failed = 0
        self.low_confidence = 0
        self.in_ignored = 0
        self.too_small = 0
        self.last_time = 0.0

    def process(self, frame: np.ndarray, index: int) -> np.ndarray:
        self.last_time = index / self.info.fps
        if self.last_read is None or index - self.last_read >= self.config.read_every:
            self.last_read = index
            self._read(frame, index)
        scene = frame.copy()
        if self.ignore_mask is not None:
            self._blur_ignored(scene)
        self._draw_words(scene)
        self._draw_log(scene)
        return scene

    def table(self) -> list[dict]:
        """The text log: one row per confirmed entry, in order of first appearance."""
        rows = []
        for entry in self.entries():
            info = self.entry_info(entry)
            box = info.pop("box")
            info.pop("variants")
            rows.append({**info, "x0": box[0], "y0": box[1], "x1": box[2], "y1": box[3]})
        return rows

    def summary(self) -> dict:
        model = self.config.model
        entries = self.entries()
        confirmed_ids = {entry.id for entry in entries}
        enough = [entry for entry in self.log.entries
                  if len(entry.reads) >= self.config.min_readings
                  and len(entry.key) >= self.config.min_length]
        return {
            "model": {"detector": model.weights, "imgsz": model.imgsz,
                      "confidence": model.confidence, "device": self.model.device,
                      "recognizer": self.config.recognizer.weights,
                      "recognizer_device": self.model.recognizer_device},
            "read_every": self.config.read_every,
            "frames_read": self.frames_read,
            "camera_shift_px": {
                "largest_per_read": round(max((float(np.hypot(*s)) for s in self.shifts),
                                              default=0.0), 1),
                "reads_with_shift_over_5px": int(sum(np.hypot(*s) > 5 for s in self.shifts))},
            "words": {
                "detected": self.words_detected,
                "not_read_ignore_region": self.in_ignored,
                "not_read_too_small": self.too_small,
                "not_read_settled": self.not_read,
                "not_read_failed_before": self.not_read_failed,
                "recognised": self.words_recognised,
                "dropped_low_confidence": self.low_confidence,
                "readings_kept": sum(len(entry.reads) for entry in self.log.entries),
            },
            "entries": len(entries),
            "entries_not_confirmed": {
                "too_few_readings_or_too_short": len(self.log.entries) - len(enough),
                "fragments": len([e for e in enough if e.id not in confirmed_ids]),
            },
            "settings": {"min_text_height": self.config.min_text_height,
                         "min_text_confidence": self.config.min_text_confidence,
                         "min_readings": self.config.min_readings,
                         "min_length": self.config.min_length,
                         "link": self.config.link.model_dump(),
                         "settle": self.config.settle.model_dump()},
            "log": [self.entry_info(entry) for entry in entries],
            "search": self.search(),
        }

    def finish(self, output_dir: Path, stem: str) -> dict[str, Path]:
        """Every raw reading as a CSV, and a picture of the log (best crop of each entry)."""
        output_dir = Path(output_dir)
        readings = write_csv(output_dir / f"{stem}_readings.csv", self.reading_rows(),
                             READING_COLUMNS)
        if not self.entries():  # the runner wrote the empty log without a header
            write_csv(output_dir / f"{stem}_summary.csv", [], TABLE_COLUMNS)
        sheet = output_dir / f"{stem}_log.jpg"
        if not cv2.imwrite(str(sheet), self.render_log()):
            raise OSError(f"Could not write {sheet}")
        return {"readings": readings, "log image": sheet}

    # -- results -------------------------------------------------------------------------

    def entries(self) -> list[TextEntry]:
        return self.log.confirmed(self.config.min_readings, self.config.min_length,
                                  self.config.drop_fragments)

    def entry_info(self, entry: TextEntry) -> dict:
        text, agreement = entry.voted()
        best = entry.best
        width, height = self.info.width, self.info.height
        return {
            "id": entry.id,
            "text": text,
            "first_seen": format_clock(entry.first.time_s),
            "last_seen": format_clock(entry.last.time_s),
            "first_seen_s": round(entry.first.time_s, 2),
            "last_seen_s": round(entry.last.time_s, 2),
            "readings": len(entry.reads),
            "sightings": len(entry.readings) - len(entry.reads),
            "best_confidence": round(best.confidence, 3),
            "mean_confidence": round(float(np.mean([r.confidence for r in entry.reads])), 3),
            "agreement": round(agreement, 3),
            "where": describe_position(best.box, width, height),
            "best_frame": best.frame,
            "box": relative_box(best.box, width, height),
            "variants": entry.variants(),
        }

    def search(self, words: list[str] | None = None) -> dict[str, list[dict]]:
        """For each search word: the entries it appears in, with when and where."""
        words = self.config.find if words is None else words
        entries = self.entries()
        results = {}
        for word in words:
            hits = find(entries, word, self.config.find_similarity)
            results[word] = [{**{key: info[key] for key in (
                "id", "text", "first_seen", "last_seen", "first_seen_s", "last_seen_s", "where",
                "box")}, "match": round(score, 3)}
                for entry, score in hits for info in [self.entry_info(entry)]]
        return results

    def reading_rows(self) -> list[dict]:
        confirmed = {entry.id for entry in self.entries()}
        rows = []
        for entry in self.log.entries:
            for reading in entry.readings:
                rows.append({
                    "frame": reading.frame, "time_s": round(reading.time_s, 3),
                    "entry": entry.id, "confirmed": entry.id in confirmed,
                    "read": reading.read,
                    "text": reading.text if reading.read else "",
                    "confidence": round(reading.confidence, 3) if reading.read else "",
                    "x0": round(reading.box[0], 1), "y0": round(reading.box[1], 1),
                    "x1": round(reading.box[2], 1), "y1": round(reading.box[3], 1)})
        return sorted(rows, key=lambda row: (row["frame"], row["entry"]))

    def render_log(self, max_rows: int = 40) -> np.ndarray:
        """The text log as a picture: the best crop of every entry next to its voted text."""
        entries = self.entries()[:max_rows]
        row_h, crop_w, text_w = 56, 360, 560
        sheet = np.full((max(1, len(entries)) * row_h + 40, crop_w + text_w, 3), 255, np.uint8)
        cv2.putText(sheet, f"Text log: {len(self.entries())} entries", (10, 28), FONT, 0.7,
                    BLACK, 2, cv2.LINE_AA)
        for row, entry in enumerate(entries):
            top = 40 + row * row_h
            crop = self.crops.get(entry.id)
            if crop is not None and crop.size:
                scale = min((row_h - 8) / crop.shape[0], (crop_w - 10) / crop.shape[1])
                small = cv2.resize(crop, (max(1, round(crop.shape[1] * scale)),
                                          max(1, round(crop.shape[0] * scale))))
                sheet[top + 4:top + 4 + small.shape[0], 5:5 + small.shape[1]] = small
            label = f"#{entry.id} {to_ascii(entry.text)}"
            seen = (f"{format_clock(entry.first.time_s)}-{format_clock(entry.last.time_s)}, "
                    f"read {len(entry.reads)}x, agreement {entry.voted()[1]:.0%}")
            cv2.putText(sheet, label, (crop_w + 10, top + 24), FONT, 0.7, BLACK, 2, cv2.LINE_AA)
            cv2.putText(sheet, seen, (crop_w + 10, top + 46), FONT, 0.5, (90, 90, 90), 1,
                        cv2.LINE_AA)
            cv2.line(sheet, (0, top + row_h - 1), (sheet.shape[1], top + row_h - 1),
                     (225, 225, 225), 1)
        return sheet

    # -- helpers -------------------------------------------------------------------------

    def _read(self, frame: np.ndarray, index: int) -> None:
        """Detect words; read those that are not settled; link everything into the log."""
        corners, _ = self.model.detect(frame)
        corners = np.asarray(corners, dtype=np.float32).reshape(-1, 4, 2)
        self.frames_read += 1
        self.words_detected += len(corners)
        time_s = index / self.info.fps
        boxes = [tuple(float(v) for v in (*box.min(axis=0), *box.max(axis=0)))
                 for box in corners]
        keep = []
        for i, box in enumerate(boxes):
            centre = ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)
            if any(point_in_polygon(centre, polygon) for polygon in self.ignore_px):
                self.in_ignored += 1
            elif _short_side(corners[i]) < self.config.min_text_height:
                self.too_small += 1
            else:
                keep.append(i)
        if self.config.link.follow_camera:
            self.shifts.append(self.log.follow([boxes[i] for i in keep], time_s))
        settled = self.log.settled_matches([boxes[i] for i in keep], time_s, self.settle)
        on_screen = []
        for position, entry in settled.items():
            i = keep[position]
            on_screen.append((self.log.sight(entry, time_s, index, boxes[i], corners[i]),
                              entry.id))
        self.not_read += len(settled)
        to_read = [i for position, i in enumerate(keep) if position not in settled]
        if self.config.settle.skip_unreadable:
            settle = self.config.settle
            left = [i for i in to_read
                    if self.log.known_place(boxes[i], time_s, settle.min_iou)
                    or not self.failed.covers(boxes[i], time_s, settle.reread_after_s,
                                              settle.min_iou, self.log.camera)]
            self.not_read_failed += len(to_read) - len(left)
            to_read = left
        reads = self.model.read_boxes(frame, corners[to_read]) if to_read else []
        self.words_recognised += len(to_read)
        readings = []
        for i, (text, confidence) in zip(to_read, reads, strict=True):
            if not text.strip() or confidence < self.config.min_text_confidence:
                self.failed.add(time_s, boxes[i], self.log.camera)
                if text.strip():
                    self.low_confidence += 1
                continue
            readings.append(Reading(
                time_s=time_s, frame=index, text=str(text), confidence=float(confidence),
                box=boxes[i], corners=tuple((float(x), float(y)) for x, y in corners[i])))
        ids = self.log.update(readings)
        by_id = {entry.id: entry for entry in self.log.entries}
        for reading, entry_id in zip(readings, ids, strict=True):
            if by_id[entry_id].best is reading:  # keep a picture of the best reading
                self.crops[entry_id] = _crop(frame, reading.box)
        self.on_screen = on_screen + list(zip(readings, ids, strict=True))

    def _blur_ignored(self, scene: np.ndarray) -> None:
        blurred = cv2.blur(scene, (41, 41))
        mask = self.ignore_mask.astype(bool)
        scene[mask] = blurred[mask]
        cv2.polylines(scene, [p.reshape(-1, 1, 2) for p in self.ignore_px], True, IGNORED, 2,
                      cv2.LINE_AA)

    def _state(self, entry: TextEntry) -> tuple[int, int, int] | None:
        """Colour of an entry on screen; ``None`` = not drawn."""
        confirmed = (len(entry.reads) >= self.config.min_readings
                     and len(entry.key) >= self.config.min_length)
        if confirmed and any(find([entry], word, self.config.find_similarity)
                             for word in self.config.find):
            return FOUND
        if confirmed:
            return CONFIRMED
        return PENDING if self.config.overlay.show_pending else None

    def _draw_words(self, scene: np.ndarray) -> None:
        by_id = {entry.id: entry for entry in self.log.entries}
        thickness = max(2, round(min(scene.shape[:2]) / 360))
        scale = text_scale(scene) * 0.9
        text_thickness = max(1, round(scale * 1.8))
        pad = max(2, round(4 * scale))
        shown = []
        for reading, entry_id in self.on_screen:
            entry = by_id[entry_id]
            colour = self._state(entry)
            if colour is None:
                continue
            corners = np.rint(np.array(reading.corners or _box_corners(reading.box))).astype(
                np.int32).reshape(-1, 1, 2)
            cv2.polylines(scene, [corners], True, colour, thickness, cv2.LINE_AA)
            shown.append((reading, entry, colour))
        # Labels after all outlines, each where it covers no other label or word if possible.
        words = [reading.box for reading, _, _ in shown]
        placed: list[tuple[int, int, int, int]] = []
        for reading, entry, colour in sorted(shown, key=lambda s: (s[0].box[1], s[0].box[0])):
            label = to_ascii(entry.text)
            (width, height), baseline = cv2.getTextSize(label, FONT, scale, text_thickness)
            size = (width + 2 * pad, height + baseline + 2 * pad)
            x0, y0, x1, y1 = place_label(reading.box, size, placed, words, scene.shape[:2])
            placed.append((x0, y0, x1, y1))
            cv2.rectangle(scene, (x0, y0), (x1, y1), colour, -1)
            cv2.putText(scene, label, (x0 + pad, y1 - pad - baseline), FONT, scale, BLACK,
                        text_thickness, cv2.LINE_AA)

    def _draw_log(self, scene: np.ndarray) -> None:
        rows_wanted = self.config.overlay.log_rows
        if rows_wanted <= 0:
            return
        entries = sorted(self.entries(), key=lambda e: (-e.last.time_s, e.id))[:rows_wanted]
        rows = [[f"#{entry.id}", _shorten(to_ascii(entry.text), 18),
                 format_clock(entry.first.time_s)] for entry in entries]
        title = f"Text log: {len(self.entries())} texts"
        if not rows:
            rows = [["", "(nothing yet)", ""]]
        draw_panel(scene, rows, title=title, header=["id", "text", "first seen"],
                   anchor="top-left", opacity=0.65)


def place_label(box: Sequence[float], size: tuple[int, int],
                placed: Sequence[Sequence[int]], words: Sequence[Sequence[float]],
                frame_shape: tuple[int, int]) -> tuple[int, int, int, int]:
    """Where to put a ``size = (width, height)`` label for the word in ``box``: above it,
    below it, right of it or left of it - the first spot inside the frame that covers no label
    in ``placed`` and no other word in ``words``; if every spot covers something, the one that
    covers the least area. Returns ``x0, y0, x1, y1``."""
    frame_h, frame_w = frame_shape
    width, height = size
    bx0, by0, bx1, by1 = (int(round(v)) for v in box)
    middle = (by0 + by1 - height) // 2
    spots = [(bx0, by0 - 2 - height), (bx0, by1 + 2), (bx1 + 3, middle),
             (bx0 - 3 - width, middle)]
    best, best_cover = None, None
    for x, y in spots:
        x = min(max(0, x), frame_w - width)
        y = min(max(0, y), frame_h - height)
        spot = (x, y, x + width, y + height)
        cover = sum(_overlap_area(spot, other) for other in placed) + sum(
            _overlap_area(spot, word) for word in words if tuple(word) != tuple(box))
        if best_cover is None or cover < best_cover:
            best, best_cover = spot, cover
        if cover == 0:
            break
    return best


def _overlap_area(a: Sequence[float], b: Sequence[float]) -> float:
    return max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))


def _short_side(corners: np.ndarray) -> float:
    """The shorter side of a rotated box (the text height of a word)."""
    first = float(np.linalg.norm(corners[1] - corners[0]))
    second = float(np.linalg.norm(corners[2] - corners[1]))
    return min(first, second)


def _shorten(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[:limit - 2] + ".."


def _box_corners(box: tuple[float, float, float, float]) -> list[tuple[float, float]]:
    x0, y0, x1, y1 = box
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def _crop(frame: np.ndarray, box: tuple[float, float, float, float]) -> np.ndarray:
    """The word's box with a margin of a quarter of its height, copied out of the frame."""
    x0, y0, x1, y1 = box
    margin = 0.25 * (y1 - y0)
    height, width = frame.shape[:2]
    left, top = max(0, int(x0 - margin)), max(0, int(y0 - margin))
    right, bottom = min(width, int(np.ceil(x1 + margin))), min(height, int(np.ceil(y1 + margin)))
    return frame[top:bottom, left:right].copy()
