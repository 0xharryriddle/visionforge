"""Privacy blur: segment people -> track -> anonymise every person's region, failing safe.

The model, tracker and drawing come from ``core``; what to cover and how (dilation, temporal
hold, head band, blur / mosaic / silhouette) is the model-free ``logic.py``. This file wires
them together and keeps the statistics.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import supervision as sv
from logic import (
    Cover,
    FrameStats,
    Region,
    TemporalHold,
    blur_region,
    fill_region,
    head_band,
    margin_pixels,
    per_second,
    pixelate_region,
    region_from_box,
    region_from_mask,
    union_mask,
)
from pydantic import Field

from core.annotate import draw_panel
from core.config import ProjectConfig, StrictModel
from core.models import Segmenter, build_segmenter
from core.tracking import Tracker
from core.video import VideoInfo

Mode = Literal["blur", "pixelate", "silhouette"]
RegionName = Literal["body", "head"]
UNTRACKED_COLOUR = (128, 128, 128)  # silhouettes of people the tracker has not confirmed


class PrivacyConfig(StrictModel):
    """What is covered and how."""

    mode: Mode = "blur"
    """``blur`` (strong Gaussian), ``pixelate`` (mosaic) or ``silhouette`` (flat colour per
    person, so movement stays analysable)."""
    region: RegionName = "body"
    """``body``: the whole person. ``head``: the top ``head_fraction`` of the person's mask."""
    shape: Literal["mask", "box"] = "mask"
    """Cover the segmentation mask, or the whole detection box (coarser, more robust)."""
    head_fraction: float = Field(0.3, gt=0, le=1)
    """Height of the head band, as a fraction of the person's visible height."""
    margin: float = Field(0.05, ge=0, le=0.5)
    """Dilation of every mask, as a fraction of the person's height."""
    min_margin_px: float = Field(4.0, ge=0)
    """Dilation never below this many pixels (small, far people)."""
    hold_frames: int = Field(10, ge=0)
    """Keep covering a person this many frames after the detector last saw them."""
    hold_growth: float = Field(0.02, ge=0)
    """A held region grows by this fraction of the person's height per missing frame."""
    follow_motion: bool = True
    """Move a held region along the person's last measured motion."""
    cover_untracked: bool = True
    """Also cover detections the tracker has not confirmed (first frame of a track, or below
    ``tracker.track_activation_threshold`` but above ``model.confidence``)."""
    blur_strength: float = Field(0.06, gt=0)
    """Gaussian sigma, as a fraction of the person's height."""
    min_blur_sigma: float = Field(4.0, gt=0)
    pixel_size: float = Field(0.1, gt=0, le=1)
    """Mosaic block size, as a fraction of the person's height (0.1 = 10 blocks tall)."""
    min_pixel_px: int = Field(6, ge=2)
    show_panel: bool = True
    """Draw a small panel with people in view, held regions and the share anonymised."""


class PrivacyBlurConfig(ProjectConfig):
    """``config.yaml`` schema: the shared project fields plus the ``privacy`` section."""

    privacy: PrivacyConfig = Field(default_factory=PrivacyConfig)


class PrivacyBlurPipeline:
    """Implements ``core.runner.FramePipeline``.

    After each :meth:`process`, :attr:`last_mask` holds the frame-sized boolean mask of what
    was anonymised (used by ``evaluate.py`` to measure leaks).
    """

    def __init__(self, config: PrivacyBlurConfig, segmenter: Segmenter | None = None) -> None:
        self.config = config
        self.segmenter = segmenter or build_segmenter(config.model)
        self.class_names = self.segmenter.class_names
        palette = config.annotation.palette
        colours = sv.ColorPalette.from_hex(palette) if palette else sv.ColorPalette.DEFAULT
        self._palette = colours

    # -- FramePipeline -------------------------------------------------------------------

    def start(self, info: VideoInfo) -> None:
        privacy = self.config.privacy
        self.info = info
        self.frame_wh = info.resolution_wh
        self.tracker = Tracker(info.fps, self.config.tracker)
        self.hold = TemporalHold(privacy.hold_frames, self.frame_wh,
                                 growth=privacy.hold_growth, follow_motion=privacy.follow_motion)
        self.stats: list[FrameStats] = []
        self.track_ids: set[int] = set()
        self.fresh_tracked = 0
        self.fresh_untracked = 0
        self.held = 0
        self.last_mask = np.zeros((info.height, info.width), dtype=bool)

    def process(self, frame: np.ndarray, index: int) -> np.ndarray:
        detections = self.segmenter.predict(frame)
        tracked = self.tracker.update(detections)
        fresh = self._fresh_covers(frame, detections, tracked)
        covers = self.hold.update(fresh)

        scene = frame.copy()
        # Oldest first, so fresh detections (and their silhouette colours) end up on top.
        for cover in sorted(covers, key=lambda c: -c.age):
            self._anonymise(scene, frame, cover)

        held = sum(cover.held for cover in covers)
        people = sum(cover.track_id is not None for cover in fresh)
        uncertain = len(fresh) - people
        self.last_mask = union_mask((cover.region for cover in covers), frame.shape[:2])
        share = float(self.last_mask.mean())
        self.stats.append(FrameStats(people=people, covered_share=share, held=held,
                                     uncertain=uncertain, index=index))
        self.held += held
        if self.config.privacy.show_panel:
            self._draw_panel(scene, people, uncertain, held, share)
        return scene

    def table(self) -> list[dict]:
        return per_second(self.stats, self.info.fps)

    def summary(self) -> dict:
        frames = len(self.stats)
        with_people = sum(1 for s in self.stats if s.people + s.uncertain > 0)
        shares = [s.covered_share for s in self.stats]
        regions = self.fresh_tracked + self.fresh_untracked + self.held
        return {
            "model": {
                "backend": self.config.model.backend,
                "weights": self.config.model.weights,
                "confidence": self.config.model.confidence,
                "imgsz": self.config.model.imgsz,
                "device": self.segmenter.device,
            },
            "tracker": self.config.tracker.model_dump(),
            "privacy": self.config.privacy.model_dump(),
            "people_tracked": len(self.track_ids),
            "peak_people_in_view": max((s.people for s in self.stats), default=0),
            "frames_with_people": with_people,
            "frames_with_people_share": round(with_people / frames, 4) if frames else 0.0,
            "anonymised_share": {
                "mean": round(float(np.mean(shares)), 4) if shares else 0.0,
                "max": round(float(np.max(shares)), 4) if shares else 0.0,
            },
            "regions": {
                "detected_tracked": self.fresh_tracked,
                "detected_untracked": self.fresh_untracked,
                "held": self.held,
                "held_share": round(self.held / regions, 4) if regions else 0.0,
            },
        }

    # -- helpers -------------------------------------------------------------------------

    def _fresh_covers(self, frame: np.ndarray, detections: sv.Detections,
                      tracked: sv.Detections) -> list[Cover]:
        """One cover per detection of this frame, with its track id when it has one.

        ``Tracker.update`` returns a subset of the detections (same boxes, same masks), so a
        detection without an exactly matching tracked box is one the tracker did not confirm.
        """
        privacy = self.config.privacy
        if len(detections) == 0:
            return []
        track_of: dict[int, int] = {}
        if len(tracked) > 0:
            same = np.all(detections.xyxy[:, None, :] == tracked.xyxy[None, :, :], axis=2)
            for det_index, trk_index in zip(*np.nonzero(same), strict=True):
                track_of.setdefault(int(det_index), int(tracked.tracker_id[trk_index]))
        covers = []
        for index in range(len(detections)):
            track_id = track_of.get(index)
            if track_id is None and not privacy.cover_untracked:
                continue
            box = tuple(float(v) for v in detections.xyxy[index])
            region = self._region(detections, index, box)
            if track_id is None:
                self.fresh_untracked += 1
            else:
                self.fresh_tracked += 1
                self.track_ids.add(track_id)
            covers.append(Cover(region=region, box=box, track_id=track_id))
        return covers

    def _region(self, detections: sv.Detections, index: int, box: tuple) -> Region:
        privacy = self.config.privacy
        if privacy.shape == "mask" and detections.mask is not None:
            region = region_from_mask(detections.mask[index], box)
            if region.is_empty():  # a box with an empty mask: still a person, cover the box
                region = region_from_box(box, self.frame_wh)
        else:
            region = region_from_box(box, self.frame_wh)
        if privacy.region == "head":
            region = head_band(region, privacy.head_fraction)
        height = box[3] - box[1]
        return region.dilated(margin_pixels(height, privacy.margin, privacy.min_margin_px),
                              self.frame_wh)

    def _anonymise(self, scene: np.ndarray, frame: np.ndarray, cover: Cover) -> None:
        privacy = self.config.privacy
        height = cover.person_height
        if privacy.mode == "blur":
            sigma = max(privacy.min_blur_sigma, privacy.blur_strength * height)
            blur_region(scene, frame, cover.region, sigma)
        elif privacy.mode == "pixelate":
            block = max(privacy.min_pixel_px, round(privacy.pixel_size * height))
            pixelate_region(scene, frame, cover.region, block)
        else:
            colour = UNTRACKED_COLOUR if cover.track_id is None else \
                self._palette.by_idx(cover.track_id).as_bgr()
            fill_region(scene, cover.region, colour)

    def _draw_panel(self, scene: np.ndarray, people: int, unconfirmed: int, held: int,
                    share: float) -> None:
        """people: tracked people detected now; unconfirmed: detections covered although the
        tracker has not confirmed them; held: people covered from memory (not detected now);
        covered: share of the frame anonymised."""
        privacy = self.config.privacy
        draw_panel(
            scene,
            [["people", people], ["unconfirmed", unconfirmed], ["held", held],
             ["covered", f"{100 * share:.0f}%"]],
            title=f"{privacy.mode} {privacy.region}",
        )
