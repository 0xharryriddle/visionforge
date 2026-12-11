"""Model-free logic of privacy-blur: which pixels to anonymise, and how.

Everything here works on plain arrays, so it is unit-tested without a model
(``tests/test_privacy_blur.py``). The guiding rule is to **fail safe**: when in doubt, cover
more. Three mechanisms make sure a person is not shown because the detector had a bad frame:

* **Dilation** (:meth:`Region.dilated`): every mask is grown by a margin proportional to the
  person's height, so ragged mask edges, hair, fingers and a few pixels of motion blur are
  covered too.
* **Temporal hold** (:class:`TemporalHold`): when a tracked person is not detected in a
  frame, their last region stays anonymised for ``hold_frames`` frames, moved along their last
  measured motion and growing every frame to absorb the uncertainty of where they went.
  Detections that the tracker has not (yet) confirmed - a new track's first frame, a person
  below the tracker's activation threshold - are covered and held too.
* **Head band** (:func:`head_band`): in ``head`` mode the covered part is the top of the
  person's mask, a generous fraction of its height (head and shoulders for a standing person;
  more of a sitting or half-hidden one, never less).

A :class:`Region` is a boolean mask crop plus its top-left corner, so every operation costs
in proportion to the person's size rather than to the frame's.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field, replace

import cv2
import numpy as np

Box = tuple[float, float, float, float]
Bgr = tuple[int, int, int]


# -- regions ---------------------------------------------------------------------------------


@dataclass(frozen=True)
class Region:
    """A boolean mask ``mask`` (``h x w``) whose top-left pixel sits at ``(x, y)`` in the frame."""

    x: int
    y: int
    mask: np.ndarray

    @property
    def bbox(self) -> tuple[int, int, int, int]:
        """``(x0, y0, x1, y1)`` of the crop, ``x1``/``y1`` exclusive."""
        height, width = self.mask.shape
        return self.x, self.y, self.x + width, self.y + height

    @property
    def area(self) -> int:
        return int(np.count_nonzero(self.mask))

    def is_empty(self) -> bool:
        return self.mask.size == 0 or not self.mask.any()

    def paste(self, canvas: np.ndarray) -> np.ndarray:
        """OR the region into a frame-sized boolean ``canvas``, in place."""
        x0, y0, x1, y1 = self.bbox
        canvas[y0:y1, x0:x1] |= self.mask
        return canvas

    def dilated(self, pixels: float, frame_wh: tuple[int, int]) -> Region:
        """Grow the region by ``pixels`` in every direction (a disc), clipped to the frame.

        Uses a distance transform, so the cost does not depend on the margin (a morphological
        dilation with a 40-pixel disc would cost 40x40 operations per pixel).
        """
        if pixels <= 0 or self.is_empty():
            return self
        width, height = frame_wh
        pad = math.ceil(pixels)
        x0, y0, x1, y1 = self.bbox
        nx0, ny0 = max(0, x0 - pad), max(0, y0 - pad)
        nx1, ny1 = min(width, x1 + pad), min(height, y1 + pad)
        padded = np.zeros((ny1 - ny0, nx1 - nx0), dtype=np.uint8)
        padded[y0 - ny0:y1 - ny0, x0 - nx0:x1 - nx0] = self.mask
        # distanceTransform measures the distance to the nearest zero pixel: invert the mask.
        distance = cv2.distanceTransform(1 - padded, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        return Region(nx0, ny0, distance <= pixels)

    def translated(self, dx: float, dy: float, frame_wh: tuple[int, int]) -> Region:
        """Shift by ``(dx, dy)`` pixels (rounded); the part that leaves the frame is dropped."""
        width, height = frame_wh
        x, y = self.x + round(dx), self.y + round(dy)
        x0, y0, x1, y1 = x, y, x + self.mask.shape[1], y + self.mask.shape[0]
        cx0, cy0, cx1, cy1 = max(0, x0), max(0, y0), min(width, x1), min(height, y1)
        if cx1 <= cx0 or cy1 <= cy0:
            return Region(0, 0, np.zeros((0, 0), dtype=bool))
        return Region(cx0, cy0, self.mask[cy0 - y0:cy1 - y0, cx0 - x0:cx1 - x0])


def region_from_mask(mask: np.ndarray, box: Box, pad: int = 2) -> Region:
    """Crop a frame-sized boolean mask to the detection ``box`` (plus ``pad`` pixels)."""
    height, width = mask.shape
    x0, y0, x1, y1 = _clip_box(box, width, height, pad)
    return Region(x0, y0, np.ascontiguousarray(mask[y0:y1, x0:x1], dtype=bool))


def region_from_box(box: Box, frame_wh: tuple[int, int]) -> Region:
    """The whole detection box as a region (for backends without masks, or ``shape: box``)."""
    x0, y0, x1, y1 = _clip_box(box, *frame_wh, pad=0)
    return Region(x0, y0, np.ones((y1 - y0, x1 - x0), dtype=bool))


def _clip_box(box: Box, width: int, height: int, pad: int) -> tuple[int, int, int, int]:
    x0 = max(0, math.floor(box[0]) - pad)
    y0 = max(0, math.floor(box[1]) - pad)
    x1 = min(width, math.ceil(box[2]) + pad)
    y1 = min(height, math.ceil(box[3]) + pad)
    return x0, y0, max(x0, x1), max(y0, y1)


def head_band(region: Region, fraction: float) -> Region:
    """The top ``fraction`` of a person's mask: from its first row down ``fraction`` of its height.

    Why this definition: a segmentation model gives no head, only the person; the head is at
    the top of the silhouette whatever the person's size or distance, and a band of 0.3 of
    the height covers head and shoulders of a standing person (the head is ~0.13 of it).
    It errs on the safe side: when the lower body is hidden (a bench, another person) or the
    person sits, the visible height shrinks and the band covers more, not less. Only the mask
    pixels inside the band are kept, so it follows a turned or tilted head.
    """
    if not 0 < fraction <= 1:
        raise ValueError("fraction must be in (0, 1]")
    rows = np.flatnonzero(region.mask.any(axis=1))
    if rows.size == 0:
        return region
    top, bottom = int(rows[0]), int(rows[-1]) + 1
    band = max(1, math.ceil((bottom - top) * fraction))
    return Region(region.x, region.y + top, region.mask[top:top + band])


def margin_pixels(person_height: float, fraction: float, minimum: float) -> float:
    """Dilation margin for one person: ``fraction`` of their height, at least ``minimum`` px."""
    return max(float(minimum), fraction * float(person_height))


def union_mask(regions: Iterable[Region], frame_hw: tuple[int, int]) -> np.ndarray:
    """All ``regions`` OR-ed into one frame-sized boolean mask."""
    canvas = np.zeros(frame_hw, dtype=bool)
    for region in regions:
        region.paste(canvas)
    return canvas


# -- temporal hold ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Cover:
    """One region to anonymise in one frame.

    ``track_id`` is ``None`` for a detection the tracker has not confirmed. ``age`` is 0 for a
    fresh detection and the number of frames since it was last seen for a held one.
    """

    region: Region
    box: Box
    track_id: int | None = None
    age: int = 0

    @property
    def held(self) -> bool:
        return self.age > 0

    @property
    def person_height(self) -> float:
        return float(self.box[3] - self.box[1])


@dataclass
class _Memory:
    cover: Cover
    age: int = 0
    velocity: tuple[float, float] = (0.0, 0.0)
    centre: tuple[float, float] = field(default=(0.0, 0.0))


def box_iou(a: Box, b: Box) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


class TemporalHold:
    """Keeps covering people for a while after the detector stops seeing them.

    Call :meth:`update` once per frame with the fresh covers of that frame. It returns them
    plus a held cover for every remembered person that is missing now, for up to
    ``hold_frames`` frames. A held region is the person's last region, shifted along their
    last measured motion (``follow_motion``) and dilated by ``growth`` x their height per
    missing frame, so a person who keeps walking while undetected stays inside it.

    Tracked people are remembered by track id. Unconfirmed detections are remembered too,
    and replaced by a newer detection that overlaps them (box IoU above ``match_iou``), so a
    person who flickers below the tracker's threshold does not pile up copies.

    Args:
        hold_frames: How many frames to keep covering a missing person (0 disables the hold).
        frame_wh: Frame size, to clip shifted and grown regions.
        growth: Extra dilation per missing frame, as a fraction of the person's height.
        follow_motion: Move held regions along the person's last velocity.
        match_iou: Overlap above which a fresh detection supersedes a remembered one.
        smoothing: Weight of the newest displacement in the velocity estimate (0-1].
    """

    def __init__(
        self,
        hold_frames: int,
        frame_wh: tuple[int, int],
        *,
        growth: float = 0.02,
        follow_motion: bool = True,
        match_iou: float = 0.3,
        smoothing: float = 0.5,
    ) -> None:
        if hold_frames < 0:
            raise ValueError("hold_frames must be >= 0")
        if not 0 < smoothing <= 1:
            raise ValueError("smoothing must be in (0, 1]")
        self.hold_frames = int(hold_frames)
        self.frame_wh = frame_wh
        self.growth = float(growth)
        self.follow_motion = follow_motion
        self.match_iou = float(match_iou)
        self.smoothing = float(smoothing)
        self._tracks: dict[int, _Memory] = {}
        self._untracked: list[_Memory] = []

    def update(self, fresh: Sequence[Cover]) -> list[Cover]:
        """Register this frame's fresh covers; return them plus the held ones."""
        for memory in self._memories():
            memory.age += 1

        fresh_untracked_boxes: list[Box] = []
        for cover in fresh:
            centre = _centre(cover.box)
            if cover.track_id is None:
                fresh_untracked_boxes.append(cover.box)
                continue
            previous = self._tracks.get(cover.track_id)
            velocity = (0.0, 0.0)
            if previous is not None:
                steps = max(1, previous.age)
                step = ((centre[0] - previous.centre[0]) / steps,
                        (centre[1] - previous.centre[1]) / steps)
                weight = self.smoothing
                velocity = (weight * step[0] + (1 - weight) * previous.velocity[0],
                            weight * step[1] + (1 - weight) * previous.velocity[1])
            self._tracks[cover.track_id] = _Memory(cover, 0, velocity, centre)

        # A fresh detection (tracked or not) supersedes remembered unconfirmed ones it overlaps.
        fresh_boxes = [cover.box for cover in fresh]
        self._untracked = [
            memory for memory in self._untracked
            if not any(box_iou(memory.cover.box, box) > self.match_iou for box in fresh_boxes)
        ]
        for cover in fresh:
            if cover.track_id is None:
                self._untracked.append(_Memory(cover, 0, (0.0, 0.0), _centre(cover.box)))

        self._tracks = {key: m for key, m in self._tracks.items() if m.age <= self.hold_frames}
        self._untracked = [m for m in self._untracked if m.age <= self.hold_frames]

        covers = list(fresh)
        for memory in self._memories():
            if memory.age > 0:
                held = self._held_cover(memory)
                if not held.region.is_empty():
                    covers.append(held)
        return covers

    @property
    def remembered(self) -> int:
        """People currently remembered (fresh or held)."""
        return len(self._tracks) + len(self._untracked)

    def reset(self) -> None:
        self._tracks.clear()
        self._untracked.clear()

    def _memories(self) -> list[_Memory]:
        return [*self._tracks.values(), *self._untracked]

    def _held_cover(self, memory: _Memory) -> Cover:
        cover, age = memory.cover, memory.age
        dx, dy = (memory.velocity[0] * age, memory.velocity[1] * age) if self.follow_motion \
            else (0.0, 0.0)
        region = cover.region.translated(dx, dy, self.frame_wh)
        region = region.dilated(self.growth * cover.person_height * age, self.frame_wh)
        x0, y0, x1, y1 = cover.box
        return replace(cover, region=region, box=(x0 + dx, y0 + dy, x1 + dx, y1 + dy), age=age)


def _centre(box: Box) -> tuple[float, float]:
    return (box[0] + box[2]) / 2, (box[1] + box[3]) / 2


# -- anonymisation ---------------------------------------------------------------------------


def blur_region(frame: np.ndarray, source: np.ndarray, region: Region, sigma: float) -> None:
    """Replace the region's pixels in ``frame`` by a Gaussian blur of ``source``, in place.

    The blur is computed on the region's crop padded by 3 sigma, so the strength does not
    depend on what else is in the frame. Large sigmas are applied on a downscaled crop: the
    result is visually identical and an order of magnitude cheaper.
    """
    if region.is_empty() or sigma <= 0:
        return
    height, width = source.shape[:2]
    pad = math.ceil(3 * sigma)
    x0, y0, x1, y1 = region.bbox
    px0, py0, px1, py1 = max(0, x0 - pad), max(0, y0 - pad), min(width, x1 + pad), \
        min(height, y1 + pad)
    crop = source[py0:py1, px0:px1]
    factor = max(1, int(sigma // 2))
    if factor > 1 and min(crop.shape[:2]) >= 2 * factor:
        small = cv2.resize(crop, (max(1, crop.shape[1] // factor), max(1, crop.shape[0] // factor)),
                           interpolation=cv2.INTER_AREA)
        small = cv2.GaussianBlur(small, (0, 0), sigma / factor, borderType=cv2.BORDER_REPLICATE)
        blurred = cv2.resize(small, (crop.shape[1], crop.shape[0]),
                             interpolation=cv2.INTER_LINEAR)
    else:
        blurred = cv2.GaussianBlur(crop, (0, 0), sigma, borderType=cv2.BORDER_REPLICATE)
    inner = blurred[y0 - py0:y1 - py0, x0 - px0:x1 - px0]
    np.copyto(frame[y0:y1, x0:x1], inner, where=region.mask[..., None])


def pixelate_region(frame: np.ndarray, source: np.ndarray, region: Region, block: int) -> None:
    """Replace the region's pixels in ``frame`` by a mosaic of ``source``, in place.

    Blocks are ``block`` x ``block`` pixels on a grid anchored at the frame origin, so the
    mosaic does not shimmer as a person moves. Every block is the mean colour of its pixels;
    only pixels inside the region are written.
    """
    if region.is_empty():
        return
    block = max(1, int(block))
    height, width = source.shape[:2]
    x0, y0, x1, y1 = region.bbox
    gx0, gy0 = (x0 // block) * block, (y0 // block) * block
    gx1, gy1 = min(width, -(-x1 // block) * block), min(height, -(-y1 // block) * block)
    crop = source[gy0:gy1, gx0:gx1]
    cells_w, cells_h = -(-crop.shape[1] // block), -(-crop.shape[0] // block)
    # Pad to whole blocks (only at the frame edge), so both resizes use an exact integer
    # factor: INTER_AREA then gives the exact mean of each block, INTER_NEAREST flat blocks.
    padded = cv2.copyMakeBorder(crop, 0, cells_h * block - crop.shape[0],
                                0, cells_w * block - crop.shape[1], cv2.BORDER_REPLICATE)
    means = cv2.resize(padded, (cells_w, cells_h), interpolation=cv2.INTER_AREA)
    mosaic = cv2.resize(means, (cells_w * block, cells_h * block),
                        interpolation=cv2.INTER_NEAREST)
    inner = mosaic[y0 - gy0:y1 - gy0, x0 - gx0:x1 - gx0]
    np.copyto(frame[y0:y1, x0:x1], inner, where=region.mask[..., None])


def fill_region(frame: np.ndarray, region: Region, colour: Bgr) -> None:
    """Paint the region a flat ``colour``, in place."""
    if region.is_empty():
        return
    x0, y0, x1, y1 = region.bbox
    frame[y0:y1, x0:x1][region.mask] = colour


# -- statistics ------------------------------------------------------------------------------


@dataclass(frozen=True)
class FrameStats:
    people: int
    """Tracked (confirmed) people detected in the frame."""
    covered_share: float
    """Share of the frame's pixels that were anonymised."""
    held: int
    """Regions covered by the temporal hold rather than by a fresh detection."""
    uncertain: int = 0
    """Detections covered although the tracker has not confirmed them."""
    index: int | None = None
    """Frame index in the source; ``None`` means "the position in the list" (on a live
    source frames can be skipped, so the index can run ahead of the position)."""


def per_second(stats: Sequence[FrameStats], fps: float) -> list[dict]:
    """One row per second of video: peak people in view, mean % anonymised, and the regions
    covered on top of the confirmed people (unconfirmed detections, temporal hold).

    Seconds with no processed frame (possible on a live source) are left out; ``frames`` is
    the number of frames processed in that second.
    """
    if fps <= 0:
        raise ValueError("fps must be positive")
    seconds: dict[int, list[FrameStats]] = {}
    for position, stat in enumerate(stats):
        index = position if stat.index is None else stat.index
        seconds.setdefault(int(index / fps + 1e-9), []).append(stat)
    rows: list[dict] = []
    for second, chunk in sorted(seconds.items()):
        rows.append({
            "second": second,
            "frames": len(chunk),
            "people_in_view": max(s.people for s in chunk),
            "anonymised_pct": round(100 * sum(s.covered_share for s in chunk) / len(chunk), 2),
            "uncertain_regions": sum(s.uncertain for s in chunk),
            "held_regions": sum(s.held for s in chunk),
        })
    return rows
