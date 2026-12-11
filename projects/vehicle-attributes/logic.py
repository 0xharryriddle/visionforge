"""Vehicle attributes - the model-free part: which mask pixels are paint, how frames are pooled,
how a colour is named (with its definition in numbers), how sure that name is, and the search.

Vocabulary:

* **paint pixels** - the pixels of a vehicle's segmentation mask that can show its paint: the
  mask is eroded (its edge, where road shows through, goes), its bottom rows are dropped
  (wheels, the dark underside, the shadow under the car) and so are specular highlights
  (raw L* at or above ``specular_l``). Windows, tyres and trim are not cut out by shape: they
  are darker than the paint of any car that is not itself dark, and they are grey, so they
  never vote for a hue and the lightness of the paint is read from the upper part of the
  lightness distribution (see :func:`describe`).
* **road reference** - the camera's white balance and exposure differ from clip to clip (and
  under a tree's shadow). The road next to the vehicle is the neutral reference: the
  road-like pixels of a ring around the mask, below the vehicle's mid-height and outside every
  other vehicle (see :func:`road_reference`), give a linear-RGB grey, and every paint pixel
  is scaled per channel so that this grey becomes a fixed mid grey (``target_y``, L* about
  50). Asphalt is not the same grey everywhere: a dark new surface makes every car look
  lighter (README).
* **observation** - one frame of one track: its paint pixels in that normalised CIELAB, its
  mask area and whether it is *clean* (box clear of the frame edge, less than
  ``max_occlusion`` of the box covered by other vehicles' masks). A track keeps its ``frames``
  largest clean observations (and its largest other ones, used only if it has no clean one);
  the colour is named from all their pixels together, not from one frame.
* **name** - see :data:`NAMES` and :func:`describe`; ``unknown`` when the confidence is below
  ``unknown_below`` or the vehicle is too small (fewer than ``min_pixels`` paint pixels per
  frame).

OpenCV conventions (checked on the installed OpenCV): ``cv2.cvtColor`` on float32 BGR in
[0, 1] with ``COLOR_BGR2Lab`` returns L* in 0-100 and a*, b* in signed units (about -127 to
127), with the sRGB transfer curve and a D65 white; 8-bit input would instead return
L* x 255/100 and a* + 128, b* + 128.

Everything here is plain numpy/OpenCV and unit-tested without a model
(``tests/test_vehicle_attributes.py``).
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

import cv2
import numpy as np
import supervision as sv

UNKNOWN = "unknown"
NAMES = ("white", "silver/grey", "black", "red", "yellow/orange", "brown/beige", "green", "blue")
"""The colour vocabulary. Achromatic names come from lightness, the others from hue."""
ACHROMATIC = ("white", "silver/grey", "black")
LIGHT_PAIR = ("white", "silver/grey")
DARK_PAIR = ("black", "silver/grey")
"""Neighbours this camera-and-model setup confuses (README: *Is it right?*)."""

DISPLAY_BGR = {
    "white": (245, 245, 245), "silver/grey": (165, 165, 165), "black": (30, 30, 30),
    "red": (40, 40, 210), "yellow/orange": (0, 170, 250), "brown/beige": (60, 110, 160),
    "green": (60, 160, 60), "blue": (200, 110, 40), UNKNOWN: (120, 120, 120),
}
"""A fixed swatch per name, for legends (the measured colour is drawn where it is known)."""


@dataclass(frozen=True)
class ColourRules:
    """Every number that turns pixels into a colour name. Defaults are the README's."""

    # which pixels are paint
    erode_fraction: float = 0.05
    """Mask erosion radius, as a fraction of the shorter side of the mask's box."""
    bottom_fraction: float = 0.2
    """Bottom share of the mask's height dropped: wheels, underside, shadow."""
    specular_l: float = 97.0
    """Raw L* at or above this is a highlight, not paint."""
    # neutral reference
    reference: str = "road"
    """``road``: normalise every frame to the road next to the vehicle; ``none``: raw pixels."""
    target_y: float = 0.18
    """Linear luminance the road is scaled to (0.18 = L* 49.5)."""
    max_gain: float = 4.0
    """Per-channel gains are clipped to [1 / max_gain, max_gain]."""
    min_road_pixels: int = 100
    # naming
    chroma: float = 20.0
    """C* = sqrt(a*^2 + b*^2) from which a pixel counts as coloured ..."""
    min_chroma_l: float = 12.0
    """... if it is not darker than this (the hue of near-black pixels is noise)."""
    colour_share: float = 0.25
    """Share of the paint pixels one hue name needs to name the vehicle by it."""
    white_l: float = 84.0
    """White when the body lightness (``light_percentile`` of L*) is at least this ..."""
    light_percentile: float = 75.0
    black_l: float = 33.0
    """... black when the ``dark_percentile`` of L* is below this, silver/grey otherwise."""
    dark_percentile: float = 60.0
    warm_chroma: float = 35.0
    """Warm hues (50-105 degrees) are yellow/orange from this chroma and L* >= warm_l ..."""
    warm_l: float = 45.0
    """... and brown/beige below either."""
    # confidence
    full_share: float = 0.45
    """Share of paint pixels behind a name at which dominance counts as complete."""
    share_margin: float = 0.1
    """Confidence falls to 0 as the top hue share approaches ``colour_share`` from either side
    within this margin: such a vehicle is half coloured, half not."""
    min_pixels: float = 150.0
    """Fewer paint pixels per frame (median over the pooled frames): unknown."""
    full_pixels: float = 1500.0
    """Paint pixels per frame at which size no longer lowers the confidence."""
    unknown_below: float = 0.4
    """A name with a lower confidence is reported as unknown (its measurement is kept)."""


HUE_RANGES = (
    ("red", 335.0, 50.0),
    ("yellow/orange", 50.0, 105.0),  # warm; brown/beige when dull or dark (see ColourRules)
    ("green", 105.0, 190.0),
    ("blue", 190.0, 335.0),  # purple (hue ~ 330) counts as blue
)
"""CIELAB hue angle h = atan2(b*, a*) in degrees, [start, end). For orientation: sRGB red is at
40, orange 60, yellow 103, green 136, cyan 196, blue 306, purple 328."""


# --------------------------------------------------------------------------- colour spaces


def srgb_to_linear(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    return np.where(values <= 0.04045, values / 12.92, ((values + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(values: np.ndarray) -> np.ndarray:
    values = np.clip(np.asarray(values, dtype=np.float32), 0.0, 1.0)
    return np.where(values <= 0.0031308, 12.92 * values,
                    1.055 * np.power(values, 1 / 2.4) - 0.055).astype(np.float32)


def bgr_to_lab(bgr01: np.ndarray) -> np.ndarray:
    """``(N, 3)`` float BGR in [0, 1] -> ``(N, 3)`` L*a*b* (L* 0-100)."""
    pixels = np.ascontiguousarray(np.asarray(bgr01, dtype=np.float32).reshape(-1, 1, 3))
    if len(pixels) == 0:
        return np.zeros((0, 3), dtype=np.float32)
    return cv2.cvtColor(pixels, cv2.COLOR_BGR2Lab).reshape(-1, 3)


def lab_to_bgr(lab: Sequence[float]) -> tuple[int, int, int]:
    """One L*a*b* colour as an 8-bit BGR tuple (clipped to the sRGB gamut)."""
    pixel = np.asarray(lab, dtype=np.float32).reshape(1, 1, 3)
    bgr = np.clip(cv2.cvtColor(pixel, cv2.COLOR_Lab2BGR)[0, 0], 0, 1)
    return tuple(int(round(v * 255)) for v in bgr)


def bgr_to_hex(bgr: Sequence[int]) -> str:
    blue, green, red = (int(v) for v in bgr)
    return f"#{red:02x}{green:02x}{blue:02x}"


# --------------------------------------------------------------------------- paint pixels


def paint_region(mask: np.ndarray, rules: ColourRules = ColourRules()) -> np.ndarray:
    """The part of a boolean mask that can show paint: eroded, bottom rows dropped."""
    mask = np.asarray(mask, dtype=bool)
    rows, cols = np.nonzero(mask)
    if len(rows) == 0:
        return mask.copy()
    height = rows.max() - rows.min() + 1
    width = cols.max() - cols.min() + 1
    radius = max(1, round(rules.erode_fraction * min(height, width)))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    region = cv2.erode(mask.astype(np.uint8), kernel) > 0
    cut = rows.min() + (1.0 - rules.bottom_fraction) * height
    region &= np.arange(mask.shape[0])[:, None] < cut
    return region


def road_reference(crop: np.ndarray, mask: np.ndarray, others: np.ndarray | None = None,
                   rules: ColourRules = ColourRules()) -> np.ndarray | None:
    """Median linear RGB (BGR order) of the road next to the vehicle, or ``None``.

    Road = pixels of ``crop`` outside the (dilated) mask and outside ``others`` (other
    vehicles), below the vehicle's mid-height, with 15 < L* < 85 (no deep shadow, no glare)
    and within 12 units of a*b* of their median tint (the road's own colour cast; grass and
    verge drop out). ``None`` when fewer than ``min_road_pixels`` remain or when that median
    tint is stronger than C* 30 (the ring is mostly not road).
    """
    mask = np.asarray(mask, dtype=bool)
    rows, _ = np.nonzero(mask)
    if len(rows) == 0:
        return None
    ring = ~(cv2.dilate(mask.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0)
    if others is not None:
        ring &= ~np.asarray(others, dtype=bool)
    middle = rows.min() + 0.5 * (rows.max() - rows.min() + 1)
    ring &= np.arange(mask.shape[0])[:, None] > middle
    pixels = crop[ring].astype(np.float32) / 255.0
    if len(pixels) < rules.min_road_pixels:
        return None
    lab = bgr_to_lab(pixels)
    lit = (lab[:, 0] > 15) & (lab[:, 0] < 85)
    if lit.sum() < rules.min_road_pixels:
        return None
    tint = np.median(lab[lit, 1:], axis=0)
    if np.hypot(*tint) > 30:  # mostly grass, verge or another coloured surface: no road
        return None
    grey = lit & (np.hypot(lab[:, 1] - tint[0], lab[:, 2] - tint[1]) < 12)
    if grey.sum() < rules.min_road_pixels:
        return None
    return np.median(srgb_to_linear(pixels[grey]), axis=0)


def reference_gains(reference: np.ndarray, rules: ColourRules = ColourRules()) -> np.ndarray:
    """Per-channel gains that turn the road's linear RGB into a grey of ``target_y``."""
    reference = np.maximum(np.asarray(reference, dtype=np.float32), 1e-4)
    return np.clip(rules.target_y / reference, 1.0 / rules.max_gain, rules.max_gain)


def paint_pixels(crop: np.ndarray, mask: np.ndarray, others: np.ndarray | None = None,
                 rules: ColourRules = ColourRules(), max_pixels: int | None = 4000
                 ) -> tuple[np.ndarray, bool]:
    """Paint pixels of one vehicle in one frame as ``(N, 3)`` L*a*b*, normalised to the road
    when ``rules.reference == "road"`` and a road was found; also whether it was.

    ``crop`` is BGR uint8 around the vehicle (with some road), ``mask`` the vehicle's mask
    and ``others`` the other vehicles' masks, both boolean of the crop's size. At most
    ``max_pixels`` evenly spaced pixels are kept.
    """
    region = paint_region(mask, rules)
    pixels = crop[region].astype(np.float32) / 255.0
    if max_pixels is not None and len(pixels) > max_pixels:
        pixels = pixels[np.linspace(0, len(pixels) - 1, max_pixels).astype(int)]
    raw = bgr_to_lab(pixels)
    pixels = pixels[raw[:, 0] < rules.specular_l]
    referenced = False
    if rules.reference == "road" and len(pixels):
        reference = road_reference(crop, mask, others, rules)
        if reference is not None:
            pixels = linear_to_srgb(srgb_to_linear(pixels) * reference_gains(reference, rules))
            referenced = True
    elif rules.reference not in ("road", "none"):
        raise ValueError(f"reference must be 'road' or 'none', got {rules.reference!r}")
    return bgr_to_lab(pixels), referenced


# --------------------------------------------------------------------------- naming


def hue_names(lab: np.ndarray, rules: ColourRules = ColourRules()) -> np.ndarray:
    """Index into :data:`NAMES` of each pixel's hue name, -1 for a grey (achromatic) pixel.

    Coloured = C* >= ``chroma`` and L* >= ``min_chroma_l``. Its name comes from
    :data:`HUE_RANGES`; a warm hue is brown/beige when C* < ``warm_chroma`` or
    L* < ``warm_l``.
    """
    lab = np.asarray(lab, dtype=np.float32).reshape(-1, 3)
    lightness, chroma = lab[:, 0], np.hypot(lab[:, 1], lab[:, 2])
    hue = np.degrees(np.arctan2(lab[:, 2], lab[:, 1])) % 360.0
    names = np.full(len(lab), -1, dtype=int)
    coloured = (chroma >= rules.chroma) & (lightness >= rules.min_chroma_l)
    for name, start, end in HUE_RANGES:
        inside = (hue >= start) & (hue < end) if start < end else (hue >= start) | (hue < end)
        names[coloured & inside] = NAMES.index(name)
    warm = names == NAMES.index("yellow/orange")
    dull = warm & ((chroma < rules.warm_chroma) | (lightness < rules.warm_l))
    names[dull] = NAMES.index("brown/beige")
    return names


@dataclass(frozen=True)
class ColourResult:
    """The colour of one vehicle and the numbers behind it."""

    name: str
    """A name of :data:`NAMES`, or ``unknown``."""
    measured_name: str | None
    """The name the pixels point to, kept when ``name`` is unknown for low confidence
    (``None`` when there were no usable pixels)."""
    confidence: float
    """0-1: dominance of the name x closeness to the coloured/grey boundary x size."""
    share: float
    """Share of the paint pixels behind the name."""
    lab: tuple[float, float, float] | None
    """Mean normalised L*a*b* of the pixels behind the name."""
    light_l: float | None = None
    """``light_percentile`` of L* (the body lightness used for white)."""
    dark_l: float | None = None
    """``dark_percentile`` of L* (used for black)."""
    hue_shares: dict[str, float] = field(default_factory=dict)
    """Share of the paint pixels of each hue name (non-zero ones)."""
    pixels: int = 0
    pixels_per_frame: float = 0.0
    frames: int = 0

    @property
    def bgr(self) -> tuple[int, int, int] | None:
        return None if self.lab is None else lab_to_bgr(self.lab)

    @property
    def hex(self) -> str | None:
        bgr = self.bgr
        return None if bgr is None else bgr_to_hex(bgr)

    @property
    def known(self) -> bool:
        return self.name != UNKNOWN


def _empty(frames: int, per_frame: float, pixels: int) -> ColourResult:
    return ColourResult(UNKNOWN, None, 0.0, 0.0, None, pixels=pixels,
                        pixels_per_frame=per_frame, frames=frames)


def describe(frames: Sequence[np.ndarray], rules: ColourRules = ColourRules()) -> ColourResult:
    """Name the colour of a vehicle from the paint pixels of its pooled frames.

    1. Each pixel gets a hue name (:func:`hue_names`) or none (grey).
    2. If the most frequent hue name holds at least ``colour_share`` of all paint pixels, it is
       the vehicle's name (windows, tyres and shadows are grey, so a fully painted red car
       reaches 40-60 %).
    3. Otherwise the vehicle is grey and named by lightness: **white** if the
       ``light_percentile`` (75th) of L* is >= ``white_l``, else **black** if the
       ``dark_percentile`` (60th) is < ``black_l``, else **silver/grey**. The upper quartile
       reads the body of a light car above its dark windows; a car is black only when most of
       it is dark.
    4. Confidence = min(dominance, margin) x size, where dominance = share behind the name /
       ``full_share`` (capped at 1), margin = distance of the top hue share from
       ``colour_share`` / ``share_margin`` (capped at 1) and size grows with the square root
       of the paint pixels per frame from 0 at ``min_pixels`` to 1 at ``full_pixels``. Below
       ``unknown_below`` the name is ``unknown``.
    """
    frames = [np.asarray(f, dtype=np.float32).reshape(-1, 3) for f in frames]
    counts = [len(f) for f in frames]
    per_frame = float(np.median(counts)) if counts else 0.0
    total = int(sum(counts))
    if total == 0 or per_frame < rules.min_pixels:
        return _empty(len(frames), per_frame, total)
    lab = np.concatenate(frames)
    lightness = lab[:, 0]
    names = hue_names(lab, rules)
    shares = np.bincount(names[names >= 0], minlength=len(NAMES)) / total
    top = int(np.argmax(shares))
    light_l = float(np.percentile(lightness, rules.light_percentile))
    dark_l = float(np.percentile(lightness, rules.dark_percentile))
    if shares[top] >= rules.colour_share:
        name, support = NAMES[top], names == top
    else:
        grey = names < 0
        if light_l >= rules.white_l:
            name, support = "white", grey & (lightness >= rules.white_l)
        elif dark_l < rules.black_l:
            name, support = "black", grey & (lightness < rules.black_l)
        else:
            name = "silver/grey"
            support = grey & (lightness >= rules.black_l) & (lightness < rules.white_l)
    share = float(support.mean())
    dominance = min(1.0, share / rules.full_share)
    margin = min(1.0, abs(float(shares[top]) - rules.colour_share) / rules.share_margin)
    size = float(np.clip((np.sqrt(per_frame) - np.sqrt(rules.min_pixels))
                         / (np.sqrt(rules.full_pixels) - np.sqrt(rules.min_pixels)), 0.0, 1.0))
    confidence = round(min(dominance, margin) * size, 3)
    mean = lab[support].mean(axis=0) if support.any() else lab.mean(axis=0)
    return ColourResult(
        name=name if confidence >= rules.unknown_below else UNKNOWN,
        measured_name=name,
        confidence=confidence,
        share=round(share, 3),
        lab=tuple(round(float(v), 1) for v in mean),
        light_l=round(light_l, 1),
        dark_l=round(dark_l, 1),
        hue_shares={NAMES[i]: round(float(s), 3) for i, s in enumerate(shares) if s > 0},
        pixels=total,
        pixels_per_frame=per_frame,
        frames=len(frames),
    )


# --------------------------------------------------------------------------- pooling frames


def occlusion(box: Sequence[float], others: np.ndarray) -> float:
    """Share of the box ``(x0, y0, x1, y1)`` (pixels of the ``others`` array) covered by
    other vehicles' masks."""
    height, width = others.shape[:2]
    x0, y0 = max(0, int(np.floor(box[0]))), max(0, int(np.floor(box[1])))
    x1, y1 = min(width, int(np.ceil(box[2]))), min(height, int(np.ceil(box[3])))
    if x1 <= x0 or y1 <= y0:
        return 0.0
    return float(np.asarray(others[y0:y1, x0:x1], dtype=bool).mean())


def touches_border(box: Sequence[float], width: int, height: int, margin: float = 2.0) -> bool:
    return bool(box[0] <= margin or box[1] <= margin or box[2] >= width - 1 - margin
                or box[3] >= height - 1 - margin)


@dataclass
class Observation:
    """One frame of one track, as kept by :class:`ColourPool`."""

    frame: int
    area: int
    clean: bool
    lab: np.ndarray
    referenced: bool


@dataclass
class Snapshot:
    """The best view of a track for the contact sheet: a tight crop at full resolution."""

    frame: int
    area: int
    crop: np.ndarray
    mask: np.ndarray
    clean: bool


class ColourPool:
    """Keeps, per track, the ``frames`` largest clean observations (and the largest others,
    used only when a track never had a clean one) and the best snapshot.

    Args:
        rules: The colour rules.
        frames: Observations pooled per track.
        max_occlusion: Share of a box covered by other masks above which a frame is not clean.
        margin: Road around the box (fraction of its size) used for the road reference.
    """

    def __init__(self, rules: ColourRules = ColourRules(), frames: int = 5,
                 max_occlusion: float = 0.1, margin: float = 0.3) -> None:
        if frames < 1:
            raise ValueError("frames must be at least 1")
        self.rules = rules
        self.frames = int(frames)
        self.max_occlusion = float(max_occlusion)
        self.margin = float(margin)
        self.clean: dict[int, list[Observation]] = {}
        self.other: dict[int, list[Observation]] = {}
        self.snapshots: dict[int, Snapshot] = {}
        self.version: dict[int, int] = {}
        self._cache: dict[tuple[int, ...], tuple[tuple[int, ...], ColourResult]] = {}

    def _admits(self, kept: list[Observation], area: int) -> bool:
        return len(kept) < self.frames or area > kept[-1].area

    def observe(self, frame_index: int, frame: np.ndarray, detections: sv.Detections) -> None:
        """Record one frame of tracked detections (with masks and tracker ids)."""
        if len(detections) == 0 or detections.mask is None or detections.tracker_id is None:
            return
        height, width = frame.shape[:2]
        for row in range(len(detections)):
            track = int(detections.tracker_id[row])
            box = detections.xyxy[row]
            x0, y0 = max(0, int(box[0])), max(0, int(box[1]))
            x1, y1 = min(width, int(np.ceil(box[2]))), min(height, int(np.ceil(box[3])))
            if x1 <= x0 or y1 <= y0:
                continue
            area = int(detections.mask[row][y0:y1, x0:x1].sum())
            if area == 0:
                continue
            clean_list = self.clean.setdefault(track, [])
            other_list = self.other.setdefault(track, [])
            snapshot = self.snapshots.get(track)
            # Cheap tests first: most frames of a track are never kept.
            maybe_clean = not touches_border(box, width, height)
            if not (self._admits(clean_list, area) or self._admits(other_list, area)
                    or snapshot is None or area > snapshot.area
                    or (maybe_clean and not snapshot.clean)):
                continue
            pad_x, pad_y = self.margin * (x1 - x0), self.margin * (y1 - y0)
            cx0, cy0 = max(0, int(x0 - pad_x)), max(0, int(y0 - pad_y))
            cx1, cy1 = min(width, int(x1 + pad_x) + 1), min(height, int(y1 + pad_y) + 1)
            mask = detections.mask[row][cy0:cy1, cx0:cx1]
            others = np.zeros_like(mask)
            for other in range(len(detections)):
                if other != row:
                    others |= detections.mask[other][cy0:cy1, cx0:cx1]
            local_box = (box[0] - cx0, box[1] - cy0, box[2] - cx0, box[3] - cy0)
            clean = maybe_clean and occlusion(local_box, others) <= self.max_occlusion
            target = clean_list if clean else other_list
            crop = frame[cy0:cy1, cx0:cx1]
            if self._admits(target, area):
                lab, referenced = paint_pixels(crop, mask, others, self.rules)
                target.append(Observation(int(frame_index), area, clean, lab, referenced))
                target.sort(key=lambda o: -o.area)
                del target[self.frames:]
                self.version[track] = self.version.get(track, 0) + 1
            best = self.snapshots.get(track)
            if best is None or (clean and not best.clean) or (
                    clean == best.clean and area > best.area):
                self.snapshots[track] = self._snapshot(frame_index, area, frame, mask, box,
                                                       (cx0, cy0), clean)

    @staticmethod
    def _snapshot(frame_index: int, area: int, frame: np.ndarray, mask: np.ndarray,
                  box: Sequence[float], origin: tuple[int, int], clean: bool) -> Snapshot:
        """A tight crop of the box (6 % margin) and the mask in it."""
        height, width = frame.shape[:2]
        pad = 0.06 * max(box[2] - box[0], box[3] - box[1])
        x0, y0 = max(0, int(box[0] - pad)), max(0, int(box[1] - pad))
        x1, y1 = min(width, int(box[2] + pad) + 1), min(height, int(box[3] + pad) + 1)
        full = np.zeros((height, width), dtype=bool)
        full[origin[1]:origin[1] + mask.shape[0], origin[0]:origin[0] + mask.shape[1]] = mask
        return Snapshot(int(frame_index), area, frame[y0:y1, x0:x1].copy(),
                        full[y0:y1, x0:x1].copy(), bool(clean))

    def observations(self, tracks: Iterable[int]) -> list[Observation]:
        """The pooled observations of one vehicle (one or several linked tracks)."""
        tracks = [int(t) for t in tracks]
        clean = sorted((o for t in tracks for o in self.clean.get(t, [])), key=lambda o: -o.area)
        if clean:
            return clean[:self.frames]
        other = sorted((o for t in tracks for o in self.other.get(t, [])), key=lambda o: -o.area)
        return other[:self.frames]

    def result(self, tracks: Iterable[int]) -> ColourResult:
        """The colour of the vehicle made of ``tracks`` (cached until a track changes)."""
        key = tuple(sorted(int(t) for t in tracks))
        versions = tuple(self.version.get(t, 0) for t in key)
        cached = self._cache.get(key)
        if cached is not None and cached[0] == versions:
            return cached[1]
        result = describe([o.lab for o in self.observations(key)], self.rules)
        self._cache[key] = (versions, result)
        return result

    def snapshot(self, tracks: Iterable[int]) -> Snapshot | None:
        """The largest (clean if any) view of the vehicle."""
        views = [self.snapshots[t] for t in tracks if t in self.snapshots]
        if not views:
            return None
        clean = [v for v in views if v.clean]
        return max(clean or views, key=lambda v: v.area)

    def referenced_share(self, tracks: Iterable[int]) -> float:
        """Share of the pooled frames that had a road reference."""
        observations = self.observations(tracks)
        return (sum(o.referenced for o in observations) / len(observations)
                if observations else 0.0)


# --------------------------------------------------------------------------- search

QUERY_KEYS = ("color", "direction", "class", "after", "before")
_ALIASES = {"colour": "color"}


class QueryError(ValueError):
    """A search the parser cannot read; the message says what is wrong and what is allowed."""


@dataclass(frozen=True)
class Query:
    """A parsed ``--where`` filter. Every given key must match (AND); values separated by
    ``|`` are alternatives (OR). An empty query matches every vehicle."""

    colors: tuple[str, ...] = ()
    directions: tuple[str, ...] = ()
    classes: tuple[str, ...] = ()
    after: float | None = None
    before: float | None = None
    text: str = ""

    @property
    def empty(self) -> bool:
        return not (self.colors or self.directions or self.classes or self.after is not None
                    or self.before is not None)

    def matches(self, colour: str, direction: str, class_name: str, time_s: float) -> bool:
        if self.colors and colour not in self.colors:
            return False
        if self.directions and direction not in self.directions:
            return False
        if self.classes and class_name not in self.classes:
            return False
        if self.after is not None and time_s < self.after:
            return False
        return not (self.before is not None and time_s > self.before)


def _number(key: str, value: str) -> float:
    try:
        number = float(value.rstrip("s"))
    except ValueError:
        raise QueryError(f"{key}= expects seconds (a number such as 12 or 12.5), "
                         f"got {value!r}") from None
    if number < 0:
        raise QueryError(f"{key}= must not be negative, got {value!r}")
    return number


def parse_query(text: str | None, directions: Sequence[str] | None = None,
                classes: Sequence[str] | None = None) -> Query:
    """Read ``"color=red direction=in class=car after=5 before=12"``.

    Keys: ``color`` (or ``colour``; a name of :data:`NAMES` or ``unknown``), ``direction``,
    ``class``, ``after`` and ``before`` (seconds; ``after`` <= time <= ``before``). Values may
    list alternatives with ``|`` (``color=white|silver/grey``). ``directions`` and ``classes``,
    when given, are the values allowed for those keys. Raises :class:`QueryError` for an
    unknown key, an unknown value, a key given twice or a malformed term.
    """
    text = (text or "").strip()
    values: dict[str, str] = {}
    for term in text.split():
        key, sep, value = term.partition("=")
        key = _ALIASES.get(key.strip().lower(), key.strip().lower())
        if not sep or not key or not value:
            raise QueryError(f"each term must be key=value, got {term!r} "
                             f"(keys: {', '.join(QUERY_KEYS)})")
        if key not in QUERY_KEYS:
            raise QueryError(f"unknown key {key!r}; use {', '.join(QUERY_KEYS)}")
        if key in values:
            raise QueryError(f"{key}= is given twice; list alternatives as {key}=a|b")
        values[key] = value

    def choices(key: str, allowed: Sequence[str] | None) -> tuple[str, ...]:
        if key not in values:
            return ()
        picked = tuple(v.strip().lower() for v in values[key].split("|") if v.strip())
        if not picked:
            raise QueryError(f"{key}= needs a value")
        if allowed is not None:
            lookup = {a.lower(): a for a in allowed}
            wrong = [v for v in picked if v not in lookup]
            if wrong:
                raise QueryError(f"unknown {key} {wrong[0]!r}; choose from "
                                 f"{', '.join(sorted(lookup.values()))}")
            picked = tuple(lookup[v] for v in picked)
        return picked

    colors = choices("color", (*NAMES, UNKNOWN))
    after = _number("after", values["after"]) if "after" in values else None
    before = _number("before", values["before"]) if "before" in values else None
    if after is not None and before is not None and after > before:
        raise QueryError(f"after={after:g} is later than before={before:g}: nothing can match")
    return Query(colors, choices("direction", directions), choices("class", classes), after,
                 before, text)


def vehicle_label(colour: ColourResult, class_name: str) -> str:
    """On-video label: ``"red car"``; ``"car, colour ?"`` when unknown. ASCII only."""
    if not colour.known:
        return f"{class_name}, colour ?"
    return f"{colour.name.replace('silver/grey', 'grey')} {class_name}"


def colour_counts(rows: Iterable[tuple[str, str]], groups: Sequence[str]) -> dict[str, dict]:
    """``{colour: {group: n, ..., "total": n}}`` for ``(colour, group)`` pairs, colours in
    vocabulary order (unknown last), only colours that occur."""
    counts: dict[str, dict[str, int]] = {}
    for colour, group in rows:
        entry = counts.setdefault(colour, {g: 0 for g in groups})
        entry[group] = entry.get(group, 0) + 1
    order = [*NAMES, UNKNOWN]
    result = {}
    for colour in sorted(counts, key=lambda c: order.index(c) if c in order else len(order)):
        entry = counts[colour]
        result[colour] = {**{g: entry.get(g, 0) for g in groups}, "total": sum(entry.values())}
    return result


_SAFE = re.compile(r"[^A-Za-z0-9 _#.,:/()?+<>=|-]")


def ascii_text(text: str) -> str:
    """Text safe for OpenCV's fonts (ASCII only)."""
    return _SAFE.sub("", text.replace("->", ">"))
