"""Model-free logic of background-replace: who the subject is, what they hold, and the matte.

Everything here works on plain arrays, so it is unit-tested without a model
(``tests/test_background_replace.py``). The error tolerance is the opposite of privacy-blur's:
there, covering too much is safe; here, every extra pixel shows a piece of the room and every
missing pixel cuts a piece off the person, so masks are kept **tight** (no dilation; a 1 px
erosion removes the background fringe) and only the main subject(s) are kept, not everyone the
model finds.

* **Subject** (:func:`select_subjects`): the one or two largest people, with a bonus for whoever
  was the subject in the previous frame, so the choice does not flip between two people of
  similar size. A second person counts only if they are at least ``min_relative_area`` of the
  largest one (the audience behind a speaker is not).
* **Held objects** (:class:`HeldObjects`): a COCO segmentation model cuts a phone, a bag or a
  kettlebell out of the hand that holds it. An object of a carriable class is added to the
  subject when it touches the subject's mask **and** a hand of the subject (placed from a
  pose model's wrist and elbow) is on it in two frames in a row. Touching alone is not
  enough: a shelf of binders behind a shoulder touches the person too. Once held, an object
  stays attached for ``keep_frames`` frames without a hand on it (wrists drop out for a frame
  or two), as long as it still touches the subject.
* **Matte** (:class:`MatteFilter`): the hard mask is smoothed over time **only where the image
  did not change** (a motion-gated running average: a still shoulder stops flickering, a
  moving hand is not delayed), then eroded by 1 px and feathered (Gaussian sigma 1.2 px).
* **Composite**: blur (a masked blur, so the person does not smear into the blurred room), a
  solid colour or an image behind the subject.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np

Box = tuple[float, float, float, float]
Bgr = tuple[int, int, int]
Point = tuple[float, float]

# COCO classes a person can hold or carry. "laptop" is in the list on purpose: the yolo26
# models call a held folder or tablet "laptop" (seen on the sample); "frisbee" and
# "sports ball" are what they call a kettlebell.
HELD_CLASSES: tuple[str, ...] = (
    "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard",
    "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard",
    "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana",
    "apple", "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake",
    "laptop", "mouse", "remote", "keyboard", "cell phone", "book", "scissors", "teddy bear",
    "hair drier", "toothbrush", "vase", "clock",
)

# COCO keypoint indices (yolo26 pose), left before right.
LEFT_ELBOW, RIGHT_ELBOW, LEFT_WRIST, RIGHT_WRIST = 7, 8, 9, 10


# -- subject selection -----------------------------------------------------------------------


def select_subjects(areas: Sequence[float], incumbent: Sequence[bool], *, max_subjects: int = 2,
                    min_relative_area: float = 0.25, incumbent_bonus: float = 1.5,
                    min_area: float = 0.0) -> list[int]:
    """Indices of the people who are the subject, largest (after the bonus) first.

    ``areas`` are mask areas (pixels or any unit); ``incumbent[i]`` says person ``i`` was (mostly)
    inside the previous frame's subject. Ranking uses ``area x incumbent_bonus`` for incumbents,
    so a newcomer must be clearly larger to take over. Beyond the first, a person is kept only
    if their real area is at least ``min_relative_area`` of the largest real area among the
    chosen. Nobody smaller than ``min_area`` is ever chosen.
    """
    if len(areas) != len(incumbent):
        raise ValueError("areas and incumbent must have the same length")
    candidates = [i for i, area in enumerate(areas) if area > 0 and area >= min_area]
    if not candidates or max_subjects < 1:
        return []
    score = {i: areas[i] * (incumbent_bonus if incumbent[i] else 1.0) for i in candidates}
    ranked = sorted(candidates, key=lambda i: (-score[i], i))
    chosen = [ranked[0]]
    for i in ranked[1:]:
        if len(chosen) >= max_subjects:
            break
        largest = max(areas[j] for j in chosen + [i])
        if areas[i] >= min_relative_area * largest and all(
                areas[j] >= min_relative_area * largest for j in chosen):
            chosen.append(i)
    return chosen


def inside_fraction(mask: np.ndarray, reference: np.ndarray | None) -> float:
    """Share of ``mask``'s pixels that are also in ``reference`` (0 when either is empty)."""
    if reference is None:
        return 0.0
    area = int(np.count_nonzero(mask))
    if area == 0:
        return 0.0
    return float(np.count_nonzero(mask & reference)) / area


# -- held objects ----------------------------------------------------------------------------


@dataclass(frozen=True)
class Hand:
    """Where a hand can be: points from the wrist out along the forearm, and a radius.

    A pose model gives wrists, not hands. The hand extends beyond the wrist in the direction
    elbow -> wrist; :func:`hands_from_keypoints` builds these points.
    """

    points: tuple[Point, ...]
    radius: float


LEFT_SHOULDER, RIGHT_SHOULDER = 5, 6


def _joint(person: np.ndarray, index: int, min_confidence: float) -> Point | None:
    x, y, c = (float(v) for v in person[index])
    return (x, y) if c >= min_confidence else None


def _distance(a: Point | None, b: Point | None) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1]) if a is not None and b is not None else 0.0


def hands_from_keypoints(keypoints: np.ndarray, *, min_confidence: float = 0.3,
                         extent: float = 0.4, reach: float = 0.08, min_radius: float = 4.0,
                         samples: int = 4) -> list[Hand]:
    """The hands of the people in ``keypoints`` (``(N, 17, 3)``: x, y, confidence).

    Lengths are measured against the person's **arm scale**: the longest of forearm, upper arm
    and shoulder width in the picture (a forearm pointing at the camera looks short, the other
    two do not). For each wrist above ``min_confidence`` the hand is the line from the wrist
    ``extent`` x scale further along the elbow -> wrist direction, give or take ``reach`` x
    scale (at least ``min_radius`` px). A forearm seen end-on (shorter than a quarter of the
    scale) points at the camera, and so does the hand: it is a disc around the wrist of radius
    ``reach x scale + extent x forearm``. A wrist without a visible elbow is skipped.
    """
    hands: list[Hand] = []
    keypoints = np.asarray(keypoints, dtype=np.float32).reshape(-1, 17, 3)
    for person in keypoints:
        shoulders = _distance(_joint(person, LEFT_SHOULDER, min_confidence),
                              _joint(person, RIGHT_SHOULDER, min_confidence))
        for wrist_i, elbow_i, shoulder_i in ((LEFT_WRIST, LEFT_ELBOW, LEFT_SHOULDER),
                                             (RIGHT_WRIST, RIGHT_ELBOW, RIGHT_SHOULDER)):
            wrist = _joint(person, wrist_i, min_confidence)
            if wrist is None:
                continue
            elbow = _joint(person, elbow_i, min_confidence)
            if elbow is None:
                continue
            forearm = _distance(wrist, elbow)
            upper = _distance(elbow, _joint(person, shoulder_i, min_confidence))
            scale = max(forearm, upper, shoulders)
            if scale < 1.0:
                continue  # a lone wrist: no idea of the hand's size
            radius = max(min_radius, reach * scale)
            if forearm < 0.25 * scale:  # seen end-on: the hand is foreshortened like the forearm
                hands.append(Hand((wrist,), max(min_radius, radius + extent * forearm)))
                continue
            ux, uy = (wrist[0] - elbow[0]) / forearm, (wrist[1] - elbow[1]) / forearm
            length = extent * scale
            points = tuple((wrist[0] + ux * length * k / samples,
                            wrist[1] + uy * length * k / samples) for k in range(samples + 1))
            hands.append(Hand(points, radius))
    return hands


def near_hand(mask: np.ndarray, hands: Sequence[Hand]) -> bool:
    """True if any hand point is within its radius of a pixel of ``mask`` (frame-sized)."""
    height, width = mask.shape
    for hand in hands:
        r = max(0, math.ceil(hand.radius))
        for x, y in hand.points:
            cx, cy = round(x), round(y)
            x0, y0, x1, y1 = max(0, cx - r), max(0, cy - r), min(width, cx + r + 1), \
                min(height, cy + r + 1)
            if x1 <= x0 or y1 <= y0:
                continue
            window = mask[y0:y1, x0:x1]
            if not window.any():
                continue
            yy, xx = np.ogrid[y0:y1, x0:x1]
            disc = (xx - x) ** 2 + (yy - y) ** 2 <= hand.radius ** 2
            if np.any(window & disc):
                return True
    return False


def contact_fraction(obj: np.ndarray, subject: np.ndarray, touch_px: int = 3) -> float:
    """Share of the object's outline that lies within ``touch_px`` of the subject's mask."""
    rows, cols = np.nonzero(obj)
    if rows.size == 0:
        return 0.0
    height, width = obj.shape
    pad = touch_px + 1
    y0, y1 = max(0, rows.min() - pad), min(height, rows.max() + pad + 1)
    x0, x1 = max(0, cols.min() - pad), min(width, cols.max() + pad + 1)
    obj_crop = obj[y0:y1, x0:x1].astype(np.uint8)
    subject_crop = subject[y0:y1, x0:x1].astype(np.uint8)
    if not subject_crop.any():
        return 0.0
    outline = (obj_crop - cv2.erode(obj_crop, np.ones((3, 3), np.uint8), borderValue=0)) > 0
    if touch_px > 0:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * touch_px + 1,) * 2)
        subject_crop = cv2.dilate(subject_crop, kernel)
    total = int(np.count_nonzero(outline))
    return float(np.count_nonzero(outline & (subject_crop > 0))) / total if total else 0.0


def extend_to_border(mask: np.ndarray, px: int) -> None:
    """Carry the mask out to the frame edge (in place) where it reaches to within ``px`` px.

    Ultralytics' full-resolution masks stop a few pixels short of the frame edge that the
    letterbox padding was added to (the bottom 3-4 rows of a 1280x720 frame at ``imgsz`` 640), so
    a person cut off by the frame would show a thin line of the old background under them.
    """
    height, width = mask.shape[:2]
    if px <= 0 or height <= 2 * px or width <= 2 * px:
        return
    mask[height - px:] |= mask[height - px - 1]
    mask[:px] |= mask[px]
    mask[:, width - px:] |= mask[:, width - px - 1:width - px]
    mask[:, :px] |= mask[:, px:px + 1]


def close_gaps(mask: np.ndarray, box: Box, radius: int) -> None:
    """Morphological closing of ``mask`` (in place) inside ``box`` padded by ``2 x radius``:
    fills the thin slivers of background left where a held object's mask meets the hand's."""
    if radius <= 0:
        return
    height, width = mask.shape
    pad = 2 * radius
    x0, y0 = max(0, math.floor(box[0]) - pad), max(0, math.floor(box[1]) - pad)
    x1, y1 = min(width, math.ceil(box[2]) + pad), min(height, math.ceil(box[3]) + pad)
    if x1 <= x0 or y1 <= y0:
        return
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
    crop = mask[y0:y1, x0:x1].astype(np.uint8)
    closed = cv2.morphologyEx(crop, cv2.MORPH_CLOSE, kernel, borderType=cv2.BORDER_REPLICATE)
    mask[y0:y1, x0:x1] |= closed > 0


def box_iou(a: Box, b: Box) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


@dataclass
class _Held:
    box: Box
    name: str
    last_hand: int    # frame index of the last frame a hand was on it
    streak: int       # hand-on frames in a row (one missed frame allowed)
    attached: bool


@dataclass(frozen=True)
class Attached:
    """An object added to the subject this frame, and why: ``hand`` or ``kept``."""

    index: int
    name: str
    reason: str


class HeldObjects:
    """Decides, frame by frame, which objects belong to the subject.

    Call :meth:`update` once per processed frame. Only objects that touch the subject
    (``contact_fraction >= min_contact``) are considered. Such an object is attached once a
    hand has been on it in ``confirm_frames`` frames in a row (a pose model sometimes puts a
    hidden wrist in a wrong place for a single frame). An attached object stays attached while
    it touches the subject and a hand was on it within the last ``keep_frames`` frames
    (wrists drop out for a frame or two). Objects are followed from frame to frame by box
    overlap (IoU >= ``match_iou``).
    """

    def __init__(self, *, min_contact: float = 0.05, touch_px: int = 3, confirm_frames: int = 2,
                 keep_frames: int = 15, match_iou: float = 0.3) -> None:
        self.min_contact = min_contact
        self.touch_px = touch_px
        self.confirm_frames = max(1, confirm_frames)
        self.keep_frames = keep_frames
        self.match_iou = match_iou
        self._memory: list[_Held] = []

    def reset(self) -> None:
        self._memory = []

    def touching(self, masks: Sequence[np.ndarray], subject: np.ndarray) -> list[int]:
        """Indices of the objects that touch the subject (cheap first step: no pose needed
        when nothing touches)."""
        return [i for i, mask in enumerate(masks)
                if contact_fraction(mask, subject, self.touch_px) >= self.min_contact]

    def update(self, masks: Sequence[np.ndarray], boxes: Sequence[Box], names: Sequence[str],
               subject: np.ndarray, hands: Sequence[Hand], index: int,
               touching: Sequence[int] | None = None) -> list[Attached]:
        if touching is None:
            touching = self.touching(masks, subject)
        horizon = max(self.keep_frames, 2)
        self._memory = [m for m in self._memory if index - m.last_hand <= horizon]
        attached: list[Attached] = []
        updated: list[_Held] = []
        for i in touching:
            box = tuple(float(v) for v in boxes[i])
            match = max(self._memory, key=lambda m: box_iou(box, m.box), default=None)
            if match is not None and box_iou(box, match.box) >= self.match_iou:
                self._memory.remove(match)
            else:
                match = None
            if near_hand(masks[i], hands):
                streak = match.streak + 1 if match is not None and \
                    index - match.last_hand <= 2 else 1
                is_attached = streak >= self.confirm_frames or \
                    (match is not None and match.attached)
                updated.append(_Held(box, names[i], index, streak, is_attached))
                if is_attached:
                    attached.append(Attached(i, names[i], "hand"))
            elif match is not None:
                keep = match.attached and index - match.last_hand <= self.keep_frames
                updated.append(_Held(box, names[i], match.last_hand, match.streak, keep))
                if keep:
                    attached.append(Attached(i, names[i], "kept"))
        # Remembered objects not seen this frame stay remembered until they expire.
        self._memory = updated + self._memory
        return attached


# -- matte -----------------------------------------------------------------------------------


def static_pixels(gray: np.ndarray, previous: np.ndarray | None, threshold: float,
                  window: int = 5) -> np.ndarray | None:
    """Pixels whose brightness barely changed since the previous frame (box-averaged absolute
    difference below ``threshold`` grey levels). ``None`` on the first frame."""
    if previous is None or previous.shape != gray.shape:
        return None
    diff = cv2.absdiff(gray, previous).astype(np.float32)
    if window > 1:
        diff = cv2.blur(diff, (window, window))
    return diff < threshold


def refine_edges(alpha: np.ndarray, erode_px: int = 1, feather_sigma: float = 1.2) -> np.ndarray:
    """Erode by ``erode_px`` (removes the 1-2 px background fringe of a segmentation mask) and
    feather with a Gaussian of ``feather_sigma`` px (a soft edge instead of a staircase)."""
    alpha = alpha.astype(np.float32, copy=False)
    if erode_px > 0:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * erode_px + 1,) * 2)
        alpha = cv2.erode(alpha, kernel)
    if feather_sigma > 0:
        alpha = cv2.GaussianBlur(alpha, (0, 0), feather_sigma)
    return np.clip(alpha, 0.0, 1.0)


def edge_band(mask: np.ndarray, radius: int) -> np.ndarray:
    """Pixels within about ``radius`` px of the mask's outline, on either side."""
    m = mask.astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
    return cv2.dilate(m, kernel).astype(bool) & ~cv2.erode(m, kernel).astype(bool)


class MatteFilter:
    """Hard subject mask per frame -> soft, temporally stable alpha matte.

    ``temporal`` (0-1) is the weight of the previous frame in a running average applied only to
    static pixels (see :func:`static_pixels`) within ``edge_band_px`` of the new mask's outline;
    0 disables it. The band keeps the smoothing to edge jitter: when a whole object leaves the
    mask (a held object put down), it goes at once instead of fading out over several frames
    (0 = smooth every static pixel). When the subject is missing
    (``update(gray, None)``) the last matte is held for ``hold_frames`` frames, then the matte
    is empty.
    """

    def __init__(self, *, temporal: float = 0.6, static_threshold: float = 6.0,
                 edge_band_px: int = 4, erode_px: int = 1, feather_sigma: float = 1.2,
                 hold_frames: int = 5) -> None:
        if not 0.0 <= temporal < 1.0:
            raise ValueError("temporal must be in [0, 1)")
        self.temporal = temporal
        self.static_threshold = static_threshold
        self.edge_band_px = edge_band_px
        self.erode_px = erode_px
        self.feather_sigma = feather_sigma
        self.hold_frames = hold_frames
        self.reset()

    def reset(self) -> None:
        self._smoothed: np.ndarray | None = None
        self._gray: np.ndarray | None = None
        self._missing = 0
        self.static: np.ndarray | None = None
        """Static-pixel map of the last update (``None`` on the first frame)."""
        self.held = False
        """True when the last update reused the previous matte (subject missing)."""

    def update(self, gray: np.ndarray, hard: np.ndarray | None) -> np.ndarray:
        self.static = static_pixels(gray, self._gray, self.static_threshold)
        self._gray = gray
        self.held = False
        if hard is None:
            self._missing += 1
            if self._smoothed is not None and self._missing <= self.hold_frames:
                self.held = True
                return refine_edges(self._smoothed, self.erode_px, self.feather_sigma)
            self._smoothed = None
            return np.zeros(gray.shape, dtype=np.float32)
        self._missing = 0
        current = hard.astype(np.float32)
        if self.temporal > 0 and self._smoothed is not None and self.static is not None:
            blended = self.temporal * self._smoothed + (1.0 - self.temporal) * current
            where = self.static
            if self.edge_band_px > 0:
                where = where & edge_band(hard, self.edge_band_px)
            current = np.where(where, blended, current)
        self._smoothed = current
        return refine_edges(current, self.erode_px, self.feather_sigma)


def boundary_length(mask: np.ndarray) -> int:
    """Number of mask pixels with a 4-neighbour outside the mask (the frame edge does not count
    as outside)."""
    m = mask.astype(np.uint8)
    if not m.any():
        return 0
    eroded = cv2.erode(m, np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], np.uint8),
                       borderType=cv2.BORDER_REPLICATE)
    return int(np.count_nonzero(m & (1 - eroded)))


def flicker_px(previous: np.ndarray | None, alpha: np.ndarray,
               static: np.ndarray | None) -> float | None:
    """How much the matte changed where the picture did not, in pixels of edge displacement.

    Sum of ``|alpha - previous|`` over static pixels, divided by the length of the subject's
    outline (``alpha >= 0.5``). An edge that jumps 1 px back and forth along its whole length
    scores 1.0; a perfectly still matte over a still scene scores 0. ``None`` when it cannot be
    measured (first frame, no outline).
    """
    if previous is None or static is None:
        return None
    length = boundary_length(alpha >= 0.5)
    if length == 0:
        return None
    change = np.abs(alpha.astype(np.float32) - previous.astype(np.float32))
    return float(change[static].sum()) / length


# -- compositing -----------------------------------------------------------------------------


def parse_colour(value: str | Sequence[int]) -> Bgr:
    """``"#RRGGBB"``, ``"rgb(R, G, B)"`` / ``"rgba(R, G, B, A)"`` or ``[R, G, B]`` -> BGR."""
    if isinstance(value, str) and value.strip().lower().startswith("rgb"):
        inside = value[value.index("(") + 1:value.rindex(")")] if "(" in value else ""
        value = [round(float(v)) for v in inside.split(",")[:3]]
        if len(value) != 3:
            raise ValueError("colour must be rgb(R, G, B)")
    if isinstance(value, str):
        text = value.strip().lstrip("#")
        if len(text) != 6:
            raise ValueError(f"colour must be #RRGGBB, got {value!r}")
        r, g, b = (int(text[i:i + 2], 16) for i in (0, 2, 4))
    else:
        r, g, b = (int(v) for v in value)
    for channel in (r, g, b):
        if not 0 <= channel <= 255:
            raise ValueError(f"colour channels must be 0-255, got {value!r}")
    return b, g, r


def cover_fit(image: np.ndarray, size_wh: tuple[int, int]) -> np.ndarray:
    """Scale ``image`` to cover ``size_wh`` and crop the centre (no stretching, no bars)."""
    width, height = size_wh
    ih, iw = image.shape[:2]
    scale = max(width / iw, height / ih)
    nw, nh = max(width, round(iw * scale)), max(height, round(ih * scale))
    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    resized = cv2.resize(image, (nw, nh), interpolation=interpolation)
    x0, y0 = (nw - width) // 2, (nh - height) // 2
    return np.ascontiguousarray(resized[y0:y0 + height, x0:x0 + width])


def masked_blur(frame: np.ndarray, alpha: np.ndarray, sigma: float,
                scale: float = 0.25) -> np.ndarray:
    """The frame's background, blurred without the subject smeared into it.

    A plain blur of the whole frame spreads the person's colours into a halo around them. Here
    the blur is a normalised convolution of the background only:
    ``blur(frame x (1 - alpha)) / blur(1 - alpha)``. It runs at ``scale`` of the resolution
    (a strong blur loses nothing by it) and is scaled back up.
    """
    height, width = frame.shape[:2]
    small_wh = (max(1, round(width * scale)), max(1, round(height * scale)))
    small = cv2.resize(frame, small_wh, interpolation=cv2.INTER_AREA).astype(np.float32)
    weight = 1.0 - cv2.resize(alpha.astype(np.float32), small_wh, interpolation=cv2.INTER_AREA)
    s = max(0.5, sigma * scale)
    numerator = cv2.GaussianBlur(small * weight[..., None], (0, 0), s)
    denominator = cv2.GaussianBlur(weight, (0, 0), s)[..., None]
    plain = cv2.GaussianBlur(small, (0, 0), s)
    background = np.where(denominator > 1e-3, numerator / np.maximum(denominator, 1e-3), plain)
    background = cv2.resize(background, (width, height), interpolation=cv2.INTER_LINEAR)
    return np.clip(background, 0, 255).astype(np.uint8)


def composite(frame: np.ndarray, alpha: np.ndarray, background: np.ndarray) -> np.ndarray:
    """``alpha x frame + (1 - alpha) x background``, as uint8."""
    a = alpha.astype(np.float32)[..., None]
    out = frame.astype(np.float32) * a + background.astype(np.float32) * (1.0 - a)
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)


def studio_backdrop(size_wh: tuple[int, int]) -> np.ndarray:
    """A plain studio backdrop (BGR): a soft blue-teal gradient with a light spot behind the
    subject and a darker floor band (the default background of ``image`` mode)."""
    width, height = size_wh
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    u, v = xx / max(1, width - 1), yy / max(1, height - 1)
    top = np.array([120, 72, 38], np.float32)       # BGR deep blue
    bottom = np.array([96, 118, 52], np.float32)    # BGR teal
    image = top * (1 - v[..., None]) + bottom * v[..., None]
    spot = np.exp(-(((u - 0.55) / 0.32) ** 2 + ((v - 0.38) / 0.42) ** 2))
    image += spot[..., None] * np.array([70, 70, 55], np.float32)
    floor = np.clip((v - 0.78) / 0.22, 0, 1)
    image *= (1 - 0.35 * floor)[..., None]
    vignette = 1 - 0.25 * (((u - 0.5) * 2) ** 2 + ((v - 0.5) * 2) ** 2) / 2
    image *= vignette[..., None]
    return np.clip(image, 0, 255).astype(np.uint8)


def cutout_rgba(frame: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """The subject as a BGRA image (for a PNG with transparency)."""
    a = np.clip(alpha.astype(np.float32) * 255 + 0.5, 0, 255).astype(np.uint8)
    return np.dstack([frame, a])


# -- statistics ------------------------------------------------------------------------------


@dataclass(frozen=True)
class FrameStats:
    index: int
    people: int        # people the model found above the subject threshold
    subjects: int      # people kept as the subject
    held: tuple[str, ...]  # objects added to the subject, by class name
    matte_share: float  # share of the frame with alpha >= 0.5
    flicker: float | None  # flicker_px, None when not measurable
    held_matte: bool = False  # the matte was held over a missing subject


def per_frame_rows(stats: Sequence[FrameStats], fps: float) -> list[dict]:
    """One row per processed frame, with ``time_s`` (core.report draws charts from it)."""
    return [{
        "time_s": round(s.index / fps, 3),
        "frame": s.index,
        "people": s.people,
        "subjects": s.subjects,
        "held_objects": " ".join(sorted(s.held)),
        "matte_pct": round(100 * s.matte_share, 2),
        "flicker_px": "" if s.flicker is None else round(s.flicker, 3),
        "matte_held": int(s.held_matte),
    } for s in stats]


def per_second(stats: Sequence[FrameStats], fps: float) -> list[dict]:
    """One row per second of video: subjects, frames with a held object, matte share, flicker."""
    seconds: dict[int, list[FrameStats]] = {}
    for s in stats:
        seconds.setdefault(int(s.index / fps), []).append(s)
    rows = []
    for second in sorted(seconds):
        group = seconds[second]
        flicker = [s.flicker for s in group if s.flicker is not None]
        names = sorted({name for s in group for name in s.held})
        rows.append({
            "second": second,
            "frames": len(group),
            "subjects": max(s.subjects for s in group),
            "held_frames": sum(1 for s in group if s.held),
            "held_objects": " ".join(names) or "-",
            "matte_pct": round(100 * float(np.mean([s.matte_share for s in group])), 2),
            "flicker_px": round(float(np.mean(flicker)), 3) if flicker else "",
        })
    return rows
