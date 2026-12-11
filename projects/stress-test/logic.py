"""Model-free decisions of the stress test: how a frame is degraded, and what counts as broken.

* **Degradations** (:data:`DEGRADATIONS`, :func:`degrade`): six ways a real camera delivers a
  worse picture than the clean daytime samples, each with one parameter in physical terms -
  Gaussian blur (sigma in pixels at 720p), low light (light reaching the sensor as a fraction
  of the clip's, with the sensor noise the gain brings back up), noise alone (sigma in 8-bit
  levels), resolution (the height the camera or stream delivers), JPEG quality (a stand-in for
  a starved video bitrate) and frame rate (every k-th frame; changes which frames are seen, not
  the pixels).
* **Event matching** (:func:`match_events`, :func:`compare_events`): which crossings of the
  clean run a degraded run lost, and which it added, matched in time.
* **The breaking rule** (:func:`tolerance`, :func:`is_broken`, :func:`breaking_point`): a level
  breaks the count when it differs from the clean run by more than one event or more than 10 %,
  whichever is larger; the breaking level is the first such level, and the whole curve is kept
  because it need not be monotone.
* **Rows** for the CSV, the terminal and the clip x degradation benchmark.

Everything works on plain arrays and ``supervision.Detections``; nothing here loads a model.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction

import cv2
import numpy as np
import supervision as sv

REFERENCE_HEIGHT = 720
"""Blur sigmas are given in pixels of a 720-line frame and scaled to the actual height."""


# -- colour: sRGB <-> linear light ---------------------------------------------------------


def _srgb_to_linear(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    return np.where(values <= 0.04045, values / 12.92, ((values + 0.055) / 1.055) ** 2.4)


def _linear_to_srgb(values: np.ndarray) -> np.ndarray:
    values = np.clip(np.asarray(values, dtype=np.float64), 0.0, 1.0)
    return np.where(values <= 0.0031308, values * 12.92,
                    1.055 * values ** (1 / 2.4) - 0.055)


_DECODE = _srgb_to_linear(np.arange(256) / 255.0).astype(np.float32)
"""8-bit sRGB code -> linear light in [0, 1]."""
_ENCODE_STEPS = 65535
_ENCODE = np.rint(_linear_to_srgb(np.arange(_ENCODE_STEPS + 1) / _ENCODE_STEPS) * 255
                  ).astype(np.uint8)
"""Linear light quantised to 16 bits -> 8-bit sRGB code (a table: much faster than pow)."""


def to_linear(image: np.ndarray) -> np.ndarray:
    """8-bit sRGB image -> float32 linear light in [0, 1] (the IEC 61966-2-1 curve)."""
    return _DECODE[image]


def to_srgb8(linear: np.ndarray) -> np.ndarray:
    """Linear light (clipped to [0, 1]) -> 8-bit sRGB image."""
    index = np.asarray(linear, dtype=np.float32) * np.float32(_ENCODE_STEPS)
    index += 0.5
    np.clip(index, 0, _ENCODE_STEPS, out=index)
    return _ENCODE[index.astype(np.uint16)]


# -- the degradations ----------------------------------------------------------------------


def frame_noise(shape: tuple[int, ...], seed: int, frame_index: int) -> np.ndarray:
    """Standard normal noise (float32) for one frame, fixed by ``(seed, frame_index)`` only:
    a run repeats exactly, every level of a degradation is given the same pattern (only
    scaled; compute it once per frame and pass it on), and skipping or capping frames does not
    shift the noise of the others."""
    rng = np.random.default_rng([int(seed), int(frame_index)])
    return rng.standard_normal(shape, dtype=np.float32)


def blur(image: np.ndarray, sigma: float, reference_height: int = REFERENCE_HEIGHT
         ) -> np.ndarray:
    """Gaussian blur of ``sigma`` pixels at ``reference_height`` lines (scaled to the image):
    an out-of-focus or dirty lens, or a soft cheap one. ``sigma <= 0`` is the identity."""
    if sigma <= 0:
        return image
    scaled = sigma * image.shape[0] / reference_height
    return cv2.GaussianBlur(image, (0, 0), sigmaX=scaled, sigmaY=scaled,
                            borderType=cv2.BORDER_REPLICATE)


def add_noise(image: np.ndarray, sigma: float, normal: np.ndarray) -> np.ndarray:
    """Add Gaussian noise of ``sigma`` 8-bit levels to every channel of every pixel
    independently (``normal``: standard normal values of the image's shape, see
    :func:`frame_noise`), then round and clip to 0-255. ``sigma <= 0`` is the identity."""
    if sigma <= 0:
        return image
    values = image.astype(np.float32)
    values += normal * np.float32(sigma)
    values += 0.5
    np.clip(values, 0, 255, out=values)
    return values.astype(np.uint8)


@dataclass(frozen=True)
class SensorModel:
    """The sensor assumed by :func:`low_light` (values of the order of a small CMOS sensor
    such as those in security cameras; they are assumptions, not a measured camera)."""

    electrons_at_white: float = 6000.0
    """Electrons a pixel collects for linear value 1.0 at the clean clip's exposure."""
    read_noise: float = 3.0
    """Read noise in electrons (RMS), added once per exposure whatever the light."""


def low_light_noise_std(linear: np.ndarray, factor: float, sensor: SensorModel) -> np.ndarray:
    """Standard deviation (linear light, after the gain) of the noise :func:`low_light` adds.

    With light ``factor`` times the clean clip's, a pixel of linear value ``L`` collects
    ``s = L * factor * N`` electrons (``N = electrons_at_white``); shot noise has variance
    ``s`` and read noise ``r**2``. The camera's gain ``1 / factor`` brings the picture back to
    the clean brightness, so after it the variance is ``L / (factor N) + r**2 / (factor N)**2``.
    The clean frame already carries the noise of ``factor = 1``; only the difference is added,
    so ``factor = 1`` adds nothing.
    """
    shot, read = _noise_terms(factor, sensor)
    return np.sqrt(np.maximum(linear * shot + read, 0.0))


def _noise_terms(factor: float, sensor: SensorModel) -> tuple[float, float]:
    """``(a, b)`` such that the added variance is ``a * linear + b``."""
    n = sensor.electrons_at_white
    return (1.0 / factor - 1.0) / n, (sensor.read_noise / n) ** 2 * (1.0 / factor ** 2 - 1.0)


def low_light(image: np.ndarray, factor: float, normal: np.ndarray,
              sensor: SensorModel | None = None) -> np.ndarray:
    """The same scene with ``factor`` times the light (``1/16`` = 4 stops darker, dusk on a
    camera that has already opened its iris and shutter), amplified back to the clean
    brightness by the camera's gain: brightness is unchanged, but the photon (shot) and read
    noise of the dim exposure are amplified with it (:func:`low_light_noise_std`).

    Worked in linear light, each channel independently; ``factor >= 1`` is the identity.
    Not modelled: the motion blur of a longer exposure, the camera's own noise reduction
    (which smears), colour noise correlated by demosaicing, and a gain limit (beyond it a real
    picture also gets darker).
    """
    if factor >= 1:
        return image
    if factor <= 0:
        raise ValueError(f"light factor must be > 0, got {factor}")
    shot, read = _noise_terms(factor, sensor or SensorModel())
    linear = to_linear(image)
    noisy = linear * np.float32(shot)  # the variance, then the standard deviation, in place
    noisy += np.float32(read)
    np.sqrt(noisy, out=noisy)
    noisy *= normal
    noisy += linear
    return to_srgb8(noisy)


def resample(image: np.ndarray, height: int) -> np.ndarray:
    """Downscale to ``height`` lines (area average, aspect kept) and back up (bilinear): what a
    lower-resolution camera or stream delivers, shown at the original size. A height equal to
    or above the image's is the identity."""
    source_height, source_width = image.shape[:2]
    if height >= source_height:
        return image
    width = max(1, round(source_width * height / source_height))
    small = cv2.resize(image, (width, max(1, int(height))), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (source_width, source_height), interpolation=cv2.INTER_LINEAR)


def jpeg(image: np.ndarray, quality: float) -> np.ndarray:
    """Encode and decode each frame as JPEG at ``quality`` (OpenCV / libjpeg scale 1-100):
    a stand-in for a starved video bitrate. Blocking and ringing are similar; inter-frame
    effects of a video codec (motion smearing, a keyframe pulse) are not modelled.
    ``quality >= 100`` is the identity (no re-encode)."""
    if quality >= 100:
        return image
    ok, data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, int(round(quality))])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def keeps_frame(frame_index: int, step: int) -> bool:
    """Frame-rate degradation: a camera at ``1/step`` of the clip's rate delivers frames
    0, step, 2*step ... of it (the same pictures, bigger jumps between them)."""
    if step < 1:
        raise ValueError(f"frame step must be >= 1, got {step}")
    return frame_index % int(step) == 0


@dataclass(frozen=True)
class Degradation:
    """One kind of degradation, its parameter, and its default levels (mild to broken)."""

    name: str
    parameter: str
    unit: str
    clean: float
    """The parameter value that leaves the frame unchanged."""
    levels: tuple[float, ...]
    """Default levels, from no visible effect to clearly broken."""
    stochastic: bool = False
    """Draws random numbers (noise): run with several seeds to see the spread."""
    frame_step: bool = False
    """Changes which frames are processed, not the pixels."""
    description: str = ""

    def label(self, value: float) -> str:
        """Short label of one level, for tiles, tables and charts."""
        return format_level(self.name, value)


DEGRADATIONS: dict[str, Degradation] = {
    item.name: item for item in (
        Degradation("blur", "sigma", "px at 720p", 0.0, (1.0, 2.0, 4.0, 6.0, 8.0, 12.0),
                    description="Gaussian blur: out of focus, a dirty or soft lens"),
        Degradation("lowlight", "light", "x the clip's", 1.0,
                    (1 / 4, 1 / 16, 1 / 64, 1 / 256, 1 / 512, 1 / 1024), stochastic=True,
                    description="less light, gained back up: shot and read noise amplified"),
        Degradation("noise", "sigma", "8-bit levels", 0.0, (10.0, 20.0, 30.0, 45.0, 60.0, 80.0),
                    stochastic=True, description="Gaussian noise alone"),
        Degradation("resolution", "height", "lines", 720.0, (540.0, 360.0, 240.0, 180.0, 120.0),
                    description="a lower-resolution camera or stream, scaled back up"),
        Degradation("jpeg", "quality", "JPEG 1-100", 100.0, (50.0, 20.0, 10.0, 7.0, 5.0, 3.0),
                    description="JPEG per frame: stand-in for a starved video bitrate"),
        Degradation("framerate", "step", "every k-th frame", 1.0, (2.0, 3.0, 5.0, 10.0, 15.0, 30.0),
                    frame_step=True, description="a lower frame rate: same pictures, bigger "
                                                 "jumps for the tracker"),
    )
}


def get_degradation(name: str) -> Degradation:
    if name not in DEGRADATIONS:
        raise ValueError(f"unknown degradation {name!r}; choose from {list(DEGRADATIONS)}")
    return DEGRADATIONS[name]


def format_level(name: str, value: float) -> str:
    """``blur`` 3 -> ``sigma 3``, ``lowlight`` 1/64 -> ``1/64 light``, ``framerate`` 5 ->
    ``1/5 fps`` ... ; the clean value -> ``clean``."""
    degradation = get_degradation(name)
    if value == degradation.clean:
        return "clean"
    if name == "lowlight":
        fraction = Fraction(value).limit_denominator(100000)
        stops = -math.log2(value)
        text = f"1/{round(1 / value)}" if fraction.numerator == 1 else f"{value:g}"
        return f"{text} light ({stops:.3g} EV)"
    number = f"{value:g}"
    return {"blur": f"sigma {number} px", "noise": f"noise {number}",
            "resolution": f"{number} lines", "jpeg": f"JPEG q{number}",
            "framerate": f"1/{number} frames"}[name]


def axis_label(name: str, value: float) -> str:
    """A level as a chart axis label: the number alone (``3``, ``1/64``, ``q10``, ``1/5``)."""
    if value == get_degradation(name).clean:
        return "clean"
    if name == "lowlight":
        fraction = Fraction(value).limit_denominator(100000)
        return f"1/{round(1 / value)}" if fraction.numerator == 1 else f"{value:g}"
    if name == "jpeg":
        return f"q{value:g}"
    if name == "framerate":
        return f"1/{value:g}"
    return f"{value:g}"


def check_level(name: str, value: float) -> None:
    """Raise ``ValueError`` unless ``value`` is a valid, non-clean level of ``name``."""
    degradation = get_degradation(name)
    if value == degradation.clean:
        raise ValueError(f"level {value:g} of {name} is the clean reference, which always "
                         "runs; leave it out")
    whole = value == int(value)
    valid, rule = {
        "blur": (value > 0, "a sigma > 0 px"),
        "lowlight": (0 < value < 1, "a light fraction in (0, 1), such as 1/64"),
        "noise": (value > 0, "a sigma > 0 levels"),
        "resolution": (whole and value >= 8, "a whole number of lines >= 8"),
        "jpeg": (whole and 1 <= value < 100, "a whole JPEG quality from 1 to 99"),
        "framerate": (whole and value >= 2, "a whole frame step >= 2"),
    }[name]
    if not valid:
        raise ValueError(f"{name} levels must be {rule}, got {value:g}")


def parse_level(text: str | float) -> float:
    """A level typed by a user: ``3``, ``0.5`` or a fraction such as ``1/64``."""
    if isinstance(text, (int, float)):
        return float(text)
    return float(Fraction(str(text).strip()))


def degrade(image: np.ndarray, name: str, value: float, *, seed: int = 0,
            frame_index: int = 0, sensor: SensorModel | None = None,
            normal: np.ndarray | None = None) -> np.ndarray:
    """Apply degradation ``name`` at level ``value`` to one BGR frame. Frame rate does not
    touch the pixels (see :func:`keeps_frame`): it returns the frame unchanged. For the random
    ones, ``normal`` is this frame's :func:`frame_noise` for ``seed`` (made here if missing)."""
    degradation = get_degradation(name)
    if value == degradation.clean or degradation.frame_step:
        return image
    if degradation.stochastic and normal is None:
        normal = frame_noise(image.shape, seed, frame_index)
    if name == "blur":
        return blur(image, value)
    if name == "noise":
        return add_noise(image, value, normal)
    if name == "lowlight":
        return low_light(image, value, normal, sensor)
    if name == "resolution":
        return resample(image, int(round(value)))
    if name == "jpeg":
        return jpeg(image, value)
    raise AssertionError(name)


def gradient_energy(image: np.ndarray) -> float:
    """Mean squared Sobel gradient of the grey image: drops as an image gets blurrier."""
    grey = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32) if image.ndim == 3 \
        else image.astype(np.float32)
    gx = cv2.Sobel(grey, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(grey, cv2.CV_32F, 0, 1, ksize=3)
    return float(np.mean(gx * gx + gy * gy))


# -- what the detector and the tracker saw ---------------------------------------------------


class RunStats:
    """Per-variant measures that need no ground truth: detections per processed frame,
    their mean confidence, and every track id's first and last time."""

    def __init__(self) -> None:
        self.frames = 0
        self.detections = 0
        self.confidence_sum = 0.0
        self.tracks: dict[int, list[float]] = {}

    def add(self, detections: sv.Detections, tracked: sv.Detections, time_s: float) -> None:
        self.frames += 1
        self.detections += len(detections)
        if len(detections) and detections.confidence is not None:
            self.confidence_sum += float(np.sum(detections.confidence))
        if len(tracked) and tracked.tracker_id is not None:
            for tracker_id in tracked.tracker_id:
                life = self.tracks.setdefault(int(tracker_id), [time_s, time_s, 0])
                life[1] = time_s
                life[2] += 1

    @property
    def detections_per_frame(self) -> float:
        return self.detections / self.frames if self.frames else 0.0

    @property
    def mean_confidence(self) -> float | None:
        return self.confidence_sum / self.detections if self.detections else None

    def short_ids(self, seconds: float) -> int:
        """Ids whose first and last sighting are less than ``seconds`` apart (fragments)."""
        return sum(last - first < seconds for first, last, _ in self.tracks.values())


# -- comparing a degraded run with the clean one --------------------------------------------


def match_events(reference: Sequence[int], other: Sequence[int], tolerance: int
                 ) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    """Match two lists of event frames (crossings) within ``tolerance`` frames, nearest first.

    Returns the matched pairs ``(reference frame, other frame)``, the reference frames with no
    partner (lost) and the other frames with no partner (appeared). Copied from
    ``projects/tracker-comparison/logic.py``."""
    pairs = sorted((abs(a - b), i, j) for i, a in enumerate(reference)
                   for j, b in enumerate(other) if abs(a - b) <= tolerance)
    used_a: set[int] = set()
    used_b: set[int] = set()
    matched = []
    for _, i, j in pairs:
        if i in used_a or j in used_b:
            continue
        used_a.add(i)
        used_b.add(j)
        matched.append((int(reference[i]), int(other[j])))
    missing = [int(frame) for i, frame in enumerate(reference) if i not in used_a]
    extra = [int(frame) for j, frame in enumerate(other) if j not in used_b]
    return sorted(matched), missing, extra


def compare_events(clean: Sequence[dict], degraded: Sequence[dict], tolerance: int,
                   fps: float) -> dict:
    """Crossings of the clean run that a degraded run lost, and ones it added, matched per
    direction within ``tolerance`` frames. Events are dicts with ``tracker_id``,
    ``frame_index`` and ``direction`` (as ``core.counting.Crossing``)."""
    lost, appeared, matched = [], [], 0
    for direction in sorted({event["direction"] for event in [*clean, *degraded]}):
        reference = [e for e in clean if e["direction"] == direction]
        other = [e for e in degraded if e["direction"] == direction]
        pairs, missing, extra = match_events([e["frame_index"] for e in reference],
                                             [e["frame_index"] for e in other], tolerance)
        matched += len(pairs)
        # Two crossings in one frame stay two: each frame's events are handed out in order,
        # the matched ones first (as model-comparison does).
        reference_by_frame, other_by_frame = _by_frame(reference), _by_frame(other)
        for a, b in pairs:
            reference_by_frame[a].pop(0)
            other_by_frame[b].pop(0)
        lost += [_describe(reference_by_frame[frame].pop(0), fps) for frame in missing]
        appeared += [_describe(other_by_frame[frame].pop(0), fps) for frame in extra]
    order = lambda item: item["frame_index"]  # noqa: E731
    return {"matched": matched, "lost": sorted(lost, key=order),
            "appeared": sorted(appeared, key=order)}


def _by_frame(events: Sequence[dict]) -> dict[int, list[dict]]:
    grouped: dict[int, list[dict]] = {}
    for event in events:
        grouped.setdefault(int(event["frame_index"]), []).append(event)
    return grouped


def _describe(event: dict, fps: float) -> dict:
    return {"tracker_id": int(event["tracker_id"]), "frame_index": int(event["frame_index"]),
            "time_s": round(event["frame_index"] / fps, 2), "direction": event["direction"]}


# -- the breaking rule ---------------------------------------------------------------------


def tolerance(clean_count: int) -> float:
    """How far a count may move from the clean run before it counts as broken: one event or
    10 % of the clean count, whichever is larger."""
    return max(1.0, 0.1 * clean_count)


def is_broken(count: int, clean_count: int) -> bool:
    """True when ``count`` differs from the clean count by more than :func:`tolerance`."""
    return abs(count - clean_count) > tolerance(clean_count) + 1e-9


@dataclass(frozen=True)
class BreakingPoint:
    """Where a curve (count per level, mild to severe) first breaks, and how it behaves."""

    level: float | None
    """First broken level, or ``None`` when no level breaks the count."""
    index: int | None
    last_good: float | None
    """The level just before the breaking one (``None`` when the first level breaks)."""
    broken: tuple[bool, ...]
    recovered: tuple[float, ...]
    """Levels after the breaking one that are within tolerance again (a non-monotone curve)."""
    monotone: bool
    """Does the distance from the clean count never shrink from one level to the next?"""
    tolerance: float


def breaking_point(levels: Sequence[float], counts: Sequence[int], clean_count: int
                   ) -> BreakingPoint:
    """Apply the breaking rule to one curve. ``levels`` run from mild to severe."""
    if len(levels) != len(counts):
        raise ValueError("levels and counts must have the same length")
    broken = tuple(is_broken(count, clean_count) for count in counts)
    index = next((i for i, flag in enumerate(broken) if flag), None)
    distances = [abs(count - clean_count) for count in counts]
    monotone = all(b >= a for a, b in zip(distances, distances[1:], strict=False))
    recovered = () if index is None else tuple(
        float(levels[i]) for i in range(index + 1, len(levels)) if not broken[i])
    return BreakingPoint(
        level=None if index is None else float(levels[index]), index=index,
        last_good=None if index in (None, 0) else float(levels[index - 1]),
        broken=broken, recovered=recovered, monotone=monotone,
        tolerance=tolerance(clean_count))


def truth_error(count: int, truth: Sequence[int] | None) -> int | None:
    """0 inside the by-eye range ``(low, high)``, else the signed distance to it. Copied from
    ``projects/tracker-comparison/logic.py``."""
    if truth is None:
        return None
    low, high = truth
    if low > high:
        raise ValueError(f"truth range must be (low, high), got {tuple(truth)}")
    if count < low:
        return count - low
    if count > high:
        return count - high
    return 0


def format_truth(truth: Sequence[int] | None) -> str:
    if truth is None:
        return "-"
    low, high = truth
    return str(low) if low == high else f"{low}-{high}"


# -- rows ----------------------------------------------------------------------------------


def verdict(point: BreakingPoint, name: str) -> str:
    """One line: ``breaks at sigma 6 px (last good sigma 4 px)``, ``did not break it`` ..."""
    if point.level is None:
        return "did not break it"
    text = f"breaks at {format_level(name, point.level)}"
    if point.last_good is not None:
        text += f" (last good {format_level(name, point.last_good)})"
    else:
        text += " (the mildest level)"
    if point.recovered:
        text += "; within tolerance again at " + ", ".join(
            format_level(name, level) for level in point.recovered)
    return text


def benchmark_rows(results: dict[str, dict[str, dict]]) -> list[dict]:
    """The clip x degradation table: one row per clip and degradation with the clean count,
    the count by eye, the counts per level, and the breaking level.

    ``results[clip][degradation]`` is a dict with ``clean``, ``truth`` (or ``None``),
    ``levels``, ``counts`` (seed 0), optionally ``spread`` (``[min, max]`` per level over
    seeds) and ``breaking`` (seed -> level or ``None``)."""
    rows = []
    for clip, per_degradation in results.items():
        for name, result in per_degradation.items():
            levels, counts = result["levels"], result["counts"]
            point = breaking_point(levels, counts, result["clean"])
            spread = result.get("spread")
            curve = []
            for i, (level, count) in enumerate(zip(levels, counts, strict=True)):
                text = f"{format_level(name, level)}: {count}"
                if spread and spread[i][0] != spread[i][1]:
                    text += f" ({spread[i][0]}-{spread[i][1]})"
                curve.append(text)
            per_seed = result.get("breaking") or {}
            rows.append({
                "clip": clip,
                "degradation": name,
                "clean": result["clean"],
                "by_eye": format_truth(result.get("truth")),
                "breaking_level": "-" if point.level is None else format_level(name,
                                                                               point.level),
                "last_good": "-" if point.last_good is None else format_level(name,
                                                                              point.last_good),
                "breaking_per_seed": "; ".join(
                    f"seed {seed}: {'-' if level is None else format_level(name, level)}"
                    for seed, level in per_seed.items()) if len(per_seed) > 1 else "",
                "monotone": point.monotone,
                "curve": " | ".join(curve),
            })
    return rows
