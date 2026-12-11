"""The appearance encoder, owned by this project: person crops in, unit vectors out.

**Model.** ``yolo26n-reid.onnx``, Ultralytics' YOLO26 nano re-identification encoder (512
numbers per crop), downloaded on first use from the Ultralytics assets release into
``weights/`` (git-ignored), the way text-reading downloads its recognizer.

**Why not Ultralytics' own encoder.** ``ultralytics.trackers.utils.reid.ReID`` loads an ONNX
file through ``AutoBackend``, whose ONNX branch calls ``check_requirements("onnx")`` - a pip
install of the ``onnx`` package at run time (not a dependency of this repository), and of
``onnxruntime-gpu`` on a CUDA machine. Importing ``ultralytics.trackers`` at all also runs
``check_requirements("lap")``. So this file runs the model on an ONNX Runtime session of its
own and does what ``ReID.__call__`` does (ultralytics 8.4):

* crop the box widened by 2 % plus 10 pixels (``save_one_box``'s ``gain=1.02, pad=10``);
* BGR to RGB, scale to [0, 1], resize to a square (no letterbox, no mean / std), bilinear;
* run in batches; return the embedding.

Resizing in float32 with OpenCV gives the same numbers as Ultralytics' torch ``interpolate``
(cosine 0.99999994 on 24 crops of the footfall sample; on uint8 OpenCV rounds and the
cosine is 0.996).

**Input size.** The file's input is dynamic (``batch x 3 x height x width``). Its metadata
says ``imgsz [448, 448]`` and the Ultralytics tracking docs list the encoders at 448, but
Ultralytics' ``ReID`` reads only a *static* size from the file and otherwise uses its default,
224. Both were measured on pairs labelled by eye (README): 224 separates them as well as
448 or better, at a third of the time per crop, so 224 is this project's default
(``reid.imgsz``).

Anything with ``__call__(crops) -> (n, d) array``, ``device`` and ``imgsz`` can stand in for
:class:`ReidEncoder` (:class:`AppearanceEncoder`); the tests use a fake one.
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Literal, Protocol

import cv2
import numpy as np
from pydantic import Field

from core.config import StrictModel
from core.paths import resolve_weights

CROP_GAIN = 1.02   # ultralytics.utils.plotting.save_one_box defaults, as ReID uses them
CROP_PAD = 10
DEFAULT_IMGSZ = 224


class ReidConfig(StrictModel):
    """The appearance encoder (``reid:`` section of ``config.yaml``)."""

    weights: str = "yolo26n-reid.onnx"
    """ONNX encoder; a bare file name is looked up in (and downloaded to) ``weights/``."""
    device: str = "auto"
    """``auto`` = the GPU only when the installed ONNX Runtime has CUDA support (the plain
    ``onnxruntime`` package does not) and the detector runs on CUDA; otherwise ``cpu``."""
    imgsz: int | None = Field(DEFAULT_IMGSZ, gt=0)
    """Square input size; ``null`` = the file's static size, else its metadata ``imgsz``."""
    crop: Literal["mask", "box"] = "mask"
    """``mask``: pixels outside the person's mask are painted ``fill`` (the background and
    most of an occluding neighbour are removed); ``box``: the box as it is."""
    fill: int = Field(114, ge=0, le=255)
    """Grey level painted outside the mask (114, Ultralytics' letterbox grey)."""
    batch: int = Field(16, ge=1)
    """Crops per ONNX Runtime call."""


class AppearanceEncoder(Protocol):
    """What the pipeline needs from an encoder."""

    device: str
    imgsz: int

    def __call__(self, crops: list[np.ndarray]) -> np.ndarray:
        """BGR crops -> ``(n, d)`` embeddings (any scale; the logic normalises)."""


def onnx_cuda_available() -> bool:
    """True when the importable ONNX Runtime build can run on an NVIDIA GPU."""
    try:
        import onnxruntime
    except ImportError:
        return False
    return "CUDAExecutionProvider" in onnxruntime.get_available_providers()


def encoder_device(requested: str, detector_device: str) -> str:
    """Where the encoder runs: never somewhere that would need a package installed
    (copied from text-reading's ``recognizer_device``)."""
    wanted = detector_device if requested == "auto" else requested
    if wanted.startswith("cuda") and onnx_cuda_available():
        return wanted if ":" in wanted else "cuda:0"
    return "cpu"


def download_encoder(weights: str) -> Path:
    """Path of the encoder, downloaded from the Ultralytics assets release into ``weights/``
    when it is a bare file name that is not there yet (text-reading's
    ``download_recognizer``)."""
    path = resolve_weights(weights)
    if not path.exists():
        from ultralytics.utils.downloads import attempt_download_asset

        # Given a full path, attempt_download_asset downloads to that path (not the current
        # directory, which is what a bare name would do).
        attempt_download_asset(path)
    if not path.is_file():
        raise FileNotFoundError(f"Re-identification encoder {weights!r} not found and could "
                                f"not be downloaded to {path}.")
    return path


def crop_box(box: np.ndarray, frame_wh: tuple[int, int], gain: float = CROP_GAIN,
             pad: float = CROP_PAD) -> tuple[int, int, int, int]:
    """Integer crop window of a box: widened by ``gain`` and ``pad`` around its centre and
    clipped to the frame (``save_one_box``'s geometry)."""
    x1, y1, x2, y2 = (float(v) for v in box)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    w, h = (x2 - x1) * gain + pad, (y2 - y1) * gain + pad
    width, height = frame_wh
    left, top = int(max(0.0, cx - w / 2)), int(max(0.0, cy - h / 2))
    right, bottom = int(min(width, cx + w / 2)), int(min(height, cy + h / 2))
    return left, top, right, bottom


def person_crop(frame: np.ndarray, box: np.ndarray, mask: np.ndarray | None = None,
                fill: int | None = None) -> np.ndarray:
    """The crop the encoder sees. With ``mask`` (full-frame boolean) and ``fill``, pixels
    outside the mask are painted ``fill``."""
    left, top, right, bottom = crop_box(box, (frame.shape[1], frame.shape[0]))
    crop = frame[top:bottom, left:right].copy()
    if mask is not None and fill is not None and crop.size:
        crop[~mask[top:bottom, left:right]] = fill
    return crop


def model_imgsz(session, requested: int | None) -> int:
    """Input size: the file's static height if it has one, else ``requested``, else the
    metadata ``imgsz``, else 224."""
    shape = session.get_inputs()[0].shape
    if len(shape) == 4 and isinstance(shape[2], int) and shape[2] > 0:
        return int(shape[2])
    if requested:
        return int(requested)
    raw = session.get_modelmeta().custom_metadata_map.get("imgsz")
    try:
        value = ast.literal_eval(raw) if raw else None
    except (ValueError, SyntaxError):
        value = None
    if isinstance(value, (list, tuple)) and value:
        return int(value[0])
    return DEFAULT_IMGSZ


class ReidEncoder:
    """``yolo26n-reid.onnx`` on ONNX Runtime: BGR crops in, ``(n, 512)`` float32 out."""

    def __init__(self, path: str | Path, device: str = "cpu", imgsz: int | None = None,
                 batch: int = 16) -> None:
        import onnxruntime

        providers: list = ["CPUExecutionProvider"]
        if device.startswith("cuda"):
            index = int(device.partition(":")[2] or 0)
            providers.insert(0, ("CUDAExecutionProvider", {"device_id": index}))
        self.session = onnxruntime.InferenceSession(str(path), providers=providers)
        self.device = device if self.session.get_providers()[0] == "CUDAExecutionProvider" \
            else "cpu"
        self.input_name = self.session.get_inputs()[0].name
        self.imgsz = model_imgsz(self.session, imgsz)
        self.batch = batch
        self.metadata = dict(self.session.get_modelmeta().custom_metadata_map)

    @classmethod
    def from_config(cls, config: ReidConfig, detector_device: str = "cpu") -> ReidEncoder:
        return cls(download_encoder(config.weights), encoder_device(config.device,
                                                                    detector_device),
                   config.imgsz, config.batch)

    def prepare(self, crop: np.ndarray) -> np.ndarray:
        """One BGR crop as a ``(3, imgsz, imgsz)`` RGB float array in [0, 1]."""
        rgb = np.ascontiguousarray(crop[..., ::-1]).astype(np.float32) / 255.0
        square = cv2.resize(rgb, (self.imgsz, self.imgsz), interpolation=cv2.INTER_LINEAR)
        return square.transpose(2, 0, 1)

    def __call__(self, crops: list[np.ndarray]) -> np.ndarray:
        outputs = []
        for start in range(0, len(crops), self.batch):
            x = np.stack([self.prepare(c) for c in crops[start:start + self.batch]])
            outputs.append(self.session.run(None, {self.input_name: x})[0])
        if not outputs:
            width = self.session.get_outputs()[0].shape[-1]
            return np.zeros((0, width if isinstance(width, int) else 512), np.float32)
        return np.concatenate(outputs).astype(np.float32)
