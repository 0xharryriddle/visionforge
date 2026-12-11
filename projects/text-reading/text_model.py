"""The text spotter, owned by this project: find words in a frame, then read each one.

Two models, both downloaded into ``weights/`` on first use:

* **detector** - ``yolo26n-text.pt``, an Ultralytics YOLO26 oriented-box (OBB) model with one
  class, ``text``: one rotated box per word.
* **recognizer** - ``PP-OCRv6_medium_rec.onnx``, PaddleOCR's text-line recognizer exported to
  ONNX (18,708 characters: Latin, Chinese, Japanese ...). It reads one word crop at a time and
  returns the text with a confidence (the mean probability of the decoded characters).

``core.models.Segmenter`` returns objects without text, so this project keeps its own wrapper
with its own interface::

    spotter = TextSpotter(config.model, config.recognizer)
    corners, scores = spotter.detect(frame)       # (N, 4, 2) rotated word boxes, confidences
    reads = spotter.read_boxes(frame, corners)    # [(text, recognizer confidence 0-1), ...]
    words = spotter.read(frame)                   # both, as supervision.Detections with
                                                  # data["text"], data["text_confidence"],
                                                  # data["xyxyxyxy"]

The two steps are separate so that the pipeline can skip reading a word it already knows.
Anything with ``detect``, ``read_boxes``, ``device`` and ``recognizer_device`` can stand in
for :class:`TextSpotter` (:class:`TextModel`); the tests use a fake one.

Why not ``ultralytics.solutions.OCR`` as is? It is built on ``BaseSolution`` (its own config,
window and annotation), and its ``TextRecognizer`` loads the ONNX model through Ultralytics'
ONNX backend, which calls ``check_requirements("onnx")`` - a pip install of the ``onnx``
package at run time when it is missing (it is not a dependency of this repository), and of
``onnxruntime-gpu`` on a CUDA machine. So this wrapper uses the parts that need no install:

* the YOLO text detector, through the usual ``YOLO(...).predict``;
* Ultralytics' rotated crop (``save_one_box`` with the four corners): every word warped upright
  at its own angle;
* :class:`LineRecognizer` below, a small ONNX Runtime reader that does what
  ``TextRecognizer.__call__`` does (same input size, normalisation, batching and CTC
  decoding) on a session this file creates itself. On the crops of the sample it returns the
  same text and confidence as ``TextRecognizer`` for every word.

``OCR.read_words`` is left out on purpose: it reads the widest words twice (the page as it is
and turned 180 degrees) to find out which way up a scanned page is. Text in a street or yard
video is upright, and the recognizer is the slow part on a CPU, so every word is read once.
"""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

import cv2
import numpy as np
import supervision as sv
from supervision.config import ORIENTED_BOX_COORDINATES

from core.config import ModelConfig, StrictModel
from core.device import select_device
from core.paths import resolve_weights

TEXT = "text"
TEXT_CONFIDENCE = "text_confidence"
CORNERS = ORIENTED_BOX_COORDINATES

RECOGNIZER_HEIGHT = 48     # PP-OCR recognizers read lines 48 px high
RECOGNIZER_MIN_WIDTH = 320  # ... right-padded to at least 320 px, as PaddleOCR does
RECOGNIZER_MAX_WIDTH = 3200


class RecognizerConfig(StrictModel):
    """The text-line recognizer (``recognizer:`` section of ``config.yaml``)."""

    weights: str = "PP-OCRv6_medium_rec.onnx"
    """ONNX recognizer; a bare file name is looked up in (and downloaded to) ``weights/``."""
    device: str = "auto"
    """``auto`` = the GPU only when the installed ONNX Runtime has CUDA support (the plain
    ``onnxruntime`` package does not) and the detector runs on CUDA; otherwise ``cpu``."""
    batch: int = 8
    """Words read per ONNX Runtime call (width-sorted, as Ultralytics does)."""


class TextModel(Protocol):
    """What the pipeline needs from a text spotter."""

    device: str
    recognizer_device: str

    def detect(self, frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Rotated word boxes of a BGR frame: corners ``(N, 4, 2)`` and confidences ``(N,)``."""

    def read_boxes(self, frame: np.ndarray, corners: np.ndarray) -> list[tuple[str, float]]:
        """The text and recognizer confidence of each box (``("", 0.0)``: nothing read)."""


def onnx_cuda_available() -> bool:
    """True when the importable ONNX Runtime build can run on an NVIDIA GPU."""
    try:
        import onnxruntime
    except ImportError:
        return False
    return "CUDAExecutionProvider" in onnxruntime.get_available_providers()


def recognizer_device(requested: str, detector_device: str) -> str:
    """Where the recognizer runs: never somewhere that would need a package installed.

    >>> recognizer_device("auto", "cuda:0")   # with the CPU build of onnxruntime
    'cpu'
    """
    wanted = detector_device if requested == "auto" else requested
    if wanted.startswith("cuda") and onnx_cuda_available():
        return wanted if ":" in wanted else "cuda:0"
    return "cpu"


def download_recognizer(weights: str) -> Path:
    """Path of the recognizer, downloaded from the Ultralytics assets release into
    ``weights/`` when it is a bare file name that is not there yet."""
    path = resolve_weights(weights)
    if not path.exists():
        from ultralytics.utils.downloads import attempt_download_asset

        # Given a full path, attempt_download_asset downloads to that path (not the current
        # directory, which is what a bare name would do).
        attempt_download_asset(path)
    if not path.is_file():
        raise FileNotFoundError(f"Recognizer {weights!r} not found and could not be downloaded "
                                f"to {path}.")
    return path


class LineRecognizer:
    """A PP-OCR text-line recognizer on ONNX Runtime: BGR word crops in, ``(text, confidence)``
    out. Mirrors ``ultralytics.solutions.ocr.TextRecognizer.__call__`` (ultralytics 8.4)."""

    def __init__(self, path: str | Path, device: str = "cpu") -> None:
        import onnxruntime

        options = onnxruntime.SessionOptions()
        providers: list = ["CPUExecutionProvider"]
        if device.startswith("cuda"):
            index = int(device.partition(":")[2] or 0)
            providers.insert(0, ("CUDAExecutionProvider",
                                 {"device_id": index, "cudnn_conv_algo_search": "HEURISTIC"}))
        self.session = onnxruntime.InferenceSession(str(path), options, providers=providers)
        self.device = device if self.session.get_providers()[0] == "CUDAExecutionProvider" \
            else "cpu"
        self.input_name = self.session.get_inputs()[0].name
        metadata = self.session.get_modelmeta().custom_metadata_map
        if "character" not in metadata:
            raise ValueError(f"{path} has no 'character' metadata: not a PP-OCR recognizer "
                             "exported by Ultralytics.")
        # CTC alphabet: blank, the model's characters, then space.
        self.characters = ["", *metadata["character"].split("\n"), " "]

    @staticmethod
    def prepare(crop: np.ndarray) -> np.ndarray:
        """One crop as a ``(3, 48, W)`` float array in [-1, 1]; tall crops are read sideways."""
        if crop.shape[0] >= 1.5 * crop.shape[1]:
            crop = cv2.rotate(crop, cv2.ROTATE_90_COUNTERCLOCKWISE)
        width = min(RECOGNIZER_MAX_WIDTH,
                    max(1, round(RECOGNIZER_HEIGHT * crop.shape[1] / crop.shape[0])))
        line = cv2.resize(crop, (width, RECOGNIZER_HEIGHT)).transpose(2, 0, 1)
        return line.astype(np.float32) / 127.5 - 1

    def decode(self, probabilities: np.ndarray) -> tuple[str, float]:
        """Greedy CTC decoding of one ``(T, classes)`` probability array."""
        ids = probabilities.argmax(-1)
        scores = probabilities.max(-1)
        keep = (ids != 0) & np.r_[True, ids[1:] != ids[:-1]]  # drop blanks and repeats
        text = "".join(self.characters[i] for i in ids[keep])
        return text, float(scores[keep].mean()) if keep.any() else 0.0

    def __call__(self, crops: list[np.ndarray], batch: int = 8) -> list[tuple[str, float]]:
        lines = [self.prepare(crop) for crop in crops]
        order = sorted(range(len(lines)), key=lambda i: lines[i].shape[2])
        reads: list[tuple[str, float]] = [("", 0.0)] * len(lines)
        for start in range(0, len(order), batch):
            indices = order[start:start + batch]
            width = max(RECOGNIZER_MIN_WIDTH, lines[indices[-1]].shape[2])
            x = np.zeros((len(indices), 3, RECOGNIZER_HEIGHT, width), np.float32)
            for j, i in enumerate(indices):
                x[j, :, :, :lines[i].shape[2]] = lines[i]
            probabilities = self.session.run(None, {self.input_name: x})[0]
            for j, i in enumerate(indices):
                reads[i] = self.decode(probabilities[j])
        return reads


class TextSpotter:
    """YOLO text detector + PP-OCR recognizer. Weights download into ``weights/`` on first use.

    Uses ``model.weights``, ``model.imgsz``, ``model.confidence``, ``model.iou`` and
    ``model.device`` of the config (the detector) and the ``recognizer`` section.
    """

    def __init__(self, config: ModelConfig, recognizer: RecognizerConfig | None = None) -> None:
        from ultralytics import YOLO  # imported lazily: heavy, and unused by the unit tests

        recognizer = recognizer or RecognizerConfig()
        self.config = config
        self.batch = recognizer.batch
        self.device = select_device(config.device)
        self._model = YOLO(str(resolve_weights(config.weights)))
        if self._model.task != "obb":
            raise ValueError(f"{config.weights!r} is a {self._model.task!r} checkpoint; text "
                             "reading needs an oriented-box text detector such as "
                             "yolo26n-text.pt.")
        requested = select_device(recognizer.device) if recognizer.device != "auto" else "auto"
        self.recognizer = LineRecognizer(download_recognizer(recognizer.weights),
                                         recognizer_device(requested, self.device))
        self.recognizer_device = self.recognizer.device

    def read_boxes(self, frame: np.ndarray, corners: np.ndarray) -> list[tuple[str, float]]:
        """Read the word in each rotated box: ``(text, confidence)``, ``("", 0.0)`` for a box
        that crops to nothing."""
        crops = [upright_crop(frame, box) for box in corners]
        keep = [i for i, crop in enumerate(crops) if crop.size]
        reads: list[tuple[str, float]] = [("", 0.0)] * len(crops)
        if keep:
            for i, read in zip(keep, self.recognizer([crops[i] for i in keep], batch=self.batch),
                               strict=True):
                reads[i] = read
        return reads

    def detect(self, frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Corners ``(N, 4, 2)`` and detector confidences ``(N,)`` of every word box."""
        # Ultralytics' OCR never upscales: a small frame runs at its own size (multiple of 32).
        imgsz = min(self.config.imgsz, -(-max(frame.shape[:2]) // 32) * 32)
        result = self._model.predict(frame, imgsz=imgsz, conf=self.config.confidence,
                                     iou=self.config.iou, device=self.device, verbose=False)[0]
        if result.obb is None or len(result.obb) == 0:
            return np.zeros((0, 4, 2), np.float32), np.zeros(0, np.float32)
        return (result.obb.xyxyxyxy.cpu().numpy().astype(np.float32),
                result.obb.conf.cpu().numpy().astype(np.float32))

    def read(self, frame: np.ndarray) -> sv.Detections:
        """Detect and read every word of a frame (the pipeline calls the two steps itself,
        so that it can skip words it already knows)."""
        corners, scores = self.detect(frame)
        return to_detections(corners, scores, self.read_boxes(frame, corners))


def upright_crop(frame: np.ndarray, corners: np.ndarray) -> np.ndarray:
    """The word inside a rotated box, warped upright at its own size (Ultralytics'
    ``save_one_box`` for OBB corners: the top edge is the one that spans furthest right)."""
    from ultralytics.utils.plotting import save_one_box

    return save_one_box(corners, frame, gain=1.0, pad=0, BGR=True, save=False)


def to_detections(corners: np.ndarray, detector_scores: np.ndarray,
                  reads: list[tuple[str, float]]) -> sv.Detections:
    """Word boxes and their reads as ``supervision.Detections``; empty reads are dropped."""
    keep = [i for i, (text, _) in enumerate(reads) if text.strip()]
    if not keep:
        return sv.Detections.empty()
    corners = np.asarray(corners, dtype=np.float32).reshape(-1, 4, 2)[keep]
    return sv.Detections(
        xyxy=np.hstack([corners.min(axis=1), corners.max(axis=1)]),
        confidence=np.asarray(detector_scores, dtype=np.float32)[keep],
        class_id=np.zeros(len(keep), dtype=int),
        data={
            TEXT: np.array([reads[i][0] for i in keep], dtype=object),
            TEXT_CONFIDENCE: np.array([reads[i][1] for i in keep], dtype=np.float32),
            CORNERS: corners,
        },
    )
