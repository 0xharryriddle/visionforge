"""Ultralytics YOLOE open-vocabulary segmentation backend (``model.backend: yoloe-seg``).

Finds objects by name instead of from a fixed class list. It was written inside
``projects/fruit-counting`` and moved here when more projects needed it.

The class prompts are ``model.classes`` (for example ``[apple]`` or ``[orange, lemon]``). Two
kinds of Ultralytics YOLOE checkpoints are supported:

* **prompt-free** (``yoloe-26n-seg-pf.pt`` ... file names ending in ``-pf.pt``, the default):
  the checkpoint carries a built-in vocabulary of 4,585 names (the RAM++ tag list: apple,
  orange, lemon, pear, tomato ...) whose text embeddings are already fused into its
  classifier. The backend keeps only the classifier rows of the prompted names, so the model
  chooses among *your* classes only - the same effect as text prompting, with no text
  encoder. Needs nothing beyond ``ultralytics``.
* **text-prompt** (``yoloe-26n-seg.pt`` ...): any phrase works ("green apple", "ripe tomato"),
  but turning words into embeddings needs Ultralytics' fork of OpenAI CLIP (a pip package
  installed from GitHub) and a 254 MB MobileCLIP2 text encoder. Opt-in; see
  ``projects/fruit-counting/README.md``.

``model.options.synonyms`` maps a prompt to extra names that are reported as that prompt
(``{lemon: [apple, orange]}``). The prompt-free vocabulary is fine-grained but its names are
noisy: it finds the fruit reliably yet often gives it a look-alike's name (on the sample video
most lemons score highest as "apple"), so a fruit is better described by a small group of
names.
"""

from __future__ import annotations

import contextlib
import difflib
import importlib.util
import re
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import supervision as sv

from core.config import ModelConfig
from core.device import select_device
from core.models.base import Segmenter
from core.models.postprocess import drop_duplicates
from core.models.registry import register_backend
from core.paths import resolve_weights, weights_dir

CLIP_PACKAGE = "git+https://github.com/ultralytics/CLIP.git"
KNOWN_OPTIONS = frozenset({"synonyms"})


def parse_prompts(prompts: str | Iterable[str]) -> list[str]:
    """Normalise class prompts: split on commas, trim, collapse spaces, drop duplicates.

    Accepts the comma-separated text typed in the app (``"apple, orange"``) or a list from
    the config. Duplicates are detected case-insensitively; the first spelling is kept.
    Prompts are drawn on the video with OpenCV fonts, so they must be ASCII.
    """
    pieces = prompts.split(",") if isinstance(prompts, str) else list(prompts)
    result: list[str] = []
    seen: set[str] = set()
    for piece in pieces:
        prompt = re.sub(r"\s+", " ", str(piece)).strip()
        if not prompt:
            continue
        if not prompt.isascii():
            raise ValueError(f"Class prompt {prompt!r} is not ASCII (labels are drawn with "
                             "OpenCV fonts, which only cover ASCII).")
        if prompt.lower() not in seen:
            seen.add(prompt.lower())
            result.append(prompt)
    if not result:
        raise ValueError("Give at least one class prompt, e.g. 'apple' or 'orange, lemon'.")
    return result


def parse_synonyms(text: str) -> dict[str, list[str]]:
    """Parse ``"lemon: apple, orange; pear: quince"`` (the app's text box) into a mapping."""
    synonyms: dict[str, list[str]] = {}
    for group in text.split(";"):
        if not group.strip():
            continue
        prompt, separator, names = group.partition(":")
        if not separator or not prompt.strip():
            raise ValueError(f"Synonyms must look like 'lemon: apple, orange', got {group!r}")
        synonyms[parse_prompts(prompt)[0]] = parse_prompts(names) if names.strip() else []
    return synonyms


def expand_prompts(
    prompts: list[str], synonyms: Mapping[str, Iterable[str]] | None = None
) -> tuple[list[str], list[int]]:
    """Return the names to give the model and, for each, the index of its prompt.

    Synonyms of a prompt that is not among ``prompts`` are ignored, so one config can carry
    synonyms for several classes while the command line picks which to count.

    >>> expand_prompts(["apple", "lemon"], {"apple": ["persimmon"]})
    (['apple', 'lemon', 'persimmon'], [0, 1, 0])
    """
    index = {prompt.lower(): i for i, prompt in enumerate(prompts)}
    names, groups = list(prompts), list(range(len(prompts)))
    seen = set(index)
    for prompt, extra in (synonyms or {}).items():
        if str(prompt).lower() not in index:
            continue  # synonyms of a class that is not asked for this time
        extra = [extra] if isinstance(extra, str) else list(extra or [])
        if not extra:
            continue
        for name in parse_prompts(extra):
            if name.lower() in seen:
                continue  # already a prompt or a synonym of an earlier prompt
            seen.add(name.lower())
            names.append(name)
            groups.append(index[str(prompt).lower()])
    return names, groups


def is_prompt_free(weights: str | Path) -> bool:
    """Prompt-free YOLOE checkpoints are named ``*-pf.pt`` (``yoloe-26n-seg-pf.pt``)."""
    return Path(str(weights)).stem.lower().endswith("-pf")


def match_vocabulary(names: list[str], vocabulary: Mapping[int, str]) -> list[int]:
    """Map each name to its id in a fixed vocabulary (case-insensitive exact match).

    Raises ``ValueError`` naming every name the vocabulary does not contain, with the
    closest names it does contain (``"apples"`` -> ``"apple"``).
    """
    by_name: dict[str, int] = {}
    for class_id, name in vocabulary.items():
        by_name.setdefault(name.lower(), int(class_id))
    ids, problems = [], []
    for name in names:
        class_id = by_name.get(name.lower())
        if class_id is None:
            close = difflib.get_close_matches(name.lower(), list(by_name), n=4, cutoff=0.75)
            hint = f" (closest: {', '.join(close)})" if close else ""
            problems.append(f"{name!r}{hint}")
        else:
            ids.append(class_id)
    if problems:
        raise ValueError(
            "Not in the prompt-free model's vocabulary: " + "; ".join(problems) + ". Use a "
            "vocabulary name, or a text-prompt checkpoint (yoloe-26n-seg.pt) for free text."
        )
    return ids


def remap_class_ids(class_ids: np.ndarray, groups: list[int]) -> np.ndarray:
    """Translate model class ids (positions in the expanded name list) to prompt indices."""
    lookup = np.asarray(groups, dtype=int)
    return lookup[np.asarray(class_ids, dtype=int)]


def keep_rows(layer: Any, rows: list[int]) -> Any:
    """A copy of a classifier layer (``nn.Linear`` or 1x1 ``nn.Conv2d``) with only ``rows``
    as outputs - for a fused YOLOE vocabulary, only the classes at those indices."""
    from torch import nn

    if isinstance(layer, nn.Linear):
        new = nn.Linear(layer.in_features, len(rows))
    elif isinstance(layer, nn.Conv2d) and layer.kernel_size == (1, 1):
        new = nn.Conv2d(layer.in_channels, len(rows), 1)
    else:
        raise TypeError(f"Cannot slice a {type(layer).__name__} classifier")
    new = new.to(device=layer.weight.device, dtype=layer.weight.dtype)
    new.weight.data = layer.weight.data[rows].clone()
    new.bias.data = layer.bias.data[rows].clone()
    return new.requires_grad_(False)


def restrict_vocabulary(model: Any, ids: list[int], names: list[str]) -> None:
    """Shrink a prompt-free YOLOE model's built-in vocabulary to ``ids`` (in that order).

    The vocabulary lives in the ``vocab`` layer of every ``LRPCHead`` of the detection head;
    keeping only some of its rows makes the model choose among those classes alone - an apple
    whose best match among 4,585 names is "persimmon" is still found as an apple. ``model``
    is the ``torch`` module (``YOLOE(...).model``).
    """
    head = model.model[-1]
    heads = [lrpc for attr in ("lrpc", "one2one_lrpc") for lrpc in getattr(head, attr, [])]
    if not heads:
        raise ValueError("Not a prompt-free YOLOE model (no LRPC vocabulary head).")
    for lrpc in heads:
        lrpc.vocab = keep_rows(lrpc.vocab, ids)
    head.nc = len(ids)
    head.no = head.nc + head.reg_max * 4
    model.names = dict(enumerate(names))


def check_text_encoder_available() -> None:
    """Fail with instructions instead of letting Ultralytics pip-install CLIP on its own.

    ``ultralytics.nn.text_model`` runs ``check_requirements(CLIP_PACKAGE)`` at import time
    when ``clip`` is missing, which (with Ultralytics' default ``YOLO_AUTOINSTALL=True``)
    silently pip-installs a package from GitHub into the environment.
    """
    if importlib.util.find_spec("clip") is None:
        raise RuntimeError(
            "Text prompts need Ultralytics' CLIP tokenizer package, which is not installed. "
            f"Install it with:  pip install {CLIP_PACKAGE}  (it pulls ftfy and regex), or use "
            "a prompt-free checkpoint such as yoloe-26n-seg-pf.pt (the default)."
        )


@register_backend("yoloe-seg")
class YoloeSegmenter(Segmenter):
    """Ultralytics YOLOE (``yoloe-*-seg[-pf].pt``) restricted to the prompted classes.

    Class ids returned by :meth:`predict` are prompt indices: ``0`` is the first entry of
    ``model.classes``, ``1`` the second, and so on. ``data["tag"]`` keeps the name that
    actually matched (a prompt or one of its synonyms).
    """

    def __init__(self, config: ModelConfig) -> None:
        unknown = sorted(set(config.options) - KNOWN_OPTIONS)
        if unknown:
            raise ValueError(f"Unknown model.options for yoloe-seg: {unknown}; "
                             f"known: {sorted(KNOWN_OPTIONS)}")
        prompts = parse_prompts(config.classes)
        self._names, self._groups = expand_prompts(prompts, config.options.get("synonyms"))
        self.prompt_free = is_prompt_free(config.weights)
        if not self.prompt_free:
            check_text_encoder_available()  # before importing anything that may auto-install

        from ultralytics import YOLOE  # imported lazily: heavy, and unused by the unit tests

        self.config = config
        self.device = select_device(config.device)
        self._model = YOLOE(str(resolve_weights(config.weights)))
        if self._model.task != "segment":
            raise ValueError(f"{config.weights!r} is not a YOLOE segmentation checkpoint "
                             "(expected a name like yoloe-26n-seg-pf.pt).")
        if self.prompt_free:
            ids = match_vocabulary(self._names, dict(self._model.names))
            restrict_vocabulary(self._model.model, ids, self._names)
        else:
            # The text encoder (mobileclip2_b.ts / mobileclip_blt.ts) is fetched into the
            # current directory on first use; run from weights/ so it lands there instead.
            with contextlib.chdir(weights_dir()):
                self._model.set_classes(self._names)
        self._class_names = dict(enumerate(prompts))

    @property
    def class_names(self) -> dict[int, str]:
        return self._class_names

    def predict(self, frame: np.ndarray) -> sv.Detections:
        result = self._model.predict(
            frame,
            conf=self.config.confidence,
            iou=self.config.iou,
            imgsz=self.config.imgsz,
            agnostic_nms=True,  # one object gets one label, even across synonyms
            device=self.device,
            verbose=False,
        )[0]
        detections = sv.Detections.from_ultralytics(result)
        if len(detections) == 0:
            return detections
        detections.data["tag"] = np.array([self._names[int(i)] for i in detections.class_id])
        detections.class_id = remap_class_ids(detections.class_id, self._groups)
        detections.data["class_name"] = np.array(
            [self._class_names[int(i)] for i in detections.class_id]
        )
        if self.config.duplicate_iou is not None:
            detections = drop_duplicates(detections, self.config.duplicate_iou)
        return detections
