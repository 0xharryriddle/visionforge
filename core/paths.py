"""Well-known locations inside the repository."""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
ASSETS_DIR = REPO_ROOT / "assets"


def weights_dir() -> Path:
    """Directory where model checkpoints are cached (git-ignored, created on demand).

    Override with the ``VISIONFORGE_WEIGHTS_DIR`` environment variable.
    """
    directory = Path(os.environ.get("VISIONFORGE_WEIGHTS_DIR", REPO_ROOT / "weights"))
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def resolve_weights(weights: str) -> Path:
    """Map a checkpoint name to a path.

    An existing file or a path with a directory part is used as given. A bare file name such
    as ``yolo26n-seg.pt`` is placed in :func:`weights_dir`, where the backend downloads it on
    first use.
    """
    candidate = Path(weights).expanduser()
    if candidate.exists() or candidate.parent != Path("."):
        return candidate
    return weights_dir() / candidate.name
