"""Shared test helpers. No test in this suite loads a neural network."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from types import ModuleType

import numpy as np
import supervision as sv

from core.projects import load_project_module as _load_project_module

REPO_ROOT = Path(__file__).resolve().parent.parent
PROJECTS_DIR = REPO_ROOT / "projects"


def make_detections(
    objects: Mapping[int, tuple[float, float, int]],
    box_size: float = 20.0,
    confidence: float = 0.9,
) -> sv.Detections:
    """Build one frame of fake tracked detections.

    ``objects`` maps ``tracker_id -> (centre_x, centre_y, class_id)``; every object gets a
    square box of ``box_size`` pixels around its centre.
    """
    if not objects:
        return sv.Detections.empty()
    half = box_size / 2
    centres = np.array([(x, y) for x, y, _ in objects.values()], dtype=float)
    return sv.Detections(
        xyxy=np.hstack([centres - half, centres + half]).astype(np.float32),
        confidence=np.full(len(objects), confidence, dtype=np.float32),
        class_id=np.array([class_id for _, _, class_id in objects.values()], dtype=int),
        tracker_id=np.array(list(objects.keys()), dtype=int),
    )


def load_project_module(project: str, module: str = "logic") -> ModuleType:
    """Import ``projects/<project>/<module>.py`` (see ``core.projects.load_project_module``).

    Project folders are not Python packages (their names contain hyphens and they are meant
    to be run as scripts), so tests load their modules by path.
    """
    return _load_project_module(project, module)
