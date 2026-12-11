"""Find the projects in ``projects/`` and load their modules by path.

Project folders are scripts, not packages: their names contain hyphens and every project has
its own ``pipeline.py``, ``logic.py`` and ``app.py``. Loading two projects in one process (the
all-in-one app, the test suite) therefore needs a little care so that one project's
``pipeline`` is not mistaken for another's.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

from core.paths import REPO_ROOT

PROJECTS_DIR = REPO_ROOT / "projects"


def list_projects() -> list[str]:
    """Names of the runnable projects (folders in ``projects/`` that have a ``run.py``)."""
    if not PROJECTS_DIR.is_dir():
        return []
    return sorted(folder.name for folder in PROJECTS_DIR.iterdir()
                  if (folder / "run.py").is_file())


def project_title(project: str) -> str:
    """The first heading of the project's README, or its folder name in words."""
    readme = PROJECTS_DIR / project / "README.md"
    if readme.is_file():
        for line in readme.read_text(encoding="utf-8").splitlines():
            if line.startswith("# "):
                return line[2:].strip()
    return project.replace("-", " ").capitalize()


def load_project_module(project: str, module: str = "pipeline") -> ModuleType:
    """Import ``projects/<project>/<module>.py`` under a unique name and return it.

    While the module executes, its folder is on ``sys.path`` so that its sibling imports
    (``from pipeline import ...``) work. Afterwards the siblings are removed from
    ``sys.modules`` again: they were imported under generic names, and the next project's
    ``pipeline`` must not find them. Objects already imported keep working.
    """
    folder = PROJECTS_DIR / project
    path = folder / f"{module}.py"
    if not path.is_file():
        raise FileNotFoundError(f"Project {project!r} has no {module}.py ({path})")
    name = f"visionforge_project_{project.replace('-', '_')}__{module}"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {path}")
    loaded = importlib.util.module_from_spec(spec)
    sys.modules[name] = loaded
    sys.path.insert(0, str(folder))
    before = set(sys.modules)
    try:
        spec.loader.exec_module(loaded)
    except BaseException:
        del sys.modules[name]
        raise
    finally:
        sys.path.remove(str(folder))
        for added in set(sys.modules) - before:
            origin = getattr(sys.modules[added], "__file__", None)
            if origin and Path(origin).parent == folder:
                del sys.modules[added]
    return loaded
