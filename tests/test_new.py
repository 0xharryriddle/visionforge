"""core.new: the files of a new project. The generated project itself is exercised by
``test_generated_project_passes_its_own_tests`` in a scratch copy of the repo layout."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from core import geometry, new
from core.config import PolygonConfig

REPO_ROOT = Path(__file__).resolve().parent.parent


@pytest.mark.parametrize("name", ["parcel-counter", "a", "dock2", "shelf-gap-watch"])
def test_good_names(name):
    assert new.check_name(name) == name


@pytest.mark.parametrize("name", ["", "Parcel", "parcel_counter", "2fast", "-x", "x-", "a--b",
                                  "with space", "../escape", "core", "tests", "x" * 41])
def test_bad_names(name):
    with pytest.raises(ValueError):
        new.check_name(name)


def test_names_in_code_and_words():
    assert new.class_prefix("parcel-counter") == "ParcelCounter"
    assert new.class_prefix("dock2") == "Dock2"
    assert new.default_title("parcel-counter") == "Parcel counter"


def test_project_files_are_complete_and_filled_in():
    files = new.project_files("parcel-counter", "Parcel counter")
    assert set(files) == {
        "projects/parcel-counter/config.yaml", "projects/parcel-counter/logic.py",
        "projects/parcel-counter/pipeline.py", "projects/parcel-counter/run.py",
        "projects/parcel-counter/app.py", "projects/parcel-counter/README.md",
        "tests/test_parcel_counter.py",
    }
    for path, content in files.items():
        assert "__NAME__" not in content and "__CLASS__" not in content, path
        assert "__TITLE__" not in content and "__title__" not in content, path
        assert "__MODULE__" not in content, path
        assert "\r" not in content and content.endswith("\n"), path
        if path.endswith(".py"):
            compile(content, path, "exec")
    assert "class ParcelCounterPipeline:" in files["projects/parcel-counter/pipeline.py"]
    assert "python projects/parcel-counter/run.py" in files["projects/parcel-counter/README.md"]
    assert files["projects/parcel-counter/README.md"].startswith("# Parcel counter\n")


def test_generated_config_is_valid_and_its_zone_can_be_redrawn():
    files = new.project_files("parcel-counter")
    config = yaml.safe_load(files["projects/parcel-counter/config.yaml"])
    assert config["output_dir"] == "../../outputs/parcel-counter"
    assert (REPO_ROOT / "projects" / "x" / config["source"]).resolve().is_file()
    PolygonConfig(**config["zone"])
    shapes = geometry.find_shapes(config)
    assert [shape.kind for shape in shapes] == ["polygon"]


@pytest.mark.parametrize("title", ['say "hi"', "two\nlines", "back\\slash", "   "])
def test_titles_that_would_break_the_generated_code_are_refused(title):
    with pytest.raises(ValueError):
        new.project_files("parcel-counter", title)


def test_create_project_writes_lf_files_and_never_overwrites(tmp_path):
    written = new.create_project("parcel-counter", root=tmp_path)
    assert len(written) == 7 and all(path.is_file() for path in written)
    assert (tmp_path / "assets" / "parcel-counter").is_dir()
    assert all(b"\r" not in path.read_bytes() for path in written)

    with pytest.raises(FileExistsError):
        new.create_project("parcel-counter", root=tmp_path)

    # A test file left over from something else blocks the project before anything is written.
    (tmp_path / "tests" / "test_dock.py").write_text("keep me", encoding="utf-8")
    with pytest.raises(FileExistsError):
        new.create_project("dock", root=tmp_path)
    assert not (tmp_path / "projects" / "dock").exists()
    assert (tmp_path / "tests" / "test_dock.py").read_text(encoding="utf-8") == "keep me"


def test_command_line(capsys):
    new.main(["parcel-counter", "--dry-run"])
    out = capsys.readouterr().out
    assert out.count("would write") == 7 and "projects/parcel-counter/run.py" in out
    assert not (REPO_ROOT / "projects" / "parcel-counter").exists()
    for bad in (["Bad_Name"], ["vehicle-counting"]):
        with pytest.raises(SystemExit) as stop:
            new.main(bad)
        assert stop.value.code == 2


def test_generated_project_passes_its_own_tests(tmp_path):
    """Generate a project into a scratch repo layout and run its tests and its linter there."""
    new.create_project("parcel-counter", "Parcel counter", root=tmp_path)
    # The generated test needs the repo's conftest and a ``projects`` folder to load from.
    (tmp_path / "tests" / "conftest.py").write_text(
        (REPO_ROOT / "tests" / "conftest.py").read_text(encoding="utf-8")
        .replace("from core.projects import load_project_module as _load_project_module",
                 "from core import projects as _projects\n"
                 "from core.projects import load_project_module as _load_project_module\n"
                 f"_projects.PROJECTS_DIR = Path(r'{tmp_path / 'projects'}')"),
        encoding="utf-8")
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
         str(tmp_path / "tests" / "test_parcel_counter.py")],
        cwd=tmp_path, capture_output=True, text=True, timeout=300,
        env={**__import__("os").environ, "PYTHONPATH": str(REPO_ROOT)})
    assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-2000:]
    assert "7 passed" in result.stdout

    lint = subprocess.run(
        [sys.executable, "-m", "ruff", "check", "--config", str(REPO_ROOT / "pyproject.toml"),
         str(tmp_path / "projects"), str(tmp_path / "tests" / "test_parcel_counter.py")],
        capture_output=True, text=True, timeout=120)
    assert lint.returncode == 0, lint.stdout[-2000:]
