"""Project discovery and the all-in-one app. Nothing here loads a neural network."""

from __future__ import annotations

import sys

import gradio as gr
import pytest
from conftest import REPO_ROOT

from core.projects import list_projects, load_project_module, project_title


def test_projects_are_discovered_by_their_run_script():
    names = list_projects()
    assert "vehicle-counting" in names and "zone-dwell-time" in names
    assert names == sorted(names)
    assert "README.md" not in names, "only folders with a run.py count"
    assert project_title("vehicle-counting") == "Vehicle counting"
    assert project_title("no-such-project") == "No such project"


def test_two_projects_load_side_by_side_without_sharing_modules():
    """Every project has its own pipeline.py; loading one must not shadow the other."""
    vehicles = load_project_module("vehicle-counting", "pipeline")
    zones = load_project_module("zone-dwell-time", "pipeline")

    assert hasattr(vehicles, "VehicleCountingPipeline")
    assert not hasattr(zones, "VehicleCountingPipeline")
    assert load_project_module("vehicle-counting", "pipeline") is vehicles, "loaded once"
    assert "pipeline" not in sys.modules, "generic names are not left behind"
    with pytest.raises(FileNotFoundError, match="has no nothing.py"):
        load_project_module("vehicle-counting", "nothing")


def test_all_in_one_app_builds_a_tab_per_project_and_survives_a_broken_one():
    sys.path.insert(0, str(REPO_ROOT))
    try:
        from app import build_hub
    finally:
        sys.path.remove(str(REPO_ROOT))

    hub = build_hub(["vehicle-counting", "zone-dwell-time", "no-such-project"])
    tabs = [block for block in hub.blocks.values() if isinstance(block, gr.Tab)]
    assert [tab.label for tab in tabs] == ["Vehicle counting", "Zone dwell time",
                                           "No such project", "Draw lines and zones"]
    buttons = {block.value for block in hub.blocks.values() if isinstance(block, gr.Button)}
    assert {"Count vehicles", "Measure dwell time"} <= buttons, "both apps were rendered"
    assert "Use these points" in buttons, "the drawing tool is the last tab"
