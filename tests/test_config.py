"""YAML loading, path resolution, overrides and geometry conversion."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from core.cli import base_parser, format_table, overrides_from_args
from core.config import (
    NULL,
    LineConfig,
    PolygonConfig,
    ProjectConfig,
    load_config,
    scale_points,
    set_nested,
)


class DemoConfig(ProjectConfig):
    line: LineConfig


YAML = """
source: videos/in.mp4
output_dir: ../out
model:
  confidence: 0.25
  classes: [car, bus]
line:
  start: [0.1, 0.5]
  end: [0.9, 0.5]
"""


@pytest.fixture
def config_file(tmp_path: Path) -> Path:
    folder = tmp_path / "project"
    folder.mkdir()
    path = folder / "config.yaml"
    path.write_text(YAML, encoding="utf-8")
    return path


def test_relative_paths_resolve_against_the_config_file(config_file: Path):
    config = load_config(config_file, DemoConfig)
    assert config.source == (config_file.parent / "videos" / "in.mp4").resolve()
    assert config.output_dir == (config_file.parent.parent / "out").resolve()
    assert config.model.weights == "yolo26n-seg.pt"  # default kept
    assert config.model.classes == ["car", "bus"]


def test_overrides_win_and_none_values_are_ignored(config_file: Path, tmp_path: Path):
    other_video = tmp_path / "other.mp4"
    config = load_config(
        config_file,
        DemoConfig,
        {
            "source": str(other_video),
            "model.confidence": 0.6,
            "model.weights": None,  # unset flag: keep the YAML/default value
            "line.start": [0.2, 0.2],
            "tracker.lost_track_buffer": 90,
        },
    )
    assert config.source == other_video.resolve()
    assert config.model.confidence == 0.6
    assert config.model.weights == "yolo26n-seg.pt"
    assert config.line.start == (0.2, 0.2)
    assert config.tracker.lost_track_buffer == 90


def test_unknown_keys_are_errors(config_file: Path):
    with pytest.raises(ValidationError, match="confidense"):
        load_config(config_file, DemoConfig, {"model.confidense": 0.5})


def test_set_nested_creates_intermediate_dicts():
    data: dict = {"a": 1}
    set_nested(data, "b.c.d", 5)
    assert data == {"a": 1, "b": {"c": {"d": 5}}}


def test_line_converts_relative_and_pixel_coordinates():
    relative = LineConfig(start=(0.0, 0.5), end=(1.0, 0.5))
    assert relative.to_pixels(1280, 720) == ((0, 360), (1279, 360))

    pixel = LineConfig(start=(10, 20), end=(300, 400), units="pixel")
    assert pixel.to_pixels(1280, 720) == ((10, 20), (300, 400))


def test_relative_coordinates_must_be_fractions():
    with pytest.raises(ValidationError, match="within"):
        LineConfig(start=(0, 0), end=(640, 360))
    with pytest.raises(ValidationError, match="differ"):
        LineConfig(start=(0.5, 0.5), end=(0.5, 0.5))


def test_polygon_converts_to_an_int_array():
    polygon = PolygonConfig(name="door", points=[(0, 0), (1, 0), (1, 1)])
    pixels = polygon.to_pixels(101, 51)
    assert pixels.dtype == np.int32
    assert pixels.tolist() == [[0, 0], [100, 0], [100, 50]]
    with pytest.raises(ValidationError):
        PolygonConfig(name="too-small", points=[(0, 0), (1, 1)])


def parse(*argv: str) -> argparse.Namespace:
    return base_parser("demo", "config.yaml").parse_args(list(argv))


def test_cli_flags_become_dotted_overrides(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.chdir(tmp_path)
    overrides = overrides_from_args(
        parse("--source", "clip.mp4", "--conf", "0.4", "--model", "yolo26s-seg.pt",
              "--max-frames", "50", "--set", "tracker.lost_track_buffer=60",
              "--set", "line.start=[0.1, 0.2]")
    )
    assert overrides["source"] == str((tmp_path / "clip.mp4").resolve())
    assert overrides["model.confidence"] == 0.4
    assert overrides["model.weights"] == "yolo26s-seg.pt"
    assert overrides["max_frames"] == 50
    assert overrides["tracker.lost_track_buffer"] == 60
    assert overrides["line.start"] == [0.1, 0.2]
    assert overrides["model.device"] is None


def test_set_null_clears_a_key_while_unset_flags_leave_it_alone(tmp_path: Path):
    """``--set max_frames=null`` must reach the config; a flag that was not given must not."""
    path = tmp_path / "config.yaml"
    path.write_text(YAML + "max_frames: 25\n", encoding="utf-8")

    untouched = load_config(path, DemoConfig, overrides_from_args(parse()))
    assert untouched.max_frames == 25

    overrides = overrides_from_args(parse("--set", "max_frames=null"))
    assert overrides["max_frames"] is NULL
    assert load_config(path, DemoConfig, overrides).max_frames is None


def test_project_flag_not_given_keeps_a_set_of_the_same_key():
    """A project maps its own flags with ``overrides[key] = args.flag``; when the flag is
    absent (None) that must not wipe ``--set key=value``, and a flag that is given wins."""
    overrides = overrides_from_args(parse("--set", "tracker.lost_track_buffer=60"))
    overrides["tracker.lost_track_buffer"] = None
    assert overrides["tracker.lost_track_buffer"] == 60
    overrides["tracker.lost_track_buffer"] = 90
    assert overrides["tracker.lost_track_buffer"] == 90


def test_weights_paths_resolve_like_other_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """A weights path with a folder is relative to the YAML file (or, from --weights, to the
    current directory); a bare name stays a name for the weights folder."""
    path = tmp_path / "project" / "config.yaml"
    path.parent.mkdir()
    path.write_text(YAML.replace("model:\n", "model:\n  weights: models/best.pt\n"),
                    encoding="utf-8")
    config = load_config(path, DemoConfig)
    assert Path(config.model.weights) == (tmp_path / "project" / "models" / "best.pt").resolve()

    monkeypatch.chdir(tmp_path)
    from_flag = load_config(path, DemoConfig, overrides_from_args(parse("--weights", "runs/x.pt")))
    assert Path(from_flag.model.weights) == (tmp_path / "runs" / "x.pt").resolve()
    named = load_config(path, DemoConfig, overrides_from_args(parse("--weights", "yolo26s-seg.pt")))
    assert named.model.weights == "yolo26s-seg.pt"


def test_cli_rejects_malformed_set():
    with pytest.raises(SystemExit):
        overrides_from_args(parse("--set", "novalue"))


def test_format_table_aligns_columns():
    text = format_table([{"class": "car", "in": 12, "out": 3}, {"class": "bus", "in": 1, "out": 0}])
    assert text.splitlines() == [
        "class  in  out",
        "-----  --  ---",
        "car    12    3",
        "bus     1    0",
    ]


def test_polygon_pixels_are_rounded_unless_exact_is_asked_for():
    polygon = PolygonConfig(name="zone", points=[(0.1, 0.1), (0.9, 0.1), (0.5, 0.9)])
    rounded = polygon.to_pixels(1280, 720)
    exact = polygon.to_pixels(1280, 720, exact=True)
    assert rounded.dtype == np.int32 and exact.dtype == np.float64
    assert exact[0] == pytest.approx((127.9, 71.9))
    assert rounded[0].tolist() == [128, 72]
    assert scale_points([(10.5, 20.25)], "pixel", 1280, 720).tolist() == [[10.5, 20.25]]
