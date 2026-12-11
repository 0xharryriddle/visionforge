"""core.geometry and core.draw: finding, redrawing and exporting config shapes. No model."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from core import draw, geometry
from core.cli import base_parser, overrides_from_args
from core.config import LineConfig, PolygonConfig, set_nested
from core.geometry import Shape
from core.projects import PROJECTS_DIR, list_projects

CONFIG = {
    "source": "../../assets/demo/sample.mp4",
    "output_dir": "../../outputs/demo",
    "model": {"weights": "yolo26n-seg.pt", "classes": ["car", "truck"]},
    "line": {"start": [0.1, 0.5], "end": [0.9, 0.5], "anchor": "center"},
    "zones": [
        {"name": "door", "points": [[0.0, 0.0], [0.5, 0.0], [0.5, 0.5], [0.0, 0.5]]},
        {"name": "till", "points": [[0.6, 0.6], [0.9, 0.6], [0.9, 0.9]], "units": "relative"},
    ],
    "calibration": {"points": [[10, 20], [300, 20], [310, 200], [5, 210]], "units": "pixel",
                    "width_m": 7.0, "length_m": 30.0},
    "examples": {"label": "bar", "boxes": [[0.1, 0.1, 0.2, 0.2], [0.4, 0.4, 0.5, 0.6]]},
    "depth": {"reference": {"points": [[0.5, 0.9], [0.5, 0.7]], "distances_m": [10.0, 22.0]}},
    "palette": [1, 2, 3, 4],
}


def shape(label: str, data: dict = CONFIG) -> Shape:
    return next(s for s in geometry.find_shapes(data) if s.label == label)


def test_find_shapes_lists_lines_polygons_and_boxes_with_their_paths():
    labels = [s.label for s in geometry.find_shapes(CONFIG)]
    assert labels == ["line", "zones[0] - door", "zones[1] - till", "calibration",
                      "examples.boxes[0]", "examples.boxes[1]", "depth.reference"]
    assert shape("line").kind == "line"
    assert shape("line").points == ((0.1, 0.5), (0.9, 0.5))
    assert shape("zones[1] - till").path == ("zones", 1)
    assert shape("examples.boxes[1]").points == ((0.4, 0.4), (0.5, 0.6))
    assert shape("calibration").units == "pixel"
    assert shape("line").units == "relative"  # the default when the config says nothing


def test_a_shape_with_data_tied_to_its_points_keeps_their_number():
    assert shape("calibration").fixed_count          # width_m and length_m belong to the quad
    assert shape("depth.reference").fixed_count      # one distance per point
    assert not shape("zones[0] - door").fixed_count  # a name only
    assert geometry.points_needed(shape("calibration")) == (4, 4)
    assert geometry.points_needed(shape("depth.reference")) == (2, 2)
    assert geometry.points_needed(shape("zones[0] - door")) == (3, None)
    assert geometry.points_needed(shape("line")) == (2, 2)
    with pytest.raises(ValueError, match="exactly 4"):
        geometry.replace_points(CONFIG, shape("calibration"), [(1, 1), (2, 2), (3, 1)])
    with pytest.raises(ValueError, match="at least 3"):
        geometry.replace_points(CONFIG, shape("zones[0] - door"), [(0.1, 0.1), (0.2, 0.2)])
    with pytest.raises(ValueError, match="same"):
        geometry.replace_points(CONFIG, shape("line"), [(0.1, 0.1), (0.1, 0.1)])


def test_pixels_and_fractions_convert_the_way_the_configs_are_read():
    assert geometry.from_pixels([(0, 0), (1279, 719), (640, 360)], "relative", 1280, 720) == [
        (0.0, 0.0), (1.0, 1.0), (0.5004, 0.5007)]
    assert geometry.from_pixels([(12.4, 7.6)], "pixel", 1280, 720) == [(12, 8)]
    # outside the frame -> its edge
    assert geometry.from_pixels([(-5, 900)], "relative", 1280, 720) == [(0.0, 1.0)]
    # there and back lands on the same pixel
    clicks = [(3, 5), (640, 360), (1279, 719), (997, 12)]
    points = geometry.from_pixels(clicks, "relative", 1280, 720)
    assert geometry.to_pixels(points, "relative", 1280, 720).tolist() == [list(c) for c in clicks]
    assert geometry.to_pixels([(10, 20)], "pixel", 1280, 720).tolist() == [[10, 20]]


def test_replace_points_changes_only_that_shape_and_leaves_the_input_alone():
    before = yaml.safe_dump(CONFIG)
    result = geometry.replace_points(CONFIG, shape("line"), [(0.2, 0.3), (0.8, 0.4)])
    assert yaml.safe_dump(CONFIG) == before
    assert result["line"] == {"start": [0.2, 0.3], "end": [0.8, 0.4], "anchor": "center"}
    assert result["zones"] == CONFIG["zones"]

    result = geometry.replace_points(CONFIG, shape("zones[1] - till"),
                                     [(0.1, 0.1), (0.3, 0.1), (0.3, 0.3), (0.1, 0.3)])
    assert result["zones"][1] == {"name": "till", "units": "relative",
                                  "points": [[0.1, 0.1], [0.3, 0.1], [0.3, 0.3], [0.1, 0.3]]}
    assert result["zones"][0] == CONFIG["zones"][0]

    # a box is stored top-left, bottom-right whichever corners were clicked
    result = geometry.replace_points(CONFIG, shape("examples.boxes[0]"), [(0.5, 0.6), (0.3, 0.2)])
    assert result["examples"]["boxes"] == [[0.3, 0.2, 0.5, 0.6], [0.4, 0.4, 0.5, 0.6]]


def test_entries_of_a_list_can_be_added_and_removed():
    triangle = [(0.1, 0.1), (0.2, 0.1), (0.2, 0.2)]
    added = geometry.add_item(CONFIG, shape("zones[0] - door"), triangle, "exit")
    assert [zone["name"] for zone in added["zones"]] == ["door", "till", "exit"]
    assert added["zones"][2]["points"] == [list(p) for p in triangle]
    assert len(CONFIG["zones"]) == 2

    unnamed = geometry.add_item(CONFIG, shape("zones[1] - till"), triangle)
    assert unnamed["zones"][2]["name"] == "till 3"            # a name of its own
    assert unnamed["zones"][2]["units"] == "relative"         # copied from its template
    with pytest.raises(ValueError, match="already"):
        geometry.add_item(CONFIG, shape("zones[0] - door"), triangle, "till")

    boxes = geometry.add_item(CONFIG, shape("examples.boxes[0]"), [(0.7, 0.7), (0.8, 0.9)])
    assert boxes["examples"]["boxes"][-1] == [0.7, 0.7, 0.8, 0.9]

    removed = geometry.remove_item(CONFIG, shape("zones[0] - door"))
    assert [zone["name"] for zone in removed["zones"]] == ["till"]
    for single in ("line", "calibration"):
        with pytest.raises(ValueError, match="not an entry of a list"):
            geometry.remove_item(CONFIG, shape(single))
        with pytest.raises(ValueError, match="not an entry of a list"):
            geometry.add_item(CONFIG, shape(single), triangle)


def test_yaml_block_and_set_flag_carry_the_same_change():
    result = geometry.replace_points(CONFIG, shape("zones[1] - till"),
                                     [(0.1, 0.1), (0.3, 0.1), (0.3, 0.3)])
    block = geometry.yaml_block(result, ("zones", 1))
    assert yaml.safe_load(block) == {"zones": result["zones"]}
    assert "points: [[0.1, 0.1], [0.3, 0.1], [0.3, 0.3]]" in block  # points on one line

    flag = geometry.set_flag(result, ("zones", 1))
    assert flag.startswith('--set "zones=[') and flag.endswith('"')
    # ... and the flag does what the block does, through the real command-line path
    parser = base_parser("test", "config.yaml")
    args = parser.parse_args(["--set", flag[len('--set "'):-1]])
    data = yaml.safe_load(yaml.safe_dump(CONFIG))
    for key, value in overrides_from_args(args).items():
        if value is not None:
            set_nested(data, key, value)
    assert data["zones"] == result["zones"]

    # a nested shape is addressed by its dotted key, a list by the list as a whole
    assert geometry.settable_path(("depth", "reference")) == ("depth", "reference")
    assert geometry.settable_path(("examples", "boxes", 1)) == ("examples", "boxes")
    nested = geometry.yaml_block(CONFIG, ("depth", "reference"))
    assert yaml.safe_load(nested) == {"depth": {"reference": CONFIG["depth"]["reference"]}}
    assert geometry.set_flag(CONFIG, ("depth", "reference")).startswith(
        '--set "depth.reference={points: [[0.5, 0.9], [0.5, 0.7]]')


def test_export_config_makes_the_paths_absolute(tmp_path):
    folder = tmp_path / "projects" / "demo"
    folder.mkdir(parents=True)
    data = dict(CONFIG, source=0, reference_image="./ref.jpg", stream="rtsp://host/x")
    text = geometry.export_config(data, folder / "config.yaml", "first line\nsecond line")
    assert text.startswith("# first line\n# second line\n")
    loaded = yaml.safe_load(text)
    assert loaded["source"] == 0                                   # a webcam index stays
    assert loaded["stream"] == "rtsp://host/x"                     # so does a URL
    assert loaded["output_dir"] == (tmp_path / "outputs" / "demo").resolve().as_posix()
    assert loaded["reference_image"] == (folder / "ref.jpg").resolve().as_posix()
    assert loaded["model"] == CONFIG["model"] and loaded["zones"] == CONFIG["zones"]

    loaded = yaml.safe_load(geometry.export_config(CONFIG, folder / "config.yaml"))
    assert loaded["source"] == (tmp_path / "assets" / "demo" / "sample.mp4").resolve().as_posix()


@pytest.mark.parametrize("project", list_projects())
def test_every_project_config_survives_a_round_trip(project):
    """Rewriting each shape of a real config with its own points changes nothing, and the
    lines and polygons found there are valid for ``core.config``."""
    data = draw.load_config_data(project)
    for found in geometry.find_shapes(data):
        assert geometry.replace_points(data, found, found.points) == data, found.label
        assert yaml.safe_load(geometry.yaml_block(data, found.path)) is not None
        assert found.label in draw.shape_choices(data)
        if found.kind == "line":
            LineConfig(start=found.points[0], end=found.points[1], units=found.units)
        elif found.kind == "polygon" and len(found.points) >= 3:
            PolygonConfig(name="x", points=list(found.points), units=found.units)
    exported = yaml.safe_load(geometry.export_config(data, PROJECTS_DIR / project / "config.yaml"))
    assert set(exported) == set(data)


# ----------------------------------------------------------------------------- the app

FRAME = np.full((720, 1280, 3), 90, dtype=np.uint8)


def click(x: int, y: int) -> SimpleNamespace:
    return SimpleNamespace(index=(x, y))


def test_clicks_build_a_shape_and_a_line_starts_again_after_two():
    clicks, image, status = draw.on_click(FRAME, CONFIG, "line", [], click(100, 300))
    assert clicks == [(100, 300)] and "1 so far" in status
    assert image.shape == FRAME.shape and (image != FRAME).any()   # something was drawn
    clicks, *_ = draw.on_click(FRAME, CONFIG, "line", clicks, click(900, 310))
    clicks, *_ = draw.on_click(FRAME, CONFIG, "line", clicks, click(50, 60))
    assert clicks == [(50, 60)]                                    # third click: a new line
    zone = "zones[0] - door"
    clicks = []
    for point in ((10, 10), (200, 10), (200, 200), (10, 200), (5, 100)):
        clicks, _, status = draw.on_click(FRAME, CONFIG, zone, clicks, click(*point))
    assert len(clicks) == 5 and "3 or more" in status
    assert draw.on_edit("undo", FRAME, CONFIG, zone, clicks)[0] == clicks[:-1]
    assert draw.on_edit("clear", FRAME, CONFIG, zone, clicks)[0] == []
    assert draw.on_click(None, CONFIG, zone, [], click(1, 1))[0] == []   # no frame, no click
    assert draw.render(None, CONFIG, zone, []) is None


def test_apply_replaces_adds_and_removes_through_the_app(monkeypatch, tmp_path):
    monkeypatch.setattr(draw, "config_path", lambda project: tmp_path / project / "config.yaml")
    square = [(128, 72), (640, 72), (640, 360), (128, 360)]
    data, menu, label, clicks, _, _, block, flag, path = draw.apply(
        "replace", "demo", FRAME, CONFIG, "zones[1] - till", square, "")
    assert clicks == [] and menu["value"] == label == "zones[1] - till"
    assert data["zones"][1]["points"] == [[0.1001, 0.1001], [0.5004, 0.1001], [0.5004, 0.5007],
                                          [0.1001, 0.5007]]
    assert yaml.safe_load(block)["zones"] == data["zones"] and flag.startswith('--set "zones=')
    saved = yaml.safe_load(open(path, encoding="utf-8").read())
    assert saved["zones"] == data["zones"] and path.endswith("demo-config.yaml")

    data, menu, label, *_ = draw.apply("add", "demo", FRAME, CONFIG, "zones[0] - door", square,
                                       "exit")
    assert menu["value"] == label == "zones[2] - exit" and len(data["zones"]) == 3
    data, menu, label, *_ = draw.apply("remove", "demo", FRAME, data, "zones[0] - door", [], "")
    assert [zone["name"] for zone in data["zones"]] == ["till", "exit"]
    assert menu["value"] == label == "zones[0] - till"  # stays in the same list
    only = geometry.remove_item(CONFIG, shape("zones[0] - door"))
    data, menu, label, *_ = draw.apply("remove", "demo", FRAME, only, "zones[0] - till", [], "")
    assert data["zones"] == [] and label == "line"      # the list is empty: first shape

    # pixel units stay pixels
    data, *_ = draw.apply("replace", "demo", FRAME, CONFIG, "calibration", square, "")
    assert data["calibration"]["points"] == [list(point) for point in square]


def test_apply_explains_what_is_missing():
    import gradio as gr

    with pytest.raises(gr.Error, match="at least 3"):
        draw.apply("replace", "demo", FRAME, CONFIG, "zones[0] - door", [(1, 1), (5, 5)], "")
    with pytest.raises(gr.Error, match="exactly 4"):
        draw.apply("replace", "demo", FRAME, CONFIG, "calibration", [(1, 1), (5, 5), (9, 1)], "")
    with pytest.raises(gr.Error, match="first"):
        draw.apply("replace", "demo", None, CONFIG, "line", [], "")


def test_a_shape_that_is_not_in_the_config_gives_a_generic_block():
    out = draw.apply("replace", "demo", FRAME, {"source": 0}, "(a new line)",
                     [(0, 0), (1279, 719)], "")
    assert yaml.safe_load(out[6]) == {"line": {"start": [0.0, 0.0], "end": [1.0, 1.0],
                                               "units": "relative"}}
    assert out[2] == "(a new line)" and out[8] is None               # no config file to offer
    block = draw.free_block("polygon", [(0.1, 0.1), (0.2, 0.1), (0.2, 0.2)])
    assert yaml.safe_load(block) == {"zones": [{"name": "zone", "points": [[0.1, 0.1], [0.2, 0.1],
                                                                          [0.2, 0.2]]}]}
    assert yaml.safe_load(draw.free_block("box", [(0.5, 0.5), (0.1, 0.2)])) == {
        "boxes": [[0.1, 0.2, 0.5, 0.5]]}


def test_load_project_reads_a_real_config_and_the_app_builds():
    data, menu, label, video, frame, clicks, image, status, *_ = draw.load_project(
        "vehicle-counting")
    assert menu["value"] == label == "line" and menu["choices"][-3:] == list(draw.FREE)
    assert video.endswith("sample.mp4") and frame.shape[2] == 3 and clicks == []
    assert image.shape == frame.shape and "line" in status
    empty = draw.load_project(None)
    assert empty[0] is None and empty[2] is None and empty[4] is None
    assert draw.on_shape(frame, data, "(a new zone)")[:2] == ("(a new zone)", [])
    assert draw.build_demo("vehicle-counting") is not None
