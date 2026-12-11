"""count-by-example without weights: example boxes, two-click drawing, the size check, the
tally, the backend's guards and post-processing, the config, and an end-to-end run with a fake
"by example" model (template matching) on a synthetic conveyor video."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import supervision as sv
from conftest import PROJECTS_DIR, load_project_module, make_detections

from core.config import ModelConfig, load_config
from core.models import available_backends, build_segmenter
from core.runner import run_pipeline
from core.video import LiveSource, VideoWriter

logic = load_project_module("count-by-example", "logic")
backend = load_project_module("count-by-example", "backend")
project = load_project_module("count-by-example", "pipeline")


# --- example boxes --------------------------------------------------------------------------


def test_parse_box_orders_corners_and_rejects_bad_text():
    assert logic.parse_box("0.5, 0.2, 0.3, 0.4") == (0.3, 0.2, 0.5, 0.4)
    assert logic.parse_box("10,20,30,40") == (10.0, 20.0, 30.0, 40.0)
    for bad in ("0.1,0.2,0.3", "a,b,c,d", "", "1,2,3,4,5"):
        with pytest.raises(ValueError, match="four numbers"):
            logic.parse_box(bad)


def test_check_example_boxes_units_and_area():
    assert logic.check_example_boxes([[0.4, 0.4, 0.2, 0.1]], "relative") == [(0.2, 0.1, 0.4, 0.4)]
    assert logic.check_example_boxes([[10, 20, 300, 400]], "pixel") == [(10, 20, 300, 400)]
    with pytest.raises(ValueError, match="within 0-1"):
        logic.check_example_boxes([[10, 20, 300, 400]], "relative")
    with pytest.raises(ValueError, match="no area"):
        logic.check_example_boxes([[0.2, 0.2, 0.2, 0.5]], "relative")


def test_boxes_to_pixels_and_back():
    pixels = logic.boxes_to_pixels([(0.0, 0.5, 1.0, 1.0)], "relative", 1281, 721)
    assert pixels.tolist() == [[0.0, 360.0, 1280.0, 720.0]]
    assert logic.boxes_to_pixels([(10, 20, 30, 40)], "pixel", 100, 100).tolist() == [
        [10, 20, 30, 40]]
    assert logic.boxes_to_pixels([], "relative", 100, 100).shape == (0, 4)
    relative = logic.pixels_to_relative((640, 360, 320, 720), 1281, 721)
    assert relative == (0.25, 0.5, 0.5, 1.0)
    assert logic.pixels_to_relative((-5, -5, 2000, 2000), 101, 101) == (0.0, 0.0, 1.0, 1.0)


def test_two_clicks_make_a_box_and_can_be_undone():
    clicks = logic.ClickBoxes()
    assert clicks.click(100, 50) is False and clicks.pending == (100, 50)
    assert clicks.click(40, 90) is True
    assert clicks.boxes == [(40, 50, 100, 90)] and clicks.pending is None
    # A second click right next to the first starts over instead of making a sliver.
    clicks.click(10, 10)
    assert clicks.click(12, 60) is False and clicks.pending == (12, 60)
    clicks.undo()
    assert clicks.pending is None and len(clicks.boxes) == 1
    clicks.undo()
    assert clicks.boxes == []
    clicks.click(1, 1)
    clicks.click(9, 9)
    clicks.clear()
    assert clicks.boxes == [] and clicks.pending is None


# --- size check and tally -----------------------------------------------------------------


def test_size_mask_compares_with_the_examples_median_area():
    examples = np.array([[0, 0, 20, 10], [0, 0, 10, 20]], dtype=float)  # median area 200
    detections = sv.Detections(xyxy=np.array([[0, 0, 20, 10], [0, 0, 60, 30], [0, 0, 6, 6],
                                              [0, 0, 30, 15]], dtype=float))
    assert logic.size_mask(detections, examples, 3.0).tolist() == [True, False, False, True]
    assert logic.size_mask(detections, examples, None).all()
    assert logic.size_mask(sv.Detections.empty(), examples, 3.0).shape == (0,)
    with pytest.raises(ValueError):
        logic.size_mask(detections, examples, 0.5)


def test_tally_counts_tracks_seen_long_enough():
    tally = logic.ObjectTally(min_frames=3)
    for frame in range(5):
        objects = {1: (10 + frame, 10, 0), 2: (50, 50, 0)}
        if frame == 2:
            objects[9] = (80, 80, 0)  # a look-alike for one frame
        if frame == 4:
            objects.pop(2)
        tally.update(make_detections(objects, confidence=0.5), frame)
    tally.update(sv.Detections.empty(), 5)
    assert tally.unique == 2 and set(tally.objects()) == {1, 2}
    assert tally.in_view() == [2, 2, 3, 2, 1, 0]
    assert tally.median_in_view() == 2.0 and tally.peak_in_view() == 3
    rows = tally.object_rows(fps=10)
    assert rows[0] == {"id": 1, "first_seen_s": 0.0, "last_seen_s": 0.4, "frames": 5,
                       "mean_confidence": 0.5}
    untracked = make_detections({1: (10, 10, 0)})
    untracked.tracker_id = None
    with pytest.raises(ValueError, match="tracker_id"):
        tally.update(untracked, 6)
    with pytest.raises(ValueError):
        logic.ObjectTally(min_frames=0)


def test_spread_of_counts():
    assert logic.spread([18, 16, 20]) == {"n": 3, "min": 16.0, "max": 20.0, "median": 18.0,
                                          "range_pct": 22.2}
    assert logic.spread([]) == {"n": 0}


def test_example_strip_scales_crops_and_respects_width():
    image = np.zeros((100, 200, 3), dtype=np.uint8)
    image[10:30, 10:50] = (0, 0, 255)
    image[50:90, 100:120] = (0, 255, 0)
    strip = logic.example_strip(image, np.array([[10, 10, 49, 29], [100, 50, 119, 89]]), 40)
    assert strip.shape[0] == 40 and strip.shape[1] == 80 + 4 + 20
    assert tuple(strip[20, 40]) == (0, 0, 255) and tuple(strip[20, 95]) == (0, 255, 0)
    narrow = logic.example_strip(image, np.array([[10, 10, 49, 29], [100, 50, 119, 89]]), 40,
                                 max_width=90)
    assert narrow.shape[1] == 80, "the second crop does not fit and is dropped"


# --- backend (no weights are loaded) --------------------------------------------------------


def test_backend_is_registered_and_refuses_text_and_prompt_free_weights():
    assert "yoloe-visual" in available_backends()
    with pytest.raises(RuntimeError, match="visual prompts only"):
        backend.text_prompts_refused(["chocolate bar"])
    # Both are rejected before Ultralytics is imported or any file is read.
    with pytest.raises(ValueError, match="prompt-free"):
        build_segmenter(ModelConfig(backend="yoloe-visual", weights="yoloe-26n-seg-pf.pt"))
    with pytest.raises(ValueError, match="accepts none"):
        build_segmenter(ModelConfig(backend="yoloe-visual", weights="yoloe-26n-seg.pt",
                                    options={"text": "bar"}))


def test_backend_checks_boxes_and_post_processes_results():
    boxes = backend.check_boxes(np.array([[50, 40, 10, 10], [-5, 0, 30, 500]]), 100, 80)
    assert boxes.tolist() == [[10, 10, 50, 40], [0, 0, 30, 79]]
    with pytest.raises(ValueError, match="at least one"):
        backend.check_boxes(np.zeros((0, 4)), 100, 80)
    with pytest.raises(ValueError, match="2 px"):
        backend.check_boxes(np.array([[10, 10, 11, 40]]), 100, 80)

    model = object.__new__(backend.YoloeVisual)  # skip __init__: no checkpoint is loaded
    model.config = ModelConfig(backend="yoloe-visual", duplicate_iou=0.7)
    model._ready = False
    with pytest.raises(RuntimeError, match="set_examples"):
        model.predict(np.zeros((10, 10, 3), dtype=np.uint8))
    result = SimpleNamespace(
        names={0: "object0"}, obb=None, masks=None, keypoints=None,
        boxes=SimpleNamespace(cls=np.array([0.0, 0.0, 0.0]), conf=np.array([0.9, 0.5, 0.8]),
                              id=None,
                              xyxy=np.array([[0, 0, 10, 10], [0, 0, 10, 11], [30, 30, 40, 40]],
                                            dtype=float)),
    )
    detections = model._detections(result)
    assert len(detections) == 2, "the overlapping weaker copy is dropped"
    assert detections.class_id.tolist() == [0, 0]
    assert "class_name" not in detections.data
    assert model.class_names == {0: "object0"} and backend.is_prompt_free("x/yoloe-26s-seg-pf.pt")


# --- config ---------------------------------------------------------------------------------


def test_default_config_is_valid():
    config = load_config(PROJECTS_DIR / "count-by-example" / "config.yaml",
                         project.CountByExampleConfig)
    assert config.source.is_file()
    assert config.model.backend == "yoloe-visual" and config.model.weights == "yoloe-26n-seg.pt"
    assert config.examples.reference_frame == 0 and config.examples.reference_image is None
    assert len(config.examples.boxes) >= 1 and config.examples.units == "relative"
    assert config.line is not None
    assert not config.model.classes, "no class names: the examples are the only prompt"


def test_examples_config_validation():
    good = {"boxes": [[0.1, 0.1, 0.2, 0.2]]}
    assert project.ExamplesConfig(**good, label="  ").label == "object"
    with pytest.raises(ValueError, match="ASCII"):
        project.ExamplesConfig(**good, label="tablette à chocolat")
    with pytest.raises(ValueError):
        project.ExamplesConfig(boxes=[])
    with pytest.raises(ValueError):
        project.ExamplesConfig(boxes=[[0.1, 0.1, 0.2, 0.2]], max_size_ratio=0.5)


# --- end to end with a fake model -----------------------------------------------------------

WIDTH, HEIGHT, FRAMES, FPS, SPEED = 320, 240, 40, 25, 4
BAR_W, BAR_H = 26, 14
BARS_X0 = (30, 90, 200)  # the first two cross x = 160 within the clip, the third is already past
ROW_Y = 120
BLOB = (60, 190)  # a round brown look-alike that is not a bar


def bar_box(x0: float, frame: int) -> tuple[int, int, int, int]:
    x = x0 + frame * SPEED
    return int(x - BAR_W / 2), int(ROW_Y - BAR_H / 2), int(x + BAR_W / 2), int(ROW_Y + BAR_H / 2)


def draw_frame(frame_index: int) -> np.ndarray:
    frame = np.full((HEIGHT, WIDTH, 3), 200, dtype=np.uint8)
    for x0 in BARS_X0:
        x1, y1, x2, y2 = bar_box(x0, frame_index)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (40, 70, 120), -1)
        for x in range(x1 + 6, x2 - 2, 7):  # the grooves of a chocolate bar
            cv2.line(frame, (x, y1 + 2), (x, y2 - 2), (90, 130, 190), 1)
    cv2.circle(frame, (BLOB[0] + frame_index * SPEED, BLOB[1]), 9, (40, 70, 120), -1)
    return frame


def write_conveyor(path: Path) -> None:
    with VideoWriter(path, fps=FPS, crf=12) as writer:
        for index in range(FRAMES):
            writer.write(draw_frame(index))


class TemplateMatcher:
    """A model-free stand-in for ``yoloe-visual``: finds what looks like the example crops."""

    device = "cpu"

    def __init__(self, threshold: float = 0.75) -> None:
        self.threshold = threshold
        self.templates: list[np.ndarray] = []
        self.calls = 0

    @property
    def class_names(self) -> dict[int, str]:
        return {0: "object0"}

    def set_examples(self, image: np.ndarray, boxes_px: np.ndarray) -> sv.Detections:
        self.calls += 1
        self.templates = [image[int(y1):int(y2) + 1, int(x1):int(x2) + 1].copy()
                          for x1, y1, x2, y2 in np.rint(boxes_px)]
        return self.predict(image)

    def predict(self, frame: np.ndarray) -> sv.Detections:
        boxes, scores = [], []
        for template in self.templates:
            h, w = template.shape[:2]
            score = cv2.matchTemplate(frame, template, cv2.TM_CCOEFF_NORMED)
            ys, xs = np.nonzero(score >= self.threshold)
            for x, y in zip(xs, ys, strict=True):
                boxes.append([x, y, x + w - 1, y + h - 1])
                scores.append(float(score[y, x]))
        if not boxes:
            return sv.Detections.empty()
        detections = sv.Detections(xyxy=np.array(boxes, dtype=np.float32),
                                   confidence=np.array(scores, dtype=np.float32),
                                   class_id=np.zeros(len(boxes), dtype=int))
        return detections.with_nms(threshold=0.3)


def make_config(tmp_path: Path, **examples) -> project.CountByExampleConfig:
    first = bar_box(BARS_X0[0], 0)
    return project.CountByExampleConfig(
        source=tmp_path / "conveyor.mp4", output_dir=tmp_path / "out",
        model=ModelConfig(backend="yoloe-visual"),
        tracker={"track_activation_threshold": 0.3, "minimum_consecutive_frames": 1},
        examples={"boxes": [list(first)], "units": "pixel", "label": "bar", **examples},
        line={"start": (0.5, 0.2), "end": (0.5, 0.8)},
        counting={"min_track_frames": 5},
    )


def test_pipeline_counts_what_looks_like_the_example(tmp_path: Path):
    write_conveyor(tmp_path / "conveyor.mp4")
    config = make_config(tmp_path)
    matcher = TemplateMatcher()
    pipeline = project.CountByExamplePipeline(config, segmenter=matcher)
    result = run_pipeline(pipeline, config.source, config.output_dir)

    assert result.frames == FRAMES and matcher.calls == 1, "the examples are embedded once"
    (row,) = result.table
    assert row["object"] == "bar"
    assert (row["crossed"], row["in"], row["out"]) == (2, 2, 0), "two bars cross left to right"
    assert row["unique"] == 3 and row["peak_in_view"] == 3, "the round blob is not a bar"

    summary = json.loads(result.summary_path.read_text(encoding="utf-8"))
    assert summary["headline"] == "crossed" and summary["counts"]["crossed"] == 2
    assert summary["examples"]["reference"] == "frame 0"
    assert summary["examples"]["found_on_reference"] == 3
    assert summary["model"]["prompt"].startswith("visual")
    assert [event["class"] for event in summary["line_crossings"]["events"]] == ["bar", "bar"]

    assert set(result.extras) == {"objects", "frames", "examples"}
    with result.extras["frames"].open(encoding="utf-8", newline="") as handle:
        assert len(list(csv.DictReader(handle))) == FRAMES
    with result.extras["objects"].open(encoding="utf-8", newline="") as handle:
        assert len(list(csv.DictReader(handle))) == 3
    with result.extras["objects"].open(encoding="utf-8", newline="") as handle:
        assert next(csv.reader(handle)) == logic.ObjectTally.OBJECT_COLUMNS
    examples = cv2.imread(str(result.extras["examples"]))
    assert examples is not None and examples.shape == (HEIGHT, WIDTH, 3)
    first = cv2.VideoCapture(str(result.video_path))
    ok, frame = first.read()
    first.release()
    assert ok and frame.shape == (HEIGHT, WIDTH, 3)


def test_nothing_found_gives_an_objects_csv_with_only_its_header(tmp_path: Path):
    write_conveyor(tmp_path / "conveyor.mp4")
    config = make_config(tmp_path)
    result = run_pipeline(project.CountByExamplePipeline(config,
                                                         segmenter=TemplateMatcher(1.01)),
                          config.source, config.output_dir, max_frames=5)
    assert result.table[0]["unique"] == 0
    assert result.extras["objects"].read_text(encoding="utf-8").splitlines() == [
        ",".join(logic.ObjectTally.OBJECT_COLUMNS)]


def test_reference_from_a_later_frame_or_an_image_and_no_line(tmp_path: Path):
    write_conveyor(tmp_path / "conveyor.mp4")
    later = bar_box(BARS_X0[1], 20)
    config = make_config(tmp_path, boxes=[list(later)], reference_frame=20)
    config = config.model_copy(update={"line": None})
    reference = project.load_reference(config)
    assert reference is not None and reference.shape == (HEIGHT, WIDTH, 3)
    matcher = TemplateMatcher()
    result = run_pipeline(project.CountByExamplePipeline(config, segmenter=matcher),
                          config.source, config.output_dir)
    (row,) = result.table
    assert "crossed" not in row and row["unique"] == 3
    summary = json.loads(result.summary_path.read_text(encoding="utf-8"))
    assert summary["headline"] == "unique" and summary["examples"]["reference"] == "frame 20"

    image_path = tmp_path / "reference.png"
    cv2.imwrite(str(image_path), draw_frame(20))
    from_image = make_config(tmp_path, boxes=[list(later)], reference_image=image_path)
    assert np.array_equal(project.load_reference(from_image), draw_frame(20))
    with pytest.raises(FileNotFoundError):
        project.load_reference(make_config(tmp_path, reference_image=tmp_path / "none.png"))


def test_reference_rules_for_live_sources_and_backends(tmp_path: Path):
    write_conveyor(tmp_path / "conveyor.mp4")
    live = make_config(tmp_path).model_copy(update={"source": LiveSource(0)})
    assert project.load_reference(live) is None, "first frame of the stream"
    live_later = live.model_copy(update={"examples": live.examples.model_copy(
        update={"reference_frame": 5})})
    with pytest.raises(ValueError, match="live source"):
        project.load_reference(live_later)

    class NoExamples:
        device = "cpu"
        class_names = {0: "car"}

        def predict(self, frame):
            return sv.Detections.empty()

    with pytest.raises(TypeError, match="yoloe-visual"):
        project.CountByExamplePipeline(make_config(tmp_path), segmenter=NoExamples())


def test_size_check_drops_a_tray_found_as_one_object(tmp_path: Path):
    write_conveyor(tmp_path / "conveyor.mp4")

    class WithTray(TemplateMatcher):
        def predict(self, frame):
            found = super().predict(frame)
            tray = sv.Detections(xyxy=np.array([[0, 0, 200, 200]], dtype=np.float32),
                                 confidence=np.array([0.9], dtype=np.float32),
                                 class_id=np.array([0]))
            return sv.Detections.merge([found, tray]) if len(found) else tray

    config = make_config(tmp_path, max_size_ratio=3.0)
    result = run_pipeline(project.CountByExamplePipeline(config, segmenter=WithTray()),
                          config.source, config.output_dir)
    assert result.table[0]["unique"] == 3
    assert result.summary["examples"]["dropped_by_size"] == FRAMES


def test_app_builds_and_turns_two_clicks_into_an_example(tmp_path: Path):
    import gradio as gr

    app = load_project_module("count-by-example", "app")
    demo = app.build_demo()
    assert isinstance(demo, gr.Blocks)
    frame = draw_frame(0)
    state = logic.ClickBoxes()
    image, state, text = app.add_click(frame, state, gr.SelectData(None, {"index": [10, 20],
                                                                          "value": None}))
    assert state.pending == (10, 20) and image.shape == frame.shape
    image, state, text = app.add_click(frame, state, gr.SelectData(None, {"index": [60, 50],
                                                                          "value": None}))
    assert state.boxes == [(10, 20, 60, 50)] and "1 example" in text


def test_run_rejects_line_with_no_line(monkeypatch, capsys):
    run = load_project_module("count-by-example", "run")
    monkeypatch.setattr("sys.argv", ["run.py", "--line", "0.5", "0", "0.5", "1", "--no-line"])
    with pytest.raises(SystemExit) as exit_info:
        run.main()
    assert exit_info.value.code == 2
    assert "not allowed with argument" in capsys.readouterr().err


def test_run_warns_when_the_reference_frame_is_past_the_end(tmp_path: Path, monkeypatch,
                                                            capsys):
    run = load_project_module("count-by-example", "run")
    write_conveyor(tmp_path / "conveyor.mp4")

    class Stop(Exception):
        pass

    def stop(config):
        raise Stop

    monkeypatch.setattr(run, "CountByExamplePipeline", stop)
    for frame, warned in ((FRAMES + 50, True), (FRAMES - 1, False)):
        monkeypatch.setattr("sys.argv", [
            "run.py", "--source", str(tmp_path / "conveyor.mp4"), "--reference-frame",
            str(frame), "--output-dir", str(tmp_path / "out")])
        with pytest.raises(Stop):
            run.main()
        err = capsys.readouterr().err
        assert ("past the end of the video" in err) is warned
