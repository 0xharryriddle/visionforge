"""aerial-counting without weights: rotated-box geometry, headings, sizes, the tally, the OBB
backend's post-processing, tracking with corners, and an end-to-end run with a fake backend
that finds rotated rectangles on a synthetic top-down video."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import supervision as sv
from conftest import PROJECTS_DIR, load_project_module

from core.config import ModelConfig, TrackerConfig, load_config
from core.models import Segmenter, available_backends, drop_duplicates, register_backend
from core.runner import run_pipeline
from core.tracking import Tracker
from core.video import VideoWriter

logic = load_project_module("aerial-counting", "logic")
backend = load_project_module("aerial-counting", "backend")
project = load_project_module("aerial-counting", "pipeline")

CORNERS = logic.CORNERS
DOTA = {"plane", "ship", "storage tank", "baseball diamond", "tennis court", "basketball court",
        "ground track field", "harbor", "bridge", "large vehicle", "small vehicle", "helicopter",
        "roundabout", "soccer ball field", "swimming pool"}


def rotated_box(cx: float, cy: float, length: float, width: float, heading_deg: float
                ) -> np.ndarray:
    """Corners of a box whose long side points ``heading_deg`` counter-clockwise on screen."""
    theta = math.radians(heading_deg)
    along = np.array([math.cos(theta), -math.sin(theta)])  # image y points down
    across = np.array([math.sin(theta), math.cos(theta)])
    centre = np.array([cx, cy])
    return np.array([centre + sa * along * length / 2 + sb * across * width / 2
                     for sa, sb in ((1, 1), (-1, 1), (-1, -1), (1, -1))])


def obb_detections(boxes: list[np.ndarray], class_ids: list[int], confidence: list[float] | None
                   = None, tracker_ids: list[int] | None = None) -> sv.Detections:
    corners = np.array(boxes, dtype=np.float32).reshape(-1, 4, 2)
    xyxy = np.hstack([corners.min(axis=1), corners.max(axis=1)])
    return sv.Detections(
        xyxy=xyxy,
        confidence=np.array(confidence or [0.9] * len(boxes), dtype=np.float32),
        class_id=np.array(class_ids, dtype=int),
        tracker_id=None if tracker_ids is None else np.array(tracker_ids, dtype=int),
        data={CORNERS: corners},
    )


# --- geometry -----------------------------------------------------------------------------


@pytest.mark.parametrize("heading", [0.0, 30.0, 45.0, 89.0, 90.0, 120.0, 179.0])
def test_length_width_heading_whatever_the_corner_order(heading):
    box = rotated_box(100, 80, 40, 16, heading)
    rng = np.random.default_rng(int(heading))
    for _ in range(5):
        shuffled = box[rng.permutation(4)]
        length, width, angle = logic.box_geometry(shuffled)
        assert length[0] == pytest.approx(40) and width[0] == pytest.approx(16)
        # modulo 180: 179.0 and -1.0 are the same axis
        difference = (angle[0] - heading + 90) % 180 - 90
        assert difference == pytest.approx(0, abs=1e-6)
        assert 0 <= angle[0] < 180


def test_heading_is_modulo_180_and_counter_clockwise_on_screen():
    rising_right = rotated_box(0, 0, 30, 10, 30)  # points up-right on screen
    _, _, angle = logic.box_geometry(rising_right)
    assert angle[0] == pytest.approx(30)
    # The same box with its corners listed from the other end: same axis.
    _, _, flipped = logic.box_geometry(rising_right[::-1])
    assert flipped[0] == pytest.approx(30)
    # 200 degrees is the axis 20 degrees.
    _, _, wrapped = logic.box_geometry(rotated_box(0, 0, 30, 10, 200))
    assert wrapped[0] == pytest.approx(20)


def test_near_square_boxes_have_no_heading_and_do_not_flip():
    almost_square = [rotated_box(0, 0, 20, 19, angle) for angle in (10, 50, 100)]
    length, width, angle = logic.box_geometry(np.array(almost_square))
    assert np.isnan(angle).all()
    assert np.allclose(length, 20) and np.allclose(width, 19)
    # Just above the aspect limit the heading is defined.
    _, _, angle = logic.box_geometry(rotated_box(0, 0, 24, 20, 10), min_aspect=1.15)
    assert angle[0] == pytest.approx(10)
    assert len(logic.box_geometry(np.zeros((0, 4, 2)))[0]) == 0


def test_polygon_area_and_rotated_iou():
    a = rotated_box(50, 50, 40, 10, 45)
    assert logic.polygon_area(a)[0] == pytest.approx(400)
    assert logic.rotated_iou(a, a[::-1]) == pytest.approx(1.0, abs=1e-4)
    assert logic.rotated_iou(a, rotated_box(500, 500, 40, 10, 45)) == 0.0
    half = logic.rotated_iou(rotated_box(0, 0, 40, 10, 0), rotated_box(20, 0, 40, 10, 0))
    assert half == pytest.approx(1 / 3, abs=1e-3)  # overlap 200, union 600


def test_drop_rotated_duplicates_keeps_diagonal_neighbours():
    # Two cars parked diagonally side by side: envelopes overlap a lot, rotated boxes do not.
    left, right = rotated_box(100, 100, 50, 18, 45), rotated_box(114, 114, 50, 18, 45)
    neighbours = obb_detections([left, right], [0, 0])
    assert sv.box_iou_batch(neighbours.xyxy, neighbours.xyxy)[0, 1] > 0.3
    assert logic.rotated_iou(left, right) == 0.0
    assert len(logic.drop_rotated_duplicates(neighbours, 0.3)) == 2
    assert len(drop_duplicates(neighbours, 0.3)) == 1  # what upright boxes would do
    # One car reported twice under two classes: the more confident copy survives.
    twice = obb_detections([left, left + 1, right], [0, 1, 0], [0.4, 0.8, 0.9])
    kept = logic.drop_rotated_duplicates(twice, 0.5)
    assert kept.class_id.tolist() == [1, 0] and kept.confidence.tolist() == pytest.approx(
        [0.8, 0.9])
    assert np.allclose(kept.data[CORNERS][0], left + 1)


# --- statistics ---------------------------------------------------------------------------


def test_axial_mean_wraps_and_measures_alignment():
    mean, alignment = logic.axial_mean([178, 2, float("nan")])
    assert min(mean, 180 - mean) == pytest.approx(0, abs=1e-6) and alignment > 0.99
    mean, alignment = logic.axial_mean([0, 90])  # two perpendicular rows: no common axis
    assert math.isnan(mean) and alignment == 0.0
    mean, alignment = logic.axial_mean([40, 50])
    assert mean == pytest.approx(45) and 0.9 < alignment < 1
    mean, alignment = logic.axial_mean([])
    assert math.isnan(mean) and alignment == 0.0


def test_heading_histogram():
    histogram = logic.heading_histogram([0, 14.9, 15, 179.9, float("nan"), 90], bins=12)
    assert len(histogram) == 12
    assert histogram[0] == {"from_deg": 0.0, "to_deg": 15.0, "count": 2}
    assert histogram[1]["count"] == 1 and histogram[6]["count"] == 1 and histogram[11]["count"] == 1
    assert sum(row["count"] for row in histogram) == 5
    with pytest.raises(ValueError):
        logic.heading_histogram([1.0], bins=0)


def test_size_stats_in_pixels_and_metres():
    stats = logic.size_stats([10, 20, 30, float("nan")])
    assert stats["count"] == 3 and stats["median"] == 20 and stats["mean"] == 20
    assert stats["min"] == 10 and stats["max"] == 30
    assert logic.size_stats([40.0], scale=0.1, digits=2)["median"] == 4.0
    assert logic.size_stats([]) == {"count": 0}


def test_covered_fraction_counts_overlaps_once():
    box = rotated_box(50, 50, 20, 10, 0)
    single = logic.covered_fraction(box, (100, 100))
    assert single == pytest.approx(0.02, abs=0.005)
    assert logic.covered_fraction(np.array([box, box]), (100, 100)) == pytest.approx(single)
    assert logic.covered_fraction(np.zeros((0, 4, 2)), (100, 100)) == 0.0


# --- tally --------------------------------------------------------------------------------


def test_tally_counts_unique_median_peak_and_measures_objects():
    tally = logic.SurveyTally(min_frames=3)
    car = rotated_box(50, 50, 40, 16, 35)
    truck = rotated_box(150, 50, 80, 25, 120)
    for frame in range(5):
        boxes, classes, ids = [car + [frame * 2, 0]], [0], [1]
        if frame < 4:
            boxes.append(truck)
            classes.append(1)
            ids.append(2)
        if frame == 2:  # a one-frame flicker
            boxes.append(rotated_box(250, 150, 30, 12, 0))
            classes.append(0)
            ids.append(9)
        tally.update(obb_detections(boxes, classes, tracker_ids=ids), frame, (320, 240))
    tally.update(sv.Detections.empty(), 5, (320, 240))

    assert tally.unique == {0: 1, 1: 1}
    assert tally.in_view(0) == [1, 1, 2, 1, 1, 0] and tally.in_view() == [2, 2, 3, 2, 1, 0]
    names = {0: "small vehicle", 1: "large vehicle"}
    rows = tally.rows(names, metres_per_pixel=0.1)
    assert rows[0]["class"] == "small vehicle" and rows[0]["unique"] == 1
    assert rows[0]["median_in_view"] == 1.0 and rows[0]["peak_in_view"] == 2
    assert rows[0]["median_length_px"] == pytest.approx(40) and rows[0]["median_length_m"] == 4.0
    assert rows[-1] == {**rows[-1], "class": "TOTAL", "unique": 2, "median_in_view": 2.0,
                        "peak_in_view": 3}

    objects = tally.object_rows(names, fps=10, metres_per_pixel=0.1)
    assert [row["id"] for row in objects] == [1, 2]
    assert objects[0]["heading_deg"] == pytest.approx(35, abs=0.1)
    assert objects[0]["last_seen_s"] == 0.4 and objects[0]["travelled_px"] == pytest.approx(8)
    assert objects[1]["length_m"] == 8.0 and objects[1]["heading_deg"] == pytest.approx(120)

    summary = tally.summary(names, bins=6, metres_per_pixel=0.1)
    assert summary["unique_total"] == 2 and summary["peak_in_view_total"] == 3
    assert summary["heading"]["objects_with_heading"] == 2
    assert [row["count"] for row in summary["heading"]["histogram"]] == [0, 1, 0, 0, 1, 0]
    assert summary["size_m"]["length"]["max"] == 8.0
    assert summary["per_class"]["large vehicle"]["unique"] == 1
    assert 0 < summary["area_covered"]["mean_pct"] < summary["area_covered"]["peak_pct"]
    assert len(tally.frame_rows(names, fps=10)) == 6


def test_tally_rejects_bad_input():
    with pytest.raises(ValueError):
        logic.SurveyTally(min_frames=0)
    untracked = obb_detections([rotated_box(10, 10, 20, 8, 0)], [0])
    with pytest.raises(ValueError, match="tracker_id"):
        logic.SurveyTally().update(untracked, 0, (100, 100))
    no_corners = obb_detections([rotated_box(10, 10, 20, 8, 0)], [0], tracker_ids=[1])
    no_corners.data = {}
    with pytest.raises(ValueError, match="corners"):
        logic.SurveyTally().update(no_corners, 0, (100, 100))


def test_corners_survive_tracking_aligned_with_their_object():
    tracker = Tracker(fps=25, config=TrackerConfig(track_activation_threshold=0.3,
                                                   minimum_consecutive_frames=1))
    boxes = [rotated_box(60, 60, 40, 14, 20), rotated_box(200, 60, 60, 20, 100),
             rotated_box(130, 160, 30, 12, 160)]
    for frame in range(6):
        order = [2, 0, 1] if frame % 2 else [0, 1, 2]  # detections arrive in another order
        moved = [boxes[i] + [frame * 3, 0] for i in order]
        tracked = tracker.update(obb_detections(moved, [0, 0, 0]))
    assert len(tracked) == 3
    corners = tracked.data[CORNERS]
    assert corners.shape == (3, 4, 2)
    # Every rotated box still lies inside its own upright envelope.
    assert np.allclose(corners.min(axis=1), tracked.xyxy[:, :2], atol=1e-3)
    assert np.allclose(corners.max(axis=1), tracked.xyxy[:, 2:], atol=1e-3)
    empty = tracker.update(obb_detections([], []))
    assert empty.data[CORNERS].shape == (0, 4, 2)


# --- backend post-processing (no weights are loaded) --------------------------------------


def test_backend_keeps_corners_and_drops_cross_class_duplicates():
    car = rotated_box(100, 100, 40, 16, 30)
    corners = np.array([car, car + 0.5, rotated_box(300, 100, 40, 16, 120)], dtype=np.float32)
    result = SimpleNamespace(
        names={9: "large vehicle", 10: "small vehicle"},
        obb=SimpleNamespace(
            cls=np.array([9.0, 10.0, 10.0]), conf=np.array([0.4, 0.8, 0.7]), id=None,
            xyxyxyxy=corners,
            xyxy=np.hstack([corners.min(axis=1), corners.max(axis=1)]),
        ),
    )
    model = object.__new__(backend.YoloObb)  # skip __init__: no checkpoint is loaded
    model.config = ModelConfig(backend="yolo-obb", duplicate_iou=0.5)
    model._infer = lambda frame: result
    detections = model.predict(np.zeros((10, 10, 3), dtype=np.uint8))
    assert detections.class_id.tolist() == [10, 10]
    assert detections.data[CORNERS].shape == (2, 4, 2)
    assert "class_name" not in detections.data  # would go stale after the tracker's vote
    assert backend.YoloObb.task == "obb" and "yolo-obb" in available_backends()


def test_default_config_is_valid():
    config = load_config(PROJECTS_DIR / "aerial-counting" / "config.yaml",
                         project.AerialCountingConfig)
    assert config.source.is_file()
    assert config.model.backend == "yolo-obb" and config.model.weights == "yolo26n-obb.pt"
    assert config.model.imgsz == 1024
    assert set(config.model.classes) <= DOTA
    assert config.line is None and config.counting.camera == "fixed"
    assert config.survey.metres_per_pixel is None


# --- end to end with a fake model ---------------------------------------------------------

WIDTH, HEIGHT, FRAMES, FPS = 320, 240, 40, 25
CAR, TRUCK = 0, 1
BGR = {CAR: (0, 0, 230), TRUCK: (0, 230, 0)}


@register_backend("fake-obb")
class ColourObbDetector(Segmenter):
    """Finds red and green rotated rectangles; reports them like the yolo-obb backend."""

    def __init__(self, config: ModelConfig) -> None:
        self.device = "cpu"

    @property
    def class_names(self) -> dict[int, str]:
        return {CAR: "small vehicle", TRUCK: "large vehicle"}

    def predict(self, frame: np.ndarray) -> sv.Detections:
        blue, green, red = (frame[..., i].astype(int) for i in range(3))
        colour_masks = {CAR: (red > 150) & (green < 100), TRUCK: (green > 150) & (red < 100)}
        boxes, class_ids = [], []
        for class_id, mask in colour_masks.items():
            count, labels = cv2.connectedComponents(mask.astype(np.uint8))
            for label in range(1, count):
                ys, xs = np.nonzero(labels == label)
                if len(xs) < 50:
                    continue
                rect = cv2.minAreaRect(np.column_stack([xs, ys]).astype(np.float32))
                boxes.append(cv2.boxPoints(rect))
                class_ids.append(class_id)
        if not boxes:
            empty = sv.Detections.empty()
            empty.data[CORNERS] = np.zeros((0, 4, 2), dtype=np.float32)
            return empty
        return obb_detections(boxes, class_ids)


def write_top_down_video(path: Path) -> None:
    """A red car drives right at heading 30 degrees across x = 160; a green truck is parked
    at heading 120 degrees."""
    with VideoWriter(path, fps=FPS, crf=18) as writer:
        for index in range(FRAMES):
            frame = np.full((HEIGHT, WIDTH, 3), 40, dtype=np.uint8)
            car = rotated_box(40 + index * 6, 160 - index * 6 * math.tan(math.radians(30)),
                              44, 18, 30)
            truck = rotated_box(240, 190, 70, 24, 120)
            cv2.fillPoly(frame, [np.rint(car).astype(np.int32)], BGR[CAR])
            cv2.fillPoly(frame, [np.rint(truck).astype(np.int32)], BGR[TRUCK])
            writer.write(frame)


def make_config(tmp_path: Path, **extra) -> project.AerialCountingConfig:
    return project.AerialCountingConfig(
        source=tmp_path / "top_down.mp4", output_dir=tmp_path / "out",
        model=ModelConfig(backend="fake-obb"),
        counting={"min_track_frames": 5}, survey={"metres_per_pixel": 0.1}, **extra)


def test_pipeline_end_to_end_with_rotated_boxes(tmp_path: Path):
    write_top_down_video(tmp_path / "top_down.mp4")
    config = make_config(tmp_path)
    result = run_pipeline(project.AerialCountingPipeline(config), config.source,
                          config.output_dir)

    assert result.frames == FRAMES
    car, truck, total = result.table
    assert (car["class"], car["unique"], car["peak_in_view"]) == ("small vehicle", 1, 1)
    assert (truck["class"], truck["unique"]) == ("large vehicle", 1)
    assert total["class"] == "TOTAL" and total["unique"] == 2 and total["median_in_view"] == 2
    assert car["median_length_px"] == pytest.approx(44, abs=3)
    assert truck["median_width_m"] == pytest.approx(2.4, abs=0.3)

    summary = json.loads(result.summary_path.read_text(encoding="utf-8"))
    assert summary["headline"] == "unique" and summary["settings"]["camera"] == "fixed"
    assert summary["model"]["backend"] == "fake-obb"
    assert summary["heading"]["objects_with_heading"] == 2
    assert "line_crossings" not in summary

    assert set(result.extras) == {"objects", "frames", "headings"}
    with result.extras["objects"].open(encoding="utf-8", newline="") as handle:
        objects = {row["class"]: row for row in csv.DictReader(handle)}
    assert float(objects["small vehicle"]["heading_deg"]) == pytest.approx(30, abs=3)
    assert float(objects["large vehicle"]["heading_deg"]) == pytest.approx(120, abs=3)
    assert float(objects["small vehicle"]["travelled_px"]) > 150
    assert float(objects["large vehicle"]["length_m"]) == pytest.approx(7.0, abs=0.4)
    with result.extras["objects"].open(encoding="utf-8", newline="") as handle:
        assert next(csv.reader(handle)) == project.SurveyTally.object_columns(0.1)
    with result.extras["frames"].open(encoding="utf-8", newline="") as handle:
        assert len(list(csv.DictReader(handle))) == FRAMES
    chart = cv2.imread(str(result.extras["headings"]))
    assert chart is not None and chart.shape[2] == 3


def test_pipeline_with_a_line_and_a_moving_camera(tmp_path: Path):
    write_top_down_video(tmp_path / "top_down.mp4")
    config = make_config(tmp_path, line={"start": (0.5, 0.0), "end": (0.5, 1.0)})
    config = config.model_copy(update={"counting": project.CountingConfig(camera="moving",
                                                                          min_track_frames=5)})
    result = run_pipeline(project.AerialCountingPipeline(config), config.source,
                          config.output_dir)
    assert [row["crossed"] for row in result.table] == [1, 0, 1]
    summary = json.loads(result.summary_path.read_text(encoding="utf-8"))
    assert summary["headline"] == "median_in_view"
    assert summary["line_crossings"]["total"]["all"] == 1


def test_no_object_gives_an_objects_csv_with_only_its_header(tmp_path: Path):
    with VideoWriter(tmp_path / "top_down.mp4", fps=FPS, crf=18) as writer:
        for _ in range(5):
            writer.write(np.full((HEIGHT, WIDTH, 3), 40, dtype=np.uint8))
    for mpp in (0.1, None):
        config = make_config(tmp_path).model_copy(update={
            "survey": project.SurveyConfig(metres_per_pixel=mpp, chart=False)})
        result = run_pipeline(project.AerialCountingPipeline(config), config.source,
                              config.output_dir)
        lines = result.extras["objects"].read_text(encoding="utf-8").splitlines()
        assert lines == [",".join(project.SurveyTally.object_columns(mpp))]
    assert "length_m" not in lines[0]
