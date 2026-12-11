"""Model comparison: checkpoint names, the counting rules, event matching, the cost ratio, the
tables, and the pipeline end to end.

No weights and no sample video: the logic is checked on hand-made tracks and detections, and
the pipeline on a synthetic video with two connected-components "models" standing in for two
YOLO sizes (the "small" one also finds a faint object the "nano" one misses).
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import supervision as sv
from conftest import PROJECTS_DIR, load_project_module, make_detections

from core.config import ModelConfig, TrackerConfig, load_config
from core.models import Segmenter
from core.runner import run_pipeline
from core.video import VideoWriter, video_info

logic = load_project_module("model-comparison", "logic")

WIDTH, HEIGHT = 320, 240


# -- checkpoints ---------------------------------------------------------------------------


def test_checkpoint_names_and_labels():
    assert logic.sized_checkpoint("yolo26n-seg.pt", "s") == "yolo26s-seg.pt"
    assert logic.sized_checkpoint("yolo26n-seg.pt", "x") == "yolo26x-seg.pt"
    assert logic.sized_checkpoint("yolo26n-seg.pt", "n") == "yolo26n-seg.pt"
    assert logic.sized_checkpoint("yoloe-26n-seg-pf.pt", "s") == "yoloe-26s-seg-pf.pt"
    assert logic.sized_checkpoint("yolo26n-seg.pt", "my-model.pt") == "my-model.pt"
    with pytest.raises(ValueError, match="size"):
        logic.sized_checkpoint("yolo26n-seg.pt", "q")
    with pytest.raises(ValueError, match="size letter"):
        logic.sized_checkpoint("model.pt", "s")
    assert logic.model_size("yolo26m-seg.pt") == "m"
    assert logic.model_size("weights/yolo26x-seg.pt") == "x"
    assert logic.model_size("model.pt") is None
    assert logic.model_label("yolo26s-seg.pt") == "yolo26s (small)"
    assert logic.model_label("yolo26n-seg.pt") == "yolo26n (nano)"
    assert logic.model_label("custom.pt") == "custom"


# -- counting ------------------------------------------------------------------------------


def test_line_count_events_and_directions():
    """Line drawn top to bottom at x=100: moving right is "in" (supervision's convention)."""
    keeper = logic.CountKeeper("line", line=((100, 0), (100, 200)))
    for frame in range(12):
        objects = {1: (40 + 10 * frame, 50, 0),  # crosses to the right on frame 6
                   2: (160 - 10 * frame, 150, 0)}  # crosses to the left on frame 6
        keeper.update(make_detections(objects), frame)
    assert keeper.total == 2
    assert keeper.directions() == {"in": 1, "out": 1}
    assert sorted((e["tracker_id"], e["direction"]) for e in keeper.events()) == [(1, "in"),
                                                                                  (2, "out")]
    assert keeper.counted_ids() == {1, 2}
    assert len(keeper.table) == 2
    with pytest.raises(ValueError):
        logic.CountKeeper("line")
    with pytest.raises(ValueError):
        logic.CountKeeper("distinct")


def gates() -> logic.Gates:
    left = np.array([[0, 0], [40, 0], [40, 240], [0, 240]])
    right = np.array([[280, 0], [320, 0], [320, 240], [280, 240]])
    return logic.Gates(["left", "right"], [left, right])


def test_turning_count_links_a_vehicle_lost_inside_the_junction():
    """A vehicle drives from the left gate to the right one; it is lost in the middle and
    picked up again under a new id close to where it would be. With linking, one movement
    whose vehicle has both ids; without linking, none."""
    def drive(link_seconds: float) -> logic.CountKeeper:
        counter = logic.TurningCounter(gates(), fps=10, min_frames=2, link_seconds=link_seconds,
                                       link_distance=40, min_track_frames=3)
        keeper = logic.CountKeeper("turning", turning=counter, gate_anchor="center")
        for frame in range(30):
            x = 10 + 10 * frame
            if 13 <= frame <= 15:
                objects = {}  # hidden behind something
            else:
                objects = {(1 if frame < 13 else 2): (x, 120, 0)}
            if x > 315:
                objects = {}
            keeper.update(make_detections(objects), frame)
        return keeper

    linked = drive(link_seconds=1.0)
    assert linked.total == 1
    (event,) = linked.events()
    assert event["direction"] == "left->right" and event["tracker_ids"] == [1, 2]
    assert event["frame_index"] == 27  # first frame in the right gate (x = 280)
    assert linked.directions() == {"left->right": 1}
    assert linked.counted_ids() == {1, 2}
    assert drive(link_seconds=0).total == 0


def test_routes_merge_wobbles_and_classify():
    def samples(gates_seen):
        return [logic.Sample(frame, 10.0 * frame, 0.0, gate)
                for frame, gate in enumerate(gates_seen)]

    route = logic.build_route(samples([0, 0, 0, -1, 0, 0, 0, -1, -1, 1, 1, 1]), min_frames=3,
                              merge_frames=2)
    assert [visit.gate for visit in route] == [0, 1], "a short excursion is the same visit"
    movement = logic.classify(route, 0, 11)
    assert movement.complete and (movement.origin, movement.destination) == (0, 1)
    assert movement.exit_frame == 9
    single = logic.build_route(samples([0, 0, 0, -1, -1, -1, -1, -1]), min_frames=3)
    assert logic.classify(single, 0, 7).status == logic.NEVER_LEFT
    assert logic.classify(single, 0, 7, in_progress=True).status == logic.IN_PROGRESS
    assert logic.classify([], 0, 7).status == logic.INSIDE_ONLY


def test_turning_keeper_needs_a_counter():
    with pytest.raises(ValueError):
        logic.CountKeeper("turning")


# -- detections ----------------------------------------------------------------------------


def test_detection_stats():
    stats = logic.DetectionStats()
    stats.add(np.array([0.9, 0.35]))
    stats.add(None)
    stats.add(np.array([0.5, 0.6, 0.45]))
    summary = stats.summary(high=0.5)
    assert summary["frames"] == 3 and summary["detections"] == 5
    assert summary["per_frame_mean"] == pytest.approx(5 / 3, abs=0.01)
    assert summary["per_frame_max"] == 3 and summary["frames_without"] == 1
    assert summary["score_median"] == 0.5
    assert summary["below_high_share"] == pytest.approx(0.4)  # 0.35 and 0.45
    assert sum(summary["histogram"].values()) == 5
    assert summary["histogram"]["0.9-1.0"] == 1
    empty = logic.DetectionStats().summary(high=0.5)
    assert empty["detections"] == 0 and empty["score_median"] is None


# -- event by event ------------------------------------------------------------------------


def test_match_events():
    matched, missing, extra = logic.match_events([10, 50, 90], [12, 95, 200], tolerance=10)
    assert matched == [(10, 12), (90, 95)]
    assert missing == [50] and extra == [200]
    assert logic.match_events([], [5], 3) == ([], [], [5])


def event(tracker_id: int, frame: int, direction: str = "in") -> dict:
    return {"tracker_id": tracker_id, "frame_index": frame, "direction": direction}


def test_compare_events_by_direction():
    reference = [event(1, 10), event(2, 40, "out"), event(3, 80)]
    other = [event(5, 12), event(6, 41, "in"), event(7, 200, "out")]
    result = logic.compare_events(reference, other, tolerance=5, fps=10)
    assert [(m["reference_id"], m["tracker_id"], m["shift_frames"])
            for m in result["matched"]] == [(1, 5, 2)]
    # Same moment, other direction: not the same event.
    assert [(e["tracker_id"], e["direction"]) for e in result["lost"]] == [(2, "out"), (3, "in")]
    assert [(e["tracker_id"], e["time_s"]) for e in result["added"]] == [(6, 4.1), (7, 20.0)]
    same = logic.compare_events(reference, reference, tolerance=1, fps=10)
    assert len(same["matched"]) == 3 and not same["added"] and not same["lost"]


# -- cost ----------------------------------------------------------------------------------


def test_paired_ratio_cancels_load_that_hits_both_models():
    reference = [10.0] * 10
    bigger = [25.0] * 10
    # A busy spell slows both models four-fold on frames 3-6: the ratio does not move.
    for frame in range(3, 7):
        reference[frame] *= 4
        bigger[frame] *= 4
    assert logic.paired_ratio(bigger, reference) == 2.5
    assert logic.paired_ratio(reference, reference) == 1.0
    assert logic.paired_ratio([], []) is None
    with pytest.raises(ValueError):
        logic.paired_ratio([1.0], [1.0, 2.0])
    timing = logic.timing_stats([1.0, 1.0, 1.0, 5.0])
    assert timing["mean_ms"] == 2.0 and timing["median_ms"] == 1.0
    assert logic.timing_stats([])["median_ms"] is None


# -- truth and tables ----------------------------------------------------------------------


def test_truth_and_ranking():
    assert logic.truth_error(18, (17, 20)) == 0
    assert logic.truth_error(16, (17, 20)) == -1
    assert logic.truth_error(23, (17, 20)) == 3
    assert logic.truth_error(5, None) is None
    with pytest.raises(ValueError):
        logic.truth_error(5, (6, 4))
    assert logic.format_truth((8, 8)) == "8" and logic.format_truth((17, 20)) == "17-20"
    rows = [{"name": "n", "error": -2, "ms_model": 10},
            {"name": "s", "error": 0, "ms_model": 20},
            {"name": "m", "error": 0, "ms_model": 40},
            {"name": "x", "error": 2, "ms_model": 90}]
    ranked = logic.rank_rows(rows)
    assert [row["name"] for row in ranked] == ["n", "s", "m", "x"], "order kept"
    assert [row["rank"] for row in ranked] == [3, 1, 2, 4], "same error: the cheaper first"


def result_dict(label, count, directions, vs=None, ms=10.0, ratio=1.0):
    return {"label": label, "weights_mb": 6.7, "count": count, "directions": directions,
            "vs_reference": vs,
            "detections": {"per_frame_mean": 3.0, "score_median": 0.6},
            "ids": 5, "short_ids": 1, "breaks": 0,
            "timing": {"model": {"median_ms": ms, "p95_ms": ms * 1.5}, "ratio": ratio}}


def test_comparison_rows():
    vs = {"matched": [{}], "added": [{}, {}], "lost": []}
    rows = logic.comparison_rows(
        [result_dict("nano", 16, {"in": 10, "out": 6}),
         result_dict("small", 18, {"in": 10, "out": 8}, vs=vs, ms=25, ratio=2.5)],
        truth={"count": (17, 20)})
    assert [(r["model"], r["in"], r["out"], r["error"], r["added"], r["lost"], r["rank"])
            for r in rows] == [("nano", 10, 6, -1, "", "", 2), ("small", 10, 8, 0, 2, 0, 1)]
    assert rows[1]["x_reference"] == 2.5 and rows[0]["by_eye"] == "17-20"
    turning = logic.comparison_rows(
        [result_dict("nano", 3, {"far->left": 2, "left->far": 1}),
         result_dict("small", 2, {"far->left": 1, "side->far": 1}, vs=vs)],
        truth={"count": (3, 3), "directions": {"far->left": (2, 2), "left->far": (1, 1)}},
        kind="turning")
    assert list(turning[0])[3:6] == ["far->left", "left->far", "side->far"]
    assert turning[1]["side->far"] == 1 and turning[0]["side->far"] == 0
    assert "in" not in turning[0]
    no_truth = logic.comparison_rows([result_dict("nano", 4, {"in": 4, "out": 0})])
    assert no_truth[0]["by_eye"] == "-" and no_truth[0]["error"] == ""


def test_benchmark_table_and_chart():
    benchmark = load_project_module("model-comparison", "benchmark")
    clip_rows = {
        "clip-a": [{"model": "nano", "count": 8, "error": 0, "added": "", "lost": "",
                    "ms_model": 10.0, "x_reference": 1.0},
                   {"model": "small", "count": 9, "error": 1, "added": 1, "lost": 0,
                    "ms_model": 22.0, "x_reference": 2.2}],
        "clip-b": [{"model": "nano", "count": 3, "error": -2, "added": "", "lost": "",
                    "ms_model": 12.0, "x_reference": 1.0},
                   {"model": "small", "count": 5, "error": 0, "added": 2, "lost": 0,
                    "ms_model": 30.0, "x_reference": 2.6}],
    }
    rows = logic.benchmark_rows(clip_rows, ["clip-a", "clip-b"])
    assert [(r["model"], r["clip-a"], r["clip-b"], r["abs_error"], r["rank"]) for r in rows] \
        == [("nano", 8, 3, 2, 2), ("small", 9, 5, 1, 1)]
    assert rows[1]["added"] == 3 and rows[1]["x_reference"] == 2.4 and rows[0]["ms_model"] == 11
    chart = benchmark.draw_chart({"clip-a": ({"count": [8, 8]}, clip_rows["clip-a"]),
                                  "clip-b": (None, clip_rows["clip-b"])}, device="cpu")
    assert chart.ndim == 3 and chart.shape[2] == 3 and chart.shape[1] >= 700
    assert (chart != 255).any()


# -- broken tracks (tracker-comparison's measure) -----------------------------------------


def test_probable_breaks():
    table = logic.TrackTable()
    for frame in range(11):  # enters at the left border, lost at x=150
        table.add(frame, [1], np.array([[frame * 14.5 - 5, 90, frame * 14.5 + 15, 110]]))
    for frame in range(14, 30):  # a new id where it would be: a break
        table.add(frame, [2], np.array([[frame * 14.5 - 5, 90, frame * 14.5 + 15, 110]]))
    for frame in range(15, 30):  # mid-frame start far away: not a break
        table.add(frame, [3], np.array([[190, 190, 210, 210]]))
    ends = logic.track_ends(table, 640, 480, last_frame=29, margin=0.02)
    breaks = logic.probable_breaks(table, ends, max_gap_frames=10)
    assert [(b.old_id, b.new_id, b.gap_frames) for b in breaks] == [(1, 2, 4)]
    assert logic.probable_breaks(table, ends, max_gap_frames=3) == []


# -- config and the pipeline end to end ----------------------------------------------------


def test_default_config_and_every_clip_load():
    project = load_project_module("model-comparison", "pipeline")
    path = PROJECTS_DIR / "model-comparison" / "config.yaml"
    config = load_config(path, project.ModelComparisonConfig)
    assert config.source.is_file() and config.output_dir.name == "model-comparison"
    assert config.models == ["n", "s"]
    assert config.checkpoints == ["yolo26n-seg.pt", "yolo26s-seg.pt"]
    assert config.model.weights == "yolo26n-seg.pt", "the reference is the nano model"
    kinds = {}
    for name in config.clips:
        clip = load_config(path, project.ModelComparisonConfig, {"clip": name})
        assert clip.source.is_file(), name
        assert clip.source.parent.name == clip.from_project == name
        assert clip.truth is not None and clip.truth.source
        assert clip.model.weights == "yolo26n-seg.pt"
        low, high = clip.truth.count
        assert 0 < low <= high
        if clip.truth.directions:
            assert sum(lo for lo, _ in clip.truth.directions.values()) <= high
        kinds[name] = clip.count.kind
    assert kinds["turning-counts"] == "turning"
    assert {kind for name, kind in kinds.items() if name != "turning-counts"} == {"line"}
    clip = load_config(path, project.ModelComparisonConfig,
                       {"clip": "conveyor-counting", "models": ["n", "m", "x"],
                        "source": str(config.source)})
    assert clip.checkpoints == ["yolo26n-seg.pt", "yolo26m-seg.pt", "yolo26x-seg.pt"]
    assert clip.truth is None and clip.max_box_area == 0.25
    assert clip.truth_note and "--source" in clip.truth_note
    with pytest.raises(ValueError, match="unknown clip"):
        load_config(path, project.ModelComparisonConfig, {"clip": "nope"})
    with pytest.raises(ValueError, match="twice"):
        load_config(path, project.ModelComparisonConfig, {"models": ["n", "yolo26n-seg.pt"]})


def test_truth_is_dropped_when_the_run_is_not_the_clip_with_its_rule():
    """The count by eye is for the whole clip with its own line or gates."""
    project = load_project_module("model-comparison", "pipeline")
    path = PROJECTS_DIR / "model-comparison" / "config.yaml"

    def load(clip: str, **overrides):
        return load_config(path, project.ModelComparisonConfig, {"clip": clip, **overrides})

    kept = load("vehicle-counting", **{"model.imgsz": 640, "count.line.min_frames": 3})
    assert kept.truth is not None and kept.truth_note is None
    line = kept.clips["vehicle-counting"]["count"]["line"]
    same = load("vehicle-counting", **{"count.line.start": line["start"]})
    assert same.truth is not None
    cut = load("vehicle-counting", max_frames=100)
    assert cut.truth is None and "--max-frames" in cut.truth_note
    moved = load("vehicle-counting", **{"count.line.start": [0.5, 0.1],
                                        "count.line.end": [0.5, 0.9]})
    assert moved.truth is None and "line or gates" in moved.truth_note
    gates = load("turning-counts").count.gates
    fewer = load("turning-counts", **{"count.gates": [g.model_dump() for g in gates[:2]]})
    assert fewer.truth is None and fewer.truth_note
    given = load("vehicle-counting", max_frames=100, truth={"count": [5, 5]})
    assert given.truth.count == (5, 5)


FPS, FRAMES, SIZE = 10, 40, 24


class BlobModel(Segmenter):
    """Every red blob is one object; the "nano" one misses faint (darker) blobs."""

    def __init__(self, config: ModelConfig) -> None:
        self.device = "cpu"
        self.min_red = 200 if "26n" in config.weights else 100
        self.calls = 0

    @property
    def class_names(self) -> dict[int, str]:
        return {0: "person"}

    def predict(self, frame: np.ndarray) -> sv.Detections:
        self.calls += 1
        blue, green, red = (frame[..., i].astype(int) for i in range(3))
        binary = ((red > self.min_red) & (green < 60) & (blue < 60)).astype(np.uint8)
        count, _, stats, _ = cv2.connectedComponentsWithStats(binary)
        boxes = [[x, y, x + w, y + h] for x, y, w, h, area in stats[1:count] if area >= 50]
        if not boxes:
            return sv.Detections.empty()
        return sv.Detections(xyxy=np.array(boxes, dtype=np.float32),
                             confidence=np.full(len(boxes), 0.9, dtype=np.float32),
                             class_id=np.zeros(len(boxes), dtype=int))


def write_video(path: Path) -> None:
    """Three squares cross the vertical line x=160: two bright ones (one each way) and a
    faint one going right, which only the "small" model sees."""
    with VideoWriter(path, fps=FPS, crf=10) as writer:
        for frame in range(FRAMES):
            image = np.full((HEIGHT, WIDTH, 3), 40, dtype=np.uint8)
            for x, y, red in ((20 + 8 * frame, 50, 255), (300 - 7 * frame, 120, 255),
                              (10 + 9 * frame, 190, 150)):
                half = SIZE // 2
                cv2.rectangle(image, (round(x) - half, y - half), (round(x) + half, y + half),
                              (0, 0, red), -1)
            writer.write(image)


def test_pipeline_compares_models_on_the_same_frames(tmp_path: Path):
    project = load_project_module("model-comparison", "pipeline")
    source = tmp_path / "walk.mp4"
    write_video(source)
    config = project.ModelComparisonConfig(
        source=source, output_dir=tmp_path / "out", models=["n", "s"], warmup=2,
        model=ModelConfig(weights="blob26n-seg.pt"),
        tracker=TrackerConfig(track_activation_threshold=0.5),
        count={"line": {"start": (0.5, 0.0), "end": (0.5, 1.0)}},
        truth={"count": (3, 3), "directions": {"in": (2, 2), "out": (1, 1)}, "source": "drawn"},
    )
    built = []

    def factory(model_config: ModelConfig) -> Segmenter:
        built.append(model_config.weights)
        return BlobModel(model_config)

    pipeline = project.ModelComparisonPipeline(config, factory=factory)
    assert built == ["blob26n-seg.pt", "blob26s-seg.pt"]
    result = run_pipeline(pipeline, source, config.output_dir, stem="walk")

    assert result.frames == FRAMES
    assert all(run.segmenter.calls == FRAMES + 2 for run in pipeline.runs), "warm-up + frames"
    nano, small = result.table
    assert nano["model"] == "blob26n (nano)" and small["model"] == "blob26s (small)"
    assert (nano["count"], nano["in"], nano["out"]) == (2, 1, 1)
    assert (small["count"], small["in"], small["out"]) == (3, 2, 1)
    assert (nano["error"], small["error"]) == (-1, 0)
    assert (small["added"], small["lost"]) == (1, 0) and nano["added"] == ""
    assert (small["rank"], nano["rank"]) == (1, 2)
    assert nano["x_reference"] == 1.0 and small["x_reference"] > 0
    assert small["det_per_frame"] > nano["det_per_frame"]

    summary = json.loads(result.summary_path.read_text(encoding="utf-8"))
    assert summary["reference"] == "blob26n-seg.pt" and summary["device"] == "cpu"
    models = {m["weights"]: m for m in summary["models"]}
    added = models["blob26s-seg.pt"]["vs_reference"]["added"]
    assert [(e["direction"], e["time_s"]) for e in added] == [("in", 1.7)]  # x=160 at 1.7 s
    assert len(models["blob26s-seg.pt"]["vs_reference"]["matched"]) == 2
    assert models["blob26n-seg.pt"]["vs_reference"] is None
    assert len(models["blob26n-seg.pt"]["timing"]["model"]) == 3
    with result.extras["events"].open(encoding="utf-8", newline="") as handle:
        events = list(csv.DictReader(handle))
    assert sorted(row["status"] for row in events) == ["added", "matched", "matched",
                                                       "reference", "reference"]
    annotated = video_info(result.video_path)
    assert (annotated.width, annotated.height) == (2 * WIDTH // 2, HEIGHT // 2)
    assert annotated.total_frames == FRAMES


def test_pipeline_counts_turning_movements(tmp_path: Path):
    """Gates at the left and right edges: the two squares going right complete left -> right,
    the one going left right -> left. All three are bright here, so both models agree."""
    project = load_project_module("model-comparison", "pipeline")
    source = tmp_path / "junction.mp4"
    with VideoWriter(source, fps=FPS, crf=10) as writer:
        for frame in range(FRAMES):
            image = np.full((HEIGHT, WIDTH, 3), 40, dtype=np.uint8)
            for x, y in ((20 + 8 * frame, 50), (300 - 7 * frame, 120), (10 + 8 * frame, 190)):
                cv2.rectangle(image, (round(x) - 12, y - 12), (round(x) + 12, y + 12),
                              (0, 0, 255), -1)
            writer.write(image)
    config = project.ModelComparisonConfig(
        source=source, output_dir=tmp_path / "out", models=["n", "s"], warmup=0,
        model=ModelConfig(weights="blob26n-seg.pt"),
        count={"gates": [{"name": "left", "points": [[0, 0], [0.2, 0], [0.2, 1], [0, 1]]},
                         {"name": "right", "points": [[0.8, 0], [1, 0], [1, 1], [0.8, 1]]}],
               "turning": {"anchor": "center", "min_frames": 2, "min_track_seconds": 0.3}},
        truth={"count": (3, 3), "source": "drawn"},
    )
    pipeline = project.ModelComparisonPipeline(config, factory=BlobModel)
    result = run_pipeline(pipeline, source, config.output_dir, stem="junction")
    for row in result.table:
        assert row["count"] == 3 and row["left->right"] == 2 and row["right->left"] == 1
        assert "in" not in row
    assert result.table[1]["added"] == 0 and result.table[1]["lost"] == 0
