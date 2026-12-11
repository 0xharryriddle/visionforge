"""Tracker comparison: the tracker wrappers, the model-free measures, and the pipeline end to end.

No weights and no sample video: the wrappers are checked on synthetic moving boxes, the
measures on hand-made track tables, and the pipeline on a synthetic video with a
connected-components "segmenter" standing in for YOLO.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import supervision as sv
from conftest import PROJECTS_DIR, load_project_module

from core.config import ModelConfig, TrackerConfig, load_config
from core.models import Segmenter, register_backend
from core.runner import run_pipeline
from core.tracking import Tracker
from core.video import VideoWriter, video_info

logic = load_project_module("tracker-comparison", "logic")
zoo = load_project_module("tracker-comparison", "zoo")

WIDTH, HEIGHT = 320, 240


# -- synthetic moving boxes -----------------------------------------------------------------


def moving_objects(frame: int) -> list[tuple[int, float, float]]:
    """``(object, centre x, centre y)``: three objects on straight paths, well apart."""
    return [(0, 30 + 6 * frame, 50), (1, 290 - 5 * frame, 120), (2, 160, 30 + 4 * frame)]


def detections_for(frame: int, shuffle: bool = True) -> sv.Detections:
    """Boxes with masks, confidences, classes and a per-object tag, in a shuffled order."""
    objects = moving_objects(frame)
    order = np.random.default_rng(frame).permutation(len(objects)) if shuffle \
        else np.arange(len(objects))
    boxes, masks, tags = [], [], []
    for index in order:
        obj, x, y = objects[index]
        half = 12 + 2 * obj  # sizes differ, so a mask tells which object it belongs to
        boxes.append([x - half, y - half, x + half, y + half])
        mask = np.zeros((HEIGHT, WIDTH), dtype=bool)
        mask[int(y - half):int(y + half), int(x - half):int(x + half)] = True
        masks.append(mask)
        tags.append(f"object-{obj}")
    return sv.Detections(
        xyxy=np.array(boxes, dtype=np.float32),
        mask=np.array(masks),
        confidence=np.full(len(boxes), 0.9, dtype=np.float32),
        class_id=np.array([obj % 2 for obj, _, _ in (objects[i] for i in order)]),
        data={"tag": np.array(tags)},
    )


@pytest.mark.parametrize("kind", zoo.KINDS)
@pytest.mark.parametrize("settings", ["matched", "defaults"])
def test_every_wrapper_returns_ids_aligned_with_its_input(kind, settings):
    tracker = zoo.ComparedTracker(kind, fps=10, settings=settings, config=TrackerConfig())
    blank = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    ids_per_object: dict[str, set[int]] = {}
    for frame in range(20):
        detections = detections_for(frame)
        before = detections.xyxy.copy()
        tracked = tracker.update(detections, blank)
        assert np.array_equal(detections.xyxy, before), "the input is not modified"
        assert detections.tracker_id is None
        assert tracker.last_ms >= 0
        if frame >= 3:
            assert len(tracked) == 3, f"{kind}: all three objects tracked by frame {frame}"
        assert (tracked.tracker_id >= 0).all()
        for row in range(len(tracked)):
            # Each returned row is a row of the input: box, mask and data stay together.
            source = int(np.flatnonzero(detections.data["tag"] == tracked.data["tag"][row])[0])
            assert np.array_equal(tracked.xyxy[row], detections.xyxy[source])
            assert np.array_equal(tracked.mask[row], detections.mask[source])
            assert tracked.confidence[row] == detections.confidence[source]
            ids_per_object.setdefault(tracked.data["tag"][row], set()).add(
                int(tracked.tracker_id[row]))
    assert len(ids_per_object) == 3
    assert all(len(ids) == 1 for ids in ids_per_object.values()), ids_per_object
    assert len({next(iter(ids)) for ids in ids_per_object.values()}) == 3, "distinct ids"


@pytest.mark.parametrize("kind", zoo.KINDS)
def test_empty_frames_keep_the_data_keys_and_age_the_tracks(kind):
    tracker = zoo.ComparedTracker(kind, fps=10)
    blank = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    for frame in range(5):
        tracker.update(detections_for(frame), blank)
    empty = detections_for(0)[np.zeros(3, dtype=bool)]
    result = tracker.update(empty, blank)
    assert len(result) == 0 and "tag" in result.data and result.tracker_id is not None
    tracker.reset()
    assert len(tracker.update(sv.Detections.empty(), blank)) == 0


def test_matched_bytetrack_wrapper_gives_the_same_ids_as_the_core_tracker():
    config = TrackerConfig(track_activation_threshold=0.4, lost_track_buffer=10)
    wrapper = zoo.ComparedTracker("bytetrack", fps=10, settings="matched", config=config)
    core_tracker = Tracker(10, config)
    for frame in range(25):
        detections = detections_for(frame)
        if frame in (8, 9):  # object 1 disappears for two frames
            detections = detections[detections.data["tag"] != "object-1"]
        mine, theirs = wrapper.update(detections), core_tracker.update(detections)
        assert dict(zip(mine.data["tag"], mine.tracker_id, strict=True)) == \
            dict(zip(theirs.data["tag"], theirs.tracker_id, strict=True))


def test_parameter_mapping():
    config = TrackerConfig(track_activation_threshold=0.3, high_conf_det_threshold=0.45,
                           lost_track_buffer=60, minimum_consecutive_frames=3,
                           minimum_iou_threshold=0.25)
    assert zoo.tracker_kwargs("botsort", 25, "defaults", config) == {"frame_rate": 25.0}
    bytetrack = zoo.tracker_kwargs("bytetrack", 30, "matched", config)
    assert bytetrack == {"frame_rate": 30.0, "lost_track_buffer": 60,
                         "minimum_consecutive_frames": 3, "track_activation_threshold": 0.3,
                         "high_conf_det_threshold": 0.45, "minimum_iou_threshold": 0.25}
    sort = zoo.tracker_kwargs("sort", 30, "matched", config)
    assert "high_conf_det_threshold" not in sort and sort["track_activation_threshold"] == 0.3
    # OC-SORT has no activation threshold: its high/low split is the activation.
    ocsort = zoo.tracker_kwargs("ocsort", 30, "matched", config)
    assert ocsort["high_conf_det_threshold"] == 0.3 and ocsort["minimum_iou_threshold"] == 0.25
    for kind in ("botsort", "cbiou", "mcbyte"):
        kwargs = zoo.tracker_kwargs(kind, 30, "matched", config)
        assert kwargs["instant_first_frame_activation"] is False
        assert "minimum_iou_threshold" not in kwargs  # fused IoU x score: no counterpart
        assert zoo.MAPPINGS[kind].no_counterpart
    for kind in zoo.KINDS:  # every mapped name is a real constructor argument
        for settings in ("matched", "defaults"):
            zoo.tracker_class(kind)(**zoo.tracker_kwargs(kind, 30, settings, config))
        assert zoo.library_defaults(kind)["lost_track_buffer"] == 30
    with pytest.raises(ValueError, match="Unknown tracker"):
        zoo.tracker_kwargs("deepsort", 30, "matched")
    with pytest.raises(ValueError, match="settings"):
        zoo.tracker_kwargs("sort", 30, "tuned")


def test_only_the_cmc_trackers_take_the_frame():
    uses = {kind: zoo.ComparedTracker(kind, fps=30).uses_frame for kind in zoo.KINDS}
    assert uses == {"bytetrack": False, "sort": False, "ocsort": False, "botsort": True,
                    "cbiou": False, "mcbyte": True}


# -- counting ----------------------------------------------------------------------------


def tracked(rows: list[tuple[int, float, float]], size: float = 20.0) -> sv.Detections:
    """Tracked detections from ``(tracker_id, centre x, centre y)``."""
    if not rows:
        return sv.Detections.empty()
    centres = np.array([(x, y) for _, x, y in rows], dtype=float)
    half = size / 2
    return sv.Detections(xyxy=np.hstack([centres - half, centres + half]).astype(np.float32),
                         confidence=np.full(len(rows), 0.9, dtype=np.float32),
                         class_id=np.zeros(len(rows), dtype=int),
                         tracker_id=np.array([tid for tid, _, _ in rows], dtype=int))


def test_line_count_per_tracker_depends_on_the_ids():
    """One object crosses a vertical line at x=100. Tracker A keeps its id; tracker B loses
    it just before the line and re-finds it after under a new id (no count); tracker C
    switches ids on the line and the new id wobbles back over it (counted twice)."""
    line = ((100, 0), (100, 200))
    xs = [35 + 10 * frame for frame in range(13)]  # 35 ... 155: crosses on frame 7
    keepers = {name: logic.CountKeeper("line", line=line) for name in "ABC"}
    for frame, x in enumerate(xs):
        keepers["A"].update(tracked([(1, x, 100)]), frame)
        if x < 90:
            keepers["B"].update(tracked([(1, x, 100)]), frame)
        elif x > 110:
            keepers["B"].update(tracked([(2, x, 100)]), frame)
        else:
            keepers["B"].update(tracked([]), frame)
        c_x = x if frame != 8 else 95  # id 1 crosses on frame 7, then id 2 starts back at 95
        keepers["C"].update(tracked([(1 if frame <= 7 else 2, c_x, 100)]), frame)
    assert keepers["A"].total == 1
    assert keepers["B"].total == 0
    assert keepers["C"].total == 2
    # Line drawn top to bottom: moving right is "in" (supervision's convention).
    assert keepers["A"].directions == {"in": 1, "out": 0}
    assert keepers["A"].events() == [{"tracker_id": 1, "frame_index": 7, "direction": "in"}]
    with pytest.raises(ValueError):
        logic.CountKeeper("line")


def test_gate_visits_and_movements():
    assert logic.gate_visits([-1, 0, 0, 0, -1, 1, 1, 1], min_frames=3) == [0, 1]
    assert logic.gate_visits([0, 0, 0, -1, 0, 0, 0], min_frames=3) == [0], "a wobble"
    assert logic.gate_visits([0, 0, 1, 1, 1], min_frames=3) == [1], "too short in gate 0"
    assert logic.gate_visits([], min_frames=1) == []

    left = np.array([[0, 0], [40, 0], [40, 200], [0, 200]])
    right = np.array([[160, 0], [200, 0], [200, 200], [160, 200]])
    keeper = logic.CountKeeper("gates", gates=[left, right], gate_anchor="center",
                               gate_min_frames=2)
    for frame in range(20):
        x = 10 + 10 * frame  # id 1 drives from the left gate to the right gate
        rows = [(1, x, 100)]
        if frame < 6:  # id 2 starts in the left gate, then is lost mid-way
            rows.append((2, 15 + 5 * frame, 150))
        if frame >= 12:  # id 3 appears mid-way and reaches the right gate
            rows.append((3, 100 + 8 * (frame - 12), 150))
        keeper.update(tracked(rows), frame)
    assert keeper.completed() == {1: (0, 1)}
    assert keeper.total == 1
    assert logic.movements(keeper.table, [left, right], anchor="center", min_frames=2) == \
        {1: (0, 1)}
    assert logic.gate_index((20, 100), [left, right]) == 0
    assert logic.gate_index((100, 100), [left, right]) == -1


def test_distinct_ids_ignore_flicker():
    keeper = logic.CountKeeper("distinct", distinct_min_frames=3)
    for frame in range(6):
        rows = [(1, 50, 50), (2, 150, 50)]
        if frame == 2:
            rows.append((3, 100, 100))  # one-frame flicker
        keeper.update(tracked(rows), frame)
    assert keeper.total == 2
    assert [event["tracker_id"] for event in keeper.events()] == [1, 2]


# -- broken tracks -----------------------------------------------------------------------


def build_table(tracks: dict[int, list[tuple[int, float, float]]], size: float = 20.0):
    table = logic.TrackTable()
    events = sorted((frame, tid, x, y) for tid, rows in tracks.items() for frame, x, y in rows)
    half = size / 2
    for frame, tid, x, y in events:
        table.add(frame, [tid], np.array([[x - half, y - half, x + half, y + half]]))
    return table


def test_mid_frame_starts_and_probable_breaks():
    tracks = {
        # Enters at the left border, walks right, is lost at x=150 (frame 10) ...
        1: [(f, 5 + 14.5 * f, 100) for f in range(11)],
        # ... and a new id picks it up 3 frames later where it would be: a break.
        2: [(f, 5 + 14.5 * f, 100) for f in range(14, 30)],
        # Starts mid-frame far from any lost track: a mid-frame start, not a break.
        3: [(f, 200, 200) for f in range(15, 30)],
        # Starts mid-frame inside the entry zone (top band): neither.
        4: [(f, 300, 20) for f in range(15, 30)],
        # Present from the first frame: never a mid-frame start.
        5: [(f, 250, 120) for f in range(0, 30)],
    }
    table = build_table(tracks)
    zone = np.array([[0, 0], [640, 0], [640, 40], [0, 40]])
    ends = {end.tracker_id: end for end in logic.track_ends(
        table, 640, 480, last_frame=29, entry_zones=[zone], margin=0.02)}
    assert not ends[1].mid_start and ends[1].mid_end
    assert ends[2].mid_start and not ends[2].mid_end  # lives to the last frame
    assert ends[3].mid_start
    assert not ends[4].mid_start, "entry zone"
    assert not ends[5].mid_start
    breaks = logic.probable_breaks(table, list(ends.values()), max_gap_frames=10)
    assert [(b.old_id, b.new_id, b.gap_frames, b.frame_index) for b in breaks] == \
        [(1, 2, 4, 14)]
    assert breaks[0].distance < 0.1
    # Too long a gap: no break.
    assert logic.probable_breaks(table, list(ends.values()), max_gap_frames=3) == []
    assert logic.touches_border((0, 10, 20, 30), 640, 480, 0.02)
    assert not logic.touches_border((100, 100, 120, 120), 640, 480, 0.02)


def test_summaries_truth_and_ranking():
    assert logic.length_stats([])["tracks"] == 0
    stats = logic.length_stats([1, 2, 3, 4, 10])
    assert (stats["tracks"], stats["median"], stats["max"], stats["mean"]) == (5, 3.0, 10.0, 4.0)
    timing = logic.timing_stats([1.0, 1.0, 1.0, 5.0])
    assert timing["mean_ms"] == 2.0 and timing["median_ms"] == 1.0
    assert logic.timing_stats([])["mean_ms"] is None

    assert logic.truth_error(18, (17, 20)) == 0
    assert logic.truth_error(16, (17, 20)) == -1
    assert logic.truth_error(23, (17, 20)) == 3
    assert logic.truth_error(5, None) is None
    with pytest.raises(ValueError):
        logic.truth_error(5, (6, 4))
    assert logic.format_truth((8, 8)) == "8" and logic.format_truth((17, 20)) == "17-20"

    rows = [{"name": "a", "error": -1, "breaks": 3, "ids": 10},
            {"name": "b", "error": 0, "breaks": 9, "ids": 40},
            {"name": "c", "error": 1, "breaks": 3, "ids": 10},
            {"name": "d", "error": None, "breaks": 0, "ids": 1},
            {"name": "e", "error": -5, "breaks": 0, "ids": 1}]
    ranked = logic.rank_rows(rows)
    assert [row["name"] for row in ranked] == ["a", "b", "c", "d", "e"], "order kept"
    assert [row["rank"] for row in ranked] == [2, 1, 2, 5, 4]


def test_match_events():
    matched, missing, extra = logic.match_events([10, 50, 90], [12, 95, 200], tolerance=10)
    assert matched == [(10, 12), (90, 95)]
    assert missing == [50] and extra == [200]
    assert logic.match_events([], [5], 3) == ([], [], [5])


def test_unmatched_events_keep_two_events_of_one_frame_apart():
    two = [{"tracker_id": 4, "frame_index": 100}, {"tracker_id": 7, "frame_index": 100}]
    missing, extra = logic.unmatched_events(two, [], tolerance=5)
    assert [e["tracker_id"] for e in missing] == [4, 7] and extra == []
    # One of the two is matched: the other one is the missing event, not the first again.
    missing, extra = logic.unmatched_events(two, [{"tracker_id": 1, "frame_index": 101}], 5)
    assert [e["tracker_id"] for e in missing] == [7] and extra == []
    missing, extra = logic.unmatched_events([], two, 5)
    assert missing == [] and [e["tracker_id"] for e in extra] == [4, 7]


def test_benchmark_table_and_chart():
    benchmark = load_project_module("tracker-comparison", "benchmark")
    results = {
        "clip-a": [{"tracker": "ByteTrack", "settings": "matched", "count": 8, "error": 0,
                    "breaks": 1, "ids": 10},
                   {"tracker": "SORT", "settings": "matched", "count": 10, "error": 2,
                    "breaks": 4, "ids": 14}],
        "clip-b": [{"tracker": "ByteTrack", "settings": "matched", "count": 3, "error": -1,
                    "breaks": 0, "ids": 4},
                   {"tracker": "SORT", "settings": "matched", "count": 4, "error": 0,
                    "breaks": 2, "ids": 6}],
    }
    rows = logic.benchmark_rows(results, ["clip-a", "clip-b"])
    assert [(r["tracker"], r["clip-a"], r["clip-b"], r["abs_error"], r["rank"]) for r in rows] \
        == [("ByteTrack", 8, 3, 1, 1), ("SORT", 10, 4, 2, 2)]
    assert rows[1]["breaks"] == 6 and rows[1]["ids"] == 20
    chart = benchmark.draw_chart({
        "clip-a": ({"count": [8, 8]}, results["clip-a"]),
        "clip-b": (None, results["clip-b"]),
    })
    assert chart.ndim == 3 and chart.shape[2] == 3 and chart.shape[1] >= 800
    assert (chart != 255).any()


# -- config and the pipeline end to end ----------------------------------------------------


def test_default_config_and_every_clip_load():
    project = load_project_module("tracker-comparison", "pipeline")
    path = PROJECTS_DIR / "tracker-comparison" / "config.yaml"
    config = load_config(path, project.TrackerComparisonConfig)
    assert config.clip == "footfall-heatmap" and config.source.is_file()
    assert config.output_dir.name == "tracker-comparison"
    assert config.trackers == list(zoo.KINDS)
    assert config.truth is not None and config.count.kind == "line"
    assert config.model.weights == "yolo26n-seg.pt"
    kinds = {}
    for name in config.clips:
        clip = load_config(path, project.TrackerComparisonConfig, {"clip": name})
        assert clip.source.is_file(), name
        assert clip.source.parent.name == clip.from_project == name
        assert clip.truth is not None and clip.truth.source
        low, high = clip.truth.count
        assert 0 < low <= high
        kinds[name] = clip.count.kind
    assert kinds["turning-counts"] == "gates" and kinds["fruit-counting"] == "distinct"
    # Overrides land on top of the clip; another source drops the clip's truth.
    clip = load_config(path, project.TrackerComparisonConfig,
                       {"clip": "conveyor-counting", "model.imgsz": 640,
                        "source": str(config.source)})
    assert clip.model.imgsz == 640 and clip.model.classes == ["suitcase"]
    assert clip.truth is None and clip.max_box_area == 0.25
    assert clip.truth_note and "--source" in clip.truth_note
    with pytest.raises(ValueError, match="unknown clip"):
        load_config(path, project.TrackerComparisonConfig, {"clip": "nope"})
    with pytest.raises(ValueError, match="grid"):
        load_config(path, project.TrackerComparisonConfig,
                    {"settings": ["defaults"], "grid": "matched"})


def test_truth_is_dropped_when_the_run_is_not_the_clip_with_its_rule():
    """The count by eye is for the whole clip with its own line or gates."""
    from core.config import NULL
    project = load_project_module("tracker-comparison", "pipeline")
    path = PROJECTS_DIR / "tracker-comparison" / "config.yaml"

    def load(clip: str, **overrides):
        return load_config(path, project.TrackerComparisonConfig, {"clip": clip, **overrides})

    kept = load("vehicle-counting", **{"model.imgsz": 640})
    assert kept.truth is not None and kept.truth_note is None
    # The clip's own line given again, or a line parameter that does not move it: kept.
    line = kept.clips["vehicle-counting"]["count"]["line"]
    assert load("vehicle-counting", **{"count.line": {"start": line["start"],
                                                      "end": line["end"]}}).truth is not None
    assert load("vehicle-counting", **{"count.line.min_frames": 3}).truth is not None
    cases = {
        "--max-frames": load("vehicle-counting", max_frames=100),
        "line": load("vehicle-counting",
                     **{"count.line": {"start": [0.5, 0.1], "end": [0.5, 0.9]}}),
        "gates": load("footfall-heatmap", **{"count.line": NULL, "count.gates": NULL}),
        "turning": load("turning-counts", **{"count.gates": NULL}),
    }
    for name, config in cases.items():
        assert config.truth is None and config.truth_note, name
    assert "--max-frames" in cases["--max-frames"].truth_note
    assert cases["gates"].count.kind == "distinct"
    # fruit-counting counts distinct ids already: --no-line changes nothing, truth kept.
    fruit = load("fruit-counting", **{"count.line": NULL, "count.gates": NULL})
    assert fruit.truth is not None and fruit.truth_note is None
    # A truth given with the overrides is the user's: kept.
    given = load("vehicle-counting", max_frames=100, truth={"count": [5, 5]})
    assert given.truth.count == (5, 5)


FPS, FRAMES, SIZE = 10, 40, 24


@register_backend("fake-tracker-comparison-blobs")
class BlobSegmenter(Segmenter):
    """Every red blob is one object: connected components of a colour threshold."""

    def __init__(self, config: ModelConfig) -> None:
        self.device = "cpu"

    @property
    def class_names(self) -> dict[int, str]:
        return {0: "person"}

    def predict(self, frame: np.ndarray) -> sv.Detections:
        blue, green, red = (frame[..., i].astype(int) for i in range(3))
        binary = ((red > 150) & (green < 100) & (blue < 100)).astype(np.uint8)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(binary)
        boxes, masks = [], []
        for label in range(1, count):
            x, y, w, h, area = stats[label]
            if area >= 50:
                boxes.append([x, y, x + w, y + h])
                masks.append(labels == label)
        if not boxes:
            return sv.Detections.empty()
        return sv.Detections(xyxy=np.array(boxes, dtype=np.float32), mask=np.array(masks),
                             confidence=np.full(len(boxes), 0.9, dtype=np.float32),
                             class_id=np.zeros(len(boxes), dtype=int))


def write_video(path: Path) -> None:
    """Three squares cross the vertical line x=160 (two going right, one going left), on a
    still, textured grey background: BoT-SORT's camera-motion estimate needs static corners."""
    background = np.random.default_rng(0).integers(0, 90, (HEIGHT // 8, WIDTH // 8, 1))
    background = np.repeat(cv2.resize(background.astype(np.uint8), (WIDTH, HEIGHT),
                                      interpolation=cv2.INTER_NEAREST)[..., None], 3, axis=2)
    with VideoWriter(path, fps=FPS, crf=18) as writer:
        for frame in range(FRAMES):
            image = background.copy()
            for x, y in ((20 + 8 * frame, 50), (300 - 7 * frame, 120), (10 + 9 * frame, 190)):
                half = SIZE // 2
                cv2.rectangle(image, (round(x) - half, y - half), (round(x) + half, y + half),
                              (0, 0, 255), -1)
            writer.write(image)


def test_pipeline_compares_all_trackers_on_the_same_detections(tmp_path: Path):
    project = load_project_module("tracker-comparison", "pipeline")
    source = tmp_path / "walk.mp4"
    write_video(source)
    config = project.TrackerComparisonConfig(
        source=source, output_dir=tmp_path / "out",
        model=ModelConfig(backend="fake-tracker-comparison-blobs"),
        tracker=TrackerConfig(track_activation_threshold=0.5),
        count={"line": {"start": (0.5, 0.0), "end": (0.5, 1.0)}},
        truth={"count": (3, 3), "source": "drawn"},
    )
    result = run_pipeline(project.TrackerComparisonPipeline(config), source, config.output_dir,
                          stem="walk")

    assert result.frames == FRAMES
    rows = result.table
    assert len(rows) == 2 * len(zoo.KINDS)
    assert {(row["tracker"], row["settings"]) for row in rows} == {
        (zoo.LABELS[kind], settings) for kind in zoo.KINDS for settings in ("matched",
                                                                           "defaults")}
    for row in rows:
        assert row["count"] == 3, row
        assert (row["in"], row["out"]) == (2, 1)
        assert row["error"] == 0 and row["ids"] == 3 and row["breaks"] == 0
        assert row["rank"] == 1
    summary = json.loads(result.summary_path.read_text(encoding="utf-8"))
    assert summary["truth"]["count"] == [3, 3]
    assert len(summary["runs"]) == 12
    botsort = next(run for run in summary["runs"]
                   if run["tracker"] == "botsort" and run["settings"] == "matched")
    assert botsort["uses_frame"] and botsort["parameters"]["track_activation_threshold"] == 0.5
    assert botsort["timing"]["mean_ms"] >= 0
    assert summary["disagreements"] == {}
    with result.table_path.open(encoding="utf-8", newline="") as handle:
        header = next(csv.reader(handle))
    assert header[:4] == ["tracker", "settings", "count", "in"] and header[-1] == "rank"
    with result.extras["tracks"].open(encoding="utf-8", newline="") as handle:
        tracks = list(csv.DictReader(handle))
    assert len(tracks) == 12 * 3
    annotated = video_info(result.video_path)
    # Six tiles of half the frame, three per row.
    assert (annotated.width, annotated.height) == (3 * WIDTH // 2, 2 * HEIGHT // 2)
    assert annotated.total_frames == FRAMES


def test_pipeline_without_a_line_counts_distinct_ids(tmp_path: Path):
    project = load_project_module("tracker-comparison", "pipeline")
    source = tmp_path / "walk.mp4"
    write_video(source)
    config = project.TrackerComparisonConfig(
        source=source, output_dir=tmp_path / "out",
        model=ModelConfig(backend="fake-tracker-comparison-blobs"),
        trackers=["bytetrack", "sort"], settings=["matched"],
    )
    result = run_pipeline(project.TrackerComparisonPipeline(config), source, config.output_dir,
                          max_frames=15)
    assert [row["count"] for row in result.table] == [3, 3]
    assert all(row["by_eye"] == "-" and row["error"] == "" for row in result.table)
    assert video_info(result.video_path).width == 2 * WIDTH // 2  # two tiles in one row


def test_reference_falls_back_to_the_first_tracker(tmp_path: Path, capsys):
    project = load_project_module("tracker-comparison", "pipeline")
    source = tmp_path / "walk.mp4"
    write_video(source)
    config = project.TrackerComparisonConfig(
        source=source, output_dir=tmp_path / "out",
        model=ModelConfig(backend="fake-tracker-comparison-blobs"),
        trackers=["sort", "ocsort"], settings=["matched"],
        count={"line": {"start": (0.5, 0.0), "end": (0.5, 1.0)}},
    )
    pipeline = project.TrackerComparisonPipeline(config)
    assert pipeline.reference == "sort" and "bytetrack" in pipeline.reference_note
    result = run_pipeline(pipeline, source, config.output_dir, stem="walk")
    summary = json.loads(result.summary_path.read_text(encoding="utf-8"))
    assert summary["reference"] == "sort" and summary["reference_note"]
    # The other tracker is compared with SORT: a crossing SORT lacks shows up as extra.
    sort_run = next(run for run in pipeline.runs if run.kind == "sort")
    dropped = sort_run.keeper.counter.events.pop()
    del pipeline._cache  # recompute the results without that crossing
    report = pipeline.disagreements()
    key = f"extra_{dropped.direction}"
    assert dropped.tracker_id is not None and report["ocsort/matched"][key]
    with_bytetrack = project.TrackerComparisonPipeline(
        config.model_copy(update={"trackers": ["sort", "bytetrack"]}))
    assert with_bytetrack.reference == "bytetrack" and with_bytetrack.reference_note is None
