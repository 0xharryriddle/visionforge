"""Re-identification linking: the decisions in logic.py, the encoder's pre-processing, and the
two-pass pipeline end to end.

No weights and no sample video: the logic is checked on hand-made tracks and embeddings, the
pipeline on a synthetic video with a colour-blob "segmenter" standing in for YOLO and a fake
encoder (the mean colour of the crop) standing in for the ReID network.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
import supervision as sv
from conftest import PROJECTS_DIR, load_project_module

from core.config import ModelConfig, TrackerConfig, load_config
from core.models import Segmenter, register_backend
from core.runner import run_pipeline
from core.video import VideoWriter, video_info

logic = load_project_module("reid-linking", "logic")
reid_model = load_project_module("reid-linking", "reid_model")


def table_of(tracks: dict[int, list[tuple[int, float, float]]], size: float = 20.0):
    """TrackTable from ``id -> [(frame, centre x, centre y), ...]`` with square boxes."""
    table = logic.TrackTable()
    rows = sorted((frame, tid, x, y) for tid, obs in tracks.items() for frame, x, y in obs)
    half = size / 2
    for frame, tid, x, y in rows:
        table.add(frame, [tid], np.array([[x - half, y - half, x + half, y + half]]))
    return table


def walk(start_frame: int, end_frame: int, x0: float, y0: float, vx: float = 0.0,
         vy: float = 0.0) -> list[tuple[int, float, float]]:
    """Straight walk, one observation per frame (``x0, y0`` at ``start_frame``)."""
    return [(f, x0 + vx * (f - start_frame), y0 + vy * (f - start_frame))
            for f in range(start_frame, end_frame + 1)]


# -- tracks and crop selection --------------------------------------------------------------


def test_track_table_and_prediction():
    table = table_of({1: walk(0, 9, 100, 50, vx=4), 2: walk(5, 7, 10, 10)})
    assert table.ids == [1, 2] and len(table) == 2 and 1 in table and 3 not in table
    assert (table.first_frame(1), table.last_frame(1)) == (0, 9)
    rows = table.track(1)
    assert rows.shape == (10, 5)
    # Last centre x = 136 at frame 9, 4 px per frame: at frame 14 it would be at x = 156.
    assert np.allclose(logic.predicted_position(rows, 14), [156, 50])
    # A single observation cannot give a velocity: it stays put.
    assert np.allclose(logic.predicted_position(rows[:1], 30), [100, 50])
    assert logic.seconds_to_frames(1.5, 25) == 38 and logic.seconds_to_frames(-1, 25) == 0
    feet = logic.anchors(np.array([[0, 0, 10, 20]]))
    assert np.allclose(feet, [[5, 20]])
    assert np.allclose(logic.anchors(np.array([[0, 0, 10, 20]]), "center"), [[5, 10]])
    with pytest.raises(ValueError):
        logic.anchors(np.zeros((1, 4)), "top")


def test_covered_fraction_counts_other_boxes_only():
    boxes = np.array([[0, 0, 10, 10], [5, 0, 15, 10], [100, 100, 110, 110]], dtype=float)
    covered = logic.covered_fractions(boxes)
    assert np.allclose(covered, [0.5, 0.5, 0.0])
    # Two identical boxes cover each other completely (each skips only itself).
    assert np.allclose(logic.covered_fractions(np.array([[0, 0, 4, 4], [0, 0, 4, 4]])), 1.0)
    # Against a separate list, the box itself (equal coordinates) is skipped.
    others = np.array([[0, 0, 10, 10], [0, 0, 5, 10]], dtype=float)
    assert np.allclose(logic.covered_fractions(boxes[:1], others), [0.5])


def test_crop_quality_rejects_border_occluded_and_unsure_crops():
    frame = (640, 480)
    good, score = logic.crop_quality([100, 100, 150, 300], 0.8, 0.1, frame)
    assert good and score == pytest.approx(200 * 0.8 * 0.9)
    assert not logic.crop_quality([2, 100, 50, 300], 0.8, 0.0, frame)[0]       # at the border
    assert not logic.crop_quality([100, 100, 150, 479], 0.8, 0.0, frame)[0]    # cut at bottom
    assert not logic.crop_quality([100, 100, 150, 300], 0.8, 0.2, frame)[0]    # occluded
    assert not logic.crop_quality([100, 100, 150, 300], 0.3, 0.0, frame)[0]    # unsure
    assert not logic.crop_quality([100, 100, 150, 130], 0.9, 0.0, frame, min_height=40)[0]


def test_crop_selector_keeps_the_best_of_the_first_and_last_window():
    selector = logic.CropSelector(window=3, k=2)
    # Track 7 is seen on frames 0..9 (frame 4 missing); scores grow with the frame, frame 1
    # and frame 8 are not good crops.
    for frame in [0, 1, 2, 3, 5, 6, 7, 8, 9]:
        selector.offer(7, frame, good=frame not in (1, 8), score=float(frame), payload=frame)
    first, last = selector.select(7)
    # First 3 observations: frames 0, 1, 2; frame 1 is not good -> 2 and 0.
    assert [o.payload for o in first] == [2, 0]
    # Last 3 observations: frames 7, 8, 9; frame 8 is not good -> 9 and 7.
    assert [o.payload for o in last] == [9, 7]
    # A side with no good crop gets its least bad ones.
    for frame in range(4):
        selector.offer(3, frame, good=False, score=10.0 - frame, payload=frame)
    assert [o.payload for o in selector.select(3)[0]] == [0, 1]
    assert selector.track_ids == [3, 7]
    assert selector.select(99) == ([], [])
    with pytest.raises(ValueError):
        logic.CropSelector(0)


def test_crop_selector_compact_keeps_the_selection():
    selector = logic.CropSelector(window=5, k=2)
    for frame in range(10):
        selector.offer(1, frame, good=True, score=float(frame % 4), payload=frame)
    before = [o.payload for o in selector.select(1)[1]]
    selector.compact(frame=12, stale_frames=5)      # not stale yet (3 frames unseen)
    assert len(selector._last[1]) == 5
    selector.compact(frame=20, stale_frames=5)
    assert len(selector._last[1]) == 2
    assert [o.payload for o in selector.select(1)[1]] == before == [7, 6]


# -- appearance -----------------------------------------------------------------------------


def test_pool_and_cosine():
    a = np.array([[3.0, 0.0], [0.0, 2.0]])
    pooled = logic.pool(a)
    assert np.allclose(pooled, [2 ** -0.5, 2 ** -0.5])
    assert logic.cosine(np.array([1.0, 0.0]), np.array([5.0, 0.0])) == pytest.approx(1.0)
    assert logic.cosine(np.array([1.0, 0.0]), np.array([0.0, 2.0])) == pytest.approx(0.0)
    assert logic.cosine(np.array([1.0, 1.0]), np.array([-1.0, -1.0])) == pytest.approx(-1.0)
    with pytest.raises(ValueError):
        logic.pool(np.zeros((0, 4)))


# -- candidates and linkers -----------------------------------------------------------------


def broken_tracks():
    """Track 1 walks right and ends at frame 9 (x = 136). Track 2 starts at frame 12 where 1
    would be (x = 148, 2 px lower). Track 3 starts at frame 11 farther away (60 px below);
    track 4 starts at frame 40 (too late); track 5 has 2 observations (flicker)."""
    return table_of({
        1: walk(0, 9, 100, 100, vx=4),
        2: walk(12, 20, 148, 102, vx=4),
        3: walk(11, 20, 144, 160, vx=4),
        4: walk(40, 45, 156, 100),
        5: walk(13, 14, 150, 100),
    })


def test_candidates_apply_the_gap_and_distance_gate():
    table = broken_tracks()
    found = logic.candidates(table, frame_width=640, max_gap_frames=10, max_distance=0.2)
    assert [(c.old, c.new) for c in found] == [(1, 2), (1, 3)]
    by_pair = {(c.old, c.new): c for c in found}
    assert by_pair[1, 2].gap_frames == 3 and by_pair[1, 2].distance == pytest.approx(2 / 640,
                                                                                     abs=1e-4)
    assert by_pair[1, 3].distance == pytest.approx(60 / 640, abs=1e-4)
    near = logic.candidates(table, frame_width=640, max_gap_frames=10, max_distance=0.05)
    assert [(c.old, c.new) for c in near] == [(1, 2)]
    assert logic.candidates(table, frame_width=640, max_gap_frames=1, max_distance=1) == []
    with pytest.raises(ValueError):
        logic.candidates(table, frame_width=0, max_gap_frames=5, max_distance=1)


def test_assignment_is_one_to_one_and_optimal():
    # Greedy (best pair first) would take (1, 10) = 0.9 and leave (2, 11) = 0.1: total 1.0.
    # The optimal one-to-one assignment takes (1, 11) + (2, 10) = 0.8 + 0.85.
    scores = {(1, 10): 0.9, (1, 11): 0.8, (2, 10): 0.85, (2, 11): 0.1}
    assert logic.assign(scores) == [(1, 11), (2, 10)]
    # Minimising (distances): pairs not in the scores are never assigned.
    assert logic.assign({(1, 10): 0.3, (2, 10): 0.1}, maximize=False) == [(2, 10)]
    assert logic.assign({}) == []


def test_motion_links_the_nearest_appearance_links_the_similar():
    cands = [logic.Candidate(1, 2, 3, 0.05), logic.Candidate(1, 3, 2, 0.09),
             logic.Candidate(4, 5, 40, 0.01)]
    motion = logic.link_motion(cands, max_gap_frames=10, max_distance=0.1)
    assert [(link.old, link.new) for link in motion] == [(1, 2)]
    similarity = {(1, 2): 0.2, (1, 3): 0.8, (4, 5): 0.95}
    appearance = logic.link_appearance(cands, similarity, threshold=0.6, max_gap_frames=10,
                                       max_distance=0.1)
    assert [(link.old, link.new, link.similarity) for link in appearance] == [(1, 3, 0.8)]
    # Below the threshold nothing is linked; a pair without a similarity is never linked.
    assert logic.link_appearance(cands, similarity, threshold=0.85, max_gap_frames=10,
                                 max_distance=0.1) == []
    assert logic.link_appearance(cands, {}, threshold=-1, max_gap_frames=50,
                                 max_distance=1) == []


def test_identities_follow_chains_of_links():
    links = [logic.Link(12, 31, 5, 0.01), logic.Link(31, 40, 5, 0.01), logic.Link(2, 3, 1, 0.0)]
    ident = logic.identities([2, 3, 12, 31, 40, 50], links)
    assert ident == {2: 2, 3: 2, 12: 12, 31: 12, 40: 12, 50: 50}
    with pytest.raises(ValueError, match="continues two"):
        logic.identities([1, 2, 3], [logic.Link(1, 3, 1, 0), logic.Link(2, 3, 1, 0)])
    with pytest.raises(ValueError, match="cycle"):
        logic.identities([1, 2], [logic.Link(1, 2, 1, 0), logic.Link(2, 1, 1, 0)])


# -- dwell ----------------------------------------------------------------------------------


def test_visits_follow_zone_dwell_times_rule():
    # Inside zone 0 on frames 0-9, out 10-12 (3 frames, within a grace of 3), in 13-19, out
    # 20-29, in 30-31 (too short: 2 frames < 5).
    inside = [*range(0, 10), *range(13, 20), 30, 31]
    samples = {7: [(f, 0 if f in inside else -1) for f in range(32)]}
    found = logic.visits(samples, grace_frames=3, min_dwell_frames=5, zones=1)
    assert [(v.key, v.zone, v.enter_frame, v.last_frame, v.frames) for v in found] == [
        (7, 0, 0, 19, 20)]
    # With no grace the dropout splits the visit.
    split = logic.visits(samples, grace_frames=2, min_dwell_frames=5, zones=1)
    assert [(v.enter_frame, v.last_frame) for v in split] == [(0, 9), (13, 19)]


def test_linking_merges_visits_and_fills_the_hidden_frames():
    # Track 1 in zone 0 on frames 0-9, hidden 10-24, track 2 in zone 0 on 25-34. A grace of
    # 5 frames does not bridge a 15-frame break: two visitors, two visits.
    samples = {1: [(f, 0) for f in range(10)], 2: [(f, 0) for f in range(25, 35)]}
    rule = {"grace_frames": 5, "min_dwell_frames": 5, "zones": 1}
    before = logic.visits(samples, **rule)
    assert [(v.key, v.frames) for v in before] == [(1, 10), (2, 10)]
    links = [logic.Link(1, 2, 16, 0.01, 0.9)]
    ident = logic.identities([1, 2], links)
    merged = logic.identity_samples(samples, ident, links)
    assert sorted(merged) == [1] and len(merged[1]) == 35
    after = logic.visits(merged, **rule)
    assert [(v.key, v.enter_frame, v.last_frame) for v in after] == [(1, 0, 34)]
    rows = logic.dwell_rows({"none": before, "appearance": after}, ["shop"], fps=10)
    assert rows == [
        {"linker": "none", "zone": "shop", "visitors": 2, "visits": 2, "median_dwell_s": 1.0,
         "mean_dwell_s": 1.0, "max_dwell_s": 1.0, "total_dwell_s": 2.0},
        {"linker": "appearance", "zone": "shop", "visitors": 1, "visits": 1,
         "median_dwell_s": 3.5, "mean_dwell_s": 3.5, "max_dwell_s": 3.5, "total_dwell_s": 3.5},
    ]
    # A link across zones fills nothing.
    across = {1: [(f, 0) for f in range(10)], 2: [(f, 1) for f in range(25, 35)]}
    merged = logic.identity_samples(across, ident, links)
    assert len(merged[1]) == 20
    assert logic.dwell_stats([], 0, 10)["median_dwell_s"] == 0.0


def test_zone_of_points():
    square = np.array([[0, 0], [10, 0], [10, 10], [0, 10]])
    right = square + [20, 0]
    zones = logic.zone_of(np.array([[5, 5], [25, 5], [15, 5], [10, 5]]), [square, right])
    assert zones.tolist() == [0, 1, -1, 0]
    assert logic.zone_of(np.array([[5, 5]]), []).tolist() == [0]


# -- evaluation -----------------------------------------------------------------------------


def test_precision_recall_and_histogram():
    scores = [0.9, 0.8, 0.7, 0.5, 0.3]
    same = [True, False, True, True, False]
    rows = logic.precision_recall(scores, same, [0.75, 0.6, 0.95])
    assert rows[0] == {"threshold": 0.75, "right": 1, "wrong": 1, "precision": 0.5,
                       "recall": 0.333}
    assert rows[1] == {"threshold": 0.6, "right": 2, "wrong": 1, "precision": 0.667,
                       "recall": 0.667}
    assert rows[2]["precision"] is None
    with pytest.raises(ValueError):
        logic.precision_recall([0.1], [True, False], [0.5])
    assert logic.histogram([0.1, 0.15, 0.9, 1.0], [0.0, 0.5, 1.0]) == [2, 2]
    assert logic.describe([]) == {"n": 0, "min": None, "median": None, "max": None}
    assert logic.describe([0.2, 0.4, 0.9]) == {"n": 3, "min": 0.2, "median": 0.4, "max": 0.9}
    assert logic.key_of((31, 12)) == "31->12"


# -- encoder pre-processing (no network) ----------------------------------------------------


def test_crop_follows_ultralytics_save_one_box_geometry():
    # 100 x 200 box centred at (150, 200): widened to 112 x 214 and clipped to the frame.
    assert reid_model.crop_box(np.array([100, 100, 200, 300]), (640, 480)) == (94, 93, 206, 307)
    assert reid_model.crop_box(np.array([0, 0, 50, 50]), (40, 40)) == (0, 0, 40, 40)
    frame = np.zeros((60, 60, 3), np.uint8)
    frame[10:50, 10:50] = 255
    mask = np.zeros((60, 60), bool)
    mask[20:40, 20:40] = True
    cut = reid_model.person_crop(frame, np.array([20, 20, 40, 40]), mask, fill=114)
    plain = reid_model.person_crop(frame, np.array([20, 20, 40, 40]))
    assert cut.shape == plain.shape == (31, 31, 3)   # 20 px * 1.02 + 10 = 30.4, cut to ints
    assert (cut[0, 0] == 114).all() and (plain[0, 0] == 255).all()
    assert (cut[15, 15] == 255).all()


def test_prepare_is_rgb_scaled_and_square():
    encoder = object.__new__(reid_model.ReidEncoder)
    encoder.imgsz = 8
    crop = np.zeros((20, 10, 3), np.uint8)
    crop[..., 2] = 255                      # red in BGR
    x = encoder.prepare(crop)
    assert x.shape == (3, 8, 8) and x.dtype == np.float32
    assert np.allclose(x[0], 1.0) and np.allclose(x[1:], 0.0)   # channel 0 = R after BGR->RGB


class FakeSession:
    def __init__(self, shape, imgsz=None):
        self.shape = shape
        self.meta = {"imgsz": imgsz} if imgsz else {}

    def get_inputs(self):
        return [type("I", (), {"shape": self.shape})()]

    def get_modelmeta(self):
        return type("M", (), {"custom_metadata_map": self.meta})()


def test_model_input_size():
    assert reid_model.model_imgsz(FakeSession([1, 3, 256, 128]), 224) == 256   # static wins
    dynamic = ["batch", 3, "height", "width"]
    assert reid_model.model_imgsz(FakeSession(dynamic, "[448, 448]"), 224) == 224
    assert reid_model.model_imgsz(FakeSession(dynamic, "[448, 448]"), None) == 448
    assert reid_model.model_imgsz(FakeSession(dynamic), None) == 224
    assert reid_model.encoder_device("cpu", "cuda:0") == "cpu"
    if not reid_model.onnx_cuda_available():
        assert reid_model.encoder_device("auto", "cuda:0") == "cpu"


def test_encoder_module_does_not_import_ultralytics_trackers():
    # Importing ultralytics.trackers runs a pip install of "lap" when it is missing.
    assert not any(name.startswith("ultralytics.trackers") for name in sys.modules)


# -- the pipeline, end to end ---------------------------------------------------------------


WIDTH, HEIGHT, FPS, FRAMES, SIZE = 320, 240, 10, 36, 24
RED, BLUE = (0, 0, 255), (255, 0, 0)


@register_backend("fake-reid-linking-blobs")
class ColourBlobSegmenter(Segmenter):
    """Every saturated blob is one person: connected components of a colour threshold."""

    def __init__(self, config: ModelConfig) -> None:
        self.device = "cpu"

    @property
    def class_names(self) -> dict[int, str]:
        return {0: "person"}

    def predict(self, frame: np.ndarray) -> sv.Detections:
        spread = frame.max(axis=2).astype(int) - frame.min(axis=2).astype(int)
        count, labels, stats, _ = cv2.connectedComponentsWithStats((spread > 100).astype(
            np.uint8))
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


class MeanColourEncoder:
    """Embedding = mean colour of the crop minus the mask fill grey."""

    device = "cpu"
    imgsz = 1

    def __init__(self) -> None:
        self.calls: list[int] = []

    def __call__(self, crops):
        self.calls.append(len(crops))
        return np.array([c.reshape(-1, 3).mean(axis=0) - 114.0 for c in crops])


def person_at(frame: int) -> list[tuple[tuple[int, int, int], float, float]]:
    """Red person A walks right (8 px per frame) and is hidden on frames 15-21. A blue person
    B appears on frame 18 just above where A would be (motion picks B); A reappears on frame
    22, 50 px below where it would be (only appearance picks A)."""
    people = []
    if frame <= 14:
        people.append((RED, 20 + 8 * frame, 60))
    if frame >= 22:
        people.append((RED, 20 + 8 * frame, 110))
    if frame >= 18:
        people.append((BLUE, 20 + 8 * frame, 30))
    return [(colour, x, y) for colour, x, y in people if x + SIZE // 2 < WIDTH - 6]


def write_video(path: Path) -> None:
    with VideoWriter(path, fps=FPS, crf=18) as writer:
        for frame in range(FRAMES):
            image = np.full((HEIGHT, WIDTH, 3), 60, np.uint8)
            for colour, x, y in person_at(frame):
                half = SIZE // 2
                cv2.rectangle(image, (round(x) - half, y - half), (round(x) + half, y + half),
                              colour, -1)
            writer.write(image)


def test_pipeline_links_by_appearance_and_redraws(tmp_path: Path):
    project = load_project_module("reid-linking", "pipeline")
    source = tmp_path / "walk.mp4"
    write_video(source)
    config = project.ReidLinkingConfig(
        source=source, output_dir=tmp_path / "out",
        model=ModelConfig(backend="fake-reid-linking-blobs"),
        tracker=TrackerConfig(track_activation_threshold=0.5),
        zones=[{"name": "street", "points": [[0, 0], [1, 0], [1, 1], [0, 1]]}],
        dwell={"grace_seconds": 0.5, "min_dwell_seconds": 0.5},
        # A clip is picked but another video given: the summary must not name the clip.
        clip="other", clips={"other": {"from_project": "other-project"}},
    )
    encoder = MeanColourEncoder()
    pipeline = project.ReidLinkingPipeline(config, encoder=encoder)
    analysis = pipeline.analyse(source)
    assert len(analysis.frames) == FRAMES and len(analysis.table) == 3
    first_red, blue, second_red = analysis.table.ids     # ids in order of appearance
    assert encoder.calls and sum(encoder.calls) == analysis.crops_embedded <= 3 * 4
    assert [(f.old, f.new) for f in analysis.links["motion"]] == [(first_red, blue)]
    appearance = analysis.links["appearance"]
    assert [(f.old, f.new) for f in appearance] == [(first_red, second_red)]
    assert appearance[0].similarity > 0.99
    assert analysis.similarity[first_red, blue] < 0

    result = run_pipeline(pipeline, source, config.output_dir, stem="walk")
    assert result.frames == FRAMES
    assert video_info(result.video_path).total_frames == FRAMES
    by_linker = {row["linker"]: row for row in result.table}
    assert [by_linker[name]["people"] for name in ("none", "motion", "appearance")] == [3, 2, 2]
    # Linked by appearance, the red person's two tracks are one visit across the break.
    assert by_linker["none"]["visits"] == 3 and by_linker["appearance"]["visits"] == 2
    whole = analysis.table.last_frame(second_red) - analysis.table.first_frame(first_red) + 1
    assert by_linker["appearance"]["max_dwell_s"] == pytest.approx(round(whole / FPS, 1))
    summary = json.loads(result.summary_path.read_text(encoding="utf-8"))
    assert summary["people"] == {"none": 3, "motion": 2, "appearance": 2}
    assert summary["clip"] is None and summary["source"] == "walk.mp4"
    assert summary["links"]["appearance"][0]["old_id"] == first_red
    assert summary["similarity"]["linked"]["n"] == 1
    assert summary["reid"]["crops_embedded"] == analysis.crops_embedded
    with result.extras["links"].open(encoding="utf-8", newline="") as handle:
        links = list(csv.DictReader(handle))
    assert {(row["linker"], int(row["old_id"]), int(row["new_id"])) for row in links} == {
        ("motion", first_red, blue), ("appearance", first_red, second_red)}
    assert result.extras["contact_sheet"].is_file() and result.extras["chart"].is_file()
    with result.extras["visits"].open(encoding="utf-8", newline="") as handle:
        visits = [row for row in csv.DictReader(handle) if row["linker"] == "appearance"]
    assert sorted(row["tracker_ids"] for row in visits) == sorted(
        [f"{first_red} {second_red}", str(blue)])
    # The red person keeps one colour: a frame after the link shows the label "#A (#B)".
    assert pipeline._label(second_red) == f"#{first_red} (#{second_red})"


def test_pipeline_needs_the_analysis_first(tmp_path: Path):
    project = load_project_module("reid-linking", "pipeline")
    config = project.ReidLinkingConfig(
        source=tmp_path / "x.mp4", output_dir=tmp_path,
        model=ModelConfig(backend="fake-reid-linking-blobs"))
    pipeline = project.ReidLinkingPipeline(config, encoder=MeanColourEncoder())
    with pytest.raises(RuntimeError, match="analyse"):
        pipeline.start(None)


def test_live_source_is_refused_before_loading_models(tmp_path: Path, monkeypatch, capsys):
    run = load_project_module("reid-linking", "run")
    project = load_project_module("reid-linking", "pipeline")

    def no_models(*args, **kwargs):
        raise AssertionError("models loaded for a live source")

    monkeypatch.setattr(run, "ReidLinkingPipeline", no_models)
    for source in ("0", "rtsp://camera/stream"):
        monkeypatch.setattr(sys, "argv", ["run.py", "--source", source,
                                          "--output-dir", str(tmp_path)])
        with pytest.raises(SystemExit) as stopped:
            run.main()
        assert str(stopped.value) == project.LIVE_REFUSAL
    config = project.ReidLinkingConfig(source="0", output_dir=tmp_path)
    with pytest.raises(ValueError, match="live source"):
        run.run(config)


def test_config_clips():
    project = load_project_module("reid-linking", "pipeline")
    path = PROJECTS_DIR / "reid-linking" / "config.yaml"
    config = load_config(path, project.ReidLinkingConfig)
    assert config.clip == "zone-dwell-time" and config.from_project == "zone-dwell-time"
    assert config.zone_names == ["entrance", "trolley bay"]
    assert config.model.weights == "yolo26n-seg.pt" and config.model.imgsz == 960
    assert config.reid.weights == "yolo26n-reid.onnx" and config.link.threshold == 0.6
    footfall = load_config(path, project.ReidLinkingConfig,
                           {"clip": "footfall-heatmap", "link.threshold": 0.7})
    assert footfall.model.confidence == 0.2 and footfall.tracker.high_conf_det_threshold == 0.4
    assert footfall.zone_names == ["in view"] and footfall.link.threshold == 0.7
    assert footfall.source.name == "sample.mp4"
    other = load_config(path, project.ReidLinkingConfig, {"source": str(path)})
    assert other.zones == [] and other.from_project is None
    with pytest.raises(ValueError, match="unknown clip"):
        load_config(path, project.ReidLinkingConfig, {"clip": "nope"})
