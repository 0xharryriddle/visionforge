"""fruit-counting without weights: counting logic, the YOLOE backend's pure parts, and an
end-to-end run with a fake registered backend on a synthetic video."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import supervision as sv
from conftest import PROJECTS_DIR, load_project_module, make_detections

from core.config import ModelConfig, load_config
from core.models import Segmenter, available_backends, build_segmenter, register_backend
from core.models import yoloe_seg as backend
from core.runner import run_pipeline
from core.video import VideoWriter

logic = load_project_module("fruit-counting", "logic")
project = load_project_module("fruit-counting", "pipeline")

APPLE, LEMON = 0, 1


# --- counting logic -----------------------------------------------------------------------


def test_tally_counts_per_frame_and_peak():
    tally = logic.FruitTally()
    assert tally.update(make_detections({1: (10, 10, APPLE), 2: (50, 10, APPLE),
                                         3: (90, 10, LEMON)})) == {APPLE: 2, LEMON: 1}
    assert tally.current_total == 3
    tally.update(make_detections({1: (12, 10, APPLE)}))
    assert tally.current == {APPLE: 1}
    tally.update(sv.Detections.empty())
    assert tally.current_total == 0
    assert tally.peak == {APPLE: 2, LEMON: 1}
    assert tally.peak_total == 3
    assert tally.frames == 3


def test_tally_unique_ignores_short_tracks():
    tally = logic.FruitTally(min_frames=3)
    for _ in range(3):
        tally.update(make_detections({1: (10, 10, APPLE), 2: (50, 10, LEMON)}))
    tally.update(make_detections({7: (90, 10, APPLE)}))  # a one-frame flicker
    assert tally.unique == {APPLE: 1, LEMON: 1}
    assert tally.unique_total == 2
    assert tally.confirmed_tracks == [1, 2]


def test_tally_uses_latest_class_of_a_track():
    # The tracker reports a voted (stable) class; the tally follows its latest verdict.
    tally = logic.FruitTally()
    tally.update(make_detections({4: (10, 10, LEMON)}))
    tally.update(make_detections({4: (10, 10, APPLE)}))
    assert tally.unique == {APPLE: 1}


def test_tally_rejects_untracked_detections_and_bad_threshold():
    untracked = make_detections({1: (10, 10, APPLE)})
    untracked.tracker_id = None
    with pytest.raises(ValueError, match="tracker_id"):
        logic.FruitTally().update(untracked)
    with pytest.raises(ValueError):
        logic.FruitTally(min_frames=0)


def test_drop_oversized():
    small = make_detections({1: (10, 10, APPLE)}, box_size=20)  # 400 px^2
    big = make_detections({2: (50, 50, APPLE)}, box_size=80)  # 6400 px^2
    both = sv.Detections.merge([small, big])
    kept = logic.drop_oversized(both, (100, 100), 0.1)  # limit: 1000 px^2
    assert kept.tracker_id.tolist() == [1]
    assert len(logic.drop_oversized(both, (100, 100), None)) == 2
    assert len(logic.drop_oversized(sv.Detections.empty(), (100, 100), 0.1)) == 0


def test_count_rows_with_and_without_line():
    tally = logic.FruitTally()
    tally.update(make_detections({1: (10, 10, APPLE), 2: (50, 10, APPLE), 3: (90, 10, LEMON)}))
    names = {APPLE: "apple", LEMON: "lemon"}
    assert logic.count_rows(names, tally) == [
        {"class": "apple", "unique": 2, "peak_in_view": 2},
        {"class": "lemon", "unique": 1, "peak_in_view": 1},
        {"class": "TOTAL", "unique": 3, "peak_in_view": 3},
    ]
    rows = logic.count_rows(names, tally, crossed={APPLE: 5})
    assert rows[0] == {"class": "apple", "crossed": 5, "unique": 2, "peak_in_view": 2}
    assert rows[1]["crossed"] == 0
    assert rows[-1] == {"class": "TOTAL", "crossed": 5, "unique": 3, "peak_in_view": 3}


# --- backend: pure parts (no weights are loaded) ------------------------------------------


def test_parse_prompts():
    assert backend.parse_prompts("apple, Orange ,  apple,,  green   apple ") == [
        "apple", "Orange", "green apple"]
    assert backend.parse_prompts(["orange", "ORANGE", "lemon"]) == ["orange", "lemon"]
    with pytest.raises(ValueError, match="at least one"):
        backend.parse_prompts(" , ")
    with pytest.raises(ValueError, match="ASCII"):
        backend.parse_prompts("pomme, citron vert, pêche")


def test_synonyms_expand_and_parse():
    names, groups = backend.expand_prompts(
        ["lemon", "pear"], {"lemon": ["apple", "Orange", "PEAR"], "plum": ["prune"]})
    # "PEAR" is already a prompt and "plum" is not being counted: both are skipped.
    assert names == ["lemon", "pear", "apple", "Orange"]
    assert groups == [0, 1, 0, 0]
    assert backend.expand_prompts(["lemon"], {"lemon": "apple"}) == (["lemon", "apple"], [0, 0])
    assert backend.expand_prompts(["lemon"], None) == (["lemon"], [0])
    assert backend.parse_synonyms("lemon: apple, orange ; pear: quince;") == {
        "lemon": ["apple", "orange"], "pear": ["quince"]}
    assert backend.parse_synonyms("  ") == {}
    with pytest.raises(ValueError, match="lemon: apple"):
        backend.parse_synonyms("lemon apple")


def test_restrict_vocabulary_keeps_only_prompted_rows():
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace

    linear, conv = torch.nn.Linear(8, 6), torch.nn.Conv2d(8, 6, 1)
    head = SimpleNamespace(lrpc=[SimpleNamespace(vocab=linear)],
                           one2one_lrpc=[SimpleNamespace(vocab=conv)], nc=6, reg_max=16)
    model = SimpleNamespace(model=[head], names={i: str(i) for i in range(6)})
    backend.restrict_vocabulary(model, [4, 1], ["lemon", "apple"])

    new_linear, new_conv = head.lrpc[0].vocab, head.one2one_lrpc[0].vocab
    assert new_linear.out_features == 2 and new_conv.out_channels == 2
    features = torch.randn(3, 8)
    assert torch.allclose(new_linear(features), linear(features)[:, [4, 1]], atol=1e-5)
    assert torch.equal(new_conv.weight, conv.weight[[4, 1]])
    assert (head.nc, head.no) == (2, 2 + 16 * 4)
    assert model.names == {0: "lemon", 1: "apple"}
    with pytest.raises(ValueError, match="prompt-free"):
        backend.restrict_vocabulary(SimpleNamespace(model=[SimpleNamespace()]), [0], ["x"])


def test_prompt_free_detection_from_file_name():
    assert backend.is_prompt_free("yoloe-26n-seg-pf.pt")
    assert backend.is_prompt_free("weights/YOLOE-11S-SEG-PF.pt")
    assert not backend.is_prompt_free("yoloe-26n-seg.pt")


def test_match_vocabulary_and_remap():
    vocabulary = {3: "Apple", 17: "orange", 42: "lemon", 50: "apple pie"}
    ids = backend.match_vocabulary(["lemon", "apple"], vocabulary)
    assert ids == [42, 3]
    # Model outputs are positions in the expanded name list; groups map them to prompts.
    assert backend.remap_class_ids(np.array([2, 0, 1, 2]), [0, 1, 0]).tolist() == [0, 0, 1, 0]
    with pytest.raises(ValueError, match="apples.*closest: apple"):
        backend.match_vocabulary(["apples"], vocabulary)


def test_text_prompts_fail_cleanly_without_clip(monkeypatch):
    # Without the guard, Ultralytics would pip-install CLIP from GitHub on its own.
    monkeypatch.setattr(backend.importlib.util, "find_spec", lambda name: None)
    with pytest.raises(RuntimeError, match="pip install git\\+https://github.com/ultralytics"):
        backend.check_text_encoder_available()
    with pytest.raises(RuntimeError, match="CLIP"):
        build_segmenter(ModelConfig(backend="yoloe-seg", weights="yoloe-26n-seg.pt",
                                    classes=["apple"]))


def test_backend_rejects_unknown_options():
    with pytest.raises(ValueError, match="Unknown model.options"):
        build_segmenter(ModelConfig(backend="yoloe-seg", weights="yoloe-26n-seg-pf.pt",
                                    classes=["apple"], options={"promts": "apple"}))


def test_default_config_is_valid():
    config = load_config(PROJECTS_DIR / "fruit-counting" / "config.yaml",
                         project.FruitCountingConfig)
    assert config.source.is_file()
    assert config.model.backend == "yoloe-seg"
    assert backend.is_prompt_free(config.model.weights)  # no extra package needed by default
    assert backend.parse_prompts(config.model.classes) == config.model.classes
    assert "yoloe-seg" in available_backends()


# --- end to end with a fake model ---------------------------------------------------------

WIDTH, HEIGHT, FRAMES, FPS = 320, 240, 40, 25
BGR = {APPLE: (0, 0, 230), LEMON: (0, 230, 230)}  # red apples, yellow lemon


@register_backend("fake-fruit")
class ColourFruitSegmenter(Segmenter):
    """Finds red and yellow discs by colour thresholds and connected components."""

    def __init__(self, config: ModelConfig) -> None:
        self.device = "cpu"

    @property
    def class_names(self) -> dict[int, str]:
        return {APPLE: "apple", LEMON: "lemon"}

    def predict(self, frame: np.ndarray) -> sv.Detections:
        blue, green, red = (frame[..., i].astype(int) for i in range(3))
        colour_masks = {
            APPLE: (red > 150) & (green < 100) & (blue < 100),
            LEMON: (red > 150) & (green > 150) & (blue < 100),
        }
        boxes, masks, class_ids = [], [], []
        for class_id, colour_mask in colour_masks.items():
            count, labels = cv2.connectedComponents(colour_mask.astype(np.uint8))
            for label in range(1, count):
                mask = labels == label
                if mask.sum() < 50:
                    continue
                ys, xs = np.nonzero(mask)
                boxes.append([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1])
                masks.append(mask)
                class_ids.append(class_id)
        if not boxes:
            return sv.Detections.empty()
        return sv.Detections(
            xyxy=np.array(boxes, dtype=np.float32),
            mask=np.array(masks),
            confidence=np.full(len(boxes), 0.9, dtype=np.float32),
            class_id=np.array(class_ids),
        )


def write_conveyor_video(path: Path) -> None:
    """Two apples and a lemon ride left to right across x = 160; one apple stays put."""
    with VideoWriter(path, fps=FPS, crf=18) as writer:
        for index in range(FRAMES):
            frame = np.full((HEIGHT, WIDTH, 3), 30, dtype=np.uint8)
            x = 20 + index * 6
            cv2.circle(frame, (x, 50), 14, BGR[APPLE], -1)
            cv2.circle(frame, (x - 60, 120), 14, BGR[LEMON], -1)
            cv2.circle(frame, (x - 10, 190), 14, BGR[APPLE], -1)
            cv2.circle(frame, (280, 200), 14, BGR[APPLE], -1)  # never crosses the line
            writer.write(frame)


def make_config(tmp_path: Path, line: dict | None):
    return project.FruitCountingConfig(
        source=tmp_path / "conveyor.mp4",
        output_dir=tmp_path / "out",
        model=ModelConfig(backend="fake-fruit"),
        line=line,
        counting={"min_track_frames": 3},
    )


def test_pipeline_counts_line_crossings(tmp_path: Path):
    write_conveyor_video(tmp_path / "conveyor.mp4")
    config = make_config(tmp_path, {"start": (0.5, 0.0), "end": (0.5, 1.0)})
    result = run_pipeline(project.FruitCountingPipeline(config), config.source,
                          config.output_dir)

    assert result.frames == FRAMES
    assert result.table == [
        {"class": "apple", "crossed": 2, "unique": 3, "peak_in_view": 3},
        {"class": "lemon", "crossed": 1, "unique": 1, "peak_in_view": 1},
        {"class": "TOTAL", "crossed": 3, "unique": 4, "peak_in_view": 4},
    ]
    summary = json.loads(result.summary_path.read_text(encoding="utf-8"))
    assert summary["headline"] == "crossed"
    assert summary["line_crossings"]["total"]["all"] == 3
    assert summary["model"]["backend"] == "fake-fruit"
    assert result.video_path.is_file() and result.table_path.is_file()


def test_pipeline_without_line_counts_unique_tracks(tmp_path: Path):
    write_conveyor_video(tmp_path / "conveyor.mp4")
    config = make_config(tmp_path, None)
    result = run_pipeline(project.FruitCountingPipeline(config), config.source,
                          config.output_dir)
    assert result.table[-1] == {"class": "TOTAL", "unique": 4, "peak_in_view": 4}
    summary = json.loads(result.summary_path.read_text(encoding="utf-8"))
    assert summary["headline"] == "unique"
    assert "line_crossings" not in summary
