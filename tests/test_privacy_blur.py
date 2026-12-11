"""Privacy blur: model-free tests of the fail-safe logic, plus one end-to-end run.

The end-to-end test draws a textured "person" walking over a textured background; a
colour-threshold segmenter registered as ``fake-privacy`` stands in for YOLO and misses the
person on a few frames, so the whole chain - tracking, temporal hold, anonymisation, encoding,
JSON/CSV - runs without weights and must still cover the person on every frame.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest
import supervision as sv
from conftest import PROJECTS_DIR, load_project_module

from core.config import ModelConfig, load_config
from core.models import Segmenter, register_backend
from core.runner import run_pipeline
from core.video import VideoInfo, VideoWriter, read_frames

logic = load_project_module("privacy-blur", "logic")

FRAME_WH = (200, 160)


def rect_region(x0: int, y0: int, x1: int, y1: int) -> logic.Region:
    return logic.Region(x0, y0, np.ones((y1 - y0, x1 - x0), dtype=bool))


def full(region: logic.Region, wh=FRAME_WH) -> np.ndarray:
    return logic.union_mask([region], (wh[1], wh[0]))


def cover(region: logic.Region, track_id: int | None = 1) -> logic.Cover:
    x0, y0, x1, y1 = region.bbox
    return logic.Cover(region=region, box=(x0, y0, x1, y1), track_id=track_id)


def noise(height: int = 160, width: int = 200, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, 256, (height, width, 3), dtype=np.uint8)


# -- regions ---------------------------------------------------------------------------------


def test_region_from_mask_crops_to_the_box_and_pastes_back_exactly():
    mask = np.zeros((160, 200), dtype=bool)
    mask[40:100, 50:70] = True
    region = logic.region_from_mask(mask, (50, 40, 70, 100))
    assert region.bbox == (48, 38, 72, 102)  # box + 2 px
    assert region.area == 60 * 20
    np.testing.assert_array_equal(full(region), mask)


def test_dilation_grows_the_covered_area_and_contains_the_original():
    region = rect_region(80, 60, 100, 100)
    grown = region.dilated(5, FRAME_WH)
    original, dilated = full(region), full(grown)
    assert dilated.sum() > original.sum()
    assert np.all(dilated[original])  # nothing that was covered is lost
    assert dilated[60:100, 75].all() and dilated[60:100, 104].all()  # 5 px to each side ...
    assert not dilated[80, 74] and not dilated[80, 106]  # ... and not more
    assert not dilated[54, 79]  # corners are round (a disc), not a square


def test_dilation_is_clipped_to_the_frame():
    grown = rect_region(0, 0, 10, 10).dilated(20, FRAME_WH)
    x0, y0, x1, y1 = grown.bbox
    assert (x0, y0) == (0, 0) and x1 <= FRAME_WH[0] and y1 <= FRAME_WH[1]
    assert rect_region(0, 0, 10, 10).dilated(0, FRAME_WH).area == 100


def test_margin_scales_with_the_person_and_has_a_floor():
    assert logic.margin_pixels(400, 0.05, 4) == pytest.approx(20)
    assert logic.margin_pixels(30, 0.05, 4) == 4


def test_head_band_is_the_top_of_the_mask():
    mask = np.zeros((100, 40), dtype=bool)
    mask[10:90, 10:30] = True  # an 80-pixel-tall person starting at row 10
    head = logic.head_band(logic.Region(5, 7, mask), 0.25)
    assert head.bbox[1] == 7 + 10  # starts at the first row of the mask
    assert head.mask.shape[0] == 20  # 25 % of the 80-pixel height
    assert head.area == 20 * 20
    with pytest.raises(ValueError):
        logic.head_band(logic.Region(0, 0, mask), 0)


def test_translated_region_drops_what_leaves_the_frame():
    moved = rect_region(180, 10, 200, 30).translated(10, -15, FRAME_WH)
    assert moved.bbox == (190, 0, 200, 15)
    assert moved.area == 10 * 15
    assert rect_region(0, 0, 10, 10).translated(500, 0, FRAME_WH).is_empty()


# -- temporal hold ---------------------------------------------------------------------------


def test_a_person_missing_for_three_frames_stays_covered_then_is_released():
    hold = logic.TemporalHold(hold_frames=3, frame_wh=FRAME_WH, growth=0.0)
    person = rect_region(50, 40, 70, 100)
    assert len(hold.update([cover(person)])) == 1
    for age in (1, 2, 3):  # the detector misses the person on three frames in a row
        covers = hold.update([])
        assert len(covers) == 1 and covers[0].held and covers[0].age == age
        assert np.all(full(covers[0].region)[full(person)])  # the whole person still covered
    assert hold.update([]) == []  # the fourth missing frame: released


def test_a_redetected_person_replaces_their_held_region():
    hold = logic.TemporalHold(hold_frames=5, frame_wh=FRAME_WH)
    hold.update([cover(rect_region(50, 40, 70, 100))])
    hold.update([])
    covers = hold.update([cover(rect_region(54, 40, 74, 100))])
    assert len(covers) == 1 and not covers[0].held


def test_held_regions_follow_the_motion_and_grow():
    hold = logic.TemporalHold(hold_frames=5, frame_wh=FRAME_WH, growth=0.05, smoothing=1.0)
    for x in (20, 24, 28):  # walking right at 4 px per frame
        hold.update([cover(rect_region(x, 40, x + 20, 100))])
    (held,) = hold.update([])
    expected = rect_region(32, 40, 52, 100)  # where the person is now
    assert np.all(full(held.region)[full(expected)])
    assert held.region.area > expected.area  # grown by 5 % of the 60 px height
    static = logic.TemporalHold(hold_frames=5, frame_wh=FRAME_WH, growth=0.0,
                                follow_motion=False)
    for x in (20, 24, 28):
        static.update([cover(rect_region(x, 40, x + 20, 100))])
    (still,) = static.update([])
    assert still.region.bbox == (28, 40, 48, 100)


def test_untracked_detections_are_held_and_superseded_not_piled_up():
    hold = logic.TemporalHold(hold_frames=4, frame_wh=FRAME_WH, growth=0.0)
    hold.update([cover(rect_region(50, 40, 70, 100), track_id=None)])
    covers = hold.update([])
    assert len(covers) == 1 and covers[0].held and covers[0].track_id is None
    # The same person, detected again (slightly moved): replaces the remembered copy.
    covers = hold.update([cover(rect_region(52, 40, 72, 100), track_id=None)])
    assert len(covers) == 1 and not covers[0].held
    # Then the tracker confirms them: the anonymous copy is superseded by the track.
    covers = hold.update([cover(rect_region(53, 40, 73, 100), track_id=7)])
    assert [c.track_id for c in covers] == [7]
    assert hold.remembered == 1


def test_hold_zero_disables_the_hold():
    hold = logic.TemporalHold(hold_frames=0, frame_wh=FRAME_WH)
    hold.update([cover(rect_region(50, 40, 70, 100))])
    assert hold.update([]) == []
    with pytest.raises(ValueError):
        logic.TemporalHold(hold_frames=-1, frame_wh=FRAME_WH)


# -- anonymisation ---------------------------------------------------------------------------


def test_pixelation_changes_every_block_inside_the_mask_and_nothing_outside():
    source = noise()
    person = np.zeros((160, 200), dtype=bool)
    person[40:120, 60:110] = True
    person[40:60, 60:70] = False  # not a rectangle
    region = logic.region_from_mask(person, (60, 40, 110, 120)).dilated(3, FRAME_WH)
    covered = full(region)
    frame = source.copy()
    logic.pixelate_region(frame, source, region, block=8)

    np.testing.assert_array_equal(frame[~covered], source[~covered])
    changed = np.any(frame != source, axis=2)
    for by in range(0, 160, 8):
        for bx in range(0, 200, 8):
            inside = covered[by:by + 8, bx:bx + 8]
            if not inside.any():
                continue
            values = frame[by:by + 8, bx:bx + 8][inside]
            assert (values == values[0]).all(), "one flat colour per block"
            assert changed[by:by + 8, bx:bx + 8][inside].any(), "every block is changed"


def test_blur_changes_the_region_and_nothing_outside():
    source = noise()
    region = rect_region(60, 40, 110, 120)
    frame = source.copy()
    logic.blur_region(frame, source, region, sigma=6)
    covered = full(region)
    np.testing.assert_array_equal(frame[~covered], source[~covered])
    before = source[covered].astype(float).std()
    after = frame[covered].astype(float).std()
    assert after < before / 4  # the noise is gone: fine detail destroyed
    assert np.mean(np.any(frame[covered] != source[covered], axis=1)) > 0.99


def test_fill_paints_a_flat_colour():
    frame = noise()
    region = rect_region(10, 10, 30, 50)
    logic.fill_region(frame, region, (1, 2, 3))
    assert (frame[10:50, 10:30] == (1, 2, 3)).all()
    assert not (frame[60:, 60:] == (1, 2, 3)).all(axis=2).any()


def test_per_second_rows():
    stats = [logic.FrameStats(people=p, covered_share=0.1, held=h)
             for p, h in [(1, 0), (2, 1), (3, 0), (0, 2), (1, 1)]]
    rows = logic.per_second(stats, fps=2)
    assert [r["second"] for r in rows] == [0, 1, 2]
    assert [r["people_in_view"] for r in rows] == [2, 3, 1]
    assert [r["held_regions"] for r in rows] == [1, 2, 1]
    assert rows[0]["anonymised_pct"] == pytest.approx(10.0)
    assert logic.per_second([], fps=25) == []
    # A live source skips frames: rows follow the frame index, empty seconds are left out.
    live = [logic.FrameStats(people=1, covered_share=0.2, held=0, index=i) for i in (0, 1, 7)]
    rows = logic.per_second(live, fps=2)
    assert [(r["second"], r["frames"]) for r in rows] == [(0, 2), (3, 1)]


# -- configuration -------------------------------------------------------------------------


def test_default_config_loads():
    pipeline = load_project_module("privacy-blur", "pipeline")
    config = load_config(PROJECTS_DIR / "privacy-blur" / "config.yaml",
                         pipeline.PrivacyBlurConfig)
    assert config.source.is_file()
    assert config.model.classes == ["person"]
    assert config.privacy.mode == "blur" and config.privacy.region == "body"
    assert config.privacy.hold_frames > 0 and config.privacy.margin > 0
    assert config.privacy.cover_untracked
    # The fail-safe: everything the model reports is covered, not only confirmed tracks.
    assert config.model.confidence < config.tracker.track_activation_threshold
    with pytest.raises(ValueError):
        load_config(PROJECTS_DIR / "privacy-blur" / "config.yaml", pipeline.PrivacyBlurConfig,
                    {"privacy.mode": "smudge"})


# -- end to end ----------------------------------------------------------------------------

WIDTH, HEIGHT, FRAMES, FPS = 320, 240, 30, 25
MISSED = {12, 13, 14}  # frames on which the fake detector does not see the person
PERSON_W, PERSON_H = 30, 80


def person_box(index: int) -> tuple[int, int, int, int]:
    x = 40 + index * 6
    return x, 100, x + PERSON_W, 100 + PERSON_H


@register_backend("fake-privacy")
class StripeSegmenter(Segmenter):
    """Finds the red-striped person by colour; blind on the ``MISSED`` frames."""

    def __init__(self, config: ModelConfig) -> None:
        self.device = "cpu"
        self.calls = 0

    @property
    def class_names(self) -> dict[int, str]:
        return {0: "person"}

    def predict(self, frame: np.ndarray) -> sv.Detections:
        index, self.calls = self.calls, self.calls + 1
        blue, green, red = (frame[..., i].astype(int) for i in range(3))
        mask = (red > 150) & (green < 120) & (blue < 120)
        if index in MISSED or mask.sum() < 50:
            return sv.Detections.empty()
        ys, xs = np.nonzero(mask)
        return sv.Detections(
            xyxy=np.array([[xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]], dtype=np.float32),
            mask=mask[None],
            confidence=np.array([0.9], dtype=np.float32),
            class_id=np.array([0]),
        )


def synthetic_frame(index: int) -> np.ndarray:
    # A smooth, textured background (survives H.264) and a red person with dark stripes.
    yy, xx = np.mgrid[0:HEIGHT, 0:WIDTH]
    frame = np.stack([60 + 40 * np.sin(xx / 9.0), 90 + 40 * np.cos(yy / 7.0),
                      np.full_like(xx, 40.0)], axis=2).astype(np.uint8)
    x0, y0, x1, y1 = person_box(index)
    frame[y0:y1, x0:x1] = (30, 30, 230)
    frame[y0:y1:8, x0:x1] = (30, 30, 160)  # horizontal stripes: detail to destroy
    return frame


def write_synthetic_video(path: Path) -> None:
    with VideoWriter(path, fps=FPS, crf=10) as writer:
        for index in range(FRAMES):
            writer.write(synthetic_frame(index))


@pytest.mark.parametrize("mode", ["blur", "pixelate", "silhouette"])
def test_pipeline_anonymises_the_person_even_when_the_detector_misses(tmp_path: Path, mode):
    project = load_project_module("privacy-blur", "pipeline")
    source = tmp_path / "synthetic.mp4"
    write_synthetic_video(source)
    config = project.PrivacyBlurConfig(
        source=source,
        output_dir=tmp_path / "out",
        model=ModelConfig(backend="fake-privacy"),
        tracker={"minimum_consecutive_frames": 1},
        privacy={"mode": mode, "hold_frames": 5, "show_panel": False},
    )
    result = run_pipeline(project.PrivacyBlurPipeline(config), source, config.output_dir)
    assert result.frames == FRAMES

    for index, (original, anonymised) in enumerate(
        zip(read_frames(source), read_frames(result.video_path), strict=True)
    ):
        x0, y0, x1, y1 = person_box(index)
        before = original[y0:y1, x0:x1].astype(float)
        after = anonymised[y0:y1, x0:x1].astype(float)
        # Changed well beyond H.264 noise (blur keeps the average colour, so not by much) ...
        assert np.abs(after - before).mean() > 8, f"person untouched on frame {index}"
        # ... and the stripes are gone: row-to-row variation inside the person collapses.
        detail_before = np.abs(np.diff(before, axis=0)).mean()
        detail_after = np.abs(np.diff(after, axis=0)).mean()
        assert detail_after < 0.3 * detail_before, f"person detail visible on frame {index}"
        # Far from the person the background is untouched (up to H.264 noise).
        far = slice(0, 60)
        assert np.abs(anonymised[far].astype(float) - original[far].astype(float)).mean() < 3

    summary = json.loads(result.summary_path.read_text(encoding="utf-8"))
    assert summary["people_tracked"] == 1
    assert summary["regions"]["held"] == len(MISSED)  # exactly the frames the detector missed
    assert summary["frames_with_people"] == FRAMES - len(MISSED)
    assert 0 < summary["anonymised_share"]["mean"] < 0.2
    assert summary["privacy"]["mode"] == mode

    with result.table_path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert [row["second"] for row in rows] == ["0", "1"]  # 30 frames at 25 fps
    assert sum(int(row["held_regions"]) for row in rows) == len(MISSED)


def test_default_config_keeps_every_detection():
    # No duplicate suppression after the model's NMS: it could drop a person who overlaps a
    # more confident one, and everything above the confidence must be covered.
    pipeline = load_project_module("privacy-blur", "pipeline")
    config = load_config(PROJECTS_DIR / "privacy-blur" / "config.yaml",
                         pipeline.PrivacyBlurConfig)
    assert config.model.duplicate_iou is None


class OverlapSegmenter(Segmenter):
    """Two people, one largely in front of the other (box IoU 0.8), the front one less sure."""

    device = "cpu"
    BOXES = [(60, 40, 110, 140), (70, 40, 120, 140)]

    def __init__(self) -> None:
        pass

    @property
    def class_names(self) -> dict[int, str]:
        return {0: "person"}

    def predict(self, frame: np.ndarray) -> sv.Detections:
        masks = np.zeros((2, *frame.shape[:2]), dtype=bool)
        for k, (x0, y0, x1, y1) in enumerate(self.BOXES):
            masks[k, y0:y1, x0:x1] = True
        return sv.Detections(xyxy=np.array(self.BOXES, dtype=np.float32), mask=masks,
                             confidence=np.array([0.9, 0.06], dtype=np.float32),
                             class_id=np.array([0, 0]))


def test_every_detection_the_segmenter_returns_is_in_the_mask():
    project = load_project_module("privacy-blur", "pipeline")
    config = load_config(PROJECTS_DIR / "privacy-blur" / "config.yaml",
                         project.PrivacyBlurConfig)
    segmenter = OverlapSegmenter()
    pipeline = project.PrivacyBlurPipeline(config, segmenter=segmenter)
    pipeline.start(VideoInfo(200, 160, 25.0, 3))
    for index in range(3):
        frame = noise(seed=index)
        pipeline.process(frame, index)
        for mask in segmenter.predict(frame).mask:
            assert pipeline.last_mask[mask].all(), f"a detection is not covered on frame {index}"


def test_evaluate_set_null_overrides_the_config(tmp_path: Path):
    import argparse

    evaluate = load_project_module("privacy-blur", "evaluate")
    pipeline = load_project_module("privacy-blur", "pipeline")
    path = tmp_path / "config.yaml"
    path.write_text(f"source: {json.dumps(str(tmp_path / 'clip.mp4'))}\n"
                    "output_dir: out\nmax_frames: 50\nmodel: {duplicate_iou: 0.5, imgsz: 960}\n",
                    encoding="utf-8")
    args = argparse.Namespace(source=None, device="cpu",
                              assignments=["model.duplicate_iou=null", "max_frames=null",
                                           "model.imgsz=640"])
    config = load_config(path, pipeline.PrivacyBlurConfig, evaluate.base_overrides(args))
    assert config.model.duplicate_iou is None and config.max_frames is None
    assert config.model.imgsz == 640 and config.model.device == "cpu"
    with pytest.raises(SystemExit):
        evaluate.base_overrides(argparse.Namespace(source=None, device=None,
                                                   assignments=["model.imgsz"]))
