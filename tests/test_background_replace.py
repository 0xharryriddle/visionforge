"""Background replace: model-free tests of the subject, held-object and matte logic, of the
ground-truth metrics, and one end-to-end run with fake models.

The end-to-end test draws a large "subject" with a "phone" in its hand and a small person in
the background; fake segmentation and pose models stand in for YOLO, so the whole chain -
subject choice, held object, matte, compositing, encoding, the extra files - runs without
weights.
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

from core.config import load_config
from core.models import KEYPOINTS, Segmenter
from core.runner import run_pipeline
from core.video import VideoInfo, VideoWriter, read_frames

logic = load_project_module("background-replace", "logic")
groundtruth = load_project_module("background-replace", "groundtruth")


def rect(shape, x0, y0, x1, y1) -> np.ndarray:
    mask = np.zeros(shape, dtype=bool)
    mask[y0:y1, x0:x1] = True
    return mask


def keypoints(**joints) -> np.ndarray:
    """One person's (1, 17, 3) keypoints; joints given as name=(x, y), confidence 0.9."""
    index = {"l_shoulder": 5, "r_shoulder": 6, "l_elbow": 7, "r_elbow": 8, "l_wrist": 9,
             "r_wrist": 10}
    kp = np.zeros((1, 17, 3), dtype=np.float32)
    for name, (x, y) in joints.items():
        kp[0, index[name]] = (x, y, 0.9)
    return kp


# -- subject selection -----------------------------------------------------------------------


def test_the_largest_person_is_the_subject_and_the_audience_is_not():
    areas = [900.0, 5000.0, 400.0, 1000.0]
    assert logic.select_subjects(areas, [False] * 4) == [1]  # others are < 25 % of 5000


def test_two_people_of_similar_size_are_both_the_subject_at_most_two():
    areas = [5000.0, 4000.0, 3500.0, 100.0]
    assert logic.select_subjects(areas, [False] * 4, max_subjects=2) == [0, 1]
    assert logic.select_subjects(areas, [False] * 4, max_subjects=3) == [0, 1, 2]
    assert logic.select_subjects(areas, [False] * 4, max_subjects=1) == [0]


def test_last_frames_subject_keeps_the_place_against_a_slightly_larger_newcomer():
    areas = [1000.0, 1300.0]
    assert logic.select_subjects(areas, [True, False], max_subjects=1) == [0]
    assert logic.select_subjects([1000.0, 1600.0], [True, False], max_subjects=1) == [1]


def test_nobody_below_the_minimum_area_and_empty_input():
    assert logic.select_subjects([50.0, 80.0], [False, False], min_area=100) == []
    assert logic.select_subjects([], []) == []
    with pytest.raises(ValueError):
        logic.select_subjects([1.0], [])


def test_inside_fraction():
    a = rect((10, 10), 0, 0, 4, 5)
    assert logic.inside_fraction(a, rect((10, 10), 0, 0, 2, 5)) == pytest.approx(0.5)
    assert logic.inside_fraction(a, None) == 0.0
    assert logic.inside_fraction(np.zeros((10, 10), bool), a) == 0.0


# -- held objects ----------------------------------------------------------------------------


def test_hand_extends_beyond_the_wrist_along_the_forearm():
    kp = keypoints(l_shoulder=(100, 0), r_shoulder=(0, 0), l_elbow=(100, 100),
                   l_wrist=(100, 200))
    (hand,) = logic.hands_from_keypoints(kp, extent=0.4, reach=0.08)
    # scale = max(forearm 100, upper arm 100, shoulders 100) = 100
    assert hand.points[0] == pytest.approx((100, 200))
    assert hand.points[-1] == pytest.approx((100, 240))
    assert hand.radius == pytest.approx(8.0)


def test_a_forearm_seen_end_on_gives_a_small_disc_and_no_elbow_no_hand():
    kp = keypoints(l_shoulder=(100, 0), r_shoulder=(0, 0), l_elbow=(100, 100),
                   l_wrist=(100, 110))
    (hand,) = logic.hands_from_keypoints(kp, extent=0.4, reach=0.08)
    assert hand.points == ((100.0, 110.0),)
    assert hand.radius == pytest.approx(0.08 * 100 + 0.4 * 10)
    assert logic.hands_from_keypoints(keypoints(l_wrist=(5, 5))) == []


def test_near_hand():
    mask = rect((100, 100), 50, 50, 60, 60)
    assert logic.near_hand(mask, [logic.Hand(((45.0, 55.0),), 6.0)])
    assert not logic.near_hand(mask, [logic.Hand(((40.0, 55.0),), 6.0)])
    assert not logic.near_hand(mask, [])


def test_contact_fraction_counts_the_outline_touching_the_subject():
    subject = rect((100, 100), 0, 0, 50, 100)
    touching = rect((100, 100), 50, 40, 60, 50)     # left side against the subject
    apart = rect((100, 100), 70, 40, 80, 50)
    assert 0.2 < logic.contact_fraction(touching, subject, touch_px=2) < 0.5
    assert logic.contact_fraction(apart, subject, touch_px=2) == 0.0


def _held_step(held, index, hand_on, obj=None, subject=None):
    shape = (100, 100)
    subject = rect(shape, 0, 0, 50, 100) if subject is None else subject
    obj = rect(shape, 50, 40, 60, 50) if obj is None else obj
    hands = [logic.Hand(((55.0, 45.0),), 3.0)] if hand_on else []
    return held.update([obj], [(50, 40, 60, 50)], ["cell phone"], subject, hands, index)


def test_an_object_needs_a_hand_on_it_two_frames_in_a_row():
    held = logic.HeldObjects(confirm_frames=2, keep_frames=3)
    assert _held_step(held, 0, hand_on=True) == []  # one frame: maybe a wrong wrist
    (item,) = _held_step(held, 1, hand_on=True)
    assert item.name == "cell phone" and item.reason == "hand"


def test_a_single_frame_with_a_hand_on_a_background_object_attaches_nothing():
    held = logic.HeldObjects(confirm_frames=2, keep_frames=15)
    results = [_held_step(held, i, hand_on=(i == 3)) for i in range(10)]
    assert all(r == [] for r in results)


def test_an_attached_object_is_kept_for_keep_frames_without_a_hand_then_dropped():
    held = logic.HeldObjects(confirm_frames=1, keep_frames=3)
    assert _held_step(held, 0, hand_on=True)[0].reason == "hand"
    assert [_held_step(held, i, hand_on=False)[0].reason for i in (1, 2, 3)] == ["kept"] * 3
    assert _held_step(held, 4, hand_on=False) == []
    # it must touch the subject to be kept
    held = logic.HeldObjects(confirm_frames=1, keep_frames=3)
    _held_step(held, 0, hand_on=True)
    away = rect((100, 100), 80, 40, 90, 50)
    assert _held_step(held, 1, hand_on=False, obj=away) == []


# -- matte -----------------------------------------------------------------------------------


def test_refine_edges_erodes_then_feathers():
    hard = rect((40, 40), 10, 10, 30, 30).astype(np.float32)
    alpha = logic.refine_edges(hard, erode_px=1, feather_sigma=0)
    assert alpha[10, 20] == 0 and alpha[11, 20] == 1  # one pixel gone at the edge
    soft = logic.refine_edges(hard, erode_px=0, feather_sigma=1.2)
    assert 0.2 < soft[10, 20] < 0.8 and soft[20, 20] == pytest.approx(1.0)


def test_mask_is_carried_out_to_the_frame_edge():
    mask = rect((20, 30), 5, 4, 15, 17)  # stops 3 px above the bottom edge
    far = rect((20, 30), 10, 8, 12, 10)
    logic.extend_to_border(mask, 3)
    assert mask[17:, 5:15].all() and not mask[17:, 15:].any() and not mask[:4].any()
    copy = far.copy()
    logic.extend_to_border(copy, 3)
    assert (copy == far).all()


def test_temporal_smoothing_only_where_the_picture_is_still():
    matte = logic.MatteFilter(temporal=0.5, static_threshold=6, erode_px=0, feather_sigma=0)
    gray = np.full((20, 40), 100, np.uint8)
    matte.update(gray, rect((20, 40), 0, 0, 21, 20))
    moved = gray.copy()
    moved[10:] = 200  # the lower half of the picture changed
    alpha = matte.update(moved, rect((20, 40), 0, 0, 22, 20))  # the edge moved by 1 px
    assert alpha[5, 21] == pytest.approx(0.5)  # still pixel: averaged with the last frame
    assert alpha[15, 21] == 1.0                # changed pixel: follows the model at once


def test_temporal_smoothing_stays_near_the_outline():
    matte = logic.MatteFilter(temporal=0.5, edge_band_px=3, erode_px=0, feather_sigma=0)
    gray = np.full((20, 40), 100, np.uint8)
    hand_and_phone = rect((20, 40), 2, 2, 21, 18) | rect((20, 40), 28, 2, 39, 18)
    matte.update(gray, hand_and_phone)
    alpha = matte.update(gray, rect((20, 40), 2, 2, 20, 18))  # edge moved 1 px, phone gone
    assert alpha[10, 20] == pytest.approx(0.5)  # edge jitter is smoothed
    assert alpha[10, 34] == 0.0                 # the put-down phone goes at once
    band = logic.edge_band(rect((20, 40), 2, 2, 20, 18), 3)
    assert band[10, 22] and band[10, 17] and not band[10, 10]


def test_matte_is_held_for_a_few_frames_when_the_subject_is_missing():
    matte = logic.MatteFilter(temporal=0, erode_px=0, feather_sigma=0, hold_frames=2)
    gray = np.zeros((10, 10), np.uint8)
    matte.update(gray, rect((10, 10), 2, 2, 8, 8))
    assert matte.update(gray, None).sum() == 36 and matte.held
    assert matte.update(gray, None).sum() == 36
    assert matte.update(gray, None).sum() == 0 and not matte.held


def test_flicker_is_edge_displacement_in_pixels_on_still_pixels():
    a = rect((50, 50), 10, 10, 30, 30).astype(np.float32)
    b = rect((50, 50), 10, 10, 31, 30).astype(np.float32)  # right edge moved by 1 px
    still = np.ones((50, 50), bool)
    length = logic.boundary_length(b >= 0.5)
    assert logic.flicker_px(a, b, still) == pytest.approx(20 / length)
    assert logic.flicker_px(a, a, still) == 0.0
    assert logic.flicker_px(None, a, still) is None
    assert logic.flicker_px(a, b, np.zeros((50, 50), bool)) == 0.0  # all motion: no flicker


# -- compositing -----------------------------------------------------------------------------


def test_parse_colour_and_cover_fit():
    assert logic.parse_colour("#102030") == (0x30, 0x20, 0x10)
    assert logic.parse_colour([1, 2, 3]) == (3, 2, 1)
    with pytest.raises(ValueError):
        logic.parse_colour("#12")
    image = np.zeros((100, 400, 3), np.uint8)
    image[:, 175:225] = 255
    fitted = logic.cover_fit(image, (200, 200))  # 4:1 picture into a square: crop the sides
    assert fitted.shape == (200, 200, 3)
    assert fitted[100, 100].tolist() == [255, 255, 255] and fitted[100, 0].tolist() == [0, 0, 0]


def test_masked_blur_does_not_smear_the_subject_into_the_background():
    frame = np.full((120, 160, 3), 40, np.uint8)
    frame[40:80, 60:100] = 250  # a bright subject on a dark background
    alpha = rect((120, 160), 60, 40, 100, 80).astype(np.float32)
    masked = logic.masked_blur(frame, alpha, sigma=12)
    plain = cv2.GaussianBlur(frame, (0, 0), 12)
    ring = rect((120, 160), 50, 30, 110, 90) & ~rect((120, 160), 60, 40, 100, 80)
    assert masked[ring].mean() < 50          # the background stays dark next to the subject
    assert plain[ring].mean() > 80           # a plain blur would show a bright halo there


def test_composite_and_cutout():
    frame = np.full((4, 4, 3), 200, np.uint8)
    background = np.zeros_like(frame)
    alpha = np.zeros((4, 4), np.float32)
    alpha[0, 0], alpha[1, 1] = 1.0, 0.5
    out = logic.composite(frame, alpha, background)
    assert out[0, 0, 0] == 200 and out[1, 1, 0] == 100 and out[3, 3, 0] == 0
    rgba = logic.cutout_rgba(frame, alpha)
    assert rgba.shape == (4, 4, 4) and rgba[0, 0, 3] == 255 and rgba[1, 1, 3] == 128
    assert logic.studio_backdrop((64, 36)).shape == (36, 64, 3)


def test_per_second_and_per_frame_tables():
    stats = [logic.FrameStats(index=i, people=2, subjects=1,
                              held=("cell phone",) if i == 3 else (), matte_share=0.25,
                              flicker=None if i == 0 else 0.5) for i in range(15)]
    rows = logic.per_second(stats, fps=10)
    assert [r["second"] for r in rows] == [0, 1]
    assert rows[0]["held_frames"] == 1 and rows[0]["held_objects"] == "cell phone"
    assert rows[1]["held_objects"] == "-" and rows[0]["flicker_px"] == 0.5
    frames = logic.per_frame_rows(stats, fps=10)
    assert frames[3]["time_s"] == 0.3 and frames[0]["flicker_px"] == ""


# -- ground truth ----------------------------------------------------------------------------


def green_screen_frame() -> tuple[np.ndarray, np.ndarray]:
    frame = np.zeros((60, 80, 3), np.uint8)
    frame[:] = (30, 220, 40)            # BGR green screen
    frame[10:50, 20:60] = (90, 110, 160)  # a skin-ish person
    frame[2:4, 2:4] = (90, 110, 160)     # a 4-pixel speck on the screen
    return frame, rect((60, 80), 20, 10, 60, 50)


def test_chroma_key_finds_the_person_and_drops_specks():
    frame, truth = green_screen_frame()
    alpha = groundtruth.chroma_key(frame, low=20, high=60, min_area=10)
    assert np.array_equal(alpha >= 0.5, truth)
    spill = groundtruth.despill(frame)
    assert (spill[..., 1] <= np.maximum(spill[..., 0], spill[..., 2])).all()
    with pytest.raises(ValueError):
        groundtruth.chroma_key(frame, 60, 20)


def test_edge_metrics():
    truth = rect((100, 100), 20, 20, 80, 80)
    shifted = rect((100, 100), 22, 20, 82, 80)
    assert groundtruth.iou(truth, truth) == 1.0
    assert groundtruth.boundary_iou(truth, truth) == 1.0
    assert groundtruth.boundary_iou(truth, shifted, 5) < groundtruth.iou(truth, shifted)
    assert 0.5 < groundtruth.edge_distance(truth, shifted) < 2.0
    assert groundtruth.edge_distance(truth, truth) == 0.0
    alpha = truth.astype(np.float32)
    assert groundtruth.band_error(alpha, alpha) == 0.0
    assert groundtruth.band_error(alpha, shifted.astype(np.float32), 10) > 0


# -- end to end ------------------------------------------------------------------------------

FRAMES, FPS, SIZE = 20, 10.0, (160, 120)
SUBJECT = (40, 20, 100, 120)        # x0, y0, x1, y1: a big person at the bottom of the frame
PHONE = (100, 60, 112, 70)          # held at the right edge of the subject from frame 5 on
BYSTANDER = (130, 30, 140, 55)      # a small person far behind


class FakeSegmenter(Segmenter):
    device = "cpu"

    @property
    def class_names(self) -> dict[int, str]:
        return {0: "person", 67: "cell phone"}

    def predict(self, frame: np.ndarray) -> sv.Detections:
        index = int(frame[0, 0, 0]) // 10  # the frame number is painted in the corner
        boxes = [SUBJECT, BYSTANDER] + ([PHONE] if index >= 5 else [])
        masks = np.stack([rect(frame.shape[:2], *b) for b in boxes])
        return sv.Detections(xyxy=np.array(boxes, np.float32), mask=masks,
                             confidence=np.full(len(boxes), 0.9, np.float32),
                             class_id=np.array([0, 0, 67][:len(boxes)]))


class FakePose(Segmenter):
    device = "cpu"
    calls = 0

    @property
    def class_names(self) -> dict[int, str]:
        return {0: "person"}

    def predict(self, frame: np.ndarray) -> sv.Detections:
        FakePose.calls += 1
        kp = keypoints(l_shoulder=(90, 30), r_shoulder=(50, 30), l_elbow=(96, 50),
                       l_wrist=(100, 64))
        return sv.Detections(xyxy=np.array([SUBJECT], np.float32),
                             confidence=np.array([0.9], np.float32), class_id=np.array([0]),
                             data={KEYPOINTS: kp})


def write_video(path: Path) -> None:
    rng = np.random.default_rng(0)
    background = rng.integers(0, 255, (SIZE[1], SIZE[0], 3), dtype=np.uint8)
    with VideoWriter(path, fps=FPS, crf=10) as writer:
        for index in range(FRAMES):
            frame = background.copy()
            frame[0:4, 0:4] = index * 10
            writer.write(frame)


def test_end_to_end_with_fake_models(tmp_path: Path):
    project = load_project_module("background-replace", "pipeline")
    source = tmp_path / "clip.mp4"
    write_video(source)
    config = project.BackgroundReplaceConfig(
        source=source, output_dir=tmp_path / "out",
        background={"mode": "colour", "colour": "#000000"},
        held={"confirm_frames": 2},
        matte={"temporal": 0.0, "erode_px": 0, "feather_sigma": 0.0},
        output={"show_panel": False, "show_matte_inset": False, "cutout_time": 1.0},
    )
    FakePose.calls = 0
    pipeline = project.BackgroundReplacePipeline(config, segmenter=FakeSegmenter(),
                                                 pose=FakePose())
    # The fake segmenter reads the frame number from the corner pixel, which H.264 keeps
    # only roughly: feed the frames directly instead of decoding them.
    frames = list(read_frames(source))
    for index, frame in enumerate(frames):
        frame[0:4, 0:4] = index * 10
    pipeline.start(VideoInfo(*SIZE, FPS, FRAMES))
    outputs = [pipeline.process(frame.copy(), index) for index, frame in enumerate(frames)]
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    files = pipeline.finish(out_dir, "clip")

    x0, y0, x1, y1 = SUBJECT
    bx0, by0, bx1, by1 = BYSTANDER
    px0, py0, px1, py1 = PHONE
    for index, (frame, out) in enumerate(zip(frames, outputs, strict=True)):
        assert np.array_equal(out[y0 + 1:y1 - 1, x0 + 1:x1 - 1],
                              frame[y0 + 1:y1 - 1, x0 + 1:x1 - 1])  # subject kept as it is
        assert out[by0:by1, bx0:bx1].max() == 0  # the bystander is background
        phone = out[py0 + 1:py1 - 1, px0 + 1:px1 - 1]
        if index >= 6:  # in the hand from frame 5, confirmed on the second frame
            assert np.array_equal(phone, frame[py0 + 1:py1 - 1, px0 + 1:px1 - 1])
        else:
            assert phone.max() == 0
    assert FakePose.calls == FRAMES - 5  # the pose model runs only while something touches

    summary = pipeline.summary()
    assert summary["frames_with_subject"] == FRAMES
    assert summary["held_object_frames"] == {"cell phone": FRAMES - 6}
    assert summary["flicker_px_mean"] is not None
    assert set(files) == {"frames", "matte", "cutout"}
    matte = list(read_frames(files["matte"]))
    assert len(matte) == FRAMES and matte[0][60, 70].min() > 200 and matte[0][5, 5].max() < 50
    cutout = cv2.imread(str(files["cutout"]), cv2.IMREAD_UNCHANGED)
    assert cutout.shape == (SIZE[1], SIZE[0], 4) and cutout[60, 70, 3] == 255
    with files["frames"].open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == FRAMES and rows[10]["held_objects"] == "cell phone"


def test_run_pipeline_writes_every_output(tmp_path: Path):
    project = load_project_module("background-replace", "pipeline")
    source = tmp_path / "clip.mp4"
    write_video(source)
    config = project.BackgroundReplaceConfig(source=source, output_dir=tmp_path / "out",
                                             background={"mode": "blur"})
    pipeline = project.BackgroundReplacePipeline(config, segmenter=FakeSegmenter(),
                                                 pose=FakePose())
    result = run_pipeline(pipeline, source, config.output_dir)
    assert result.frames == FRAMES
    assert {"frames", "matte", "cutout"} <= set(result.extras)
    summary = json.loads(result.summary_path.read_text(encoding="utf-8"))
    assert summary["background"]["mode"] == "blur"
    assert summary["model"]["weights"] == "yolo26n-seg.pt"  # schema default, not the yaml


def test_default_config_loads_and_uses_the_tested_settings():
    pipeline = load_project_module("background-replace", "pipeline")
    config = load_config(PROJECTS_DIR / "background-replace" / "config.yaml",
                         pipeline.BackgroundReplaceConfig)
    assert config.model.weights == "yolo26m-seg.pt" and config.model.backend == "yolo-seg-retina"
    model = pipeline.segmentation_model_config(config)
    assert model.classes[0] == "person" and "cell phone" in model.classes
    assert config.matte.erode_px == 1 and config.matte.feather_sigma == pytest.approx(1.2)
    assert config.source.is_file()


def test_close_gaps_fills_a_sliver_between_hand_and_object_only_near_the_object():
    mask = rect((60, 80), 10, 10, 30, 50) | rect((60, 80), 33, 20, 45, 40)  # 3 px gap
    far = rect((60, 80), 60, 10, 62, 50) | rect((60, 80), 65, 10, 67, 50)   # another gap
    mask |= far
    logic.close_gaps(mask, (33, 20, 45, 40), radius=3)
    assert mask[30, 30:33].all()       # the sliver between hand and object is filled
    assert not mask[30, 63]            # a gap away from the object is left alone
    before = mask.copy()
    logic.close_gaps(mask, (33, 20, 45, 40), radius=0)
    assert np.array_equal(before, mask)
