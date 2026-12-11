"""Camera health: model-free tests of the measures, the debounced states, the fault injector
(it is part of the ground truth), the comparison of events with faults, and one end-to-end run
of the pipeline on a synthetic video. No model, no sample video; small synthetic frames."""

from __future__ import annotations

import csv
import json
import subprocess
import sys

import cv2
import numpy as np
import pytest
from conftest import PROJECTS_DIR, load_project_module

from core.config import load_config
from core.runner import run_pipeline
from core.video import VideoWriter

logic = load_project_module("camera-health", "logic")

FPS = 10.0
W, H = 320, 180
FAST = logic.Thresholds(long_side=320, cell_px=20)


# --------------------------------------------------------------------------- a synthetic scene


def scene(seed: int = 0, width: int = W, height: int = H) -> np.ndarray:
    """A textured "street": smooth noise, a few hard-edged blocks (corners to track)."""
    rng = np.random.default_rng(seed)
    noise = rng.integers(0, 255, (height // 4, width // 4), dtype=np.uint8)
    base = cv2.resize(noise, (width, height), interpolation=cv2.INTER_CUBIC)
    base = cv2.GaussianBlur(base, (0, 0), 1.0).astype(np.float32) * 0.5 + 60
    for _ in range(30):
        x, y = int(rng.integers(0, width - 20)), int(rng.integers(0, height - 20))
        w, h = int(rng.integers(6, 24)), int(rng.integers(6, 24))
        base[y:y + h, x:x + w] = float(rng.integers(20, 235))
    image = np.clip(base, 0, 255).astype(np.uint8)
    return cv2.merge([image, np.roll(image, 3, axis=1), np.roll(image, 5, axis=0)])


BACKGROUND = scene()


def frame_at(index: int, background: np.ndarray = BACKGROUND) -> np.ndarray:
    """The background with one bright "vehicle" driving across and some sensor noise."""
    frame = background.copy()
    x = int((index * 6) % (W + 40)) - 40
    cv2.rectangle(frame, (x, 100), (x + 36, 120), (230, 230, 230), -1)
    rng = np.random.default_rng(index)
    noise = rng.integers(-2, 3, frame.shape, dtype=np.int16)
    return np.clip(frame.astype(np.int16) + noise, 0, 255).astype(np.uint8)


def monitor_run(frames: int, faults=(), make=frame_at, thresholds=FAST):
    health = logic.CameraHealth(W, H, FPS, thresholds)
    injector = logic.FaultInjector(list(faults))
    for index in range(frames):
        frame, _ = injector.apply(make(index), index / FPS)
        health.update(frame, index)
    return health.events()


# --------------------------------------------------------------------------- debouncer


def test_debouncer_holds_dates_back_merges_short_gaps_and_keeps_the_worst():
    state = logic.Debouncer("blur", hold_s=0.5, release_s=1.0)
    raw = [False] * 5 + [True] * 6 + [False] * 2 + [True] * 10 + [False] * 15
    values = [1.0] * 5 + [0.4] * 6 + [0.8] * 2 + [0.2] * 10 + [0.9] * 15
    for i, (on, value) in enumerate(zip(raw, values, strict=True)):
        state.update(i / FPS, on, value)
    assert len(state.events) == 1, "a gap shorter than release_s does not split the event"
    event = state.events[0]
    assert event.start_s == pytest.approx(0.5), "dated from when the condition began"
    assert event.raised_s == pytest.approx(1.0), "raised after the hold time"
    assert event.end_s == pytest.approx(2.3), "dated to when the condition stopped"
    assert event.worst == pytest.approx(0.2), "blur keeps the smallest sharpness"


def test_debouncer_ignores_blips_shorter_than_the_hold():
    state = logic.Debouncer("moved", hold_s=0.5, release_s=1.0)
    for i in range(40):
        state.update(i / FPS, i % 10 in (3, 4, 5), 20.0)  # 0.3 s on, 0.7 s off
    assert not state.events and not state.active


def test_debouncer_close_marks_open_events():
    state = logic.Debouncer("dark", hold_s=0.0, release_s=1.0)
    state.update(0.0, True, 30.0)
    state.close(5.0, note="still on at the end", open_=True)
    assert state.events[0].open and state.events[0].duration_s == 5.0


# --------------------------------------------------------------------------- measures


def test_mapping_residual_ignores_brightness_changes_but_not_another_place():
    a = logic.colour_thumbnail(scene(1))
    darker = logic.colour_thumbnail(cv2.convertScaleAbs(scene(1), alpha=0.3))
    clipped = logic.colour_thumbnail(cv2.convertScaleAbs(scene(1), alpha=3.0))
    other = logic.colour_thumbnail(scene(2))
    assert logic.mapping_residual(a, darker) < 0.01
    assert logic.mapping_residual(a, clipped) < 0.02, "clipping maps one way: min of both"
    assert logic.mapping_residual(a, other) > 0.05


def test_cell_stats_blur_lowers_sharpness_gain_keeps_contrast_cover_flattens():
    def stats(image):
        grey = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        tiny = cv2.resize(grey, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
        return logic.cell_stats(grey, tiny, (16, 9))

    mean, contrast, sharp = stats(BACKGROUND)
    _, contrast_dark, sharp_dark = stats(cv2.convertScaleAbs(BACKGROUND, alpha=0.5))
    _, _, sharp_blur = stats(cv2.GaussianBlur(BACKGROUND, (0, 0), 2.0))
    covered = BACKGROUND.copy()
    covered[:, : W // 2] = 45
    _, contrast_cover, _ = stats(covered)
    assert mean.shape == (9, 16)
    assert np.median(sharp_blur / sharp) < 0.6
    assert np.median(sharp_dark / sharp) == pytest.approx(1.0, abs=0.15)
    assert np.median(contrast_dark / contrast) > 0.75
    assert np.all(contrast_cover[:, :7] < 0.01) and np.median(contrast_cover[:, 9:]) > 0.05


def test_registration_measures_shift_and_rotation_and_loses_another_view():
    grey = cv2.cvtColor(BACKGROUND, cv2.COLOR_BGR2GRAY)
    reference = logic.Reference(grey, scale=2.0)
    assert reference.usable
    shifted = cv2.warpAffine(grey, np.float32([[1, 0, 6], [0, 1, -3]]), (W, H))
    result = reference.register(shifted)
    assert not result.lost
    assert result.shift_px == pytest.approx(2.0 * np.hypot(6, 3), abs=1.0), "input-frame px"
    rotated = cv2.warpAffine(grey, cv2.getRotationMatrix2D((W / 2, H / 2), 1.0, 1.0), (W, H))
    corner = np.hypot(W / 2, H / 2) * np.radians(1.0) * 2.0
    assert reference.register(rotated).shift_px == pytest.approx(corner, rel=0.2)
    assert reference.register(cv2.cvtColor(scene(7), cv2.COLOR_BGR2GRAY)).lost
    darker = cv2.convertScaleAbs(shifted, alpha=0.5)
    assert reference.register(darker).shift_px == pytest.approx(result.shift_px, abs=1.0), \
        "a brightness change does not stop the registration"


def test_registration_rejects_a_consensus_packed_into_a_strip():
    """A burned-in clock on an otherwise different picture must not pass as the same view."""
    rows = slice(H - 30, H - 16)
    grey = cv2.GaussianBlur(cv2.cvtColor(scene(3), cv2.COLOR_BGR2GRAY), (0, 0), 12)
    strip = cv2.cvtColor(scene(4), cv2.COLOR_BGR2GRAY)[rows]
    grey[rows] = strip  # almost no corners, except in a strip near the bottom
    reference = logic.Reference(grey)
    assert reference.usable
    other = cv2.GaussianBlur(cv2.cvtColor(scene(5), cv2.COLOR_BGR2GRAY), (0, 0), 12)
    other[rows] = strip
    assert reference.register(other).lost


# --------------------------------------------------------------------------- the monitor


def test_untouched_scene_with_traffic_and_single_repeated_frames_raises_nothing():
    def repeats(index):  # 25 fps stored as 30 fps: every sixth frame repeats the one before
        return frame_at(index - 1 if index % 6 == 5 else index)

    assert monitor_run(150, make=repeats) == []


@pytest.mark.parametrize(("kind", "strength", "extra"), [
    ("blur", 3.0, {"ramp": 0.5}),
    ("cover", 0.35, {}),
    ("shift", 12.0, {}),
    ("shift", 0.0, {"rotation_deg": 4.0}),
    ("dark", 0.3, {}),
    ("bright", 3.0, {}),
    ("freeze", None, {}),
])
def test_each_simulated_fault_is_found_as_its_kind_within_a_second_and_a_half(kind, strength,
                                                                              extra):
    fault = logic.Fault(kind, 4.0, 7.0, strength, **extra)
    events = monitor_run(110, [fault])
    rows, unmatched = logic.match_faults(events, [fault])
    assert rows[0]["found"], events
    assert rows[0]["delay_s"] <= 1.5
    assert rows[0]["also"] == "" and unmatched == [], [e.row() for e in events]


def test_a_cut_to_another_place_is_one_instant_event_and_the_baseline_is_relearned():
    other = scene(9)

    def cut(index):
        return frame_at(index, other if index >= 50 else BACKGROUND)

    events = monitor_run(120, make=cut)
    assert [e.kind for e in events] == ["cut"]
    assert events[0].start_s == pytest.approx(5.0) and events[0].duration_s == 0.0


def test_slow_dusk_adapts_instead_of_alarming():
    def dusk(index):  # brightness falls by 40 % over 60 s
        return cv2.convertScaleAbs(frame_at(index), alpha=1.0 - 0.4 * index / 600)

    assert monitor_run(600, make=dusk) == []


def test_a_slowly_revealed_flat_area_is_not_blocked_but_a_sudden_one_is():
    def reveal(index):  # a textured object drives away over 8 s, uncovering a flat wall
        cut = int(np.clip((index - 30) / 80, 0, 1) * W // 2)
        frame = frame_at(index)
        frame[:, :cut] = 120
        return frame

    assert monitor_run(160, make=reveal) == []
    def sudden(index):  # the same wall uncovered at once
        frame = frame_at(index)
        if index >= 40:
            frame[:, : W // 2] = 120
        return frame

    assert [e.kind for e in monitor_run(120, make=sudden)] == ["blocked"]


def test_a_camera_knocked_to_a_new_view_is_accepted_after_settling():
    th = logic.Thresholds(long_side=320, cell_px=20, settle_seconds=2.0)
    moved = cv2.warpAffine(BACKGROUND, np.float32([[1, 0, 15], [0, 1, 0]]), (W, H))
    events = monitor_run(120, make=lambda i: frame_at(i, moved if i >= 40 else BACKGROUND),
                         thresholds=th)
    assert [e.kind for e in events] == ["moved"]
    assert events[0].note == "new view accepted" and not events[0].open
    assert events[0].start_s == pytest.approx(4.0)


def test_events_while_streaming_and_at_the_end():
    health = logic.CameraHealth(W, H, FPS, FAST)
    injector = logic.FaultInjector([logic.Fault("dark", 3.0, 20.0, 0.2)])
    for index in range(60):
        health.update(injector.apply(frame_at(index), index / FPS)[0], index)
    assert [e.kind for e in health.events(final=False)] == ["dark"], "the open one is listed"
    assert health.active_kinds() == ("dark",)
    final = health.events()
    assert final[0].open and final[0].end_s == pytest.approx(5.9)


def test_a_live_stream_that_stalls_is_frozen_over_the_gap():
    health = logic.CameraHealth(W, H, FPS, FAST)
    # A live source: frames 0-59, nothing new for 3 s (the index jumps), then 60 more.
    for index in [*range(60), *range(90, 150)]:  # FPS 10: 5.9 s, then 9.0 s
        health.update(frame_at(index), index)
    events = health.events()
    assert [e.kind for e in events] == ["frozen"]
    assert (events[0].start_s, events[0].end_s) == pytest.approx((5.9, 9.0))
    assert events[0].worst == pytest.approx(3.1)
    # A gap shorter than frozen_seconds is not a freeze.
    health = logic.CameraHealth(W, H, FPS, FAST)
    for index in [*range(60), *range(65, 120)]:
        health.update(frame_at(index), index)
    assert health.events() == []


# --------------------------------------------------------------------------- fault injector


def test_injector_blur_ramps_and_leaves_frames_alone_outside_the_fault():
    injector = logic.FaultInjector([logic.Fault("blur", 1.0, 2.0, 3.0, ramp=0.5)])
    frame = BACKGROUND
    before, active = injector.apply(frame, 0.5)
    assert before is frame and active == []
    early, _ = injector.apply(frame, 1.1)
    full, active = injector.apply(frame, 1.6)
    assert [f.kind for f in active] == ["blur"]
    difference = [float(np.mean(cv2.absdiff(x, frame))) for x in (early, full)]
    assert 0 < difference[0] < difference[1]


def test_injector_cover_share_corner_and_opacity():
    box = logic.cover_box(1280, 720, 0.25, "bottom-left")
    assert box == (0, 360, 640, 720)
    injector = logic.FaultInjector([logic.Fault("cover", 0, 1, 0.25, corner="top-right")])
    out, _ = injector.apply(BACKGROUND, 0.5)
    assert np.all(out[: H // 2, W // 2:] == logic.FaultInjector.COVER_GREY)
    assert np.array_equal(out[H // 2:, : W // 2], BACKGROUND[H // 2:, : W // 2])
    half = logic.FaultInjector([logic.Fault("cover", 0, 1, 1.0, opacity=0.5)]).apply(
        BACKGROUND, 0.5)[0]
    expected = (BACKGROUND.astype(float) + logic.FaultInjector.COVER_GREY) / 2
    assert np.abs(half - expected).max() <= 1


def test_injector_shift_moves_the_picture_with_a_black_border():
    out, _ = logic.FaultInjector([logic.Fault("shift", 0, 1, 10, direction_deg=0)]).apply(
        BACKGROUND, 0.5)
    assert np.array_equal(out[:, 10:], BACKGROUND[:, :-10])
    assert np.all(out[:, :10] == 0)


def test_injector_gains_and_freeze_hold_the_first_frame_until_the_end():
    dark = logic.FaultInjector([logic.Fault("dark", 0, 1, 0.5)]).apply(BACKGROUND, 0.1)[0]
    assert np.abs(dark.astype(int) - BACKGROUND // 2).max() <= 1
    bright = logic.FaultInjector([logic.Fault("bright", 0, 1, 4.0)]).apply(BACKGROUND, 0.1)[0]
    assert bright.max() == 255 and bright.mean() > BACKGROUND.mean() * 2
    injector = logic.FaultInjector([logic.Fault("freeze", 1.0, 2.0)])
    held = [injector.apply(frame_at(i), i / FPS)[0] for i in range(10, 25)]
    assert all(np.array_equal(h, frame_at(10)) for h in held[:10])
    assert np.array_equal(held[10], frame_at(20)), "released at the end"


def test_fault_defaults_and_validation():
    assert logic.Fault("blur", 1, 2).strength == logic.DEFAULT_STRENGTH["blur"]
    assert logic.Fault("shift", 1, 2, 5, rotation_deg=1).describe() == "shift 5 px + 1 deg"
    with pytest.raises(ValueError, match="unknown fault kind"):
        logic.Fault("smoke", 1, 2)
    with pytest.raises(ValueError, match="must be after"):
        logic.Fault("blur", 3, 2)


# --------------------------------------------------------------------------- comparison


def test_match_faults_found_delay_other_kinds_and_unmatched_events():
    events = [logic.Event("blur", 4.2, 4.7, end_s=7.0, worst=0.3),
              logic.Event("moved", 5.0, 5.5, end_s=5.6, worst=12.0),
              logic.Event("frozen", 7.5, 8.5, end_s=9.0, worst=1.5),
              logic.Event("dark", 12.0, 12.5, end_s=13.0, worst=20.0)]
    faults = [logic.Fault("blur", 4.0, 7.0, 3.0), logic.Fault("cover", 9.5, 10.0, 0.3),
              logic.Fault("freeze", 7.5, 9.0)]
    rows, unmatched = logic.match_faults(events, faults)
    assert rows[0]["found"] and rows[0]["delay_s"] == pytest.approx(0.7)
    assert rows[0]["onset_error_s"] == pytest.approx(0.2)
    assert rows[0]["detected_s"] == pytest.approx(2.8)
    assert rows[0]["also"] == "moved", "the freeze right after the blur is not blamed on it"
    assert rows[2]["found"] and rows[2]["also"] == ""
    assert not rows[1]["found"] and rows[1]["delay_s"] is None
    assert [e.kind for e in unmatched] == ["dark"]


# --------------------------------------------------------------------------- pipeline


def write_video(path, frames: int) -> None:
    with VideoWriter(path, fps=FPS) as writer:
        for index in range(frames):
            writer.write(frame_at(index))


def test_pipeline_end_to_end_on_a_synthetic_video(tmp_path):
    pipeline_module = load_project_module("camera-health", "pipeline")
    video = tmp_path / "street.mp4"
    write_video(video, 100)
    config = load_config(PROJECTS_DIR / "camera-health" / "config.yaml",
                         pipeline_module.CameraHealthConfig,
                         {"source": str(video), "output_dir": str(tmp_path / "out"),
                          "faults": [{"kind": "cover", "start": 4, "end": 7, "strength": 0.4}],
                          "detect.long_side": 320, "detect.cell_px": 20})
    pipeline = pipeline_module.CameraHealthPipeline(config)
    result = run_pipeline(pipeline, config.source, config.output_dir)

    assert result.video_path.is_file() and result.frames == 100
    summary = json.loads(result.summary_path.read_text(encoding="utf-8"))
    comparison = summary["simulated_faults"]["comparison"]
    assert comparison[0]["found"] and comparison[0]["expected"] == "blocked"
    assert summary["simulated_faults"]["events_matching_no_fault"] == []
    assert summary["analysis_ms_per_frame"]["mean"] > 0
    with result.table_path.open(encoding="utf-8") as handle:
        events = list(csv.DictReader(handle))
    assert [e["kind"] for e in events] == ["blocked"] and events[0]["simulated_fault"] == "cover"
    assert set(result.extras) == {"measures", "faults", "chart"}
    with result.extras["measures"].open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 100 and rows[45]["simulated_fault"] == "cover"
    assert cv2.imread(str(result.extras["chart"])).shape == (720, 1280, 3)


def test_pipeline_without_faults_writes_a_header_only_events_table(tmp_path):
    pipeline_module = load_project_module("camera-health", "pipeline")
    video = tmp_path / "street.mp4"
    write_video(video, 40)
    config = load_config(PROJECTS_DIR / "camera-health" / "config.yaml",
                         pipeline_module.CameraHealthConfig,
                         {"source": str(video), "output_dir": str(tmp_path / "out"),
                          "faults": [], "detect.long_side": 320, "detect.cell_px": 20})
    result = run_pipeline(pipeline_module.CameraHealthPipeline(config), config.source,
                          config.output_dir)
    assert result.table == []
    assert result.table_path.read_text(encoding="utf-8").startswith("kind,label,start_s")
    assert "faults" not in result.extras


def test_config_rejects_a_model_section_and_reversed_hysteresis():
    pipeline_module = load_project_module("camera-health", "pipeline")
    schema = pipeline_module.CameraHealthConfig
    base = {"source": "x.mp4", "output_dir": "out"}
    with pytest.raises(ValueError, match="model"):
        schema.model_validate({**base, "model": {"weights": "yolo26n-seg.pt"}})
    with pytest.raises(ValueError, match="hysteresis"):
        schema.model_validate({**base, "detect": {"blur_on": 0.8, "blur_off": 0.7}})
    with pytest.raises(ValueError, match="end"):
        schema.model_validate({**base, "faults": [{"kind": "blur", "start": 5, "end": 4}]})


def test_fault_config_checks_the_direction_of_brightness_gains():
    fault = load_project_module("camera-health", "pipeline").FaultConfig
    assert fault(kind="dark", start=1, end=2, strength=0.3).strength == 0.3
    assert fault(kind="bright", start=1, end=2, strength=2.5).strength == 2.5
    assert fault(kind="dark", start=1, end=2).fault().strength < 1  # the defaults
    assert fault(kind="bright", start=1, end=2).fault().strength > 1
    for kind, strength in (("dark", 1.5), ("dark", 1.0), ("bright", 0.5), ("bright", 1.0)):
        with pytest.raises(ValueError, match=f"{kind} strength"):
            fault(kind=kind, start=1, end=2, strength=strength)


def test_run_script_refuses_model_flags():
    script = PROJECTS_DIR / "camera-health" / "run.py"
    done = subprocess.run([sys.executable, str(script), "--weights", "yolo26n-seg.pt"],
                          check=False, capture_output=True, text=True, timeout=120)
    assert done.returncode == 2 and "uses no model" in done.stderr


def test_app_applies_the_scripted_faults_only_to_the_bundled_sample(tmp_path):
    app = load_project_module("camera-health", "app")
    scripted, mine, none = app.FAULT_MODES
    sample = app.DEFAULTS.source
    copy = tmp_path / "sample.mp4"  # Gradio serves the default video from a copy
    copy.write_bytes(sample.read_bytes())
    other = tmp_path / "upload.mp4"
    write_video(other, 5)
    assert app.DEFAULTS.faults
    assert len(app.faults_for(scripted, str(copy), ())) == len(app.DEFAULTS.faults)
    assert app.faults_for(scripted, str(other), ()) == []
    assert app.faults_for(none, str(copy), ()) == []
    assert app.faults_for(mine, str(other), ("dark", 3.0, 2.0, 0.5))[0]["kind"] == "dark"
    assert app.mode_for(str(other), scripted) == none
    assert app.mode_for(str(copy), scripted) == scripted
    assert app.mode_for(str(other), mine) == mine
