"""Live sources (webcam, stream) and the preview window, without a camera or a display.

A fake capture stands in for ``cv2.VideoCapture``: it hands out numbered frames at a fixed
pace, like a camera, so the tests can check what happens when the consumer is slower.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np
import pytest
from pydantic import ValidationError

import core.runner
import core.video
from core.cli import base_parser, overrides_from_args
from core.config import ProjectConfig, load_config
from core.runner import run_pipeline
from core.video import LiveSource, VideoInfo, open_frames, video_info

YAML = "source: clip.mp4\noutput_dir: out\n"


class FakeCamera:
    """Numbered 64x48 frames, one every ``interval`` seconds, ``count`` in total."""

    opened: list[object] = []

    def __init__(self, target, count: int = 40, interval: float = 0.01, total: int = -1):
        FakeCamera.opened.append(target)
        self.count, self.interval, self.total = count, interval, total
        self.produced = 0
        self.released = False

    def isOpened(self) -> bool:  # noqa: N802 - mirrors the OpenCV API
        return True

    def get(self, prop: int) -> float:
        return {cv2.CAP_PROP_FRAME_WIDTH: 64, cv2.CAP_PROP_FRAME_HEIGHT: 48,
                cv2.CAP_PROP_FPS: 100.0, cv2.CAP_PROP_FRAME_COUNT: self.total}[prop]

    def read(self):
        if self.produced >= self.count:
            return False, None
        time.sleep(self.interval)
        frame = np.full((48, 64, 3), self.produced, np.uint8)
        self.produced += 1
        return True, frame

    def release(self) -> None:
        self.released = True


@pytest.fixture
def camera(monkeypatch):
    FakeCamera.opened = []
    monkeypatch.setattr(core.video.cv2, "VideoCapture", FakeCamera)
    return FakeCamera


class Recorder:
    """A pipeline that only remembers what it was given."""

    def __init__(self, seconds_per_frame: float = 0.0, interrupt_at: int | None = None):
        self.seconds_per_frame, self.interrupt_at = seconds_per_frame, interrupt_at
        self.indices: list[int] = []
        self.values: list[int] = []

    def start(self, info: VideoInfo) -> None:
        self.info = info

    def process(self, frame: np.ndarray, index: int) -> np.ndarray:
        if self.interrupt_at is not None and len(self.indices) == self.interrupt_at:
            raise KeyboardInterrupt
        time.sleep(self.seconds_per_frame)
        self.indices.append(index)
        self.values.append(int(frame[0, 0, 0]))
        return frame

    def summary(self) -> dict:
        return {"seen": len(self.indices)}

    def table(self) -> list[dict]:
        return [{"index": index} for index in self.indices]


# -- what counts as a live source ---------------------------------------------------------

def test_webcam_indices_and_urls_are_live_sources_and_paths_are_not():
    assert LiveSource.parse(0) == LiveSource(0)
    assert LiveSource.parse(" 2 ") == LiveSource(2)
    assert LiveSource.parse("rtsp://10.0.0.5:554/stream1") == LiveSource(
        "rtsp://10.0.0.5:554/stream1")
    for path in ("clip.mp4", "videos/0.mp4", "C://clips/a.mp4", r"C:\clips\a.mp4", True):
        assert LiveSource.parse(path) is None, path


def test_live_source_names_are_safe_in_file_names_and_hide_credentials():
    camera = LiveSource(0)
    assert (camera.name, camera.stem, str(camera)) == ("camera-0", "camera-0", "0")

    stream = LiveSource("rtsp://admin:secret@10.0.0.5:554/Streaming/Channels/101?tcp=1")
    assert stream.name == "stream-10-0-0-5-554-Streaming-Channels-101"
    assert "secret" not in stream.name and "secret" not in str(stream)
    assert str(stream) == "rtsp://***@10.0.0.5:554/Streaming/Channels/101?tcp=1"
    assert not set(stream.name) & set('<>:"/\\|?*')


def test_config_source_is_a_resolved_path_a_webcam_or_a_stream(tmp_path):
    config_path = tmp_path / "config.yaml"
    config_path.write_text(YAML, encoding="utf-8")

    file = load_config(config_path, ProjectConfig)
    assert file.source == tmp_path / "clip.mp4" and file.show is False

    webcam = load_config(config_path, ProjectConfig, {"source": 0, "show": True})
    assert webcam.source == LiveSource(0) and webcam.show is True

    url = "rtsp://user:pw@camera.local/live"
    stream = load_config(config_path, ProjectConfig, {"source": url})
    assert stream.source == LiveSource(url)
    assert json.loads(stream.model_dump_json())["source"] == "rtsp://***@camera.local/live"

    with pytest.raises(ValidationError, match="source must be"):
        load_config(config_path, ProjectConfig, {"source": ["a.mp4"]})


def test_cli_source_flag_keeps_urls_intact_and_resolves_files(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    parser = base_parser("demo", tmp_path / "config.yaml")

    args = parser.parse_args(["--source", "clip.mp4"])
    assert isinstance(args.source, Path), "files stay a Path for project scripts"
    assert overrides_from_args(args)["source"] == str(tmp_path / "clip.mp4")
    assert overrides_from_args(args)["show"] is None, "no --show: the config decides"

    args = parser.parse_args(["--source", "rtsp://cam/live", "--show"])
    assert overrides_from_args(args)["source"] == LiveSource("rtsp://cam/live")
    assert overrides_from_args(args)["show"] is True

    assert overrides_from_args(parser.parse_args(["--source", "0"]))["source"] == LiveSource(0)


# -- reading a live source ----------------------------------------------------------------

def test_a_camera_is_realtime_and_a_url_that_knows_its_length_is_a_remote_file(camera,
                                                                               monkeypatch):
    info = video_info(LiveSource(0))
    assert (info.width, info.height, info.fps) == (64, 48, 100.0)
    assert info.realtime and info.total_frames is None
    assert camera.opened == [0], "opened by index, not by the string '0'"

    monkeypatch.setattr(core.video.cv2, "VideoCapture",
                        lambda target: FakeCamera(target, count=12, interval=0, total=12))
    info, frames = open_frames(LiveSource("http://host/clip.mp4"))
    assert not info.realtime and info.total_frames == 12
    assert [int(frame[0, 0, 0]) for frame in frames] == list(range(12)), "nothing skipped"


def test_a_slow_consumer_skips_frames_instead_of_falling_behind(camera):
    info, frames = open_frames(LiveSource(0))
    seen = []
    for frame in frames:
        seen.append(int(frame[0, 0, 0]))
        time.sleep(0.05)  # the "model" takes five camera frames per frame

    assert info.realtime
    assert seen == sorted(set(seen)), "always forward, never the same frame twice"
    assert 2 <= len(seen) < 30, "most of the 40 camera frames were skipped"
    assert seen[-1] == 39, "the stream was followed to its end"


def test_max_frames_stops_a_camera_and_releases_it(monkeypatch):
    cameras = []

    def endless(target):
        cameras.append(FakeCamera(target, count=10**9, interval=0.002))
        return cameras[-1]

    monkeypatch.setattr(core.video.cv2, "VideoCapture", endless)
    _, frames = open_frames(LiveSource(0), max_frames=5)
    assert len(list(frames)) == 5
    assert cameras[0].released


# -- running a pipeline on a live source --------------------------------------------------

def test_realtime_run_keeps_the_clock_and_the_video_at_real_speed(camera, tmp_path, monkeypatch):
    pipeline = Recorder(seconds_per_frame=0.03)
    result = run_pipeline(pipeline, LiveSource(0), tmp_path)
    monkeypatch.undo()  # the real OpenCV again, to read the result video back

    indices = pipeline.indices
    assert indices == sorted(set(indices)) and len(indices) < 40, "frames were skipped"
    assert indices[-1] > len(indices), "the index follows the clock, not the frame count"
    # 40 camera frames at 10 ms: about 0.4 s, i.e. about index 40 at 100 fps.
    assert 25 <= indices[-1] <= 120

    assert result.video_path.name == "camera-0_annotated.mp4"
    assert video_info(result.video_path).total_frames == indices[-1] + 1, \
        "skipped frames are filled in, so the video lasts as long as the recording"
    summary = json.loads(result.summary_path.read_text(encoding="utf-8"))
    assert summary["source"] == "camera-0" and summary["realtime"] is True
    assert summary["frames_processed"] == len(indices) == result.frames
    assert summary["frames_skipped"] == indices[-1] + 1 - len(indices)


def test_ctrl_c_stops_a_run_and_still_writes_the_results(camera, tmp_path):
    pipeline = Recorder(interrupt_at=3)
    result = run_pipeline(pipeline, LiveSource(0), tmp_path)

    assert result.frames == 3 and len(result.table) == 3
    assert result.video_path.is_file() and result.summary_path.is_file()

    with pytest.raises(KeyboardInterrupt):  # nothing processed yet: nothing to save
        run_pipeline(Recorder(interrupt_at=0), LiveSource(0), tmp_path)


def test_preview_window_shows_every_frame_and_q_stops_the_run(camera, tmp_path, monkeypatch):
    shown = []

    def fake_show(frame: np.ndarray) -> bool:
        shown.append(frame.shape)
        return len(shown) < 4  # "q" on the fourth frame

    closed = []
    monkeypatch.setattr(core.runner, "_open_window", lambda: None)
    monkeypatch.setattr(core.runner, "_show", fake_show)
    monkeypatch.setattr(core.runner, "_close_window", lambda: closed.append(True))

    result = run_pipeline(Recorder(), LiveSource(0), tmp_path, show=True)
    assert result.frames == 4 and shown == [(48, 64, 3)] * 4
    assert closed == [True] and result.summary_path.is_file()
