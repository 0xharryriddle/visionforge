"""The frame loop: standard outputs, and the optional ``finish`` hook for extra result files."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from core.app import result_outputs
from core.cli import print_result
from core.runner import run_pipeline
from core.video import VideoInfo, VideoWriter, video_info

WIDTH, HEIGHT, FRAMES, FPS = 96, 64, 12, 12


class Brightness:
    """A minimal pipeline: inverts each frame and records its mean brightness."""

    def start(self, info: VideoInfo) -> None:
        self.levels: list[float] = []

    def process(self, frame: np.ndarray, index: int) -> np.ndarray:
        self.levels.append(float(frame.mean()))
        return 255 - frame

    def summary(self) -> dict:
        return {"frames_seen": len(self.levels)}

    def table(self) -> list[dict]:
        return [{"frame": index, "mean": round(level, 1)}
                for index, level in enumerate(self.levels)]


class BrightnessWithExtras(Brightness):
    def finish(self, output_dir: Path, stem: str) -> dict[str, Path]:
        path = output_dir / f"{stem}_levels.txt"
        path.write_text("\n".join(f"{level:.1f}" for level in self.levels), encoding="utf-8")
        return {"levels": path}


@pytest.fixture
def clip(tmp_path: Path) -> Path:
    path = tmp_path / "clip.mp4"
    with VideoWriter(path, fps=FPS, crf=18) as writer:
        for index in range(FRAMES):
            writer.write(np.full((HEIGHT, WIDTH, 3), index * 20, dtype=np.uint8))
    return path


def test_run_pipeline_writes_video_json_and_csv(clip: Path, tmp_path: Path):
    seen: list[tuple[int, int | None]] = []
    result = run_pipeline(Brightness(), clip, tmp_path / "out", max_frames=8,
                          progress=lambda done, total: seen.append((done, total)))

    assert result.frames == 8 and seen[-1] == (8, 8)
    assert video_info(result.video_path).resolution_wh == (WIDTH, HEIGHT)
    assert result.summary["frames_seen"] == 8 and result.summary["source"] == "clip.mp4"
    assert result.table_path.read_text(encoding="utf-8").splitlines()[0] == "frame,mean"
    assert result.extras == {}, "a pipeline without finish() has no extra files"
    assert len(result_outputs(result)[2]) == 2


def test_finish_hook_adds_extra_files_everywhere(clip: Path, tmp_path: Path, capsys):
    result = run_pipeline(BrightnessWithExtras(), clip, tmp_path / "out")

    levels = result.extras["levels"]
    assert levels.name == "clip_levels.txt"
    assert len(levels.read_text(encoding="utf-8").splitlines()) == FRAMES

    _, _, files = result_outputs(result)
    assert files[-1] == str(levels), "the app offers the extra file for download"

    print_result(result)
    assert f"levels   {levels}" in capsys.readouterr().out


def test_empty_video_is_an_error(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        run_pipeline(Brightness(), tmp_path / "missing.mp4", tmp_path / "out")


def test_upload_reports_the_model_the_app_built():
    """Apps pass a model built from their controls; the summary must name that model."""
    from types import SimpleNamespace

    from core.app import _report_model_in_use
    from core.config import ModelConfig, ProjectConfig

    config = ProjectConfig(source="clip.mp4", output_dir="out",
                           model=ModelConfig(weights="yolo26n-seg.pt",
                                             confidence=0.3))
    chosen = ModelConfig(weights="yolo26s-seg.pt", confidence=0.6)
    pipeline = SimpleNamespace(config=config, segmenter=SimpleNamespace(config=chosen))
    _report_model_in_use(pipeline)
    assert pipeline.config.model == chosen and pipeline.config.source == config.source

    plain = SimpleNamespace(config=config, segmenter=object())  # a fake without a config
    _report_model_in_use(plain)
    assert plain.config is config


def test_app_runs_older_than_a_day_are_removed(tmp_path: Path, monkeypatch):
    import os
    import tempfile
    import time

    from core import app

    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(tmp_path))
    old, new, other = (tmp_path / "visionforge-old", tmp_path / "visionforge-new",
                       tmp_path / "something-else")
    for folder in (old, new, other):
        folder.mkdir()
        (folder / "video.mp4").write_bytes(b"x")
    day_ago = time.time() - 25 * 3600
    os.utime(old, (day_ago, day_ago))
    os.utime(other, (day_ago, day_ago))
    app._remove_old_runs()
    assert not old.exists() and new.exists() and other.exists()
