"""Video I/O and the ffmpeg-based media helpers, on a tiny synthetic clip."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from core.media import clip_video, dump_frames, save_gif, save_mosaic, save_thumbnail
from core.media import main as media_main
from core.video import VideoWriter, read_frame, read_frames, video_info

WIDTH, HEIGHT, FRAMES, FPS = 160, 120, 30, 15


@pytest.fixture
def clip(tmp_path: Path) -> Path:
    path = tmp_path / "clip.mp4"
    with VideoWriter(path, fps=FPS, crf=18) as writer:
        for index in range(FRAMES):
            frame = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
            frame[:, : (index + 1) * WIDTH // FRAMES] = (0, 0, 255)  # a red bar growing rightwards
            writer.write(frame)
    return path


def test_writer_round_trips_through_the_reader(clip: Path):
    info = video_info(clip)
    assert (info.width, info.height) == (WIDTH, HEIGHT)
    assert info.fps == pytest.approx(FPS)
    assert info.total_frames == FRAMES
    assert info.duration == pytest.approx(FRAMES / FPS)

    frames = list(read_frames(clip))
    assert len(frames) == FRAMES
    assert frames[0].shape == (HEIGHT, WIDTH, 3)
    assert len(list(read_frames(clip, max_frames=7))) == 7

    last = read_frame(clip, 10_000)  # clamped to the final frame: the bar fills the width
    blue, green, red = last[HEIGHT // 2, WIDTH - 10]
    assert red > 180 and green < 80 and blue < 80


def test_writer_rejects_a_change_of_frame_size(tmp_path: Path):
    with VideoWriter(tmp_path / "bad.mp4", fps=FPS) as writer:
        writer.write(np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8))
        with pytest.raises(ValueError, match="Frame size changed"):
            writer.write(np.zeros((HEIGHT * 2, WIDTH, 3), dtype=np.uint8))


def test_missing_video_is_a_clear_error(tmp_path: Path):
    with pytest.raises(FileNotFoundError, match="Video not found"):
        video_info(tmp_path / "nope.mp4")


def test_clip_gif_and_frames(clip: Path, tmp_path: Path):
    cut = clip_video(clip, tmp_path / "cut.mp4", start=0.0, duration=1.0, height=60)
    info = video_info(cut)
    assert info.height == 60 and info.width == 80
    assert info.total_frames == pytest.approx(FPS, abs=1)

    gif = save_gif(clip, tmp_path / "demo.gif", duration=1.0, width=80, fps=5)
    assert gif.read_bytes()[:6] in (b"GIF87a", b"GIF89a")

    jpgs = dump_frames(clip, tmp_path / "frames", positions=(0.0, 1.0))
    assert [path.name for path in jpgs] == ["frame_00000.jpg", f"frame_{FRAMES - 1:05d}.jpg"]
    assert all(path.stat().st_size > 0 for path in jpgs)


def test_command_line_entry_point(clip: Path, tmp_path: Path, capsys: pytest.CaptureFixture):
    media_main(["clip", str(clip), str(tmp_path / "cli.mp4"), "--duration", "1", "--height", "60"])
    media_main(["frames", str(clip), str(tmp_path / "f"), "--at", "0.5"])
    printed = capsys.readouterr().out
    assert "80x60" in printed
    assert "frame_" in printed


def test_clip_crops_before_scaling_and_drops_the_source_metadata(clip: Path, tmp_path: Path):
    from core.media import _ffmpeg

    tagged = tmp_path / "tagged.mp4"
    _ffmpeg(["-i", str(clip), "-c", "copy", "-metadata", "title=Someone's channel",
             "-metadata", "comment=https://example.com/promo", str(tagged)])
    assert b"Someone's channel" in tagged.read_bytes()

    info = video_info(tagged)
    cut = clip_video(tagged, tmp_path / "cut.mp4", height=None,
                     crop=(info.width // 2, info.height // 2, 0, 0))
    result = video_info(cut)
    assert (result.width, result.height) == (info.width // 2, info.height // 2)
    data = cut.read_bytes()
    assert b"Someone's channel" not in data and b"example.com" not in data


def _gif_size_and_frames(path: Path) -> tuple[tuple[int, int], int]:
    from PIL import Image

    with Image.open(path) as image:
        return image.size, image.n_frames


def test_thumbnail_fits_any_aspect_into_the_tile_and_loops_short_sources(clip: Path,
                                                                        tmp_path: Path):
    # The clip is 2 s long and 4:3; the thumbnail asks for 3 s of a 16:9 tile.
    thumb = save_thumbnail(clip, tmp_path / "thumb.gif", duration=3.0, size=(96, 54), fps=5)
    size, frames = _gif_size_and_frames(thumb)
    assert size == (96, 54)
    assert frames == 15  # 3 s at 5 fps: the source was looped


def test_mosaic_lays_out_rows_and_pads_the_last_one(clip: Path, tmp_path: Path):
    gif = save_gif(clip, tmp_path / "demo.gif", duration=1.0, width=80, fps=5)
    mosaic = save_mosaic([clip, gif, clip], tmp_path / "hero.gif", columns=2, tile=(64, 36),
                         starts=[0.0, 0.0, 1.0], duration=1.0, fps=5)
    size, frames = _gif_size_and_frames(mosaic)
    assert size == (128, 72)  # two columns, two rows; the fourth cell stays black
    assert frames == 5
    with pytest.raises(ValueError, match="one start per source"):
        save_mosaic([clip, clip], tmp_path / "bad.gif", starts=[0.0])


def test_thumb_and_mosaic_commands(clip: Path, tmp_path: Path, capsys: pytest.CaptureFixture):
    media_main(["thumb", str(clip), str(tmp_path / "t.gif"), "--size", "64", "36",
                "--duration", "1"])
    media_main(["mosaic", str(clip), str(clip), "-o", str(tmp_path / "m.gif"), "--tile", "64",
                "36", "--duration", "1"])
    assert _gif_size_and_frames(tmp_path / "m.gif")[0] == (128, 36)
    assert capsys.readouterr().out.count(" MB") == 2
