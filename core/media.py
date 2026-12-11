"""Small media utilities built on the bundled ffmpeg: clip a sample, make a GIF, dump frames.

Also usable from the command line::

    python -m core.media clip   raw.webm assets/demo/sample.mp4 --start 2 --duration 15
    python -m core.media gif    outputs/demo/sample_annotated.mp4 assets/demo/demo.gif
    python -m core.media frames outputs/demo/sample_annotated.mp4 outputs/demo/frames --at 0.5
    python -m core.media thumb  assets/demo/demo.gif assets/readme/demo.gif
    python -m core.media mosaic assets/a/demo.gif assets/b/demo.gif -o assets/readme/hero.gif
"""

from __future__ import annotations

import argparse
import subprocess
from collections.abc import Sequence
from pathlib import Path

import cv2
import imageio_ffmpeg

from core.video import read_frame, video_info


def _ffmpeg(arguments: Sequence[str]) -> None:
    command = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", *arguments]
    completed = subprocess.run(command, capture_output=True, text=True, check=False)
    if completed.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {completed.stderr.strip()}")


def clip_video(
    source: str | Path,
    target: str | Path,
    *,
    start: float = 0.0,
    duration: float | None = None,
    height: int | None = 720,
    fps: float | None = None,
    crf: int = 26,
    crop: tuple[int, int, int, int] | None = None,
) -> Path:
    """Cut ``source`` to a silent H.264 ``.mp4``, optionally cropped, rescaled and re-timed.

    ``crop`` is ``(width, height, x, y)`` in source pixels, applied before scaling (to remove
    letterbox bars, for example). Titles, comments and chapters of the source are not copied.
    """
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    filters = []
    if crop is not None:
        filters.append("crop={}:{}:{}:{}".format(*crop))
    if height is not None:
        filters.append(f"scale=-2:{height}")
    if fps is not None:
        filters.append(f"fps={fps}")
    arguments = ["-ss", str(start)]
    if duration is not None:
        arguments += ["-t", str(duration)]
    arguments += ["-i", str(source), "-an"]
    if filters:
        arguments += ["-vf", ",".join(filters)]
    arguments += ["-map_metadata", "-1", "-map_chapters", "-1"]
    arguments += ["-c:v", "libx264", "-preset", "slow", "-crf", str(crf)]
    arguments += ["-pix_fmt", "yuv420p", "-movflags", "+faststart", str(target)]
    _ffmpeg(arguments)
    return target


def save_gif(
    source: str | Path,
    target: str | Path,
    *,
    start: float = 0.0,
    duration: float = 6.0,
    width: int = 480,
    fps: int = 10,
    colors: int = 128,
) -> Path:
    """Render part of a video as a looping, palette-optimised GIF."""
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    video_filter = (
        f"fps={fps},scale={width}:-1:flags=lanczos,split[a][b];"
        f"[a]palettegen=max_colors={colors}:stats_mode=diff[p];"
        "[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle"
    )
    _ffmpeg(
        ["-ss", str(start), "-t", str(duration), "-i", str(source)]
        + ["-vf", video_filter, "-loop", "0", str(target)]
    )
    return target


def _tile_filter(index: int, width: int, height: int, fps: int) -> str:
    """Input ``index`` re-timed and fitted into ``width`` x ``height``, padded with black."""
    return (f"[{index}:v]fps={fps},scale={width}:{height}:force_original_aspect_ratio=decrease"
            f":flags=lanczos,pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:color=black,setsar=1")


def _palette(label: str, colors: int) -> str:
    return (f"[{label}]split[pa][pb];[pa]palettegen=max_colors={colors}:stats_mode=diff[p];"
            "[pb][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle")


def save_mosaic(
    sources: Sequence[str | Path],
    target: str | Path,
    *,
    columns: int = 4,
    tile: tuple[int, int] = (320, 180),
    starts: Sequence[float] | None = None,
    duration: float = 4.0,
    fps: int = 8,
    colors: int = 128,
) -> Path:
    """A looping GIF of ``sources`` (videos or GIFs) side by side, ``columns`` per row.

    Every source is fitted into one ``tile`` (aspect kept, padded with black), starts at its
    entry of ``starts`` (seconds, default 0) and loops if it is shorter than ``duration``.
    Missing cells of the last row stay black. With one source this is a small thumbnail.
    """
    if not sources:
        raise ValueError("give at least one source")
    if columns < 1:
        raise ValueError("columns must be at least 1")
    starts = list(starts) if starts is not None else [0.0] * len(sources)
    if len(starts) != len(sources):
        raise ValueError("give one start per source")
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    width, height = tile
    columns = min(columns, len(sources))
    rows = -(-len(sources) // columns)
    arguments: list[str] = []
    for source, start in zip(sources, starts, strict=True):
        arguments += ["-stream_loop", "-1", "-ss", str(start), "-t", str(duration),
                      "-i", str(source)]
    filters = [f"{_tile_filter(i, width, height, fps)}[t{i}]" for i in range(len(sources))]
    if len(sources) == 1:
        last = "t0"
    else:
        cells = [f"[t{i}]" for i in range(len(sources))]
        layout = "|".join(f"{(i % columns) * width}_{(i // columns) * height}"
                          for i in range(len(sources)))
        filters.append(f"{''.join(cells)}xstack=inputs={len(sources)}:layout={layout}"
                       f":fill=black[m]")
        filters.append(f"[m]pad={columns * width}:{rows * height}:0:0:color=black[g]")
        last = "g"
    filters.append(_palette(last, colors))
    _ffmpeg(arguments + ["-filter_complex", ";".join(filters), "-loop", "0", str(target)])
    return target


def save_thumbnail(
    source: str | Path,
    target: str | Path,
    *,
    start: float = 0.0,
    duration: float = 3.0,
    size: tuple[int, int] = (288, 162),
    fps: int = 8,
    colors: int = 64,
) -> Path:
    """A small looping GIF of one video or GIF, fitted into ``size`` (for a gallery)."""
    return save_mosaic([source], target, columns=1, tile=size, starts=[start],
                       duration=duration, fps=fps, colors=colors)


def dump_frames(
    source: str | Path,
    target_dir: str | Path,
    positions: Sequence[float] = (0.1, 0.5, 0.9),
) -> list[Path]:
    """Save frames at relative ``positions`` (0-1) as JPEGs, for eyeballing a result."""
    target_dir = Path(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    total = video_info(source).total_frames or 1
    paths = []
    for position in positions:
        index = min(total - 1, max(0, round(position * (total - 1))))
        path = target_dir / f"frame_{index:05d}.jpg"
        cv2.imwrite(str(path), read_frame(source, index))
        paths.append(path)
    return paths


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m core.media", description=(__doc__ or "").split("\n")[0]
    )
    commands = parser.add_subparsers(dest="command", required=True)

    clip = commands.add_parser("clip", help="cut/rescale a video to a silent H.264 mp4")
    clip.add_argument("source")
    clip.add_argument("target")
    clip.add_argument("--start", type=float, default=0.0)
    clip.add_argument("--duration", type=float)
    clip.add_argument("--height", type=int, default=720)
    clip.add_argument("--fps", type=float)
    clip.add_argument("--crop", nargs=4, type=int, metavar=("W", "H", "X", "Y"),
                      help="keep this rectangle of the source (pixels), before scaling")
    clip.add_argument("--crf", type=int, default=26)

    gif = commands.add_parser("gif", help="turn part of a video into a GIF")
    gif.add_argument("source")
    gif.add_argument("target")
    gif.add_argument("--start", type=float, default=0.0)
    gif.add_argument("--duration", type=float, default=6.0)
    gif.add_argument("--width", type=int, default=480)
    gif.add_argument("--fps", type=int, default=10)
    gif.add_argument("--colors", type=int, default=128)

    thumb = commands.add_parser("thumb", help="a small looping GIF for a gallery")
    thumb.add_argument("source")
    thumb.add_argument("target")
    thumb.add_argument("--start", type=float, default=0.0)
    thumb.add_argument("--duration", type=float, default=3.0)
    thumb.add_argument("--size", type=int, nargs=2, default=[288, 162], metavar=("W", "H"))
    thumb.add_argument("--fps", type=int, default=8)
    thumb.add_argument("--colors", type=int, default=64)

    mosaic = commands.add_parser("mosaic", help="several videos or GIFs side by side in a GIF")
    mosaic.add_argument("sources", nargs="+")
    mosaic.add_argument("-o", "--output", required=True)
    mosaic.add_argument("--columns", type=int, default=4)
    mosaic.add_argument("--tile", type=int, nargs=2, default=[320, 180], metavar=("W", "H"))
    mosaic.add_argument("--starts", type=float, nargs="+",
                        help="start time of each source in seconds (default 0)")
    mosaic.add_argument("--duration", type=float, default=4.0)
    mosaic.add_argument("--fps", type=int, default=8)
    mosaic.add_argument("--colors", type=int, default=128)

    frames = commands.add_parser("frames", help="save frames at relative positions as JPEGs")
    frames.add_argument("source")
    frames.add_argument("target_dir")
    frames.add_argument("--at", type=float, nargs="+", default=[0.1, 0.5, 0.9])

    args = parser.parse_args(argv)
    if args.command == "clip":
        path = clip_video(
            args.source,
            args.target,
            start=args.start,
            duration=args.duration,
            height=args.height,
            fps=args.fps,
            crf=args.crf,
            crop=tuple(args.crop) if args.crop else None,
        )
        info = video_info(path)
        size_mb = path.stat().st_size / 1e6
        print(f"{path}  {info.width}x{info.height} @ {info.fps:.2f} fps, "
              f"{info.total_frames} frames, {size_mb:.2f} MB")
    elif args.command == "gif":
        path = save_gif(
            args.source,
            args.target,
            start=args.start,
            duration=args.duration,
            width=args.width,
            fps=args.fps,
            colors=args.colors,
        )
        print(f"{path}  {path.stat().st_size / 1e6:.2f} MB")
    elif args.command == "thumb":
        path = save_thumbnail(args.source, args.target, start=args.start,
                              duration=args.duration, size=tuple(args.size), fps=args.fps,
                              colors=args.colors)
        print(f"{path}  {path.stat().st_size / 1e6:.2f} MB")
    elif args.command == "mosaic":
        path = save_mosaic(args.sources, args.output, columns=args.columns,
                           tile=tuple(args.tile), starts=args.starts, duration=args.duration,
                           fps=args.fps, colors=args.colors)
        print(f"{path}  {path.stat().st_size / 1e6:.2f} MB")
    else:
        for path in dump_frames(args.source, args.target_dir, args.at):
            print(path)


if __name__ == "__main__":
    main()
