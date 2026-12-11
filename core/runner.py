"""Run a per-frame pipeline over a video and write the standard outputs.

A project implements :class:`FramePipeline`; :func:`run_pipeline` does the rest:

* ``<stem>_annotated.mp4``  - the frames returned by ``process``;
* ``<stem>_summary.json``   - run metadata plus the project's ``summary()``;
* ``<stem>_summary.csv``    - the project's ``table()`` rows;
* anything else the project writes in an optional ``finish(output_dir, stem)`` method
  (a heatmap image, a per-object table, snapshots ...), reported as ``RunResult.extras``.

The source is a video file or a live one (webcam, stream): see :func:`run_pipeline`.
"""

from __future__ import annotations

import csv
import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np

from core.video import LiveSource, Source, VideoInfo, VideoWriter, open_frames

ProgressCallback = Callable[[int, int | None], None]
"""Called as ``progress(frames_done, frames_total)`` after every frame."""


class FramePipeline(Protocol):
    """What a project provides to be runnable from the CLI and the Gradio app."""

    def start(self, info: VideoInfo) -> None:
        """Reset all state for a new video (trackers, counters, pixel geometry)."""

    def process(self, frame: np.ndarray, index: int) -> np.ndarray:
        """Analyse one BGR frame and return the annotated frame (same size).

        ``index`` is the frame's position on the video's clock: ``index / info.fps`` is its
        time in seconds. It always increases, by exactly 1 for a file; on a real-time source
        it jumps over the frames that were skipped while the previous one was processed.
        """

    def summary(self) -> dict:
        """JSON-serialisable results accumulated so far."""

    def table(self) -> list[dict]:
        """Flat rows for the CSV export and for on-screen tables."""

    # Optional, looked up with getattr so existing pipelines need not define it:
    #
    #     def finish(self, output_dir: Path, stem: str) -> dict[str, Path]:
    #         """Write extra result files once the video is done; return {label: path}."""


@dataclass(frozen=True)
class RunResult:
    video_path: Path
    summary_path: Path
    table_path: Path
    summary: dict
    table: list[dict]
    info: VideoInfo
    frames: int
    seconds: float
    extras: dict[str, Path] = field(default_factory=dict)
    """Extra files written by the pipeline's ``finish`` hook, by label."""

    @property
    def fps(self) -> float:
        """End-to-end processing speed (inference, drawing and encoding)."""
        return self.frames / self.seconds if self.seconds > 0 else 0.0


def write_table(path: str | Path, rows: list[dict]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return path


WINDOW_TITLE = "visionforge - press q to stop"


def _open_window() -> None:
    import cv2  # local: only needed with show=True

    try:
        cv2.namedWindow(WINDOW_TITLE, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    except cv2.error as error:
        raise RuntimeError("Cannot open a preview window here (no display, or a headless "
                           "OpenCV build). Run without --show.") from error


def _show(frame: np.ndarray) -> bool:
    """Display one frame; return False once the user asks to stop (q, Esc or closing)."""
    import cv2

    cv2.imshow(WINDOW_TITLE, frame)
    if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
        return False
    return cv2.getWindowProperty(WINDOW_TITLE, cv2.WND_PROP_VISIBLE) >= 1


def _close_window() -> None:
    import cv2

    try:
        cv2.destroyAllWindows()
    except cv2.error:  # nothing to close: no window system
        pass


def run_pipeline(
    pipeline: FramePipeline,
    source: Source,
    output_dir: str | Path,
    *,
    max_frames: int | None = None,
    stem: str | None = None,
    progress: ProgressCallback | None = None,
    show: bool = False,
) -> RunResult:
    """Process ``source`` frame by frame and write the video, JSON and CSV outputs.

    ``source`` is a video file or a :class:`~core.video.LiveSource` (webcam, stream). A live
    source has no end: it is processed until ``max_frames``, until the stream stops, or
    until the user stops it - with ``q`` in the preview window (``show=True``) or Ctrl+C.
    However it stops, the outputs are finalised and written.

    On a real-time source the model may be slower than the camera. Frames that arrive
    meanwhile are skipped, ``index`` follows the wall clock (so ``index / fps`` stays the true
    time) and the result video repeats the last annotated frame over the gap, so it plays at
    real speed.
    """
    if not isinstance(source, LiveSource):
        source = Path(source)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = stem or source.stem

    info, stream = open_frames(source, max_frames)
    total = info.total_frames
    if total is not None and max_frames is not None:
        total = min(total, max_frames)
    elif total is None:
        total = max_frames

    pipeline.start(info)
    if show:
        _open_window()
    video_path = output_dir / f"{stem}_annotated.mp4"
    started = time.perf_counter()
    frames = 0
    index = -1
    try:
        with VideoWriter(video_path, fps=info.fps) as writer:
            for frame in stream:
                previous = index
                index += 1
                if info.realtime:  # skipped frames still take time: follow the wall clock
                    index = max(index, int((time.perf_counter() - started) * info.fps))
                annotated = pipeline.process(frame, index)
                for _ in range(index - previous):
                    writer.write(annotated)
                frames += 1
                if progress is not None:
                    progress(frames, total)
                if show and not _show(annotated):
                    break
    except KeyboardInterrupt:
        if frames == 0:
            raise
        print("\nstopped - writing the results for the frames processed so far")
    finally:
        stream.close()
        if show:
            _close_window()
    seconds = time.perf_counter() - started
    if frames == 0:
        raise RuntimeError(f"No frames could be read from {source}")

    table = pipeline.table()
    summary = {
        "source": source.name,
        "video": {"width": info.width, "height": info.height, "fps": round(info.fps, 3)},
        **({"realtime": True, "frames_skipped": index + 1 - frames} if info.realtime else {}),
        "frames_processed": frames,
        "processing_fps": round(frames / seconds, 2),
        **pipeline.summary(),
    }
    summary_path = output_dir / f"{stem}_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    table_path = write_table(output_dir / f"{stem}_summary.csv", table)

    finish = getattr(pipeline, "finish", None)
    extras = {str(label): Path(path) for label, path in (finish(output_dir, stem) or {}).items()} \
        if callable(finish) else {}

    return RunResult(
        video_path=video_path,
        summary_path=summary_path,
        table_path=table_path,
        summary=summary,
        table=table,
        info=info,
        frames=frames,
        seconds=seconds,
        extras=extras,
    )
