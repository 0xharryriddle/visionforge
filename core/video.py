"""Reading and writing video.

A source is a video file, or a :class:`LiveSource`: a webcam index (``0``) or a URL
(``rtsp://...``, ``http://...``). A source that produces frames in real time is read on a
background thread that keeps only the newest frame, so a slow model skips frames instead of
falling behind (:attr:`VideoInfo.realtime`).

Reading uses OpenCV. Writing pipes frames to the ffmpeg binary bundled with
``imageio-ffmpeg`` and encodes H.264/yuv420p, which browsers (and therefore Gradio) can play;
OpenCV's own writers cannot be relied on for that.
"""

from __future__ import annotations

import os
import threading
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType

import cv2
import imageio_ffmpeg
import numpy as np


@dataclass(frozen=True)
class VideoInfo:
    width: int
    height: int
    fps: float
    total_frames: int | None
    """Frame count reported by the container; ``None`` when unknown."""
    realtime: bool = False
    """True for a camera or live stream: frames arrive at the source's pace, whether or not
    anyone is ready for them, and the ones nobody had time for are skipped."""

    @property
    def resolution_wh(self) -> tuple[int, int]:
        return self.width, self.height

    @property
    def duration(self) -> float | None:
        """Length in seconds, when the frame count is known."""
        return None if self.total_frames is None else self.total_frames / self.fps


@dataclass(frozen=True)
class LiveSource:
    """A webcam (``target`` is its index) or a network stream (``target`` is its URL)."""

    target: int | str

    @classmethod
    def parse(cls, value: object) -> LiveSource | None:
        """``0``, ``"0"`` or ``"rtsp://host/stream"`` -> a live source; a file path -> None."""
        if isinstance(value, cls):
            return value
        if isinstance(value, bool):
            return None
        if isinstance(value, int):
            return cls(value)
        text = str(value).strip()
        if text.isdigit():
            return cls(int(text))
        scheme = text.partition("://")[0]
        # More than one letter: "C://clips/a.mp4" is a Windows path, not a URL.
        return cls(text) if "://" in text and len(scheme) > 1 and scheme.isalnum() else None

    @property
    def name(self) -> str:
        """A short label that is safe in file names: ``camera-0``, ``stream-host-path``."""
        if isinstance(self.target, int):
            return f"camera-{self.target}"
        address = self.target.split("://", 1)[1].split("?", 1)[0].rsplit("@", 1)[-1]
        cleaned = "".join(char if char.isalnum() else "-" for char in address).strip("-")
        return f"stream-{cleaned[:40].strip('-')}" if cleaned else "stream"

    stem = name

    def __str__(self) -> str:
        # Never echo credentials embedded in a URL (rtsp://user:password@host/...).
        if isinstance(self.target, str) and "@" in self.target.split("://", 1)[-1]:
            scheme, rest = self.target.split("://", 1)
            return f"{scheme}://***@{rest.rsplit('@', 1)[1]}"
        return str(self.target)


Source = str | Path | LiveSource
"""Anything the readers accept: a video file path or a :class:`LiveSource`."""


def _open(source: Source) -> cv2.VideoCapture:
    if isinstance(source, LiveSource):
        # Joining a stream between two keyframes makes the decoder complain about every packet
        # until the next one. Keep only fatal messages (8 = AV_LOG_FATAL), unless the user
        # chose a level; OpenCV reads this once, when its FFmpeg backend is first used. On
        # Windows the C runtime keeps its own copy of the environment, so there it only works
        # when OPENCV_FFMPEG_LOGLEVEL=8 is set in the shell before Python starts.
        os.environ.setdefault("OPENCV_FFMPEG_LOGLEVEL", "8")
        capture = cv2.VideoCapture(source.target)
        if not capture.isOpened():
            raise OSError(f"Could not open live source: {source}")
        return capture
    path = Path(source)
    if not path.is_file():
        raise FileNotFoundError(f"Video not found: {path}")
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise OSError(f"Could not open video: {path}")
    return capture


def _info(capture: cv2.VideoCapture, live: bool) -> VideoInfo:
    fps = capture.get(cv2.CAP_PROP_FPS)
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    return VideoInfo(
        width=int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
        height=int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        # Cameras and streams often report no rate, or a nonsense one.
        fps=float(fps) if fps and 0 < fps <= 240 else 30.0,
        total_frames=total if total > 0 else None,
        # A URL that knows its length is a file somewhere else (http://host/clip.mp4): it is
        # read in order like a local file. Without a length it is a camera or a live stream.
        realtime=live and total <= 0,
    )


class _LatestFrames:
    """Read a live capture on a background thread and keep only the newest frame.

    A camera produces frames at its own pace. Reading them one after another while a model
    is busy would fall further and further behind; this drops what nobody had time for.
    """

    def __init__(self, capture: cv2.VideoCapture, stall_seconds: float = 10.0) -> None:
        self._capture = capture
        self._stall_seconds = stall_seconds
        self._ready = threading.Condition()
        self._frame: np.ndarray | None = None
        self._serial = 0  # number of the newest frame read
        self._seen = 0  # number of the newest frame handed out
        self._ended = False
        self._stop = False
        self._thread = threading.Thread(target=self._read, name="visionforge-live", daemon=True)
        self._thread.start()

    def _read(self) -> None:
        while not self._stop:
            ok, frame = self._capture.read()
            with self._ready:
                if ok:
                    self._frame, self._serial = frame, self._serial + 1
                else:
                    self._ended = True
                self._ready.notify_all()
            if not ok:
                return

    def _news(self) -> bool:
        return self._serial != self._seen or self._ended

    def frames(self, max_frames: int | None) -> Iterator[np.ndarray]:
        """Yield the newest frame not yet seen, until the source ends or stalls."""
        count = 0
        try:
            while max_frames is None or count < max_frames:
                with self._ready:
                    self._ready.wait_for(self._news, self._stall_seconds)
                    if self._serial == self._seen:  # ended, or silent for stall_seconds
                        return
                    frame, self._seen = self._frame, self._serial
                yield frame
                count += 1
        finally:
            self._stop = True
            self._thread.join(timeout=5)
            if not self._thread.is_alive():  # never release under a read that is still blocked
                self._capture.release()


def video_info(source: Source) -> VideoInfo:
    capture = _open(source)
    try:
        return _info(capture, isinstance(source, LiveSource))
    finally:
        capture.release()


def open_frames(
    source: Source, max_frames: int | None = None
) -> tuple[VideoInfo, Iterator[np.ndarray]]:
    """Open ``source`` once and return its info together with its frame iterator.

    Use this for live sources, where opening the camera twice (once for the info, once for
    the frames) is slow or not possible; for files it is equivalent to ``video_info`` followed
    by ``read_frames``. When ``info.realtime`` is true the iterator yields the newest frame
    each time and skips the ones that arrived while the caller was busy.
    """
    capture = _open(source)
    info = _info(capture, isinstance(source, LiveSource))
    if info.realtime:
        return info, _LatestFrames(capture).frames(max_frames)

    def frames() -> Iterator[np.ndarray]:
        try:
            count = 0
            while max_frames is None or count < max_frames:
                ok, frame = capture.read()
                if not ok:
                    break
                yield frame
                count += 1
        finally:
            capture.release()

    return info, frames()


def read_frames(path: Source, max_frames: int | None = None) -> Iterator[np.ndarray]:
    """Yield BGR frames in order, stopping after ``max_frames`` if given."""
    yield from open_frames(path, max_frames)[1]


def read_frame(path: str | Path, index: int = 0) -> np.ndarray:
    """Return a single BGR frame (clamped to the last frame of the video)."""
    capture = _open(path)
    try:
        total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if total > 0:
            index = min(index, total - 1)
        index = max(index, 0)
        # Some containers (notably .webm) over-report their frame count, so the "last" frame
        # may not exist: step back a little before giving up.
        for candidate in range(index, max(index - 30, -1), -1):
            capture.set(cv2.CAP_PROP_POS_FRAMES, candidate)
            ok, frame = capture.read()
            if ok:
                return frame
        raise OSError(f"Could not read frame {index} of {path}")
    finally:
        capture.release()


class VideoWriter:
    """Context manager that writes BGR frames to an H.264 ``.mp4``.

    The frame size is taken from the first frame written.

    >>> with VideoWriter("out.mp4", fps=25) as writer:   # doctest: +SKIP
    ...     writer.write(frame)
    """

    def __init__(self, path: str | Path, fps: float, crf: int = 23) -> None:
        self.path = Path(path)
        self.fps = fps
        self.crf = crf
        self.frames_written = 0
        self._stream = None
        self._size: tuple[int, int] | None = None

    def __enter__(self) -> VideoWriter:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        return self

    def write(self, frame: np.ndarray) -> None:
        height, width = frame.shape[:2]
        if self._stream is None:
            self._size = (width, height)
            self._stream = imageio_ffmpeg.write_frames(
                str(self.path),
                self._size,
                fps=self.fps,
                codec="libx264",
                pix_fmt_in="bgr24",
                pix_fmt_out="yuv420p",
                # yuv420p needs even dimensions: pad an odd width or height by one pixel
                # instead of letting imageio rescale the picture.
                macro_block_size=1,
                output_params=["-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                               "-crf", str(self.crf), "-preset", "veryfast"]
                + ["-movflags", "+faststart"],
                ffmpeg_log_level="error",
            )
            self._stream.send(None)  # start the ffmpeg process
        elif (width, height) != self._size:
            raise ValueError(f"Frame size changed from {self._size} to {(width, height)}")
        self._stream.send(np.ascontiguousarray(frame, dtype=np.uint8).tobytes())
        self.frames_written += 1

    def close(self) -> None:
        if self._stream is not None:
            self._stream.close()
            self._stream = None

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()
