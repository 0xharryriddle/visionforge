"""The search stage: load an index, answer queries, write the tables, pictures and video.

Used by ``run.py`` (``--search-only`` and after indexing) and by ``app.py``. It reads the index
file and, for pictures, the video; it never imports the model, torch or supervision.
"""

from __future__ import annotations

import json
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import cv2
from logic import (
    MomentSettings,
    SearchResult,
    VideoIndex,
    Vocabulary,
    count_rows,
    moment_rows,
    search,
)
from report import best_frame_picture, caption, clock, colour, contact_sheet, draw_box, timeline

from core.runner import write_table
from core.video import VideoWriter


@dataclass
class Answer:
    index: VideoIndex
    results: list[SearchResult]
    seconds: float
    """Time to load the index and answer every query."""
    files: dict[str, Path] = field(default_factory=dict)


def answer(index_path: str | Path, queries: Sequence[str], settings: MomentSettings,
           vocabulary: Vocabulary | None = None) -> Answer:
    """Load the index and answer ``queries`` from it (no model, no video)."""
    started = time.perf_counter()
    index = VideoIndex.load(index_path)
    vocabulary = vocabulary or Vocabulary.from_file()
    results = [search(index, query, vocabulary, settings) for query in queries]
    return Answer(index, results, time.perf_counter() - started)


def read_frames_at(video: Path, frames: Sequence[int]) -> dict:
    """The frames ``frames`` of ``video`` (BGR), read in one pass, by index."""
    wanted = sorted(set(frames))
    pictures = {}
    if not wanted:
        return pictures
    capture = cv2.VideoCapture(str(video))
    try:
        position = 0
        for frame_index in wanted:
            if frame_index - position > 60:  # far ahead: seek instead of decoding everything
                capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
                position = frame_index
            ok, picture = False, None
            while position <= frame_index:
                ok, picture = capture.read()
                position += 1
                if not ok:
                    break
            if ok:
                pictures[frame_index] = picture
    finally:
        capture.release()
    return pictures


def write_outputs(result: Answer, output_dir: str | Path, stem: str, video: Path | None,
                  settings: MomentSettings, *, video_mode: str = "none", pad_s: float = 0.5,
                  columns: int = 4, max_tiles: int = 36) -> dict[str, Path]:
    """Write the moments table, per-frame counts, the JSON answer, the contact sheet, the
    timeline and (``video_mode`` ``"moments"`` or ``"full"``) a result video."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    index, results = result.index, result.results
    files: dict[str, Path] = {}
    files["moments"] = write_table(output_dir / f"{stem}_moments.csv", moment_rows(results))
    files["counts"] = write_table(output_dir / f"{stem}_counts.csv",
                                  count_rows(index, results, settings.confidence))
    files["answers"] = output_dir / f"{stem}_search.json"
    files["answers"].write_text(json.dumps(answers_json(result, settings), indent=2),
                                encoding="utf-8")

    hit_times = [sorted({index.time(frame) for m in r.moments for frame in m.frame_hits})
                 for r in results]
    found = sum(1 for r in results if r.moments)
    strip = timeline(index.duration_s, results, hit_times, index.step_s,
                     title=f"{index.source}: {found} of {len(results)} queries found, "
                           f"{clock(index.duration_s)} of video")
    files["timeline"] = output_dir / f"{stem}_timeline.png"
    cv2.imwrite(str(files["timeline"]), strip)

    usable = video is not None and Path(video).is_file()
    ranked = sorted(((position, number, moment) for position, r in enumerate(results)
                     for number, moment in enumerate(r.moments, start=1)),
                    key=lambda item: (item[2].rank, item[0], item[2].start_s))
    shown = sorted(ranked[:max_tiles], key=lambda item: (item[0], item[2].start_s))
    pictures = read_frames_at(Path(video), [m.best_frame for _, _, m in shown]) if usable \
        else {}
    tiles = []
    for position, number, moment in shown:
        frame = pictures.get(moment.best_frame)
        if frame is None:
            continue
        color = colour(position)
        tiles.append((f"{results[position].query} #{number}  {clock(moment.start_s)}-"
                      f"{clock(moment.end_s)} ({moment.duration_s:.1f} s)",
                      f"best {clock(moment.best_s)}: {moment.best_name} "
                      f"{moment.best_conf:.2f}, {moment.most_at_once} at once, {moment.where}",
                      best_frame_picture(frame, moment, color), color))
    total = sum(len(r.moments) for r in results)
    title = f"{index.source}: best frame of {len(tiles)} of {total} moments"
    if not usable:
        title += " (video not found: no pictures)"
    files["sheet"] = output_dir / f"{stem}_contact_sheet.png"
    cv2.imwrite(str(files["sheet"]), contact_sheet(tiles, columns=columns, title=title))

    if video_mode != "none" and usable and total:
        name = "moments" if video_mode == "moments" else "matches"
        files["video"] = write_result_video(result, Path(video),
                                            output_dir / f"{stem}_{name}.mp4",
                                            only_moments=video_mode == "moments", pad_s=pad_s)
    return files


def answers_json(result: Answer, settings: MomentSettings) -> dict:
    return {
        "index_source": result.index.source,
        "settings": {"confidence": settings.confidence, "gap_s": settings.gap_s,
                     "min_hits": settings.min_hits, "track_share": settings.track_share},
        "answered_ms": round(result.seconds * 1000, 1),
        "queries": [
            {
                "query": r.query,
                "status": r.status,
                "message": r.message,
                "names_searched": list(r.mapping.names),
                "mapped_as": r.mapping.how,
                "suggestions": list(r.mapping.suggestions),
                "names_in_video": r.seen,
                "moments": [
                    {"moment": number, "rank": m.rank, "start_s": round(m.start_s, 3),
                     "end_s": round(m.end_s, 3), "duration_s": round(m.duration_s, 3),
                     "sampled_frames_with_hit": m.hits, "peak_conf": round(m.peak_conf, 3),
                     "most_at_once": m.most_at_once, "objects_linked": m.tracks,
                     "names": m.names, "where": m.where, "best_frame": m.best_frame,
                     "best_s": round(m.best_s, 3), "best_box": [round(v) for v in m.best_box],
                     "best_name": m.best_name, "best_conf": round(m.best_conf, 3)}
                    for number, m in enumerate(r.moments, start=1)
                ],
            }
            for r in result.results
        ],
    }


def write_result_video(result: Answer, video: Path, path: Path, *, only_moments: bool,
                       pad_s: float = 0.5) -> Path:
    """The video with every match boxed and captioned; with ``only_moments``, only the
    moments (each padded by ``pad_s``), one after the other."""
    index = result.index
    fps = index.fps
    spans = sorted((max(0.0, m.start_s - pad_s), m.end_s + pad_s)
                   for r in result.results for m in r.moments)
    merged: list[list[float]] = []
    for start, end in spans:
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    # For each query: sampled frame -> hits, and the moments to caption.
    per_query = [(position, r, {f: hits for m in r.moments for f, hits in m.frame_hits.items()})
                 for position, r in enumerate(result.results)]
    sampled = index.sampled
    capture = cv2.VideoCapture(str(video))
    position_in_sampled = 0
    try:
        with VideoWriter(path, fps=fps) as writer:
            frame_index = -1
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                frame_index += 1
                seconds = frame_index / fps
                if only_moments and not any(start <= seconds < end for start, end in merged):
                    continue
                while (position_in_sampled + 1 < len(sampled)
                       and sampled[position_in_sampled + 1] <= frame_index):
                    position_in_sampled += 1
                current = sampled[position_in_sampled] if sampled else -1
                image = frame.copy()
                lines = []
                for position, r, hits_by_frame in per_query:
                    color = colour(position)
                    for detection in hits_by_frame.get(current, []):
                        draw_box(image, detection.box, color,
                                 f"{r.query}: {detection.name} {detection.conf:.2f}")
                    for number, m in enumerate(r.moments, start=1):
                        if m.start_s - 1e-9 <= seconds < m.end_s:
                            lines.append(f"{r.query} #{number}  {clock(m.start_s)}-"
                                         f"{clock(m.end_s)}")
                head = f"{index.source}  {clock(seconds)}"
                writer.write(caption(image, [head + ("   " + "   ".join(lines) if lines
                                                     else "")]))
    finally:
        capture.release()
    return path
