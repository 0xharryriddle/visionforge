"""Gradio demo: upload a video, get every legible text (signs, container codes, labels) as one
entry per physical text - when it was first and last seen, where, how sure - and search it.

    python projects/text-reading/app.py
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import gradio as gr
import pandas as pd
from logic import match_score
from pipeline import TextReadingConfig, TextReadingPipeline
from text_model import TextSpotter

from core.app import launch, result_outputs, run_upload
from core.config import load_config

HERE = Path(__file__).resolve().parent
DEFAULTS = load_config(HERE / "config.yaml", TextReadingConfig)
SIZES = [640, 960, 1280]
LOG_COLUMNS = ["id", "text", "first_seen", "last_seen", "readings", "best_confidence",
               "agreement", "where"]


@lru_cache(maxsize=3)
def get_spotter(imgsz: int) -> TextSpotter:
    """Build (and keep) the models so repeated runs do not reload the weights."""
    return TextSpotter(DEFAULTS.model.model_copy(update={"imgsz": int(imgsz)}),
                       DEFAULTS.recognizer)


def parse_words(text: str) -> list[str]:
    words = [word.strip() for word in (text or "").split(",")]
    return [word for word in words if word]


def search_log(log: list[dict], text: str, min_similarity: float) -> pd.DataFrame:
    """Rows of the last result's log that contain one of the words (no re-run needed)."""
    rows = []
    for word in parse_words(text):
        for entry in log or []:
            try:
                score = match_score(word, entry["text"])
            except ValueError:
                raise gr.Error(f"{word!r} has no letters or digits to search for.") from None
            if score >= min_similarity:
                rows.append({"word": word, "match": round(score, 2),
                             **{key: entry[key] for key in LOG_COLUMNS}})
    return pd.DataFrame(rows, columns=["word", "match", *LOG_COLUMNS])


def analyse(video: str | None, find_text: str, read_every: int, imgsz: int,
            min_readings: int, min_similarity: float, max_seconds: float,
            progress=gr.Progress()):
    if not video:
        raise gr.Error("Upload a video (or click the example) first.")
    try:
        config = DEFAULTS.model_copy(update={
            "find": parse_words(find_text),
            "find_similarity": float(min_similarity),
            "read_every": int(read_every),
            "min_readings": int(min_readings),
            "model": DEFAULTS.model.model_copy(update={"imgsz": int(imgsz)}),
        })
        config = TextReadingConfig.model_validate(config.model_dump())
    except ValueError as error:
        raise gr.Error(str(error)) from None
    progress(0, desc="Loading models")
    pipeline = TextReadingPipeline(config, model=get_spotter(int(imgsz)))
    result = run_upload(pipeline, video, max_seconds=max_seconds, progress=progress)
    video_path, _, files = result_outputs(result)
    summary = result.summary
    log = summary["log"]
    words = summary["words"]
    headline = (f"**{summary['entries']} texts** in the log, from {summary['frames_read']} "
                f"frames read ({words['recognised']} words recognised, "
                f"{words['not_read_settled']} known words not read again).")
    table = pd.DataFrame([{key: entry[key] for key in LOG_COLUMNS} for entry in log],
                         columns=LOG_COLUMNS)
    found = search_log(log, find_text, min_similarity)
    return (video_path, headline, table, str(result.extras["log image"]), found, files, log)


def build_demo() -> gr.Blocks:
    with gr.Blocks(title="visionforge - text reading") as demo:
        gr.Markdown(
            "# Text reading\n"
            "A YOLO26 text detector finds every word, a PP-OCRv6 recognizer reads it, and the "
            "readings of the same physical text on different frames are merged into **one "
            "entry** (voted text, first and last seen, where). Search the log for a word - a "
            "container code, a company, a route number. Works on Latin script (and Chinese, "
            "Japanese); the first run downloads 83 MB of weights."
        )
        log_state = gr.State([])
        with gr.Row():
            with gr.Column():
                video = gr.Video(label="Input video", sources=["upload"])
                find_text = gr.Textbox(label="Search for (comma-separated words)",
                                       placeholder="UETU, maersk")
                with gr.Row():
                    read_every = gr.Slider(1, 15, value=DEFAULTS.read_every, step=1,
                                           label="Read every N-th frame")
                    imgsz = gr.Dropdown(SIZES, value=DEFAULTS.model.imgsz,
                                        label="Detector input size")
                with gr.Row():
                    min_readings = gr.Slider(1, 10, value=DEFAULTS.min_readings, step=1,
                                             label="Readings before a text counts")
                    min_similarity = gr.Slider(0.5, 1.0, value=DEFAULTS.find_similarity,
                                               step=0.05,
                                               label="Search tolerance (1 = exact)")
                max_seconds = gr.Slider(0, 120, value=30, step=5,
                                        label="Process at most (seconds, 0 = whole video)")
                run = gr.Button("Read the text", variant="primary")
            with gr.Column():
                result_video = gr.Video(label="Annotated result", interactive=False)
                headline = gr.Markdown()
                found = gr.Dataframe(label="Search results", interactive=False)
                search = gr.Button("Search the log again (no re-run)")
                table = gr.Dataframe(label="Text log", interactive=False)
                log_image = gr.Image(label="Text log with the best crop of every entry",
                                     type="filepath", interactive=False,
                                     buttons=["download", "fullscreen"])
                files = gr.File(label="Files (JSON, CSV log, every reading, log picture)",
                                interactive=False)

        gr.Examples(examples=[[str(DEFAULTS.source), "UETU, maersk"]],
                    inputs=[video, find_text], label="Sample video")
        run.click(analyse,
                  inputs=[video, find_text, read_every, imgsz, min_readings, min_similarity,
                          max_seconds],
                  outputs=[result_video, headline, table, log_image, found, files, log_state])
        search.click(search_log, inputs=[log_state, find_text, min_similarity], outputs=found)
    return demo


if __name__ == "__main__":
    launch(build_demo())
