"""Gradio demo: upload a video, name the fruit to look for, optionally place a counting line,
get the annotated video and the counts.

    python projects/fruit-counting/app.py
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import gradio as gr
from pipeline import FruitCountingConfig, FruitCountingPipeline

from core.annotate import draw_line
from core.app import launch, preview_frame, result_outputs, run_upload, to_rgb
from core.config import LineConfig, load_config
from core.models import Segmenter, build_segmenter
from core.models.yoloe_seg import parse_prompts, parse_synonyms

HERE = Path(__file__).resolve().parent
DEFAULTS = load_config(HERE / "config.yaml", FruitCountingConfig)
DEFAULT_LINE = DEFAULTS.line or LineConfig(start=(0.5, 0.05), end=(0.5, 0.95))
MODELS = [
    ("yoloe-26n-seg-pf.pt - prompt-free, nano", "yoloe-26n-seg-pf.pt"),
    ("yoloe-26s-seg-pf.pt - prompt-free, small", "yoloe-26s-seg-pf.pt"),
    ("yoloe-26m-seg-pf.pt - prompt-free, medium", "yoloe-26m-seg-pf.pt"),
    ("yoloe-26n-seg.pt - free text (needs the CLIP package)", "yoloe-26n-seg.pt"),
]


@lru_cache(maxsize=2)
def get_segmenter(weights: str, prompts: tuple[str, ...], synonyms: tuple, confidence: float,
                  ) -> Segmenter:
    """Build (and keep) the model so repeated runs do not reload the weights."""
    options = {**DEFAULTS.model.options, "synonyms": {key: list(names) for key, names in synonyms}}
    return build_segmenter(DEFAULTS.model.model_copy(update={
        "weights": weights, "classes": list(prompts), "confidence": confidence,
        "options": options}))


def synonyms_text(synonyms: dict) -> str:
    return "; ".join(f"{key}: {', '.join(names)}" for key, names in synonyms.items())


def make_line(use_line: bool, x1: float, y1: float, x2: float, y2: float) -> LineConfig | None:
    if not use_line:
        return None
    if (x1, y1) == (x2, y2):
        raise gr.Error("The two ends of the counting line must be different points.")
    return DEFAULT_LINE.model_copy(update={"start": (x1, y1), "end": (x2, y2),
                                           "units": "relative"})


def preview(video: str | None, use_line: bool, x1: float, y1: float, x2: float, y2: float):
    """First frame of the upload, with the counting line if one is used."""
    if not video:
        return None
    frame = preview_frame(video)
    line = make_line(use_line, x1, y1, x2, y2)
    if line is not None:
        height, width = frame.shape[:2]
        draw_line(frame, *line.to_pixels(width, height))
    return to_rgb(frame)


def analyse(video: str | None, use_line: bool, x1: float, y1: float, x2: float, y2: float,
            prompts: str, synonyms: str, confidence: float, weights: str, max_seconds: float,
            progress=gr.Progress()):
    if not video:
        raise gr.Error("Upload a video (or click the sample) first.")
    try:
        names = tuple(parse_prompts(prompts))
        groups = tuple((key, tuple(values)) for key, values in parse_synonyms(synonyms).items())
        progress(0, desc="Loading model")
        segmenter = get_segmenter(weights, names, groups, confidence)
    except (ValueError, RuntimeError) as error:  # unknown fruit name, missing CLIP package
        raise gr.Error(str(error)) from None
    config = DEFAULTS.model_copy(update={"line": make_line(use_line, x1, y1, x2, y2)})
    pipeline = FruitCountingPipeline(config, segmenter=segmenter)
    return result_outputs(run_upload(pipeline, video, max_seconds=max_seconds,
                                     progress=progress))


def build_demo() -> gr.Blocks:
    line = DEFAULT_LINE
    with gr.Blocks(title="visionforge - fruit counting") as demo:
        gr.Markdown(
            "# Fruit counting\n"
            "Open-vocabulary instance segmentation (YOLOE) + ByteTrack. Name the fruit, e.g. "
            "`apple` or `orange, lemon`. **With a line** (conveyor, sorting line) each fruit is "
            "counted once when it crosses it; **without** (a camera moving over a crate or "
            "along a tree) you get the number of distinct fruit tracked and how many are in view."
        )
        with gr.Row():
            with gr.Column():
                video = gr.Video(label="Input video", sources=["upload"])
                prompts = gr.Textbox(value=", ".join(DEFAULTS.model.classes),
                                     label="Fruit to count (comma-separated)",
                                     info="Prompt-free models know 4,585 names: apple, orange, "
                                          "lemon, lime, pear, peach, tomato, banana ...")
                synonyms = gr.Textbox(
                    value=synonyms_text(DEFAULTS.model.options.get("synonyms", {})),
                    label="Look-alike names counted as that fruit (optional)",
                    info="fruit: name, name; fruit: name ... The prompt-free model often gives "
                         "a fruit a look-alike's name (these lemons mostly score as 'apple').")
                use_line = gr.Checkbox(value=DEFAULTS.line is not None,
                                       label="Count crossings of a line (moving fruit)")
                with gr.Row():
                    x1 = gr.Slider(0, 1, value=line.start[0], step=0.01, label="line start x")
                    y1 = gr.Slider(0, 1, value=line.start[1], step=0.01, label="line start y")
                with gr.Row():
                    x2 = gr.Slider(0, 1, value=line.end[0], step=0.01, label="line end x")
                    y2 = gr.Slider(0, 1, value=line.end[1], step=0.01, label="line end y")
                line_preview = gr.Image(label="Preview (first frame)", interactive=False)
                with gr.Row():
                    confidence = gr.Slider(0.05, 0.9, value=DEFAULTS.model.confidence,
                                           step=0.05, label="Confidence threshold")
                    weights = gr.Dropdown(MODELS, value=DEFAULTS.model.weights, label="Model")
                max_seconds = gr.Slider(0, 120, value=30, step=5,
                                        label="Process at most (seconds, 0 = whole video)")
                run = gr.Button("Count fruit", variant="primary")
            with gr.Column():
                result_video = gr.Video(label="Annotated result", interactive=False)
                counts = gr.Dataframe(label="Counts by fruit", interactive=False)
                files = gr.File(label="Summary files (JSON, CSV)", interactive=False)

        gr.Examples(examples=[[str(DEFAULTS.source)]], inputs=[video], label="Sample video")

        line_inputs = [video, use_line, x1, y1, x2, y2]
        for component in line_inputs:
            component.change(preview, inputs=line_inputs, outputs=line_preview,
                             show_progress="hidden")
        run.click(analyse,
                  inputs=[*line_inputs, prompts, synonyms, confidence, weights, max_seconds],
                  outputs=[result_video, counts, files])
    return demo


if __name__ == "__main__":
    launch(build_demo())
