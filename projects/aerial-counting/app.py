"""Gradio demo: upload top-down drone footage, pick the classes, get the annotated video, the
counts per class, a heading rose and the per-object table.

    python projects/aerial-counting/app.py
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import gradio as gr
from pipeline import AerialCountingConfig, AerialCountingPipeline, CountingConfig, SurveyConfig

from core.annotate import draw_line
from core.app import launch, preview_frame, result_outputs, run_upload, to_rgb
from core.config import LineConfig, load_config
from core.models import Segmenter, build_segmenter

HERE = Path(__file__).resolve().parent
DEFAULTS = load_config(HERE / "config.yaml", AerialCountingConfig)
DEFAULT_LINE = DEFAULTS.line or LineConfig(start=(0.3, 0.2), end=(0.3, 0.95))
DOTA_CLASSES = [
    "plane", "ship", "storage tank", "baseball diamond", "tennis court", "basketball court",
    "ground track field", "harbor", "bridge", "large vehicle", "small vehicle", "helicopter",
    "roundabout", "soccer ball field", "swimming pool",
]
MODELS = [
    ("yolo26n-obb.pt - nano (fastest)", "yolo26n-obb.pt"),
    ("yolo26s-obb.pt - small", "yolo26s-obb.pt"),
    ("yolo26m-obb.pt - medium", "yolo26m-obb.pt"),
]


@lru_cache(maxsize=2)
def get_segmenter(weights: str, classes: tuple[str, ...], confidence: float) -> Segmenter:
    """Build (and keep) the model so repeated runs do not reload the weights."""
    return build_segmenter(DEFAULTS.model.model_copy(update={
        "weights": weights, "classes": list(classes), "confidence": confidence}))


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


def analyse(video: str | None, classes: list[str], confidence: float, camera: str,
            metres_per_pixel: float, use_line: bool, x1: float, y1: float, x2: float, y2: float,
            weights: str, max_seconds: float, progress=gr.Progress()):
    if not video:
        raise gr.Error("Upload a video (or click the sample) first.")
    if not classes:
        raise gr.Error("Tick at least one class to count.")
    progress(0, desc="Loading model")
    ordered = tuple(name for name in DOTA_CLASSES if name in classes)
    segmenter = get_segmenter(weights, ordered, confidence)
    config = DEFAULTS.model_copy(update={
        "line": make_line(use_line, x1, y1, x2, y2),
        "counting": CountingConfig(camera=camera,
                                   min_track_frames=DEFAULTS.counting.min_track_frames),
        "survey": SurveyConfig(**{**DEFAULTS.survey.model_dump(),
                                  "metres_per_pixel": metres_per_pixel or None}),
    })
    pipeline = AerialCountingPipeline(config, segmenter=segmenter)
    result = run_upload(pipeline, video, max_seconds=max_seconds, progress=progress)
    chart = result.extras.get("headings")
    return (*result_outputs(result), str(chart) if chart else None)


def build_demo() -> gr.Blocks:
    line = DEFAULT_LINE
    with gr.Blocks(title="visionforge - aerial counting") as demo:
        gr.Markdown(
            "# Aerial counting\n"
            "Oriented-box detection (YOLO26-OBB, trained on DOTA aerial imagery) + ByteTrack. "
            "Counts each class, and measures the length, width and heading of every object "
            "from its rotated box. **The camera must look straight down (or nearly)**: the "
            "model was trained on overhead imagery and finds little in oblique shots. On a "
            "hovering drone read **seen** (distinct objects); on a moving drone read the "
            "**median in view**."
        )
        with gr.Row():
            with gr.Column():
                video = gr.Video(label="Input video", sources=["upload"])
                classes = gr.CheckboxGroup(DOTA_CLASSES, value=DEFAULTS.model.classes,
                                           label="Classes to count (DOTA v1)")
                with gr.Row():
                    confidence = gr.Slider(0.05, 0.9, value=DEFAULTS.model.confidence,
                                           step=0.05, label="Confidence threshold")
                    camera = gr.Radio(["fixed", "moving"], value=DEFAULTS.counting.camera,
                                      label="Camera",
                                      info="fixed: count distinct objects; moving: per frame")
                metres_per_pixel = gr.Number(
                    value=DEFAULTS.survey.metres_per_pixel or 0, minimum=0,
                    label="Ground sample distance (metres per pixel, 0 = unknown)")
                use_line = gr.Checkbox(value=DEFAULTS.line is not None,
                                       label="Also count crossings of a line (traffic)")
                with gr.Row():
                    x1 = gr.Slider(0, 1, value=line.start[0], step=0.01, label="line start x")
                    y1 = gr.Slider(0, 1, value=line.start[1], step=0.01, label="line start y")
                with gr.Row():
                    x2 = gr.Slider(0, 1, value=line.end[0], step=0.01, label="line end x")
                    y2 = gr.Slider(0, 1, value=line.end[1], step=0.01, label="line end y")
                line_preview = gr.Image(label="Preview (first frame)", interactive=False)
                with gr.Row():
                    weights = gr.Dropdown(MODELS, value=DEFAULTS.model.weights, label="Model")
                    max_seconds = gr.Slider(0, 120, value=30, step=5,
                                            label="Process at most (seconds, 0 = whole video)")
                run = gr.Button("Count objects", variant="primary")
            with gr.Column():
                result_video = gr.Video(label="Annotated result", interactive=False)
                counts = gr.Dataframe(label="Counts and median sizes by class",
                                      interactive=False)
                chart = gr.Image(label="Headings (degrees, modulo 180)", interactive=False)
                files = gr.File(label="Result files (JSON, CSVs, chart)", interactive=False)

        gr.Examples(examples=[[str(DEFAULTS.source)]], inputs=[video], label="Sample video")

        line_inputs = [video, use_line, x1, y1, x2, y2]
        for component in line_inputs:
            component.change(preview, inputs=line_inputs, outputs=line_preview,
                             show_progress="hidden")
        run.click(analyse,
                  inputs=[video, classes, confidence, camera, metres_per_pixel, use_line,
                          x1, y1, x2, y2, weights, max_seconds],
                  outputs=[result_video, counts, files, chart])
    return demo


if __name__ == "__main__":
    launch(build_demo())
