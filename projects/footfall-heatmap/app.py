"""Gradio demo: upload a fixed-camera video of people walking, place the counting line, get the
annotated video, the footfall heatmap and the entries/exits per time bin.

    python projects/footfall-heatmap/app.py
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import gradio as gr
from pipeline import FootfallConfig, FootfallPipeline

from core.annotate import draw_line
from core.app import launch, preview_frame, result_outputs, run_upload, to_rgb
from core.config import LineConfig, load_config
from core.models import Segmenter, build_segmenter

HERE = Path(__file__).resolve().parent
DEFAULTS = load_config(HERE / "config.yaml", FootfallConfig)
MODELS = ["yolo26n-seg.pt", "yolo26s-seg.pt", "yolo26m-seg.pt"]


@lru_cache(maxsize=2)
def get_segmenter(weights: str, confidence: float) -> Segmenter:
    """Build (and keep) the model so repeated runs do not reload the weights."""
    return build_segmenter(
        DEFAULTS.model.model_copy(update={"weights": weights, "confidence": confidence})
    )


def make_line(x1: float, y1: float, x2: float, y2: float) -> LineConfig:
    if (x1, y1) == (x2, y2):
        raise gr.Error("The two ends of the counting line must be different points.")
    return DEFAULTS.line.model_copy(update={"start": (x1, y1), "end": (x2, y2),
                                            "units": "relative"})


def preview(video: str | None, x1: float, y1: float, x2: float, y2: float):
    """First frame of the upload with the counting line drawn on it."""
    if not video:
        return None
    frame = preview_frame(video)
    height, width = frame.shape[:2]
    draw_line(frame, *make_line(x1, y1, x2, y2).to_pixels(width, height))
    return to_rgb(frame)


def analyse(video: str | None, x1: float, y1: float, x2: float, y2: float, bin_seconds: float,
            confidence: float, weights: str, max_seconds: float, progress=gr.Progress()):
    if not video:
        raise gr.Error("Upload a video (or click the example) first.")
    config = DEFAULTS.model_copy(update={"line": make_line(x1, y1, x2, y2),
                                         "bin_seconds": float(bin_seconds)})
    progress(0, desc="Loading model")
    pipeline = FootfallPipeline(config, segmenter=get_segmenter(weights, confidence))
    result = run_upload(pipeline, video, max_seconds=max_seconds, progress=progress)
    # The heatmap image is this project's extra output, written by pipeline.finish().
    video_path, table, files = result_outputs(result)
    return video_path, str(result.extras["heatmap"]), table, files


def build_demo() -> gr.Blocks:
    line = DEFAULTS.line
    with gr.Blocks(title="visionforge - footfall heatmap") as demo:
        gr.Markdown(
            "# Footfall heatmap\n"
            "Instance segmentation (YOLO-seg) + ByteTrack. People are counted once when their "
            "feet cross the line (the arrow points in the **in** direction), entries and exits "
            "are binned over time, and every tracked person's feet build up a heatmap of where "
            "people walk and stand."
        )
        with gr.Row():
            with gr.Column():
                video = gr.Video(label="Input video (fixed camera)", sources=["upload"])
                gr.Markdown("**Counting line** - positions as fractions of the frame")
                with gr.Row():
                    x1 = gr.Slider(0, 1, value=line.start[0], step=0.01, label="start x")
                    y1 = gr.Slider(0, 1, value=line.start[1], step=0.01, label="start y")
                with gr.Row():
                    x2 = gr.Slider(0, 1, value=line.end[0], step=0.01, label="end x")
                    y2 = gr.Slider(0, 1, value=line.end[1], step=0.01, label="end y")
                line_preview = gr.Image(label="Line preview (first frame)", interactive=False)
                with gr.Row():
                    confidence = gr.Slider(0.05, 0.9, value=DEFAULTS.model.confidence,
                                           step=0.05, label="Confidence threshold")
                    weights = gr.Dropdown(MODELS, value=DEFAULTS.model.weights, label="Model")
                with gr.Row():
                    bin_seconds = gr.Slider(1, 60, value=DEFAULTS.bin_seconds, step=1,
                                            label="Time bin (seconds)")
                    max_seconds = gr.Slider(0, 120, value=30, step=5,
                                            label="Process at most (seconds, 0 = whole video)")
                run = gr.Button("Analyse footfall", variant="primary")
            with gr.Column():
                result_video = gr.Video(label="Annotated result", interactive=False)
                heatmap = gr.Image(label="Footfall heatmap", type="filepath", format="png",
                                   interactive=False, buttons=["download", "fullscreen"])
                counts = gr.Dataframe(label="Entries / exits per time bin", interactive=False)
                files = gr.File(label="Summary files (JSON, CSV, PNG)", interactive=False)

        gr.Examples(examples=[[str(DEFAULTS.source)]], inputs=[video], label="Sample video")

        line_inputs = [video, x1, y1, x2, y2]
        for component in line_inputs:
            component.change(preview, inputs=line_inputs, outputs=line_preview,
                             show_progress="hidden")
        run.click(analyse,
                  inputs=[*line_inputs, bin_seconds, confidence, weights, max_seconds],
                  outputs=[result_video, heatmap, counts, files])
    return demo


if __name__ == "__main__":
    launch(build_demo())
