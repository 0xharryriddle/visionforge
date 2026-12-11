"""Gradio demo: draw a queue lane and a service zone (as YAML/JSON text) over a video, get the
annotated video, the queue length over time, how fast people are served and the wait if you
join now.

    python projects/queue-monitor/app.py

The lane and the service zone belong to a camera view, so the app starts on the bundled sample
with the polygons of ``config.yaml``; upload another video and edit them for your own footage.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import gradio as gr
from pipeline import (
    QueueMonitorConfig,
    QueueMonitorPipeline,
    draw_geometry,
    format_seconds,
    geometry_to_yaml,
    parse_geometry,
)
from pydantic import ValidationError

from core.app import launch, preview_frame, result_outputs, run_upload, to_rgb
from core.config import PolygonConfig, load_config
from core.models import Segmenter, build_segmenter

HERE = Path(__file__).resolve().parent
DEFAULTS = load_config(HERE / "config.yaml", QueueMonitorConfig)
DEFAULT_GEOMETRY = geometry_to_yaml(DEFAULTS.lane, DEFAULTS.service)
MODELS = ["yolo26n-seg.pt", "yolo26s-seg.pt", "yolo26m-seg.pt"]


@lru_cache(maxsize=2)
def get_segmenter(weights: str, confidence: float) -> Segmenter:
    """Build (and keep) the model so repeated runs do not reload the weights."""
    return build_segmenter(
        DEFAULTS.model.model_copy(update={"weights": weights, "confidence": confidence})
    )


def read_geometry(text: str) -> tuple[PolygonConfig, PolygonConfig]:
    """Parse the geometry box, turning any mistake into a message for the user."""
    try:
        return parse_geometry(text or "")
    except (ValueError, ValidationError) as error:
        raise gr.Error(f"Lane / service zone: {error}") from None


def preview(video: str | None, geometry_text: str):
    """First frame of the video with the lane and the service zone drawn on it."""
    if not video:
        return None
    lane, service = read_geometry(geometry_text)
    frame = preview_frame(video)
    height, width = frame.shape[:2]
    draw_geometry(frame, lane.to_pixels(width, height, exact=True),
                  service.to_pixels(width, height, exact=True))
    return to_rgb(frame)


def headline(summary: dict) -> str:
    return (
        f"**Queue** now {summary['queue_now']}, mean {summary['queue_mean']}, "
        f"max {summary['queue_max']}  \n"
        f"**Served** {summary['served']} in {summary['duration_s']:.0f} s "
        f"({summary['served_per_min']} per min), one every "
        f"{format_seconds(summary['mean_time_per_serve_s'])}  \n"
        f"**Wait if you join now** {format_seconds(summary['wait_if_you_join_now_s'])}; "
        f"mean wait by Little's law {format_seconds(summary['little_mean_wait_s'])}"
    )


def analyse(video: str | None, geometry_text: str, smooth: float, serve: float,
            confidence: float, weights: str, max_seconds: float, progress=gr.Progress()):
    if not video:
        raise gr.Error("Upload a video (or click the sample) first.")
    lane, service = read_geometry(geometry_text)
    rules = DEFAULTS.rules.model_copy(update={"smooth_seconds": smooth, "serve_seconds": serve})
    config = DEFAULTS.model_copy(update={"lane": lane, "service": service, "rules": rules})
    progress(0, desc="Loading model")
    pipeline = QueueMonitorPipeline(config, segmenter=get_segmenter(weights, confidence))
    result = run_upload(pipeline, video, max_seconds=max_seconds, progress=progress)
    return (*result_outputs(result), headline(result.summary))


def build_demo() -> gr.Blocks:
    rules = DEFAULTS.rules
    with gr.Blocks(title="visionforge - queue monitor") as demo:
        gr.Markdown(
            "# Queue monitor\n"
            "Instance segmentation (YOLO-seg) + ByteTrack + two floor polygons. The **queue "
            "length** is the number of people whose feet are in the lane (averaged over the "
            "last second); a person who steps from the lane into the service zone counts as "
            "**served**; the **wait if you join now** is queue length x time per serve. For a "
            "single-file queue seen from the side. The sample and its polygons are loaded; "
            "upload another video and redraw them for your own camera."
        )
        with gr.Row():
            with gr.Column():
                video = gr.Video(value=str(DEFAULTS.source), label="Input video",
                                 sources=["upload"])
                geometry_text = gr.Code(
                    value=DEFAULT_GEOMETRY, language="yaml", lines=4,
                    label="Lane and service zone - YAML or JSON; points are fractions of the "
                          "frame (x right, y down), at least 3 each",
                )
                with gr.Row():
                    show = gr.Button("Preview polygons")
                    reset = gr.Button("Restore the sample's polygons")
                geometry_preview = gr.Image(label="Polygons on the first frame",
                                            interactive=False)
                with gr.Row():
                    smooth = gr.Slider(0, 5, value=rules.smooth_seconds, step=0.25,
                                       label="Smoothing (s) - queue length = mean count over "
                                             "this time")
                    serve = gr.Slider(0, 3, value=rules.serve_seconds, step=0.1,
                                      label="Time at the service point that counts as served (s)")
                with gr.Row():
                    confidence = gr.Slider(0.05, 0.9, value=DEFAULTS.model.confidence,
                                           step=0.05, label="Confidence threshold")
                    weights = gr.Dropdown(MODELS, value=DEFAULTS.model.weights, label="Model")
                max_seconds = gr.Slider(0, 120, value=30, step=5,
                                        label="Process at most (seconds, 0 = whole video)")
                run = gr.Button("Measure the queue", variant="primary")
            with gr.Column():
                result_video = gr.Video(label="Annotated result", interactive=False)
                summary = gr.Markdown()
                table = gr.Dataframe(label="Per time bin", interactive=False)
                files = gr.File(label="Result files (JSON, CSV, chart)", interactive=False)

        gr.Examples(examples=[[str(DEFAULTS.source), DEFAULT_GEOMETRY]],
                    inputs=[video, geometry_text], label="Sample video and its polygons")

        preview_io = {"fn": preview, "inputs": [video, geometry_text],
                      "outputs": geometry_preview, "show_progress": "hidden"}
        show.click(**preview_io, api_name="preview")
        for trigger in (video.change, geometry_text.blur):
            trigger(**preview_io, api_visibility="private")
        reset.click(lambda: DEFAULT_GEOMETRY, outputs=geometry_text,
                    api_visibility="private").then(**preview_io, api_visibility="private")
        demo.load(**preview_io, api_visibility="private")
        run.click(analyse,
                  inputs=[video, geometry_text, smooth, serve, confidence, weights, max_seconds],
                  outputs=[result_video, table, files, summary], api_name="analyse")
    return demo


if __name__ == "__main__":
    launch(build_demo())
