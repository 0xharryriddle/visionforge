"""Gradio demo: a platform video plus its geometry (edge, safety line, track, platform as YAML
text) -> the annotated video, the event log, the totals per train state and the timeline.

    python projects/platform-safety/app.py

The geometry belongs to one camera view, so the app starts on the bundled sample with the
geometry of ``config.yaml``; upload another video and redraw it to analyse your own footage.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import gradio as gr
import pandas as pd
from pipeline import (
    PlatformSafetyConfig,
    PlatformSafetyPipeline,
    draw_geometry,
    geometry_to_yaml,
    parse_geometry,
)
from pydantic import ValidationError

from core.app import launch, preview_frame, result_outputs, run_upload, to_rgb
from core.config import load_config
from core.models import Segmenter, build_segmenter

HERE = Path(__file__).resolve().parent
DEFAULTS = load_config(HERE / "config.yaml", PlatformSafetyConfig)
DEFAULT_GEOMETRY = geometry_to_yaml(DEFAULTS.geometry)
MODELS = ["yolo26n-seg.pt", "yolo26s-seg.pt", "yolo26m-seg.pt"]
STATE_COLUMNS = ["train_state", "video_s", "events", "person_s_beyond"]


@lru_cache(maxsize=2)
def get_segmenter(weights: str, confidence: float) -> Segmenter:
    """Build (and keep) the model so repeated runs do not reload the weights."""
    return build_segmenter(
        DEFAULTS.model.model_copy(update={"weights": weights, "confidence": confidence})
    )


def read_geometry(text: str):
    """Parse the geometry box, turning any mistake into a message for the user."""
    try:
        return parse_geometry(text or "")
    except (ValueError, ValidationError) as error:
        raise gr.Error(f"Geometry: {error}") from None


def preview(video: str | None, geometry_text: str):
    """First frame of the video with the geometry drawn on it."""
    if not video:
        return None
    return to_rgb(draw_geometry(preview_frame(video), read_geometry(geometry_text)))


def analyse(video: str | None, geometry_text: str, follow: bool, enter: float, leave: float,
            confidence: float, weights: str, max_seconds: float, progress=gr.Progress()):
    if not video:
        raise gr.Error("Upload a video (or click the sample) first.")
    geometry = read_geometry(geometry_text)
    people = DEFAULTS.people.model_copy(update={"enter_seconds": enter, "leave_seconds": leave})
    camera = DEFAULTS.camera.model_copy(update={"follow": follow})
    config = DEFAULTS.model_copy(update={"geometry": geometry, "people": people,
                                         "camera": camera})
    progress(0, desc="Loading model")
    pipeline = PlatformSafetyPipeline(config, segmenter=get_segmenter(weights, confidence))
    result = run_upload(pipeline, video, max_seconds=max_seconds, progress=progress)
    states = pd.DataFrame(result.summary["by_train_state"], columns=STATE_COLUMNS)
    chart = result.extras.get("chart")
    return (*result_outputs(result), states, None if chart is None else str(chart))


def build_demo() -> gr.Blocks:
    people = DEFAULTS.people
    with gr.Blocks(title="visionforge - platform safety") as demo:
        gr.Markdown(
            "# Platform safety\n"
            "Instance segmentation (YOLO-seg: people and trains) + ByteTrack + a platform "
            "geometry. A person is **beyond the line** when their feet (bottom-centre of the "
            "box) are in the strip between the safety line and the platform edge; the train is "
            "*none / arriving / standing / departing* from how much of the track zone train "
            "masks cover and how much they move. Crossing the line to board or alight while the "
            "train stands is logged as *boarding*, everything else as a *violation*. "
            "**A demo, not a safety system.**"
        )
        with gr.Row():
            with gr.Column():
                video = gr.Video(value=str(DEFAULTS.source), label="Input video",
                                 sources=["upload"])
                geometry_text = gr.Code(
                    value=DEFAULT_GEOMETRY, language="yaml", lines=7,
                    label="Geometry - YAML or JSON; points are fractions of the first frame "
                          "(x right, y down); edge and safety_line run in the same direction",
                )
                with gr.Row():
                    show = gr.Button("Preview geometry")
                    reset = gr.Button("Restore the sample's geometry")
                geometry_preview = gr.Image(label="Geometry on the first frame",
                                            interactive=False)
                follow = gr.Checkbox(value=DEFAULTS.camera.follow,
                                     label="Camera moves (hand-held): move the geometry with it")
                with gr.Row():
                    enter = gr.Slider(0, 2, value=people.enter_seconds, step=0.1,
                                      label="Enter (s) - beyond the line this long to start "
                                            "an event")
                    leave = gr.Slider(0, 2, value=people.leave_seconds, step=0.1,
                                      label="Leave (s) - behind it this long to end it")
                with gr.Row():
                    confidence = gr.Slider(0.05, 0.9, value=DEFAULTS.model.confidence,
                                           step=0.05, label="Confidence threshold")
                    weights = gr.Dropdown(MODELS, value=DEFAULTS.model.weights, label="Model")
                max_seconds = gr.Slider(0, 120, value=0, step=5,
                                        label="Process at most (seconds, 0 = whole video)")
                run = gr.Button("Watch the platform", variant="primary")
            with gr.Column():
                result_video = gr.Video(label="Annotated result", interactive=False)
                timeline = gr.Image(label="Timeline (train state, events)", interactive=False)
                table = gr.Dataframe(label="Events (times in seconds from the start)",
                                     interactive=False)
                states = gr.Dataframe(label="Per train state", interactive=False)
                files = gr.File(label="Summary files (JSON, CSV, PNG)", interactive=False)

        gr.Examples(examples=[[str(DEFAULTS.source), DEFAULT_GEOMETRY]],
                    inputs=[video, geometry_text], label="Sample video and its geometry")

        preview_io = {"fn": preview, "inputs": [video, geometry_text],
                      "outputs": geometry_preview, "show_progress": "hidden"}
        show.click(**preview_io, api_name="preview")
        for trigger in (video.change, geometry_text.blur):
            trigger(**preview_io, api_visibility="private")
        reset.click(lambda: DEFAULT_GEOMETRY, outputs=geometry_text,
                    api_visibility="private").then(**preview_io, api_visibility="private")
        demo.load(**preview_io, api_visibility="private")
        run.click(analyse,
                  inputs=[video, geometry_text, follow, enter, leave, confidence, weights,
                          max_seconds],
                  outputs=[result_video, table, files, states, timeline], api_name="analyse")
    return demo


if __name__ == "__main__":
    launch(build_demo())
