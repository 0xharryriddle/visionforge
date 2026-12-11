"""Gradio demo: run the parking-occupancy pipeline on the sample (or an upload), with the slot
polygons editable as YAML/JSON and previewed on the first frame.

    python projects/parking-occupancy/app.py
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import gradio as gr
import pandas as pd
from pipeline import (
    ParkingOccupancyConfig,
    ParkingOccupancyPipeline,
    parse_slots,
    slots_to_yaml,
)
from preview_slots import render_preview

from core.app import launch, preview_frame, result_outputs, run_upload, to_rgb
from core.config import load_config
from core.models import Segmenter, build_segmenter

HERE = Path(__file__).resolve().parent
DEFAULTS = load_config(HERE / "config.yaml", ParkingOccupancyConfig)
DEFAULT_SLOTS = slots_to_yaml(DEFAULTS.slots)
MODELS = ["yolo26n-seg.pt", "yolo26s-seg.pt", "yolo26m-seg.pt"]


@lru_cache(maxsize=2)
def get_segmenter(weights: str, confidence: float) -> Segmenter:
    """Build (and keep) the model so repeated runs do not reload the weights."""
    return build_segmenter(
        DEFAULTS.model.model_copy(update={"weights": weights, "confidence": confidence})
    )


def read_slots(text: str):
    try:
        return parse_slots(text)
    except Exception as error:  # YAML syntax or schema errors, shown to the user as-is
        raise gr.Error(f"Could not read the slots: {error}") from None


def preview(video: str | None, slots_text: str, grid: bool):
    """First frame of the video with the slots drawn on it, plus a status line."""
    if not video:
        return None, "Upload a video (or use the sample) to preview the slots."
    frame = preview_frame(video)
    try:
        slots = parse_slots(slots_text)
    except Exception as error:
        return to_rgb(render_preview(frame, [], grid=grid)), f"**Slots not valid:** {error}"
    return to_rgb(render_preview(frame, slots, grid=grid)), f"{len(slots)} slots."


def analyse(video: str | None, slots_text: str, confidence: float, weights: str,
            occupy: float, release: float, max_seconds: float, progress=gr.Progress()):
    if not video:
        raise gr.Error("Upload a video (or use the sample) first.")
    occupancy = DEFAULTS.occupancy.model_copy(
        update={"occupy_seconds": occupy, "release_seconds": release}
    )
    config = DEFAULTS.model_copy(update={"slots": read_slots(slots_text), "occupancy": occupancy})
    progress(0, desc="Loading model")
    pipeline = ParkingOccupancyPipeline(config, segmenter=get_segmenter(weights, confidence))
    result = run_upload(pipeline, video, max_seconds=max_seconds, progress=progress)
    video_path, table, files = result_outputs(result)
    timeline = pd.DataFrame(result.summary["free_timeline"])
    return video_path, table, timeline, files


def build_demo() -> gr.Blocks:
    with gr.Blocks(title="visionforge - parking occupancy") as demo:
        gr.Markdown(
            "# Parking occupancy\n"
            "Instance segmentation (YOLO-seg) + one polygon per parking slot. A slot is "
            "**occupied** (red) when a vehicle standing in it covers enough of its outline "
            "for long enough, otherwise **free** (green). The slot layout belongs to the "
            "camera: the sample comes with its slots; for another video, edit them below "
            "(fractions of the frame, 0-1) and check the preview before running."
        )
        with gr.Row():
            with gr.Column():
                video = gr.Video(value=str(DEFAULTS.source), label="Input video",
                                 sources=["upload"])
                slots = gr.Code(value=DEFAULT_SLOTS, language="yaml", lines=12, max_lines=24,
                                label="Slots (YAML or JSON): name + corner points, 0-1")
                with gr.Row():
                    grid = gr.Checkbox(value=False, label="Show a 0.05 coordinate grid")
                    reset = gr.Button("Reset to the sample's slots", size="sm")
                slot_preview = gr.Image(label="Slots on the first frame", interactive=False)
                status = gr.Markdown()
                with gr.Row():
                    confidence = gr.Slider(0.05, 0.9, value=DEFAULTS.model.confidence,
                                           step=0.05, label="Confidence threshold")
                    weights = gr.Dropdown(MODELS, value=DEFAULTS.model.weights, label="Model")
                with gr.Row():
                    occupy = gr.Slider(0, 10, value=DEFAULTS.occupancy.occupy_seconds,
                                       step=0.5, label="Seconds before free -> occupied")
                    release = gr.Slider(0, 10, value=DEFAULTS.occupancy.release_seconds,
                                        step=0.5, label="Seconds before occupied -> free")
                max_seconds = gr.Slider(0, 120, value=30, step=5,
                                        label="Process at most (seconds, 0 = whole video)")
                run = gr.Button("Check occupancy", variant="primary")
            with gr.Column():
                result_video = gr.Video(label="Annotated result", interactive=False)
                table = gr.Dataframe(label="Per slot (share of time occupied, changes)",
                                     interactive=False)
                timeline = gr.LinePlot(x="time_s", y="free", title="Free slots over time",
                                       x_title="seconds", y_title="free slots", height=220)
                files = gr.File(label="Summary files (JSON, CSV)", interactive=False)

        gr.Examples(examples=[[str(DEFAULTS.source)]], inputs=[video], label="Sample video")

        preview_inputs = [video, slots, grid]
        for component in preview_inputs:
            component.change(preview, inputs=preview_inputs, outputs=[slot_preview, status],
                             show_progress="hidden")
        demo.load(preview, inputs=preview_inputs, outputs=[slot_preview, status])
        reset.click(lambda: DEFAULT_SLOTS, outputs=slots)
        run.click(analyse,
                  inputs=[video, slots, confidence, weights, occupy, release, max_seconds],
                  outputs=[result_video, table, timeline, files])
    return demo


if __name__ == "__main__":
    launch(build_demo())
