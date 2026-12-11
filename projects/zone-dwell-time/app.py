"""Gradio demo: draw zones (as YAML/JSON text) over a video, get the annotated video, per-zone
occupancy, visitors and dwell times, and the list of visits.

    python projects/zone-dwell-time/app.py

Zones belong to a camera view, so the app starts on the bundled sample with the zones of
``config.yaml``; upload another video and edit the zones to analyse your own footage.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import gradio as gr
import pandas as pd
from pipeline import (
    ZoneDwellConfig,
    ZoneDwellPipeline,
    draw_zones,
    parse_zones,
    zones_to_yaml,
)
from pydantic import ValidationError

from core.app import launch, preview_frame, result_outputs, run_upload, to_rgb
from core.config import PolygonConfig, load_config
from core.models import Segmenter, build_segmenter

HERE = Path(__file__).resolve().parent
DEFAULTS = load_config(HERE / "config.yaml", ZoneDwellConfig)
DEFAULT_ZONES = zones_to_yaml(DEFAULTS.zones)
MODELS = ["yolo26n-seg.pt", "yolo26s-seg.pt", "yolo26m-seg.pt"]
VISIT_COLUMNS = ["tracker_id", "zone", "enter_time", "exit_time", "dwell_seconds",
                 "in_progress_at_end"]


@lru_cache(maxsize=2)
def get_segmenter(weights: str, confidence: float) -> Segmenter:
    """Build (and keep) the model so repeated runs do not reload the weights."""
    return build_segmenter(
        DEFAULTS.model.model_copy(update={"weights": weights, "confidence": confidence})
    )


def read_zones(text: str) -> list[PolygonConfig]:
    """Parse the zones box, turning any mistake into a message for the user."""
    try:
        return parse_zones(text or "")
    except (ValueError, ValidationError) as error:
        raise gr.Error(f"Zones: {error}") from None


def preview(video: str | None, zones_text: str):
    """First frame of the video with the zones drawn on it."""
    if not video:
        return None
    zones = read_zones(zones_text)
    frame = preview_frame(video)
    height, width = frame.shape[:2]
    draw_zones(frame, [zone.to_pixels(width, height) for zone in zones],
               [zone.name for zone in zones])
    return to_rgb(frame)


def analyse(video: str | None, zones_text: str, grace: float, min_dwell: float,
            confidence: float, weights: str, max_seconds: float, progress=gr.Progress()):
    if not video:
        raise gr.Error("Upload a video (or click the sample) first.")
    zones = read_zones(zones_text)
    dwell = DEFAULTS.dwell.model_copy(update={"grace_seconds": grace,
                                              "min_dwell_seconds": min_dwell})
    config = DEFAULTS.model_copy(update={"zones": zones, "dwell": dwell})
    progress(0, desc="Loading model")
    pipeline = ZoneDwellPipeline(config, segmenter=get_segmenter(weights, confidence))
    result = run_upload(pipeline, video, max_seconds=max_seconds, progress=progress)
    visits = pd.DataFrame(result.summary["visits"], columns=VISIT_COLUMNS)
    return (*result_outputs(result), visits)


def build_demo() -> gr.Blocks:
    dwell = DEFAULTS.dwell
    with gr.Blocks(title="visionforge - zone dwell time") as demo:
        gr.Markdown(
            "# Zone dwell time\n"
            "Instance segmentation (YOLO-seg) + ByteTrack + named floor zones. A person is in a "
            "zone when their **feet** (the bottom-centre of their box) are inside it. For each "
            "zone you get the live occupancy, the number of distinct visitors and how long each "
            "visit lasted. The sample and its zones are loaded; upload another video and redraw "
            "the zones for your own camera."
        )
        with gr.Row():
            with gr.Column():
                video = gr.Video(value=str(DEFAULTS.source), label="Input video",
                                 sources=["upload"])
                zones_text = gr.Code(
                    value=DEFAULT_ZONES, language="yaml", lines=8,
                    label="Zones - YAML or JSON; points are fractions of the frame "
                          "(x right, y down), at least 3 per zone",
                )
                with gr.Row():
                    show = gr.Button("Preview zones")
                    reset = gr.Button("Restore the sample's zones")
                zone_preview = gr.Image(label="Zones on the first frame", interactive=False)
                with gr.Row():
                    grace = gr.Slider(0, 5, value=dwell.grace_seconds, step=0.25,
                                      label="Grace period (s) - shorter gaps do not split a visit")
                    min_dwell = gr.Slider(0, 10, value=dwell.min_dwell_seconds, step=0.25,
                                          label="Minimum dwell (s) - shorter stays are ignored")
                with gr.Row():
                    confidence = gr.Slider(0.05, 0.9, value=DEFAULTS.model.confidence,
                                           step=0.05, label="Confidence threshold")
                    weights = gr.Dropdown(MODELS, value=DEFAULTS.model.weights, label="Model")
                max_seconds = gr.Slider(0, 120, value=30, step=5,
                                        label="Process at most (seconds, 0 = whole video)")
                run = gr.Button("Measure dwell time", variant="primary")
            with gr.Column():
                result_video = gr.Video(label="Annotated result", interactive=False)
                table = gr.Dataframe(label="Per-zone statistics", interactive=False)
                visits = gr.Dataframe(label="Visits (times in seconds from the start)",
                                      interactive=False)
                files = gr.File(label="Summary files (JSON, CSV)", interactive=False)

        gr.Examples(examples=[[str(DEFAULTS.source), DEFAULT_ZONES]],
                    inputs=[video, zones_text], label="Sample video and its zones")

        preview_io = {"fn": preview, "inputs": [video, zones_text], "outputs": zone_preview,
                      "show_progress": "hidden"}
        show.click(**preview_io, api_name="preview")
        for trigger in (video.change, zones_text.blur):
            trigger(**preview_io, api_visibility="private")
        reset.click(lambda: DEFAULT_ZONES, outputs=zones_text,
                    api_visibility="private").then(**preview_io, api_visibility="private")
        demo.load(**preview_io, api_visibility="private")
        run.click(analyse,
                  inputs=[video, zones_text, grace, min_dwell, confidence, weights, max_seconds],
                  outputs=[result_video, table, files, visits], api_name="analyse")
    return demo


if __name__ == "__main__":
    launch(build_demo())
