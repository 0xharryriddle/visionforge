"""Gradio demo: estimate vehicle speeds in a traffic video from a calibrated fixed camera.

    python projects/speed-estimation/app.py

The calibration belongs to a camera view, so the app starts on the bundled sample with the
calibration of ``config.yaml``; upload another video and enter its own rectangle to measure
your own footage.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import gradio as gr
import numpy as np
import pandas as pd
from pipeline import (
    VEHICLE_COLUMNS,
    CalibrationConfig,
    SpeedEstimationConfig,
    SpeedEstimationPipeline,
)
from pydantic import ValidationError

from core.annotate import YELLOW, draw_polygon, draw_tag
from core.app import launch, preview_frame, result_outputs, run_upload, to_rgb
from core.config import load_config
from core.models import Segmenter, build_segmenter

HERE = Path(__file__).resolve().parent
DEFAULTS = load_config(HERE / "config.yaml", SpeedEstimationConfig)
MODELS = ["yolo26n-seg.pt", "yolo26s-seg.pt", "yolo26m-seg.pt"]
CORNERS = ["1 near", "2 near", "3 far", "4 far"]


@lru_cache(maxsize=2)
def get_segmenter(weights: str, confidence: float) -> Segmenter:
    """Build (and keep) the model so repeated runs do not reload the weights."""
    return build_segmenter(
        DEFAULTS.model.model_copy(update={"weights": weights, "confidence": confidence})
    )


def make_calibration(coordinates: list[float], width_m: float, length_m: float
                     ) -> CalibrationConfig:
    """Calibration from the 8 coordinate boxes, turning mistakes into messages."""
    if any(value is None for value in [*coordinates, width_m, length_m]):
        raise gr.Error("Fill in all 8 coordinates and the rectangle's width and length.")
    points = [(float(coordinates[i]), float(coordinates[i + 1])) for i in range(0, 8, 2)]
    try:
        calibration = CalibrationConfig(points=points, units="relative", width_m=width_m,
                                        length_m=length_m)
        calibration.plane(1000, 1000)  # rejects a crossed or degenerate quadrilateral
    except (ValueError, ValidationError) as error:
        raise gr.Error(f"Calibration: {error}") from None
    return calibration


def preview(video: str | None, *values: float):
    """First frame with the calibration rectangle (and the measurement zone) drawn on it."""
    if not video:
        return None
    calibration = make_calibration(list(values[:8]), values[8], values[9])
    frame = preview_frame(video)
    height, width = frame.shape[:2]
    if DEFAULTS.measure_zone is not None and is_sample(video):
        draw_polygon(frame, DEFAULTS.measure_zone.to_pixels(width, height),
                     color=(230, 230, 230), fill_opacity=0.06)
    quad = np.rint(calibration.to_pixels(width, height)).astype(np.int32)
    draw_polygon(frame, quad, color=YELLOW, fill_opacity=0.25)
    for name, (x, y) in zip(CORNERS, quad, strict=True):
        draw_tag(frame, name[0], (int(x), int(y)), color=YELLOW)
    return to_rgb(frame)


def is_sample(video: str) -> bool:
    """Gradio hands over a copy of the file, so compare name and size, not the path."""
    path, sample = Path(video), Path(DEFAULTS.source)
    return path.name == sample.name and path.stat().st_size == sample.stat().st_size


def analyse(video: str | None, *values, progress=gr.Progress()):
    if not video:
        raise gr.Error("Upload a video (or click the sample) first.")
    *coordinates, width_m, length_m, limit, confidence, weights, max_seconds = values
    calibration = make_calibration(coordinates, width_m, length_m)
    speed = DEFAULTS.speed.model_copy(update={"limit_kmh": limit if limit else None})
    # The measurement zone of config.yaml is drawn for the sample's camera only.
    zone = DEFAULTS.measure_zone if is_sample(video) else None
    config = DEFAULTS.model_copy(update={"calibration": calibration, "speed": speed,
                                         "measure_zone": zone})
    progress(0, desc="Loading model")
    pipeline = SpeedEstimationPipeline(config, segmenter=get_segmenter(weights, confidence))
    result = run_upload(pipeline, video, max_seconds=max_seconds, progress=progress)
    vehicles = pd.DataFrame(result.summary["vehicles"], columns=list(VEHICLE_COLUMNS))
    return (*result_outputs(result), vehicles)


def build_demo() -> gr.Blocks:
    calibration = DEFAULTS.calibration
    with gr.Blocks(title="visionforge - speed estimation") as demo:
        gr.Markdown(
            "# Vehicle speed estimation\n"
            "Instance segmentation (YOLO-seg) + ByteTrack + a perspective transform of the road. "
            "Each vehicle's ground contact point (bottom-centre of its box) is mapped to metres "
            "on the road; its speed is the distance travelled over time. The mapping comes from "
            "a **rectangle on the road** whose real size you know (lane markings are ideal). "
            "The sample and its calibration are loaded; for your own video, enter its corners "
            "(fractions of the frame: near end first, then far end, in order around it)."
        )
        with gr.Row():
            with gr.Column():
                video = gr.Video(value=str(DEFAULTS.source), label="Input video",
                                 sources=["upload"])
                gr.Markdown("**Calibration rectangle** - corners as fractions of the frame "
                            "(x right, y down)")
                coordinates = []
                for name, (x, y) in zip(CORNERS, calibration.points, strict=True):
                    with gr.Row():
                        coordinates.append(gr.Number(x, label=f"corner {name} - x",
                                                     precision=4, minimum=0, maximum=1))
                        coordinates.append(gr.Number(y, label=f"corner {name} - y",
                                                     precision=4, minimum=0, maximum=1))
                with gr.Row():
                    width_m = gr.Number(calibration.width_m, label="width (corners 1-2), m",
                                        minimum=0.1)
                    length_m = gr.Number(calibration.length_m, label="length (corners 2-3), m",
                                         minimum=0.1)
                show = gr.Button("Preview calibration")
                calibration_preview = gr.Image(label="Calibration on the first frame",
                                               interactive=False)
                with gr.Row():
                    limit = gr.Number(DEFAULTS.speed.limit_kmh, label="Threshold (km/h, demo "
                                      "value, empty or 0 = off)", minimum=0)
                    confidence = gr.Slider(0.05, 0.9, value=DEFAULTS.model.confidence,
                                           step=0.05, label="Confidence threshold")
                    weights = gr.Dropdown(MODELS, value=DEFAULTS.model.weights, label="Model")
                max_seconds = gr.Slider(0, 120, value=30, step=5,
                                        label="Process at most (seconds, 0 = whole video)")
                run = gr.Button("Measure speeds", variant="primary")
            with gr.Column():
                result_video = gr.Video(label="Annotated result", interactive=False)
                table = gr.Dataframe(label="Speeds by direction and class (km/h)",
                                     interactive=False)
                vehicles = gr.Dataframe(label="Every measured vehicle", interactive=False)
                files = gr.File(label="Result files (JSON, CSV)", interactive=False)

        gr.Examples(examples=[[str(DEFAULTS.source)]], inputs=[video], label="Sample video")

        calibration_inputs = [video, *coordinates, width_m, length_m]
        preview_io = {"fn": preview, "inputs": calibration_inputs,
                      "outputs": calibration_preview, "show_progress": "hidden"}
        show.click(**preview_io, api_name="preview")
        video.change(**preview_io, api_visibility="private")
        demo.load(**preview_io, api_visibility="private")
        run.click(analyse,
                  inputs=[*calibration_inputs, limit, confidence, weights, max_seconds],
                  outputs=[result_video, table, files, vehicles], api_name="analyse")
    return demo


if __name__ == "__main__":
    launch(build_demo())
