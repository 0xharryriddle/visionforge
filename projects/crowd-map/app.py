"""Gradio demo: a top-down map of a crowd from one elevated camera.

    python projects/crowd-map/app.py

The calibration belongs to a camera view, so the app starts on the bundled sample with the
calibration of ``config.yaml``; upload another video and enter its own ground rectangle to map
your own footage.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import cv2
import gradio as gr
import numpy as np
import pandas as pd
from pipeline import PEOPLE_COLUMNS, CalibrationConfig, CrowdMapConfig, CrowdMapPipeline
from pydantic import ValidationError

from core.annotate import YELLOW, draw_polygon, draw_tag
from core.app import launch, preview_frame, result_outputs, run_upload, to_rgb
from core.config import load_config
from core.models import Segmenter, build_segmenter

HERE = Path(__file__).resolve().parent
DEFAULTS = load_config(HERE / "config.yaml", CrowdMapConfig)
MODELS = ["yolo26n-seg.pt", "yolo26s-seg.pt", "yolo26m-seg.pt"]
SIZES = [960, 1280, 1600, 1920]
CORNERS = ["1", "2", "3", "4"]


@lru_cache(maxsize=2)
def get_segmenter(weights: str, imgsz: int, confidence: float) -> Segmenter:
    """Build (and keep) the model so repeated runs do not reload the weights."""
    return build_segmenter(DEFAULTS.model.model_copy(
        update={"weights": weights, "imgsz": int(imgsz), "confidence": confidence}))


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
    """First frame with the calibration rectangle drawn on it."""
    if not video:
        return None
    calibration = make_calibration(list(values[:8]), values[8], values[9])
    frame = preview_frame(video)
    height, width = frame.shape[:2]
    quad = np.rint(calibration.to_pixels(width, height)).astype(np.int32)
    draw_polygon(frame, quad, color=YELLOW, fill_opacity=0.25)
    for name, (x, y) in zip(CORNERS, quad, strict=True):
        draw_tag(frame, name, (int(x), int(y)), color=YELLOW)
    return to_rgb(frame)


def analyse(video: str | None, *values, progress=gr.Progress()):
    if not video:
        raise gr.Error("Upload a video (or click the sample) first.")
    (*coordinates, width_m, length_m, distance, speeds, motion, weights, imgsz, confidence,
     max_seconds) = values
    calibration = make_calibration(coordinates, width_m, length_m)
    if not distance or distance <= 0:
        raise gr.Error("The 'close' distance must be a positive number of metres.")
    config = DEFAULTS.model_copy(update={
        "calibration": calibration,
        "proximity_m": float(distance),
        "speed": DEFAULTS.speed.model_copy(update={"enabled": bool(speeds)}),
        "motion": DEFAULTS.motion.model_copy(update={"compensate": bool(motion)}),
    })
    progress(0, desc="Loading model")
    pipeline = CrowdMapPipeline(config, segmenter=get_segmenter(weights, imgsz, confidence))
    try:
        result = run_upload(pipeline, video, max_seconds=max_seconds, progress=progress)
    except ValueError as error:  # e.g. an area above the horizon of the calibration
        raise gr.Error(str(error)) from None
    people = pd.read_csv(result.extras["people"]) if result.extras.get("people") else \
        pd.DataFrame(columns=list(PEOPLE_COLUMNS))
    density = cv2.imread(str(result.extras["density"]))
    return (*result_outputs(result), people, to_rgb(density) if density is not None else None)


def build_demo() -> gr.Blocks:
    calibration = DEFAULTS.calibration
    with gr.Blocks(title="visionforge - crowd map") as demo:
        gr.Markdown(
            "# Crowd map\n"
            "A bird's-eye map of the people in a video from one elevated camera. A person "
            "detector (YOLO) and ByteTrack follow everyone; a perspective transform of the "
            "ground puts each person's feet on a **top-down map in metres**, next to the "
            "video. From the map: density in people per square metre, who is within a set "
            "distance of someone, and - if the video plays in real time - walking speeds and "
            "flow directions. The mapping comes from a **rectangle on the ground** whose real "
            "size you know (crossing stripes, tiles, parking bays). The sample and its "
            "calibration are loaded; for your own video, enter its corners as fractions of the "
            "frame, in order around the rectangle."
        )
        with gr.Row():
            with gr.Column():
                video = gr.Video(value=str(DEFAULTS.source), label="Input video",
                                 sources=["upload"])
                gr.Markdown("**Ground rectangle** - corners as fractions of the frame "
                            "(x right, y down), in order around it")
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
                    distance = gr.Number(DEFAULTS.proximity_m, label="'Close' means nearer "
                                         "than (m)", minimum=0.1)
                    speeds = gr.Checkbox(DEFAULTS.speed.enabled, label="Walking speeds (only "
                                         "for real-time video)")
                    motion = gr.Checkbox(DEFAULTS.motion.compensate, label="Camera moves a "
                                         "little (register to the first frame)")
                with gr.Row():
                    weights = gr.Dropdown(MODELS, value=DEFAULTS.model.weights, label="Model")
                    imgsz = gr.Dropdown(SIZES, value=DEFAULTS.model.imgsz,
                                        label="Inference size (px)")
                    confidence = gr.Slider(0.05, 0.9, value=DEFAULTS.model.confidence,
                                           step=0.05, label="Confidence threshold")
                max_seconds = gr.Slider(0, 120, value=30, step=5,
                                        label="Process at most (seconds, 0 = whole video)")
                run = gr.Button("Map the crowd", variant="primary")
            with gr.Column():
                result_video = gr.Video(label="Annotated result: video and top-down map",
                                        interactive=False)
                table = gr.Dataframe(label="Crowd summary", interactive=False)
                density = gr.Image(label="Average density on the map", interactive=False)
                people = gr.Dataframe(label="Every mapped person", interactive=False)
                files = gr.File(label="Result files (JSON, CSV, PNG)", interactive=False)

        gr.Examples(examples=[[str(DEFAULTS.source)]], inputs=[video], label="Sample video")

        calibration_inputs = [video, *coordinates, width_m, length_m]
        preview_io = {"fn": preview, "inputs": calibration_inputs,
                      "outputs": calibration_preview, "show_progress": "hidden"}
        show.click(**preview_io, api_name="preview")
        video.change(**preview_io, api_visibility="private")
        demo.load(**preview_io, api_visibility="private")
        run.click(analyse,
                  inputs=[*calibration_inputs, distance, speeds, motion, weights, imgsz,
                          confidence, max_seconds],
                  outputs=[result_video, table, files, people, density], api_name="analyse")
    return demo


if __name__ == "__main__":
    launch(build_demo())
