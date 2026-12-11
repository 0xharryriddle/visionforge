"""Gradio demo: flow, density, speed, headways and the traffic state of each carriageway.

    python projects/traffic-state/app.py

The road geometry (calibration rectangle, lanes, measuring line, stretch) belongs to one
camera view, so the app starts on the bundled sample with the geometry of ``config.yaml``;
upload another video and edit the geometry to measure your own road.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import gradio as gr
import yaml
from pipeline import (
    CROSSING_COLUMNS,
    Lane,
    RoadOverlay,
    TrafficStateConfig,
    TrafficStatePipeline,
)
from pydantic import ValidationError

from core.annotate import YELLOW, draw_tag
from core.app import launch, preview_frame, run_upload, to_rgb
from core.config import load_config
from core.models import Segmenter, build_segmenter

HERE = Path(__file__).resolve().parent
DEFAULTS = load_config(HERE / "config.yaml", TrafficStateConfig)
MODELS = ["yolo26n-seg.pt", "yolo26s-seg.pt", "yolo26m-seg.pt"]
GEOMETRY_KEYS = ("calibration", "carriageways", "lanes")
TABLE_COLUMNS = ["carriageway", "lane", "vehicles", "flow_veh_h", "density_veh_km",
                 "per_lane_veh_km", "speed_kmh", "k_x_v_veh_h", "headways", "median_headway_s",
                 "below_threshold", "state"]


def geometry_to_yaml(config: TrafficStateConfig) -> str:
    """The camera-specific part of the config, as editable YAML."""
    data = config.model_dump(mode="json", include=set(GEOMETRY_KEYS))
    data["measure"] = {"line_y_m": config.measure.line_y_m,
                       "stretch_m": list(config.measure.stretch_m)}
    lines = [yaml.safe_dump({"calibration": data["calibration"]}, sort_keys=False,
                            default_flow_style=None).strip()]
    for key in ("carriageways", "lanes"):
        lines.append(f"{key}:")
        lines += [f"  - {yaml.safe_dump(item, default_flow_style=True, sort_keys=False).strip()}"
                  for item in data[key]]
    lines.append(yaml.safe_dump({"measure": data["measure"]}, sort_keys=False,
                                default_flow_style=None).strip())
    return "\n".join(lines) + "\n"


DEFAULT_GEOMETRY = geometry_to_yaml(DEFAULTS)


@lru_cache(maxsize=2)
def get_segmenter(weights: str, confidence: float) -> Segmenter:
    """Build (and keep) the model so repeated runs do not reload the weights."""
    return build_segmenter(
        DEFAULTS.model.model_copy(update={"weights": weights, "confidence": confidence}))


def make_config(geometry_text: str, **measure_updates: float) -> TrafficStateConfig:
    """The default config with the geometry box (and measure settings) applied; mistakes
    become messages for the user."""
    try:
        geometry = yaml.safe_load(geometry_text or "") or {}
        if not isinstance(geometry, dict):
            raise ValueError("the geometry must be a mapping (calibration, carriageways, lanes, "
                             "measure)")
        unknown = set(geometry) - {*GEOMETRY_KEYS, "measure"}
        if unknown:
            raise ValueError(f"unknown keys {sorted(unknown)}")
        data = DEFAULTS.model_dump(mode="json")
        data.update({key: value for key, value in geometry.items() if key != "measure"})
        data["measure"].update(geometry.get("measure") or {})
        data["measure"].update(measure_updates)
        config = TrafficStateConfig.model_validate(data)
        config.calibration.plane(1000, 1000)  # rejects a crossed or degenerate quadrilateral
    except (ValueError, ValidationError, yaml.YAMLError) as error:
        raise gr.Error(f"Geometry: {error}") from None
    return config


def preview(video: str | None, geometry_text: str):
    """First frame with the stretch, lane lines, measuring line and calibration corners."""
    if not video:
        return None
    config = make_config(geometry_text)
    frame = preview_frame(video)
    height, width = frame.shape[:2]
    plane = config.calibration.plane(width, height)
    lanes = [Lane(lane.name, lane.carriageway, lane.x[0], lane.x[1], lane.auxiliary)
             for lane in config.lanes]
    overlay = RoadOverlay(plane, lanes, config.measure.line_y_m, config.measure.stretch_m)
    scene = overlay.draw(frame, {})
    for number, (x, y) in enumerate(plane.image_points, start=1):
        draw_tag(scene, str(number), (round(float(x)), round(float(y))), color=YELLOW)
    return to_rgb(scene)


def frame_table(rows: list[dict], columns: list[str] | tuple[str, ...]) -> dict:
    """Rows of dicts as the ``{"headers", "data"}`` value ``gr.Dataframe`` accepts."""
    return {"headers": list(columns), "data": [[row.get(c) for c in columns] for row in rows]}


def analyse(video: str | None, geometry_text: str, tailgating: float, bin_seconds: float,
            confidence: float, weights: str, max_seconds: float, progress=gr.Progress()):
    if not video:
        raise gr.Error("Upload a video (or click the sample) first.")
    config = make_config(geometry_text, tailgating_s=tailgating, bin_seconds=bin_seconds)
    progress(0, desc="Loading model")
    pipeline = TrafficStatePipeline(config, segmenter=get_segmenter(weights, confidence))
    result = run_upload(pipeline, video, max_seconds=max_seconds, progress=progress)
    files = [result.summary_path, result.table_path, *result.extras.values()]
    return (str(result.video_path), frame_table(result.table, TABLE_COLUMNS),
            str(result.extras["chart"]),
            frame_table(result.summary["crossings"], CROSSING_COLUMNS),
            [str(path) for path in files])


def build_demo() -> gr.Blocks:
    with gr.Blocks(title="visionforge - traffic state") as demo:
        gr.Markdown(
            "# Traffic state: flow, density, speed and headways\n"
            "Instance segmentation (YOLO-seg) + ByteTrack + a road-plane calibration. Each "
            "vehicle's lowest point is mapped to metres on the road: **flow** and **headways** "
            "are measured where vehicles cross a line, **density** and **speed** on a stretch of "
            "known length, per carriageway and lane, and a plain-language **state** (free flow / "
            "dense / queueing) follows from speed and density. Rates from a short clip are "
            "extrapolations: the vehicle count behind each one is shown. The sample and its "
            "geometry are loaded; for your own camera, edit the geometry (road x across, y "
            "along, in metres from the calibration rectangle)."
        )
        with gr.Row():
            with gr.Column():
                video = gr.Video(value=str(DEFAULTS.source), label="Input video",
                                 sources=["upload"])
                geometry = gr.Code(
                    value=DEFAULT_GEOMETRY, language="yaml", lines=14,
                    label="Road geometry (YAML): calibration rectangle (corners as fractions "
                          "of the frame), carriageways, lanes (road x in metres), measuring "
                          "line and stretch (road y in metres)")
                with gr.Row():
                    show = gr.Button("Preview geometry")
                    reset = gr.Button("Restore the sample's geometry")
                geometry_preview = gr.Image(label="Geometry on the first frame",
                                            interactive=False)
                with gr.Row():
                    tailgating = gr.Number(DEFAULTS.measure.tailgating_s, minimum=0.1,
                                           label="Short headway below (s)")
                    bin_seconds = gr.Number(DEFAULTS.measure.bin_seconds, minimum=1,
                                            label="Flow time bin (s)")
                with gr.Row():
                    confidence = gr.Slider(0.05, 0.9, value=DEFAULTS.model.confidence,
                                           step=0.05, label="Confidence threshold")
                    weights = gr.Dropdown(MODELS, value=DEFAULTS.model.weights, label="Model")
                max_seconds = gr.Slider(0, 120, value=30, step=5,
                                        label="Process at most (seconds, 0 = whole video)")
                run = gr.Button("Measure the traffic", variant="primary")
            with gr.Column():
                result_video = gr.Video(label="Annotated result", interactive=False)
                table = gr.Dataframe(label="Per carriageway (lane all) and per lane",
                                     interactive=False)
                chart = gr.Image(label="Chart", interactive=False)
                crossings = gr.Dataframe(label="Every crossing of the measuring line",
                                         interactive=False)
                files = gr.File(label="Result files (JSON, CSV, PNG)", interactive=False)

        gr.Examples(examples=[[str(DEFAULTS.source), DEFAULT_GEOMETRY]],
                    inputs=[video, geometry], label="Sample video and its geometry")

        preview_io = {"fn": preview, "inputs": [video, geometry], "outputs": geometry_preview,
                      "show_progress": "hidden"}
        show.click(**preview_io, api_name="preview")
        for trigger in (video.change, geometry.blur):
            trigger(**preview_io, api_visibility="private")
        reset.click(lambda: DEFAULT_GEOMETRY, outputs=geometry,
                    api_visibility="private").then(**preview_io, api_visibility="private")
        demo.load(**preview_io, api_visibility="private")
        run.click(analyse,
                  inputs=[video, geometry, tailgating, bin_seconds, confidence, weights,
                          max_seconds],
                  outputs=[result_video, table, chart, crossings, files], api_name="analyse")
    return demo


if __name__ == "__main__":
    launch(build_demo())
