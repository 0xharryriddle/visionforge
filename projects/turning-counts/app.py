"""Gradio demo: draw one gate per arm of a junction (as YAML/JSON text), get the annotated
video, the origin-destination matrix, the per-movement table and the list of vehicles.

    python projects/turning-counts/app.py

Gates belong to a camera view, so the app starts on the bundled sample with the gates of
``config.yaml``; upload another video and redraw the gates to count your own junction.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import gradio as gr
from pipeline import (
    VEHICLE_COLUMNS,
    TurningCountsConfig,
    TurningCountsPipeline,
    draw_gates,
    gates_to_yaml,
    parse_gates,
)
from pydantic import ValidationError

from core.app import launch, preview_frame, run_upload, to_rgb
from core.config import PolygonConfig, load_config
from core.models import Segmenter, build_segmenter

HERE = Path(__file__).resolve().parent
DEFAULTS = load_config(HERE / "config.yaml", TurningCountsConfig)
DEFAULT_GATES = gates_to_yaml(DEFAULTS.gates)
MODELS = ["yolo26n-seg.pt", "yolo26s-seg.pt", "yolo26m-seg.pt"]
SIZES = [640, 960, 1280]
TABLE_COLUMNS = ["origin", "destination", "movement", "count", "share_pct"]


@lru_cache(maxsize=2)
def get_segmenter(weights: str, confidence: float, imgsz: int) -> Segmenter:
    """Build (and keep) the model so repeated runs do not reload the weights."""
    return build_segmenter(DEFAULTS.model.model_copy(
        update={"weights": weights, "confidence": confidence, "imgsz": int(imgsz)}))


def read_gates(text: str) -> list[PolygonConfig]:
    """Parse the gates box, turning any mistake into a message for the user."""
    try:
        return parse_gates(text or "")
    except (ValueError, ValidationError) as error:
        raise gr.Error(f"Gates: {error}") from None


def preview(video: str | None, gates_text: str):
    """First frame of the video with the gates drawn on it."""
    if not video:
        return None
    gates = read_gates(gates_text)
    frame = preview_frame(video)
    height, width = frame.shape[:2]
    scene = draw_gates(frame, [gate.to_pixels(width, height) for gate in gates],
                       [gate.name for gate in gates], DEFAULTS.annotation.palette)
    return to_rgb(scene)


def frame_table(rows: list[dict], columns: list[str] | tuple[str, ...]) -> dict:
    """Rows of dicts as the ``{"headers", "data"}`` value ``gr.Dataframe`` accepts."""
    return {"headers": list(columns), "data": [[row[c] for c in columns] for row in rows]}


def matrix_table(summary: dict) -> dict:
    """The origin-destination matrix with in/out totals, rows = from, columns = to."""
    names = summary["matrix"]["gates"]
    counts = summary["matrix"]["counts"]
    data = [[f"from {name}", *counts[o], sum(counts[o])] for o, name in enumerate(names)]
    data.append(["all", *(sum(row[d] for row in counts) for d in range(len(names))),
                 summary["completed_movements"]])
    return {"headers": ["", *(f"to {name}" for name in names), "all"], "data": data}


def analyse(video: str | None, gates_text: str, link_seconds: float, confidence: float,
            weights: str, imgsz: int, max_seconds: float, progress=gr.Progress()):
    if not video:
        raise gr.Error("Upload a video (or click the sample) first.")
    gates = read_gates(gates_text)
    turning = DEFAULTS.turning.model_copy(update={"link_seconds": link_seconds})
    config = DEFAULTS.model_copy(update={"gates": gates, "turning": turning})
    progress(0, desc="Loading model")
    pipeline = TurningCountsPipeline(config, segmenter=get_segmenter(weights, confidence, imgsz))
    result = run_upload(pipeline, video, max_seconds=max_seconds, progress=progress)
    files = [result.summary_path, result.table_path, *result.extras.values()]
    return (str(result.video_path), frame_table(result.table, TABLE_COLUMNS),
            [str(path) for path in files], matrix_table(result.summary),
            frame_table(result.summary["vehicles"], VEHICLE_COLUMNS))


def build_demo() -> gr.Blocks:
    with gr.Blocks(title="visionforge - turning counts") as demo:
        gr.Markdown(
            "# Turning counts\n"
            "Instance segmentation (YOLO-seg) + ByteTrack + one named **gate** per arm of a "
            "junction. The first gate a vehicle is seen in is where it came from, the last one "
            "where it went: you get the origin-destination matrix, a row per movement and every "
            "vehicle with its entry and exit time. Vehicles that were never seen at both ends "
            "are listed with the reason. The sample and its gates are loaded; upload another "
            "video and redraw the gates for your own junction."
        )
        with gr.Row():
            with gr.Column():
                video = gr.Video(value=str(DEFAULTS.source), label="Input video",
                                 sources=["upload"])
                gates_text = gr.Code(
                    value=DEFAULT_GATES, language="yaml", lines=8,
                    label="Gates - one per arm, YAML or JSON; points are fractions of the frame "
                          "(x right, y down), at least 3 per gate",
                )
                with gr.Row():
                    show = gr.Button("Preview gates")
                    reset = gr.Button("Restore the sample's gates")
                gate_preview = gr.Image(label="Gates on the first frame", interactive=False)
                link_seconds = gr.Slider(
                    0, 3, value=DEFAULTS.turning.link_seconds, step=0.25,
                    label="Re-link a vehicle lost inside the junction within (s), 0 = never")
                with gr.Row():
                    confidence = gr.Slider(0.05, 0.9, value=DEFAULTS.model.confidence,
                                           step=0.05, label="Confidence threshold")
                    weights = gr.Dropdown(MODELS, value=DEFAULTS.model.weights, label="Model")
                    imgsz = gr.Dropdown(SIZES, value=DEFAULTS.model.imgsz,
                                        label="Inference size (px)")
                max_seconds = gr.Slider(0, 120, value=40, step=5,
                                        label="Process at most (seconds, 0 = whole video)")
                run = gr.Button("Count turning movements", variant="primary")
            with gr.Column():
                result_video = gr.Video(label="Annotated result", interactive=False)
                matrix = gr.Dataframe(label="Origin-destination matrix (rows: from, "
                                            "columns: to)", interactive=False)
                table = gr.Dataframe(label="Movements", interactive=False)
                vehicles = gr.Dataframe(label="Vehicles (times in seconds from the start)",
                                        interactive=False)
                files = gr.File(label="Summary files (JSON, CSV)", interactive=False)

        gr.Examples(examples=[[str(DEFAULTS.source), DEFAULT_GATES]],
                    inputs=[video, gates_text], label="Sample video and its gates")

        preview_io = {"fn": preview, "inputs": [video, gates_text], "outputs": gate_preview,
                      "show_progress": "hidden"}
        show.click(**preview_io, api_name="preview")
        for trigger in (video.change, gates_text.blur):
            trigger(**preview_io, api_visibility="private")
        reset.click(lambda: DEFAULT_GATES, outputs=gates_text,
                    api_visibility="private").then(**preview_io, api_visibility="private")
        demo.load(**preview_io, api_visibility="private")
        run.click(analyse,
                  inputs=[video, gates_text, link_seconds, confidence, weights, imgsz,
                          max_seconds],
                  outputs=[result_video, table, files, matrix, vehicles], api_name="analyse")
    return demo


if __name__ == "__main__":
    launch(build_demo())
