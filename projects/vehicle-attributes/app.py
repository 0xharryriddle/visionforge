"""Gradio demo: count vehicles, give each one a colour, search the log.

    python projects/vehicle-attributes/app.py

Two counting set-ups come with the samples: the motorway counting line (``config.yaml``, also
used for uploads - move the line with the sliders) and the junction gates of turning-counts
(``junction.yaml``, which only fit that camera view).
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import gradio as gr
from logic import QueryError
from pipeline import (
    GATE_COLOURS,
    VehicleAttributesConfig,
    VehicleAttributesPipeline,
)

from core.annotate import draw_line, draw_polygons
from core.app import launch, preview_frame, run_upload, to_rgb
from core.config import load_config
from core.models import Segmenter, build_segmenter

HERE = Path(__file__).resolve().parent
SETUPS = {
    "Counting line (motorway sample, uploads)": load_config(HERE / "config.yaml",
                                                            VehicleAttributesConfig),
    "Junction gates (junction sample only)": load_config(HERE / "junction.yaml",
                                                         VehicleAttributesConfig),
}
LINE_SETUP, GATES_SETUP = SETUPS
DEFAULTS = SETUPS[LINE_SETUP]
JUNCTION = SETUPS[GATES_SETUP]
MODELS = ["yolo26n-seg.pt", "yolo26s-seg.pt", "yolo26m-seg.pt"]
SHOWN_COLUMNS = ["time_s", "id", "direction", "class", "colour", "colour_confidence", "L", "a",
                 "b", "rgb_hex", "matches"]
QUERY_EXAMPLES = ["", "color=red", "color=white|silver/grey direction=out",
                  "color=black direction=in class=car after=5 before=15",
                  "color=red direction=far->left"]


@lru_cache(maxsize=4)
def get_segmenter(weights: str, confidence: float, imgsz: int) -> Segmenter:
    """Build (and keep) the model so repeated runs do not reload the weights."""
    return build_segmenter(DEFAULTS.model.model_copy(
        update={"weights": weights, "confidence": confidence, "imgsz": imgsz}))


def make_config(setup: str, x1: float, y1: float, x2: float, y2: float,
                query: str = "") -> VehicleAttributesConfig:
    config = SETUPS[setup]
    update: dict = {"query": query or ""}
    if config.line is not None:
        if (x1, y1) == (x2, y2):
            raise gr.Error("The two ends of the counting line must be different points.")
        update["line"] = config.line.model_copy(update={"start": (x1, y1), "end": (x2, y2),
                                                        "units": "relative"})
    return config.model_copy(update=update)


def preview(video: str | None, setup: str, x1: float, y1: float, x2: float, y2: float):
    """First frame with the counting line or the junction gates."""
    if not video:
        return None
    config = make_config(setup, x1, y1, x2, y2)
    frame = preview_frame(video)
    height, width = frame.shape[:2]
    if config.line is not None:
        draw_line(frame, *config.line.to_pixels(width, height))
    else:
        polygons = [gate.to_pixels(width, height) for gate in config.gates]
        draw_polygons(frame, polygons, colors=GATE_COLOURS[:len(polygons)],
                      labels=[gate.name for gate in config.gates], fill_opacity=0.15)
    return to_rgb(frame)


def frame_table(rows: list[dict], columns: list[str] | tuple[str, ...]) -> dict:
    """Rows of dicts as the ``{"headers", "data"}`` value ``gr.Dataframe`` accepts."""
    return {"headers": list(columns), "data": [[row.get(c) for c in columns] for row in rows]}


def analyse(video: str | None, setup: str, x1: float, y1: float, x2: float, y2: float,
            query: str, confidence: float, weights: str, max_seconds: float,
            progress=gr.Progress()):
    if not video:
        raise gr.Error("Upload a video (or click a sample) first.")
    config = make_config(setup, x1, y1, x2, y2, query)
    progress(0, desc="Loading model")
    segmenter = get_segmenter(weights, confidence, config.model.imgsz)
    try:
        pipeline = VehicleAttributesPipeline(config, segmenter=segmenter)
    except QueryError as error:
        raise gr.Error(f"Search: {error}") from None
    result = run_upload(pipeline, video, max_seconds=max_seconds, progress=progress)
    vehicles = result.summary["vehicles"]
    table = result.table
    files = [result.summary_path, result.table_path, *result.extras.values()]
    return (str(result.video_path),
            frame_table(vehicles, SHOWN_COLUMNS),
            frame_table(table, list(table[0]) if table else ["colour"]),
            str(result.extras["sheet"]), str(result.extras["colours"]),
            [str(path) for path in files])


def build_demo() -> gr.Blocks:
    line = DEFAULTS.line
    with gr.Blocks(title="visionforge - vehicle attributes") as demo:
        gr.Markdown(
            "# Vehicle attributes: colour, direction, class - searchable\n"
            "Instance segmentation (YOLO-seg) + ByteTrack + the counting rule of vehicle-counting "
            "(a line) or turning-counts (junction gates). Every counted vehicle gets its "
            "crossing time, direction, class and a **colour name** measured from its mask "
            "pixels (body paint only, in CIELAB, pooled over its largest unoccluded frames, "
            "corrected to the road next to it), with a confidence; `unknown` when it is too "
            "small, two-coloured or unclear. **Search** with e.g. `color=red direction=in`: "
            "only matching vehicles are marked. White and silver/grey, and black and dark "
            "grey, are neighbours the method confuses - `color=white|silver/grey` searches "
            "both. No number plate is read, no make or model is claimed and no driver is "
            "identified."
        )
        with gr.Row():
            with gr.Column():
                video = gr.Video(value=str(DEFAULTS.source), label="Input video",
                                 sources=["upload"])
                setup = gr.Radio(list(SETUPS), value=LINE_SETUP, label="Counting set-up")
                gr.Markdown("**Counting line** - positions as fractions of the frame (line "
                            "set-up only); the arrow points in the **in** direction")
                with gr.Row():
                    x1 = gr.Slider(0, 1, value=line.start[0], step=0.01, label="start x")
                    y1 = gr.Slider(0, 1, value=line.start[1], step=0.01, label="start y")
                with gr.Row():
                    x2 = gr.Slider(0, 1, value=line.end[0], step=0.01, label="end x")
                    y2 = gr.Slider(0, 1, value=line.end[1], step=0.01, label="end y")
                setup_preview = gr.Image(label="Counting set-up on the first frame",
                                         interactive=False)
                query = gr.Textbox(
                    label="Search (empty = every counted vehicle)",
                    placeholder="color=red direction=in class=car after=5 before=20",
                    info="keys: color (white, silver/grey, black, red, yellow/orange, "
                         "brown/beige, green, blue, unknown), direction (in/out, or a "
                         "movement such as far->left), class, after / before (seconds); "
                         "| for alternatives")
                gr.Examples(examples=[[q] for q in QUERY_EXAMPLES[1:]], inputs=[query],
                            label="Example searches")
                with gr.Row():
                    confidence = gr.Slider(0.05, 0.9, value=DEFAULTS.model.confidence,
                                           step=0.05, label="Confidence threshold")
                    weights = gr.Dropdown(MODELS, value=DEFAULTS.model.weights, label="Model")
                max_seconds = gr.Slider(0, 120, value=30, step=5,
                                        label="Process at most (seconds, 0 = whole video)")
                run = gr.Button("Describe and search", variant="primary")
            with gr.Column():
                result_video = gr.Video(label="Annotated result", interactive=False)
                vehicles = gr.Dataframe(label="Counted vehicles (all columns in the CSV)",
                                        interactive=False)
                sheet = gr.Image(label="Contact sheet: one crop per counted vehicle",
                                 interactive=False)
                mix = gr.Dataframe(label="Colour mix by direction", interactive=False)
                chart = gr.Image(label="Colour mix chart", interactive=False)
                files = gr.File(label="Result files (JSON, CSV, PNG)", interactive=False)

        gr.Examples(
            examples=[[str(DEFAULTS.source), LINE_SETUP, "color=white|silver/grey direction=out"],
                      [str(JUNCTION.source), GATES_SETUP, "color=red"]],
            inputs=[video, setup, query], label="Samples (video, counting set-up, search)")

        inputs = [video, setup, x1, y1, x2, y2]
        preview_io = {"fn": preview, "inputs": inputs, "outputs": setup_preview,
                      "show_progress": "hidden", "api_visibility": "private"}
        for trigger in (video.change, setup.change, x1.release, y1.release, x2.release,
                        y2.release):
            trigger(**preview_io)
        demo.load(**preview_io)
        run.click(analyse, inputs=[*inputs, query, confidence, weights, max_seconds],
                  outputs=[result_video, vehicles, mix, sheet, chart, files], api_name="analyse")
    return demo


if __name__ == "__main__":
    launch(build_demo())
