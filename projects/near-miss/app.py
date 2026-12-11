"""Gradio demo: conflict areas at a roundabout (as YAML/JSON text) -> annotated video, PET per
area, the near misses ranked with a frame pair each.

    python projects/near-miss/app.py

Conflict areas belong to a camera view, so the app starts on the bundled sample with the areas
of ``config.yaml``; upload another top-down video and redraw them for your own roundabout.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import gradio as gr
import yaml
from pipeline import (
    ConflictConfig,
    NearMissConfig,
    NearMissPipeline,
    build_areas,
    draw_areas,
)
from pydantic import TypeAdapter, ValidationError

from core.app import launch, preview_frame, run_upload, to_rgb
from core.config import load_config
from core.models import Segmenter, build_segmenter

HERE = Path(__file__).resolve().parent
DEFAULTS = load_config(HERE / "config.yaml", NearMissConfig)
MODELS = ["yolo26n-obb.pt", "yolo26s-obb.pt"]
AREA_COLUMNS = ["area", "entering", "circulating", "unknown", "interactions", "near_misses",
                "min_pet_s", "median_pet_s"]
RANKED_COLUMNS = ["rank", "area", "pet_s", "time_s", "first_id", "first_role", "second_id",
                  "second_role"]
_CONFLICTS = TypeAdapter(list[ConflictConfig])


def conflicts_to_yaml(conflicts) -> str:
    """One block per area, each polygon's points on one line."""
    lines = []
    for conflict in conflicts:
        lines.append(f"- name: {conflict.name}")
        for key in ("zone", "approach"):
            shape = getattr(conflict, key)
            points = ", ".join(f"[{x:g}, {y:g}]" for x, y in shape.points)
            units = "" if shape.units == "relative" else f", units: {shape.units}"
            lines.append(f"  {key}: {{points: [{points}]{units}}}")
    return "\n".join(lines) + "\n"


DEFAULT_AREAS = conflicts_to_yaml(DEFAULTS.conflicts)


def read_conflicts(text: str):
    """Parse the areas box (a list, or a mapping with a ``conflicts`` key)."""
    try:
        data: Any = yaml.safe_load(text or "")
        if isinstance(data, dict) and "conflicts" in data:
            data = data["conflicts"]
        if not isinstance(data, list) or not data:
            raise ValueError("expected a list of areas, each with a name, a zone and an "
                             "approach")
        conflicts = _CONFLICTS.validate_python(data)
        NearMissConfig._unique_names(conflicts)
        return conflicts
    except (yaml.YAMLError, ValueError, ValidationError) as error:
        raise gr.Error(f"Conflict areas: {error}") from None


@lru_cache(maxsize=2)
def get_segmenter(weights: str, confidence: float) -> Segmenter:
    """Build (and keep) the model so repeated runs do not reload the weights."""
    return build_segmenter(DEFAULTS.model.model_copy(
        update={"weights": weights, "confidence": confidence}))


def preview(video: str | None, areas_text: str):
    """First frame with the conflict areas and approaches drawn on it."""
    if not video:
        return None
    conflicts = read_conflicts(areas_text)
    frame = preview_frame(video)
    height, width = frame.shape[:2]
    try:
        areas = build_areas(conflicts, width, height)
    except ValueError as error:
        raise gr.Error(f"Conflict areas: {error}") from None
    return to_rgb(draw_areas(frame, areas))


def frame_table(rows: list[dict], columns: list[str]) -> dict:
    return {"headers": columns, "data": [[row.get(c, "") for c in columns] for row in rows]}


def analyse(video: str | None, areas_text: str, threshold: float, confidence: float,
            weights: str, max_seconds: float, progress=gr.Progress()):
    if not video:
        raise gr.Error("Upload a video (or click the sample) first.")
    conflicts = read_conflicts(areas_text)
    pet = DEFAULTS.pet.model_copy(update={"threshold_seconds": threshold})
    config = DEFAULTS.model_copy(update={"conflicts": conflicts, "pet": pet})
    progress(0, desc="Loading model")
    pipeline = NearMissPipeline(config, segmenter=get_segmenter(weights, confidence))
    result = run_upload(pipeline, video, max_seconds=max_seconds, progress=progress)
    ranked = [dict(row, time_s=row["second_arrives_s"])
              for row in result.summary["ranked_near_misses"]]
    pairs = [(str(path), label.replace("nearmiss_", "near miss "))
             for label, path in result.extras.items() if label.startswith("nearmiss_")]
    files = [result.summary_path, result.table_path, result.extras["interactions"],
             result.extras["visits"]]
    return (str(result.video_path), frame_table(result.table, AREA_COLUMNS),
            frame_table(ranked, RANKED_COLUMNS), pairs, [str(path) for path in files])


def build_demo() -> gr.Blocks:
    with gr.Blocks(title="visionforge - near miss") as demo:
        gr.Markdown(
            "# Near misses at a roundabout\n"
            "Oriented boxes from above (YOLO-OBB) + ByteTrack + one **conflict area** per "
            "entry, where entering and circulating cars share road. Every arrival in an area "
            "is paired with the last car of the other stream to leave it; the time between "
            "is the **post-encroachment time (PET)**. PET under the threshold is a **near "
            "miss**: they are ranked, each with the frame pair it was measured on. The sample "
            "and its areas are loaded; for your own top-down video, redraw the areas."
        )
        with gr.Row():
            with gr.Column():
                video = gr.Video(value=str(DEFAULTS.source), label="Input video (top-down)",
                                 sources=["upload"])
                areas_text = gr.Code(
                    value=DEFAULT_AREAS, language="yaml", lines=10,
                    label="Conflict areas - name, zone (where the streams share road) and "
                          "approach (the arm's inbound lane); points are fractions of the "
                          "frame (x right, y down)")
                with gr.Row():
                    show = gr.Button("Preview areas")
                    reset = gr.Button("Restore the sample's areas")
                area_preview = gr.Image(label="Areas on the first frame", interactive=False)
                threshold = gr.Slider(0.25, 3.0, value=DEFAULTS.pet.threshold_seconds,
                                      step=0.25, label="Near miss: PET under (s)")
                with gr.Row():
                    confidence = gr.Slider(0.05, 0.9, value=DEFAULTS.model.confidence,
                                           step=0.05, label="Confidence threshold")
                    weights = gr.Dropdown(MODELS, value=DEFAULTS.model.weights, label="Model")
                max_seconds = gr.Slider(0, 120, value=40, step=5,
                                        label="Process at most (seconds, 0 = whole video)")
                run = gr.Button("Find near misses", variant="primary")
            with gr.Column():
                result_video = gr.Video(label="Annotated result", interactive=False)
                ranked = gr.Dataframe(label="Near misses, smallest PET first (times in s)",
                                      interactive=False)
                pairs = gr.Gallery(label="Frame pairs: the first car leaving, the second "
                                         "arriving", columns=1, height="auto")
                table = gr.Dataframe(label="Per conflict area", interactive=False)
                files = gr.File(label="Summary files (JSON, CSV)", interactive=False)

        gr.Examples(examples=[[str(DEFAULTS.source), DEFAULT_AREAS]],
                    inputs=[video, areas_text], label="Sample video and its areas")

        preview_io = {"fn": preview, "inputs": [video, areas_text], "outputs": area_preview,
                      "show_progress": "hidden"}
        show.click(**preview_io, api_name="preview")
        for trigger in (video.change, areas_text.blur):
            trigger(**preview_io, api_visibility="private")
        reset.click(lambda: DEFAULT_AREAS, outputs=areas_text,
                    api_visibility="private").then(**preview_io, api_visibility="private")
        demo.load(**preview_io, api_visibility="private")
        run.click(analyse,
                  inputs=[video, areas_text, threshold, confidence, weights, max_seconds],
                  outputs=[result_video, table, ranked, pairs, files], api_name="analyse")
    return demo


if __name__ == "__main__":
    launch(build_demo())
