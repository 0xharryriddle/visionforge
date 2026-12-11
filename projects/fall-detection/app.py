"""Gradio demo: upload a video, get the annotated video, the falls and every time someone was
on the ground, and a chart of the torso angle per person.

    python projects/fall-detection/app.py
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import gradio as gr
import pandas as pd
from logic import EVENT_COLUMNS
from pipeline import FallDetectionConfig, FallDetectionPipeline

from core.app import launch, result_outputs, run_upload
from core.config import load_config
from core.models import Segmenter, build_segmenter

HERE = Path(__file__).resolve().parent
DEFAULTS = load_config(HERE / "config.yaml", FallDetectionConfig)
MODELS = ["yolo26n-pose.pt", "yolo26s-pose.pt", "yolo26m-pose.pt"]


@lru_cache(maxsize=2)
def get_segmenter(weights: str, confidence: float) -> Segmenter:
    """Build (and keep) the pose model so repeated runs do not reload the weights."""
    return build_segmenter(
        DEFAULTS.model.model_copy(update={"weights": weights, "confidence": confidence})
    )


def analyse(video: str | None, alert_seconds: float, fall_max_seconds: float,
            torso_down_deg: float, use_height: bool, confidence: float, weights: str,
            max_seconds: float, progress=gr.Progress()):
    if not video:
        raise gr.Error("Upload a video (or click the example) first.")
    detection = DEFAULTS.detection
    if torso_down_deg <= detection.torso_up_deg:
        raise gr.Error(f"'Lying above' must be more than {detection.torso_up_deg:g} degrees.")
    config = DEFAULTS.model_copy(update={"detection": detection.model_copy(update={
        "alert_seconds": alert_seconds, "fall_max_seconds": fall_max_seconds,
        "torso_down_deg": torso_down_deg, "use_height": use_height})})
    progress(0, desc="Loading model")
    pipeline = FallDetectionPipeline(config, segmenter=get_segmenter(weights, confidence))
    result = run_upload(pipeline, video, max_seconds=max_seconds, progress=progress)
    result_video, people, files = result_outputs(result)
    events = pd.DataFrame(pipeline.event_table(), columns=list(EVENT_COLUMNS))
    return result_video, people, events, str(result.extras["chart"]), files


def build_demo() -> gr.Blocks:
    detection = DEFAULTS.detection
    with gr.Blocks(title="visionforge - fall detection") as demo:
        gr.Markdown(
            "# Fall detection\n"
            "Body pose (YOLO-pose) + ByteTrack. Every person's posture is read on each frame "
            "from the torso angle, the box shape and the legs. Going from upright to lying "
            "within about a second, with the hips coming down, is a **fall**; a slower "
            "descent is **got down**. Lying longer than the alarm time raises the **alarm**. "
            "A demo on staged footage - not a medical or safety device."
        )
        with gr.Row():
            with gr.Column():
                video = gr.Video(label="Input video", sources=["upload"])
                with gr.Row():
                    alert = gr.Slider(1, 30, value=detection.alert_seconds, step=0.5,
                                      label="Alarm after lying (seconds)")
                    fall_max = gr.Slider(0.3, 3, value=detection.fall_max_seconds, step=0.1,
                                         label="Fall = descent within (seconds)")
                with gr.Row():
                    torso_down = gr.Slider(40, 90, value=detection.torso_down_deg, step=1,
                                           label="Lying: torso angle above (deg)")
                    confidence = gr.Slider(0.05, 0.9, value=DEFAULTS.model.confidence,
                                           step=0.05, label="Person detection confidence")
                use_height = gr.Checkbox(
                    value=detection.use_height,
                    label="Also use the box height against the standing height "
                          "(fixed camera without zoom only)")
                with gr.Row():
                    weights = gr.Dropdown(MODELS, value=DEFAULTS.model.weights, label="Model")
                    max_seconds = gr.Slider(0, 120, value=40, step=5,
                                            label="Process at most (seconds, 0 = whole video)")
                run = gr.Button("Detect falls", variant="primary")
            with gr.Column():
                result_video = gr.Video(label="Annotated result", interactive=False)
                events = gr.Dataframe(label="Events (falls, got down, found down)",
                                      interactive=False)
                chart = gr.Image(label="Torso angle per person", interactive=False)
                people = gr.Dataframe(label="People", interactive=False)
                files = gr.File(label="Files (JSON, CSV, events, per-frame signals, chart)",
                                interactive=False)

        gr.Examples(examples=[[str(DEFAULTS.source)]], inputs=[video], label="Sample video")
        run.click(analyse,
                  inputs=[video, alert, fall_max, torso_down, use_height, confidence, weights,
                          max_seconds],
                  outputs=[result_video, people, events, chart, files])
    return demo


if __name__ == "__main__":
    launch(build_demo())
