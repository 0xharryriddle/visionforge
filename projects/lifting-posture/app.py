"""Gradio demo: upload a video, get the annotated video, every bend with its class, the time
in each trunk band per person, and a chart of the angles.

    python projects/lifting-posture/app.py
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import gradio as gr
import pandas as pd
from logic import BEND_COLUMNS
from pipeline import LiftingPostureConfig, LiftingPosturePipeline

from core.app import launch, result_outputs, run_upload
from core.config import load_config
from core.models import Segmenter, build_segmenter
from core.paths import ASSETS_DIR

HERE = Path(__file__).resolve().parent
DEFAULTS = load_config(HERE / "config.yaml", LiftingPostureConfig)
MODELS = ["yolo26n-pose.pt", "yolo26s-pose.pt", "yolo26m-pose.pt"]
# The squat sample of exercise-counter shows the bent-knee class (used in place, not copied).
SQUATS = ASSETS_DIR / "exercise-counter" / "sample.mp4"


@lru_cache(maxsize=2)
def get_segmenter(weights: str, confidence: float) -> Segmenter:
    """Build (and keep) the pose model so repeated runs do not reload the weights."""
    return build_segmenter(
        DEFAULTS.model.model_copy(update={"weights": weights, "confidence": confidence})
    )


def analyse(video: str | None, straight_knee: float, bend_trunk: float, frontal_ratio: float,
            cuts: bool, confidence: float, weights: str, max_seconds: float,
            progress=gr.Progress()):
    if not video:
        raise gr.Error("Upload a video (or click an example) first.")
    posture = DEFAULTS.posture
    if straight_knee <= posture.bent_knee_deg:
        raise gr.Error(f"'Straight knee' must be above {posture.bent_knee_deg:g} degrees.")
    try:
        posture = posture.model_validate({
            **posture.model_dump(), "straight_knee_deg": straight_knee,
            "bend_trunk_deg": bend_trunk,
            "bend_trunk_exit_deg": min(posture.bend_trunk_exit_deg, bend_trunk),
            "frontal_ratio": frontal_ratio,
            "frontal_exit_ratio": max(posture.three_quarter_ratio + 0.01, frontal_ratio - 0.06)})
    except ValueError as error:
        raise gr.Error(str(error)) from error
    config = DEFAULTS.model_copy(update={
        "posture": posture, "cut_threshold": DEFAULTS.cut_threshold if cuts else None})
    progress(0, desc="Loading model")
    pipeline = LiftingPosturePipeline(config, segmenter=get_segmenter(weights, confidence))
    result = run_upload(pipeline, video, max_seconds=max_seconds, progress=progress)
    result_video, people, files = result_outputs(result)
    bends = pd.DataFrame(pipeline.bend_table(), columns=list(BEND_COLUMNS))
    return result_video, bends, str(result.extras["chart"]), people, files


def build_demo() -> gr.Blocks:
    posture = DEFAULTS.posture
    with gr.Blocks(title="visionforge - lifting posture") as demo:
        gr.Markdown(
            "# Lifting posture\n"
            "Body pose (YOLO-pose) + ByteTrack. For every person: trunk flexion (hip to "
            "shoulder against the vertical) and the knee angle, every bend with its class "
            "(bent back, semi-squat, bent knees, from the knee angle at the deepest point), "
            "and the time spent with the trunk at 0-20, 20-60 and over 60 degrees. Angles are "
            "only valid from the side or three-quarters; a frontal view is flagged instead. "
            "**A demonstration of pose estimation, not a medical or safety assessment.**"
        )
        with gr.Row():
            with gr.Column():
                video = gr.Video(label="Input video", sources=["upload"])
                with gr.Row():
                    straight_knee = gr.Slider(100, 175, value=posture.straight_knee_deg, step=1,
                                              label="Bent back: knee at least (deg)")
                    bend_trunk = gr.Slider(10, 80, value=posture.bend_trunk_deg, step=1,
                                           label="A bend starts: trunk above (deg)")
                with gr.Row():
                    frontal = gr.Slider(0.4, 1.0, value=posture.frontal_ratio, step=0.01,
                                        label="Frontal view from shoulder ratio")
                    confidence = gr.Slider(0.05, 0.9, value=DEFAULTS.model.confidence,
                                           step=0.05, label="Person detection confidence")
                cuts = gr.Checkbox(value=DEFAULTS.cut_threshold is not None,
                                   label="Edited video: start tracking over at every cut")
                with gr.Row():
                    weights = gr.Dropdown(MODELS, value=DEFAULTS.model.weights, label="Model")
                    max_seconds = gr.Slider(0, 120, value=30, step=5,
                                            label="Process at most (seconds, 0 = whole video)")
                run = gr.Button("Measure posture", variant="primary")
            with gr.Column():
                result_video = gr.Video(label="Annotated result", interactive=False)
                bends = gr.Dataframe(label="Bends", interactive=False)
                chart = gr.Image(label="Trunk and knee angle per person", interactive=False)
                people = gr.Dataframe(label="Time per trunk band, per person",
                                      interactive=False)
                files = gr.File(label="Files (JSON, CSV, bends, per-frame angles, chart)",
                                interactive=False)

        examples = [[str(DEFAULTS.source)]]
        if SQUATS.exists():
            examples.append([str(SQUATS)])
        gr.Examples(examples=examples, inputs=[video],
                    label="Samples (box handling, two shots; squats from exercise-counter)")
        run.click(analyse,
                  inputs=[video, straight_knee, bend_trunk, frontal, cuts, confidence, weights,
                          max_seconds],
                  outputs=[result_video, bends, chart, people, files])
    return demo


if __name__ == "__main__":
    launch(build_demo())
