"""Gradio demo: upload an exercise video, pick the exercise, get the annotated video, the
repetitions per person and a table of every repetition.

    python projects/exercise-counter/app.py
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import gradio as gr
import pandas as pd
from logic import REP_COLUMNS
from pipeline import ExerciseCounterConfig, ExerciseCounterPipeline

from core.app import launch, result_outputs, run_upload
from core.config import load_config
from core.models import Segmenter, build_segmenter

HERE = Path(__file__).resolve().parent
DEFAULTS = load_config(HERE / "config.yaml", ExerciseCounterConfig)
MODELS = ["yolo26n-pose.pt", "yolo26s-pose.pt", "yolo26m-pose.pt"]


@lru_cache(maxsize=2)
def get_segmenter(weights: str, confidence: float) -> Segmenter:
    """Build (and keep) the pose model so repeated runs do not reload the weights."""
    return build_segmenter(
        DEFAULTS.model.model_copy(update={"weights": weights, "confidence": confidence})
    )


def describe(exercise: str) -> str:
    preset = DEFAULTS.presets[exercise]
    rest = preset.extended_label if preset.rest == "extended" else preset.flexed_label
    return (f"Angle at the **{preset.joints[1]}** ({'-'.join(preset.joints)}). One repetition "
            f"= a full cycle that starts and ends **{rest}** ({preset.rest}).")


def load_preset(exercise: str):
    """Reset the threshold sliders to the chosen preset's values."""
    preset = DEFAULTS.presets[exercise]
    return (describe(exercise), preset.extended_angle, preset.flexed_angle,
            preset.min_rep_seconds)


def analyse(video: str | None, exercise: str, extended: float, flexed: float,
            min_rep: float, joint_confidence: float, confidence: float, weights: str,
            max_seconds: float, progress=gr.Progress()):
    if not video:
        raise gr.Error("Upload a video (or click the example) first.")
    if extended <= flexed:
        raise gr.Error("The 'extended' angle must be larger than the 'flexed' angle.")
    config = DEFAULTS.with_preset(exercise, extended_angle=extended, flexed_angle=flexed,
                                  min_rep_seconds=min_rep)
    config = config.model_copy(update={"counting": config.counting.model_copy(
        update={"min_joint_confidence": joint_confidence})})
    progress(0, desc="Loading model")
    pipeline = ExerciseCounterPipeline(config, segmenter=get_segmenter(weights, confidence))
    result = run_upload(pipeline, video, max_seconds=max_seconds, progress=progress)
    result_video, people, files = result_outputs(result)
    reps = pd.DataFrame(pipeline.rep_table(), columns=list(REP_COLUMNS))
    return result_video, people, reps, files


def build_demo() -> gr.Blocks:
    preset = DEFAULTS.preset
    with gr.Blocks(title="visionforge - exercise counter") as demo:
        gr.Markdown(
            "# Exercise repetition counter\n"
            "Body pose (YOLO-pose) + ByteTrack. For every person the angle at one joint is "
            "measured on the more confidently detected side, smoothed, and a repetition is "
            "counted for each full cycle between the two thresholds (hysteresis: half "
            "repetitions and jitter around one threshold are not counted)."
        )
        with gr.Row():
            with gr.Column():
                video = gr.Video(label="Input video", sources=["upload"])
                exercise = gr.Dropdown(sorted(DEFAULTS.presets), value=DEFAULTS.exercise,
                                       label="Exercise preset")
                explanation = gr.Markdown(describe(DEFAULTS.exercise))
                with gr.Row():   # from 1: the angles must be > 0 (pipeline.Preset)
                    extended = gr.Slider(1, 180, value=preset.extended_angle, step=1,
                                         label="Extended above (deg)")
                    flexed = gr.Slider(1, 180, value=preset.flexed_angle, step=1,
                                       label="Flexed below (deg)")
                min_rep = gr.Slider(0, 3, value=preset.min_rep_seconds, step=0.1,
                                    label="Shortest repetition (seconds)")
                with gr.Row():
                    joint_confidence = gr.Slider(
                        0.1, 0.9, value=DEFAULTS.counting.min_joint_confidence, step=0.05,
                        label="Min joint confidence (else the frame is skipped)")
                    confidence = gr.Slider(0.05, 0.9, value=DEFAULTS.model.confidence,
                                           step=0.05, label="Person detection confidence")
                with gr.Row():
                    weights = gr.Dropdown(MODELS, value=DEFAULTS.model.weights, label="Model")
                    max_seconds = gr.Slider(0, 120, value=30, step=5,
                                            label="Process at most (seconds, 0 = whole video)")
                run = gr.Button("Count repetitions", variant="primary")
            with gr.Column():
                result_video = gr.Video(label="Annotated result", interactive=False)
                people = gr.Dataframe(label="Repetitions per person", interactive=False)
                reps = gr.Dataframe(label="Every repetition", interactive=False)
                files = gr.File(label="Summary files (JSON, CSV, per-repetition CSV)",
                                interactive=False)

        gr.Examples(examples=[[str(DEFAULTS.source), DEFAULTS.exercise]],
                    inputs=[video, exercise], label="Sample video")

        exercise.change(load_preset, inputs=exercise,
                        outputs=[explanation, extended, flexed, min_rep],
                        show_progress="hidden")
        run.click(analyse,
                  inputs=[video, exercise, extended, flexed, min_rep, joint_confidence,
                          confidence, weights, max_seconds],
                  outputs=[result_video, people, reps, files])
    return demo


if __name__ == "__main__":
    launch(build_demo())
