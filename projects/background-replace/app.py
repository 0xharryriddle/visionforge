"""Gradio demo: upload a video, choose what goes behind the subject, get the new video, the
alpha matte and the per-second statistics.

    python projects/background-replace/app.py
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import gradio as gr
from pipeline import (
    BackgroundReplaceConfig,
    BackgroundReplacePipeline,
    pose_model_config,
    segmentation_model_config,
)

from core.app import launch, result_outputs, run_upload
from core.config import load_config
from core.models import Segmenter, build_segmenter

HERE = Path(__file__).resolve().parent
DEFAULTS = load_config(HERE / "config.yaml", BackgroundReplaceConfig)
MODELS = ["yolo26n-seg.pt", "yolo26s-seg.pt", "yolo26m-seg.pt"]


@lru_cache(maxsize=4)
def get_segmenter(weights: str, held: bool) -> Segmenter:
    """Build (and keep) the model so repeated runs do not reload the weights."""
    config = DEFAULTS.model_copy(update={
        "model": DEFAULTS.model.model_copy(update={"weights": weights}),
        "held": DEFAULTS.held.model_copy(update={"enabled": held}),
    })
    return build_segmenter(segmentation_model_config(config))


@lru_cache(maxsize=1)
def get_pose() -> Segmenter:
    return build_segmenter(pose_model_config(DEFAULTS))


def replace(video: str | None, mode: str, image: str | None, colour: str, blur_sigma: float,
            subjects: float, held: bool, temporal: float, weights: str, max_seconds: float,
            progress=gr.Progress()):
    if not video:
        raise gr.Error("Upload a video (or click the example) first.")
    if mode == "image" and image is None:
        gr.Info("No background picture uploaded: using the built-in studio backdrop.")
    background = DEFAULTS.background.model_copy(update={
        "mode": mode, "image": Path(image) if image else None, "colour": colour or "#1f6f5c",
        "blur_sigma": float(blur_sigma)})
    config = DEFAULTS.model_copy(update={
        "model": DEFAULTS.model.model_copy(update={"weights": weights}),
        "background": background,
        "subject": DEFAULTS.subject.model_copy(update={"max_subjects": int(subjects)}),
        "held": DEFAULTS.held.model_copy(update={"enabled": bool(held)}),
        "matte": DEFAULTS.matte.model_copy(update={"temporal": float(temporal)}),
    })
    progress(0, desc="Loading model")
    pipeline = BackgroundReplacePipeline(config, segmenter=get_segmenter(weights, bool(held)),
                                         pose=get_pose() if held else None)
    result = run_upload(pipeline, video, max_seconds=max_seconds, progress=progress)
    video_out, table, files = result_outputs(result)
    cutout = result.extras.get("cutout")
    return video_out, table, str(cutout) if cutout else None, files


def build_demo() -> gr.Blocks:
    background = DEFAULTS.background
    with gr.Blocks(title="visionforge - background replace") as demo:
        gr.Markdown(
            "# Background replace\n"
            "Instance segmentation (YOLO-seg) finds the people; the one or two largest are the "
            "subject, and objects in their hands (a phone, a bag, a kettlebell) are added to "
            "them with the help of a pose model. The matte is smoothed over time where the "
            "picture is still, eroded 1 px and feathered, then the background is replaced. "
            "No green screen needed. The default model (`yolo26m-seg`) is slow on a CPU: "
            "pick `yolo26n-seg` for a quick try, at the cost of cut-off limbs."
        )
        with gr.Row():
            with gr.Column():
                video = gr.Video(label="Input video", sources=["upload"])
                mode = gr.Radio(["image", "blur", "colour", "matte"], value=background.mode,
                                label="Background")
                with gr.Row():
                    image = gr.Image(label="Background picture (image mode)", type="filepath",
                                     sources=["upload"], height=140)
                    with gr.Column():
                        colour = gr.ColorPicker(value=background.colour,
                                                label="Colour (colour mode)")
                        blur_sigma = gr.Slider(4, 40, value=background.blur_sigma, step=1,
                                               label="Blur strength (blur mode)")
                with gr.Row():
                    subjects = gr.Slider(1, 4, value=DEFAULTS.subject.max_subjects, step=1,
                                         label="People kept (largest first)")
                    held = gr.Checkbox(value=DEFAULTS.held.enabled,
                                       label="Keep held objects (runs a pose model)")
                with gr.Row():
                    temporal = gr.Slider(0, 0.9, value=DEFAULTS.matte.temporal, step=0.05,
                                         label="Temporal smoothing (0 = off)")
                    weights = gr.Dropdown(MODELS, value=DEFAULTS.model.weights, label="Model")
                max_seconds = gr.Slider(0, 60, value=12, step=1,
                                        label="Process at most (seconds, 0 = whole video)")
                run = gr.Button("Replace background", variant="primary")
            with gr.Column():
                result_video = gr.Video(label="Result (alpha matte bottom right)",
                                        interactive=False)
                cutout = gr.Image(label="Cut-out with transparency (PNG)", type="filepath",
                                  interactive=False, height=200)
                table = gr.Dataframe(label="Per second: subjects, held objects, matte share, "
                                           "flicker", interactive=False)
                files = gr.File(label="Files (summary, per-frame table, matte video, cut-out)",
                                interactive=False)

        gr.Examples(examples=[[str(DEFAULTS.source)]], inputs=[video], label="Sample video")

        run.click(replace,
                  inputs=[video, mode, image, colour, blur_sigma, subjects, held, temporal,
                          weights, max_seconds],
                  outputs=[result_video, table, cutout, files])
    return demo


if __name__ == "__main__":
    launch(build_demo())
