"""Gradio demo: upload a rally, get the ball's path cut into flights between contacts.

    python projects/ball-trajectory/app.py
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import gradio as gr
from pipeline import BallTrajectoryConfig, BallTrajectoryPipeline

from core.app import launch, result_outputs, run_upload
from core.config import load_config
from core.models import Segmenter, build_segmenter
from core.models.yoloe_seg import parse_prompts

HERE = Path(__file__).resolve().parent
DEFAULTS = load_config(HERE / "config.yaml", BallTrajectoryConfig)
MODELS = [
    ("yoloe-26s-seg-pf.pt - prompt-free, small (default)", "yoloe-26s-seg-pf.pt"),
    ("yoloe-26n-seg-pf.pt - prompt-free, nano (faster, misses the ball more)",
     "yoloe-26n-seg-pf.pt"),
    ("yoloe-26m-seg-pf.pt - prompt-free, medium (slower)", "yoloe-26m-seg-pf.pt"),
]
SIZES = [1280, 960, 640]


def default_ball_names() -> str:
    name = DEFAULTS.ball.class_name
    return ", ".join([name, *DEFAULTS.model.options.get("synonyms", {}).get(name, [])])


@lru_cache(maxsize=2)
def get_segmenter(weights: str, imgsz: int, names: tuple[str, ...]) -> Segmenter:
    """Build (and keep) the model so repeated runs do not reload the weights."""
    ball, *others = names
    player = DEFAULTS.players.class_name
    options = {**DEFAULTS.model.options, "synonyms": {ball: list(others)} if others else {}}
    return build_segmenter(DEFAULTS.model.model_copy(update={
        "weights": weights, "imgsz": imgsz, "classes": [ball, player], "options": options}))


def analyse(video: str | None, weights: str, imgsz: int, names: str, confidence: float,
            time_scale: float, max_seconds: float, progress=gr.Progress()):
    if not video:
        raise gr.Error("Upload a video (or click the sample) first.")
    try:
        parsed = tuple(parse_prompts(names))
        if not parsed:
            raise ValueError("Give at least one name for the ball.")
        progress(0, desc="Loading model")
        segmenter = get_segmenter(weights, int(imgsz), parsed)
    except (ValueError, RuntimeError) as error:  # a name the vocabulary does not know
        raise gr.Error(str(error)) from None
    custom_scale = time_scale != DEFAULTS.time_scale
    config = DEFAULTS.model_copy(update={
        "ball": DEFAULTS.ball.model_copy(update={"class_name": parsed[0],
                                                 "confidence": confidence}),
        "time_scale": time_scale or None,
        "time_scale_note": "set in the app" if custom_scale else DEFAULTS.time_scale_note,
    })
    pipeline = BallTrajectoryPipeline(config, segmenter=segmenter)
    result = run_upload(pipeline, video, max_seconds=max_seconds, progress=progress)
    annotated, table, files = result_outputs(result)
    return annotated, table, str(result.extras["paths"]), files


def build_demo() -> gr.Blocks:
    with gr.Blocks(title="visionforge - ball trajectory") as demo:
        gr.Markdown(
            "# Ball trajectory\n"
            "Follows the ball of a volleyball rally (YOLOE, prompt-free), removes the camera's "
            "own motion, and cuts the path into **flights** between **contacts**: for each "
            "flight its length, its highest point on screen and the player nearest the ball "
            "at each contact. Times are **video seconds**; with a time scale (slow-motion "
            "footage) the table adds estimated real seconds and the apex height h = g T^2 / 8 "
            "for flights between two contacts. The sample is slow motion: 0.3 is an estimate, "
            "not a measurement (see the README). Set 0 for no estimates, 1 for real-time "
            "footage."
        )
        with gr.Row():
            with gr.Column():
                video = gr.Video(label="Input video", sources=["upload"])
                names = gr.Textbox(
                    value=default_ball_names(), label="Names counted as the ball",
                    info="The first is the ball's name; the prompt-free model mostly calls "
                         "this volleyball a 'handball' or a 'basketball', so those count too.")
                with gr.Row():
                    weights = gr.Dropdown(MODELS, value=DEFAULTS.model.weights, label="Model")
                    imgsz = gr.Dropdown(SIZES, value=DEFAULTS.model.imgsz,
                                        label="Inference size",
                                        info="The ball is small: 1280 finds it most often.")
                with gr.Row():
                    confidence = gr.Slider(0.05, 0.9, value=DEFAULTS.ball.confidence, step=0.05,
                                           label="Ball confidence threshold")
                    time_scale = gr.Slider(0, 1, value=DEFAULTS.time_scale or 0, step=0.05,
                                           label="Time scale (real s per video s, 0 = unknown)")
                max_seconds = gr.Slider(0, 60, value=30, step=5,
                                        label="Process at most (seconds, 0 = whole video)",
                                        info="On a CPU the default model runs at about 3 "
                                             "frames per second.")
                run = gr.Button("Find the flights", variant="primary")
            with gr.Column():
                result_video = gr.Video(label="Annotated result", interactive=False)
                flights = gr.Dataframe(label="Flights", interactive=False)
                paths = gr.Image(label="All paths", interactive=False)
                files = gr.File(label="Summary files (JSON, CSV, PNG)", interactive=False)

        gr.Examples(examples=[[str(DEFAULTS.source)]], inputs=[video], label="Sample video")
        run.click(analyse,
                  inputs=[video, weights, imgsz, names, confidence, time_scale, max_seconds],
                  outputs=[result_video, flights, paths, files])
    return demo


if __name__ == "__main__":
    launch(build_demo())
