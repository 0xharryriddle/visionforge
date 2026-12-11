"""Gradio demo: upload a team-sport video, get every player tracked and coloured by team, the
per-team counts and a map of where each team played.

    python projects/team-tracking/app.py
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import gradio as gr
from pipeline import TeamTrackingConfig, TeamTrackingPipeline

from core.app import launch, result_outputs, run_upload
from core.config import load_config
from core.models import Segmenter, build_segmenter

HERE = Path(__file__).resolve().parent
DEFAULTS = load_config(HERE / "config.yaml", TeamTrackingConfig)
MODELS = ["yolo26n-seg.pt", "yolo26s-seg.pt", "yolo26m-seg.pt"]
SIZES = [640, 960, 1280]


@lru_cache(maxsize=2)
def get_segmenter(weights: str, confidence: float, imgsz: int) -> Segmenter:
    """Build (and keep) the model so repeated runs do not reload the weights."""
    return build_segmenter(DEFAULTS.model.model_copy(
        update={"weights": weights, "confidence": confidence, "imgsz": int(imgsz)}))


def analyse(video: str | None, fit_seconds: float, outlier_factor: float, drop_green: bool,
            confidence: float, weights: str, imgsz: int, max_seconds: float,
            progress=gr.Progress()):
    if not video:
        raise gr.Error("Upload a video (or click the example) first.")
    teams = DEFAULTS.teams.model_copy(update={"fit_seconds": float(fit_seconds),
                                              "outlier_factor": float(outlier_factor),
                                              "drop_green": bool(drop_green)})
    config = DEFAULTS.model_copy(update={"teams": teams})
    progress(0, desc="Loading model")
    pipeline = TeamTrackingPipeline(config, segmenter=get_segmenter(weights, confidence, imgsz))
    result = run_upload(pipeline, video, max_seconds=max_seconds, progress=progress)
    video_path, table, files = result_outputs(result)  # files include the position map
    positions = result.extras.get("positions")
    return video_path, str(positions) if positions else None, table, files


def build_demo() -> gr.Blocks:
    teams = DEFAULTS.teams
    with gr.Blocks(title="visionforge - team tracking") as demo:
        gr.Markdown(
            "# Team tracking\n"
            "Instance segmentation (YOLO-seg, people) + ByteTrack, then **two teams by kit "
            "colour, without training**: the shirt colour of every player (inside the mask) is "
            "clustered into two kits on the first seconds of the video, and each track keeps the "
            "majority of its per-frame votes. People far from both kits (referee, goalkeepers, "
            "spectators) are **other**. Team A is the lighter kit."
        )
        with gr.Row():
            with gr.Column():
                video = gr.Video(label="Input video (steady, wide camera)", sources=["upload"])
                with gr.Row():
                    fit_seconds = gr.Slider(1, 10, value=teams.fit_seconds, step=0.5,
                                            label="Learn the kits on the first (seconds)")
                    outlier_factor = gr.Slider(1.5, 5, value=teams.outlier_factor, step=0.1,
                                               label="'other' beyond x kit spread")
                drop_green = gr.Checkbox(value=teams.drop_green,
                                         label="Ignore grass-green pixels (untick if a team "
                                               "wears green)")
                with gr.Row():
                    confidence = gr.Slider(0.05, 0.9, value=DEFAULTS.model.confidence,
                                           step=0.05, label="Confidence threshold")
                    weights = gr.Dropdown(MODELS, value=DEFAULTS.model.weights, label="Model")
                    imgsz = gr.Dropdown(SIZES, value=DEFAULTS.model.imgsz,
                                        label="Inference size (raise for small players)")
                max_seconds = gr.Slider(0, 120, value=30, step=5,
                                        label="Process at most (seconds, 0 = whole video)")
                run = gr.Button("Track teams", variant="primary")
            with gr.Column():
                result_video = gr.Video(label="Annotated result", interactive=False)
                positions = gr.Image(label="Where each team played", type="filepath",
                                     format="png", interactive=False,
                                     buttons=["download", "fullscreen"])
                table = gr.Dataframe(label="Per team", interactive=False)
                files = gr.File(label="Summary files (JSON, CSV, PNG)", interactive=False)

        gr.Examples(examples=[[str(DEFAULTS.source)]], inputs=[video], label="Sample video")

        run.click(analyse,
                  inputs=[video, fit_seconds, outlier_factor, drop_green, confidence, weights,
                          imgsz, max_seconds],
                  outputs=[result_video, positions, table, files])
    return demo


if __name__ == "__main__":
    launch(build_demo())
