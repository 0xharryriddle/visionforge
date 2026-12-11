"""Gradio demo: upload a video, pick how people are anonymised, get the anonymised video and
the per-second statistics.

    python projects/privacy-blur/app.py
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import gradio as gr
from pipeline import PrivacyBlurConfig, PrivacyBlurPipeline

from core.app import launch, result_outputs, run_upload
from core.config import load_config
from core.models import Segmenter, build_segmenter

HERE = Path(__file__).resolve().parent
DEFAULTS = load_config(HERE / "config.yaml", PrivacyBlurConfig)
MODELS = ["yolo26n-seg.pt", "yolo26s-seg.pt", "yolo26m-seg.pt"]


@lru_cache(maxsize=2)
def get_segmenter(weights: str, confidence: float) -> Segmenter:
    """Build (and keep) the model so repeated runs do not reload the weights."""
    return build_segmenter(
        DEFAULTS.model.model_copy(update={"weights": weights, "confidence": confidence})
    )


def anonymise(video: str | None, mode: str, region: str, margin: float, hold_frames: float,
              show_panel: bool, confidence: float, weights: str, max_seconds: float,
              progress=gr.Progress()):
    if not video:
        raise gr.Error("Upload a video (or click the example) first.")
    privacy = DEFAULTS.privacy.model_copy(update={
        "mode": mode, "region": region, "margin": float(margin),
        "hold_frames": int(hold_frames), "show_panel": bool(show_panel),
    })
    config = DEFAULTS.model_copy(update={"privacy": privacy})
    progress(0, desc="Loading model")
    pipeline = PrivacyBlurPipeline(config, segmenter=get_segmenter(weights, confidence))
    return result_outputs(run_upload(pipeline, video, max_seconds=max_seconds,
                                     progress=progress))


def build_demo() -> gr.Blocks:
    privacy = DEFAULTS.privacy
    with gr.Blocks(title="visionforge - privacy blur") as demo:
        gr.Markdown(
            "# Privacy blur\n"
            "Instance segmentation (YOLO-seg) + ByteTrack. Every person is anonymised - blurred, "
            "pixelated or painted as a flat silhouette - and the result **fails safe**: masks "
            "are dilated, people the tracker has not confirmed are covered too, and a person "
            "the detector misses for a few frames stays covered where they were heading. "
            "A demo, not a compliance guarantee: check the output before you share it."
        )
        with gr.Row():
            with gr.Column():
                video = gr.Video(label="Input video", sources=["upload"])
                with gr.Row():
                    mode = gr.Radio(["blur", "pixelate", "silhouette"], value=privacy.mode,
                                    label="Mode")
                    region = gr.Radio(["body", "head"], value=privacy.region, label="Region")
                with gr.Row():
                    margin = gr.Slider(0, 0.2, value=privacy.margin, step=0.01,
                                       label="Margin (fraction of person height)")
                    hold = gr.Slider(0, 30, value=privacy.hold_frames, step=1,
                                     label="Hold after a missed detection (frames)")
                with gr.Row():
                    confidence = gr.Slider(0.01, 0.9, value=DEFAULTS.model.confidence,
                                           step=0.01, label="Confidence threshold")
                    weights = gr.Dropdown(MODELS, value=DEFAULTS.model.weights, label="Model")
                with gr.Row():
                    show_panel = gr.Checkbox(value=privacy.show_panel, label="Show stats panel")
                    max_seconds = gr.Slider(0, 120, value=30, step=5,
                                            label="Process at most (seconds, 0 = whole video)")
                run = gr.Button("Anonymise", variant="primary")
            with gr.Column():
                result_video = gr.Video(label="Anonymised result", interactive=False)
                table = gr.Dataframe(label="Per second: people, % of frame anonymised, "
                                           "regions covered by the hold", interactive=False)
                files = gr.File(label="Summary files (JSON, CSV)", interactive=False)

        gr.Examples(examples=[[str(DEFAULTS.source)]], inputs=[video], label="Sample video")

        run.click(anonymise,
                  inputs=[video, mode, region, margin, hold, show_panel, confidence, weights,
                          max_seconds],
                  outputs=[result_video, table, files])
    return demo


if __name__ == "__main__":
    launch(build_demo())
