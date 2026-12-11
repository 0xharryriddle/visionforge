"""Gradio demo: the same clip, tracker and counting rule, with checkpoints of different sizes.

    python projects/model-comparison/app.py

Pick one of the repository's sample clips (its model settings, tracker, line or gates and
count by eye come with it), tick the model sizes, and compare the counts, the detections and
the time per frame.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import gradio as gr
from logic import SIZE_NAMES, SIZES, format_truth
from pipeline import ModelComparisonConfig, ModelComparisonPipeline, build_model

from core.app import launch, result_outputs, run_upload
from core.config import ModelConfig, load_config
from core.models import Segmenter
from core.video import video_info

HERE = Path(__file__).resolve().parent
CONFIG = HERE / "config.yaml"
DEFAULTS = load_config(CONFIG, ModelComparisonConfig)
CLIPS = {name: load_config(CONFIG, ModelComparisonConfig, {"clip": name})
         for name in DEFAULTS.clips}
SIZE_CHOICES = [(f"{SIZE_NAMES[size]} ({size})", size) for size in ("n", "s", "m", "x")]


@lru_cache(maxsize=8)
def _model(model_json: str) -> Segmenter:
    """Build (and keep) a model so repeated runs do not reload the weights."""
    return build_model(ModelConfig.model_validate_json(model_json))


def pick_clip(name: str) -> str:
    return str(CLIPS[name].source)


def analyse(clip_name: str, sizes: list[str], device: str, max_seconds: float,
            progress=gr.Progress()):
    if not sizes:
        raise gr.Error("Tick at least one model size.")
    order = [size for size in SIZES if size in sizes]  # smallest first: it is the reference
    base = CLIPS[clip_name]
    model = base.model.model_copy(update={"device": device})
    config = base.model_copy(update={"models": order, "model": model})
    info = video_info(config.source)
    truncated = bool(max_seconds) and (info.total_frames is None
                                       or max_seconds * info.fps < info.total_frames)
    if truncated:  # the count by eye is for the whole clip
        config = config.model_copy(update={"truth": None})
    progress(0, desc="Loading models (the first run downloads missing weights)")
    segmenters = {weights: _model(model.model_copy(update={"weights": weights})
                                  .model_dump_json())
                  for weights in config.checkpoints}
    pipeline = ModelComparisonPipeline(config, segmenters=segmenters)
    result = run_upload(pipeline, config.source, max_seconds=max_seconds, progress=progress)
    truth = base.truth
    note = (f"**{clip_name}** on `{pipeline.device}`: count by eye "
            f"{format_truth(truth.count)} ({truth.source}). ")
    if truncated:
        note += (f"Only the first {max_seconds:g} s were processed, so the count by eye "
                 "(whole clip) is not compared; set the slider to 0 for the whole clip. ")
    note += ("`added` / `lost`: counting events a model has and the first (reference) model "
             "does not, and the reverse, matched in time; `x_reference`: its time per frame "
             "over the reference's, frame by frame.")
    return (*result_outputs(result), note)


def build_demo() -> gr.Blocks:
    first = DEFAULTS.clip or next(iter(CLIPS))
    with gr.Blocks(title="visionforge - model comparison") as demo:
        gr.Markdown(
            "# Model comparison\n"
            "Does a bigger model change the count, and what does it cost? Every frame is "
            "decoded once and run through each checkpoint of the YOLO26 segmentation family; "
            "each model gets its own ByteTrack tracker and counter with the source project's "
            "settings, so only the model differs between the tiles. Medium and extra-large "
            "are slow on a CPU: keep the clip short there."
        )
        with gr.Row():
            with gr.Column():
                clip = gr.Dropdown(list(CLIPS), value=first, label="Sample clip")
                video = gr.Video(value=str(CLIPS[first].source), label="Sample video",
                                 interactive=False)
                sizes = gr.CheckboxGroup(SIZE_CHOICES, value=list(DEFAULTS.models),
                                         label="Model sizes (the smallest is the reference)")
                device = gr.Radio(["auto", "cpu"], value="auto",
                                  label="Device (auto: the GPU when there is one)")
                max_seconds = gr.Slider(0, 40, value=10, step=5,
                                        label="Process at most (seconds, 0 = whole clip)")
                run = gr.Button("Compare models", variant="primary")
            with gr.Column():
                result_video = gr.Video(label="Side by side (one tile per model)",
                                        interactive=False)
                note = gr.Markdown()
                table = gr.Dataframe(label="One row per model", interactive=False)
                files = gr.File(label="Result files (JSON, CSV)", interactive=False)

        clip.change(pick_clip, inputs=clip, outputs=video, api_visibility="private")
        run.click(analyse, inputs=[clip, sizes, device, max_seconds],
                  outputs=[result_video, table, files, note], api_name="compare")
    return demo


if __name__ == "__main__":
    launch(build_demo())
