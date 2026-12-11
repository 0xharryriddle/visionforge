"""Gradio demo: how bad can the picture get before the count is wrong?

    python projects/stress-test/app.py

Pick one of the repository's sample clips (its model, tracker, line and count by eye come
with it), a degradation and its levels, and compare the counts level by level with the clean
run.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import gradio as gr
import pandas as pd
from logic import DEGRADATIONS, check_level, parse_level
from pipeline import StressTestConfig, StressTestPipeline

from core.app import launch, run_upload, to_rgb
from core.config import ModelConfig, load_config
from core.models import Segmenter, build_segmenter
from core.video import video_info

HERE = Path(__file__).resolve().parent
CONFIG = HERE / "config.yaml"
DEFAULTS = load_config(CONFIG, StressTestConfig)
CLIPS = {name: load_config(CONFIG, StressTestConfig, {"clip": name}) for name in DEFAULTS.clips}
DEGRADATION_CHOICES = [(f"{spec.name} - {spec.description}", spec.name)
                       for spec in DEGRADATIONS.values()]


@lru_cache(maxsize=2)
def _segmenter(model_json: str) -> Segmenter:
    """Build (and keep) a model so repeated runs do not reload the weights."""
    return build_segmenter(ModelConfig.model_validate_json(model_json))


def default_levels(name: str) -> str:
    """The degradation's default levels as text, e.g. ``1/16, 1/64`` or ``540, 360``."""
    texts = []
    for value in DEFAULTS.levels.get(name) or DEGRADATIONS[name].levels:
        texts.append(f"1/{round(1 / value)}" if name == "lowlight" else f"{value:g}")
    return ", ".join(texts)


def describe(name: str) -> str:
    spec = DEGRADATIONS[name]
    return (f"**{spec.name}**: {spec.description}. Parameter: {spec.parameter} "
            f"({spec.unit}); clean = {spec.clean:g}.")


def on_degradation(name: str):
    return default_levels(name), describe(name)


def parse_levels(text: str, degradation: str) -> list[float]:
    try:
        values = [parse_level(part) for part in text.replace(";", ",").split(",")
                  if part.strip()]
    except (ValueError, ZeroDivisionError) as error:
        raise gr.Error(f"Levels: numbers or fractions such as 1/64, separated by commas "
                       f"({error}).") from error
    if not values:
        raise gr.Error("Give at least one level.")
    for value in values:
        try:
            check_level(degradation, value)
        except ValueError as error:
            raise gr.Error(f"Levels: {error}.") from error
    return values


def analyse(clip_name: str, degradation: str, levels_text: str, max_seconds: float,
            progress=gr.Progress()):
    levels = parse_levels(levels_text, degradation)
    base = CLIPS[clip_name]
    info = video_info(base.source)
    truncated = bool(max_seconds) and (info.total_frames is None
                                       or max_seconds * info.fps < info.total_frames)
    try:
        config = load_config(CONFIG, StressTestConfig,
                             {"clip": clip_name, "degradation": degradation,
                              f"levels.{degradation}": levels})
    except ValueError as error:
        raise gr.Error(str(error)) from error
    if truncated:  # the count by eye is for the whole clip
        config = config.model_copy(update={"truth": None})
    progress(0, desc="Loading model")
    segmenter = _segmenter(config.model.model_dump_json())
    pipeline = StressTestPipeline(config, segmenter=segmenter)
    result = run_upload(pipeline, base.source, max_seconds=max_seconds, progress=progress)
    verdict = "; ".join(pipeline.verdicts())
    note = (f"**{clip_name}, {degradation}: {verdict}.** Clean run: "
            f"{pipeline.results()['clean_count']} counted. A level is broken when its count "
            "differs from the clean run by more than one event or 10 %, whichever is larger. ")
    if config.truth is not None:
        note += f"Count by eye: {config.truth.count[0]}-{config.truth.count[1]}."
    else:
        note += (f"Only the first {max_seconds:g} s were processed, so the count by eye (whole "
                 "clip) is not compared. Set the slider to 0 for the whole clip.")
    chart = to_rgb(pipeline.chart())
    files = [result.summary_path, result.table_path, *result.extras.values()]
    return (str(result.video_path), chart, pd.DataFrame(result.table),
            [str(path) for path in files], note)


def build_demo() -> gr.Blocks:
    first = DEFAULTS.clip or next(iter(CLIPS))
    with gr.Blocks(title="visionforge - stress test") as demo:
        gr.Markdown(
            "# Stress test\n"
            "How bad can the picture get before the count is wrong? The same sample clip is "
            "degraded in controlled steps (blur, low light, noise, resolution, JPEG, frame "
            "rate) and the **same counter** - the source project's model, tracker and line - "
            "runs on every version. Each level costs one more model pass per frame: on a CPU "
            "keep the levels few and the seconds short."
        )
        with gr.Row():
            with gr.Column():
                clip = gr.Dropdown(list(CLIPS), value=first, label="Sample clip")
                degradation = gr.Dropdown(DEGRADATION_CHOICES, value=DEFAULTS.degradation,
                                          label="Degradation")
                about = gr.Markdown(describe(DEFAULTS.degradation))
                levels = gr.Textbox(default_levels(DEFAULTS.degradation),
                                    label="Levels, mild to severe (comma separated; "
                                          "fractions such as 1/64 allowed)")
                max_seconds = gr.Slider(0, 40, value=10, step=1,
                                        label="Process at most (seconds, 0 = whole clip)")
                run = gr.Button("Run the stress test", variant="primary")
            with gr.Column():
                result_video = gr.Video(label="One tile per level (what the model saw)",
                                        interactive=False)
                note = gr.Markdown()
                chart = gr.Image(label="Count against level", interactive=False)
                table = gr.Dataframe(label="One row per level", interactive=False)
                files = gr.File(label="Result files (JSON, CSV, PNG)", interactive=False)

        degradation.change(on_degradation, inputs=degradation, outputs=[levels, about],
                           api_visibility="private")
        run.click(analyse, inputs=[clip, degradation, levels, max_seconds],
                  outputs=[result_video, chart, table, files, note], api_name="stress")
    return demo


if __name__ == "__main__":
    launch(build_demo())
