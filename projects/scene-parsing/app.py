"""Gradio demo: upload a street-level video, get every pixel labelled (road, building, vegetation,
sky ...) and the share of the view of each group over time - the green view index among them.

    python projects/scene-parsing/app.py
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import gradio as gr
from pipeline import SceneParsingConfig, SceneParsingPipeline
from semantic_model import SemanticParser

from core.annotate import draw_polygon
from core.app import launch, preview_frame, result_outputs, run_upload, to_rgb
from core.config import PolygonConfig, load_config

HERE = Path(__file__).resolve().parent
DEFAULTS = load_config(HERE / "config.yaml", SceneParsingConfig)
SIZES = [640, 1024]


@lru_cache(maxsize=2)
def get_parser(imgsz: int) -> SemanticParser:
    """Build (and keep) the model so repeated runs do not reload the weights."""
    return SemanticParser(DEFAULTS.model.model_copy(update={"imgsz": int(imgsz)}))


def is_sample(video: str | None) -> bool:
    """The bundled sample (Gradio serves examples from a cache copy with the same name)."""
    if not video:
        return False
    path, sample = Path(video), Path(DEFAULTS.source)
    return path.name == sample.name and path.stat().st_size == sample.stat().st_size


def regions_default(video: str | None) -> bool:
    """Ignore the config's regions only on the sample: they outline its dashboard and
    windscreen sticker, and on other footage they would hide part of the view."""
    return bool(DEFAULTS.ignore_regions) and is_sample(video)


def make_regions(use_default: bool, bottom: float) -> list[PolygonConfig]:
    """The config's ignore regions, or a strip along the bottom of the frame, or nothing."""
    if use_default:
        return list(DEFAULTS.ignore_regions)
    if bottom <= 0:
        return []
    top = 1.0 - float(bottom)
    return [PolygonConfig(name="bottom strip", points=[(0, top), (1, top), (1, 1), (0, 1)])]


def preview(video: str | None, use_default: bool, bottom: float):
    """First frame of the upload with the ignore regions outlined."""
    if not video:
        return None
    frame = preview_frame(video)
    height, width = frame.shape[:2]
    for region in make_regions(use_default, bottom):
        draw_polygon(frame, region.to_pixels(width, height), color=(200, 200, 200),
                     label="ignored", fill_opacity=0.35)
    return to_rgb(frame)


def analyse(video: str | None, use_default: bool, bottom: float, bin_seconds: float,
            imgsz: int, max_seconds: float, progress=gr.Progress()):
    if not video:
        raise gr.Error("Upload a video (or click the example) first.")
    config = DEFAULTS.model_copy(update={
        "ignore_regions": make_regions(use_default, bottom),
        "bin_seconds": float(bin_seconds),
        "model": DEFAULTS.model.model_copy(update={"imgsz": int(imgsz)}),
    })
    progress(0, desc="Loading model")
    pipeline = SceneParsingPipeline(config, parser=get_parser(int(imgsz)))
    result = run_upload(pipeline, video, max_seconds=max_seconds, progress=progress)
    # The chart and the timeline CSV are this project's extra outputs, written by finish().
    video_path, table, files = result_outputs(result)
    headline = result.summary.get("headline", {})
    text = " | ".join(f"**{key.removesuffix('_pct').replace('_', ' ')}** {value:.1f}%"
                      for key, value in headline.items())
    return video_path, str(result.extras["chart"]), text, table, files


def build_demo() -> gr.Blocks:
    with gr.Blocks(title="visionforge - scene parsing") as demo:
        gr.Markdown(
            "# Scene parsing\n"
            "Semantic segmentation (YOLO26-sem, trained on Cityscapes street scenes) labels every "
            "pixel as road, sidewalk, building, vegetation, sky, person, car ... The shares are "
            "added up per group - **green** (vegetation + terrain) is the *green view index* of "
            "urban planning - and followed over time. Works best on street-level footage filmed "
            "from a car, bike or on foot."
        )
        with gr.Row():
            with gr.Column():
                video = gr.Video(label="Input video (street level)", sources=["upload"])
                use_default = gr.Checkbox(
                    value=False,
                    label="Ignore the dashboard and windscreen sticker of the sample "
                          "(regions from config.yaml)")
                bottom = gr.Slider(0, 0.4, value=0, step=0.01,
                                   label="Otherwise ignore a strip at the bottom (fraction of "
                                         "the height, 0 = none)")
                region_preview = gr.Image(label="Ignored regions (first frame)",
                                          interactive=False)
                with gr.Row():
                    bin_seconds = gr.Slider(1, 60, value=DEFAULTS.bin_seconds, step=1,
                                            label="Time bin (seconds)")
                    imgsz = gr.Dropdown(SIZES, value=DEFAULTS.model.imgsz,
                                        label="Model input size (1024 = as trained)")
                max_seconds = gr.Slider(0, 120, value=30, step=5,
                                        label="Process at most (seconds, 0 = whole video)")
                run = gr.Button("Parse the scene", variant="primary")
            with gr.Column():
                result_video = gr.Video(label="Annotated result", interactive=False)
                headline = gr.Markdown()
                chart = gr.Image(label="Share of the view by group", type="filepath",
                                 format="png", interactive=False,
                                 buttons=["download", "fullscreen"])
                table = gr.Dataframe(label="Share per class (% of analysed pixels)",
                                     interactive=False)
                files = gr.File(label="Summary files (JSON, CSV, timeline CSV, chart)",
                                interactive=False)

        gr.Examples(examples=[[str(DEFAULTS.source)]], inputs=[video], label="Sample video")

        video.change(regions_default, inputs=[video], outputs=[use_default])
        region_inputs = [video, use_default, bottom]
        for component in region_inputs:
            component.change(preview, inputs=region_inputs, outputs=region_preview,
                             show_progress="hidden")
        run.click(analyse,
                  inputs=[*region_inputs, bin_seconds, imgsz, max_seconds],
                  outputs=[result_video, chart, headline, table, files])
    return demo


if __name__ == "__main__":
    launch(build_demo())
