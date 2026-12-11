"""Gradio demo: upload camera-trap footage, get the visit log, the snapshots and a timeline.

    python projects/wildlife-monitor/app.py
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import gradio as gr
import pandas as pd
from pipeline import WildlifeMonitorConfig, WildlifeMonitorPipeline

from core.app import launch, run_upload
from core.config import load_config
from core.models import Segmenter, build_segmenter
from core.models.yoloe_seg import parse_prompts

HERE = Path(__file__).resolve().parent
DEFAULTS = load_config(HERE / "config.yaml", WildlifeMonitorConfig)
MODELS = [
    ("yoloe-26n-seg-pf.pt - prompt-free, nano", "yoloe-26n-seg-pf.pt"),
    ("yoloe-26s-seg-pf.pt - prompt-free, small", "yoloe-26s-seg-pf.pt"),
]


def is_sample(video: str | None) -> bool:
    """The bundled sample (Gradio serves examples from a cache copy with the same name)."""
    if not video:
        return False
    path, sample = Path(video), Path(DEFAULTS.source)
    return path.name == sample.name and path.stat().st_size == sample.stat().st_size


def status_bar_default(video: str | None) -> bool:
    """Blank the configured status bar only on the sample: it is where the sample's camera
    puts its bar, and on other footage it would hide a strip of the picture."""
    return bool(DEFAULTS.ignore) and is_sample(video)


@lru_cache(maxsize=2)
def get_segmenter(weights: str, names: tuple[str, ...], confidence: float) -> Segmenter:
    """Build (and keep) the model so repeated runs do not reload the weights."""
    return build_segmenter(DEFAULTS.model.model_copy(update={
        "weights": weights, "classes": list(names), "confidence": confidence}))


def analyse(video: str | None, species: str, generic: str, confidence: float, gap: float,
            min_visit: float, cuts: bool, ignore_status_bar: bool, weights: str,
            max_seconds: float, progress=gr.Progress()):
    if not video:
        raise gr.Error("Upload a video (or click the sample) first.")
    try:
        names = tuple(parse_prompts(species))
        generic_names = parse_prompts(generic) if generic.strip() else []
        progress(0, desc="Loading model")
        segmenter = get_segmenter(weights, names, confidence)
    except (ValueError, RuntimeError) as error:  # a name outside the model's vocabulary
        raise gr.Error(str(error)) from None
    visits = DEFAULTS.visits.model_copy(update={
        "gap_seconds": gap, "min_seconds": min_visit, "generic": generic_names,
        "cut_threshold": DEFAULTS.visits.cut_threshold if cuts else None})
    config = DEFAULTS.model_copy(update={
        "visits": visits, "ignore": DEFAULTS.ignore if ignore_status_bar else []})
    pipeline = WildlifeMonitorPipeline(config, segmenter=segmenter)
    result = run_upload(pipeline, video, max_seconds=max_seconds, progress=progress)
    footage = result.summary["footage"]
    headline = (f"**{footage['visits']} visits** in {footage['seconds']:.1f} s of footage "
                f"({len(footage['clips'])} clip(s)); **{footage['empty_pct']:.1f} %** without "
                f"an animal; {footage['false_triggers']} false trigger(s) rejected.")
    snapshots = sorted(Path(result.extras["snapshots"]).glob("visit_*.jpg"))
    files = [result.summary_path, result.table_path, result.extras["sheet"],
             result.extras["timeline"], *snapshots]
    return (str(result.video_path), headline, pd.DataFrame(result.table),
            str(result.extras["sheet"]), str(result.extras["timeline"]),
            [str(path) for path in files])


def build_demo() -> gr.Blocks:
    visits = DEFAULTS.visits
    with gr.Blocks(title="visionforge - wildlife monitor") as demo:
        gr.Markdown(
            "# Wildlife monitor\n"
            "Camera-trap triage: open-vocabulary segmentation (YOLOE) finds the animals, and "
            "the footage becomes a **visit log** - species (by a vote over the visit), start, "
            "end, most animals at once and the best snapshot - with a contact sheet, a "
            "timeline and the share of footage without an animal. The species names of the "
            "small model are often wrong: treat them as a hint (see the project README)."
        )
        with gr.Row():
            with gr.Column():
                video = gr.Video(label="Camera-trap footage (one clip or several in a row)",
                                 sources=["upload"])
                species = gr.Textbox(
                    value=", ".join(DEFAULTS.model.classes),
                    label="Names to look for (comma-separated)",
                    info="From the model's 4,585-name vocabulary: deer, moose, wolf, fox, "
                         "bear, goose, ... (no elk, boar, lynx or hare).")
                generic = gr.Textbox(value=", ".join(visits.generic),
                                     label="Generic names (find an animal, name no species)")
                with gr.Row():
                    confidence = gr.Slider(0.05, 0.9, value=DEFAULTS.model.confidence,
                                           step=0.05, label="Confidence threshold")
                    weights = gr.Dropdown(MODELS, value=DEFAULTS.model.weights, label="Model")
                with gr.Row():
                    gap = gr.Slider(0, 120, value=visits.gap_seconds, step=0.5,
                                    label="Visit goes on if the animal is back within (s)")
                    min_visit = gr.Slider(0, 10, value=visits.min_seconds, step=0.1,
                                          label="Shortest visit (s)")
                with gr.Row():
                    cuts = gr.Checkbox(value=visits.cut_threshold is not None,
                                       label="Several clips in a row (a cut ends a visit)")
                    ignore = gr.Checkbox(value=False,
                                         label="Ignore the status bar at the bottom",
                                         info="On for the sample, whose camera has one there")
                max_seconds = gr.Slider(0, 600, value=120, step=10,
                                        label="Process at most (seconds, 0 = whole video)")
                run = gr.Button("Log visits", variant="primary")
            with gr.Column():
                result_video = gr.Video(label="Annotated result", interactive=False)
                headline = gr.Markdown()
                table = gr.Dataframe(label="Visits", interactive=False)
                sheet = gr.Image(label="Contact sheet (best snapshot of every visit)",
                                 interactive=False)
                strip = gr.Image(label="Timeline", interactive=False)
                files = gr.File(label="Files (JSON, CSV, images)", interactive=False)

        gr.Examples(examples=[[str(DEFAULTS.source)]], inputs=[video], label="Sample video")
        video.change(status_bar_default, inputs=[video], outputs=[ignore])
        run.click(analyse,
                  inputs=[video, species, generic, confidence, gap, min_visit, cuts, ignore,
                          weights, max_seconds],
                  outputs=[result_video, headline, table, sheet, strip, files])
    return demo


if __name__ == "__main__":
    launch(build_demo())
