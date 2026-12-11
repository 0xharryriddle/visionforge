"""Gradio demo: hard hat and hi-vis vest per tracked worker, compliance over time, violations.

    python projects/ppe-compliance/app.py
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import gradio as gr
import pandas as pd
from pipeline import PPECompliancePipeline, PPEConfig

from core.app import launch, run_upload
from core.config import load_config
from core.models import Segmenter, build_segmenter

HERE = Path(__file__).resolve().parent
DEFAULTS = load_config(HERE / "config.yaml", PPEConfig)
PPE_MODELS = ["yoloe-26n-seg-pf.pt", "yoloe-26s-seg-pf.pt"]
REQUIRE = {"hard hat": "hard_hat", "hi-vis vest": "vest"}


@lru_cache(maxsize=2)
def people_model(confidence: float) -> Segmenter:
    """Build (and keep) the person model so repeated runs do not reload the weights."""
    return build_segmenter(DEFAULTS.model.model_copy(update={"confidence": confidence}))


@lru_cache(maxsize=2)
def ppe_model(weights: str) -> Segmenter:
    return build_segmenter(DEFAULTS.ppe_model.model_copy(update={"weights": weights}))


def analyse(video: str | None, require: list[str], weights: str, vest_share: float,
            scene_cuts: bool, confidence: float, max_seconds: float,
            progress=gr.Progress()):
    if not video:
        raise gr.Error("Upload a video (or click the sample) first.")
    if not require:
        raise gr.Error("Choose at least one item to require.")
    items = [REQUIRE[name] for name in require]
    config = DEFAULTS.model_copy(update={
        "require": items,
        "vest": DEFAULTS.vest.model_copy(update={"min_share": vest_share}),
        "scene_cut": DEFAULTS.scene_cut.model_copy(update={"enabled": scene_cuts}),
        "ppe_model": DEFAULTS.ppe_model.model_copy(update={"weights": weights}),
    })
    progress(0, desc="Loading models")
    pipeline = PPECompliancePipeline(
        config, segmenter=people_model(confidence),
        ppe_segmenter=ppe_model(weights) if "hard_hat" in items else None)
    result = run_upload(pipeline, video, max_seconds=max_seconds, progress=progress)
    summary = result.summary
    share = summary["compliance_pct"]
    headline = (f"**{summary['people_judged']} people judged, "
                f"{summary['violations_logged']} violations; compliance "
                + ("-" if share is None else f"{share} %")
                + " of the decided person-time.** "
                + ("Scene cuts at " + ", ".join(f"{t:.1f} s" for t in summary["scene_cuts_s"])
                   + "." if summary["scene_cuts_s"] else "No scene cut."))
    timeline = pd.read_csv(result.extras["timeline"])
    timeline = timeline[pd.to_numeric(timeline["compliance_pct"], errors="coerce").notna()]
    timeline = timeline.astype({"compliance_pct": float})
    violations = pd.read_csv(result.extras["log"])
    files = [result.summary_path, result.table_path,
             *(path for path in result.extras.values() if path.is_file())]
    return (str(result.video_path), headline, pd.DataFrame(result.table), violations,
            str(result.extras["sheet"]), timeline, [str(path) for path in files])


def build_demo() -> gr.Blocks:
    with gr.Blocks(title="visionforge - PPE compliance") as demo:
        gr.Markdown(
            "# PPE compliance: hard hat and hi-vis vest per worker\n"
            "People are segmented (YOLO-seg) and tracked (ByteTrack, reset at scene cuts). A "
            "few times a second per person, prompt-free YOLOE names what is on the head "
            "(safety helmet, helmet, cap, hair ...) and the torso is measured for "
            "fluorescent yellow/lime or orange. Readings are debounced per person over "
            "1.5 s; a person missing a required item becomes a **violation** with a snapshot. "
            "A demo, not a safety system: it judges what the camera sees, and a vest is "
            "recognised by colour only. Nobody is identified."
        )
        with gr.Row():
            with gr.Column():
                video = gr.Video(value=str(DEFAULTS.source), label="Input video",
                                 sources=["upload"])
                require = gr.CheckboxGroup(list(REQUIRE), value=list(REQUIRE),
                                           label="Every worker must wear")
                with gr.Row():
                    weights = gr.Dropdown(PPE_MODELS, value=DEFAULTS.ppe_model.weights,
                                          label="Head model (nano: 16 MB, small: 40 MB)")
                    confidence = gr.Slider(0.1, 0.9, value=DEFAULTS.model.confidence,
                                           step=0.05, label="Person confidence")
                vest_share = gr.Slider(0.01, 0.3, value=DEFAULTS.vest.min_share, step=0.01,
                                       label="Hi-vis share of the torso that counts as a vest")
                scene_cuts = gr.Checkbox(value=DEFAULTS.scene_cut.enabled,
                                         label="Reset tracking at scene cuts (edited video)")
                max_seconds = gr.Slider(0, 120, value=40, step=5,
                                        label="Process at most (seconds, 0 = whole video)")
                run = gr.Button("Check PPE", variant="primary")
            with gr.Column():
                result_video = gr.Video(label="Annotated result", interactive=False)
                headline = gr.Markdown()
                people = gr.Dataframe(label="People: verdict per item, compliant share",
                                      interactive=False)
                violations = gr.Dataframe(label="Violations", interactive=False)
                sheet = gr.Image(label="Violation snapshots", interactive=False)
                timeline = gr.LinePlot(x="time_s", y="compliance_pct",
                                       label="Compliance over time (%, per second)",
                                       y_lim=[0, 100])
                files = gr.File(label="Result files (JSON, CSV, PNG)", interactive=False)
        gr.Examples(examples=[[str(DEFAULTS.source)]], inputs=[video], label="Sample")
        run.click(analyse,
                  inputs=[video, require, weights, vest_share, scene_cuts, confidence,
                          max_seconds],
                  outputs=[result_video, headline, people, violations, sheet, timeline, files],
                  api_name="analyse")
    return demo


if __name__ == "__main__":
    launch(build_demo())
