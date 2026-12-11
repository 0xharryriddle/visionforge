"""Gradio demo: is the camera fine? Blurred, blocked, moved, too dark / washed out, frozen, cut.

    python projects/camera-health/app.py

Pick one of the repository's sample clips (or upload a video), optionally add simulated faults
with the sliders, and get the annotated video, the events, how each simulated fault was
detected, the chart of the measures and the files.
"""

from __future__ import annotations

import filecmp
from pathlib import Path

import gradio as gr
import pandas as pd
from logic import FAULT_KINDS
from pipeline import FAULT_COLUMNS, CameraHealthConfig, CameraHealthPipeline, FaultConfig

from core.app import launch, run_upload
from core.config import load_config
from core.paths import ASSETS_DIR

HERE = Path(__file__).resolve().parent
DEFAULTS = load_config(HERE / "config.yaml", CameraHealthConfig)

# Other projects' sample clips (reused, not copied): fixed cameras first, then clips with real
# camera motion or cuts (see README.md, "Measured on the sample videos").
SAMPLES = ["vehicle-counting", "footfall-heatmap", "zone-dwell-time", "parking-occupancy",
           "text-reading", "wildlife-monitor", "turning-counts", "fall-detection",
           "scene-parsing"]
SAMPLE_PATHS = [str(ASSETS_DIR / name / "sample.mp4") for name in SAMPLES
                if (ASSETS_DIR / name / "sample.mp4").is_file()]

FAULT_MODES = ["the sample's scripted faults (config.yaml; bundled sample only)",
               "my faults (below)", "none: analyse the video as it is"]
"""The scripted faults are timed for the bundled sample: on any other video the first mode
analyses the video as it is."""
STRENGTH_RANGE = {"blur": (1.0, 6.0), "cover": (0.1, 0.6), "shift": (6.0, 60.0),
                  "dark": (0.7, 0.15), "bright": (1.4, 3.5), "freeze": (1.0, 1.0)}
"""Slider 0-1 -> the fault's own strength, from mild to strong (see ``logic.Fault``)."""
EVENT_COLUMNS = ["label", "start_s", "raised_s", "end_s", "duration_s", "worst", "unit", "note",
                 "simulated_fault"]


def strength_for(kind: str, level: float) -> float:
    low, high = STRENGTH_RANGE[kind]
    return round(low + (high - low) * min(max(level, 0.0), 1.0), 3)


def my_faults(*values) -> list[dict]:
    """Rows of (kind, start, duration, level) from the sliders; kind "-" is no fault."""
    faults = []
    for kind, start, duration, level in zip(*[iter(values)] * 4, strict=True):
        if kind not in FAULT_KINDS or duration <= 0:
            continue
        entry = {"kind": kind, "start": float(start), "end": float(start + duration),
                 "strength": strength_for(kind, level)}
        if kind == "blur":
            entry["ramp"] = 0.5
        faults.append(FaultConfig.model_validate(entry).model_dump())
    return faults


def is_bundled_sample(video: str | None) -> bool:
    """Whether ``video`` is the config's sample (Gradio serves it from a copy: compare bytes)."""
    if not video or not Path(video).is_file():
        return False
    return filecmp.cmp(video, DEFAULTS.source, shallow=False)


def faults_for(mode: str, video: str | None, fault_values) -> list[dict]:
    """The simulated faults of a run: the config's scripted ones only on the bundled sample."""
    if mode == FAULT_MODES[1]:
        return my_faults(*fault_values)
    if mode == FAULT_MODES[0] and is_bundled_sample(video):
        return [fault.model_dump() for fault in DEFAULTS.faults]
    return []


def mode_for(video: str | None, mode: str) -> str:
    """On a new input, the scripted mode falls back to none unless it is the bundled sample."""
    if mode == FAULT_MODES[0] and not is_bundled_sample(video):
        return FAULT_MODES[2]
    return mode


def frame_table(rows: list[dict], columns) -> pd.DataFrame:
    return pd.DataFrame([[row.get(c) for c in columns] for row in rows], columns=list(columns))


def analyse(video: str | None, mode: str, max_seconds: float, *fault_values,
            progress=gr.Progress()):
    if not video:
        raise gr.Error("Upload a video or click one of the samples first.")
    data = DEFAULTS.model_dump(mode="json")
    data["faults"] = faults_for(mode, video, fault_values)
    if mode == FAULT_MODES[1] and not data["faults"]:
        raise gr.Error("No fault set: choose a kind and a duration above 0, or pick "
                       "another mode.")
    config = CameraHealthConfig.model_validate(data)
    pipeline = CameraHealthPipeline(config)
    result = run_upload(pipeline, video, max_seconds=max_seconds, progress=progress)
    comparison = result.summary["simulated_faults"]["comparison"]
    cost = result.summary["analysis_ms_per_frame"]
    note = (f"{len(result.table)} event(s) in {result.summary['duration_s']:.1f} s of video. "
            f"Analysis cost {cost['mean']:.1f} ms per frame (no model, CPU). "
            + ("Faults were SIMULATED: injected into the frames before the detector saw them."
               if config.faults else "No simulated faults: the video was analysed as it is."))
    files = [result.summary_path, result.table_path, *result.extras.values()]
    return (str(result.video_path), note, frame_table(result.table, EVENT_COLUMNS),
            frame_table(comparison, [c for c in FAULT_COLUMNS if c != "worst"]),
            str(result.extras["chart"]), [str(path) for path in files])


def build_demo() -> gr.Blocks:
    with gr.Blocks(title="visionforge - camera health") as demo:
        gr.Markdown(
            "# Camera health: is the picture still usable?\n"
            "No neural network: classical image measures per frame (sharpness and contrast on "
            "a grid of cells, brightness, registration of the view on a reference, frame "
            "repeats) against a baseline learned in the first 2 seconds, turned into events "
            "with hold times and hysteresis. It reports **blurred**, **blocked**, **moved**, "
            "**too dark**, **washed out**, **frozen** and **scene cut**.\n\n"
            "To show it working, faults can be **simulated**: the frames are degraded on "
            "purpose before the detector sees them, and the result says how each was found. "
            "Analyse your own video with *none*."
        )
        with gr.Row():
            with gr.Column():
                video = gr.Video(value=str(DEFAULTS.source), label="Input video",
                                 sources=["upload"])
                gr.Examples(examples=[[path] for path in SAMPLE_PATHS], inputs=[video],
                            label="Sample clips of other projects (fixed cameras first)")
                mode = gr.Radio(FAULT_MODES, value=FAULT_MODES[0], label="Simulated faults")
                slider_inputs = []
                with gr.Accordion("My faults (used with 'my faults')", open=False):
                    gr.Markdown(
                        "Strength 0-1, mild to strong: blur sigma 1-6 px, cover 10-60 % of the "
                        "frame, shift 6-60 px, darken x0.7-x0.15, brighten x1.4-x3.5. Leave "
                        "the first 2 s free: the baseline is learned then.")
                    presets = [("blur", 3.0, 3.0, 0.5), ("cover", 8.0, 3.0, 0.4),
                               ("-", 13.0, 3.0, 0.5)]
                    for number, (kind, start, duration, level) in enumerate(presets, start=1):
                        with gr.Row():
                            slider_inputs += [
                                gr.Dropdown(["-", *FAULT_KINDS], value=kind,
                                            label=f"Fault {number}"),
                                gr.Slider(0, 60, value=start, step=0.5, label="from (s)"),
                                gr.Slider(0, 20, value=duration, step=0.5,
                                          label="lasting (s)"),
                                gr.Slider(0, 1, value=level, step=0.05, label="strength"),
                            ]
                max_seconds = gr.Slider(0, 60, value=30, step=5,
                                        label="Process at most (seconds, 0 = whole video)")
                run = gr.Button("Check the camera", variant="primary")
            with gr.Column():
                result_video = gr.Video(label="Annotated result", interactive=False)
                note = gr.Markdown()
                events = gr.Dataframe(label="Events", interactive=False)
                comparison = gr.Dataframe(label="Simulated faults against what was detected",
                                          interactive=False)
                chart = gr.Image(label="Measures over time", interactive=False)
                files = gr.File(label="Result files (JSON, CSV, PNG)", interactive=False)
        video.change(mode_for, inputs=[video, mode], outputs=[mode])
        run.click(analyse, inputs=[video, mode, max_seconds, *slider_inputs],
                  outputs=[result_video, note, events, comparison, chart, files],
                  api_name="analyse")
    return demo


if __name__ == "__main__":
    launch(build_demo())
