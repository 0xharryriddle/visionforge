"""Gradio demo: the same detections fed to six trackers, side by side.

    python projects/tracker-comparison/app.py

Pick one of the repository's sample clips (its line or gates and its count by eye come with
it) or upload a video, choose the trackers, and compare the counts, the ids and the time per
frame.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import gradio as gr
from pipeline import TrackerComparisonConfig, TrackerComparisonPipeline
from zoo import KINDS, LABELS

from core.app import launch, result_outputs, run_upload
from core.config import ModelConfig, load_config
from core.models import Segmenter, build_segmenter
from core.video import video_info

HERE = Path(__file__).resolve().parent
CONFIG = HERE / "config.yaml"
DEFAULTS = load_config(CONFIG, TrackerComparisonConfig)
CLIPS = {name: load_config(CONFIG, TrackerComparisonConfig, {"clip": name})
         for name in DEFAULTS.clips}
TRACKER_CHOICES = [(LABELS[kind], kind) for kind in KINDS]


@lru_cache(maxsize=2)
def _segmenter(model_json: str) -> Segmenter:
    """Build (and keep) a model so repeated runs do not reload the weights."""
    return build_segmenter(ModelConfig.model_validate_json(model_json))


def sample_clip(video: str) -> str | None:
    """The clip whose sample ``video`` is (Gradio passes a copy: compare name and size)."""
    path = Path(video)
    for name, clip in CLIPS.items():
        sample = Path(clip.source)
        if path.name == sample.name and path.stat().st_size == sample.stat().st_size:
            return name
    return None


def pick_clip(name: str) -> str:
    return str(CLIPS[name].source)


def analyse(video: str | None, clip_name: str, trackers: list[str], settings: list[str],
            grid: str, use_line: bool, x1: float, y1: float, x2: float, y2: float,
            max_seconds: float, progress=gr.Progress()):
    if not video:
        raise gr.Error("Upload a video (or pick a sample clip) first.")
    if not trackers:
        raise gr.Error("Pick at least one tracker.")
    if not settings:
        raise gr.Error("Pick at least one settings (matched / library defaults).")
    if grid not in settings:
        grid = settings[0]
    found = sample_clip(video)
    if found is not None:  # a sample: its own model, tracker, line or gates and truth
        config = CLIPS[found]
    else:  # another video: the chosen clip's model and tracker, the line given here
        base = CLIPS[clip_name]
        count = {"line": {"start": (x1, y1), "end": (x2, y2)}} if use_line else {}
        config = base.model_copy(update={
            "source": Path(video), "truth": None, "clip": None, "max_box_area": None,
            "count": type(base.count).model_validate(count),
            "measures": type(base.measures)()})
    info = video_info(video)
    # Unknown length (some containers do not store it): assume the run is cut short.
    truncated = bool(max_seconds) and (info.total_frames is None
                                       or max_seconds * info.fps < info.total_frames)
    update = {"trackers": list(trackers), "settings": list(settings), "grid": grid}
    if truncated:  # the count by eye is for the whole clip
        update["truth"] = None
    config = config.model_copy(update=update)
    progress(0, desc="Loading model")
    segmenter = _segmenter(config.model.model_dump_json())
    pipeline = TrackerComparisonPipeline(config, segmenter=segmenter)
    result = run_upload(pipeline, video, max_seconds=max_seconds, progress=progress)
    if found and config.truth:
        note = (f"**{found}**: count by eye {config.truth.count[0]}-{config.truth.count[1]} "
                f"({config.truth.source})")
    elif found:
        note = (f"**{found}**: only the first {max_seconds:g} s were processed, so the count "
                "by eye (whole clip) is not compared. Set the slider to 0 for the whole clip.")
    else:
        note = "Not one of the samples: no count by eye to compare with."
    return (*result_outputs(result), note)


def build_demo() -> gr.Blocks:
    first = DEFAULTS.clip or next(iter(CLIPS))
    with gr.Blocks(title="visionforge - tracker comparison") as demo:
        gr.Markdown(
            "# Tracker comparison\n"
            "Does the choice of tracker change the count? The detector (YOLO-seg) runs once "
            "per frame and the **same detections** go to every tracker of Roboflow's "
            "`trackers` package: SORT, ByteTrack, OC-SORT, BoT-SORT, C-BIoU, McByte. "
            "*Matched* uses the source project's ByteTrack settings wherever a parameter "
            "means the same thing; *library defaults* uses each tracker's own defaults. "
            "The sample clips bring their line (or gates) and their count by eye."
        )
        with gr.Row():
            with gr.Column():
                clip = gr.Dropdown(list(CLIPS), value=first, label="Sample clip")
                video = gr.Video(value=str(CLIPS[first].source), label="Input video",
                                 sources=["upload"])
                trackers = gr.CheckboxGroup(TRACKER_CHOICES, value=list(KINDS),
                                            label="Trackers")
                with gr.Row():
                    settings = gr.CheckboxGroup(["matched", "defaults"],
                                                value=["matched", "defaults"],
                                                label="Settings to measure")
                    grid = gr.Radio(["matched", "defaults"], value="matched",
                                    label="Settings shown in the video")
                with gr.Accordion("Your own video: counting line", open=False):
                    use_line = gr.Checkbox(True, label="Count crossings of this line "
                                           "(otherwise: distinct ids)")
                    with gr.Row():
                        x1 = gr.Slider(0, 1, 0.5, step=0.01, label="start x")
                        y1 = gr.Slider(0, 1, 0.1, step=0.01, label="start y")
                        x2 = gr.Slider(0, 1, 0.5, step=0.01, label="end x")
                        y2 = gr.Slider(0, 1, 0.9, step=0.01, label="end y")
                max_seconds = gr.Slider(0, 60, value=15, step=5,
                                        label="Process at most (seconds, 0 = whole video)")
                run = gr.Button("Compare trackers", variant="primary")
            with gr.Column():
                result_video = gr.Video(label="Side by side (one tile per tracker)",
                                        interactive=False)
                note = gr.Markdown()
                table = gr.Dataframe(label="One row per tracker and settings",
                                     interactive=False)
                files = gr.File(label="Result files (JSON, CSV)", interactive=False)

        clip.change(pick_clip, inputs=clip, outputs=video, api_visibility="private")
        run.click(analyse,
                  inputs=[video, clip, trackers, settings, grid, use_line, x1, y1, x2, y2,
                          max_seconds],
                  outputs=[result_video, table, files, note], api_name="compare")
    return demo


if __name__ == "__main__":
    launch(build_demo())
