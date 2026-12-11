"""Gradio demo: repair broken tracks by appearance, and see what it changes.

    python projects/reid-linking/app.py

Pick one of the repository's sample clips (its detector, tracker and zones come with it) or
upload a video, set the similarity threshold and the longest break, and get the video drawn
with the linked identities, the links made, the before / after table and the files.
"""

from __future__ import annotations

import tempfile
from functools import lru_cache
from pathlib import Path

import gradio as gr
import pandas as pd
from pipeline import ReidLinkingConfig, ReidLinkingPipeline
from reid_model import ReidEncoder

from core.app import launch
from core.config import ModelConfig, load_config
from core.models import Segmenter, build_segmenter
from core.runner import run_pipeline
from core.video import video_info

HERE = Path(__file__).resolve().parent
CONFIG = HERE / "config.yaml"
DEFAULTS = load_config(CONFIG, ReidLinkingConfig)
CLIPS = {name: load_config(CONFIG, ReidLinkingConfig, {"clip": name})
         for name in DEFAULTS.clips}


@lru_cache(maxsize=2)
def _segmenter(model_json: str) -> Segmenter:
    """Build (and keep) a model so repeated runs do not reload the weights."""
    return build_segmenter(ModelConfig.model_validate_json(model_json))


@lru_cache(maxsize=1)
def _encoder(reid_json: str, detector_device: str) -> ReidEncoder:
    config = DEFAULTS.reid.model_validate_json(reid_json)
    return ReidEncoder.from_config(config, detector_device)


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


def analyse(video: str | None, clip_name: str, threshold: float, max_gap: float,
            linker: str, max_seconds: float, progress=gr.Progress()):
    if not video:
        raise gr.Error("Upload a video (or pick a sample clip) first.")
    found = sample_clip(video)
    if found is not None:   # a sample: its own detector, tracker and zones
        config = CLIPS[found]
    else:                   # another video: the chosen clip's detector and tracker, no zones
        config = CLIPS[clip_name].model_copy(update={"zones": [], "from_project": None,
                                                     "clip": None})
    config = config.model_copy(update={
        "source": Path(video),
        "link": config.link.model_copy(update={"threshold": float(threshold),
                                               "max_gap_seconds": float(max_gap),
                                               "linker": linker})})
    info = video_info(video)
    max_frames = max(1, round(max_seconds * info.fps)) if max_seconds else None
    progress(0, desc="Loading models")
    segmenter = _segmenter(config.model.model_dump_json())
    encoder = _encoder(config.reid.model_dump_json(), segmenter.device)
    pipeline = ReidLinkingPipeline(config, segmenter=segmenter, encoder=encoder)

    def report(desc: str):
        def update(done: int, total: int | None) -> None:
            if done % 5 == 0 or done == total:
                progress((done, total), desc=desc)
        return update

    pipeline.analyse(video, max_frames, progress=report("Pass 1: detect, track, embed"))
    output_dir = Path(tempfile.mkdtemp(prefix="visionforge-"))
    result = run_pipeline(pipeline, video, output_dir, max_frames=max_frames,
                          stem=found or Path(video).stem,
                          progress=report("Pass 2: draw the linked identities"))
    links = pd.DataFrame(pipeline.link_rows(), columns=[
        "linker", "old_id", "new_id", "person", "frame", "time_s", "gap_s", "distance",
        "similarity"])
    files = [result.summary_path, result.table_path, *result.extras.values()]
    summary = result.summary
    people = summary["people"]
    note = (f"**{summary['tracker_ids']} tracker ids** -> people: none {people['none']}, "
            f"motion only {people['motion']}, appearance + motion {people['appearance']}. "
            f"{summary['reid']['crops_embedded']} crops embedded "
            f"({summary['reid']['ms_per_crop']} ms each). "
            + ("Not one of the samples: nobody has checked these links by eye."
               if found is None else
               f"Sample from **{found}**; see the README for the links checked by eye."))
    return (str(result.video_path), links, pd.DataFrame(result.table),
            [str(path) for path in files], note)


def build_demo() -> gr.Blocks:
    first = DEFAULTS.clip or next(iter(CLIPS))
    link = DEFAULTS.link
    with gr.Blocks(title="visionforge - re-identification linking") as demo:
        gr.Markdown(
            "# Re-identification linking\n"
            "A tracker gives a person a new id when it loses them for a moment. This demo "
            "links a track that ended to the track that continues it when the time gap, the "
            "position and the **appearance** (a person re-identification network) agree - "
            "within one clip, to repair tracks. It does not recognise anybody: no names, "
            "only *#12 again*. Motion-only linking is measured next to it."
        )
        with gr.Row():
            with gr.Column():
                clip = gr.Dropdown(list(CLIPS), value=first, label="Sample clip")
                video = gr.Video(value=str(CLIPS[first].source), label="Input video",
                                 sources=["upload"])
                threshold = gr.Slider(0.3, 0.95, value=link.threshold, step=0.01,
                                      label="Appearance similarity needed for a link")
                max_gap = gr.Slider(0.2, 5.0, value=link.max_gap_seconds, step=0.1,
                                    label="Longest break to bridge (seconds)")
                linker = gr.Radio(["appearance", "motion", "none"], value=link.linker,
                                  label="Linker drawn in the video")
                max_seconds = gr.Slider(0, 60, value=0, step=5,
                                        label="Process at most (seconds, 0 = whole video)")
                run = gr.Button("Link tracks", variant="primary")
            with gr.Column():
                result_video = gr.Video(label="One colour per person; a line and a flash at "
                                              "each link", interactive=False)
                note = gr.Markdown()
                links = gr.Dataframe(label="Links made (motion only and appearance + motion)",
                                     interactive=False)
                table = gr.Dataframe(label="Before / after: people and dwell per linker",
                                     interactive=False)
                files = gr.File(label="Result files (JSON, CSV, chart, contact sheet)",
                                interactive=False)

        clip.change(pick_clip, inputs=clip, outputs=video, api_visibility="private")
        run.click(analyse, inputs=[video, clip, threshold, max_gap, linker, max_seconds],
                  outputs=[result_video, links, table, files, note], api_name="link")
    return demo


if __name__ == "__main__":
    launch(build_demo())
