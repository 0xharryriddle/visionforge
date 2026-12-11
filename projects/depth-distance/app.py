"""Gradio demo: distance to every vehicle and person from one ordinary camera, with near / mid /
far bands and proximity alerts.

    python projects/depth-distance/app.py

Demo of a small monocular depth model - not for safety decisions. The depth scale belongs to a
camera: the bundled sample uses the reference points of ``config.yaml``; for another video give
a scale (metres per model unit) or leave it at 0 to see raw model units.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import gradio as gr
from pipeline import (
    DepthDistanceConfig,
    DepthDistancePipeline,
    build_depth_model,
    raw_unit_hysteresis,
    same_video,
)

from core.app import launch, result_outputs, run_upload
from core.config import load_config
from core.models import Segmenter, build_segmenter

HERE = Path(__file__).resolve().parent
DEFAULTS = load_config(HERE / "config.yaml", DepthDistanceConfig)
CLASSES = ["person", "bicycle", "car", "motorcycle", "bus", "truck"]
ALERT_COLUMNS = ["tracker_id", "class", "start_s", "end_s", "duration_s", "min_distance",
                 "min_at_s", "open_at_end"]


@lru_cache(maxsize=4)
def get_segmenter(classes: tuple[str, ...], confidence: float) -> Segmenter:
    """Build (and keep) the segmenter so repeated runs do not reload the weights."""
    return build_segmenter(DEFAULTS.model.model_copy(
        update={"classes": list(classes), "confidence": confidence}))


@lru_cache(maxsize=1)
def get_depth_model():
    return build_depth_model(DEFAULTS)


def is_sample(video: str) -> bool:
    """Gradio hands over a copy of the file, so compare name and size, not the path."""
    return same_video(video, DEFAULTS.source)


def analyse(video: str | None, classes: list[str], alert: float, near: float, far: float,
            scale: float, every: int, confidence: float, max_seconds: float,
            progress=gr.Progress()):
    if not video:
        raise gr.Error("Upload a video (or click the sample) first.")
    if not classes:
        raise gr.Error("Pick at least one class.")
    if near is None or far is None or near <= 0 or near > far:
        raise gr.Error("The near boundary must be positive and not beyond the far one.")
    hysteresis = DEFAULTS.bands.hysteresis
    if is_sample(video):
        depth = DEFAULTS.depth.model_copy(update={"every": int(every)})
    else:  # the sample's reference points do not belong to another camera
        depth = DEFAULTS.depth.model_copy(update={"every": int(every), "reference": None,
                                                  "scale": scale if scale else None})
        if not scale:  # raw units: the hysteresis in metres keeps its share of "near"
            hysteresis = raw_unit_hysteresis(DEFAULTS.bands, near)
    config = DEFAULTS.model_copy(update={
        "depth": depth,
        "bands": DEFAULTS.bands.model_copy(update={"near": near, "far": far,
                                                   "hysteresis": hysteresis}),
        "alert": DEFAULTS.alert.model_copy(update={"distance": alert if alert else None}),
    })
    progress(0, desc="Loading models")
    pipeline = DepthDistancePipeline(
        config, segmenter=get_segmenter(tuple(c for c in CLASSES if c in classes), confidence),
        depth_model=get_depth_model())
    result = run_upload(pipeline, video, max_seconds=max_seconds, progress=progress)
    rows = [[row[f"min_distance_{'m' if pipeline.calibrated else 'raw'}"
                  if column == "min_distance" else column] for column in ALERT_COLUMNS]
            for row in result.summary["alert_events"]]
    alerts = {"headers": ALERT_COLUMNS, "data": rows}
    depth_info = result.summary["depth"]
    if depth_info["scale_m_per_unit"] is None:
        note = "**No scale:** distances are raw model units, not metres. "
    else:
        note = (f"Scale: **{depth_info['scale_m_per_unit']} m per model unit** "
                f"({depth_info['scale_source']}). ")
    note += f"{len(result.summary['alert_events'])} alert event(s)."
    return (*result_outputs(result), alerts, note)


def build_demo() -> gr.Blocks:
    with gr.Blocks(title="visionforge - depth distance") as demo:
        gr.Markdown(
            "# Depth distance\n"
            "Instance segmentation (YOLO-seg) + ByteTrack + a **monocular depth model** "
            "(YOLO26n-depth): the depth inside each object's mask gives its distance from the "
            "camera, the nearest object and an alert when something comes closer than a "
            "threshold - from one ordinary camera, no stereo, no lidar.\n\n"
            "**Demo only, not for safety decisions.** The model's raw output is not metres on "
            "an arbitrary camera (on the sample it is 5-6 times too small), so it is scaled: "
            "on the sample by reference points on the road, on your video by the scale you "
            "enter (0 = raw model units, thresholds then in the same units). Even after "
            "scaling, vehicle distances on the sample read 5-10 % (beyond 70 m) to 23-36 % "
            "(nearest, 35-55 m) too long."
        )
        with gr.Row():
            with gr.Column():
                video = gr.Video(value=str(DEFAULTS.source), label="Input video",
                                 sources=["upload"])
                classes = gr.CheckboxGroup(CLASSES, value=list(DEFAULTS.model.classes),
                                           label="Classes")
                with gr.Row():
                    alert = gr.Number(DEFAULTS.alert.distance, label="Alert closer than "
                                      "(0 = off)", minimum=0)
                    near = gr.Number(DEFAULTS.bands.near, label="Near band below", minimum=0)
                    far = gr.Number(DEFAULTS.bands.far, label="Far band from", minimum=0)
                with gr.Row():
                    scale = gr.Number(0, label="Scale for your video (m per model unit, "
                                      "0 = raw units; the sample uses its own)", minimum=0)
                    every = gr.Slider(1, 10, value=DEFAULTS.depth.every, step=1,
                                      label="Depth on every N-th frame")
                with gr.Row():
                    confidence = gr.Slider(0.05, 0.9, value=DEFAULTS.model.confidence,
                                           step=0.05, label="Confidence threshold")
                    max_seconds = gr.Slider(0, 120, value=30, step=5,
                                            label="Process at most (seconds, 0 = whole video)")
                run = gr.Button("Measure distances", variant="primary")
            with gr.Column():
                result_video = gr.Video(label="Annotated result", interactive=False)
                note = gr.Markdown()
                table = gr.Dataframe(label="Every object: closest approach, mean distance, "
                                           "time in the near band", interactive=False)
                alerts = gr.Dataframe(label="Alert events", interactive=False)
                files = gr.File(label="Result files (JSON, CSV)", interactive=False)

        gr.Examples(examples=[[str(DEFAULTS.source)]], inputs=[video], label="Sample video")
        run.click(analyse,
                  inputs=[video, classes, alert, near, far, scale, every, confidence,
                          max_seconds],
                  outputs=[result_video, table, files, alerts, note], api_name="analyse")
    return demo


if __name__ == "__main__":
    launch(build_demo())
