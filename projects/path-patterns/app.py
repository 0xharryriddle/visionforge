"""Gradio demo: learn the routes in a video from its trajectories (nothing to draw), get the
annotated video, the routes picture, a row per route, a row per trajectory and the routes file.

    python projects/path-patterns/app.py

Starts on the bundled T-junction clip; upload another fixed-camera traffic video to learn its
routes. The video is read twice (model once, drawing once), so it takes about 1.5 times as
long as a single-pass project.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import gradio as gr
from pipeline import TRAJECTORY_COLUMNS, PathPatternsConfig, PathPatternsPipeline

from core.app import launch, run_upload
from core.config import load_config
from core.models import Segmenter, build_segmenter
from core.video import video_info

HERE = Path(__file__).resolve().parent
DEFAULTS = load_config(HERE / "config.yaml", PathPatternsConfig)
MOTORWAY = (HERE / "../../assets/vehicle-counting/sample.mp4").resolve()
ROUTE_COLUMNS = ["route", "objects", "share_pct", "speed_px_s", "spread_px", "length_px",
                 "from_xy", "to_xy"]
SHOWN_TRAJECTORY_COLUMNS = [c for c in TRAJECTORY_COLUMNS
                            if c not in ("length_px", "routes_that_fit", "longest_stop_s")]


@lru_cache(maxsize=1)
def get_segmenter() -> Segmenter:
    """Build (and keep) the model so repeated runs do not reload the weights."""
    return build_segmenter(DEFAULTS.model)


def frame_table(rows: list[dict], columns: list[str] | tuple[str, ...]) -> dict:
    """Rows of dicts as the ``{"headers", "data"}`` value ``gr.Dataframe`` accepts."""
    return {"headers": list(columns), "data": [[row[c] for c in columns] for row in rows]}


def analyse(video: str | None, threshold: float, min_objects: int, unusual: float,
            max_seconds: float, progress=gr.Progress()):
    if not video:
        raise gr.Error("Upload a video (or click the sample) first.")
    routes = DEFAULTS.routes.model_copy(update={"threshold": threshold,
                                               "min_objects": int(min_objects),
                                               "unusual": unusual})
    config = DEFAULTS.model_copy(update={"routes": routes})
    progress(0, desc="Loading model")
    pipeline = PathPatternsPipeline(config, segmenter=get_segmenter())
    info = video_info(video)
    max_frames = max(1, round(max_seconds * info.fps)) if max_seconds else None

    def detecting(done: int, total: int | None) -> None:
        if done % 5 == 0 or done == total:
            progress((done, total), desc="Pass 1 of 2: detecting and tracking")

    pipeline.detect(video, max_frames, progress=detecting)
    progress(0, desc="Pass 2 of 2: drawing the routes")
    result = run_upload(pipeline, video, max_seconds=max_seconds, progress=progress)
    files = [result.summary_path, result.table_path, *result.extras.values()]
    summary = result.summary
    unusual_count = summary["unusual"]["total"]
    note = (f"**{len(summary['routes'])} routes** from {summary['usable_trajectories']} "
            f"trajectories ({summary['linked_fragments']} broken tracks re-joined); "
            f"**{unusual_count} unusual** ({summary['unusual']['off_route']} off route, "
            f"{summary['unusual']['wrong_way']} wrong way, {summary['unusual']['stopped']} "
            "stopped). Unusual means unlike the routes seen in this video, nothing more.")
    return (str(result.video_path), str(result.extras["routes_png"]),
            frame_table(result.table, ROUTE_COLUMNS),
            frame_table(pipeline.trajectory_rows(), SHOWN_TRAJECTORY_COLUMNS),
            [str(path) for path in files], note)


def build_demo() -> gr.Blocks:
    with gr.Blocks(title="visionforge - path patterns") as demo:
        gr.Markdown(
            "# Path patterns\n"
            "Instance segmentation (YOLO-seg) + ByteTrack; every vehicle's ground point becomes a "
            "trajectory. Trajectories that run alike, in the same direction, are grouped into "
            "**routes** - nothing is drawn by hand. Trajectories unlike every route are flagged: "
            "**off route**, **wrong way** (a route driven backwards) or **stopped** where that "
            "route's traffic does not stop. *Unusual* only means unlike the routes in this video: "
            "a movement seen once is unusual even if it is perfectly ordinary."
        )
        with gr.Row():
            with gr.Column():
                video = gr.Video(value=str(DEFAULTS.source), label="Input video (fixed camera)",
                                 sources=["upload"])
                threshold = gr.Slider(
                    0.01, 0.1, value=DEFAULTS.routes.threshold, step=0.005,
                    label="Route similarity: tracks closer than this share a route (fraction "
                          "of the frame diagonal)")
                min_objects = gr.Slider(1, 10, value=DEFAULTS.routes.min_objects, step=1,
                                        label="Minimum objects for a route")
                unusual = gr.Slider(1.0, 8.0, value=DEFAULTS.routes.unusual, step=0.5,
                                    label="Unusual beyond this many route spreads")
                max_seconds = gr.Slider(0, 120, value=40, step=5,
                                        label="Process at most (seconds, 0 = whole video)")
                run = gr.Button("Learn routes", variant="primary")
                note = gr.Markdown()
            with gr.Column():
                result_video = gr.Video(label="Annotated result", interactive=False)
                picture = gr.Image(label="Routes (grey: every track, dashed red: unusual)",
                                   interactive=False)
                table = gr.Dataframe(label="Routes (speed in pixels per second, uncalibrated)",
                                     interactive=False)
                trajectories = gr.Dataframe(label="Trajectories (times in seconds)",
                                            interactive=False, headers=SHOWN_TRAJECTORY_COLUMNS)
                files = gr.File(label="Files (JSON summary, CSVs, routes picture, routes.json "
                                      "for run.py --routes)", interactive=False)

        examples = [[str(DEFAULTS.source)]]
        if MOTORWAY.exists():
            examples.append([str(MOTORWAY)])
        gr.Examples(examples=examples, inputs=[video],
                    label="Sample videos (T-junction; motorway from vehicle-counting)")
        run.click(analyse, inputs=[video, threshold, min_objects, unusual, max_seconds],
                  outputs=[result_video, picture, table, trajectories, files, note],
                  api_name="analyse")
    return demo


if __name__ == "__main__":
    launch(build_demo())
