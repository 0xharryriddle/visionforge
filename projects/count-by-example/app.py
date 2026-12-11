"""Gradio demo: upload a video, click two corners around one object (or a few) on a frame, and
count everything that looks like it - no class name, no training.

    python projects/count-by-example/app.py
"""

from __future__ import annotations

import copy
from functools import lru_cache
from pathlib import Path

import cv2
import gradio as gr
import numpy as np
from logic import ClickBoxes, boxes_to_pixels, pixels_to_relative
from pipeline import CountByExampleConfig, CountByExamplePipeline, ExamplesConfig

from core.annotate import draw_line
from core.app import launch, preview_frame, result_outputs, run_upload, to_rgb
from core.config import LineConfig, load_config
from core.models import build_segmenter
from core.video import video_info

HERE = Path(__file__).resolve().parent
DEFAULTS = load_config(HERE / "config.yaml", CountByExampleConfig)
DEFAULT_LINE = DEFAULTS.line or LineConfig(start=(0.5, 0.1), end=(0.5, 0.9))
HELP = ("Click two opposite corners around one object to make an example; repeat for a few "
        "more (different poses help). Then press **Count**.")


@lru_cache(maxsize=2)
def get_segmenter(imgsz: int, confidence: float):
    """Build (and keep) the model so repeated runs do not reload the weights."""
    return build_segmenter(DEFAULTS.model.model_copy(update={"imgsz": imgsz,
                                                             "confidence": confidence}))


def is_sample(video: str | None) -> bool:
    """The bundled sample (Gradio serves examples from a cache copy with the same name)."""
    if not video:
        return False
    path, sample = Path(video), Path(DEFAULTS.source)
    return path.name == sample.name and path.stat().st_size == sample.stat().st_size


def make_line(use_line: bool, x1: float, y1: float, x2: float, y2: float) -> LineConfig | None:
    if not use_line:
        return None
    if (x1, y1) == (x2, y2):
        raise gr.Error("The two ends of the counting line must be different points.")
    return DEFAULT_LINE.model_copy(update={"start": (x1, y1), "end": (x2, y2),
                                           "units": "relative"})


def render(frame: np.ndarray | None, clicks: ClickBoxes, line: LineConfig | None = None):
    """The reference frame (RGB) with the example boxes, the pending corner and the line."""
    if frame is None:
        return None
    image = frame.copy()
    thickness = max(2, round(min(image.shape[:2]) / 360))
    for number, (x1, y1, x2, y2) in enumerate(clicks.boxes, start=1):
        corner1, corner2 = (round(x1), round(y1)), (round(x2), round(y2))
        cv2.rectangle(image, corner1, corner2, (0, 0, 0), thickness + 2)
        cv2.rectangle(image, corner1, corner2, (255, 220, 0), thickness)
        cv2.putText(image, str(number), (corner1[0], max(12, corner1[1] - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 220, 0), 2, cv2.LINE_AA)
    if clicks.pending is not None:
        cv2.circle(image, clicks.pending, thickness * 3, (0, 0, 0), -1)
        cv2.circle(image, clicks.pending, thickness * 2, (255, 220, 0), -1)
    if line is not None:
        height, width = image.shape[:2]
        draw_line(image, *line.to_pixels(width, height), color=(255, 220, 0))
    return image


def describe(clicks: ClickBoxes) -> str:
    count = len(clicks.boxes)
    text = f"**{count} example{'s' if count != 1 else ''}**"
    if clicks.pending is not None:
        text += " - first corner set, click the opposite corner"
    return text + ". " + HELP


def load_frame(video: str | None, seconds: float, use_line: bool, x1: float, y1: float,
               x2: float, y2: float):
    """Show the reference frame; on the bundled sample at 0 s, start from its examples."""
    if not video:
        return None, None, ClickBoxes(), describe(ClickBoxes())
    info = video_info(video)
    index = min(round(seconds * info.fps), max(0, (info.total_frames or 1) - 1))
    frame = to_rgb(preview_frame(video, index))
    clicks = ClickBoxes()
    if is_sample(video) and index == DEFAULTS.examples.reference_frame:
        height, width = frame.shape[:2]
        for box in boxes_to_pixels(DEFAULTS.examples.boxes, DEFAULTS.examples.units, width,
                                   height):
            clicks.boxes.append(tuple(float(value) for value in box))
    line = make_line(use_line, x1, y1, x2, y2)
    return render(frame, clicks, line), frame, clicks, describe(clicks)


def add_click(frame: np.ndarray | None, clicks: ClickBoxes, evt: gr.SelectData,
              line: LineConfig | None = None):
    """One click on the reference frame: first or second corner of an example box."""
    clicks = copy.deepcopy(clicks)
    if frame is not None and evt.index is not None:
        x, y = (int(value) for value in evt.index[:2])
        clicks.click(x, y)
    return render(frame, clicks, line), clicks, describe(clicks)


def on_click(frame, clicks, use_line, x1, y1, x2, y2, evt: gr.SelectData):
    return add_click(frame, clicks, evt, make_line(use_line, x1, y1, x2, y2))


def edit(frame, clicks: ClickBoxes, action: str, use_line, x1, y1, x2, y2):
    clicks = copy.deepcopy(clicks)
    clicks.undo() if action == "undo" else clicks.clear()
    return render(frame, clicks, make_line(use_line, x1, y1, x2, y2)), clicks, describe(clicks)


def analyse(video: str | None, frame: np.ndarray | None, clicks: ClickBoxes, label: str,
            confidence: float, imgsz: int, use_line: bool, x1: float, y1: float, x2: float,
            y2: float, max_seconds: float, progress=gr.Progress()):
    if not video or frame is None:
        raise gr.Error("Upload a video (or click the sample) first.")
    if not clicks.boxes:
        raise gr.Error("Draw at least one example: click two opposite corners of an object.")
    height, width = frame.shape[:2]
    try:
        examples = ExamplesConfig(
            boxes=[pixels_to_relative(box, width, height) for box in clicks.boxes],
            units="relative", label=label or "object",
            max_size_ratio=DEFAULTS.examples.max_size_ratio)
    except ValueError as error:
        raise gr.Error(str(error)) from None
    progress(0, desc="Loading model")
    segmenter = get_segmenter(int(imgsz), float(confidence))
    config = DEFAULTS.model_copy(update={
        "source": Path(video), "examples": examples, "line": make_line(use_line, x1, y1, x2, y2),
        "model": segmenter.config})
    reference = np.ascontiguousarray(frame[..., ::-1])  # RGB (Gradio) -> BGR
    pipeline = CountByExamplePipeline(config, segmenter=segmenter, reference=reference)
    result = run_upload(pipeline, video, max_seconds=max_seconds, progress=progress)
    return result_outputs(result)


def build_demo() -> gr.Blocks:
    line = DEFAULT_LINE
    with gr.Blocks(title="visionforge - count by example") as demo:
        gr.Markdown(
            "# Count by example\n"
            "Show the model **one object** (or a few) by drawing a box around it on a frame; "
            "it finds everything that looks like it on every frame, tracks it and counts each "
            "one once - no class name, no training. YOLOE-26 nano with visual prompts. "
            "Different examples give different counts: try two or three."
        )
        frame_state = gr.State(None)
        clicks_state = gr.State(ClickBoxes())
        with gr.Row():
            with gr.Column():
                video = gr.Video(label="Input video", sources=["upload"])
                seconds = gr.Slider(0, 60, value=0, step=0.5,
                                    label="Reference frame (seconds into the video)")
                reference = gr.Image(label="Reference frame - click two corners per example",
                                     interactive=False, type="numpy")
                status = gr.Markdown(describe(ClickBoxes()))
                with gr.Row():
                    undo = gr.Button("Undo last box")
                    clear = gr.Button("Clear examples")
                with gr.Row():
                    label = gr.Textbox(value=DEFAULTS.examples.label, label="Label (only a name)")
                    confidence = gr.Slider(0.02, 0.6, value=DEFAULTS.model.confidence, step=0.01,
                                           label="Confidence threshold")
                    imgsz = gr.Dropdown([640, 1024, 1280], value=DEFAULTS.model.imgsz,
                                        label="Input size")
                use_line = gr.Checkbox(value=DEFAULTS.line is not None,
                                       label="Count crossings of a line (objects that flow past)")
                with gr.Row():
                    x1 = gr.Slider(0, 1, value=line.start[0], step=0.01, label="line start x")
                    y1 = gr.Slider(0, 1, value=line.start[1], step=0.01, label="line start y")
                with gr.Row():
                    x2 = gr.Slider(0, 1, value=line.end[0], step=0.01, label="line end x")
                    y2 = gr.Slider(0, 1, value=line.end[1], step=0.01, label="line end y")
                max_seconds = gr.Slider(0, 120, value=30, step=5,
                                        label="Process at most (seconds, 0 = whole video)")
                run = gr.Button("Count", variant="primary")
            with gr.Column():
                result_video = gr.Video(label="Annotated result", interactive=False)
                counts = gr.Dataframe(label="Counts", interactive=False)
                files = gr.File(label="Result files (JSON, CSVs, examples image)",
                                interactive=False)

        gr.Examples(examples=[[str(DEFAULTS.source)]], inputs=[video], label="Sample video")

        line_inputs = [use_line, x1, y1, x2, y2]
        frame_outputs = [reference, frame_state, clicks_state, status]
        for component in (video, seconds):
            component.change(load_frame, inputs=[video, seconds, *line_inputs],
                             outputs=frame_outputs, show_progress="hidden")
        for component in line_inputs:
            component.change(lambda frame, clicks, *args: render(frame, clicks, make_line(*args)),
                             inputs=[frame_state, clicks_state, *line_inputs], outputs=reference,
                             show_progress="hidden")
        # Every click counts (trigger_mode "multiple": a quick second click is queued, not
        # dropped) and clicks, undo and clear run one at a time in order (one concurrency group),
        # so each one sees the boxes left by the one before.
        edits = {"inputs": [frame_state, clicks_state, *line_inputs],
                 "outputs": [reference, clicks_state, status], "show_progress": "hidden",
                 "trigger_mode": "multiple", "concurrency_id": "examples",
                 "concurrency_limit": 1}
        reference.select(on_click, **edits)
        undo.click(lambda f, c, *a: edit(f, c, "undo", *a), **edits)
        clear.click(lambda f, c, *a: edit(f, c, "clear", *a), **edits)
        run.click(analyse,
                  inputs=[video, frame_state, clicks_state, label, confidence, imgsz, *line_inputs,
                          max_seconds],
                  outputs=[result_video, counts, files])
    return demo


if __name__ == "__main__":
    launch(build_demo())
