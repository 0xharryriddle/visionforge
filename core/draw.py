"""Draw a project's lines, zones and boxes on a frame of your own video.

    python -m core.draw                          # pick the project in the page
    python -m core.draw --project parking-occupancy

The lines and zones in each ``config.yaml`` were drawn for that project's sample video. This
app shows them on a frame, lets you click new points, and gives back the change three ways: a
YAML block to paste into the config, a ``--set`` flag for the command line, and the whole
config as a file for ``run.py --config``. It runs no model. The logic is in
:mod:`core.geometry`.
"""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path
from typing import Any

import cv2
import gradio as gr
import numpy as np
import yaml

from core import geometry
from core.annotate import BLACK, YELLOW, draw_line, draw_polygon, draw_tag, text_scale
from core.app import launch, to_rgb
from core.geometry import Shape
from core.projects import PROJECTS_DIR, list_projects
from core.video import read_frame, video_info

ORANGE = (0, 140, 255)
GREY = (200, 200, 200)

#: Entries of the shape menu that are not in the config: draw freely, get a generic block.
FREE = {"(a new line)": "line", "(a new zone)": "polygon", "(a new box)": "box"}

INTRO = (
    "# Draw lines and zones\n"
    "The lines and zones in each project's `config.yaml` were drawn for its sample video. "
    "To use a project on **your** camera: pick the project, upload a video from that camera, "
    "choose the shape and click its points on the frame. You get the change as a YAML block, "
    "as a `--set` flag and as a whole config file. No model runs here."
)
Clicks = list[tuple[int, int]]


def config_path(project: str) -> Path:
    return PROJECTS_DIR / project / "config.yaml"


def load_config_data(project: str) -> dict[str, Any]:
    """The project's ``config.yaml`` as plain data (not validated: any project works)."""
    with config_path(project).open(encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{config_path(project)}: the top level must be a mapping")
    return data


def sample_video(project: str, data: dict[str, Any]) -> str | None:
    """The project's sample video, when its ``source`` is a file that exists."""
    source = data.get("source")
    if not isinstance(source, str) or "://" in source:
        return None
    path = (config_path(project).parent / source).resolve()
    return str(path) if path.is_file() else None


def shape_choices(data: dict[str, Any] | None) -> list[str]:
    found = [shape.label for shape in geometry.find_shapes(data)] if data else []
    return [*found, *FREE]


def selected_shape(data: dict[str, Any] | None, label: str | None) -> Shape | None:
    """The shape of the config the menu entry ``label`` stands for (``None`` for a free one)."""
    if not data or not label or label in FREE:
        return None
    return next((s for s in geometry.find_shapes(data) if s.label == label), None)


def kind_of(data: dict[str, Any] | None, label: str | None) -> str | None:
    shape = selected_shape(data, label)
    return shape.kind if shape else FREE.get(label or "")


def _dot(frame: np.ndarray, point: tuple[int, int], number: int, color) -> None:
    radius = max(4, round(min(frame.shape[:2]) / 140))
    cv2.circle(frame, point, radius + 2, BLACK, -1, cv2.LINE_AA)
    cv2.circle(frame, point, radius, color, -1, cv2.LINE_AA)
    scale = text_scale(frame) * 0.9
    origin = (point[0] + radius + 3, point[1] - radius - 3)
    cv2.putText(frame, str(number), origin, cv2.FONT_HERSHEY_SIMPLEX, scale, BLACK,
                max(2, round(scale * 4)), cv2.LINE_AA)
    cv2.putText(frame, str(number), origin, cv2.FONT_HERSHEY_SIMPLEX, scale, color,
                max(1, round(scale * 2)), cv2.LINE_AA)


def _outline(frame: np.ndarray, kind: str, pixels: np.ndarray, color, *, label: str | None,
             numbered: bool) -> None:
    points = [(int(x), int(y)) for x, y in pixels]
    if kind == "line" and len(points) == 2:
        draw_line(frame, points[0], points[1], color=color, show_direction=numbered)
    elif kind == "box" and len(points) == 2:
        thickness = max(2, round(min(frame.shape[:2]) / 360))
        cv2.rectangle(frame, points[0], points[1], BLACK, thickness + 2, cv2.LINE_AA)
        cv2.rectangle(frame, points[0], points[1], color, thickness, cv2.LINE_AA)
    elif len(points) >= 3:
        draw_polygon(frame, pixels, color=color, fill_opacity=0.12 if numbered else 0.0)
    elif len(points) == 2:
        cv2.line(frame, points[0], points[1], color, 2, cv2.LINE_AA)
    if label and points:
        centre = np.mean(points, axis=0)
        draw_tag(frame, label, (round(centre[0]), round(centre[1])), color=color,
                 scale=text_scale(frame) * 0.8)
    if numbered:
        for number, point in enumerate(points, start=1):
            _dot(frame, point, number, color)


def render(frame: np.ndarray | None, data: dict[str, Any] | None, label: str | None,
           clicks: Clicks) -> np.ndarray | None:
    """The frame (BGR) with every shape of the config, the selected one and the clicks, as RGB.

    Grey: the other shapes. Yellow, numbered: the selected shape as the config has it now.
    Orange, numbered: the points clicked so far.
    """
    if frame is None:
        return None
    canvas = frame.copy()
    height, width = canvas.shape[:2]
    chosen = selected_shape(data, label)
    for shape in geometry.find_shapes(data) if data else []:
        if chosen is not None and shape.path == chosen.path:
            continue
        pixels = geometry.to_pixels(shape.points, shape.units, width, height)
        _outline(canvas, shape.kind, pixels, GREY, label=None, numbered=False)
    if chosen is not None:
        pixels = geometry.to_pixels(chosen.points, chosen.units, width, height)
        _outline(canvas, chosen.kind, pixels, YELLOW, label=chosen.name, numbered=True)
    if clicks:
        kind = kind_of(data, label) or "polygon"
        _outline(canvas, kind, np.asarray(clicks, dtype=np.int32), ORANGE, label=None,
                 numbered=True)
    return to_rgb(canvas)


def describe(data: dict[str, Any] | None, label: str | None, clicks: Clicks) -> str:
    """One line telling the user what to click next."""
    if not label:
        return "Pick a project and a shape."
    chosen = selected_shape(data, label)
    kind = kind_of(data, label)
    if chosen is not None:
        low, high = geometry.points_needed(chosen)
    else:
        low, high = (3, None) if kind == "polygon" else (2, 2)
    wanted = f"{low}" if low == high else f"{low} or more"
    what = {"line": "the start and the end of the line (the arrow shows the 'in' side)",
            "box": "two opposite corners of the box",
            "polygon": "the corners of the zone, in order"}[kind or "polygon"]
    text = f"**{label}** - click {what}: {wanted} points, {len(clicks)} so far."
    if chosen is not None and chosen.fixed_count:
        text += (" This shape carries other values that belong to its points (see the "
                 "project's config), so keep their number and order.")
    return text


def load_frame(video: str | None, seconds: float) -> np.ndarray | None:
    """The frame ``seconds`` into ``video`` (BGR), or ``None`` without a video."""
    if not video:
        return None
    info = video_info(video)
    return read_frame(video, max(0, round(float(seconds or 0) * info.fps)))


def show(frame, data, label, clicks: Clicks):
    return render(frame, data, label, clicks), describe(data, label, clicks)


def load_project(project: str | None, seconds: float = 0.0):
    """Project picked: its config, its shapes, its sample video and a frame of it.

    Returns the config data, the shape menu, the selected shape, the video, the frame, no
    clicks, the drawn frame and the status line, and empty results.
    """
    if not project:
        return (None, gr.update(choices=list(FREE), value=None), None, None, None, [],
                *show(None, None, None, []), "", "", None)
    data = load_config_data(project)
    choices = shape_choices(data)
    video = sample_video(project, data)
    frame = load_frame(video, seconds)
    return (data, gr.update(choices=choices, value=choices[0]), choices[0], video, frame, [],
            *show(frame, data, choices[0], []), "", "", None)


def on_frame(video, seconds, data, label):
    """Another video or another moment: new frame, clicks dropped."""
    frame = load_frame(video, seconds)
    return frame, [], *show(frame, data, label, [])


def on_shape(frame, data, label):
    """Another shape picked in the menu: remember it, drop the clicks."""
    return label, [], *show(frame, data, label, [])


def on_click(frame, data, label, clicks: Clicks, evt: gr.SelectData):
    """A click on the frame adds a point; a line or a box starts again after two."""
    clicks = list(clicks or [])
    if frame is not None and evt.index is not None and label:
        if kind_of(data, label) in ("line", "box") and len(clicks) >= 2:
            clicks = []
        clicks.append((int(evt.index[0]), int(evt.index[1])))
    return clicks, *show(frame, data, label, clicks)


def on_edit(action: str, frame, data, label, clicks: Clicks):
    clicks = [] if action == "clear" else list(clicks or [])[:-1]
    return clicks, *show(frame, data, label, clicks)


def free_block(kind: str, points: list[geometry.Point]) -> str:
    """A generic YAML block for a shape that is not in the config yet.

    The key names (``line``, ``zones``, ``boxes``) are the usual ones; a project may call its
    zones something else (``slots``, ``gates``, ``ignore``): see its ``config.yaml``.
    """
    if kind == "line":
        value: Any = {"line": {"start": list(points[0]), "end": list(points[1]),
                               "units": "relative"}}
    elif kind == "box":
        value = {"boxes": [geometry.corners_to_box(points)]}
    else:
        value = {"zones": [{"name": "zone", "points": [list(point) for point in points]}]}
    return geometry.dump_yaml(value)


def write_config(project: str, data: dict[str, Any]) -> str:
    """Save the edited config as a file that runs from anywhere; returns its path."""
    note = (f"Written by `python -m core.draw` from projects/{project}/config.yaml.\n"
            f"Run it with: python projects/{project}/run.py --config <this file> "
            "--source <your video>")
    folder = Path(tempfile.mkdtemp(prefix="visionforge-config-"))
    path = folder / f"{project}-config.yaml"
    path.write_text(geometry.export_config(data, config_path(project), note), encoding="utf-8",
                    newline="\n")
    return str(path)


def apply(action: str, project, frame, data, label, clicks: Clicks, name: str):
    """Use the clicked points: replace the selected shape, add an entry or remove one."""
    clicks = list(clicks or [])
    if frame is None or not label:
        raise gr.Error("Pick a project, load a video and choose a shape first.")
    height, width = frame.shape[:2]
    chosen = selected_shape(data, label)
    if chosen is None:  # a free shape: nothing in the config to change
        kind = FREE[label]
        if len(clicks) < (3 if kind == "polygon" else 2):
            raise gr.Error(describe(data, label, clicks).replace("**", ""))
        block = free_block(kind, geometry.from_pixels(clicks, "relative", width, height))
        return (data, gr.update(), label, clicks, *show(frame, data, label, clicks), block,
                "(put the block under the right key of the project's config)", None)
    try:
        if action == "remove":
            data = geometry.remove_item(data, chosen)
        else:
            points = geometry.from_pixels(clicks, chosen.units, width, height)
            if action == "add":
                data = geometry.add_item(data, chosen, points, name)
            else:
                data = geometry.replace_points(data, chosen, points)
    except ValueError as error:
        raise gr.Error(str(error)) from error
    choices = shape_choices(data)
    if action == "add":
        label = _entry_label(data, chosen, -1)
    elif action == "remove":  # stay in the same list when it still has entries
        label = _entry_label(data, chosen, chosen.path[-1]) or choices[0]
    block = geometry.yaml_block(data, chosen.path)
    flag = geometry.set_flag(data, chosen.path)
    return (data, gr.update(choices=choices, value=label), label, [],
            *show(frame, data, label, []), block, flag, write_config(project, data))


def _entry_label(data: dict[str, Any], template: Shape, index: int) -> str | None:
    """The menu entry of entry ``index`` of the list ``template`` belongs to.

    ``-1`` is the last entry; an index past the end gives the last one too; ``None`` when the
    list has no entries left.
    """
    prefix = template.path[:-1]
    entries = sorted((s for s in geometry.find_shapes(data)
                      if s.path[:-1] == prefix and isinstance(s.path[-1], int)),
                     key=lambda s: s.path[-1])
    if not entries:
        return None
    return entries[min(index, len(entries) - 1) if index >= 0 else -1].label


def build_demo(project: str | None = None) -> gr.Blocks:
    """The drawing app. ``project`` preselects one."""
    projects = list_projects()
    with gr.Blocks(title="visionforge - draw lines and zones") as demo:
        gr.Markdown(INTRO)
        data_state = gr.State(None)    # the config being edited
        frame_state = gr.State(None)   # the frame on show, BGR
        clicks_state = gr.State([])    # points clicked so far, in pixels
        # The selected shape lives here, not only in the menu: an event that another event
        # set off (the sample video arriving after a project was picked) may still be handed
        # the menu's previous value.
        label_state = gr.State(None)
        with gr.Row():
            with gr.Column(scale=3):
                canvas = gr.Image(label="Click the points on the frame", interactive=False,
                                  type="numpy")
                status = gr.Markdown(describe(None, None, []))
                with gr.Row():
                    undo = gr.Button("Undo last point")
                    clear = gr.Button("Clear points")
                with gr.Row():
                    replace = gr.Button("Use these points", variant="primary")
                    add = gr.Button("Add as a new entry")
                    remove = gr.Button("Remove this entry")
                name = gr.Textbox(label="Name of the new entry (zones, bays, gates ...)")
            with gr.Column(scale=2):
                project_menu = gr.Dropdown(projects, value=None, label="Project")
                shape_menu = gr.Dropdown(list(FREE), value=None, label="Shape")
                video = gr.Video(label="Video (the project's sample, or upload your own)",
                                 sources=["upload"], height=200)
                seconds = gr.Slider(0, 120, value=0, step=0.5,
                                    label="Frame (seconds into the video)")
                block = gr.Code(label="Paste into the project's config.yaml", language="yaml",
                                interactive=False)
                flag = gr.Textbox(label="... or add to the run command", interactive=False,
                                  lines=2)
                config_file = gr.File(label="... or the whole config: run.py --config <file>",
                                      interactive=False)
                gr.Markdown(
                    "Yellow: the shape as the config has it. Orange: your clicks. Grey: the "
                    "other shapes. *Add* and *Remove* work on entries of a list (zones, bays, "
                    "gates, example boxes). Coordinates are fractions of the frame, so they "
                    "hold for any resolution of the same camera view."
                )

        # Everything that reads or writes the frame, the config or the clicks runs in one
        # group, one event at a time, so each sees what the one before left; and no click is
        # dropped (trigger_mode "multiple": a quick second click is queued).
        one_by_one = {"concurrency_id": "draw", "concurrency_limit": 1}
        view = [canvas, status]
        results = [block, flag, config_file]
        project_menu.change(
            load_project, inputs=[project_menu, seconds],
            outputs=[data_state, shape_menu, label_state, video, frame_state, clicks_state,
                     *view, *results], **one_by_one,
        )
        for component in (video, seconds):
            component.change(on_frame, inputs=[video, seconds, data_state, label_state],
                             outputs=[frame_state, clicks_state, *view], show_progress="hidden",
                             **one_by_one)
        shape_menu.input(on_shape, inputs=[frame_state, data_state, shape_menu],
                         outputs=[label_state, clicks_state, *view], show_progress="hidden",
                         **one_by_one)
        edits = {"inputs": [frame_state, data_state, label_state, clicks_state],
                 "outputs": [clicks_state, *view], "show_progress": "hidden",
                 "trigger_mode": "multiple", **one_by_one}
        canvas.select(on_click, **edits)
        undo.click(lambda *args: on_edit("undo", *args), **edits)
        clear.click(lambda *args: on_edit("clear", *args), **edits)
        for button, action in ((replace, "replace"), (add, "add"), (remove, "remove")):
            button.click(
                lambda *args, action=action: apply(action, *args),
                inputs=[project_menu, frame_state, data_state, label_state, clicks_state, name],
                outputs=[data_state, shape_menu, label_state, clicks_state, *view, *results],
                **one_by_one,
            )
        if project in projects:
            demo.load(lambda: project, outputs=project_menu)  # fires project_menu.change
    return demo


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--project", choices=list_projects(),
                        help="open with this project selected")
    args = parser.parse_args()
    launch(build_demo(args.project))


if __name__ == "__main__":
    main()
