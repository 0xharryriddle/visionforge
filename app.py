"""Every visionforge demo in one Gradio app, one tab per project.

    python app.py                                        # all projects
    python app.py --only vehicle-counting fruit-counting # just these

Each tab is that project's own app (``projects/<name>/app.py``), unchanged. Models are loaded
the first time a tab is used, not at start-up. The last tab is the drawing tool
(``python -m core.draw``): set a project's lines and zones for your own camera.
"""

from __future__ import annotations

import argparse
import traceback

import gradio as gr

from core import draw
from core.app import launch
from core.projects import list_projects, load_project_module, project_title

INTRO = (
    "# visionforge\n"
    "Small computer-vision demos on one shared core. Pick a tab, click the sample video (or "
    "upload your own) and run it. Each project also runs from the command line: "
    "`python projects/<name>/run.py`."
)


def build_hub(projects: list[str] | None = None) -> gr.Blocks:
    """One ``gr.Blocks`` with a tab per project.

    A project whose app cannot be built gets a tab that shows the error instead of taking the
    whole app down.
    """
    names = projects if projects is not None else list_projects()
    demos: dict[str, gr.Blocks | str] = {}
    for name in names:  # build every app first: a Blocks must not be created inside another
        try:
            demos[name] = load_project_module(name, "app").build_demo()
        except Exception:
            demos[name] = traceback.format_exc()
    drawing_tool = draw.build_demo()

    with gr.Blocks(title="visionforge") as hub:
        gr.Markdown(INTRO)
        with gr.Tabs():
            for name, demo in demos.items():
                with gr.Tab(project_title(name), id=name):
                    if isinstance(demo, str):
                        gr.Markdown(f"**{name}** could not be loaded:\n\n```\n{demo}\n```")
                    else:
                        demo.render()
            with gr.Tab("Draw lines and zones", id="draw"):
                drawing_tool.render()
    return hub


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", nargs="+", metavar="PROJECT", choices=list_projects(),
                        help="show only these projects (default: all)")
    args = parser.parse_args()
    launch(build_hub(args.only))


if __name__ == "__main__":
    main()
