"""Start a new project: write a small working one into ``projects/<name>/``.

    python -m core.new parcel-counter --title "Parcel counter"

The new project runs at once - ``python projects/parcel-counter/run.py`` - on a sample video
that is already in the repo: it watches one zone and reports how many objects are inside and
how many have visited it. That is a starting point to rewrite, not a feature: it shows every
piece a project needs (config schema, pipeline, model-free logic with a test, command line,
app, README outline) wired to ``core`` in the way the other projects do it.

Nothing in ``core`` or in the root files is changed. Existing files are never overwritten.
"""

from __future__ import annotations

import argparse
import re
from collections.abc import Sequence
from pathlib import Path

from core.paths import REPO_ROOT

NAME_PATTERN = re.compile(r"[a-z][a-z0-9]*(-[a-z0-9]+)*")
#: Folder names that would shadow something or mean nothing as a project.
RESERVED = {"core", "tests", "assets", "outputs", "weights", "projects", "new", "test"}


def check_name(name: str) -> str:
    """``name`` if it can be a project folder: lower-case words joined by hyphens."""
    if not NAME_PATTERN.fullmatch(name):
        raise ValueError(
            f"{name!r} is not a project name: use lower-case letters and digits, words joined "
            "by hyphens, starting with a letter (for example parcel-counter)")
    if name in RESERVED:
        raise ValueError(f"{name!r} is reserved; choose another name")
    if len(name) > 40:
        raise ValueError("project names are at most 40 characters")
    return name


def class_prefix(name: str) -> str:
    """``parcel-counter`` -> ``ParcelCounter``."""
    return "".join(part.capitalize() for part in name.split("-"))


def default_title(name: str) -> str:
    """``parcel-counter`` -> ``Parcel counter``."""
    return name.replace("-", " ").capitalize()


def render(template: str, name: str, title: str) -> str:
    """Fill a template's ``__NAME__``-style markers."""
    return (template
            .replace("__NAME__", name)
            .replace("__MODULE__", name.replace("-", "_"))
            .replace("__CLASS__", class_prefix(name))
            .replace("__TITLE__", title)
            .replace("__title__", title[:1].lower() + title[1:]))


def project_files(name: str, title: str | None = None) -> dict[str, str]:
    """The files of a new project, as ``{path relative to the repo: content}``."""
    check_name(name)
    title = (title or default_title(name)).strip()
    if not title or "\n" in title or '"' in title or "\\" in title:
        raise ValueError("the title must be one line without quotes or backslashes")
    files = {
        f"projects/{name}/config.yaml": CONFIG,
        f"projects/{name}/logic.py": LOGIC,
        f"projects/{name}/pipeline.py": PIPELINE,
        f"projects/{name}/run.py": RUN,
        f"projects/{name}/app.py": APP,
        f"projects/{name}/README.md": README,
        f"tests/test_{name.replace('-', '_')}.py": TEST,
    }
    return {path: render(template, name, title) for path, template in files.items()}


def create_project(name: str, title: str | None = None, *, root: str | Path = REPO_ROOT
                   ) -> list[Path]:
    """Write the new project under ``root`` and return the files written.

    Raises ``FileExistsError`` before writing anything if the project folder or its test
    file is already there.
    """
    root = Path(root)
    files = project_files(name, title)
    folder = root / "projects" / name
    if folder.exists():
        raise FileExistsError(f"{folder} already exists")
    taken = [root / path for path in files if (root / path).exists()]
    if taken:
        raise FileExistsError(f"{taken[0]} already exists")
    written = []
    for relative, content in files.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content.encode("utf-8"))   # bytes: LF line endings on every platform
        written.append(path)
    (root / "assets" / name).mkdir(parents=True, exist_ok=True)
    return written


def next_steps(name: str) -> str:
    module = name.replace("-", "_")
    return f"""
Next:
  python projects/{name}/run.py                    run it on the placeholder sample
  python -m pytest tests/test_{module}.py          its model-free tests
  python -m core.draw --project {name}             redraw the zone on your own video
  python -m core.report --project {name}           the results as one HTML page

Then make it yours:
  1. logic.py and pipeline.py: replace the zone watch with what your project decides.
  2. assets/{name}/sample.mp4: your own short sample (under 10 MB, a licence that allows
     reuse, credited in the README); point `source:` in config.yaml at it.
  3. README.md: fill in the outline - the measured results and the limits matter most.
  4. Add a row for it to the table in the root README.md.
projects/README.md describes the conventions; `python app.py` picks the project up by itself.
"""


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m core.new",
                                     description=__doc__.splitlines()[0])
    parser.add_argument("name", help="folder name of the project, e.g. parcel-counter")
    parser.add_argument("--title", help="its name in words (default: from the folder name)")
    parser.add_argument("--dry-run", action="store_true",
                        help="list the files that would be written and stop")
    args = parser.parse_args(argv)
    try:
        if args.dry_run:
            for path in project_files(args.name, args.title):
                print(f"would write  {path}")
            return
        written = create_project(args.name, args.title)
    except (ValueError, FileExistsError) as error:
        parser.exit(2, f"error: {error}\n")
    for path in written:
        print(f"wrote  {path.relative_to(REPO_ROOT).as_posix()}")
    print(next_steps(args.name))


# ---------------------------------------------------------------------------------------
# Templates. Markers: __NAME__ (folder), __MODULE__ (underscores), __CLASS__ (CamelCase),
# __TITLE__ / __title__ (in words).
# ---------------------------------------------------------------------------------------

CONFIG = """\
# __TITLE__ - default configuration.
# Relative paths are resolved against this file's folder, so the demo runs from anywhere.
# Every key can be overridden on the command line (see README.md).

# Placeholder: another project's sample, so that the new project runs at once.
# Replace it with assets/__NAME__/sample.mp4 and credit that video in README.md.
source: ../../assets/vehicle-counting/sample.mp4
output_dir: ../../outputs/__NAME__

model:
  backend: yolo-seg            # core.models backend; swap it without touching project code
  weights: yolo26n-seg.pt      # smallest COCO segmentation checkpoint, downloaded on first run
  confidence: 0.3
  classes: [car, truck, bus]   # COCO names; drop the key to keep every class
  device: auto                 # GPU if one is usable, otherwise CPU

tracker:
  track_activation_threshold: 0.5
  lost_track_buffer: 30

# The zone that is watched. Points are fractions of the frame (0-1, x to the right, y down);
# add "units: pixel" to give pixels. It belongs to one camera view: redraw it for another
# video with  python -m core.draw --project __NAME__
zone:
  name: zone
  points: [[0.10, 0.62], [0.78, 0.62], [0.88, 0.92], [0.02, 0.92]]

min_seconds: 0.3               # inside for this long before an object counts as a visitor

annotation:
  color_by: track
  show_masks: true
  show_boxes: false
  show_traces: false
"""

LOGIC = '''\
"""__TITLE__: the decisions, free of models and video so that they can be unit-tested.

Everything here works on plain arrays and ``supervision.Detections``. The pipeline feeds it
tracked detections frame by frame; the tests feed it made-up ones.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
import supervision as sv


def ground_points(detections: sv.Detections) -> np.ndarray:
    """Where each object touches the ground: the bottom-centre of its box, ``(N, 2)``."""
    if len(detections) == 0:
        return np.zeros((0, 2), dtype=float)
    boxes = detections.xyxy
    return np.column_stack([(boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3]]).astype(float)


def inside_polygon(points: np.ndarray, polygon: np.ndarray) -> np.ndarray:
    """One boolean per point: is it inside (or on the edge of) ``polygon``?"""
    contour = np.asarray(polygon, dtype=np.float32).reshape(-1, 1, 2)
    return np.array([cv2.pointPolygonTest(contour, (float(x), float(y)), False) >= 0
                     for x, y in points], dtype=bool)


@dataclass
class ZoneWatch:
    """Counts the objects inside a zone and the distinct objects that have visited it.

    An object is a visitor once it has been inside for ``min_frames`` frames, not
    necessarily in a row, so that a box flickering across the edge is not counted.
    """

    polygon: np.ndarray
    min_frames: int = 1
    inside_now: int = 0
    frames_inside: dict[int, int] = field(default_factory=dict)
    visitors: dict[int, int] = field(default_factory=dict)
    """tracker id -> class id of every visitor so far."""

    def update(self, detections: sv.Detections) -> np.ndarray:
        """Take one frame of tracked detections; return which of them are inside."""
        inside = inside_polygon(ground_points(detections), self.polygon)
        self.inside_now = int(inside.sum())
        if detections.tracker_id is None:
            return inside
        for index in np.flatnonzero(inside):
            tracker_id = int(detections.tracker_id[index])
            self.frames_inside[tracker_id] = self.frames_inside.get(tracker_id, 0) + 1
            if self.frames_inside[tracker_id] >= self.min_frames:
                self.visitors.setdefault(tracker_id, int(detections.class_id[index]))
        return inside

    def table(self, class_names: dict[int, str]) -> list[dict]:
        """One row per class that has visited, and the total."""
        rows = []
        for class_id in sorted(set(self.visitors.values())):
            count = sum(1 for value in self.visitors.values() if value == class_id)
            rows.append({"class": class_names.get(class_id, str(class_id)), "visitors": count})
        rows.append({"class": "TOTAL", "visitors": len(self.visitors)})
        return rows
'''

PIPELINE = '''\
"""__TITLE__: segment -> track -> watch one zone.

Everything heavy lives in ``core``; this file wires the blocks together and decides what the
result looks like. The decisions themselves are in ``logic.py``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from logic import ZoneWatch

from core.annotate import SceneAnnotator, draw_panel, draw_polygon, track_labels
from core.config import PolygonConfig, ProjectConfig
from core.models import Segmenter, build_segmenter
from core.runner import write_table
from core.tracking import Tracker
from core.video import VideoInfo


class __CLASS__Config(ProjectConfig):
    """``config.yaml`` schema: the shared project fields plus this project's own."""

    zone: PolygonConfig
    min_seconds: float = 0.3


class __CLASS__Pipeline:
    """Implements ``core.runner.FramePipeline``."""

    def __init__(self, config: __CLASS__Config, segmenter: Segmenter | None = None) -> None:
        self.config = config
        self.segmenter = segmenter or build_segmenter(config.model)
        self.class_names = self.segmenter.class_names

    def start(self, info: VideoInfo) -> None:
        """Reset all state for a new video."""
        self.fps = info.fps
        polygon = self.config.zone.to_pixels(info.width, info.height)
        self.tracker = Tracker(info.fps, self.config.tracker)
        self.watch = ZoneWatch(polygon,
                               min_frames=max(1, round(self.config.min_seconds * info.fps)))
        self.annotator = SceneAnnotator.from_config(info.resolution_wh, self.config.annotation)
        self.timeline: list[dict] = []

    def process(self, frame: np.ndarray, index: int) -> np.ndarray:
        detections = self.segmenter.predict(frame)
        tracked = self.tracker.update(detections)
        self.watch.update(tracked)
        # index / fps is the frame's time on the video's clock, also on a live source.
        self.timeline.append({"time_s": round(index / self.fps, 3),
                              "inside": self.watch.inside_now,
                              "visitors": len(self.watch.visitors)})

        scene = draw_polygon(frame.copy(), self.watch.polygon, label=self.config.zone.name)
        scene = self.annotator.draw(scene, tracked, track_labels(tracked, self.class_names))
        draw_panel(scene, [["inside now", self.watch.inside_now],
                           ["visitors", len(self.watch.visitors)]], title="__TITLE__")
        return scene

    def table(self) -> list[dict]:
        """The short table printed in the terminal and written as the summary CSV."""
        return self.watch.table(self.class_names)

    def summary(self) -> dict:
        return {
            "model": {
                "backend": self.config.model.backend,
                "weights": self.config.model.weights,
                "confidence": self.config.model.confidence,
                "device": self.segmenter.device,
            },
            "zone": self.config.zone.name,
            "min_seconds": self.config.min_seconds,
            "visitors": len(self.watch.visitors),
            "inside_at_the_end": self.watch.inside_now,
            "most_inside_at_once": max((row["inside"] for row in self.timeline), default=0),
        }

    def finish(self, output_dir: Path, stem: str) -> dict[str, Path]:
        """Extra result files: the per-frame timeline (long tables do not belong in table())."""
        path = output_dir / f"{stem}_timeline.csv"
        if self.timeline:
            write_table(path, self.timeline)
        else:
            path.write_text("time_s,inside,visitors\\n", encoding="utf-8")
        return {"timeline": path}
'''

RUN = '''\
"""__TITLE__: watch a zone in a video.

    python projects/__NAME__/run.py                       # sample video, default config
    python projects/__NAME__/run.py --source my.mp4 --min-seconds 1
"""

from __future__ import annotations

from pathlib import Path

from pipeline import __CLASS__Config, __CLASS__Pipeline

from core.cli import base_parser, overrides_from_args, print_progress, print_result
from core.config import load_config
from core.runner import run_pipeline

HERE = Path(__file__).resolve().parent


def main() -> None:
    parser = base_parser(__doc__.splitlines()[0], HERE / "config.yaml")
    parser.add_argument("--min-seconds", type=float,
                        help="time inside the zone before an object counts as a visitor")
    args = parser.parse_args()

    overrides = overrides_from_args(args)
    if args.min_seconds is not None:
        overrides["min_seconds"] = args.min_seconds
    config = load_config(args.config, __CLASS__Config, overrides)

    print(f"source  {config.source}")
    pipeline = __CLASS__Pipeline(config)
    print(f"model   {config.model.weights} on {pipeline.segmenter.device}")
    result = run_pipeline(pipeline, config.source, config.output_dir, max_frames=config.max_frames,
                          show=config.show, progress=print_progress)
    print_result(result)


if __name__ == "__main__":
    main()
'''

APP = '''\
"""Gradio demo: upload a video, get the annotated video and the visitors of the zone.

    python projects/__NAME__/app.py
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import gradio as gr
from pipeline import __CLASS__Config, __CLASS__Pipeline

from core.annotate import draw_polygon
from core.app import launch, preview_frame, result_outputs, run_upload, to_rgb
from core.config import load_config
from core.models import Segmenter, build_segmenter

HERE = Path(__file__).resolve().parent
DEFAULTS = load_config(HERE / "config.yaml", __CLASS__Config)
MODELS = ["yolo26n-seg.pt", "yolo26s-seg.pt", "yolo26m-seg.pt"]


@lru_cache(maxsize=2)
def get_segmenter(weights: str, confidence: float) -> Segmenter:
    """Build (and keep) the model so repeated runs do not reload the weights."""
    return build_segmenter(
        DEFAULTS.model.model_copy(update={"weights": weights, "confidence": confidence})
    )


def preview(video: str | None):
    """First frame of the upload with the zone drawn on it."""
    if not video:
        return None
    frame = preview_frame(video)
    height, width = frame.shape[:2]
    draw_polygon(frame, DEFAULTS.zone.to_pixels(width, height), label=DEFAULTS.zone.name)
    return to_rgb(frame)


def analyse(video: str | None, min_seconds: float, confidence: float, weights: str,
            max_seconds: float, progress=gr.Progress()):
    if not video:
        raise gr.Error("Upload a video (or click the example) first.")
    config = DEFAULTS.model_copy(update={"min_seconds": min_seconds})
    progress(0, desc="Loading model")
    pipeline = __CLASS__Pipeline(config, segmenter=get_segmenter(weights, confidence))
    return result_outputs(run_upload(pipeline, video, max_seconds=max_seconds,
                                     progress=progress))


def build_demo() -> gr.Blocks:
    with gr.Blocks(title="visionforge - __title__") as demo:
        gr.Markdown(
            "# __TITLE__\\n"
            "Instance segmentation (YOLO-seg) + ByteTrack + one zone: how many objects are "
            "inside it, and how many have visited it. The zone comes from `config.yaml`; "
            "redraw it with `python -m core.draw --project __NAME__`."
        )
        with gr.Row():
            with gr.Column():
                video = gr.Video(label="Input video", sources=["upload"])
                zone_preview = gr.Image(label="Zone (first frame)", interactive=False)
                min_seconds = gr.Slider(0, 5, value=DEFAULTS.min_seconds, step=0.1,
                                        label="Inside this long to count as a visitor (s)")
                with gr.Row():
                    confidence = gr.Slider(0.05, 0.9, value=DEFAULTS.model.confidence,
                                           step=0.05, label="Confidence threshold")
                    weights = gr.Dropdown(MODELS, value=DEFAULTS.model.weights, label="Model")
                max_seconds = gr.Slider(0, 120, value=30, step=5,
                                        label="Process at most (seconds, 0 = whole video)")
                run = gr.Button("Watch the zone", variant="primary")
            with gr.Column():
                result_video = gr.Video(label="Annotated result", interactive=False)
                counts = gr.Dataframe(label="Visitors by class", interactive=False)
                files = gr.File(label="Result files (JSON, CSV)", interactive=False)

        gr.Examples(examples=[[str(DEFAULTS.source)]], inputs=[video], label="Sample video")

        video.change(preview, inputs=video, outputs=zone_preview, show_progress="hidden")
        run.click(analyse, inputs=[video, min_seconds, confidence, weights, max_seconds],
                  outputs=[result_video, counts, files])
    return demo


if __name__ == "__main__":
    launch(build_demo())
'''

README = """\
# __TITLE__

> Started from the template (`python -m core.new __NAME__`). What follows is the outline
> every project README in this repo fills in; the parts marked TODO are still to be written.

TODO: one or two sentences - what it does and for whom.

TODO: `![__TITLE__ demo](../../assets/__NAME__/demo.gif)` - a GIF made from the real output
of the default command (`python -m core.media gif ...`).

**Pipeline:** instance segmentation (YOLO-seg) -> tracking (ByteTrack) -> one zone: the
objects whose ground point is inside it, and the distinct objects that stayed at least
`min_seconds` ([`logic.py`](logic.py)).

## Quickstart

From the repository root, after `pip install -e .`:

```bash
python projects/__NAME__/run.py
```

The first run downloads `yolo26n-seg.pt` (about 7 MB) into `weights/`. The results land in
`outputs/__NAME__/`: `sample_annotated.mp4`, `sample_summary.json`, `sample_summary.csv`
and `sample_timeline.csv`.

Options (all of them: `python projects/__NAME__/run.py --help`):

| Flag | Meaning |
|---|---|
| `--source PATH_OR_STREAM` | another video, a webcam index or a stream URL |
| `--min-seconds S` | time inside the zone before an object counts as a visitor |
| `--confidence C`, `--weights FILE`, `--device cpu` | the model |
| `--max-frames N`, `--show` | stop early; watch while it runs |
| `--set KEY=VALUE` | any key of `config.yaml`, e.g. `--set model.imgsz=960` |

## Interactive app

```bash
python projects/__NAME__/app.py
```

It is also a tab of the all-in-one app (`python app.py` in the repository root).

## Configuration

See [`config.yaml`](config.yaml); every key is commented. The zone belongs to one camera
view: redraw it for your own video with `python -m core.draw --project __NAME__`.

## How it works

TODO: the decisions in `logic.py`, in the order they are made, and why.

## Measured on the sample video

TODO: run the default command on CPU and on GPU and fill in the table.

| Hardware | Time | Speed |
|---|---|---|
| CPU - TODO | N s | X fps |
| GPU - TODO | N s | X fps |

TODO: **is it right?** Dump frames (`python -m core.media frames ...`), count by eye, and say
what the run gets wrong and why. If settings were tuned on this clip, say so.

## Limitations

TODO: what it cannot do - occlusion, camera angle, classes the model does not know, what a
different camera needs.

## Sample video

TODO: the default `source` is still the `vehicle-counting` sample (see the root README for
its credit). Replace it with `assets/__NAME__/sample.mp4` and give here: the page it comes
from, the author, the licence and its URL, and what you changed (cut, scale, audio removed).

## Licences

The code in this folder is AGPL-3.0, like the rest of the repository. The default model,
`yolo26n-seg.pt`, is downloaded from Ultralytics on first run and is not part of the
repository; Ultralytics publishes its models under AGPL-3.0 (or its Enterprise licence).
See the root README for what the weights were trained on.
"""

TEST = '''\
"""__TITLE__: the zone logic on made-up detections, and the whole pipeline with a fake model.

No test here loads a neural network.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import supervision as sv
from conftest import load_project_module, make_detections

from core.config import ModelConfig
from core.models import Segmenter
from core.runner import run_pipeline
from core.video import VideoWriter

logic = load_project_module("__NAME__", "logic")

SQUARE = np.array([[100, 100], [200, 100], [200, 200], [100, 200]])


def test_ground_point_is_the_bottom_centre_of_the_box():
    detections = make_detections({1: (150, 150, 0)}, box_size=20)
    assert logic.ground_points(detections).tolist() == [[150.0, 160.0]]
    assert logic.ground_points(sv.Detections.empty()).shape == (0, 2)


def test_inside_polygon():
    points = np.array([[150, 150], [50, 150], [100, 100], [250, 250]])
    assert logic.inside_polygon(points, SQUARE).tolist() == [True, False, True, False]


def test_an_object_becomes_a_visitor_after_min_frames_inside():
    watch = logic.ZoneWatch(SQUARE, min_frames=3)
    for _ in range(2):
        watch.update(make_detections({7: (150, 140, 0)}))
    assert watch.inside_now == 1 and watch.visitors == {}
    watch.update(make_detections({7: (150, 140, 0)}))
    assert watch.visitors == {7: 0}


def test_passing_outside_and_flicker_do_not_count():
    watch = logic.ZoneWatch(SQUARE, min_frames=3)
    for x in (20, 40, 60):                       # object 1 passes outside the zone
        watch.update(make_detections({1: (x, 50, 0)}))
    watch.update(make_detections({2: (150, 140, 1)}))   # object 2 is inside for one frame only
    watch.update(make_detections({2: (150, 300, 1)}))
    assert watch.visitors == {} and watch.inside_now == 0


def test_each_object_is_counted_once_and_by_class():
    watch = logic.ZoneWatch(SQUARE, min_frames=1)
    for _ in range(5):
        watch.update(make_detections({1: (150, 140, 0), 2: (160, 150, 1), 3: (20, 20, 0)}))
    assert watch.inside_now == 2
    assert watch.table({0: "car", 1: "truck"}) == [
        {"class": "car", "visitors": 1},
        {"class": "truck", "visitors": 1},
        {"class": "TOTAL", "visitors": 2},
    ]


def test_untracked_detections_are_counted_inside_but_never_as_visitors():
    watch = logic.ZoneWatch(SQUARE, min_frames=1)
    untracked = make_detections({1: (150, 140, 0)})
    untracked.tracker_id = None
    assert watch.update(untracked).tolist() == [True]
    assert watch.inside_now == 1 and watch.visitors == {}


class WhiteSquareSegmenter(Segmenter):
    """Stands in for the model: finds the one white square of the synthetic video."""

    def __init__(self) -> None:
        self.device = "cpu"

    @property
    def class_names(self) -> dict[int, str]:
        return {0: "box"}

    def predict(self, frame: np.ndarray) -> sv.Detections:
        mask = frame[..., 0] > 200
        if mask.sum() < 50:
            return sv.Detections.empty()
        ys, xs = np.nonzero(mask)
        return sv.Detections(
            xyxy=np.array([[xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]], dtype=np.float32),
            mask=mask[None],
            confidence=np.array([0.9], dtype=np.float32),
            class_id=np.array([0]),
        )


def test_pipeline_runs_end_to_end_with_a_fake_model(tmp_path: Path):
    project = load_project_module("__NAME__", "pipeline")
    source = tmp_path / "synthetic.mp4"
    with VideoWriter(source, fps=25, crf=18) as writer:
        for index in range(40):                  # a square moving left to right through the zone
            frame = np.full((240, 320, 3), 20, dtype=np.uint8)
            x = 10 + index * 7
            frame[100:140, x:x + 40] = 255
            writer.write(frame)

    config = project.__CLASS__Config(
        source=source,
        output_dir=tmp_path / "out",
        model=ModelConfig(),
        zone={"name": "middle", "points": [[0.4, 0.2], [0.7, 0.2], [0.7, 0.9], [0.4, 0.9]]},
        min_seconds=0.2,
    )
    pipeline = project.__CLASS__Pipeline(config, segmenter=WhiteSquareSegmenter())
    result = run_pipeline(pipeline, config.source, config.output_dir)

    assert result.frames == 40
    assert result.table == [{"class": "box", "visitors": 1}, {"class": "TOTAL", "visitors": 1}]
    summary = json.loads(result.summary_path.read_text(encoding="utf-8"))
    assert summary["visitors"] == 1 and summary["inside_at_the_end"] == 0
    assert summary["most_inside_at_once"] == 1
    with result.extras["timeline"].open(encoding="utf-8", newline="") as handle:
        timeline = list(csv.DictReader(handle))
    assert len(timeline) == 40 and timeline[0]["inside"] == "0"
    assert result.video_path.is_file()
'''


if __name__ == "__main__":
    main()
