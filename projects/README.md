# Adding a project

A project is one self-contained folder in `projects/`. Adding one never requires editing `core/`:
`core/` holds the project-agnostic blocks, the project wires them together and owns anything
specific to its problem. [`vehicle-counting/`](vehicle-counting) is the reference implementation -
copy its shape.

The quickest start is the template: `python -m core.new my-project` (optionally
`--title "My project"`, `--dry-run` to see the files first) writes the layout below as a small
project that already runs - one zone, the objects inside it, its visitors - with a model-free
test in `tests/test_my_project.py`. It refuses to overwrite anything. Then rewrite `logic.py`
and `pipeline.py`, add your sample, fill in the README outline, and add a row to the root README.

## Layout

```
projects/<name>/
├── README.md       what it does, GIF, quickstart, config, measured results, sample credit
├── config.yaml     defaults; relative paths resolve against this file
├── pipeline.py     config schema + a class implementing core.runner.FramePipeline
├── logic.py        (optional) pure, model-free logic worth unit-testing
├── run.py          CLI:    python projects/<name>/run.py
└── app.py          Gradio: python projects/<name>/app.py
assets/<name>/
├── sample.mp4      short, silent, H.264, well under 10 MB, reuse-friendly licence
├── demo.gif        made from the project's real output
└── thumb.gif       its tile in the gallery of the main README (core.media thumb)
tests/test_<name>.py
```

Folder names use hyphens and are not Python packages; `run.py` and `app.py` are scripts that
import their siblings (`from pipeline import ...`) and the installed `core` package.

## What `core` gives you

| Module | Use it for |
|---|---|
| `core.config` | `ProjectConfig` (source, output_dir, max_frames, model, tracker, annotation), `LineConfig`, `PolygonConfig`, `StrictModel` (base for your own config sections; rejects unknown keys), `load_config(path, schema, overrides)` |
| `core.models` | `build_segmenter(config.model)` → `Segmenter.predict(frame) -> sv.Detections` (boxes, masks, confidence, class_id); `register_backend` to add a backend from your own folder, with its settings under `model.options` (examples: [`aerial-counting/backend.py`](aerial-counting/backend.py), [`count-by-example/backend.py`](count-by-example/backend.py), [`livestock-counting/tiled.py`](livestock-counting/tiled.py)) |
| `core.models` (by name) | `model.backend: yoloe-seg` with `weights: yoloe-26n-seg-pf.pt` → only the objects named in `model.classes`, chosen from the checkpoint's built-in vocabulary of 4,585 names (an unknown name fails with the closest matches); `model.options.synonyms` reports look-alike names as one class, and `detections.data["tag"]` keeps the name that matched |
| `core.models` (pose) | `model.backend: yolo-pose` with `weights: yolo26n-pose.pt` → people without masks, 17 COCO joints in `detections.data[KEYPOINTS]` as `(N, 17, 3)` x, y, confidence |
| `core.tracking` | `Tracker(fps, config.tracker).update(detections)` → detections with stable `tracker_id` and voted class; per-object arrays in `detections.data` (keypoints, tags) are kept |
| `core.counting` | `LineCounter` - once-per-id line crossings by direction and class |
| `core.annotate` | `SceneAnnotator` (masks, boxes, traces, labels; `annotation.palette` for your own colours, `draw(..., color_index=[...])` to colour each object by zone / team / state), `draw_line`, `draw_polygon`, `draw_polygons` (many zones, one blend, tag labels), `draw_tag`, `draw_skeleton`, `draw_panel` |
| `core.runner` | `run_pipeline(pipeline, source, output_dir)` → annotated video + `_summary.json` + `_summary.csv`, plus whatever the pipeline's optional `finish(output_dir, stem)` writes |
| `core.cli` | `base_parser`, `overrides_from_args`, `print_progress`, `print_result` |
| `core.app` | `preview_frame`, `to_rgb`, `run_upload`, `result_outputs`, `launch` for the Gradio app |
| `core.media` | `python -m core.media clip / gif / thumb / mosaic / frames` - cut a sample (`--crop W H X Y` removes letterbox bars; the source's title, comments and chapters are not copied), make the GIF, its gallery thumbnail and the banner of the main README, dump frames to check |
| `core.video`, `core.device`, `core.paths` | video I/O (files, and `LiveSource` for a webcam or stream), GPU/CPU selection, repo paths |
| `core.config` (geometry) | `LineConfig.to_pixels`, `PolygonConfig.to_pixels(w, h)` (rounded; `exact=True` or `scale_points(...)` keeps sub-pixel positions for a calibration); `annotation.smart_labels: true` moves overlapping labels apart |
| `core.geometry`, `core.draw` | `python -m core.draw --project NAME` shows the lines, zones and boxes of your `config.yaml` on a frame and lets a user redraw them by clicking. It finds them by shape, not by name: a mapping with `start` and `end`, a mapping with `points`, a list called `boxes` - keep to those and your project works with it unchanged |
| `core.report` | `python -m core.report --project NAME` makes one HTML page from a run's output folder: video, summary, tables and charts. It reads the files, not your code: name them `<stem>_summary.json`, `<stem>_annotated.mp4`, `<stem>_*.csv`, `<stem>_*.png` (the runner and `finish` extras already do), and give a table that runs over time a `time_s` column with one row per moment to get its charts |
| `core.projects` | `list_projects()`, `load_project_module(name, "pipeline")` - how the tests and the all-in-one `app.py` load project folders side by side |

Everything between blocks travels as `supervision.Detections`, so anything in `supervision`
(zones, annotators, metrics) plugs in directly.

A model that does not return objects - a class or a depth for every pixel - has no place in
that interface, so the project keeps a small wrapper for it in its own folder, built on
`core.paths.resolve_weights` and `core.device.select_device` and passed to the pipeline so tests
can swap in a fake: see [`scene-parsing/semantic_model.py`](scene-parsing/semantic_model.py) and
[`depth-distance/depth.py`](depth-distance/depth.py). A model that returns objects in another
shape registers a backend instead, as [`aerial-counting/backend.py`](aerial-counting/backend.py)
does for rotated boxes (the four corners travel in `detections.data`), and
[`count-by-example/backend.py`](count-by-example/backend.py) for a model that has to be shown
example boxes on a reference frame before the first `predict`.

## The pipeline contract

```python
class MyPipeline:                       # core.runner.FramePipeline
    def start(self, info: VideoInfo) -> None: ...          # reset state for a new video
    def process(self, frame, index) -> np.ndarray: ...     # analyse + return the annotated frame
    def summary(self) -> dict: ...                         # JSON-serialisable results
    def table(self) -> list[dict]: ...                     # rows for the CSV and on-screen table
```

Accept an optional `segmenter` in `__init__` (as `VehicleCountingPipeline` does) so tests can
inject a fake model.

`index / info.fps` is the frame's time in seconds - use it for anything measured in time (dwell,
speed, time bins) rather than counting the frames you were given. On a file `index` goes up by
one. On a webcam or live stream (`info.realtime`) the model may be slower than the camera: the
frames that arrive meanwhile are skipped and `index` jumps over them, so the clock stays right.

A pipeline that produces more than one video, one JSON and one CSV (a heatmap image, a per-object
table, snapshots) adds one optional method. The files it returns are printed by the CLI and
offered for download by the app, next to the standard ones:

```python
    def finish(self, output_dir: Path, stem: str) -> dict[str, Path]:   # optional
        path = output_dir / f"{stem}_speeds.csv"
        write_table(path, self.per_vehicle_rows())                     # core.runner.write_table
        return {"speeds": path}
```

## Conventions

- **One command.** `python projects/<name>/run.py` with no arguments must process the bundled
  sample with a small model and write to `outputs/<name>/`. It has to finish in a couple of
  minutes on a CPU-only machine; `model.device: auto` uses a GPU when one is available.
- **Config.** Coordinates are fractions of the frame (`units: relative`) so they survive a change
  of resolution. Shared flags come from `core.cli.base_parser`; add project flags on top.
  `--source` takes a file, a webcam index or a stream URL, and `--show` opens a preview window:
  pass `show=config.show` to `run_pipeline` and both work in your project with no other code.
  `--set KEY=VALUE` reaches any key (`--set tracker.lost_track_buffer=60`, `--set line=null`).
- **Tests.** Logic that decides a number (counts, occupancy, dwell time) is unit-tested without a
  model, on synthetic detections. Load project modules with `tests/conftest.py::load_project_module`.
- **On-video text is ASCII** (OpenCV fonts).
- **Assets.** No weights in git (they download to `weights/` on first run). Sample videos come
  from a source whose licence allows redistribution, and the project README credits it.
- **README.** State what was measured and on which hardware, and list the known limitations.
