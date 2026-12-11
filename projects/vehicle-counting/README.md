<sub>[visionforge](../../README.md) › Traffic and roads</sub>

# Vehicle counting

Count vehicles crossing a line in a traffic video, split by direction and by class.

<p align="center"><img src="../../assets/vehicle-counting/demo.gif" alt="Vehicle counting demo"></p>

| On the sample | Checked against | Time, CPU / GPU | Model |
|---|---|---|---|
| 13 in / 8 out (19 cars, 2 trucks) | every crossing inspected by eye | 27 s / 15 s | `yolo26n-seg.pt`, 6.7 MB |

**Pipeline:** instance segmentation (YOLO-seg) → multi-object tracking (ByteTrack) → line-crossing
count (`supervision.LineZone`). Every vehicle is counted **once**, when its centre crosses the line.

**Contents:** [Quickstart](#quickstart) · [Interactive app](#interactive-app) · [Configuration](#configuration) · [How it works](#how-it-works) · [Measured](#measured-on-the-sample-video) · [Limitations](#limitations) · [Sample video](#sample-video) · [Licence notes](#licence-notes)

## Quickstart

From the repository root, after `pip install -e .` (see the [main README](../../README.md)):

```bash
python projects/vehicle-counting/run.py
```

This processes the bundled 20-second sample, downloading the model weights (6.7 MB) on first run,
and writes to `outputs/vehicle-counting/`:

| File | Content |
|---|---|
| `sample_annotated.mp4` | the video with masks, track ids, the counting line and a live count panel |
| `sample_summary.json` | totals, per-class in/out counts, every crossing event (frame, id, class, direction) |
| `sample_summary.csv` | one row per class: `class,in,out,total` |

Expected result on the sample (identical on CPU and GPU):

```
class       in  out  total
----------  --  ---  -----
bicycle      0    0      0
car         11    8     19
motorcycle   0    0      0
bus          0    0      0
truck        2    0      2
TOTAL       13    8     21
```

## Interactive app

```bash
python projects/vehicle-counting/app.py
```

Opens a Gradio app (http://127.0.0.1:7860; set `GRADIO_SERVER_PORT` for another port): upload a video or click the sample, drag the sliders
to place the line (a preview shows it on the first frame), then get the annotated video, the count
table and the JSON/CSV files.

## Configuration

Everything lives in [`config.yaml`](config.yaml); the main keys:

| Key | Default | Meaning |
|---|---|---|
| `source` | `../../assets/vehicle-counting/sample.mp4` | input video (relative to the config file) |
| `output_dir` | `../../outputs/vehicle-counting` | where results are written |
| `model.backend` | `yolo-seg` | which `core.models` backend to build |
| `model.weights` | `yolo26n-seg.pt` | checkpoint; `yolo26s-seg.pt`, `yolo26m-seg.pt` … trade speed for accuracy |
| `model.confidence` | `0.3` | detection threshold |
| `model.classes` | `[bicycle, car, motorcycle, bus, truck]` | COCO classes to keep |
| `model.device` | `auto` | GPU if usable, otherwise CPU |
| `line.start`, `line.end` | `[0.75, 0.80]`, `[0.10, 0.80]` | line end points, as fractions of the frame |
| `line.units` | `relative` | `pixel` to give pixel coordinates instead |
| `line.anchor` | `center` | which point of the box must cross |
| `line.min_frames` | `1` | consecutive frames a vehicle must be seen on the far side before its crossing counts (raise it to ignore jitter on the line) |
| `tracker.*` | | ByteTrack settings |
| `annotation.*` | | toggle masks / boxes / traces / labels |

**Direction.** Stand at `start` and look towards `end`: vehicles moving to your left are counted
"in", vehicles moving to your right "out". The arrow drawn on the line points in the "in"
direction. Swap `start` and `end` to flip it.

Command-line flags override the file:

```bash
python projects/vehicle-counting/run.py \
    --source my_video.mp4 \
    --line 0.1 0.6 0.9 0.6 \
    --conf 0.4 \
    --model yolo26s-seg.pt \
    --device cpu \
    --set tracker.lost_track_buffer=60     # any other config key
```

Run `python projects/vehicle-counting/run.py --help` for the full list.

## How it works

| Step | Code | Notes |
|---|---|---|
| Segment | [`core/models/yolo_seg.py`](../../core/models/yolo_seg.py) | Ultralytics YOLO26-seg pretrained on COCO, filtered to vehicle classes. A class-agnostic duplicate filter removes the same box reported under two classes. |
| Track | [`core/tracking.py`](../../core/tracking.py) | ByteTrack from Roboflow's `trackers` package (the successor of `supervision.ByteTrack`). A confidence-weighted vote gives each track one stable class, so a car that flickers to "truck" for a frame is still counted as a car. |
| Count | [`core/counting.py`](../../core/counting.py) | `supervision.LineZone` detects crossings; `LineCounter` guarantees one count per track id and keeps per-class, per-direction totals. Unit-tested with synthetic tracks. |
| Draw | [`core/annotate.py`](../../core/annotate.py) | masks, `#id class` labels, the line and the count panel. |

The project itself is ~70 lines in [`pipeline.py`](pipeline.py) that wire these blocks together.

**Swapping the model.** The pipeline only sees the `core.models.Segmenter` interface
(`predict(frame) -> sv.Detections`). Register another backend - for example a detector whose boxes
prompt SAM 2 - with `@register_backend("my-backend")` and set `model.backend: my-backend`; no
project code changes.

## Measured on the sample video

600 frames, 1280×720, 30 fps, `yolo26n-seg.pt`, the default command end to end (decode +
inference + tracking + drawing + H.264 encode):

| Hardware | Time | Speed |
|---|---|---|
| CPU - Intel Core i5-14600K | 27 s | 22.2 fps |
| GPU - NVIDIA RTX 5070 Ti | 15 s | 39.7 fps |

Measured on an otherwise idle machine. In the later session that timed every demo of the
repository back to back it took 26 s and 14 s; other READMEs quote those figures for scale.

Accuracy check: all 21 counted crossings were inspected one by one (each is a distinct real
vehicle, with the right class and direction), and the much larger `yolo26x-seg.pt` produces exactly
the same counts on this clip.

## Limitations

- Counts depend on where the line is. Put it where vehicles are large and well separated; on this
  clip a line further up the road makes the nano model miss one car hidden behind another.
- An id switch in the tracker (long occlusion, crowded scene) can count a vehicle twice or not at all.
- COCO has no "van" or "pickup" class: vans are usually reported as cars, large ones as trucks.
- Speed is bounded by full-resolution mask handling and video encoding, not only by the network.

## Sample video

[“Motorway A40 - on bridge above the traffic”](https://commons.wikimedia.org/wiki/File:Motorway_A40_-_on_bridge_above_the_traffic.webm)
by Kathinka Engels / Sounds of Changes, via Wikimedia Commons, licensed
[CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) (the file page's licensing section; its
permission field reads "CC-BY 4.0"). Changes: trimmed to the first 20 seconds, audio removed,
re-encoded to H.264. The demo GIF and annotated outputs are derived from it. The Commons 720p version this was cut
from is stored at 30 fps but repeats every sixth frame (25 fps footage); the sample keeps that as it
is. Counting is not affected.

## Licence notes

The code in this folder is AGPL-3.0, like the rest of the repository. The default model,
`yolo26n-seg.pt`, is downloaded from Ultralytics on first run and is not part of the
repository; Ultralytics publishes its pretrained models under AGPL-3.0 (or its Enterprise
licence). According to the
[Ultralytics segmentation docs](https://docs.ultralytics.com/tasks/segment/), the YOLO26
segmentation models are pretrained on the [COCO](https://cocodataset.org/) dataset. COCO's
[terms of use](https://cocodataset.org/#termsofuse) license the annotations under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) and state that the COCO Consortium
does not own the copyright of the images, whose use must abide by the Flickr Terms of Use.
Whether such terms reach weights trained on the data is not settled; check them for your use.
More in [Pretrained weights](../../README.md#pretrained-weights).
