<sub>[visionforge](../../README.md) › Traffic and roads</sub>

# Aerial counting

Count vehicles, ships or planes in drone footage shot looking straight down, with rotated boxes,
and report what a survey needs: how many of each class, how big they are and which way they
point.

<p align="center"><img src="../../assets/aerial-counting/demo.gif" alt="Aerial counting demo"></p>

| On the sample | Checked against | Time, CPU / GPU | Model |
|---|---|---|---|
| 44 objects (38 small, 6 large vehicles) | every track checked by eye: 43 vehicles and a sign | 43 s / 11 s | `yolo26n-obb.pt` at 1024 px, 6 MB |

**Pipeline:** oriented-box detection (YOLO26-OBB, trained on the DOTA aerial dataset) →
multi-object tracking (ByteTrack) → counts per class by three rules, plus length, width and
heading of every object, worked out from its four corners.

**Contents:** [Quickstart](#quickstart) · [Which count to read](#which-count-to-read) · [Interactive app](#interactive-app) · [Configuration](#configuration) · [How it works](#how-it-works) · [Measured](#measured-on-the-sample-video) · [Limitations](#limitations) · [Sample video](#sample-video) · [Licence notes](#licence-notes)

## Quickstart

From the repository root, after `pip install -e .` (see the [main README](../../README.md)):

```bash
python projects/aerial-counting/run.py
```

This processes the bundled 15-second sample (a drone hovering above a Mexico City crossroads),
downloading the model weights (6 MB) on first run, and writes to `outputs/aerial-counting/`:

| File | Content |
|---|---|
| `sample_annotated.mp4` | the video with rotated boxes coloured by class, track ids, a count panel and a colour key |
| `sample_summary.json` | counts per class by each rule, heading histogram and alignment, size statistics, area covered, all settings |
| `sample_summary.csv` | one row per class: `class,unique,median_in_view,peak_in_view,median_length_px,median_width_px` (plus `_m` columns with a ground sample distance, `crossed` with a line) |
| `sample_objects.csv` | one row per object: `id,class,first_seen_s,last_seen_s,frames,length_px,width_px,heading_deg,travelled_px` |
| `sample_frames.csv` | one row per frame: time, count per class, % of the frame covered by objects |
| `sample_headings.png` | the heading histogram as a rose (drawn with OpenCV) |

Expected result on the sample (identical counts on CPU and GPU):

```
class          unique  median_in_view  peak_in_view  median_length_px  median_width_px
-------------  ------  --------------  ------------  ----------------  ---------------
large vehicle       6             5.0             6              43.8             17.6
small vehicle      38            25.0            28              37.2             15.8
TOTAL              44            30.0            32              37.8             15.9
```

Headings on the sample: 35 of the 44 objects lie between 120° and 165° (the main avenue, which
runs from top left to bottom right) and 9 between 15° and 60° (the cross street). Mean axis 151°,
alignment 0.61 (1 would mean all parallel).

## Which count to read

| Camera | Read | Why |
|---|---|---|
| fixed or hovering (`counting.camera: fixed`, the default) | **unique** - distinct tracks seen for at least `min_track_frames` (15 frames = 0.5 s) | each object stays in view under one id, and the 0.5 s minimum drops one-off false detections |
| moving survey flight (`camera: moving`) | **median in view** per frame (and the peak) | objects leave and come back, ids break, so `unique` over-counts; the median shrugs off frames where the model blinks |

Both are always computed. The headline is stored in the JSON (`headline`, `dependable`). For
traffic seen by a fixed camera, an optional counting line (off by default) also counts each
vehicle once when its centre crosses it.

**Heading** is an axis, not a direction: a box cannot tell a car's front from its back, so it is
given modulo 180°, counter-clockwise on screen from the image's horizontal (0° = left-right,
90° = up-down, 45° = rising to the right). An object's heading is the circular mean of its
per-frame headings (doubled-angle mean, so 178° and 2° average to 0°, not 90°). A box whose
length / width is under `min_aspect` (1.15) is too square for its long side to mean anything; it
gets no heading instead of one that flips between two perpendicular values.

## Interactive app

```bash
python projects/aerial-counting/app.py
```

Opens a Gradio app (http://127.0.0.1:7860; set `GRADIO_SERVER_PORT` for another port): upload a
video or click the sample, tick the DOTA classes to count, set the confidence, the camera type
and, if known, the ground sample distance, optionally place a counting line, then get the
annotated video, the table, the heading rose and all the files.

## Configuration

Everything lives in [`config.yaml`](config.yaml); the main keys:

| Key | Default | Meaning |
|---|---|---|
| `source` | `../../assets/aerial-counting/sample.mp4` | input video (relative to the config file) |
| `output_dir` | `../../outputs/aerial-counting` | where results are written |
| `model.backend` | `yolo-obb` | this project's backend ([`backend.py`](backend.py)) |
| `model.weights` | `yolo26n-obb.pt` | checkpoint; `yolo26s-obb.pt`, `yolo26m-obb.pt` … trade speed for accuracy |
| `model.imgsz` | `1024` | inference size; the DOTA checkpoints were trained at 1024 |
| `model.confidence` | `0.25` | detection threshold |
| `model.duplicate_iou` | `0.5` | one object reported under two classes is kept once (rotated-box IoU) |
| `model.classes` | `[small vehicle, large vehicle]` | any of the 15 DOTA v1 classes, e.g. `[ship]` for a marina |
| `model.device` | `auto` | GPU if usable, otherwise CPU |
| `counting.camera` | `fixed` | `fixed`: headline is unique objects; `moving`: median in view |
| `counting.min_track_frames` | `15` | frames a track needs before it counts as an object |
| `line` | `null` | optional counting line, e.g. `{start: [0.3, 0.2], end: [0.3, 0.95]}` |
| `survey.metres_per_pixel` | `null` | ground sample distance; when set, sizes are also given in metres |
| `survey.heading_bins` | `12` | sectors of the 0-180° histogram (15° each) |
| `survey.min_aspect` | `1.15` | squarer boxes get no heading |
| `survey.chart` | `true` | write the heading rose PNG |
| `tracker.*` | | ByteTrack settings (`lost_track_buffer: 60` keeps a parked car's id through 2 s of missed detections) |

Command-line flags override the file:

```bash
python projects/aerial-counting/run.py \
    --source marina.mp4 \
    --classes ship \
    --camera moving \
    --metres-per-pixel 0.05 \
    --line 0.3 0.2 0.3 0.95 \
    --conf 0.3 \
    --set tracker.lost_track_buffer=90     # any other config key
```

Run `python projects/aerial-counting/run.py --help` for the full list.

**Metres.** The ground sample distance depends on the drone's height and camera; for a drone
looking straight down it is `height × sensor width / (focal length × image width)`. Without it,
a known object gives a rough value: the sample's cars have a median length of 37 px, so about
0.12 m per pixel if they average 4.5 m. That is an estimate from the cars themselves, which is
why `metres_per_pixel` is not set by default.

## How it works

| Step | Code | Notes |
|---|---|---|
| Detect | [`backend.py`](backend.py) | Registers `model.backend: yolo-obb` with `core.models` from this folder, as a subclass of the `yolo-seg` backend. Returns boxes without masks: the upright envelope in `xyxy`, the four rotated corners in `detections.data["xyxyxyxy"]` (supervision's `ORIENTED_BOX_COORDINATES`). YOLO26 checkpoints are end-to-end, so Ultralytics runs no NMS on them (`model.iou` has no effect) and the same car sometimes comes out as both "small vehicle" and "large vehicle"; a class-agnostic filter on the *rotated* boxes keeps one. Upright boxes would not do: two cars parked diagonally side by side have heavily overlapping envelopes. |
| Track | [`core/tracking.py`](../../core/tracking.py) | ByteTrack on the upright envelopes, with a confidence-weighted class vote per track. The corner arrays ride along in `detections.data` and stay with their own object (unit-tested). |
| Measure | [`logic.py`](logic.py) | Length and width from the mean of opposite sides, whatever the corner order; heading of the long side modulo 180°; doubled-angle circular mean and alignment; heading histogram; size statistics; union of the boxes as a share of the frame. Model-free and unit-tested. |
| Count | [`logic.py`](logic.py), [`core/counting.py`](../../core/counting.py) | `SurveyTally` keeps per-frame counts per class and one record per track; `LineCounter` for the optional line. |
| Draw | [`pipeline.py`](pipeline.py), [`chart.py`](chart.py) | `supervision.OrientedBoxAnnotator` coloured by class (a fixed colour per DOTA class), id labels, the `core` count panel and a colour key, top right; the heading rose with OpenCV. |

**The checkpoint.** `yolo26n-obb.pt` is Ultralytics' YOLO26 nano for oriented boxes (2.4 M
parameters), trained on [DOTA v1](https://captain-whu.github.io/DOTA/) - aerial and satellite
images taken straight down - at 1024 px. Its 15 classes: plane, ship, storage tank, baseball
diamond, tennis court, basketball court, ground track field, harbor, bridge, large vehicle,
small vehicle, helicopter, roundabout, soccer ball field, swimming pool. Ultralytics reports
78.9 mAP50 and 52.4 mAP50-95 on DOTA v1 for it. Ultralytics' own predictions are not
canonicalised (the reported width may be smaller than the height, the angle may fall outside
its training range), which is why this project derives length, width and heading from the four
corners instead of from `xywhr`. Source: the
[Ultralytics OBB task documentation](https://docs.ultralytics.com/tasks/obb/).

## Measured on the sample video

450 frames, 1280×720, 30 fps, `yolo26n-obb.pt` at 1024 px, the default command end to end
(decode + inference + tracking + drawing + H.264 encode):

| Hardware | Time | Speed |
|---|---|---|
| CPU - Intel Core i5-14600K | 43 s | 10.5 fps |
| GPU - NVIDIA RTX 5070 Ti | 11 s | 40.8 fps |

Both were measured in one session that ran every demo of the repository back to back on a
nearly idle machine: the six demos with earlier idle-machine timings came out within 6 % of them.

**Accuracy, checked by eye.** Ground truth was counted on four frames, on 2× crops of the video
and, where in doubt, of the 1080p original: every car, taxi, van, bus or truck at least half in
view (motorcycles and market tents left out). Every box drawn was then classed as a real
vehicle or a false detection.

| Frame (time) | Vehicles in view | Found | Missed | False |
|---|---|---|---|---|
| 30 (1.0 s) | 30 | 27 | 3 | 1 |
| 150 (5.0 s) | 30 | 29 | 1 | 1 |
| 300 (10.0 s) | 30 | 30 | 0 | 1 |
| 420 (14.0 s) | 29 | 27 | 2 | 1 |

- The one false detection is always the same object: a blue sign on a building wall (bottom
  right, id 27), detected as a small vehicle with confidence 0.23-0.48 - the same range as the
  weakest real cars, so no threshold removes it.
- Misses are short: a car not yet confirmed by the tracker, a parked car dropped for a few
  frames, two white cars that the model scores at only 0.09-0.14 while they cross the junction
  (`yolo26s-obb.pt` misses them too). All of them are counted as unique objects anyway, from
  the frames where they are found.
- **Unique objects:** each of the 44 tracks was checked on crops of its first and last sighting:
  43 distinct real vehicles plus the sign, no vehicle counted twice, no id swapped between two
  vehicles. By class, the truth is 4 large vehicles (2 buses, 2 white panel vans) and 39 small
  ones; the model reports 6 and 38, because 2 cars are voted "large vehicle" and the sign is a
  "small vehicle". DOTA separates the two classes partly by size, and these were a pickup-sized
  white car and a taxi.
- Boxes sit on the vehicles with their orientation, including diagonal ones (checked on frames
  at 10 %, 50 % and 90 % of the output).
- `yolo26s-obb.pt` (21 MB) on the same clip: 46 unique, median 29 in view, 2.5 times slower;
  no better on the cases above, so the nano model stays the default.

## Limitations

- **The camera has to look straight down, or nearly.** The model learnt from overhead imagery;
  on oblique drone shots (a harbour filmed at 45°) and on ground-level traffic video it finds
  almost nothing. Several harbour clips were tried for this demo and dropped for that reason.
- Objects must be large enough: cars here are about 37 × 16 px in a 1280×720 frame. Much higher
  flights need a bigger model, a larger `imgsz`, or slicing the frame into tiles.
- "Large" versus "small vehicle" is a fuzzy, partly size-based split; big cars and vans land on
  either side. Read the total, or merge the two classes, when that distinction does not matter.
- Persistent look-alikes (a sign, a roof feature) are counted as objects for as long as they are
  detected; check the per-object CSV for objects that never move (`travelled_px` near 0) in odd
  places.
- Heading is an axis (mod 180°): the model gives no front or back. Size in metres is only as
  good as the ground sample distance given.
- An id switch in the tracker (long occlusion, dense queues) can count a vehicle twice; on a
  moving drone, read the median in view instead of unique.

## Sample video

[“Cruce de Avenida Chapultepec y avenida Balderas”](https://commons.wikimedia.org/wiki/File:Cruce_de_Avenida_Chapultepec_y_avenida_Balderas.webm)
by [ProtoplasmaKid](https://commons.wikimedia.org/wiki/User:ProtoplasmaKid), via Wikimedia
Commons, licensed [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) (own work; the
file page's licensing section reads `{{self|cc-by-sa-4.0}}`, the permission field is empty and
there is no warning template; the drone was funded by a Wikimedia México grant). Changes: cut
from the Commons 1080p version to 15 seconds starting at 0:10, scaled to 1280×720, audio
removed, re-encoded to H.264. The demo GIF and annotated outputs are derived from it and are
shared under the same licence.

## Licence notes

The code in this folder is AGPL-3.0 like the rest of the repository, and the weights,
`yolo26n-obb.pt`, are downloaded from Ultralytics on first run (they are not part of the
repository); Ultralytics publishes its pretrained models under AGPL-3.0. They were trained on
DOTA v1, whose images and annotations may be used for academic purposes only - commercial use is
prohibited. Ultralytics' documentation (the
[OBB task page](https://docs.ultralytics.com/tasks/obb/) and its
[DOTA dataset page](https://docs.ultralytics.com/datasets/obb/dota-v2/)) says Ultralytics
reads that restriction as applying to the dataset, not to weights trained on it, and asks you to
review the [DOTA terms](https://captain-whu.github.io/DOTA/dataset.html) for your own use. That
is Ultralytics' reading, not a statement by the dataset's authors: for anything commercial,
check the terms yourself or train on data you are allowed to use. More in
[Pretrained weights](../../README.md#pretrained-weights).
