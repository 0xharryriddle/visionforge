<sub>[visionforge](../../README.md) › Traffic and roads</sub>

# Parking occupancy

Tell, frame by frame, which parking bays of a fixed camera are free and which are occupied.

<p align="center"><img src="../../assets/parking-occupancy/demo.gif" alt="Parking occupancy demo"></p>

| On the sample | Checked against | Time, CPU / GPU | Model |
|---|---|---|---|
| 15 of 19 bays occupied, one car leaves: 14 of 19 | every bay checked by eye across the clip | 42 s / 29 s | `yolo26n-seg.pt`, 6.7 MB |

**Pipeline:** instance segmentation (YOLO-seg) → per-bay coverage by vehicle masks, gated by
where each vehicle stands → hysteresis and debounce over time. Each bay is drawn green (free) or
red (occupied) with its id, vehicle masks are drawn faintly in blue, and a panel shows
`free / occupied / total`.

**Contents:** [Quickstart](#quickstart) · [Interactive app](#interactive-app) · [Configuration](#configuration) · [How it works](#how-it-works) · [Measured](#measured-on-the-sample-video) · [Limitations](#limitations) · [Sample video](#sample-video) · [Licence notes](#licence-notes)

## Quickstart

From the repository root, after `pip install -e .` (see the [main README](../../README.md)):

```bash
python projects/parking-occupancy/run.py
```

This processes the bundled 20-second sample, downloading the model weights (6.7 MB) on first run,
and writes to `outputs/parking-occupancy/`:

| File | Content |
|---|---|
| `sample_annotated.mp4` | the video with the bays (green/red, with ids), faint vehicle masks and a live panel |
| `sample_summary.json` | per bay: share of the clip occupied, initial and final state, number of state changes; every state change (frame, time, bay, new state); the free count once per second |
| `sample_summary.csv` | one row per bay plus a `TOTAL` row: `slot,initial,final,changes,occupied_ratio` |

Expected result on the sample (identical on CPU and GPU):

```
slot          initial           final  changes  occupied_ratio
-----  --------------  --------------  -------  --------------
A1           occupied        occupied        0             1.0
A2           occupied            free        1           0.497
A3           occupied        occupied        0             1.0
A4           occupied        occupied        0             1.0
A5           occupied        occupied        0             1.0
A6               free            free        0             0.0
A7           occupied        occupied        0             1.0
B1           occupied        occupied        0             1.0
B2           occupied        occupied        0             1.0
B3           occupied        occupied        0             1.0
B4           occupied        occupied        0             1.0
B5           occupied        occupied        0             1.0
B6               free            free        0             0.0
B7           occupied        occupied        0             1.0
B8           occupied        occupied        0             1.0
B9           occupied        occupied        0             1.0
B10              free            free        0             0.0
B11              free            free        0             0.0
B12          occupied        occupied        0             1.0
TOTAL  15/19 occupied  14/19 occupied        1           0.763
...
final   5 free / 14 occupied of 19 slots, 1 state change(s)
```

The one change is real: the white convertible in bay A2 backs out and drives away; A2 turns
free at 9.9 s, about a second after the car has cleared the bay.

## Interactive app

```bash
python projects/parking-occupancy/app.py
```

Opens a Gradio app (http://127.0.0.1:7860; set `GRADIO_SERVER_PORT` for another port) with the sample already loaded and its 19 bays in an
editable YAML box. Click **Check occupancy** to get the annotated video, the per-bay table, a
plot of the free count over time and the JSON/CSV files. To try another camera, upload a video
and edit the bays (YAML or JSON, coordinates as fractions of the frame); the preview redraws them
on the first frame as you type, optionally over a coordinate grid, and reports any mistake.

## Configuration

Everything lives in [`config.yaml`](config.yaml); the main keys:

| Key | Default | Meaning |
|---|---|---|
| `source` | `../../assets/parking-occupancy/sample.mp4` | input video (relative to the config file) |
| `output_dir` | `../../outputs/parking-occupancy` | where results are written |
| `slots` | 19 bays of the sample | `{name, points, units}` per bay: its painted outline, 0-1 coordinates by default |
| `model.weights` | `yolo26n-seg.pt` | checkpoint; `yolo26s-seg.pt`, `yolo26m-seg.pt` … trade speed for accuracy |
| `model.confidence` | `0.1` | detection threshold (low on purpose, see below) |
| `model.classes` | `[car, motorcycle, bus, truck]` | COCO classes that can occupy a bay |
| `model.device` | `auto` | GPU if usable, otherwise CPU |
| `occupancy.occupied_coverage` | `0.2` | share of a free bay's outline that vehicle masks must cover to count as occupied |
| `occupancy.free_coverage` | `0.1` | an occupied bay is released only below this share (hysteresis) |
| `occupancy.occupy_seconds` | `2.0` | net seconds of "occupied" evidence before free → occupied |
| `occupancy.release_seconds` | `1.0` | net seconds of "free" evidence before occupied → free |
| `occupancy.anchor` | `bottom_center` | box point that must lie in a bay for the vehicle to occupy it (`null` disables the rule) |
| `occupancy.anchor_tolerance` | `0.02` | how far outside the outline that point may be, as a fraction of the frame height |
| `occupancy.exclusive` | `true` | a vehicle counts for one bay only, the one it covers most |
| `occupancy.timeline_seconds` | `1.0` | interval of the free-count time series in the JSON |
| `annotation.show_masks`, `annotation.mask_opacity` | `true`, `0.35` | the faint vehicle masks |

### Adapting the bays to your camera

The bay layout belongs to one camera, so a new camera needs new polygons. The easy way is to
click them:

```bash
python -m core.draw --project parking-occupancy
```

This opens a page with the 19 bays of `config.yaml` on a frame of the sample; upload a video
from your camera, then click the four corners of a bay's painted outline to replace it, add it
as a new bay or remove one. The result comes as a YAML block for `config.yaml`, a `--set` flag
or a whole config file for `run.py --config`.

Without the page: draw a coordinate grid over a frame of your video, read off the four corners
of each bay's painted outline, write them to a file and check them:

```bash
python projects/parking-occupancy/preview_slots.py --source my.mp4 --grid --no-slots
# -> outputs/parking-occupancy/my_slots.jpg: the first frame with a 0.05 grid
python projects/parking-occupancy/preview_slots.py --source my.mp4 --slots my_slots.yaml
python projects/parking-occupancy/run.py --source my.mp4 --slots my_slots.yaml
```

```yaml
# my_slots.yaml - a list of bays (or a whole config file with a "slots:" key; JSON works too)
- {name: P1, points: [[0.10, 0.60], [0.20, 0.60], [0.18, 0.80], [0.05, 0.80]]}
- {name: P2, points: [[0.20, 0.60], [0.30, 0.60], [0.31, 0.80], [0.18, 0.80]]}
```

Use `units: pixel` on a bay to give pixel coordinates instead. Leave out bays that are mostly
hidden behind other cars; the sample does the same.

### Command-line overrides

```bash
python projects/parking-occupancy/run.py \
    --source my_video.mp4 \
    --slots my_slots.yaml \
    --conf 0.2 \
    --model yolo26s-seg.pt \
    --device cpu \
    --set occupancy.occupy_seconds=3      # any other config key
```

Run `python projects/parking-occupancy/run.py --help` for the full list.

## How it works

| Step | Code | Notes |
|---|---|---|
| Segment | [`core/models/yolo_seg.py`](../../core/models/yolo_seg.py) | Ultralytics YOLO26-seg pretrained on COCO, filtered to vehicle classes. |
| Cover | [`logic.py`](logic.py) `coverage_matrix` | For every (vehicle, bay) pair, the share of the bay's outline covered by the vehicle's mask (its box if a backend gives no masks). Each bay is rasterised once; only its bounding box is compared. |
| Gate | [`logic.py`](logic.py) `anchor_matrix`, `slot_scores` | A vehicle may only occupy the bay that contains the bottom-centre of its box, and only one bay (the one it covers most). |
| Smooth | [`logic.py`](logic.py) `OccupancyMonitor` | Hysteresis on the score, then a leaky evidence counter per bay; also keeps the statistics, events and time series. |
| Draw | [`pipeline.py`](pipeline.py) | faint masks, green/red bays with id tags, the `free / occupied / total` panel ([`core/annotate.py`](../../core/annotate.py)). |

**Why coverage plus an anchor point.** The camera looks down at the car park at an angle, so a
car's body is drawn well above the ground it stands on and hides part of the bays behind and
beside it. Coverage alone fails both ways on the sample: a car parked in the next row (not
configured) covers 16-20 % of the front-row bays in front of it, while a correctly parked SUV in
the middle row covers only 25-32 % of its own long painted bay. The bottom-centre of a vehicle's
box is roughly where its bumper meets the ground, and it separates the two cases cleanly: 60-70
pixels outside the bay for the spill-over, 1-33 pixels inside for every parked car. Coverage is
kept on top of the anchor rule because it says *how much* of the bay is taken: a car merely
nosing past the bay's edge in the aisle covers little of it.

**Why smoothing.** The raw per-frame decision uses two thresholds (occupied at ≥ 20 % coverage,
released below 10 %), so a parked car partly hidden for a moment by a car driving past stays
occupied. A bay then flips only after `occupy_seconds` (2 s) or `release_seconds` (1 s) of net
evidence: each disagreeing frame adds one, each agreeing frame takes one away. A car driving
across a free bay for less than 2 s never occupies it; a detection missed now and then never
frees an occupied one; and because the counter leaks instead of resetting, a parked car the model
sees only two frames out of three still ends up occupied. The price is latency: state changes
are reported 1-2 s after they happen.

**No tracking.** Occupancy only depends on how much of each bay is covered, frame after frame;
vehicle identities would add nothing, so the tracker is not used.

**Why such a low confidence threshold.** The middle-row cars are small (about 100 pixels wide) and
the nano model scores several of them only 0.2-0.3 (the black pickup in B1 about 0.2). At the
usual 0.25-0.3 they flicker in and out. False detections are harmless here: they would have to
stand inside a bay and cover a fifth of it for 2 seconds.

## Measured on the sample video

600 frames, 1280×720, 30 fps, `yolo26n-seg.pt`, the default command end to end (decode +
inference + scoring + drawing + H.264 encode), on an otherwise idle machine:

| Hardware | Time | Speed |
|---|---|---|
| CPU - Intel Core i5-14600K | 42 s | 14.2 fps |
| GPU - NVIDIA RTX 5070 Ti | 29 s | 20.7 fps |

Bay scoring and smoothing take about 3 ms per frame; the rest is the model (including upsampling
every mask to full resolution), drawing and encoding.

**Accuracy check.** Every bay was checked by eye on frames across the clip: the 15 occupied and
4 free bays at the start are right, A2 frees up when the convertible leaves, and nothing else
changes (B4 stays occupied while the leaving car passes in front of it, although its score drops
for a few frames). With the same settings, `yolo26m-seg.pt` produces the same table (A2 frees
half a second later). The largest model, `yolo26x-seg.pt`, is *worse* here: it misses the
black car in B4 in about 90 % of the frames even at confidence 0.1, so it reports B4 as free
(14 → 13 occupied); at 0.25 it also loses B1 and B2. On this footage the nano model at a low
threshold is the more reliable choice.

## Limitations

- The bays are hand-drawn for one camera position. If the camera moves (PTZ, wind) the
  polygons no longer match; redraw them with `core.draw` or `preview_slots.py`.
- Thresholds are tuned for an elevated, oblique view. From straight above, coverage alone
  works and higher thresholds (around 0.4) are safer; from low angles bays hide behind cars and
  should be left out.
- A vehicle whose box bottom falls in the wrong bay - a long vehicle seen strongly from the side,
  or two cars merged into one mask - can mark the neighbouring bay instead. `anchor_tolerance`
  and `exclusive` control this.
- Only the 19 bays with a clear view are configured. The far half of the middle double row and
  the rows further back are too small and too hidden for the nano model at 640 px input.
- State changes are reported 1-2 s late by design (the debounce). A car that parks and leaves
  within 2 s is never counted.
- Night, rain and snow-covered cars were not tested.

## Sample video

["BLK-HDPTZ12 Security Camera Parking Lot Surveillance Video"](https://commons.wikimedia.org/wiki/File:BLK-HDPTZ12_Security_Camera_Parking_Lot_Surveillance_Video.webm)
by Supercircuits, via Wikimedia Commons, where it is marked **public domain** with the
`PD-automated` template (footage produced by an automated camera, ineligible for copyright in
its country of origin; the template itself notes that most jurisdictions have no clear precedent
on such works). Originally published on YouTube on 23 October 2012. Changes: cut to 20 seconds
(4:46-5:06 of the original, a stretch where the camera does not move), audio removed, scaled to
1280×720, re-encoded to H.264. The demo GIF and annotated outputs are derived from it.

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
