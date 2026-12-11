<sub>[visionforge](../../README.md) › Traffic and roads</sub>

# Depth distance

Distance from one ordinary camera to every vehicle and person in view, the nearest object, and a
proximity alert when something comes closer than a threshold - no stereo camera, no lidar.

<p align="center"><img src="../../assets/depth-distance/demo.gif" alt="Depth distance demo"></p>

> [!NOTE]
> **Demo only - do not use it for safety decisions.** It runs a *nano* monocular depth model:
> on the sample its raw output is about 6 times too small, and even after scaling, vehicle
> distances come out 5-10 % too long beyond 70 m and 23-36 % too long for the nearest vehicles
> at 35-55 m (median errors, measured below).

| On the sample | Checked against | Time, CPU / GPU | Model |
|---|---|---|---|
| 27 vehicles; which of two is nearer: right for 97 % of pairs | true depths from the road markings | 40 s / 18 s | `yolo26n-seg.pt` 6.7 MB + `yolo26n-depth.pt` 13 MB |

**Pipeline:** instance segmentation (YOLO-seg) → multi-object tracking (ByteTrack) → a monocular
depth model (YOLO26n-depth) gives a depth value for every pixel → each object's distance is the
median depth inside its mask, with the mask's edge left out → scaled to metres with a scale
fitted from reference points of known distance → smoothed per object → near / mid / far bands
with hysteresis → alert events ([`logic.py`](logic.py)).

**Contents:** [Quickstart](#quickstart) · [Interactive app](#interactive-app) · [Configuration](#configuration) · [How it works](#how-it-works) · [Measured](#measured-on-the-sample-video) · [Limitations](#limitations) · [Sample video](#sample-video) · [Licence notes](#licence-notes)

## Quickstart

From the repository root, after `pip install -e .` (see the [main README](../../README.md)):

```bash
python projects/depth-distance/run.py
```

This processes the 20-second motorway clip that [vehicle-counting](../vehicle-counting) also
uses (it is not duplicated), downloading the two model checkpoints (6.7 MB and 13 MB) on first
run, and writes to `outputs/depth-distance/`:

| File | Content |
|---|---|
| `sample_annotated.mp4` | the video with masks coloured by distance band, `#id class distance` labels, the depth-map inset, the panel and a red frame during alerts |
| `sample_summary.json` | the depth settings used (checkpoint, input size, every N-th frame, device, the fitted scale and the raw depth at each reference point), the distance, band and alert settings, objects per class, the closest approach, every alert event (object, start, end, duration, minimum distance) and every object |
| `sample_summary.csv` | one row per object: `tracker_id,class,first_seen_s,last_seen_s,min_distance_m,mean_distance_m,closest_at_s,near_s,alerts` (`near_s`: time in the near band) |
| `sample_timeline.csv` | one row per frame: `time_s,nearest_id,nearest_class,nearest_distance,objects,near_objects,alerts_open` |

In the video, masks are coloured by band (red near, amber mid, green far, grey not measured yet)
and labelled `#12 car 63 m`; a `!` and a red frame mark open alerts. A panel shows the nearest
object, the number of objects in the near band and the alerts; an inset shows the depth map
(red near, blue far).

Without a scale the distance columns are called `*_raw` and hold raw model units.

Expected result on the sample (GPU; the CPU gives the same objects, see below):

```
tracker_id  class  first_seen_s  last_seen_s  min_distance_m  mean_distance_m  closest_at_s  near_s  alerts
----------  -----  ------------  -----------  --------------  ---------------  ------------  ------  ------
0             car          0.03         1.47            46.1             50.5          1.17    0.33       0
1             car          0.03         3.33            41.9             57.9          2.97     0.8       1
2             car          0.03         2.83            40.2             61.8          2.83    0.33       1
3             car          0.03          0.3            42.2             42.7           0.1     0.3       0
4             car          0.13         5.93            39.6             66.5          5.47    0.83       1
...
```

<details>
<summary>The other 22 objects of the table (ids 5 to 26)</summary>

```
tracker_id  class  first_seen_s  last_seen_s  min_distance_m  mean_distance_m  closest_at_s  near_s  alerts
----------  -----  ------------  -----------  --------------  ---------------  ------------  ------  ------
5             car          0.37         7.73            41.9             74.3          7.73    0.37       1
6             car          0.97         9.83            47.4             80.8          9.47     0.4       0
7             car          1.17          5.7            40.3             68.0          5.57     0.6       1
8             car          2.77        12.07            46.2             82.9         11.87    0.43       0
9             car           5.2         8.23            41.7             59.0           8.0    0.67       1
10            car           5.6         8.23            45.3             70.3          5.77    0.73       0
11            car          6.33         8.43            48.3             67.5          6.33     0.3       0
12            car          6.93        10.83            50.3             86.5          7.17     0.0       0
13            car           7.0        13.93            53.4             80.4         13.87     0.0       0
14            car           7.7        10.33            44.8             73.9           7.7    0.57       0
15            car          7.77        11.23            44.2             75.3          7.77    0.63       0
16            car          8.93         12.1            49.7             76.4          9.03     0.6       0
17            car         10.03        17.03            42.5             85.2         16.97    0.43       0
18            car         10.17        19.27            52.2             94.6         19.07     0.0       0
19            car         10.83        13.47            54.2             80.8         10.93     0.0       0
20          truck         12.23        16.87            42.4             86.6         16.87    0.33       0
21          truck         13.13        19.97            59.1             97.3         19.97     0.0       0
22            car         15.13        19.53            60.3             98.0         15.13     0.0       0
23          truck         16.03        19.97           105.1            129.9         19.93     0.0       0
24            car         16.73        19.97            83.1             98.2         19.97     0.0       0
25            car          19.3        19.97           103.8            107.6         19.97     0.0       0
26            car          19.6        19.97           165.6            167.4         19.67     0.0       0
```

</details>

Reading it: 27 vehicles (24 cars, 3 trucks), seen from about 40 to 170 m. Six alert events
(an estimated distance below 42 m), each 0-0.5 s long, all for cars at the bottom edge of the
picture just before they leave it; the closest approach is car #4 at 39.6 m. The camera is on a
bridge, so "closer than 42 m" means close to the camera, standing in for the robot or vehicle
that would carry it. **The bands (50 / 80 m) and the 42 m alert are demo values chosen for this
clip** - and because the model reads the nearest vehicles about 36 % too far, estimates below
42 m only occur at the very bottom of the picture, whose true distance is about 37 m.

## Interactive app

```bash
python projects/depth-distance/app.py
```

Opens a Gradio app (http://127.0.0.1:7860; set `GRADIO_SERVER_PORT` for another port). It starts
on the sample with its reference points. Pick the classes, the alert distance, the band
boundaries, how often the depth model runs and the confidence, then get the annotated video,
the per-object table, the alert events and the JSON/CSV files. The sample's reference points
belong to its camera; for your own video enter a scale (metres per model unit) if you have one,
or leave it at 0 to get raw model units - the thresholds are then in raw units too, and the
band/alert hysteresis is 4 % of the near boundary (as 2 m is of 50 m).

## Configuration

Everything lives in [`config.yaml`](config.yaml); the main keys:

| Key | Default | Meaning |
|---|---|---|
| `source` | `../../assets/vehicle-counting/sample.mp4` | input video (relative to the config file) |
| `output_dir` | `../../outputs/depth-distance` | where results are written |
| `model.weights` | `yolo26n-seg.pt` | segmentation checkpoint |
| `model.classes` | `[person, bicycle, car, motorcycle, bus, truck]` | COCO classes to keep |
| `model.confidence` | `0.3` | detection threshold |
| `model.device` | `auto` | GPU if usable, otherwise CPU |
| `depth.weights` | `yolo26n-depth.pt` | depth checkpoint |
| `depth.imgsz` | `[416, 736]` | depth network input, `[height, width]` or one number; the frame is resized to it without letterbox. `768` is the square size the weights were trained at |
| `depth.every` | `3` | run the depth model on every N-th frame and reuse the last map in between |
| `depth.device` | `null` | `null` = same as `model.device` |
| `depth.reference.points` | 4 lane-line dashes | image points (fractions of the frame) whose distance from the camera is known |
| `depth.reference.distances_m` | `[44.6, 62.4, 80.3, 98.2]` | their distances (depth along the camera axis) |
| `depth.reference.fit_seconds` | `2.0` | depth maps of the first 2 s fit the scale (median of distance / raw depth over points and maps); then it is fixed |
| `depth.scale` | `null` | metres per model unit, used when there is no `reference`; with neither, distances stay in raw model units and are not called metres |
| `distance.percentile` | `50` | which percentile of the depth inside a mask is the object's distance |
| `distance.edge_px` | `3` | mask border left out (it mixes object and background); a mask too small for that is used whole |
| `distance.min_pixels` | `20` | fewer valid depth pixels: no distance on that frame |
| `distance.smoothing_seconds` | `0.5` | running median per object |
| `distance.min_samples` | `5` | objects measured fewer times are left out of the results |
| `bands.near`, `bands.far` | `50`, `80` | near below 50, far from 80, mid in between (demo values for this camera) |
| `bands.hysteresis` | `2` | an object must pass a boundary by this much to change band; also used to close alerts. In metres here; when a run falls back to raw model units (`--uncalibrated`, another `--source`, or the app without a scale) it becomes the same share of the near boundary (4 %) unless `--hysteresis` is given |
| `alert.distance` | `42` | closer than this opens an alert event; `null` turns alerts off (demo value) |
| `alert.max_gap_seconds` | `0.5` | an object unseen for longer ends its alert at the time it was last seen |
| `inset.*`, `panel` | top-right, 25 % wide; top-left | depth-map inset and panel placement |
| `annotation.palette` | red, amber, green, grey | colours for near, mid, far, not measured yet |
| `tracker.*`, `annotation.*` | | other ByteTrack and drawing settings |

Command-line flags override the file:

```bash
python projects/depth-distance/run.py \
    --source my_video.mp4 \
    --scale 6.5 \
    --bands 10 25 --alert 8 \
    --every 5 \
    --device cpu \
    --set depth.imgsz=768 --set distance.percentile=25
```

`--scale` gives metres per model unit; `--uncalibrated` instead reports raw model units (with
`--hysteresis` for the band/alert hysteresis in those units, default 4 % of the near boundary);
`--set KEY=VALUE` overrides any other config key. On a `--source` other than the sample, the
sample's reference points are not used (they belong to its camera): without `--scale` the run
reports raw model units and says so. Run `python projects/depth-distance/run.py --help` for the
full list.

**Scaling another camera.** Find a few points on the ground at known distances from the camera
(measured on site, or from markings of known spacing as below), spread over the range you care
about, and put them in `depth.reference` - or run once with `--uncalibrated`, read the raw depth
of a known object in the JSON, and set `depth.scale` to metres / raw. The scale belongs to the
camera and lens; re-fit it when either changes.

## How it works

| Step | Code | Notes |
|---|---|---|
| Segment | [`core/models/yolo_seg.py`](../../core/models/yolo_seg.py) | Ultralytics YOLO26n-seg pretrained on COCO, vehicle classes and person. |
| Track | [`core/tracking.py`](../../core/tracking.py) | ByteTrack from Roboflow's `trackers` package, with a per-track class vote. |
| Depth | [`depth.py`](depth.py) | The project's own wrapper around `ultralytics.YOLO("yolo26n-depth.pt")`, loaded through `core.paths.resolve_weights` and `core.device.select_device`; `result.depth.data` is an `(H, W)` map at the frame's resolution. Injectable, so the tests use a fake. Runs on every `depth.every`-th frame. |
| Scale | [`logic.py`](logic.py) `ScaleFitter` | Median of `known distance / raw depth` (a 7 × 7 px median around each reference point) over the points and the depth maps of the first 2 s; a vehicle passing over one point does not move it. |
| Distance | [`logic.py`](logic.py) `mask_distance` | Median of the valid (finite, positive) depth inside the mask eroded by 3 px. Works on the object's box only, so it costs little per object. |
| Over time | [`logic.py`](logic.py) | `TrackSmoother` (0.5 s running median per object), `BandClassifier` (near / mid / far with 2 m hysteresis), `AlertMonitor` (events open below the alert distance, close 2 m beyond it or 0.5 s after the object was last seen), `nearest`, `ObjectLog` (first/last seen, minimum and mean distance, time of closest approach, time in the near band). All unit-tested on synthetic depth maps and masks in [`tests/test_depth_distance.py`](../../tests/test_depth_distance.py), plus end-to-end runs with a fake segmenter and a fake depth model. |
| Draw | [`pipeline.py`](pipeline.py) | masks coloured via `color_index`, labels with smart positioning, the inset (log depth, colour range fixed on the first map so it does not pulse), the panel, the alert frame. |

### The depth checkpoint

What was checked, and where:

- **Installed source** (`ultralytics` 8.4.231: `models/yolo/depth/predict.py`,
  `nn/modules/head.py` class `Depth`, `models/yolo/depth/calibrate.py`, `utils/metrics.py`
  `DepthMetrics`, `engine/results.py` `DepthMap`). The head predicts **log-depth** at a quarter
  of the input resolution, clamped to [-4, 5], and outputs `exp(cal_a · log d + cal_b)`. The
  predictor resizes the frame to `imgsz` *without* letterbox (`scale_fill`), and resizes the
  map back to the frame size (bilinear). `DepthMap` is documented as "meters".
- **The checkpoint itself** (`torch_load` of `weights/yolo26n-depth.pt`): saved with
  Ultralytics 8.4.56 on 2026-07-03, AGPL-3.0; trained 25 epochs at `imgsz=768` on an internal
  dataset file `depth-mega-v11-imagenet-u7.yaml` (not shipped with the package, which ships
  configs for KITTI, Virtual KITTI 2, NYU Depth V2, SUN RGB-D, ARKitScenes, Hypersim, DIODE and
  TartanAir); calibration `cal_a = 1`, `cal_b = -0.194` (all outputs multiplied by 0.82). With
  the clamp, outputs range from 0.015 to 122 units. Its stored validation metrics on that mix
  are δ1 0.578, abs_rel 0.26, RMSE 11.1 m - computed by the validator's default
  **median-aligned** protocol (each image's prediction is rescaled to the ground truth's median
  first), so they measure shape, not absolute scale.
- **Documentation** ([docs.ultralytics.com/tasks/depth](https://docs.ultralytics.com/tasks/depth/),
  read 2026-12-10): output in metres via a separate scale calibration; the released weights are
  calibrated on the pretraining validation mix of about 2.19 M indoor and outdoor images (the
  source datasets are not named); trained at 768 with images stretched to a square, predict at
  768 recommended; unbounded head of roughly 0.02-150 m. YOLO26n-depth on NYU Depth V2 (indoor,
  up to about 10 m): δ1 0.882 / abs_rel 0.109 / RMSE 0.414 m with test-time augmentation and
  least-squares alignment, δ1 0.783 single-scale with median alignment. The page itself says
  the released calibration was 4-46 % off on some cameras and recommends calibrating per camera.

So: the model aims at metric depth, but its absolute scale is a global calibration that need not
fit a given camera, and the published accuracy is scale-aligned. On this clip it does not fit.

## Measured on the sample video

600 frames, 1280×720, 30 fps, `yolo26n-seg.pt` on every frame and `yolo26n-depth.pt` at
416 × 736 on every 3rd frame, the default command end to end (decode + both models + tracking +
distances + drawing + H.264 encode):

| Hardware | Time | Speed |
|---|---|---|
| CPU - Intel Core i5-14600K | 40 s | 15.2 fps |
| GPU - NVIDIA RTX 5070 Ti | 18 s | 33.4 fps |

Both were measured in one session that ran every demo of the repository back to back on a
nearly idle machine: the six demos with earlier idle-machine timings came out within 6 % of them.

For scale: in that session `vehicle-counting` (the same segmentation model on the same clip,
no depth) took 26 s on the CPU and 14 s on the GPU, so the depth
model at 416 × 736 on every 3rd frame adds about 55 % on the CPU and 26 % on the GPU. With depth on
every frame the CPU would spend about three times as long in the depth model.

**CPU vs GPU.** The same 27 objects with the same classes, the same six alert events and the same
fitted scale (6.0325 / 6.0322 m per unit); minimum and mean distances differ by at most 0.1 m.

### Accuracy: the 54 m rectangle

There is no lidar for this clip, but there is a ruler on the road: the calibration rectangle of
[speed-estimation](../speed-estimation#how-the-sample-was-calibrated), 3.5 m wide and 54 m long,
read off the lane markings (German Autobahn lane line: 6 m dash + 12 m gap, so the near ends of
the dashes are 18 m apart). It gives the true depth of every point of the road:

- For a pinhole camera looking at a flat road, the depth of a road point along the camera axis
  is an *affine* function of its road coordinates, and the image-to-road homography of the
  rectangle gives that function up to one factor: how much the depth grows per metre along the
  road, the cosine of the angle between the road and the camera axis. **The camera's height and
  pitch do not enter.**
- That angle follows from the road's vanishing point, (860, 379) px, 221 px from the image
  centre: about 7° for the ~1,800 px focal length that speed-estimation derived, at most 12.5°
  for any focal length above 1,000 px (a field of view under 65°). So the factor is 0.976-1.0;
  0.9925 was used. Resulting depths: 44.6 m at the rectangle's near end, 98.2 m at its far end,
  about 37 m at the bottom of the picture (the camera is about 7 m above the road and nearly
  level). Calling camera-axis depth "distance" (as the depth datasets do) instead of the
  straight-line range changes these by under 3 % in this part of the picture.
- Assumptions: flat road, both carriageways in one plane (speed-estimation's independent check
  of the other carriageway's markings supports this within a few per cent); the marking
  standard; the principal point near the image centre. Together, the "true" depths are good to
  about ±3 %.

**1. Road points.** Raw model depth, median over the depth maps of the first 2 s, at the near ends
of four dashes of the lane line (the reference points in `config.yaml`):

| Dash | True depth | Raw model | Raw / true | After the fitted scale (× 6.03) |
|---|---|---|---|---|
| near end of the rectangle | 44.6 m | 8.42 | 0.189 | 50.8 m (+14 %) |
| + 18 m | 62.4 m | 10.61 | 0.170 | 64.0 m (+3 %) |
| + 36 m | 80.3 m | 12.98 | 0.162 | 78.3 m (-2 %) |
| + 54 m (far end) | 98.2 m | 15.29 | 0.156 | 92.3 m (-6 %) |

- **Scale error:** the raw output is 5.3 times too small at 45 m and 6.4 times at 98 m, and
  getting worse with distance. These "metres" are not metres on this camera. A plausible cause:
  the clip is zoomed in (about 40° wide) and the model judges distance partly from perspective
  cues learned on wider lenses.
- **Differences:** between the rectangle's ends the model's depth grows by 6.88 units for
  53.6 m of true depth - **7.8 times too small**. After the scale, 18 m dash periods measure
  13.3-14.3 m and the whole rectangle 41.5 m: lengths along the line of sight come out about
  23 % short. The depth map is compressed: near points read too far, far points too near.
- Beyond the dashes (same geometry, median of six frames across the clip), the scaled error goes
  from +28...+30 % at 38-40 m (the bottom of the picture) to -3...-9 % at 134 m, on both
  carriageways.

**2. Vehicles** (the number that matters here, and not used for the fit). For every tracked
vehicle on every frame, its distance as the pipeline computes it was compared with the true
depth of its ground contact point (bottom-centre of the box). The mask's median is a little
further away than that point - by about +1-2 % for a car seen from this height, more for a
long truck - so a few per cent of the errors below are expected. Vehicles whose box touches the
frame edge have no visible contact point and are left out. 3,000 measurements of 26 vehicles:

| True depth | Measurements | Median error | 10-90 % of errors | Median error in metres |
|---|---|---|---|---|
| 35-45 m | 365 | +36 % | +17 … +55 % | 14.6 m |
| 45-55 m | 436 | +23 % | +11 … +44 % | 11.8 m |
| 55-70 m | 630 | +16 % | +5 … +34 % | 10.1 m |
| 70-100 m | 1,038 | +10 % | -1 … +25 % | 8.5 m |
| 100-150 m | 504 | +5 % | -6 … +18 % | 7.4 m |

Cars alone: +33 % at 35-45 m, +9 % at 70-100 m, +3 % at 100-150 m. Trucks read further still
(+63 % at 35-45 m, +19 % at 70-100 m). Vehicles are compressed even more than the road (raw
depth grows like true depth to the power 0.78), so the scale fitted on the road leaves them
too far, most of all the nearest ones. **Ordering is right:** of all pairs of vehicles visible
at the same time whose true depths differ by more than 10 %, 99.4 % are in the right order
(97.2 % of all pairs).

Tried, depth on every frame, and not adopted: the square 768 input the weights were trained at
(errors within 0-5 points of 416 × 736, slightly worse near, about 1.7 times the CPU time); a
736 × 1280 input (5-9 points better from 70 m on, no better near, three times the pixels); a
power-law fit on the reference points instead of a plain scale (at 768: corrects the near
vehicles to +16 % but pushes 100-150 m to +30 %); the 25th percentile of the mask instead of
the median (2-5 points better at 768, settable with `distance.percentile`); no edge erosion or
6 px instead of 3 (differences under 0.5 points on this clip).

**3. Depth on every N-th frame.** Same video on the GPU, every frame vs every N-th (768 input,
per-object minimum and mean distance compared with depth on every frame; all 27 objects found in
every run):

| Depth every | Depth maps | Mean distance per object, largest change | Minimum distance per object, median / largest change |
|---|---|---|---|
| 1 | 600 | - | - |
| 2 | 300 | 0.6 % | 0.3 / 2.5 m |
| 3 | 200 | 1.5 % | 0.4 / 2.7 m |
| 5 | 120 | 2.8 % | 0.9 / 12.2 m |
| 10 | 60 | 3.6 % | 1.1 / 5.2 m |

The error against the road geometry hardly moves (median errors within 0-4 points up to every
10th frame). Every 3rd frame changes no object's mean by more than 1.5 % and cuts the depth cost
to a third; from every 5th frame single objects' minimum distances move by several metres. Hence
`every: 3`.

## Limitations

- **Not a safety system.** A nano monocular model, a scale fitted from four road points, and
  errors of tens of per cent for the nearest objects - exactly where an alert matters. Read the
  numbers as "roughly how far, and which is closer", not as measurements.
- **The scale belongs to the camera.** The sample's reference points are only valid for its
  camera. On another video, without reference points or a scale, the pipeline reports raw model
  units - which on this clip were 5-6 times too small to be called metres.
- **Compressed depth.** After a single scale, near objects read too far and far ones too near;
  the bias depends on the object (trucks worse than cars). A camera with a different lens or
  height will have a different pattern - measure it.
- **On a fixed camera with a known ground plane, geometry is better.** The road homography used
  to *check* this model (and by [speed-estimation](../speed-estimation)) gives the depth of the
  road to a few per cent; monocular depth earns its keep where there is no such calibration -
  a moving camera, objects off the ground plane, a scene without known markings.
- **Edges and small objects.** The depth map is computed at a quarter of 416 × 736 and upsampled,
  so a car 150 m away covers only a few depth cells; masks smaller than 20 pixels get no
  distance. Vehicles cut by the bottom of the frame are measured on their visible part.
- **The first 2 s fit the scale**; distances in that window may shift by a few per cent as the
  fit settles. A vehicle sitting on a reference point for the whole window would bias it.
- **Duplicated frames.** The sample repeats every sixth frame (25 fps footage stored at 30 fps);
  harmless for distances.
- Speed is bounded by two networks per frame (one every third frame) on the CPU, and by
  full-resolution mask handling and video encoding.

## Sample video

The clip of [vehicle-counting](../vehicle-counting), reused as is:
[“Motorway A40 - on bridge above the traffic”](https://commons.wikimedia.org/wiki/File:Motorway_A40_-_on_bridge_above_the_traffic.webm)
by Kathinka Engels / Sounds of Changes, via Wikimedia Commons, licensed
[CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) (the file page's licensing section; its
permission field reads "CC-BY 4.0"). Changes (made for vehicle-counting): trimmed to the first 20
seconds, audio removed, re-encoded to H.264. The demo GIF and the annotated outputs are derived
from it.

## Licence notes

The code in this folder is AGPL-3.0, like the rest of the repository. Neither model is part of
the repository: both are downloaded from Ultralytics on first run, and Ultralytics publishes its
pretrained models under AGPL-3.0 (or its Enterprise licence).

- `yolo26n-seg.pt`: according to the
  [Ultralytics segmentation docs](https://docs.ultralytics.com/tasks/segment/), the YOLO26
  segmentation models are pretrained on the [COCO](https://cocodataset.org/) dataset. COCO's
  [terms of use](https://cocodataset.org/#termsofuse) license the annotations under
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) and state that the COCO Consortium
  does not own the copyright of the images, whose use must abide by the Flickr Terms of Use.
  Whether such terms reach weights trained on the data is not settled; check them for your use.
- `yolo26n-depth.pt`: its own metadata says AGPL-3.0; the datasets it was trained on are not
  named (see [The depth checkpoint](#the-depth-checkpoint)).

More in [Pretrained weights](../../README.md#pretrained-weights).
