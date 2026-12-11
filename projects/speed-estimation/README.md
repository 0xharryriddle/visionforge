<sub>[visionforge](../../README.md) › Traffic and roads</sub>

# Speed estimation

Estimate the speed of every vehicle in km/h from a fixed camera, split by direction and class,
and flag vehicles above a speed threshold.

<p align="center"><img src="../../assets/speed-estimation/demo.gif" alt="Speed estimation demo"></p>

| On the sample | Checked against | Time, CPU / GPU | Model |
|---|---|---|---|
| 23 vehicles; cars 107 km/h free-flowing, 41 km/h queued | 6 vehicles timed by hand: within 2.2 % | 28 s / 17 s | `yolo26n-seg.pt`, 6.7 MB |

**Pipeline:** instance segmentation (YOLO-seg) → multi-object tracking (ByteTrack) → each
vehicle's ground contact point (bottom-centre of its box) mapped from the image to metres on the
road with a perspective transform → speed from the distance travelled over a sliding 1-second
window, smoothed with a running median ([`logic.py`](logic.py)). The transform comes from a
rectangle on the road whose real size is known; on the sample it is read off the lane markings.

**Contents:** [Quickstart](#quickstart) · [Interactive app](#interactive-app) · [Configuration](#configuration) · [How it works](#how-it-works) · [Measured](#measured-on-the-sample-video) · [Limitations](#limitations) · [Sample video](#sample-video) · [Licence notes](#licence-notes)

## Quickstart

From the repository root, after `pip install -e .` (see the [main README](../../README.md)):

```bash
python projects/speed-estimation/run.py
```

This processes the 20-second motorway clip that [vehicle-counting](../vehicle-counting) also
uses (it is not duplicated), downloading the model weights (6.7 MB) on first run, and writes to
`outputs/speed-estimation/`:

| File | Content |
|---|---|
| `sample_annotated.mp4` | the video with the calibration rectangle, the measurement zone, masks coloured by state, `#id speed` labels, a dot on each mapped contact point and a live panel |
| `sample_summary.json` | settings, the calibration used (points, size, image-to-road homography), per-direction and per-class statistics, a 10 km/h speed histogram (overall and per direction), and every measured vehicle |
| `sample_summary.csv` | one row per direction and class, plus an `all` row per direction: `direction,class,vehicles,mean_kmh,median_kmh,min_kmh,max_kmh,over_limit` (statistics over the vehicles' mean speeds) |
| `sample_vehicles.csv` | one row per vehicle: `tracker_id,class,direction,mean_kmh,median_kmh,max_kmh,frames_observed,samples_used,first_time_s,last_time_s,distance_m,over_limit` |

In the video, each vehicle is coloured by state (grey: not measured yet, blue: driving away,
green: driving towards the camera, red: above the threshold) and labelled with its running mean
speed (`#12 113 km/h`); the panel shows, per direction, how many vehicles have been measured and
their mean and highest speed.

Expected result on the sample (CPU and GPU give the same vehicles; a few speeds differ by
0.1 km/h):

```
direction  class  vehicles  mean_kmh  median_kmh  min_kmh  max_kmh  over_limit
---------  -----  --------  --------  ----------  -------  -------  ----------
away         car         8     107.0       108.6     98.8    114.5           4
away         all         8     107.0       108.6     98.8    114.5           4
towards      car        12      41.3        39.8     33.5     53.4           0
towards    truck         3      52.8        49.5     48.6     60.4           0
towards      all        15      43.6        42.0     33.5     60.4           0
```

Reading it: on the carriageway going away from the camera traffic flows freely at 99-115 km/h;
the carriageway coming towards the camera is a dense queue moving at 33-60 km/h (the clip's
description says it was recorded on a Friday afternoon, the busiest time on that road). Four cars are above the 110 km/h
threshold - three of them by less than 3 km/h, which is within the measurement uncertainty (see
below). **110 km/h is an arbitrary demo threshold, not the legal limit of this road**, and
`over_limit` only means "above the configured threshold".

## Interactive app

```bash
python projects/speed-estimation/app.py
```

Opens a Gradio app (http://127.0.0.1:7860; set `GRADIO_SERVER_PORT` for another port). A
calibration belongs to a camera, so it starts on the sample with the calibration of
`config.yaml`, previewed on the first frame with the corners numbered. Upload your own video,
enter the four corners of a known rectangle on its road and its real size (*Preview
calibration* redraws it), set the threshold, model and confidence, then get the annotated
video, the per-direction table, the per-vehicle table and the JSON/CSV files. The measurement
zone of `config.yaml` is only used for the sample; other videos are measured everywhere.

## Configuration

Everything lives in [`config.yaml`](config.yaml); the main keys:

| Key | Default | Meaning |
|---|---|---|
| `source` | `../../assets/vehicle-counting/sample.mp4` | input video (relative to the config file) |
| `output_dir` | `../../outputs/speed-estimation` | where results are written |
| `model.weights` | `yolo26n-seg.pt` | checkpoint; `yolo26s-seg.pt`, `yolo26m-seg.pt` … trade speed for accuracy |
| `model.confidence` | `0.3` | detection threshold |
| `model.classes` | `[car, motorcycle, bus, truck]` | COCO classes to keep |
| `model.device` | `auto` | GPU if usable, otherwise CPU |
| `calibration.points` | see file | the 4 image corners of a rectangle on the road, in order around it: near end (2 corners), then far end (2 corners); fractions of the frame |
| `calibration.units` | `relative` | `pixel` to give pixel coordinates |
| `calibration.width_m` | `3.5` | real distance between corners 1-2 (and 3-4) |
| `calibration.length_m` | `54` | real distance between corners 2-3 (and 4-1); the direction of travel |
| `measure_zone` | both carriageways up to 60 m | polygon (`name`, `points`); only contact points inside it are used. `null` measures everywhere |
| `speed.window_seconds` | `1.0` | each speed sample is a least-squares straight-line fit of the position over this long |
| `speed.smoothing` | `15` | running median over this many window speeds |
| `speed.skip_frames` | `5` | samples ignored at the start and end of every track |
| `speed.min_track_frames` | `15` | tracks with fewer samples left are not reported |
| `speed.limit_kmh` | `110` | threshold: vehicles whose mean speed is above it are flagged and drawn red; `null` turns it off. 110 is an arbitrary demo value, not the road's legal limit |
| `speed.directions` | `[away, towards]` | names of travel from corners 1-2 towards 3-4, and back |
| `panel` | `top-left` | corner of the statistics panel |
| `annotation.palette` | grey, blue, green, red | colours for: not measured yet, first direction, second direction, over the threshold |
| `tracker.*`, `annotation.*` | | other ByteTrack and drawing settings |

Command-line flags override the file:

```bash
python projects/speed-estimation/run.py \
    --source my_video.mp4 \
    --calibration 0.40 0.90 0.55 0.90 0.60 0.70 0.52 0.70 \
    --size 3.5 54 \
    --limit 100 \
    --model yolo26s-seg.pt \
    --device cpu \
    --set measure_zone=null --set speed.window_seconds=0.5     # any other config key
```

Run `python projects/speed-estimation/run.py --help` for the full list.

### Calibrating another camera

1. Grab a frame (`python -m core.media frames my.mp4 frames/ --at 0.5`) and find a rectangle on
   the road whose size you know - ideally from lane markings, which follow a published
   standard, or measured on site. Make it long in the direction of travel (the speed error
   scales with how precisely its far end is placed) and put it where the road is flat.
2. Read its 4 corners in pixels: two on the near end, then two on the far end, going around
   the rectangle. Divide by the frame size minus one (`x / (width - 1)`, `y / (height - 1)`),
   or keep pixels and set `units: pixel`.
3. Set `width_m` (corners 1-2) and `length_m` (corners 2-3). The width only matters for
   sideways movement; the length sets the scale of every speed.
4. Set `measure_zone` to the part of the road where vehicles are big enough to locate well
   (one pixel should be well under a metre of road), or `null`.
5. Check it: drive a known vehicle through, or time a few vehicles by hand over a known
   distance, as below. A vehicle driving at constant speed must show the same speed near and
   far; if it gets faster or slower with distance, the far corners are misplaced.

## How it works

| Step | Code | Notes |
|---|---|---|
| Segment | [`core/models/yolo_seg.py`](../../core/models/yolo_seg.py) | Ultralytics YOLO26-seg pretrained on COCO, vehicle classes only. |
| Track | [`core/tracking.py`](../../core/tracking.py) | ByteTrack from Roboflow's `trackers` package, with a per-track class vote. |
| Map to the road | [`logic.py`](logic.py) `RoadPlane` | The homography from the 4 calibration corners to a `width × length` rectangle in metres (solved in float64). It maps any point of the road plane, inside the rectangle or not, so one calibration serves both carriageways. Points above the horizon are rejected. |
| Speed | [`logic.py`](logic.py) `SpeedEstimator` | Per track: the road position of the contact point (bottom-centre of the box) on every frame where the box is clear of the frame border and inside the measurement zone. The first and last 5 samples are dropped. Speed at a sample = the slope of a least-squares straight-line fit of the position over the last 1 s (every sample contributes, gaps are fine); smoothed with a running median of 15. A vehicle's speed = the mean of its smoothed speeds; direction = sign of its displacement along the rectangle's length. Computed incrementally, so the live labels are cheap. |
| Draw | [`pipeline.py`](pipeline.py) | the rectangle (with lines every third of its length: one 18 m marking period on the sample) and its size, the measurement zone, masks coloured by state via `color_index`, `#id km/h` labels (supervision's smart positioning keeps the labels of bunched-up distant cars apart), contact points, the panel. |

The maths is unit-tested without a model in
[`tests/test_speed_estimation.py`](../../tests/test_speed_estimation.py): a synthetic pinhole
camera (8 m high, tilted and turned) watches points driving at known speeds in other lanes than
the calibration rectangle - 100 km/h away and 60 km/h towards the camera come out at exactly
100.0 and 60.0 km/h, 120 km/h with 0.7 px of noise within 2 %; plus an end-to-end run of the
pipeline on a synthetic video with a fake detector.

### How the sample was calibrated

![Calibration on the sample](../../assets/speed-estimation/calibration.jpg)

*Left: the calibration rectangle (yellow) on a median background frame (cars removed); the white
dots are the near ends of the lane-line dashes, 18 m apart. Right: the same frame mapped to the
road plane - the lane lines of both carriageways come out straight and parallel.*

- **Marking dimensions.** On German Autobahns a lane line (*Leitlinie*) has 6 m dashes and a
  dash-to-gap ratio of 1:2, so 12 m gaps and an 18 m period; inside junctions the ratio is 1:1
  (6 m gaps). These figures are from the German Wikipedia article
  [Fahrbahnmarkierung](https://de.wikipedia.org/wiki/Fahrbahnmarkierung), which summarises the
  *Richtlinien für die Markierung von Straßen* (RMS, part A: Autobahns, 2019); the guideline
  itself was not consulted. Austria's road-marking ordinance prescribes the same lengths for
  its Autobahns ([BoMaVO § 5](https://www.jusline.at/gesetz/bomavo/paragraf/5): dashes of 6 m,
  gaps of 12 m). Autobahn lanes are typically 3.50-3.75 m wide; 3.5 m is assumed for the
  overtaking lane used here.
- **Measured on the image.** The lane-marking pixels were extracted from a median of 100
  frames (which removes the traffic). On the carriageway going away, six consecutive lane-line
  dashes were found; a one-dimensional perspective model (`y = (a·s + b)/(c·s + 1)`) fitted to
  their centres at `s = 3, 21, 39 … 93 m` leaves residuals of at most 0.5 px, and the dash ends
  it predicts for 6 m dashes match the detected ends within about 1.5 px - so the 1:2 pattern
  holds. From the fit: corner 2 = near end of a dash (s = 0, pixel 728.3, 659.4), corner 3 =
  near end of the dash three periods further (s = 54 m, pixel 800.3, 506.4). Corners 1 and 4 are
  on the solid edge line next to the median (a straight line fitted through its pixels), 3.5 m
  to the left, on the lines across the road through corners 2 and 3.
- **Across the road.** Lines across the road are not exactly horizontal in the image. Their
  direction follows from the road's vanishing point (860, 380) and the camera's focal length;
  a 3.5 m lane implies a focal length of about 1,800 px and a camera about 7 m above the road,
  plausible for a camera held on a motorway bridge. With horizontal lines instead, speeds change
  by less than 0.6 %, and a lane width of 3.75 instead of 3.5 m changes them by less than
  0.1 %: the speeds depend on the length of the rectangle, not on its width.
- **Independent check.** The lane line of the other carriageway played no part in the
  calibration. Mapped through it, its dashes measure 5.8-6.1 m (standard: 6 m; one dash only
  partly extracted from the background: 5.4 m) from 0 to 67 m away, and it is straight to within 0.8 m
  over 70 m (the road bends gently further away).
  This side uses 6 m gaps, measured as 12.1-12.6 m periods: the 1:1 pattern the standard
  prescribes inside junctions.

**Uncertainty.** This is an estimate from road markings, not a survey.

- **Corner placement.** Moving both far corners 1 px down or up changes every speed by about
  1 %. A 2 px shift changes it by 2.7 % on average, and by up to 4.6 % for single vehicles.
  Moving one far corner 2 px sideways changes single vehicles by -2.8 to +1.9 %. The fitted
  corners here are good to about half a pixel; corners clicked by hand are worse.
- **Markings and road.** Real markings deviate a little from the nominal 6/12 m, and the road
  is assumed flat.

A fair overall figure for this calibration is ±2-3 %, before the contact-point bias described
in the limitations.

## Measured on the sample video

600 frames, 1280×720, 30 fps, `yolo26n-seg.pt`, the default command end to end (decode +
inference + tracking + speed + drawing + H.264 encode):

| Hardware | Time | Speed |
|---|---|---|
| CPU - Intel Core i5-14600K | 28 s | 21.4 fps |
| GPU - NVIDIA RTX 5070 Ti | 17 s | 34.9 fps |

Both were measured in one session that ran every demo of the repository back to back on a
nearly idle machine: the six demos with earlier idle-machine timings came out within 6 % of them.
`vehicle-counting`, which runs the same model on the same video, took 26 s and
14 s in that session, so this project costs a little more than it.

**1. Hand timing, independent of the homography.** The calibration rectangle lies in one lane
of the carriageway going away, so speeds on the oncoming carriageway, 10-20 m to its left, are
an extrapolation. Three vehicles on **each** carriageway were therefore timed without the
homography:

- *Lines:* horizontal image rows through the near ends of two dashes of the vehicle's **own**
  carriageway's lane line, three dash periods apart. The dash ends come from the marking
  extraction, refined by a 1-D perspective fit along each lane line, which uses no homography.
- *Distance:* away, 3 × 18 m = 54 m (the 6/12 m Autobahn standard). Towards, that lane line
  uses 6 m dashes with gaps about as long as the dashes (1:1), so the distance is taken as
  3 × 12 m = 36 m. The fit along that line alone puts the period at 11.5 m; the calibration puts
  it at 12.3 m. The range of "by hand" speeds in the table covers both.
- *Point timed:* the tyre contact of the front tyres (towards) or rear tyres (away). For the
  truck the front tyres are hidden behind the bumper, so its bumper was timed.
- *Time:* each crossing was read on zoomed crops of consecutive frames and interpolated
  between frames; time = frames / 30 fps, the same clock the pipeline uses (the clip repeats
  every sixth frame, see the limitations, which averages out over these 2-3 s spans).

| Vehicle | Direction | Point timed | Distance | By hand | Pipeline | Pipeline vs hand |
|---|---|---|---|---|---|---|
| #10 car | away | rear tyres | 54 m | 105.4 km/h | 103.9 km/h | -1.4 % |
| #15 car | away | rear tyres | 54 m | 101.2 km/h | 99.0 km/h | -2.2 % |
| #19 car | away | rear tyres | 54 m | 114.3 km/h | 114.5 km/h | +0.2 % |
| #7 car | towards | front tyres | 36 m (34.5-36.7) | 48.3 km/h (46.3-49.2) | 47.3 km/h | -2.1 % |
| #13 car | towards | front tyres | 36 m (34.5-36.7) | 39.3 km/h (37.6-40.0) | 39.0 km/h | -0.6 % |
| #20 truck | towards | front bumper | 36 m (34.5-36.7) | 49.8 km/h (47.7-50.7) | 49.5 km/h | -0.6 % |

Reading a crossing to about ±1 frame at each end gives ±2-4 % on these times. The pipeline
agrees with the hand timing within 2.2 % on both carriageways, i.e. within the reading error, so
the extrapolation to the oncoming carriageway holds; no recalibration was needed. On the
oncoming side, the uncertainty of the marking period (±4 %) adds to that. The truck's agreement
says nothing about the bumper-height bias, because both measurements time the bumper (see the
limitations).

**2. Plausibility.** Away from the camera, 8 cars in free-flowing traffic: 98.8-114.5 km/h,
mean 107.0 - well inside the 100-140 km/h usual for cars on an Autobahn. Towards the camera, the
traffic is a dense queue: 12 cars at 33.5-53.4 km/h and 3 trucks at 48.6-60.4 km/h, moving with
the cars around them, which is what the footage shows (and what the hand timing of #13
confirms). The "trucks at 80-90 km/h" check cannot be made here: every truck in the clip is in
the slow carriageway. The fastest truck (60.4 km/h, #23) has only 1 s of usable track at the
far end of the zone at the very end of the clip; treat it with care.

**3. Stability along the track.** For each car, the speed fitted over the near part of its
track (0-25 m) was compared with the far part (25-55 m). In the free-flowing direction the far
speed is on average 0.1 % lower than the near speed (spread ±1.9 %, 8 cars): no drift, so the
scale of the calibration is consistent from near to far. In the queue the differences are
larger (+4 % on average, spread ±9 %), as vehicles brake and accelerate; a small scale error on
that carriageway cannot be excluded from these data.

**CPU vs GPU.** The same 23 vehicles, with the same classes and directions; mean speeds identical
to 0.1 km/h.

## Limitations

- **The contact point is not always on the road.** The contact point is the bottom-centre of
  the box (the bottom of the mask). That is the lowest visible part of the vehicle: the tyres,
  or the lower edge of a bumper a few decimetres up.
  - A point `h` above the road appears to move faster by `H / (H - h)`, with `H` the camera
    height, about 7 m here. That is +2 % for 0.15 m and +8 % for 0.5 m.
  - For the five cars timed by their tyres by hand, the pipeline came within 0.2-2.2 % of the
    hand timing (check 1).
  - A truck's box ends at its front bumper, about 0.4-0.5 m up, so **truck speeds are probably
    5-8 % too high**. The same holds for a truck seen from behind, whose box ends at the rear
    underrun bar.
  - A vehicle cut by the frame edge has no visible contact point at all. Such samples are
    discarded (boxes touching the border).
- **Flat road.** The mapping assumes the road is one flat plane. Crests, dips and banking, and a
  second carriageway at another height, distort distances away from the calibration rectangle.
- **Four clicked points.** Accuracy depends on how well the four corners are placed: a 2 px error
  at the far end of the rectangle costs about 3 % (up to 5 % for single vehicles) on the sample;
  see *Uncertainty* above.
- **Far away, one pixel is a metre.** Along the road, one pixel spans 0.1 m at the near end of
  the rectangle, 0.4-0.8 m at 60 m and 0.7-1.5 m at 100 m (oncoming / away carriageway): hence
  the measurement zone. Vehicles only seen far away are not measured.
- **Occlusion and id switches.** A vehicle hidden behind another has a box that ends where the
  other begins, and an id switch splits one vehicle in two. The median smoothing absorbs short
  glitches; long ones bias that vehicle.
- **Duplicated frames.** The sample repeats every sixth frame (25 fps footage stored at 30 fps).
  The 1-second fit averages this out; frame-accurate timing needs a clip with real timestamps.
- **Not enforcement.** The numbers are estimates with a few per cent of uncertainty from an
  uncalibrated camera, of real vehicles. The 110 km/h threshold is an arbitrary demo value,
  not the legal limit of this road (the signs in the clip are too small to read), and being
  above it means nothing beyond "above the configured threshold".
- Speed is bounded by full-resolution mask handling and video encoding, not only by the network.

## Sample video

The clip of [vehicle-counting](../vehicle-counting), reused as is:
[“Motorway A40 - on bridge above the traffic”](https://commons.wikimedia.org/wiki/File:Motorway_A40_-_on_bridge_above_the_traffic.webm)
by Kathinka Engels / Sounds of Changes, via Wikimedia Commons, licensed
[CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) (the file page's licensing section; its
permission field reads "CC-BY 4.0"). Filmed in Dortmund, Germany. Changes (made for
vehicle-counting): trimmed to the first 20 seconds, audio removed, re-encoded to H.264. The demo
GIF, the calibration figure and the annotated outputs are derived from it.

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
