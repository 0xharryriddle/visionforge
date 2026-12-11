<sub>[visionforge](../../README.md) › Traffic and roads</sub>

# Traffic state

Measure the three quantities traffic engineers describe a road with - **flow** (vehicles per
hour past a line), **density** (vehicles per km on a stretch) and **speed** - per carriageway
and lane, plus the **time headways** between vehicles in each lane, and name the state of each
carriageway in plain language: *free flow*, *dense* or *queueing*.

<p align="center"><img src="../../assets/traffic-state/demo.gif" alt="Traffic state demo"></p>

| On the sample | Checked against | Time, CPU / GPU | Model |
|---|---|---|---|
| 13 vehicles towards (dense), 8 away (free flow) | 21 crossings labelled by hand: all within 0.1 s | 26 s / 16 s | `yolo26n-seg.pt`, 6.7 MB |

**Pipeline:** instance segmentation (YOLO-seg) → multi-object tracking (ByteTrack) → each
vehicle's lowest point on the road, taken from its mask, mapped to metres with the road-plane
calibration of [speed-estimation](../speed-estimation) → per lane: crossings of a **measuring
line** (flow, headways, spot speeds) and vehicles on a **stretch** of known length (density,
space-mean speed) → a state per carriageway from the last 5 s of density and speed, with
hysteresis ([`logic.py`](logic.py)).

**Contents:** [Quickstart](#quickstart) · [Interactive app](#interactive-app) · [Configuration](#configuration) · [How it works](#how-it-works) · [Measured](#measured-on-the-sample-video) · [Limitations](#limitations) · [Sample video](#sample-video) · [Licence notes](#licence-notes)

## Quickstart

From the repository root, after `pip install -e .` (see the [main README](../../README.md)):

```bash
python projects/traffic-state/run.py
```

This processes the 20-second motorway clip that [vehicle-counting](../vehicle-counting) and
speed-estimation also use (it is not duplicated), downloading the model weights (6.7 MB) on
first run, and writes to `outputs/traffic-state/`:

| File | Content |
|---|---|
| `sample_annotated.mp4` | the video with the stretches, lane lines, measuring line, masks coloured by carriageway, crossing labels and a panel per carriageway |
| `sample_summary.json` | settings, calibration, lanes, the stretch length and the state thresholds; per carriageway and lane: vehicles at the line, flow (whole clip and per 5 s bin), density, space-mean speed, harmonic mean of the spot speeds at the line, k · v and q / (k · v), headways and their statistics, the state timeline; every crossing; the 5 s window values every 0.5 s |
| `sample_summary.csv` | one row per carriageway (`lane` = `all`) and lane: `carriageway,lane,vehicles,seconds,flow_veh_h,density_veh_km,per_lane_veh_km,speed_kmh,k_x_v_veh_h,headways,median_headway_s,below_threshold,state` (`below_threshold`: headways shorter than `measure.tailgating_s`, 2 s by default) |
| `sample_crossings.csv` | one row per vehicle crossing the line: `time_s,frame,carriageway,lane,tracker_id,class,speed_kmh,headway_s,short_headway,merged_ids` |
| `sample_chart.png` | flow against density per through lane (with lines of constant speed), the headways of every lane, and the state of each carriageway over the clip |

In the video, each stretch is outlined and lightly filled in the colour of its current state
(green: free flow, amber: dense, red: queueing), the lane lines and lane names are drawn, and
the measuring line is yellow. Vehicles are coloured by carriageway (orange: towards the camera,
blue: away); when a vehicle crosses the line it is labelled with its lane and its headway to
the vehicle before it in the same lane (`T1 1.9 s`, red when under 2 s; `A1 first` for the
first one). Each carriageway has a panel: its state, the vehicles counted at the line, the flow
so far, and density, speed and short headways over the last 5 s.

Expected result on the sample (CPU and GPU give the same table):

```
carriageway  lane  vehicles  seconds  flow_veh_h  density_veh_km  per_lane_veh_km  speed_kmh  k_x_v_veh_h  headways  median_headway_s  below_threshold      state
-----------  ----  --------  -------  ----------  --------------  ---------------  ---------  -----------  --------  ----------------  ---------------  ---------
towards       all        13     20.0        2300            50.0             25.0         42         2100        11               2.4                2      dense
towards        T1         8     20.0        1400            37.0             37.0         39         1400         7               2.1                2
towards        T2         5     20.0         900            13.0             13.0         50          660         4               3.3                0
towards        T3         0     20.0           0             0.0              0.0       None         None         0              None                0
away          all         8     20.0        1400            13.0              6.5        107         1400         6               1.5                4  free flow
away           A1         3     20.0         540             4.6              4.6        111          510         2               0.7                2
away           A2         5     20.0         900             8.4              8.4        104          880         4               2.0                2
```

![Chart of the sample](../../assets/traffic-state/chart.png)

Reading it:

- **The slow carriageway carries more traffic than the fast one.** Towards the camera, 13
  vehicles crossed the line in 20 s (about 2,300 veh/h, 1,200 per lane) at a space-mean speed of
  42 km/h with
  25 vehicles per km and lane: **dense**. Away from the camera, only 8 vehicles (about
  1,400 veh/h) at 107 km/h with 6.5 per km and lane: **free flow**. Flow alone cannot tell the
  two apart - a road carries its highest flows just before it becomes congested - so the state
  comes from density and speed. In the chart the two carriageways sit on different speed rays
  (42 against 107 km/h).
- **Every rate is an extrapolation.** "2,300 veh/h" means 13 vehicles in 20 s; one vehicle
  more or less changes a lane's flow by 180 veh/h. The table therefore gives the count behind
  each rate and rounds to two significant figures. The 5 s bins show how much a short sample
  moves: away from the camera they hold 0, 6, 1 and 1 vehicles (0 to 4,300 veh/h), because
  six cars passed as one platoon between 5 and 10 s.
- **Headways.** In the queue, T1 runs at a steady 1.9-3.0 s (median 2.1 s; 2 of 7 below 2 s).
  On the free carriageway, the three cars in A1 came 0.6 and 0.8 s apart at about 109 km/h -
  18 and 23 m from rear to rear - and 2 of the 4 headways in A2 are under 2 s: free flow does
  not mean wide gaps.
- **The state never changes in this clip:** after the 1 s warm-up, towards is dense to the
  end (5 s values: 19-35 veh/km/lane, 39-50 km/h; dense because of its speed whenever the
  density dips under 20), away is free flow throughout (0-19 veh/km/lane at 103-112 km/h).
  The away platoon brought the 5 s density to about 19 veh/km per lane, just under the 20 at
  which it turns *dense*: a slightly denser platoon, staying above 20 for the 1 s hold, would
  have been named dense for a while. The thresholds decide that, which is why they are stated.

**The state thresholds are chosen for this demo; they are not taken from a standard.** A
carriageway is *dense* when its space-mean speed is below 70 km/h or its density reaches
20 veh/km per through lane, and *queueing* below 30 km/h or from 45 veh/km per lane. Official
level-of-service schemes (the US Highway Capacity Manual, the German HBS) use other measures
and thresholds per road type; set your own in `config.yaml`.

## Interactive app

```bash
python projects/traffic-state/app.py
```

Opens a Gradio app (http://127.0.0.1:7860; set `GRADIO_SERVER_PORT` for another port). The road
geometry belongs to one camera, so the app starts on the sample with the geometry of
`config.yaml` as editable YAML: the calibration rectangle, the carriageways, the lanes, the
measuring line and the stretch, previewed on the first frame. Upload your own video and edit
the geometry, set the short-headway threshold, the flow bin, the model and the confidence, then
get the annotated video, the table, the chart, every crossing and the JSON/CSV/PNG files.

## Configuration

Everything lives in [`config.yaml`](config.yaml); the main keys:

| Key | Default | Meaning |
|---|---|---|
| `source` | `../../assets/vehicle-counting/sample.mp4` | input video (relative to the config file) |
| `output_dir` | `../../outputs/traffic-state` | where results are written |
| `model.weights` | `yolo26n-seg.pt` | checkpoint; `yolo26s-seg.pt`, `yolo26m-seg.pt` … trade speed for accuracy |
| `model.confidence` | `0.3` | detection threshold |
| `model.classes` | `[car, motorcycle, bus, truck]` | COCO classes to keep |
| `model.device` | `auto` | GPU if usable, otherwise CPU |
| `calibration.*` | copied from speed-estimation | 4 image corners of a rectangle on the road and its size (`width_m` across, `length_m` along); see [speed-estimation](../speed-estimation#calibrating-another-camera) for how to calibrate a camera |
| `carriageways` | `towards`, `away` | `name`, `travel` (`away` = towards larger road y, i.e. away from the near end of the rectangle; `towards` = the other way) and the `panel` corner |
| `lanes` | T1-T3, A1-A2 | `name`, `carriageway`, `x` (range of road x in metres, across the road) and `auxiliary` (not counted as a through lane in density per lane); every carriageway needs at least one through lane |
| `measure.line_y_m` | `10` | road y of the measuring line |
| `measure.stretch_m` | `[0, 54]` | road y range of the stretch for density and space-mean speed |
| `measure.reference_band` | `0.06` | a vehicle is located by the bottom 6 % of its mask |
| `measure.speed_window_s` | `1.0` | speeds are least-squares straight-line fits of the position over this long |
| `measure.lane_window_s` | `0.3` | a crossing's lane = the median lane position over this long before the line |
| `measure.min_headway_s` | `1.0` | two crossings in one lane closer than this, by tracks never seen at the same time, are one vehicle whose track broke |
| `measure.bin_seconds` | `5` | length of the flow bins |
| `measure.tailgating_s` | `2.0` | headways below this are counted as short |
| `state.window_seconds` | `5` | the state uses density and speed over this long |
| `state.free_kmh`, `state.dense_density` | `70`, `20` | *dense* below this speed or from this density (veh/km per through lane) |
| `state.queue_kmh`, `state.queue_density` | `30`, `45` | *queueing* below this speed or from this density |
| `state.hold_seconds`, `state.margin` | `1.0`, `0.1` | a new state must last 1 s before it is shown, and a return to a better state must clear the thresholds by 10 % |
| `state.warmup_seconds` | `1` | no state is named before the window holds this much video |
| `annotation.palette` | orange, blue, red | carriageway colours (in the order of `carriageways`), then the colour of a short headway |
| `tracker.*`, `annotation.*` | | other ByteTrack and drawing settings |

Command-line flags override the file:

```bash
python projects/traffic-state/run.py \
    --source my_video.mp4 \
    --line 15 \
    --stretch 0 36 \
    --bin 10 \
    --tailgating 1.5 \
    --device cpu \
    --set state.free_kmh=60        # any other config key
```

Run `python projects/traffic-state/run.py --help` for the full list.

## How it works

Flow is measured at the line and density and speed on the stretch, so the textbook relation
**q = k · v** is an independent check, not an identity.

| Step | Code | Notes |
|---|---|---|
| Segment | [`core/models/yolo_seg.py`](../../core/models/yolo_seg.py) | Ultralytics YOLO26-seg pretrained on COCO, vehicle classes only. |
| Track | [`core/tracking.py`](../../core/tracking.py) | ByteTrack from Roboflow's `trackers` package, with a per-track class vote. |
| Locate | [`logic.py`](logic.py) `reference_points`, `RoadPlane` | A vehicle's point on the road is the lowest row of its mask, at the mean x of the mask pixels in the bottom 6 % of the mask: the tyres or bumper nearest the camera, centred on them. The bottom-centre of the box is pulled sideways by the vehicle's visible flank (it put 3 of 21 vehicles in the wrong lane on the sample, against 0 of 21 for the mask point). The point is mapped to road metres with the homography of the calibration rectangle; boxes touching the frame border are not used. |
| Cross | [`logic.py`](logic.py) `TrafficMonitor` | A crossing is the moment the point passes the line in the carriageway's direction of travel, interpolated linearly between the two frames around it. Backward movement and tracks that start beyond the line are not crossings. The lane is the median lane position over the 0.3 s before the line, so a lane change counts in the lane the vehicle crossed in. A track that breaks and restarts at the line can cross twice: two crossings in one lane less than 1 s apart, by tracks never seen in the same frame, are merged. |
| Flow, headways | [`logic.py`](logic.py) | Flow = crossings × 3600 / seconds, per lane, per carriageway and per 5 s bin. Headway = time between successive crossings in the **same lane**; the first vehicle in a lane has none. Towards the camera the point that crosses is the vehicle's front, away from it the rear, so headways are front to front and rear to rear respectively - both time headways. |
| Density, speed | [`logic.py`](logic.py) | Density = the mean number of vehicles on the stretch per frame ÷ its length in km. Space-mean speed = the mean along-road speed of the vehicles on the stretch, each from a 1 s least-squares fit of its position. The harmonic mean of the spot speeds at the line is reported as a second estimate. |
| State | [`logic.py`](logic.py) `StateTracker` | Each frame, density per through lane and speed over the last 5 s give a raw level; a different level must last 1 s before it is adopted (and is then dated from when it began), and a return to a better level must clear the thresholds by 10 %. |
| Draw | [`pipeline.py`](pipeline.py), [`chart.py`](chart.py) | stretches, lane lines, measuring line, masks via `core/annotate.py`, labels, panels; the chart is drawn with OpenCV. |

All of `logic.py` is unit-tested without a model in
[`tests/test_traffic_state.py`](../../tests/test_traffic_state.py), on a synthetic pinhole
camera: crossing times interpolated to the exact value; headways per lane, including a vehicle
that changes lane before the line (no false short gap in its old lane); a single vehicle; a
vehicle that creeps up to the line and stops on it with jitter (counted once); a track that
breaks at the line and restarts under a new id (counted once); two vehicles 0.36 s apart (not
merged); a uniform stream at 90 km/h every 25 m, where q = 3,600 veh/h, k = 40 veh/km and
q / (k · v) = 1; the state levels, hysteresis and margin; plus an end-to-end run of the
pipeline on a synthetic video with a fake detector, and an empty video.

### Lanes, line and stretch on the sample

The road coordinates come from the calibration of [speed-estimation](../speed-estimation)
(copied unchanged; see that README for how it was measured and checked): road y runs along the
road from the near end of the calibration rectangle (0) to its far end (54 m), road x across it
from the edge line by the median of the carriageway going away (0).

- **Lane lines.** A median of the clip's frames (which removes the traffic) was mapped to the
  road plane, and the painted lines found as brightness peaks across the road. Away: the edge
  line by the median at x = 0.05 m, the lane line at 3.5 m and the outer edge line at 7.2 m -
  two lanes of about 3.5 and 3.7 m. Towards: the edge line by the median at -4.35 m, the lane
  line at -7.3 m, a wide, short-dashed line at -10.65 to -11.0 m and the outer edge line at
  -13.4 to -13.8 m. The wide dashes are the marking of an auxiliary lane (the clip is filmed
  near a junction; speed-estimation found the 1:1 junction dash pattern on this side), so T3 is
  marked `auxiliary` and not counted as a through lane. No vehicle used it in the clip.
- **Measuring line at 10 m.** Close enough that vehicles are large and their lowest point is
  well located, far enough that a vehicle coming towards the camera is still wholly in the frame
  when its front reaches the line.
- **Stretch 0-54 m.** Exactly the calibration rectangle, i.e. three periods of the lane-line
  dashes of the carriageway going away (6 m dash + 12 m gap, the German Autobahn standard, as
  measured and checked in speed-estimation). Its length is known as well as anything in this
  view. Further up the road one pixel covers more than half a metre and vehicles hide one
  another.

## Measured on the sample video

600 frames, 1280×720, 30 fps, `yolo26n-seg.pt`, the default command end to end (decode +
inference + tracking + measuring + drawing + H.264 encode):

| Hardware | Time | Speed |
|---|---|---|
| CPU - Intel Core i5-14600K | 26 s | 22.9 fps |
| GPU - NVIDIA RTX 5070 Ti | 16 s | 37.1 fps |

Both were measured in one session that ran every demo of the repository back to back on a
nearly idle machine: the six demos with earlier idle-machine timings came out within 6 % of them.

**1. Crossings: hand labels against the run.** Every vehicle that crosses the line in the clip
was labelled by hand without the detector: found on a space-time image of the pixels along the
line, then each crossing read on 3× zoomed crops of consecutive frames with the line drawn -
the frame at which the lowest point of the vehicle's silhouette (front bumper towards, rear
tyres or bumper away; not its shadow) is on the line, interpolated between frames by eye. That
gives 21 vehicles (one more car is already past the line in the first frame and cannot be
counted).

| Lane | By hand | Found by the run | In the right lane | Time difference, frames (1 frame = 33 ms) |
|---|---|---|---|---|
| T1 | 8 | 8 | 8 | -0.8 to +0.5 |
| T2 | 5 | 5 | 5 | -1.9 to +0.5 |
| T3 | 0 | 0 | - | - |
| A1 | 3 | 3 | 3 | +0.3 to +0.7 |
| A2 | 5 | 5 | 5 | -0.3 to +0.7 |
| **all** | **21** | **21, no extras, none twice** | **21** | median \|difference\| 0.4 frames, mean +0.03 |

The largest difference (1.9 frames, 63 ms) is a white truck in T2, whose bumper is high above
the road. With the box bottom-centre instead of the mask point, 3 of the 21 were put in the
wrong lane.

**2. Headways: hand labels against the run** (seconds, in order of crossing):

| Lane | By hand | Run |
|---|---|---|
| T1 | 2.41, 1.97, 1.92, 2.14, 2.13, 3.00, 2.10 | 2.44, 1.96, 1.89, 2.18, 2.10, 3.03, 2.08 |
| T2 | 2.78, 2.39, 8.33, 3.82 | 2.77, 2.38, 8.36, 3.74 |
| A1 | 0.59, 0.77 | 0.61, 0.77 |
| A2 | 2.23, 1.13, 1.81, 4.23 | 2.23, 1.14, 1.79, 4.22 |

All within 0.08 s; the same headways fall below 2 s by hand and in the run (2 in T1, 2 in A1,
2 in A2). The A1 cars were checked on the frames: they really are 0.6-0.8 s apart.

**3. Vehicles on the stretch.** On six frames spread over the clip (frames 60, 180, 300, 420,
540 and 599) the vehicles whose lowest point is between 0 and 54 m were counted by eye and
compared with the points the pipeline places there: 3, 4, 4, 3, 2 and 3 in both.

**4. q = k · v.** Flow comes from the line, density and speed from the stretch, so they need
not agree; on a long, steady sample they should.

| | q (veh/h) | k (veh/km) | v (km/h) | k · v | q / (k · v) | harmonic mean of spot speeds at the line |
|---|---|---|---|---|---|---|
| towards | 2300 | 50 | 41.6 | 2100 | 1.12 | 41.9 km/h |
| T1 | 1400 | 37 | 38.9 | 1400 | 1.00 | 37.9 km/h |
| T2 | 900 | 13 | 49.9 | 660 | 1.36 | 50.6 km/h |
| away | 1400 | 13 | 106.7 | 1400 | 1.04 | 106.4 km/h |
| A1 | 540 | 4.6 | 110.8 | 510 | 1.06 | 108.9 km/h |
| A2 | 900 | 8.4 | 104.5 | 880 | 1.02 | 105.0 km/h |

The two speed estimates agree within 2 km/h everywhere. The check holds within a few per cent
except in **T2, where density is under-counted**: the middle lane is hidden behind T1's queue
in the far part of the stretch, so a vehicle there is often only found from 20-40 m (one car
first seen at 22 m, the red truck at 40 m). With the stretch shortened to 0-36 m
(`--stretch 0 36`) T2's density rises from 13 to 16 veh/km and q / (k · v) falls to 1.17
(towards as a whole: 1.05); the default keeps the 54 m stretch because its length is measured,
and flags the bias here. On a 20 s clip a ratio of 1.0 ± 0.2 is also within sampling noise:
T2's 5 vehicles make its flow uncertain by about 20 % on their own.

**CPU vs GPU.** The same 21 crossings in the same lanes at the same frames, the same table
and the same states; spot speeds differ by up to 0.2 km/h and one space-mean speed by
0.1 km/h.

## Limitations

- **Short sample.** 20 s gives 13 and 8 vehicles: hourly rates are extrapolations, and headway
  statistics rest on 2-7 gaps per lane. Use minutes of video for real numbers.
- **No gap from the rear of one vehicle to the front of the next.** That needs each vehicle's
  length, and from this camera only one end of a vehicle is on the road plane: towards the
  camera the rear is hidden behind the vehicle's own body, away from it the front. The mask's top
  edge is the roof, not the rear on the road. An assumed length (say 4.5 m for a car) would be a
  guess, so only time headways (front to front, or rear to rear) are reported.
- **Occlusion.** Vehicles hidden behind others are missing from the density until they appear;
  on the sample this under-counts the middle lane of the queue (see check 4). An id switch at the
  line is merged only if the two tracks were never seen together.
- **Flat road, one calibration.** Lanes and distances on the other carriageway are mapped with
  the same rectangle; speed-estimation checked that its marking dashes come out at their standard
  length. A crest, dip or banking distorts this.
- **High bumpers.** The point that crosses the line is the lowest visible point: tyres for a car,
  a bumper about half a metre up for a truck. A point above the road maps to a spot on the road
  further from the camera, so trucks are located a little too far away and their crossing times
  shift slightly (the hand labels time the same bumper, so check 1 cannot show this).
- **Duplicated frames.** The sample repeats every sixth frame (25 fps footage stored at 30 fps);
  crossings are interpolated between frames, so a crossing next to a repeated frame can be off by
  about a frame. The 1 s speed fit averages it out.
- **Thresholds.** The state thresholds, the 2 s short-headway rule and the 5 s window are demo
  values, not a standard; the lanes, line and stretch fit only this camera view.
- COCO has no "van" class: vans are reported as cars or trucks.

## Sample video

The clip of [vehicle-counting](../vehicle-counting/README.md#sample-video), reused as is:
[“Motorway A40 - on bridge above the traffic”](https://commons.wikimedia.org/wiki/File:Motorway_A40_-_on_bridge_above_the_traffic.webm)
by Kathinka Engels / Sounds of Changes, via Wikimedia Commons, licensed
[CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) (the file page's licensing section; its
permission field reads "CC-BY 4.0"). Filmed in Dortmund, Germany. Changes (made for
vehicle-counting): trimmed to the first 20 seconds, audio removed, re-encoded to H.264. The demo
GIF, the chart and the annotated outputs are derived from it.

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
