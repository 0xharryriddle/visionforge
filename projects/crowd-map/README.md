<sub>[visionforge](../../README.md) › People and places</sub>

# Crowd map

A bird's-eye map of a crowd from one elevated camera. Every person's feet are placed on a
top-down map in metres, drawn live beside the video. From the map come density in people per
square metre, who is within 1 m of someone, and walking speeds and flow directions.

<p align="center"><img src="../../assets/crowd-map/demo.gif" alt="Crowd map demo"></p>

| On the sample | Checked against | Time, CPU / GPU | Model |
|---|---|---|---|
| 65 people on 294 m² on average (peak 79); 56 % within 1 m of someone; walkers at a median 1.19 m/s | every doubtful box on 2 frames checked by eye: about 90 % of the people found; the second crossing's stripes measure 0.90-0.93 m (standard 0.90-0.95) | 142 s / 35 s | `yolo26n-seg.pt` at 1600 px, 6.7 MB |

**Pipeline:** person detection (YOLO26-seg, boxes only) at an upscaled 1600 px → multi-object
tracking (ByteTrack) → each frame registered to the first one, so a drifting camera keeps its
calibration → feet point (bottom-centre of the box; estimated from the head when the legs are
hidden) mapped to metres on the ground with a perspective transform → density (a Gaussian per
person), nearest-neighbour distances, and walking velocity from a 1-second fit of each track
([`logic.py`](logic.py)). The transform comes from a rectangle on the ground whose real size is
known; on the sample it is read off the zebra-crossing stripes.

**Contents:** [Quickstart](#quickstart) · [Reading the map](#reading-the-map) · [Interactive app](#interactive-app) · [Configuration](#configuration) · [How it works](#how-it-works) · [Measured](#measured-on-the-sample-video) · [Limitations](#limitations) · [Sample video](#sample-video) · [Licence notes](#licence-notes)

## Quickstart

From the repository root, after `pip install -e .` (see the [main README](../../README.md)):

```bash
python projects/crowd-map/run.py
```

This processes an 11-second clip of pedestrians on two zebra crossings in Tokyo, filmed
steeply from high above, downloading the model weights (6.7 MB) on first run. It writes to
`outputs/crowd-map/`:

| File | Content |
|---|---|
| `sample_annotated.mp4` | the video (calibration rectangle, a dot on every mapped person, red lines between people closer than 1 m, a live panel) with the top-down map beside it |
| `sample_summary.json` | settings, calibration, camera motion, how many feet were estimated from the head, the headline numbers and the flows by direction |
| `sample_summary.csv` | the headline table below |
| `sample_frames.csv` | one row per frame: `time_s,people,visible_area_m2,density_mean_pm2,density_peak_pm2,people_close,close_pairs,median_spacing_m,walking,median_speed_ms` |
| `sample_people.csv` | one row per person mapped for at least 1 s: `tracker_id,first_time_s,last_time_s,seconds_mapped,samples,distance_m,speed_ms,heading,bearing_deg,min_distance_m,seconds_close,mean_density_pm2` |
| `sample_calibration.json` | the calibration points, the image-to-ground homography, metres per pixel, the mapped area and the map's axes |
| `sample_density.png` | the average density over the clip, on the top-down map |

Expected result on the sample (the CPU run differs by one walker, see below):

```
quantity                                                value
----------------------------------------  -------------------
people on the map, mean / peak                      64.8 / 79
mapped area, m2                                           294
density, mean / peak, people per m2               0.24 / 1.28
share of people within 1 m of someone                    56 %
median distance to the nearest person, m                 0.95
walkers measured, median speed m/s                  136, 1.19
flow towards map right                    42 people, 1.05 m/s
flow towards map down-right               39 people, 1.09 m/s
```

Reading it: about 65 people stand or walk on the 294 m² the camera sees, a mean of 0.24 people
per m². On the busiest square metres of the lower crossing the density reaches 1.0-1.3 people
per m², which is a busy crossing, not a dangerous crush. More than half of the people are within
1 m of someone at any moment: people cross in pairs and groups. The two biggest flows head
towards map right and down-right; the opposite flows (map left and up-left, 39 people) walk a
little faster, at 1.26-1.29 m/s.

## Reading the map

![Calibration on the sample](../../assets/crowd-map/calibration.jpg)

*Left: the first frame with the people removed (a median of all frames, registered to the first)
and the calibration rectangle. Right: the same picture mapped top-down, with a 1 m grid. Both
crossings come out with straight, parallel stripes of equal width.*

- The map is turned the way the camera looks: something moving right in the video moves right
  on the map, and "up" on the map is away from the camera. Directions such as `map right` or
  `down-left` refer to the map.
- The map shows the whole ground the first frame sees: a trapezoid, because the far part of the
  frame covers more ground. Its background is the ground seen from above with the people
  left out. It is rebuilt every 5 frames, and spots where somebody always stood are filled in
  from around them.
- Dots: green, nobody within 1 m; red, someone within 1 m (a red line joins the pair). On the
  video, a ring instead of a dot marks feet estimated from the head (legs hidden). The arrows show
  where each walker will be in one second.
- The heat map is density in people per m² (0 to 1.5 people/m² on the colour bar). The bar at the
  bottom right is 5 m long.

## Interactive app

```bash
python projects/crowd-map/app.py
```

Opens a Gradio app (http://127.0.0.1:7860; set `GRADIO_SERVER_PORT` for another port). A
calibration belongs to a camera, so it starts on the sample with the calibration of
`config.yaml`, previewed on the first frame with the corners numbered. Upload your own video,
enter the four corners of a known rectangle on its ground and its real size (*Preview
calibration* redraws it). Then choose the "close" distance, speeds on or off, camera-motion
compensation, model, inference size and confidence. It returns the annotated video with the map,
the headline table, the average density map, the per-person table and all result files.

## Configuration

Everything lives in [`config.yaml`](config.yaml).

<details>
<summary>The main keys (24)</summary>

| Key | Default | Meaning |
|---|---|---|
| `source` | `../../assets/crowd-map/sample.mp4` | input video (relative to the config file) |
| `output_dir` | `../../outputs/crowd-map` | where results are written |
| `model.backend` | `yolo-seg-boxes` | YOLO-seg without masks ([`backend.py`](backend.py)); only boxes are needed, and skipping the masks saves about 70 ms a frame |
| `model.weights` | `yolo26n-seg.pt` | checkpoint |
| `model.imgsz` | `1600` | inference size; people seen from above are small, so the frame is upscaled (see *Model choice*) |
| `model.confidence` | `0.2` | detection threshold |
| `calibration.points` | see file | the 4 corners of a rectangle on the ground of the **first** frame, in order around it; fractions of the frame |
| `calibration.units` | `relative` | `pixel` to give pixel coordinates |
| `calibration.width_m` | `4.625` | real distance between corners 1-2 (and 3-4): 5 stripe periods of 0.925 m |
| `calibration.length_m` | `10.43` | real distance between corners 2-3 (and 4-1): the stripes' length |
| `area` | `null` | polygon (`name`, `points`) on the first frame that is mapped; `null` = the whole frame. Must lie on the ground, below the horizon |
| `border_px` | `3` | boxes this close to the left, right or bottom edge are not mapped (their bottom is the frame's edge, not the feet) |
| `occluded_feet_ratio` | `0.75` | a box shorter than 75 % of a typical person's box at that height in the frame has its legs hidden; its feet are put one typical height below its top. `null` = always the box bottom |
| `motion.compensate` | `true` | register every frame to the first one; turn off for a camera that is bolted down |
| `proximity_m` | `1.0` | "close" = feet nearer than this to someone else's |
| `density.sigma_m` | `0.7` | each person is spread as a Gaussian of this standard deviation |
| `density.scale_max_pm2` | `1.5` | top of the colour scale |
| `speed.enabled` | `true` | walking speeds and flows; **turn off for time-lapse or slow-motion video** |
| `speed.window_seconds` | `1.0` | each velocity is a least-squares straight-line fit of the position over this long (about two steps) |
| `speed.moving_ms` | `0.3` | slower than this, net over the whole track, counts as standing (no direction) |
| `speed.min_track_seconds` | `1.0` | people mapped for less than this are left out of the per-person table |
| `map.pixels_per_m` | `null` | map scale; `null` fits the map to the video's height |
| `map.show_flow` | `true` | draw an arrow to where each walker will be in one second |
| `tracker.*`, `panel` | | ByteTrack settings, corner of the panel |

</details>

Command-line flags override the file:

```bash
python projects/crowd-map/run.py \
    --source my_video.mp4 \
    --calibration 0.20 0.60 0.80 0.60 0.90 0.90 0.10 0.90 \
    --size 4 6 \
    --distance 1.5 \
    --no-speed \
    --no-motion \
    --imgsz 1280 \
    --set density.sigma_m=0.5     # any other config key
```

Run `python projects/crowd-map/run.py --help` for the full list.

### Calibrating another camera

1. Grab a frame (`python -m core.media frames my.mp4 frames/ --at 0`), the **first** frame,
   because later frames are registered to it. Find a rectangle on the ground whose size you
   know: crossing stripes, paving slabs, parking bays, a court, or something measured on site.
   The bigger it is, the better; it must lie where the ground is flat.
2. Read its 4 corners in pixels, going around the rectangle, and divide by the frame size
   minus one (`x / (width - 1)`, `y / (height - 1)`), or keep pixels and set `units: pixel`.
3. Set `width_m` (corners 1-2) and `length_m` (corners 2-3).
4. Check it in the app or the output: the map's grid should look square on the ground, and
   markings outside the rectangle should come out straight with the right size.
5. If the video is a time-lapse or slowed down, use `--no-speed`: density and distances are
   still right, speeds are not.

## How it works

| Step | Code | Notes |
|---|---|---|
| Detect | [`backend.py`](backend.py), [`core/models/yolo_seg.py`](../../core/models/yolo_seg.py) | Ultralytics YOLO26-seg pretrained on COCO, class `person`, at 1600 px. Only the boxes are read; the masks are never built. |
| Track | [`core/tracking.py`](../../core/tracking.py) | ByteTrack from Roboflow's `trackers` package. |
| Camera motion | [`logic.py`](logic.py) `CameraMotion` | Corners are picked on the first frame away from people, followed on every frame with Lucas-Kanade optical flow straight from the first frame, and a homography is fitted with MAGSAC++. Each frame is registered to the first, not to the previous one, so errors do not add up. On the sample the camera drifts by 58 px over 11 s; no frame failed to register. |
| Feet point | [`logic.py`](logic.py) `StatureModel`, `feet_points` | The bottom-centre of the box. The typical box height of a fully visible person is learnt per band of the frame from confident boxes. A box much shorter than that has hidden legs: its feet go one typical height below its top. That happened for 9 % of the mapped positions on the sample. |
| Map | [`logic.py`](logic.py) `GroundPlane`, `MapView` | The homography from the 4 calibration corners to a `width × length` rectangle in metres maps any point of the ground plane. The map is that plane turned so that image-right is map-right, at a scale that fits the video's height (43 px/m on the sample). |
| Measure | [`logic.py`](logic.py) | Density: each person is a 2-D Gaussian (σ = 0.7 m) that integrates to one person; mean density = people / visible area. Distances: nearest neighbour for each person; pairs under 1 m. Speed: least-squares slope of the position over the last 1 s. A person's speed is the mean of these; their direction is the net displacement, in 8 map directions. Their closest distance is taken after a 0.5 s running median, so one-frame glitches do not count. |
| Draw | [`pipeline.py`](pipeline.py) | the video with dots, pairs and panel; the map with its ground picture, grid, density, calibration rectangle, dots and arrows; a legend and a 5 m scale bar. |

The maths is unit-tested without a model in
[`tests/test_crowd_map.py`](../../tests/test_crowd_map.py). A synthetic pinhole camera (30 m
high, tilted 50°, turned 20°) is calibrated on one rectangle; distances anywhere on its ground
then come out exact. Further tests cover the map orientation (including a mirrored
calibration), a density that integrates to the number of people, nearest neighbours and pairs,
speeds and headings of synthetic walkers with noise, the feet estimate, and camera-motion
registration of a drifting textured image with a "person" walking across it. An end-to-end run
of the pipeline on a synthetic video with a fake detector checks people, pairs, speeds
(1.5 m/s) and the output files.

### How the sample was calibrated

- **Marking dimensions.** In Japan, zebra-crossing stripes are 45 cm wide with 45-50 cm gaps (the
  rules before a 2024 amendment, as summarised in the Japanese Wikipedia article 横断歩道 and on
  a prefectural police page; the road-marking order itself was not consulted). The pitch
  (stripe + gap) is therefore taken as 0.925 m ± 2.7 %.
- **Measured on the image.** The video was stabilised to its first frame and the median of all
  frames taken, which removes the people. The stripe edges of both crossings were extracted.
  A pinhole camera (square pixels, principal point at the centre, focal length free) was fitted
  to them. On the lower crossing, the fit used the stripes' centre lines at the 0.925 m pitch
  and their top and bottom end lines, at right angles to them. On the upper crossing, the stripe
  centre lines at the same pitch, with unknown position and angle. Residuals: 1.0-1.1 px on the
  stripe lines, 1.7 px on the bottom ends, 4.5 px on the top ends (worn paint). The fit puts the
  camera about 33 m above the street, looking 50° down from vertical: plausible for a view from
  a tall building.
- **The rectangle.** Corners 1 and 2: the top ends of the centre lines of the 5th and 10th
  stripes of the lower crossing, 5 periods = 4.625 m apart. Corners 3 and 4: the bottom ends
  of the same lines, 10.43 m down the stripes, as the camera fit gives it. The lower crossing
  alone does not pin that length down well (9.55 m when fitted on it alone): the upper crossing
  is needed.
- **Independent checks.** Mapped through the calibration, the stripes come out 0.46 m wide on
  the lower crossing and 0.44-0.48 m on the upper one (standard 0.45 m; a weak check, as
  edges blur). The upper crossing's stripe spacing comes out 0.90-0.93 m, and its stripes are
  straight and parallel on the map (figure above). The fit only told it that its stripes are
  evenly spaced, not how far apart.

**Uncertainty.** With each crossing's pitch anywhere from 0.90 to 0.95 m, a distance across the
lower crossing changes by ±3 % and one down the frame (along the stripes) by ±5 %. Areas and
densities change by up to about ±8 %, and speeds by ±3-5 % depending on direction. One pixel at
the centre of the 720 px wide frame spans 1.4 cm sideways and 2.1 cm in depth (3.1 cm at the
top of the frame), small next to a feet point that is good to a few centimetres at best.

## Measured on the sample video

276 frames, 720×1280, 25 fps, `yolo26n-seg.pt` at 1600 px, the default command end to end
(decode + inference + tracking + registration + mapping + drawing + H.264 encode):

| Hardware | Time | Speed |
|---|---|---|
| CPU - Intel Core i5-14600K | 142 s | 2.0 fps |
| GPU - NVIDIA RTX 5070 Ti | 35 s | 7.8 fps |

These timings were measured while other programs were using the machine.

**On the CPU the default run takes about 2.4 minutes for 11 seconds of video.** Most of it is
the network at 1600 px (about 0.4 s a frame); `--imgsz 1280` is faster but finds fewer people
(see below).

**CPU vs GPU.** The same people on 263 of 276 frames (the rest differ by 1-2 people), the same
headline numbers except 137 instead of 136 walkers and a median speed of 1.20 instead of
1.19 m/s.

**1. Are the people found? Model choice.** On two frames (5.5 and 9.2 s), four detectors were
run: `yolo26n-seg` at 1280, 1600 and 1920 px, and `yolo26s-seg` at 1280 px. Every box not found
by all four was then checked by eye on a crop. On the frame at 5.5 s, there are about 83 people
with their feet in the frame:

| Detector | Boxes (conf ≥ 0.2) | People found | Wrong boxes |
|---|---|---|---|
| `yolo26n-seg`, 1280 px | 65 | about 64 (77 %) | about 1 |
| **`yolo26n-seg`, 1600 px (default)** | 76 | 75 (90 %) | 1 (two suitcases) |
| `yolo26n-seg`, 1920 px | 85 | about 82 (99 %) | 2-3 (a second box on one person, suitcases) |
| `yolo26s-seg`, 1280 px | 63 | about 62 (75 %) | about 1 |

On the frame at 9.2 s (about 73 people), 1600 px found 67 (about 91 %). 1920 px found nearly
all of them but also boxed three bags. Seen from 33 m up, people are 60-110 px tall in this
720×1280 frame. Upscaling the small model helps more than a bigger model at the same size.
The people still missed are mostly at the very top of the frame, where heads are cut off, and
inside tight groups. 1920 px would find about 8 % more people, at about 1.5 times the CPU time
(about 0.6 s instead of 0.4 s a frame). 1600 px is the default as the compromise; use
`--imgsz 1920` when CPU time does not matter. Missed people make the densities and the share
of people within 1 m somewhat low.

**2. Feet on the ground and distances.** On full-size frames, the dots sit between the feet of
the people they belong to. For people whose legs are hidden, the head-based estimate lands
near the hidden feet. Two people cannot stand with their feet 0.3 m apart: after the 0.5 s
median, 2 of 143 people have a closest distance under 0.3 m (0.27 m), against 49 before the
median was added. The pairs drawn in red were checked on three frames: they join people
walking side by side or one behind the other.

**3. Is the clip real time, and are the speeds right?** The clip runs in real time, unlike a
time-lapse of a Shibuya crossing considered first, whose speeds would have been meaningless. One
walker followed frame by frame takes a step about every 0.5 s (2 steps per second), a normal
walking cadence. The 136 walkers have a median speed of 1.19 m/s (10-90 %: 0.86-1.50 m/s),
close to the 1.2-1.4 m/s usually quoted for adults walking freely. At 2× slow motion they would
be walking at 2.4 m/s. No walker was timed by hand between landmarks for this check.

## Limitations

- **The feet point is an estimate.** The bottom of a box is the lower foot, the hem of a long
  coat or a bag held low. Seen from this height that is a few centimetres to a decimetre off.
  When the legs are hidden behind someone, the feet are estimated from the head (9 % of
  positions here). Children, people sitting down and anyone bending are placed too far away.
- **Missed and merged people.** About 1 person in 10 is missed on the sample, mostly at the
  top edge and in tight groups. Two people walking close together sometimes get one box. Both
  make the density and the share of close people low. A false box (suitcases, a stroller) adds
  a person.
- **Flat ground.** The map assumes one flat plane. Kerbs, steps, slopes and the camber of the
  road distort positions away from the calibration rectangle.
- **The calibration is an estimate.** It is good to about ±3 % across the crossing and ±5 %
  along it (see *Uncertainty*), from road-marking standards, not a survey. Hand-clicked corners
  on another video will usually be worse.
- **Camera motion.** Registration assumes the camera turns or drifts a little; the ground must
  stay mostly in view. A camera that pans far, zooms, or a scene where the ground is hidden by
  people for long, will break it: such frames keep the last good registration (counted in the
  summary). Turn compensation off (`--no-motion`) for a fixed camera.
- **Speeds need real-time video.** A time-lapse or slow-motion clip gives wrong speeds with no
  warning. The pipeline cannot tell; use `--no-speed`. Short tracks (under 1 s) and identity
  switches in crowds break a person's track into pieces, each counted as a walker.
- **Density is a smoothed estimate.** With σ = 0.7 m each person is spread over about 3 m², so
  the peak density in a tight group of four reads lower than it is. This is not a tool for
  judging crowd-crush risk.
- **Edges.** People cut by the left, right or bottom edge are not mapped; the map's edges
  therefore look emptier than they are. People at the far (top) edge are often missed.
- **Slow on the CPU** at the default 1600 px: about 2.4 minutes for this 11-second clip.

## Sample video

Pexels video 36673526, [https://www.pexels.com/video/36673526/](https://www.pexels.com/video/36673526/), on Pexels,
free to use under the [Pexels License](https://www.pexels.com/license/). The clip's title and
author could not be read here (the Pexels page was not reachable from this machine). It shows
pedestrians on two zebra crossings, probably in Shibuya, Tokyo, filmed steeply from high
above. Changes: the whole clip (11.04 s) used. It was scaled from 1080×1920 at 50 fps to
720×1280 at 25 fps and re-encoded to H.264 without audio or metadata, with
`python -m core.media clip`. The demo GIF, the calibration figure and the annotated outputs
are derived from it.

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
The Pexels License allows the clip to be used and modified for free, but not to be sold
unaltered or redistributed on other stock photo or video platforms. More in
[Pretrained weights](../../README.md#pretrained-weights).
