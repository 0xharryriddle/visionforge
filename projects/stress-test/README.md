<sub>[visionforge](../../README.md) › Under the hood</sub>

# Stress test

How bad can the picture get before the count is wrong? Every counting demo in this repository is
measured on a clean daytime sample; a real camera delivers worse pictures: out of focus, at dusk,
noisy, at low resolution, heavily compressed, at a low frame rate. This project degrades the
**same clip** in controlled steps, re-runs the **same counter** on every version (the source
project's model, tracker, counting line and thresholds, nothing else changed), and reports for
each kind of degradation the level at which the count breaks.

<p align="center"><img src="../../assets/stress-test/demo.gif" alt="Stress test demo"></p>

| On the sample | Checked against | Time, CPU / GPU | Model |
|---|---|---|---|
| blur: 21 clean, 21 / 20 / 18 / 8 at sigma 2 / 4 / 6 / 8 px | the clean run, whose 21 crossings were checked by eye | 131 s / 63 s | `yolo26n-seg.pt`, 6.7 MB |

**Pipeline:** decode a frame once → make one degraded copy per level (blur, low light, noise,
resolution, JPEG quality; or skip frames for the frame rate) → per copy: instance segmentation
(YOLO-seg, the source project's model, classes, confidence and input size) → its own fresh
ByteTrack (`core.tracking.Tracker`) → its own line counter (`core.counting.LineCounter`) →
compare every level with the clean run, crossing by crossing.

**Contents:** [Quickstart](#quickstart) · [The degradations](#the-degradations) · [The breaking rule](#the-breaking-rule) · [Interactive app](#interactive-app) · [Configuration](#configuration) · [How it works](#how-it-works) · [Measured](#measured-on-the-sample-video) · [Limitations](#limitations) · [Sample videos](#sample-videos) · [Licence notes](#licence-notes)

Each tile of the video is one level: the picture the model saw, the tracked boxes (thick once
counted) and the running count next to the clean run's, green when equal, amber within
tolerance, red when broken; a free tile keeps the scoreboard.

The clips are the samples of four other projects, with their model, tracker, line and count by
eye copied into [`config.yaml`](config.yaml) with the place they come from (the same four
entries as [tracker-comparison](../tracker-comparison), re-checked against each source project).
Nothing is imported from another project folder; no new model, dependency or video.

The companion project [camera-health](../camera-health) notices that the picture went bad; this
one says what it costs.

## Quickstart

From the repository root, after `pip install -e .` (see the [main README](../../README.md)):

```bash
python projects/stress-test/run.py
```

This runs the [vehicle-counting](../vehicle-counting) sample (a motorway, 20 s, 21 crossings,
each checked by eye in that project) with Gaussian blur at four levels plus the clean reference -
five model passes per frame after one decode - and writes to `outputs/stress-test/`:

| File | Content |
|---|---|
| `vehicle-counting_blur_annotated.mp4` | the grid: one 640×360 tile per level with its tracks and running count, and the scoreboard |
| `vehicle-counting_blur_summary.json` | the model, tracker and line used; the degradation, its levels and seeds; the rule; per level: count, in / out, difference from the clean run, the clean crossings it lost and the crossings it added (id, frame, time, direction), the error against the count by eye, detections per frame, their mean confidence, ids, short ids, time per frame and against the clean pass (per frame the level saw); for noise and low light, the time of the shared random-field draw per frame (`noise_ms`); the breaking level per seed |
| `vehicle-counting_blur_summary.csv` | one row per level (the table below) |
| `vehicle-counting_blur_events.csv` | one row per lost or added crossing per level |
| `vehicle-counting_blur_counts.csv` | the running count of every level, once per second |
| `vehicle-counting_blur_chart.png` | count against level, with the clean count, its tolerance band, the count by eye and the breaking level |

Expected result (GPU run; the CPU run gives the same counts, see
[measured](#measured-on-the-sample-video)):

```
level       count  in  out  vs_clean  lost  new  by_eye  det_per_frame   conf  ids  short_ids  time_x  broken
----------  -----  --  ---  --------  ----  ---  ------  -------------  -----  ---  ---------  ------  ------
clean          21  13    8                           21            6.8  0.572   27          2     1.0
sigma 2 px     21  13    8        +0     0    0      21           6.03  0.575   27          3     1.1      ok
sigma 4 px     20  12    8        -1     1    0      21           4.81  0.542   25          1    1.25      ok
sigma 6 px     18  11    7        -3     3    0      21           3.32  0.481   22          3     1.4  BROKEN
sigma 8 px      8   2    6       -13    13    0      21           1.41  0.439   17          2    1.53  BROKEN
blur: breaks at sigma 6 px (last good sigma 4 px)
```

`vs_clean` is the count minus the clean count; `lost` / `new` are crossings of the clean run
that this level does not have / crossings it has that the clean run does not (matched per
direction within 1 s); `det_per_frame` and `conf` are the detections per processed frame and
their mean score; `short_ids` live less than 0.5 s; `time_x` is the level's time per frame
(degradation + model + tracker) divided by the clean pass's, in the same run; for frame-rate
levels it is per frame the level saw, so a pass as costly as the clean one is 1.0, whatever the
step.

**Why this clip and this degradation for the default.** Five passes of the model per frame is
what fits in about two minutes on an idle desktop CPU (131 s measured, see
[measured](#measured-on-the-sample-video)), so the default had to be one clip and one
degradation with four levels. The vehicle clip is the one whose count by eye is exact and whose
21 crossings were each confirmed in its own project, so every lost crossing is a real one. Blur
is the cheapest degradation to compute, everyone knows what a soft or dirty lens looks like,
and on this clip its curve shows the whole story in four steps: no change, one crossing lost,
broken, collapsed - while the detections per frame fall steadily from the first level on.
The other pairs are one flag away (below).

### More clips, degradations and levels

```bash
python projects/stress-test/run.py --degradation lowlight --levels 1/16 1/64 1/256
python projects/stress-test/run.py --clip livestock-counting --degradation jpeg framerate
python projects/stress-test/run.py --degradation noise --seeds 0 1 2      # one pass per seed and level
python projects/stress-test/run.py --clip vehicle-counting --degradation all
python projects/stress-test/run.py --all --seeds 0 1 2                    # the benchmark below
```

With more than one clip or degradation, each run writes its six files as above (stem =
`<clip>_<degradation>`), plus `benchmark.csv` / `benchmark.json` (one row per clip and
degradation: clean count, count by eye, the count at every level, the breaking level, per seed
when there are several) and `benchmark_chart.png` (one panel per clip and degradation).
`--all` and `--degradation all` run every degradation at its default levels (the `levels` of
`config.yaml` are for a single run). `python projects/stress-test/benchmark.py DIR [DIR ...]`
rebuilds the benchmark files from the summaries of earlier runs (for instance one process per
clip).

### The benchmark: every clip, every degradation

| Clip (source project) | What is counted | Count by eye, and where it comes from | Clean run here (in / out) |
|---|---|---|---|
| `vehicle-counting` | vehicles crossing a line | 21 (13 in / 8 out): [vehicle-counting README](../vehicle-counting/README.md#measured-on-the-sample-video), all 21 counted crossings inspected one by one | 21 (13 / 8) |
| `livestock-counting` | cows crossing a line | 8: [livestock-counting README](../livestock-counting/README.md#measured-on-the-sample-video), "Line crossings: 8 of 8" | 8 (8 / 0) |
| `conveyor-counting` | suitcases crossing a line | 6: [conveyor-counting README](../conveyor-counting/README.md#measured-on-the-sample-video), six cases down the feed belt | 6 (0 / 6) |
| `footfall-heatmap` | people crossing a line, both ways | 17-20: [footfall-heatmap README](../footfall-heatmap/README.md#measured-on-the-sample-video), roughly 9-11 "in" and 8-9 "out" | 16 (10 / 6) |

The clean run reproduces each source project's own count and split exactly (that is the
first check of this project: same model, tracker, line and thresholds give the same result).

**Breaking level** (the first level at which the count differs from the clean run by more than
the tolerance, seed 0; in brackets the last level within it; run on the GPU, one process per
clip, `--degradation all --seeds 0 1 2`, except conveyor-counting with seed 0 only, to save
time):

| Degradation | vehicle (21) | livestock (8) | conveyor (6) | footfall (16; by eye 17-20) |
|---|---|---|---|---|
| blur, sigma px | 6 (last good 4) | 8 (6) | 4 (2) | 1, the mildest |
| low light, fraction of the light | 1/256 (1/64) | 1/512 (1/256) | 1/16 (1/4) | 1/4 or 1/16 by seed |
| noise, sigma | 60 (45) | 80 (60) | 10, the mildest | 10 or 30 by seed |
| resolution, lines | did not break it (120 is still 21) | did not break it (120 is still 8) | 120 (180) | 240 (360) |
| JPEG quality | q5 (q7) | q7 (q10) | q20 (q50) | q50, the mildest |
| frame rate, every k-th frame | 1/10 (1/5) | 1/30 (1/15) | 1/15 (1/10) | 1/2, the mildest |

![Count against level for every clip and degradation](../../assets/stress-test/benchmark.png)

The counts behind it (seed 0; the range over seeds 0-2 in brackets when it differs):

| Clip | blur 1 / 2 / 4 / 6 / 8 / 12 | low light 1/4 / 1/16 / 1/64 / 1/256 / 1/512 / 1/1024 | noise 10 / 20 / 30 / 45 / 60 / 80 | resolution 540 / 360 / 240 / 180 / 120 | JPEG q50 / 20 / 10 / 7 / 5 / 3 | every 2 / 3 / 5 / 10 / 15 / 30 |
|---|---|---|---|---|---|---|
| vehicle (21) | 21 21 20 **18 8 0** | 21 21 21 **7 4 0** (6-7, 4-5) | 21 21 21 19 **10 6** (10-11, 6-7) | 21 21 21 21 21 | 21 21 20 20 **14 13** | 21 21 21 **16 14 3** |
| livestock (8) | 8 8 8 7 **5 0** | 8 8 8 8 **1 0** | 8 8 8 7 7 **5** (7-8, 7-9, 4-6) | 8 8 8 8 8 | 8 8 8 **6 1 0** | 8 8 8 8 8 **1** |
| conveyor (6) | 6 6 **1 0 0 0** | 6 **4 3 0 0 0** | **4 3 3 0 0 0** | 6 6 6 5 **4** | 6 **0 0 0 0 0** | 6 5 6 5 **4 0** |
| footfall (16) | **14 14 12 10 4 1** | **14** 15 **12 13 6 0** (14-17, 14-15, 12-14, 11-13, 5-8) | **14 13 11 12 12 7** (14-15, 13-15, 11-12, 12-13, 11-13, 7-8) | 16 15 **14 11 9** | **14** 15 **9 14 12 5** | **13 12 12 7 4 0** |

Bold: outside the tolerance.

**What this says.**

1. **The scene matters more than the degradation.** The same blur that costs the motorway one
   crossing in 21 (sigma 4) removes five of the six suitcases; of the three clips whose clean
   count is right, the conveyor clip breaks first under every degradation but the frame rate,
   because its counts rest on detections scoring just above the threshold (0.26-0.6 near the
   line). Large, high-contrast objects (cows, cars seen from above) survive a lot; small or
   weakly detected ones do not.
2. **Most curves are flat, then fall off a cliff.** Detections per frame and their mean score
   fall from the first level on (on the motorway with blur: 6.8 → 6.0 → 4.8 → 3.3 → 1.4
   detections per frame), but the count holds until an object is missed for longer than its
   crossing takes. A falling detection rate is the early warning; the count is not.
3. **Low light is the sharpest cliff.** On the motorway and the cows nothing happens down to
   1/64 and 1/256 of the light, then one more step (to about 4 and 2 electrons per mid-grey
   pixel) loses two thirds and seven eighths of the count: the noise lowers every object's
   score at once, and a fixed threshold turns that into a step. The suitcases, already scored
   near the threshold, fall step by step from 1/16 on.
4. **Resolution is limited by the model's input size.** Vehicle- and livestock-counting run the
   model at 640 px, so it sees a 1280×720 frame at 360 lines anyway: delivering 540 or 360 lines
   loses nothing, and on these two clips with large objects not even 120 lines break it
   (120 lines scaled back up to 720 look very soft to the eye). Footfall and conveyor run at
   960 px (540 lines) and do break, at 240 and 120.
5. **Frame rate is a tracker problem, not a detector problem.** The detections at every k-th
   frame are the clean ones; what breaks is the association of fast or newly appearing objects
   (outbound cars at 3 fps) or of similar objects walking in file (cows at 1 fps).
6. **Footfall-heatmap has no breaking level to read.** Its clean count (16, by eye 17-20) rests
   on weak detections in a crowd; the mildest level of every degradation but resolution moves it
by 2-3, the
   seed alone moves it by up to 3 (1/4 light: 14-17), and curves recover after breaking (JPEG
   q20: 15 after q50: 14). That is the counter's own noise on this scene, and it is the most
   useful result for that clip: below it, no degradation can be measured.

### How the levels were chosen

Before the defaults were fixed, every clip was run on a wider sweep on the GPU (blur up to 16,
light down to 1/4096, noise from 5, resolution down to 90 lines, JPEG down to q2, frame rate
down to every 30th frame; 44 versions of each clip at once). The default levels keep, per
degradation, a range that starts with no change on at least two clips and ends with every clip
broken, except resolution: at 90 lines the motorway still counts 20 of 21 and the cows 7 of 8,
both within tolerance, so for those two clips it is reported as "did not break it" rather than
stretched to a picture nobody would install.

### What actually goes wrong

Each case below was found with the JSON's `lost` / `appeared` lists, then followed frame by
frame in the detections and ids of the clean run and of the two levels around the break (score
of the object in each, which id the tracker gives it). The blur, low-light and JPEG cases were
also looked at on the frames (a crop around the line, the clean picture above the two degraded
ones); the frame-rate cases only through the scores, boxes and ids. Ids are the clean run's
unless said otherwise (`#5` = the clean run's track 5); times are video time.

<details>
<summary>The eight cases followed frame by frame: vehicles (blur, low light, frame rate), cows (JPEG, frame rate), suitcases (JPEG), the crowd (blur, frame rate)</summary>

**vehicle-counting, blur: sigma 4 → 6 px (20 → 18).** At sigma 6 the crossings lost are #5
(5.30 s) and #9 (6.10 s), two dark cars following close behind each other in the near lane,
and #11 ("out", 7.17 s). On the clean frames #5 scores 0.69-0.74 all the way over the line; at
sigma 6 it is **not detected at all** for the twelve frames before the crossing (frame 149-160),
and when it comes back, below the line, at 0.33-0.41, the score is under the activation
threshold (0.5) and no new track starts before it has passed. #9 behaves the same, and is
already lost at sigma 4. On the frames
(frame 155, crop around the line): a dark car on dark asphalt, close behind another, blurs into
one soft dark shape; the white car behind them is also lost. At sigma 4 the same car is still
detected at 0.37, enough to keep its existing track alive (ByteTrack's second stage takes low
detections for tracks it already has). **Detections vanish; they do not fragment.** The
detections per frame fall from the first level on (6.8 → 6.0 → 4.8 → 3.3 → 1.4), but the count
holds until whole cars disappear for longer than a crossing takes.

**vehicle-counting, low light: 1/64 → 1/256 of the light (21 → 7).** A cliff, not a slope: at
1/64 nothing is lost; at 1/256 14 of 21 crossings are. At 1/256 a mid-grey pixel collects about
four electrons; the frame keeps its brightness but is covered in coloured speckle, strongest in
the shadows and the trees, and to the eye the cars are still perfectly recognisable (frame 99,
3.30 s: the dark car #4 on the line, clean score 0.55-0.73, is not detected; the grey car beside
it scores 0.33 instead of about 0.6). Detections per frame drop from 6.1 to 1.4 and the few that
remain mostly score under 0.5, so new cars no longer start tracks at all. The noise lowers every
car's score at once, so a fixed threshold turns a gradual loss of evidence into a cliff.

**vehicle-counting, frame rate: every 5th → every 10th frame (21 → 16).** All five lost
crossings are "out": cars driving away, which appear at the bottom edge from under the bridge
the camera stands on and reach the line about 0.7 s later. Every 10th frame (3 fps here) the
detector sees them as well as ever (#11 at 0.56-0.73 in every sampled frame), but between two
samples the box moves 33-55 px while it is only 40-70 px tall, so consecutive boxes barely
overlap or not at all: #11 never gets an id, and #12 (7.77 s) has a different id in each of four
consecutive samples (10, 11, 13, 14), so no id is seen on both sides of the line. The "in" cars
come from the far end of the road, where they move a few pixels per frame; their tracks are
established long before the line and the Kalman prediction carries them across the bigger jumps.
**A new object needs a history to survive big jumps; an established track already has one.**
(The clip is 25 fps footage stored at 30 fps, with every sixth frame repeated; the sampled
frames here are distinct pictures.)

**livestock-counting, JPEG: quality 10 → 7 (8 → 6).** The two lost crossings are both about
boxes, not missing cows. #0 (0.93 s), the large cow nearest the camera: at q7 its box takes in
more of the blocky background (360-580 px wide where the clean one is 440-460) and its centre
stays 30-130 px right of the line; the box then flickers (no detection on frames 29, 32 and 34)
and the track ends before the centre crosses. #11 (8.54 s), a white cow walking behind a
red-and-white one (frame 252): on the clean frame each has its box; at q7 the white cow is not
detected and the red-and-white one's box (0.71) stretches over both. **Two objects merge into
one box.**

**livestock-counting, frame rate: every 15th → every 30th frame (8 → 1).** At one frame per
second the cows, walking nose to tail along the same path, are each about where the one ahead
was a second before: the tracker hands ids from one cow to the one behind it (that run's id 4 is
on #6 at frame 90 and on #8 at frame 120; its id 5 is on #6 at 120 and on #8 at 150), no id is
on both sides of the line long enough, and only one crossing survives. At every 15th frame (2
fps) all eight crossings are still counted. Big, slow animals tolerate a very low frame rate
until the step reaches the spacing between them.

**conveyor-counting, JPEG: quality 50 → 20 (6 → 0).** Every crossing is lost between the two
mildest default levels; an extra level in between (`--clip conveyor-counting --degradation jpeg
--levels 50 30 20`) shows the first ones go: at q30 the count is 4, the suitcase #2 (5.03 s)
and #7 (29.17 s) being lost. #2 is a black case sliding down the feed belt; in the clean run its score
over the ten frames before the line is 0.34-0.61, and at q30 it is not detected in any of them
(frame 147: to the eye the case is perfectly clear at both qualities). The median detection
score on this clip falls from 0.57 (clean) and 0.55 (q50) to 0.42 at q30 and 0.33 at q20. This
clip's counts rest on scores just above the threshold (tracker-comparison's README follows the
case at 8.13 s through detections of 0.26-0.46), so it is the first of the three clips with a
right clean count to break under every pixel degradation.

**footfall-heatmap, blur: clean → sigma 1 px (16 → 14).** Already the mildest level breaks this
clip's count. The two lost crossings are #52 (7.64 s) and #49 (7.91 s), two people in white
shirts walking side by side in the mid-ground crowd. In both runs they are detected at only
0.3-0.5; in the clean run each keeps its own id, at sigma 1 one id (#25 of that run) hops
between them (frame 232: the second person has a detection, 0.39, but no track) and only one
crossing is counted. These are exactly two of the four crossings (7.6 and 7.9 s) that the
footfall-heatmap README could not confirm by eye. **On a crowd counted from weak detections, an
invisible change moves the count by two or three**: that is the measurement's own noise there,
and no breaking level below it can be read from this clip.

**footfall-heatmap, frame rate: clean → every 2nd frame (16 → 13).** Here the detections are
the clean run's exactly (same boxes, same scores on every kept frame); the three lost crossings
are the tracker's doing. Clean #23 ("out", 3.70 s) is one example: in the run at every 2nd
frame, id 10 is counted at 0.8 s on someone crossing, then sits on a person standing still just
left of the line (frames 60-98, a 75 px tall box); at frame 100 it jumps to a taller passer-by
walking past them (118-138 px), who crosses at frame 111 - but id 10 has already been counted,
and every id is counted once. Why the hand-over happens at 15 fps and not at 30 was not traced
further; the likely reason is that each prediction step is twice as long, so a stale track's
predicted box drifts further onto a neighbour.

</details>

## The degradations

Each is applied to the decoded frame before the model sees it; the parameters are physical
quantities a reader can relate to a camera. The levels run from "no visible effect" to "clearly
broken" on these clips (chosen on a wider sweep, see [the
calibration](#how-the-levels-were-chosen)).

| Degradation | Parameter | Default levels | What it stands for, and the model |
|---|---|---|---|
| `blur` | Gaussian sigma, pixels at 720p (scaled to the frame height) | 1, 2, 4, 6, 8, 12 | a camera out of focus, a dirty or fogged window, a soft lens. `cv2.GaussianBlur`. |
| `lowlight` | light reaching the sensor, as a fraction of the clip's | 1/4, 1/16, 1/64, 1/256, 1/512, 1/1024 (2 to 10 stops darker) | dusk or a dark scene on a camera that has already opened its iris and shutter, so the rest has to come from gain. See below. |
| `noise` | Gaussian sigma, 8-bit levels, every channel of every pixel independently | 10, 20, 30, 45, 60, 80 | sensor and transmission noise on its own, without the darkness. Fixed seed; `--seeds` for the spread. |
| `resolution` | the height the camera or stream delivers | 540, 360, 240, 180, 120 lines | a cheaper camera, a sub-stream, a digital zoom: downscaled with area averaging and scaled back up (bilinear) to the frame size the model always got. A level at or above the source's height would be the clean picture: it is skipped, with a printed note. |
| `jpeg` | JPEG quality (OpenCV / libjpeg, 1-100), every frame on its own | 50, 20, 10, 7, 5, 3 | a **stand-in** for a starved video bitrate: blocking, ringing and colour smearing, but none of a video codec's inter-frame effects (motion smeared between frames, a keyframe pulse). `cv2.imencode` / `cv2.imdecode`. |
| `framerate` | every k-th frame | 2, 3, 5, 10, 15, 30 (15 to 1 fps here) | a camera or stream at a lower frame rate. The detector sees the same pictures; the tracker sees bigger jumps. Its own code path: the run processes frames 0, k, 2k ... and nothing in between. |

**The low-light model.** A dark frame that is simply multiplied down and back up loses nothing,
so that is not what is done. With `f` times the light, a pixel of linear value `L` (sRGB
decoded) collects `L · f · N` electrons, where `N` (6,000) is what it collects for white at the
clip's own exposure; photon shot noise has variance equal to that count and read noise adds
`r²` (`r` = 3 electrons RMS). The camera's gain `1/f` brings the picture back to the clean
brightness - the frame looks equally bright - and amplifies the noise with it: after the gain the
variance is `L / (f·N) + r² / (f·N)²`. The clean frame already carries the noise of `f = 1`, so
only the difference is added, in linear light, each channel independently, with a fixed seed;
`f = 1` changes nothing. At 1/64 a mid-grey pixel collects about 17 electrons (signal-to-noise
3.3 in linear light), at 1/256 about 4 (1.2), at 1/1024 about one. `N` and `r` are assumptions of
the order of a small CMOS security-camera sensor, not a measured camera (`sensor.*` in the
config). Not modelled: the motion blur of the longer exposure a real camera also uses at dusk,
its noise reduction (which smears detail), colour noise correlated by demosaicing, and a gain
limit (beyond it a real picture also gets darker).

**Frame rate keeps video time.** The frame index stays the video's, so crossing times, the
1-second event matching and the clip's clock mean the same at every level. The tracker of a
level is told the rate it really receives (`fps / k`): its lost-track buffer, 30 frames at
30 fps, stays one second. The line's `min_frames` (2 for livestock-counting) is divided by `k`
(at least 1), so it keeps meaning the same time on the far side. The tracker's own
`minimum_consecutive_frames` (2) is left as it is - a real deployment at a lower frame rate would
run with the same setting - so a new track needs two pictures, which at 3 fps is two thirds of
a second.

**Random numbers.** The noise of a frame depends only on `(seed, frame index)`, and every level
of one run uses the same pattern, only scaled: a run repeats exactly, and the difference between
two levels is the level, not a new draw. `--seeds 0 1 2` adds one pass per seed and level.

## The breaking rule

A level **breaks** the count when its count differs from the clean run's by **more than one
event or more than 10 % of the clean count, whichever is larger** (more than 2.1 crossings for
the vehicle clip's 21, more than 1 for six or eight). The **breaking level** is the first level,
from mild to severe, that breaks it; "did not break it" means no level did.

The reference is the clean run, not the count by eye: the question is what the degradation
costs this counter, and the clean run is wrong in its own way on some clips (footfall counts 16
against 17-20 by eye). Both are reported. The curve is always shown, not only the verdict,
because it need not be monotone: a little degradation can remove a double count or add a lucky
crossing, and a level after the breaking one can come back within tolerance (the JSON lists
those as `recovered`). The verdict is a threshold on one short clip, not a specification.

## Interactive app

```bash
python projects/stress-test/app.py
```

Opens a Gradio app (http://127.0.0.1:7860; set `GRADIO_SERVER_PORT` for another port): pick a
sample clip, a degradation and its levels (fractions such as `1/64` are fine), cap the seconds
processed, and get the grid video, the chart, the table and the JSON / CSV / PNG files. Each level
is one more model pass per frame: on a CPU keep the levels few and the seconds short. When only
the first seconds are processed, the count by eye (which is for the whole clip) is not compared;
the comparison with the clean run still is.

## Configuration

Everything lives in [`config.yaml`](config.yaml); the main keys:

| Key | Default | Meaning |
|---|---|---|
| `clip` | `vehicle-counting` | entry of `clips` to run (`--clip NAME ...` or `--clip all`) |
| `clips.<name>` | four entries | per clip: `source`, `model`, `tracker`, `line`, `truth` (count by eye and its source), `max_box_area`; merged under the top-level keys |
| `degradation` | `blur` | `blur lowlight noise resolution jpeg framerate` (`--degradation`, or `all`) |
| `levels.<degradation>` | `blur: [2, 4, 6, 8]` | levels, mild to severe (`--levels`); a degradation not listed runs its defaults (table above) |
| `seeds` | `[0]` | seeds of `noise` and `lowlight`, one pass per seed and level (`--seeds`) |
| `sensor.electrons_at_white`, `sensor.read_noise` | `6000`, `3` | the sensor the low-light model assumes |
| `event_tolerance_seconds` | `1.0` | a crossing this close in time (same direction) to a clean one is the same event |
| `short_track_seconds` | `0.5` | ids that live less than this are reported as short |
| `tile_scale`, `columns` | `0.5`, `3` | size of a tile relative to the frame, tiles per row |

Command-line flags override the file; `--set KEY=VALUE` reaches any key. `--source` runs another
video with the chosen clip's model, tracker and line (`--set line.start=[0.5,0.1]
--set line.end=[0.5,0.9]` to move it). The clip's count by eye is dropped, with a printed note,
whenever the run is not that whole clip counted with its own line: `--source`, `--max-frames`, or
a `--set` that moves the line. Run `python projects/stress-test/run.py --help` for the full list.

## How it works

| Step | Code | Notes |
|---|---|---|
| Decode | [`core/runner.py`](../../core/runner.py) | once per frame |
| Degrade | [`logic.py`](logic.py) | `degrade(frame, name, value, seed=, frame_index=)`; one noise pattern per frame and seed (`frame_noise`) shared by the levels; `keeps_frame(index, k)` for the frame rate |
| Detect | [`core/models`](../../core/models) | per level, the clip's model, classes, confidence and input size; `max_box_area` as in conveyor-counting. Only boxes, scores and classes go on. |
| Track, count | [`pipeline.py`](pipeline.py) | per level a fresh `core.tracking.Tracker` and `core.counting.LineCounter`, built from the same settings (the frame-rate levels get their real rate) |
| Compare | [`logic.py`](logic.py) | `compare_events` (the clean crossings a level lost and the ones it added, per direction within 1 s; `match_events` from tracker-comparison), `tolerance` / `is_broken` / `breaking_point` (the rule, the first broken level, recovered levels, monotone or not), `RunStats` (detections per frame, mean score, ids, short ids), `benchmark_rows` |
| Draw | [`pipeline.py`](pipeline.py), [`benchmark.py`](benchmark.py) | the grid video and the charts (OpenCV, no new dependency; the drawing follows tracker-comparison's) |

## Measured on the sample video

600 frames, 1280×720, 30 fps, `yolo26n-seg.pt` at `imgsz 640`, the default command: one decode,
then four blurred copies and five model passes, trackers and line counters per frame; end to end
(decode + degradations + five inferences + tracking + counting + drawing the 1920×720 grid +
H.264 encode):

| Hardware | Time | Speed |
|---|---|---|
| CPU - Intel Core i5-14600K | 131 s | 4.6 fps |
| GPU - NVIDIA RTX 5070 Ti | 63 s | 9.5 fps |

Both were measured in one session that ran every demo of the repository back to back on a
nearly idle machine: the six demos with earlier idle-machine timings came out within 6 % of them.

The per-pass figures below come from earlier runs on a busy machine (70-100 % load).
Per pass (degradation + inference + tracking; `time_x` is relative to the clean pass of the
same run, which cancels most of the load):

| Pass | CPU: blur + rest, ms per frame | CPU `time_x` | GPU: blur + rest, ms per frame | GPU `time_x` |
|---|---|---|---|---|
| clean | 0 + 61 | 1.0 | 0 + 18 | 1.0 |
| sigma 2 px | 4 + 54 | 0.96 | 3 + 16 | 1.1 |
| sigma 4 px | 8 + 52 | 0.99 | 6 + 16 | 1.25 |
| sigma 6 px | 12 + 57 | 1.14 | 9 + 15 | 1.4 |
| sigma 8 px | 17 + 66 | 1.38 | 13 + 14 | 1.53 |

A pass costs about as much as the clean one: the inference dominates on the CPU, and on the
GPU the blur (a CPU operation whose kernel grows with sigma) becomes a visible share. The other
degradations cost, per frame at 720p and per level, in the benchmark (four processes in
parallel on a busy machine, so on the slow side): noise 20-50 ms and low light 55-95 ms (low
light also converts to linear light and back), resolution and JPEG 2-8 ms, blur 6-57 ms (sigma
1 to 12), frame rate nothing (it removes passes). The random field of noise and low light is
drawn once per frame and seed and shared by the levels; when the figures above were measured,
its cost was counted in the first level of each seed, so the upper ends of the noise and
low-light ranges include that draw. It is now timed apart (`degradation.noise_ms` in the
summary) and no level's time includes it. The benchmark (every degradation at its default levels, three
seeds for noise and low light, 7 to 19 passes per frame) took 29-39 minutes per clip on the GPU,
one process per clip, the four in parallel.

**CPU vs GPU.** All counts, in / out splits, detections per frame, mean scores, ids and short
ids are identical. Of the 88 counted crossings across the five passes, one differs by a frame:
at sigma 2 px a car is counted at frame 28 on the CPU and at frame 27 on the GPU (a box a pixel
apart on the two devices).

**Accuracy.** The clean pass of every clip reproduces its source project's count and direction
split (table above). The crossings that a degradation removes were checked against the clean
run's events and, for the eight cases in [What actually goes wrong](#what-actually-goes-wrong),
followed frame by frame in the scores and ids (five of them also on the frames). The breaking levels
are measured against the clean run, not against the count by eye (see
[the rule](#the-breaking-rule)).

### What this can and cannot say

- **It can say** which degradation costs this counter what, on this scene, with this model and
  these thresholds; at which order of magnitude of each parameter the count of a scene starts to
  move; which crossings go first (the lost and added events, with ids and times); and why
  (detections that vanish, boxes that merge, ids that cannot follow big jumps), which is
  more transferable than the number.
- **The breaking levels are orders of magnitude, not specifications.** One short clip per scene
  (13 to 40 s, 6 to 21 crossings), one model size (nano), one tracker setting, one seed per
  level unless `--seeds` is given; with six crossings a single event is the tolerance. "Breaks at
  sigma 6" means "somewhere between 4 and 8 on this clip", not a camera requirement.
- **The degradations are cleaner than the real ones.** Each is applied alone, synthetically:
  real low light also brings the motion blur of a longer exposure and the smearing of the
  camera's noise reduction; real compression smears motion between frames and pulses at
  keyframes, which per-frame JPEG does not (it is a stand-in); a real low-resolution camera has
  its own optics and sharpening; real blur varies across the frame. Real conditions usually come
  together (dusk is dark, noisy and compressed at once), and combinations are not run here.
- **Relative to the clean run, not to the truth.** A level that "keeps" the count keeps the
  clean run's errors too (footfall's clean count is 16 against 17-20 by eye), and on a crowd a
  degraded run can land closer to the truth by luck. Both differences are in the table.
- **It does not say what a better model would do.** Larger checkpoints (`--weights
  yolo26s-seg.pt`) or a lower confidence threshold may move every breaking level; that is one
  flag away but was not measured here.

## Limitations

- **Every level costs a full model pass.** The default (four levels and the clean run) is five
  passes per frame; the benchmark's six runs of a clip add up to about 60 passes per frame with
  three seeds. The frame-rate levels are cheaper (a pass per k-th frame).
- **The tiles show the degraded picture at half size**, so fine noise and blur look milder in the
  video than what the model got (the full-size frame).
- **The low-light sensor is an assumption** (6,000 electrons at white, 3 electrons read noise);
  another sensor moves the low-light breaking points by a factor of a few, not their order.
- **Crossings are matched within 1 s and per direction**; two crossings of the same direction
  within a second of each other can be matched the wrong way round (the counts are unaffected).
- **Made for files.** A webcam or stream (`--source 0`) runs, but whenever the N passes are slower
  than the camera, `core.runner` skips frames for every level alike and the frame index follows
  the wall clock, so the frame-rate levels keep only those delivered frames whose index is a
  multiple of k - not a regular rate. Compare levels on files.

## Sample videos

All four clips are other projects' samples, used unchanged; see each project's credit and
licence:

- [vehicle-counting: Sample video](../vehicle-counting/README.md#sample-video) (CC BY 3.0) -
  the default clip; the demo GIF is derived from it.
- [footfall-heatmap: Sample video](../footfall-heatmap/README.md#sample-video) (CC BY 3.0)
- [livestock-counting: Sample video](../livestock-counting/README.md#sample-video) (CC BY-SA 4.0)
- [conveyor-counting: Sample video](../conveyor-counting/README.md#sample-video) (CC BY-SA 4.0)

The degraded frames, the annotated outputs and the GIF are adaptations of the clip they come from
and follow its licence (share-alike for the CC BY-SA ones). The charts contain no video content.

## Licence notes

- **Ultralytics YOLO** and its pretrained weights (`yolo26n-seg.pt`) are **AGPL-3.0**, like the
  code of this repository; see the [main README](../../README.md#licence). The weights were
  trained on COCO, whose [terms of use](https://cocodataset.org/#termsofuse) say the COCO
  Consortium does not own the images' copyright and that their use must abide by the Flickr Terms
  of Use.
- **ByteTrack** comes from Roboflow's `trackers` package (Apache-2.0), through `core.tracking`.
- No weights or videos are stored in this project; the weights are downloaded by Ultralytics on
  first run.
