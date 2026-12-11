<sub>[visionforge](../../README.md) › Safety, sport and camera operations</sub>

# Lifting posture

Workplace ergonomics from body pose. For every person and frame: the trunk flexion (the hip to
shoulder line against the vertical) and the knee angle. For every bend or lift: start, end, peak
trunk angle, the knee angle at the deepest point and a class (bent back, semi-squat, bent knees).
Per person: the time with the trunk at 0-20, 20-60 and over 60 degrees, and the **risky time**
(trunk over 60 with straight knees). A view check flags a person seen from the front instead of
reporting angles that would be wrong.

<p align="center"><img src="../../assets/lifting-posture/demo.gif" alt="Lifting posture demo"></p>

> [!NOTE]
> **This is a demonstration of pose estimation, not a medical or occupational safety
> assessment.** It measures two angles in the image of two short stock clips, and some of its
> thresholds were set on those clips (see [Measured](#measured-on-the-sample-video)); do not use
> it to judge anyone's work or health.

| On the sample | Checked against | Time, CPU / GPU | Model |
|---|---|---|---|
| 3 bends, all bent back; 2.7 s with the trunk over 60° | 17 hand-labelled frames, every bend by eye | 143 s / 25 s | `yolo26m-pose.pt`, 47 MB |

**Pipeline:** pose estimation (YOLO-pose, 17 COCO joints) → multi-object tracking (ByteTrack,
started over at every cut between shots) → per person and frame: view check from the shoulder
width, trunk angle on the better-seen side, knee angle of the straighter leg, running median →
bends with hysteresis, classified by the knee angle at the deepest point → time per trunk band.

**Contents:** [Quickstart](#quickstart) · [Interactive app](#interactive-app) · [Configuration](#configuration) · [How it works](#how-it-works) · [Measured](#measured-on-the-sample-video) · [Limitations](#limitations) · [Sample video](#sample-video) · [Licence notes](#licence-notes)

## Quickstart

From the repository root, after `pip install -e .` (see the [main README](../../README.md)):

```bash
python projects/lifting-posture/run.py
```

This processes the bundled 23.9-second sample: two stock shots joined with a hard cut. In shot A
(0-13.6 s) a parcel clerk lifts a box from behind a hedge, puts it on a loading dolly, fetches a
second box and wheels the dolly away; in shot B (13.6-23.9 s) a courier bends down to put a box
in front of a gate, rings the bell and walks towards the camera. Every bend in it is a
**bent-back** bend: the knees stay nearly straight. On the first run it downloads the pose
weights (47 MB). Results go to `outputs/lifting-posture/`:

| File | Content |
|---|---|
| `sample_annotated.mp4` | the video with skeletons; the trunk line (hip to shoulder) coloured by band (green under 20°, orange 20-60°, red over 60°) next to a dashed vertical, with its angle; the knee angle; a box per person coloured the same way (grey: no angle); `frontal view: no angles` on a person seen from the front; a red banner while the trunk is over 60° with straight knees; a grey one for a second after a cut; and a panel with each person's view, angles, bends, time over 60° and risky time |
| `sample_summary.json` | model and every setting, the totals (bends by class, seconds per trunk band, risky and frontal seconds, the cuts), the per-person table and every bend |
| `sample_summary.csv` | one row per person: `person,shot,bends,bent_back,semi_squat,bent_knees,peak_trunk_deg,trunk_0-20_s,trunk_20-60_s,trunk_over_60_s,risky_s,frontal_s,not_measured_s,seen_s,first_seen_s` |
| `sample_bends.csv` | one row per bend: `bend,person,class,start_s,end_s,duration_s,peak_trunk_deg,peak_s,deepest_s,trunk_at_deepest_deg,knee_at_deepest_deg,over_60_s,risky_s,view,start_frame,end_frame` |
| `sample_angles.csv` | one row per person per frame: `frame,time_s,person,track,view,shoulder_ratio,side,trunk_deg,knee_deg,band,bending` |
| `sample_trunk.png` | trunk and knee angle of every person over time, with the bands, the bends shaded by class, the frontal stretches and the cut |

Expected result on the sample (GPU; the CPU gives the same bends and band times, see
[CPU and GPU](#cpu-and-gpu)): the two summary lines the run prints, then `sample_bends.csv`
without its last columns:

```
bends     3: bent back 3, semi-squat 0, bent knees 0; cuts at 13.62 s
time      0-20 15.4 s, 20-60 3.0 s, over_60 2.7 s; risky 2.7 s; frontal (no angle) 2.2 s

bend  person  class      start_s  end_s  duration_s  peak_trunk_deg  deepest_s  knee_at_deepest_deg  over_60_s  risky_s  view
1     1       bent_back     0.04   0.29        0.29            42.1       0.04                167.4        0.0      0.0  three-quarter
2     1       bent_back     2.08   4.21        2.17            65.3       3.62                174.4       1.17     1.17  side
3     2       bent_back    15.83  18.04        2.25            94.8      17.04                142.1        1.5      1.5  side
```

Person 1 is the clerk in shot A and person 2 the courier in shot B: the tracking starts over at
the cut, so a person never carries over from one shot to the next. Bend 1 is the end of the lift
from behind the hedge, which is already under way when the clip starts. The per-person table
the run prints splits the time per band: P1 8.6 / 2.0 / 1.2 s, P2 6.8 / 1.0 / 1.5 s, and P1 was
seen from the front for 1.5 s, P2 for 0.8 s.

**The bent-knee class on real footage.** The sample has no squat lift, and no openly licensed
box-lifting clip with one was found. The class is checked on the squat clip of
[exercise-counter](../exercise-counter), used where it is (not copied):

```bash
python projects/lifting-posture/run.py --source assets/exercise-counter/sample.mp4 \
    --output-dir outputs/lifting-posture-squat
```

```
bends     5: bent back 0, semi-squat 0, bent knees 5; no cuts
```

Five kettlebell squats, five bends of the class `bent_knees` (knee 48-54° at the deepest point,
trunk at most 24-25°), and no risky time. Each bend starts once the knee is under 110°, so about
0.3 s after the squat starts by eye (the exercise-counter README times them). The output folder is separate because both clips are called
`sample.mp4`. The semi-squat class has not been seen on real footage at all, only in the
unit tests.

## Interactive app

```bash
python projects/lifting-posture/app.py
```

This opens a Gradio app at http://127.0.0.1:7860. Set `GRADIO_SERVER_PORT` to use another port.

1. Upload a video, or click one of the two samples (this project's, or the squats).
2. Optionally set the knee angle from which a bend counts as bent back, the trunk angle that
   starts a bend, the shoulder ratio from which a view is frontal, and the model. Untick the cut
   check for one continuous recording.

The app returns the annotated video, the bends, the angle chart, the time per band per person,
and all the files.

## Configuration

Everything lives in [`config.yaml`](config.yaml); the main keys:

| Key | Default | Meaning |
|---|---|---|
| `source` | `../../assets/lifting-posture/sample.mp4` | input video (relative to the config file); a webcam index or stream URL also works |
| `output_dir` | `../../outputs/lifting-posture` | where results are written |
| `model.weights` | `yolo26m-pose.pt` | `yolo26n-pose.pt` and `yolo26s-pose.pt` are faster but read the first shot's deep bend 8-16° low (see [Model size](#model-size)) |
| `posture.min_joint_confidence` | `0.5` | joints below this are not used for an angle |
| `posture.smoothing_seconds` | `0.125` | running median of every angle and of the view check (3 frames at 24 fps) |
| `posture.band_edges` | `[20, 60]` | the trunk bands: 0-20, 20-60, over 60° |
| `posture.three_quarter_ratio` | `0.30` | horizontal shoulder distance / torso length from which the view is three-quarter |
| `posture.frontal_ratio` / `frontal_exit_ratio` | `0.58` / `0.52` | from which it is frontal (no angle reported), and below which a frontal view ends |
| `posture.bend_trunk_deg` / `bend_trunk_exit_deg` | `30` / `25` | a bend starts when the trunk passes 30° and ends when it is back under 25° ... |
| `posture.bend_knee_deg` / `bend_knee_exit_deg` | `110` / `120` | ... or when the knee goes under 110° and is back over 120° (a squat with an upright trunk) |
| `posture.min_bend_seconds` / `merge_seconds` | `0.3` / `0.3` | shorter bends are dropped; bends closer together are one bend |
| `posture.max_gap_seconds` | `0.5` | a bend that is not measured for longer than this (person hidden, frontal view) ends |
| `posture.straight_knee_deg` | `135` | knee angle at the deepest point from which a bend is **bent back** (180 = straight leg) |
| `posture.bent_knee_deg` | `90` | at or below: **bent knees**; in between: **semi-squat** |
| `posture.risky_trunk_deg` | `60` | risky time: trunk over this with the knees at or above `straight_knee_deg` |
| `posture.min_track_seconds` | `1.0` | people measured for less than this, without a bend, are not listed |
| `cut_threshold` | `0.1` | median grey-level change between two frames that marks a cut; the tracking starts over. `null` turns it off |
| `annotation.palette` | grey, green, orange, red | box colours: no angle, 0-20, 20-60, over 60 |

Command-line flags override the file:

```bash
python projects/lifting-posture/run.py \
    --source my_video.mp4 \
    --straight-knee 140 --frontal-ratio 0.65 --no-cuts \
    --weights yolo26n-pose.pt --device cpu \
    --set posture.band_edges=[20,45]       # any other config key

python projects/lifting-posture/run.py --source 0 --show   # live webcam, q to stop
```

Run `python projects/lifting-posture/run.py --help` for the full list.

## How it works

| Step | Code | Notes |
|---|---|---|
| Pose | [`core/models/yolo_pose.py`](../../core/models/yolo_pose.py) | Ultralytics YOLO26-pose pretrained on COCO: a box and 17 keypoints (x, y, confidence) per person. |
| Cuts | [`logic.py`](logic.py) `CutDetector` | The median grey-level change between two frames' thumbnails, as in [wildlife-monitor](../wildlife-monitor). A cut starts a new shot: open bends are closed, the tracker is reset, and everyone after it is a new person. |
| Track | [`core/tracking.py`](../../core/tracking.py) | ByteTrack; one person per track and shot. |
| View check | `shoulder_ratio`, `classify_view` | The horizontal distance between the shoulders divided by the torso length (shoulder midpoint to hip midpoint). Seen from the side it is near 0, from three-quarters about 0.3-0.55, from the front or the back about 0.6 (up to 0.65 on the sample). From 0.58 the view is **frontal** and no trunk or knee angle is reported: a body bending towards the camera hardly changes its angles in the image. The flag ends below 0.52, so a slow turn does not flicker. |
| Trunk angle | `select_side`, `trunk_angle` | The hip → shoulder line of **one side** against the vertical: 0° upright, 90° horizontal; joint to joint, not the curve of the back. The side whose shoulder and hip are more confident is used, and kept unless the other is clearly better. Not the midpoint of both shoulders: from the side the far shoulder is hidden and the model tends to put it on the upper back, which reads the trunk too upright (3-5° on this sample with the medium model, more with the nano). |
| Knee angle | `knee_angle` | Hip-knee-ankle angle of the straighter confident leg (180° = straight). The straighter one because while walking one leg is always bent. |
| Smoothing | `Smoother` | A running median over 0.125 s on the video clock; it lags about one frame behind. |
| Bends | `BendDetector` | Hysteresis: a bend starts when the trunk passes 30° or the knee goes under 110°, and ends when the trunk is back under 25° and the knee over 120°. Bends less than 0.3 s apart are merged, bends shorter than 0.3 s dropped, and a bend that is not measured for 0.5 s ends. |
| Class | `classify_bend` | The **knee angle at the deepest point**: the frame where trunk flexion plus knee flexion (180 - knee) is largest. At least 135° is **bent back** (a stoop), at most 90° **bent knees** (a squat), in between **semi-squat**. Not the lowest knee angle of the bend: a step with a bent knee on the way down would make a stoop look like a semi-squat. |
| Time | `PostureAnalytics` | Every measured frame adds its time to one trunk band, and to the risky time if the trunk is over 60° with the knees at 135° or more. Frames seen from the front add to `frontal_s`, frames without a confident shoulder and hip to `not_measured_s`. |
| Draw | [`pipeline.py`](pipeline.py) | Skeleton, trunk line in the band colour against a dashed vertical, angle tags, boxes by band, banners, the panel and a one-line note that this is not a safety assessment; the chart is drawn with OpenCV. |

All timing uses the frame index on the video clock (`index / fps`), so a live source that skips
frames still gets the right durations; tests feed every third frame and check the bends and the
band times.

All decisions are in the model-free [`logic.py`](logic.py), which is unit-tested with synthetic
poses (stoops, squats, a bent-knee step before a stoop, short blips, merged and separate bends,
hysteresis, gaps, frontal views, cuts, skipped frames) in
[`tests/test_lifting_posture.py`](../../tests/test_lifting_posture.py). The test file also runs
the full pipeline end to end with a fake pose backend on a synthetic two-shot video.

## Measured on the sample video

574 frames, 1280×720, 24 fps, `yolo26m-pose.pt`, the default command end to end (decode +
inference + tracking + drawing + H.264 encode):

| Hardware | Time | Speed |
|---|---|---|
| CPU - Intel Core i5-14600K | 143 s | 4.0 fps |
| GPU - NVIDIA RTX 5070 Ti | 25 s | 22.9 fps |

Both were measured while other programs were using the machine; the lead re-times every demo
later. **On a CPU the default takes well over the two minutes most demos aim for**, because of
the medium model: with `--weights yolo26n-pose.pt` the same run took 50 s (11.5 fps), at the
cost described under [Model size](#model-size).

### Trunk angle against hand labels

Seventeen frames were labelled by eye, chosen where the person is seen from the side and holds
still enough to see the joints: nine in shot A, eight in shot B. On an enlarged crop with a
pixel grid, the shoulder joint was placed where the upper arm's axis meets the torso and the hip
joint at the side of the pelvis a little below the belt, and the angle of the line between them
was measured. These labels are only good to about ±5°: the shirt hides the shoulder and the
dark trousers of shot A hide the pelvis.

- **`yolo26m-pose.pt` (default): all 17 within 10° of the label, 16 within 6°; mean error 2.2°,
  largest 7°.** Shot A reads a few degrees low in the deepest frames, shot B a few degrees high.
- `yolo26s-pose.pt` and `yolo26n-pose.pt`: 14 of 17 within 10°. Shot B is as good as with the
  medium model, but the deep part of shot A reads 8-16° low.

<details><summary>All 17 labelled frames: label and the three models (degrees, error in brackets)</summary>

| Frame | Time (s) | What | Label | nano | small | medium |
|---|---|---|---|---|---|---|
| 54 | 2.25 | A, bending to the dolly | 44 | 38 (-6) | 38 (-6) | 43 (-1) |
| 66 | 2.75 | A, over the box | 62 | 54 (-8) | 54 (-8) | 62 (+0) |
| 72 | 3.00 | A, over the box | 66 | 53 (-13) | 54 (-12) | 60 (-6) |
| 78 | 3.25 | A, over the box | 67 | 56 (-11) | 56 (-11) | 63 (-4) |
| 84 | 3.50 | A, over the box | 71 | 57 (-14) | 55 (-16) | 64 (-7) |
| 90 | 3.75 | A, over the box | 63 | 54 (-9) | 55 (-8) | 63 (+0) |
| 216 | 9.00 | A, second box | 17 | 15 (-2) | 18 (+1) | 18 (+1) |
| 228 | 9.50 | A, second box | 20 | 18 (-2) | 19 (-1) | 20 (-0) |
| 240 | 10.00 | A, hand on the dolly | 13 | 12 (-1) | 12 (-1) | 11 (-2) |
| 384 | 16.00 | B, going down | 45 | 46 (+1) | 44 (-1) | 45 (+0) |
| 396 | 16.50 | B, going down | 81 | 86 (+5) | 80 (-0) | 84 (+3) |
| 402 | 16.75 | B, deepest | 92 | 95 (+3) | 89 (-3) | 93 (+1) |
| 408 | 17.00 | B, deepest | 89 | 95 (+6) | 89 (-0) | 95 (+6) |
| 414 | 17.25 | B, coming up | 85 | 88 (+3) | 84 (-1) | 89 (+4) |
| 420 | 17.50 | B, coming up | 73 | 69 (-4) | 70 (-3) | 74 (+1) |
| 426 | 17.75 | B, coming up | 46 | 45 (-1) | 46 (-0) | 48 (+2) |
| 438 | 18.25 | B, at the bell | 14 | 15 (+1) | 15 (+1) | 14 (+0) |

Values are the smoothed `trunk_deg` of `sample_angles.csv` from the default command, with only
the weights changed.

</details>

### Model size

The accuracy bar was the trunk angle within 10° of every labelled frame. Only the medium model
meets it, so it is the default even though it is the slowest. It matters most in shot A: the
clerk's deepest bend sits right on the 60° line (labels 62-71°). The medium model puts 1.2 s of
it over 60° (2.67-3.79 s; the labels say over 60° from frame 66 to frame 90, 2.75-3.75 s); the
nano and small models read its peak as 58° and 57° and report **no** time over 60° and no risky
time for the clerk. On shot B all three agree within a few degrees (peak 95° / 89° / 95°, 1.4-1.5
s over 60°).

| Weights | Size | Labels within 10° | Shot A peak | Over 60° (A / B) | Bends |
|---|---|---|---|---|---|
| `yolo26n-pose.pt` | 8 MB | 14 / 17 | 58° | 0.0 / 1.4 s | 2 (the 0.3 s one at the start is dropped) |
| `yolo26s-pose.pt` | 23 MB | 14 / 17 | 57° | 0.0 / 1.4 s | 2 (the same) |
| `yolo26m-pose.pt` | 47 MB | 17 / 17 | 65° | 1.2 / 1.5 s | 3 |

### Bends, views and the cut, by eye

The clip was stepped through in 0.25-0.5 s steps (contact sheets, and the annotated output).

- **Bends: 3 of 3, no false ones.** Bend 1 is the lift from behind the hedge, already under way
  on the first frame and finished by about 0.4 s by eye (detected 0.04-0.29 s; at 0.29 s it is
  just long enough to be kept, the smaller models drop it). Bend 2 is the box set down on the
  dolly, by eye about 2.0-4.3 s (detected 2.08-4.21 s). Bend 3 is the courier's box put down at
  the gate, by eye about 15.8-18.1 s (detected 15.83-18.04 s). All three are stoops with the knees
  nearly straight, as the scout's review of the footage had said: **bent back** is right for
  all three. Not bends, and not reported: the second box set on top of the first (9.0-9.5 s, the
  trunk at about 20°), tilting and pulling the dolly, walking, ringing the bell.
- **Knee at the deepest point.** Shot B's 142° was checked on frame 405 by eye: 142°, 7° above
  the 135° line. Shot A's knees are straight (174°).
- **View check: 4 frontal stretches, all real.** 0.67-1.08 s (the clerk carrying the box towards
  the camera), 4.46-4.79 s (turning round at the dolly), 7.00-7.58 s (the second box, towards the
  camera), 20.96-21.71 s (the courier walking towards the camera). On 30 frames checked one by one
  around these stretches, the label (side, three-quarter, frontal) matched what is seen on 28; on
  one (20.75 s) the courier already faces the camera but the ratio is 0.51 (three-quarter), and on
  one (1.25 s) the box covers his shoulders and the view is unknown. No bend falls into a frontal
  stretch on the sample.
- **The cut** at 13.62 s is the first frame of shot B: the frame change there is 0.24; anywhere
  else in the clip, hand-held shot A included, it is at most 0.02.

**Thresholds tuned on these clips.** `frontal_ratio` (0.58) sits between the highest (smoothed) ratio
of the three-quarter squat clip, 0.55, and the frontal peaks of the sample, 0.59-0.65: a narrow
margin. `straight_knee_deg` (135) follows the scout's finding that 150 would call shot B's
142° stoop a semi-squat. `bend_trunk_deg` (30) keeps the 20° lean of the second box out, and
`smoothing_seconds` (0.125) was shortened from 0.25 s after the hand labels showed the longer
window lagging up to 11° on the fast rise of shot B.

### CPU and GPU

The default command was run on the GPU (`.venv`) and on a CPU-only install (`.venv-clean`).
`sample_summary.csv` and `sample_bends.csv` are identical, both runs measured the same 572
person-frames with the same view on every one, and the trunk angles differ by at most 0.1°.

## Limitations

- **Not an ergonomic assessment.** Two angles in the image are not a risk score: the load, how
  often and how long someone lifts, twisting, reach and the lower back's own curve are not
  measured, and no standard method (such as the NIOSH lifting equation or REBA) is computed.
- **Angles in the image, not in the body.** The trunk and knee angles are the true ones only when
  the body bends across the image. Seen from three-quarters they read low: a 60° bend at 45° from
  the side shows as about 51°. The frontal check removes the worst views, not the error of the
  three-quarter ones (the clip's first bend, and the squat clip, are three-quarter). A camera
  that is tilted, rolled or looks down from high up moves "vertical" too.
- **Few clips, one person each.** The bent-back class was checked on three bends in two shots,
  the bent-knee class on five squats without a load, and the semi-squat class only in the unit
  tests. Several people at once are covered only by the unit tests.
- **The frontal threshold depends on the build** (shoulder width against torso length) and has
  a narrow margin on these clips; a broad-shouldered person seen from three-quarters may be
  flagged frontal, a narrow one seen from the front may not.
- **Hidden joints are guessed.** When the box, a hedge or the other arm hides a shoulder or hip,
  the model still places it; the smaller models put the far shoulder on the upper back and read
  the trunk too upright. That is why the default is the medium model, which makes a CPU run slow.
- **Short or open-ended bends.** Bends under 0.3 s are dropped; a bend already under way at the
  start of the clip is reported from the first frame (bend 1), and the panel counts a bend only
  0.3 s after it ends (it might still merge with the next one).
- **Cuts.** A hard cut is found; a dissolve, or a whip pan or flash that changes nearly the whole
  picture, is missed or taken for a cut.

## Sample video

Two stock shots joined with a hard cut at 13.6 s:

- **Shot A (0-13.6 s):** ["Parcel clerk placing boxes on a loading dolly"](https://mixkit.co/free-stock-video/parcel-clerk-placing-boxes-on-a-loading-dolly-31267/)
  (Mixkit 31267) by Ruben Velasco (Mixkit profile `rubenvelasco`), on [Mixkit](https://mixkit.co/),
  free for commercial or personal use under the Mixkit Stock Video Free License, as the page
  states; no date is shown. Used: 0-13.6 s of the 1280×720, 24 fps download (14.1 s).
- **Shot B (13.6-23.9 s):** ["Video of man putting box in front of the gate"](https://www.pexels.com/video/video-of-man-putting-box-in-front-of-the-gate-5043440/)
  (Pexels 5043440) by Artem Podrez, on Pexels, published 6 August 2020, free to use under the
  [Pexels License](https://www.pexels.com/license/). Used: 0-10.3 s of the 1280×720, 30 fps
  download (10.9 s), converted to 24 fps.

**Changes.** A throwaway script joined the two parts with the ffmpeg bundled with
`imageio-ffmpeg` (`python -m core.media` cuts clips but does not join them), without audio, into
a near-lossless intermediate, which `python -m core.media clip` then re-encoded:

```bash
ffmpeg -ss 0 -t 13.6 -i 31267-720.mp4 -ss 0 -t 10.3 -i 5043440-720.mp4 -filter_complex \
  "[0:v]scale=1280:720,setsar=1,fps=24,format=yuv420p[v0];
   [1:v]scale=1280:720,setsar=1,fps=24,format=yuv420p[v1];[v0][v1]concat=n=2:v=1:a=0[out]" \
  -map "[out]" -an -map_metadata -1 -c:v libx264 -preset slow -crf 12 reel.mp4
python -m core.media clip reel.mp4 assets/lifting-posture/sample.mp4
```

Nothing was cut out of or added inside either shot. The final file is H.264, 1280×720, 24 fps,
574 frames, 4.4 MB, with no audio or metadata. The demo GIF, the chart and the annotated outputs
are derived from it. The squat clip of the second command is
[exercise-counter's sample](../exercise-counter/README.md#sample-video) (CC BY-SA 4.0), used in
place and not copied into this project.

## Licence notes

The code in this folder is AGPL-3.0, like the rest of the repository. The default model,
`yolo26m-pose.pt`, is downloaded from Ultralytics on first run and is not part of the repository;
Ultralytics publishes its pretrained models under AGPL-3.0 (or its Enterprise licence). According
to the [Ultralytics pose docs](https://docs.ultralytics.com/tasks/pose/), the YOLO26 pose models are
pretrained on the [COCO](https://cocodataset.org/) keypoints dataset. COCO's
[terms of use](https://cocodataset.org/#termsofuse) license the annotations under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) and state that the COCO Consortium does
not own the copyright of the images, whose use must abide by the Flickr Terms of Use. Whether such
terms reach weights trained on the data is not settled; check them for your use. The Mixkit
Stock Video Free License and the Pexels License allow the two shots to be used and modified for
free, but not to be redistributed unaltered as stock footage; they are included here only cut,
joined and re-encoded, as the demo's input. See also
[Pretrained weights](../../README.md#pretrained-weights) in the main README.
