<sub>[visionforge](../../README.md) › Safety, sport and camera operations</sub>

# Ball trajectory

Follows the ball through a volleyball rally and cuts its path into **flights** between
**contacts**: how long each flight lasts, its highest point in the picture and the player
nearest the ball at each contact.

<p align="center"><img src="../../assets/ball-trajectory/demo.gif" alt="Ball trajectory demo"></p>

| On the sample | Checked against | Time, CPU / GPU | Model |
|---|---|---|---|
| 8 flights, 4 contacts with a player named | ball position labelled by eye on 120 frames: right on 61 of the 81 where it is visible, 3 off-ball marks | 299 s / 50 s | `yoloe-26s-seg-pf.pt`, 40 MB |

**Pipeline:** open-vocabulary detection of the ball and the players (YOLOE-26s, prompt-free)
→ player tracking (ByteTrack) → camera-motion compensation (homography from the floor and the
walls, players masked out; hard cuts start a new shot) → ball candidates filtered (shoes,
fixed spots) → local linking into tracklets → one ball path → cut into parabolic flights; a cut
is a contact → nearest player at each contact. Times are **video seconds**; with a configured
`time_scale` the table adds estimated real seconds and an apex height h = g·T²/8.

**Contents:** [Quickstart](#quickstart) · [Flights and contacts](#flights-and-contacts) · [Slow motion and time scale](#slow-motion-and-time-scale) · [Interactive app](#interactive-app) · [Configuration](#configuration) · [How it works](#how-it-works) · [Measured](#measured-on-the-sample-video) · [Limitations](#limitations) · [Sample video](#sample-video) · [Licence notes](#licence-notes)

## Quickstart

From the repository root, after `pip install -e .` (see the [main README](../../README.md)):

```bash
python projects/ball-trajectory/run.py
```

On first run this downloads one file, the prompt-free YOLOE-26 small checkpoint
`yoloe-26s-seg-pf.pt` (40 MB), into `weights/`. Nothing else is downloaded or installed.
**On a CPU the run takes about 5 minutes** (the ball is small, so the model runs at 1280
pixels; see [Measured](#measured-on-the-sample-video)); `--max-frames 150` gives a first look
in about a minute, and a GPU does the whole sample in under a minute. The run processes the
bundled 24-second sample (two clips of the same indoor practice joined by a hard cut) and
writes these files to `outputs/ball-trajectory/`:

| File | Content |
|---|---|
| `sample_annotated.mp4` | the video with the ball (yellow: detected, cyan: filled in), the flights drawn as they happen (the apex as a triangle, contacts as white crosses), the contact player highlighted, and a panel with the current flight's time |
| `sample_summary.json` | model, time unit and time scale with its note, shots and the cut, ball statistics, and every flight: start and end (kind, player, position), duration, apex, detected and filled frames, fit error, estimates |
| `sample_summary.csv` | one row per flight: `flight,start_s,video_s,start,end,apex_x,apex_y` (+ `est_real_s,est_apex_m` with a time scale) |
| `sample_ball.csv` | one row per frame: `time_s,frame,shot,status,x,y,flight` (`status` = detected, filled or none) |
| `sample_paths.png` | all flights over the first frame of each shot, numbered, with a table under each picture |

Expected output (a GPU run; CPU and GPU give the same flights, the timing line differs):

```
source  .../assets/ball-trajectory/sample.mp4
model   yoloe-26s-seg-pf.pt at 1280 on cuda:0
frame 72/727 ( 9.9%)
...
flight  start_s  video_s        start        end  apex_x  apex_y  est_real_s  est_apex_m
------  -------  -------  -----------  ---------  ------  ------  ----------  ----------
1          0.23      3.7  video start         #3     807      99        1.11        None
2          3.94     0.77           #3         #3     839     261        0.23        0.06
3           4.7      0.7           #3       lost     680      95        0.21        None
4          9.61     0.67      appears       lost     649      44         0.2        None
5         14.01     0.53          cut        #17     527     152        0.16        None
6         14.55     2.67          #17        #19     759     136         0.8        0.79
7         17.22     0.87          #19       lost     717       8        0.26        None
8         21.22     2.44      appears  video end     359      42        0.73        None

727 frames in 40.9s (17.8 fps end to end)
...
times are video seconds; est_* assume time_scale 0.3 (an estimate, see README)
```

<p align="center"><img src="../../assets/ball-trajectory/paths.png" alt="All flights of the sample, one picture per shot" width="900"></p>

## Flights and contacts

A ball in free flight draws a parabola in time, in the image too (a perspective view of a
parabola over a second or two stays close to one). The path is cut where one parabola stops
fitting and another begins; that point is a **contact**. Each end of a flight has a kind:

| End | Meaning |
|---|---|
| `#17` | a contact, with the tracker id of the player nearest the ball (within 0.35 × that player's box height of the box) |
| `contact, no player near` | a cut with nobody in reach; by default these are joined back into one flight (`flights.merge_unclaimed`), because a ball in the air turns only when something touches it |
| `appears` / `lost` | the ball was first found / not found again for over 1 s (it left the picture, or the detector lost it) |
| `cut` | the shot ends or begins (hard cut in the video) |
| `video start` / `video end` | the video starts or ends |

- **Duration** (`video_s`): from the first to the last frame of the flight. Only for a flight
  between two contacts (`complete` in the JSON) is it the real time between two touches; at
  `appears`, `lost` and the cut it is only the part that was seen.
- **Apex** (`apex_x`, `apex_y`): the highest point in the picture, judged with the camera
  motion removed and given in the pixels of the frame it happened in. It is the top of the
  path **on screen**: from an elevated camera, a ball moving away also rises on screen.
- **Player**: the tracker id shown in the video; the ids are ByteTrack's and change when a
  player is lost for long.

## Slow motion and time scale

The sample is slow motion. A blocker at the net (frames 252 to 315 and beyond, in the first
shot) is in the air for more than 2 seconds of video; a real block jump lasts 0.5 to 0.7 s. The
footage therefore runs about 3 to 4 times slower than real time: a real second is about 3 to 4
video seconds, so **real time ≈ 0.25 to 0.35 × video time**. The config uses **0.3** and calls
it an estimate (`time_scale_note`). Further signs that agree: the serve takes 3.7 video
seconds (1.1 s real at 0.3, a usual serve), and about 30 % of the frames are exact repeats,
which frame-rate conversion leaves behind.

Everything is therefore reported in **video seconds** (frame index / fps). Only the columns
named `est_*` use the time scale:

- `est_real_s` = `video_s` × `time_scale`;
- `est_apex_m` = g·T²/8 with T = `est_real_s`, for complete flights only. A ball that leaves
  and comes back at the same height rises for T/2 and falls for T/2, so it climbs g·(T/2)²/2.
  Air drag is ignored and the two contacts are assumed to be at the same height; for a short
  touch between two hits (flight 2 above, 0.06 m) the number means little.

A wrong scale changes these numbers a lot (the height goes with its square): at 0.25 flight 6
would be 0.67 s and 0.55 m, at 0.35 0.93 s and 1.07 m. Set `time_scale: null` (or
`--time-scale 0`) to drop the estimates, `1.0` for real-time footage.

## Interactive app

```bash
python projects/ball-trajectory/app.py
```

This opens a Gradio app at http://127.0.0.1:7860 (set `GRADIO_SERVER_PORT` for another port).
Upload a rally or click the sample, then choose the model (nano, small, medium), the inference
size, the names counted as the ball, the ball's confidence threshold, the time scale (0 = no
estimates) and how many seconds to process (30 by default: on a CPU the default model runs at
about 3 frames per second). You get back the annotated video, the flight table, the picture
of all paths and the JSON and CSV files.

## Configuration

Everything lives in [`config.yaml`](config.yaml). Pixel settings are given for a 720-pixel-high
frame and scaled with the frame height; seconds are video seconds. The main keys:

| Key | Default | Meaning |
|---|---|---|
| `source` | `../../assets/ball-trajectory/sample.mp4` | input video (relative to the config file) |
| `model.weights` | `yoloe-26s-seg-pf.pt` | prompt-free YOLOE; `yoloe-26n-seg-pf.pt` is faster but misses the ball more (see below) |
| `model.classes` | `[volleyball, person]` | the ball's name and the players' name, from the model's 4,585-name vocabulary |
| `model.options.synonyms` | `{volleyball: [basketball, handball]}` | names counted as the ball |
| `model.imgsz` | `1280` | inference size; the ball is 15 to 40 pixels across |
| `ball.confidence` / `players.confidence` | `0.1` / `0.3` | thresholds; low for the ball on purpose, the linker sorts the candidates out |
| `ball.foot_fraction` | `0.3` | drop ball candidates in the bottom 30 % of a player's box (bright shoes) |
| `ball.static_radius_px`, `ball.static_frames` | `6`, `12` | drop candidates that come back to one spot of the hall on 12 frames or more |
| `players.reach` | `0.35` | name a player at a contact only within 0.35 × their box height of the box |
| `camera.compensate` | `true` | remove the camera's tilt and zoom; `camera.cut_residual` (12) detects hard cuts |
| `linking.*` | | tracklet linking: gates, `min_points` (6), `max_inside` (0.5: a "ball" inside players' boxes most of the time is a head or a hand), `bridge_s` (1.0: longer without the ball ends a path) |
| `flights.penalty_px2` | `1500` | how much a cut must improve the parabola fit; larger = fewer contacts |
| `flights.merge_unclaimed` | `true` | join flights across a cut with no player in reach |
| `time_scale`, `time_scale_note` | `0.3`, "estimated ..." | real seconds per video second, and where that number comes from |
| `render.second_pass` | `true` | redraw the video once the flights are known, from frames kept in memory as JPEG (up to `render.buffer_frames`, 5,400) |

Command-line flags override the file:

```bash
python projects/ball-trajectory/run.py \
    --source rally.mp4 \
    --time-scale 1 \
    --imgsz 960 \
    --model yoloe-26n-seg-pf.pt \
    --device cpu \
    --set flights.penalty_px2=3000          # any other config key
```

Run `python projects/ball-trajectory/run.py --help` for the full list.

## How it works

| Step | Code | Notes |
|---|---|---|
| Detect | [`core/models/yoloe_seg.py`](../../core/models/yoloe_seg.py) | YOLOE-26s prompt-free restricted to `volleyball` (+ synonyms) and `person`, at 1280 pixels, confidence 0.1. |
| Track players | [`core/tracking.py`](../../core/tracking.py) | ByteTrack, for the ids named at contacts. |
| Camera motion | [`motion.py`](motion.py) | Corners on the previous frame outside the players' boxes, Lucas-Kanade optical flow, RANSAC homography, chained to the first frame of the shot. A poor fit (few inliers, or a large grey-level difference after warping) is a hard cut: a new shot with its own reference. Unit-tested on synthetic images. |
| Candidates | [`logic.py`](logic.py) `in_foot_zone`, `static_candidates` | Shoes and fixed spots (a red disc on the wall, a net hook) out. |
| Link | `link_tracklets`, `choose_ball` | Greedy, frame to frame, constant-velocity prediction in reference coordinates, closest pairs first; short pieces (tracklets). One ball per frame from the strongest tracklet that is long enough, moves, and is not mostly inside players' boxes. |
| Flights | `split_runs`, `segment_flights`, `build_flights`, `merge_unclaimed`, `attach_players` | Dynamic programming over all cut positions: each piece a least-squares parabola in time (x and y separately), plus a penalty per piece. Frames inside a flight without a detection are filled from its parabola. |
| Draw | [`pipeline.py`](pipeline.py) | First pass while the video is read (players and candidates); `finish` redraws it with the flights from the kept frames, and writes the ball CSV and the paths picture. |

**Why a second pass.** Which candidate is the ball, and where the contacts are, is only known
once the frames after a contact have been seen. `process` therefore only collects (candidates,
player boxes, the homography, and the frame as JPEG); the analysis runs in `table()` once the
video is done, and `finish` writes the annotated video again with the flights. A source longer
than `render.buffer_frames` (3 minutes at 30 fps) keeps the first-pass video (players and ball
candidates) and still gets the tables and the paths picture.

**Why local linking.** A best path over the whole video (one dynamic programme over all
candidates) was tried while the project was scoped and locked onto heads and the net: they are
detected on many more frames than the ball. Short tracklets that must move, must not live
inside a player's box and must hold six detections keep those out; the price is that a ball
held in the hands, or blurred during a spike, is not followed there.

**Why these names for the ball.** The prompt-free vocabulary rarely calls this ball a
"volleyball": on the labelled frames, YOLOE-26s finds it on 33 of 81 frames as "volleyball"
alone, and on 53 with `basketball` and `handball` added (the other ball names in the
vocabulary, such as "sports ball" or "beach ball", added one more frame and more false spots).

**Why YOLOE-26s at 1280.** Measured on the same labelled frames, through the whole pipeline:

| Model | Ball found by the detector (81 visible) | Ball right after the pipeline | Flights / contacts with a player | CPU, model only |
|---|---|---|---|---|
| `yoloe-26n-seg-pf.pt` at 1280 | 38 | 46 | 6 / 1 | about 6.8 fps |
| **`yoloe-26s-seg-pf.pt` at 1280** | **53** | **61** | **8 / 4** | about 3.4 fps |
| `yoloe-26s-seg-pf.pt` at 960 | 51 | about 59 | 7 / 3 | about 5.2 fps |
| `yoloe-26s-seg-pf.pt` + `yolo26s-seg.pt` "sports ball" | 58 | 63 | 9 / 5 | slower: two models per frame |

The nano model misses the ball on a third more frames and loses all but one contact. Adding a
second model (COCO "sports ball", the scout's best combination) finds the ball on two more
frames and one more short flight, for a second model run on every frame, so the default is
one model. At 960 pixels the small model is about 1.5 times faster on the CPU and nearly as
good on the sample (one flight and one contact fewer); `--imgsz 960` is the option to try when
the CPU time matters. "CPU, model only" was timed on 40 frames each, with other programs
running.

## Measured on the sample video

727 frames, 1280×720, 29.97 fps, `yoloe-26s-seg-pf.pt` at 1280, the default command end to
end (start-up, decode, inference, tracking, camera motion, analysis, both drawing passes,
H.264 encode):

| Hardware | Time | Speed |
|---|---|---|
| CPU - Intel Core i5-14600K | 299 s | 2.4 fps |
| GPU - NVIDIA RTX 5070 Ti | 50 s | 14.5 fps |

The timings were measured while other programs were using the machine, so idle they are
likely lower. The frame loop alone took 287.7 s on the CPU and 40.9 s on the GPU;
the rest is start-up, the analysis and the second drawing pass. The CPU and GPU runs give the
same 8 flights, contacts, players, times and apexes, and the same ball status on every frame
(positions within 0.1 pixel); the detector found 546 raw ball candidates on the CPU and 544 on
the GPU.

**Is it right?** I labelled the ball by eye on every 6th frame (122 frames; 2 left out as
unsure): the ball is visible on 81, not visible on 39 (out of the picture, or hidden). The
default run against those labels (a mark within 20 pixels of the ball counts as right):

- **Ball visible (81 frames): right on 61 (75 %)**, a mark off the ball on 3, no mark on 17.
  The 3 wrong marks are at 4.2 to 4.6 s, where the mark stays at a player's hand while the
  ball drops 25 to 50 pixels lower in front of another player. Most of the 17 misses are the
  spike and block at the net (8.4 to 9.4 s), where the ball is a blur in front of the
  blocker's hands, and a ball held or played inside a group of players.
- **Ball not visible (39 frames): no mark.** No head, shoe, knee or wall spot was taken for
  the ball on the labelled frames.
- **Flights**, compared with the rally watched frame by frame: in shot 2 all four flights are
  right (reception by #17, pass to #19, set out of the top of the picture, and the last rally
  at the net, cut by the end of the video). In shot 1 the serve (flight 1) and the ball played
  out of the top of the picture (flight 3) are right, as is the attack at 9.6 s (flight 4).
  But the serve ends where the ball passes in front of #3 at 3.9 s, where I could not see a
  touch, and the contact at 4.7 s is named #3 while the ball is played by the player jumping
  in front of her, whose box overlaps hers; flight 2 is that drop between the two. The
  two short flights of the block at the net (8.2 to 9.2 s) are missed.

The thresholds (synonyms, linking gates, `max_inside`, `min_points`, the flight penalty, the
merge of contacts without a player) were tuned on this clip, against these labels: the figures
above are not a test on unseen footage.

## Limitations

- **Tuned on one clip.** The ball names, gates and penalty come from the sample; another
  camera height, another ball colour or real-time footage will need other values.
- **The time scale is an estimate.** Real seconds and heights are only as good as
  `time_scale`; the default 0.3 suits the sample only.
- **2D only.** Apex and paths are in the picture; the height in metres comes from the flight
  time, not from the image.
- **A ball near players is hard.** A ball held, blurred in a spike, or in front of a group of
  players is often not found; the path is then filled from the parabola for up to 1 s, or
  ends (`lost`).
- **The named player is the nearest box in the picture,** not the one who touched the ball:
  when the ball is in front of two overlapping players, it can be the wrong one of the two.
  The ids are ByteTrack's, not shirt numbers.
- **Short flights** (under about 6 detections, 0.2 s of video) are not cut out, and a touch
  that barely changes the ball's course is not found.
- **Memory.** The second drawing pass keeps up to 5,400 frames as JPEG in memory (about 0.8 GB at
  720p); longer sources keep the first-pass video.
- **Slow on a CPU:** about 5 minutes for the 24-second sample (2.4 frames per second).

## Sample video

Two clips by **Pavel Danilyuk** on Pexels, both published 17 December 2020, free to use
under the [Pexels License](https://www.pexels.com/license/):

- ["Athletes Playing Volleyball"](https://www.pexels.com/video/athletes-playing-volleyball-6217183/)
  (Pexels 6217183): the whole clip, 13.5 s, the first shot of the sample;
- ["Top View of Athletes Practicing Volleyball"](https://www.pexels.com/video/top-view-of-athletes-practicing-volleyball-6217184/)
  (Pexels 6217184): the whole clip, 10.7 s, the second shot.

Changes: the 1280×720, 29.97 fps versions joined end to end with a hard cut at 13.5 s, audio
and metadata removed, re-encoded to H.264 with `python -m core.media clip` (24.3 s, 3.2 MB).
The footage is slow motion and about 30 % of its frames are exact repeats (see
[Slow motion and time scale](#slow-motion-and-time-scale)). The demo GIF, the paths picture
and the annotated outputs are derived from these clips.

## Licence notes

The code in this folder is AGPL-3.0, like the rest of the repository. The default model,
`yoloe-26s-seg-pf.pt` (and `yoloe-26n-seg-pf.pt` in the app), is downloaded from Ultralytics on
first run and is not part of the repository; Ultralytics publishes the YOLOE checkpoints under
AGPL-3.0. According to the [Ultralytics YOLOE documentation](https://docs.ultralytics.com/models/yoloe/),
they are trained on Objects365, GQA and Flickr30k; the page states no licence for that data.
The [Objects365 download page](https://www.objects365.org/download.html) makes the dataset
available for academic purposes only (its annotations are CC BY 4.0), and the
[Flickr30k](https://shannon.cs.illinois.edu/DenotationGraph/) images are provided for
non-commercial research and education. Check those terms before any commercial use; more in
[Pretrained weights](../../README.md#pretrained-weights). The Pexels License allows the two
clips to be used and modified for free, but not to be sold unaltered or redistributed on other
stock photo or video platforms; they are included here only joined and re-encoded, as the
demo's input.
