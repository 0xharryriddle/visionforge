<sub>[visionforge](../../README.md) › Safety, sport and camera operations</sub>

# Camera health

Every other project in this repository assumes the camera is fine. This one watches the camera
itself and says, frame by frame, when the picture is no longer usable: **blurred**, **blocked**,
**moved**, **too dark**, **washed out**, **frozen**, or cut to another **scene**. It uses
classical image measures (OpenCV and numpy) and no neural network, so it runs on any CPU and
can sit in front of any other project.

<p align="center"><img src="../../assets/camera-health/demo.gif" alt="Camera health demo"></p>

> [!NOTE]
> **The faults in the demo are SIMULATED.** The sample is a healthy fixed camera, and `run.py`
> degrades its frames on purpose before the detector sees them; `--no-faults` analyses a video
> as it is.

| On the sample | Checked against | Time, CPU / GPU | Model |
|---|---|---|---|
| 4 of 4 simulated faults, no false alarm | the known simulated faults; 11 other clips | 6 s / 6 s (CPU code only) | none (OpenCV and numpy) |

**Pipeline:** (optional fault injection) → per frame, at 640 px: a 16 × 9 grid of contrast,
sharpness and brightness, a registration of the view against a reference image, and the
change from the previous frame → each measure against its own **baseline**, learned in the
first 2 s and then following slow changes (clouds, dusk) only while nothing is wrong → one
**debounced state with hysteresis** per fault kind (hold 0.5 s to raise, clear 1 s to end) →
events with a start, an end and a worst value ([`logic.py`](logic.py)).

**Contents:** [Quickstart](#quickstart) · [Interactive app](#interactive-app) · [Configuration](#configuration) · [How it works](#how-it-works) · [Measured](#measured-on-the-sample-video) · [Limitations](#limitations) · [Sample videos](#sample-videos) · [Licence notes](#licence-notes)

## Quickstart

From the repository root, after `pip install -e .` (see the [main README](../../README.md)):

```bash
python projects/camera-health/run.py
```

This processes the 20-second motorway clip of [vehicle-counting](../vehicle-counting) (reused,
not duplicated) with four simulated faults. To show the detector working, and to know the right
answer exactly, `run.py` degrades the frames on purpose *before* the detector sees them: a blur
from 4 to 7 s, a cover over 30 % of the picture from 8.5 to 11.5 s, a 20-pixel shift of the view
from 13 to 16 s and a frozen picture from 17 to 19 s. The video says so in a yellow caption
while each fault is on.

In the video, a banner names the state (*CAMERA OK*, *LEARNING THE BASELINE*, or the alarms
with the time their condition began), small meters at the bottom left show each measure against
its threshold (white tick), the cells that went flat are outlined while *blocked*, and while
the view is shifted its old outline and an arrow (4× the shift) show where the reference view
is now.

Nothing is downloaded: there are no weights. It writes to `outputs/camera-health/`:

| File | Content |
|---|---|
| `sample_annotated.mp4` | the video with the state banner, the simulated-fault caption, the meters, the flat cells and the shift |
| `sample_summary.json` | settings, analysis size and grid, frames analysed and repeated, analysis cost per frame, every event, seconds per kind, and the simulated faults with how each was found |
| `sample_summary.csv` | one row per event: `kind,label,start_s,raised_s,end_s,duration_s,worst,unit,note,open,simulated_fault` |
| `sample_measures.csv` | one row per frame: `time_s,frame,state,analysed,luma,brightness,clipped,sharpness,blocked,blocked_new,shift_px,inliers,change,still_s,simulated_fault` |
| `sample_faults.csv` | one row per simulated fault: `fault,what,from_s,to_s,expected,found,delay_s,onset_error_s,detected_s,fault_s,worst,also` (only with faults) |
| `sample_chart.png` | the measures over time with their thresholds, the simulated faults and the detected events |

An event is dated from when its condition began (`start_s`); `raised_s` is when the alarm went
up (after the 0.5 s hold); `worst` is the worst value of its measure (smallest sharpness, largest
shift, ...) in `unit`; `open` marks an event still on at the end of the video.

Expected result (CPU and GPU environments print the same tables):

```
kind       label  start_s  raised_s  end_s  duration_s   worst                               unit  note   open  simulated_fault
-------  -------  -------  --------  -----  ----------  ------  ---------------------------------  ----  -----  ---------------
blur     blurred    4.167     4.667    7.0       2.833   0.102               sharpness x baseline        False             blur
blocked  blocked      8.5       9.0   11.5         3.0   0.272  share of textured cells gone flat        False            cover
moved      moved     13.0      13.5   16.0         3.0  17.546    px displacement (-1: view lost)        False            shift
frozen    frozen     17.0      18.0   19.0         2.0   1.967              s without a new frame        False           freeze

Simulated faults against what was detected (delay = alarm time - fault start):
fault                          what  from_s  to_s  expected  found  delay_s  onset_error_s  detected_s  fault_s  also
------  ---------------------------  ------  ----  --------  -----  -------  -------------  ----------  -------  ----
blur    blur sigma 4 px, 0.5 s ramp     4.0   7.0   blurred   True    0.667          0.167       2.833      3.0
cover                     cover 30%     8.5  11.5   blocked   True      0.5            0.0         3.0      3.0
shift                   shift 20 px    13.0  16.0     moved   True      0.5            0.0         3.0      3.0
freeze               frozen picture    17.0  19.0    frozen   True      1.0            0.0         2.0      2.0
events that match no simulated fault: 0
```

![Chart of the sample](../../assets/camera-health/chart.png)

Reading it:

- **All four faults are found as the right kind, and nothing else is reported.** The alarms go
  up 0.5 s after the fault starts (the hold time), 1.0 s for the frozen picture (a picture must
  stand still for 1 s before it is a freeze), and end when the fault ends.
- **The blur is dated 0.17 s late** because it ramps in over 0.5 s: sharpness crosses
  0.55 × its baseline a third of the way up the ramp. At full strength the sharpness is 0.10 ×
  the baseline.
- **The cover** made 27 % of the textured cells go flat (the threshold is 20 %); brightness and
  sharpness barely move, because they are measured on the cells that kept their texture.
- **The shift** reads 17.5 px for a 20 px shift: the registration runs at half resolution and
  the 4-6 px shake of the bridge the camera stands on adds to or takes from it. That shake is
  the 3-5 px baseline of the *shift* strip.
- **One repeated frame is not a freeze.** The clip stores 25 fps footage at 30 fps, so every
  sixth frame repeats the one before (60 of 600 frames): the *no new frame* strip stays at 0
  until 17 s.

## Interactive app

```bash
python projects/camera-health/app.py
```

Opens a Gradio app (http://127.0.0.1:7860; set `GRADIO_SERVER_PORT` for another port). Pick one
of the repository's sample clips (fixed cameras first, then clips with real camera motion and
cuts) or upload a video, choose the simulated faults - the scripted ones of `config.yaml` (timed
for the bundled sample, so on any other video this choice analyses the video as it is), up to
three of your own (kind, from, lasting, strength from mild to strong), or none - and get the
annotated video, the events, how each simulated fault was detected, the chart and the files.

## Configuration

Everything lives in [`config.yaml`](config.yaml), which comments every threshold. There is no
model, so there is no `model:`, `tracker:` or `annotation:` section; the main keys:

| Key | Default | Meaning |
|---|---|---|
| `source` | `../../assets/vehicle-counting/sample.mp4` | input video (relative to the config file), webcam index or stream URL |
| `output_dir` | `../../outputs/camera-health` | where results are written |
| `faults` | blur, cover, shift, freeze | simulated faults: `kind` (`blur`, `cover`, `shift`, `dark`, `bright`, `freeze`), `start`, `end`, `strength`, and `ramp`, `opacity`, `corner`, `direction_deg`, `rotation_deg`; `[]` for none |
| `detect.long_side`, `detect.cell_px` | `640`, `40` | analysis size and grid cell size (16 × 9 cells on 16:9 video) |
| `detect.learn_seconds` | `2` | the baselines are learned this long at the start, after a cut and after a new view is accepted; nothing is reported meanwhile |
| `detect.hold_seconds`, `detect.release_seconds` | `0.5`, `1.0` | a condition must hold this long to raise an alarm and be clear this long to end it |
| `detect.adapt_*_s` | `30`, `10`, `60` | time constants with which the brightness, texture and sharpness baselines follow slow changes |
| `detect.blur_on` / `blur_off` | `0.55` / `0.7` | *blurred* below this sharpness × baseline, clear above |
| `detect.collapse_ratio`, `detect.blocked_on` / `blocked_off` | `0.35`, `0.2` / `0.12` | a cell has gone flat under 0.35 × its baseline contrast; *blocked* when that share of the textured cells rose by 0.2 |
| `detect.dark_on`, `detect.bright_on`, `detect.clipped_on` | `0.5`, `1.6`, `0.1` | *too dark* / *washed out* against the brightness baseline, or 10 % of the cells clipped to white; also `dark_level` / `bright_level` on the mean grey level |
| `detect.still_level`, `detect.frozen_seconds` | `0.02`, `1.0` | frames that differ by at most 0.02 grey levels on average are repeats; *frozen* after 1 s of them |
| `detect.cut_*` | | when a sudden change is another scene (see *How it works*) |
| `detect.moved_on_px` / `moved_off_px` | `10` / `6` | *moved* when the view is displaced this many pixels of the input frame |
| `detect.settle_seconds`, `detect.steady_px` | `5`, `4` | a new view steady this long becomes the reference, and the *moved* event ends ("new view accepted") |
| `overlay.meters`, `overlay.cells`, `overlay.shift` | `true` | what is drawn on the video |

Command-line flags override the file:

```bash
python projects/camera-health/run.py --no-faults --source my_video.mp4   # a video as it is
python projects/camera-health/run.py --fault blur 3 6 2.5 --fault dark 8 10 0.4
python projects/camera-health/run.py --source rtsp://camera/stream --no-faults --show
python projects/camera-health/run.py --set detect.moved_on_px=20         # any other key
```

`--fault KIND START END [STRENGTH]` replaces the faults of `config.yaml` and can be repeated.
`--weights`, `--confidence` and `--device` are rejected: nothing here uses a model or a GPU.
Run `python projects/camera-health/run.py --help` for the full list.

## How it works

All decisions are in [`logic.py`](logic.py); [`pipeline.py`](pipeline.py) wires the fault
injector, the detector and the drawing, and [`chart.py`](chart.py) draws the chart with OpenCV.

| Fault | Measure | Notes |
|---|---|---|
| frozen | mean absolute difference between consecutive frames (64 × 36 thumbnails) ≤ 0.02 grey levels | for 1 s. Compressed video of a static scene still changes by 0.003-0.08 levels from frame to frame, so a real repeat is far below anything a live picture does; on the static parking clip the longest run under the threshold is 3 frames. Repeated frames are not analysed further. |
| scene cut | the change between two frames that **no brightness mapping explains** (each colour channel of one thumbnail is rank-matched onto the other, in both directions; the residual is what is left), over 65 % of the picture, to a picture that still has texture (40 % of the cells), and which **under 30 % of the tracked corners follow** | A darkening, a gain change or clipping is explained by a mapping; a knocked camera is followed by the corners (*moved*); a sudden flat cover is *blocked*. A cut is an instant event; the baselines are relearned after it. |
| blocked | the share of the **textured** cells whose contrast (standard deviation over mean) fell under 0.35 × their baseline, minus that share's slowly moving reference | The rise must happen within about 2 s: a parked truck driving away and uncovering a flat wall raises the share slowly and moves the reference along. Clipped (when washed out) and black (when too dark) cells do not count. |
| blurred | the median over the textured cells of a **contrast-free sharpness** - mean \|Laplacian\| at 640 px over the mean gradient at a quarter of that - against its baseline | A darker picture or less contrast scales both and leaves the ratio alone; traffic changes a few cells, not the median. |
| too dark / washed out | the brightness of the cells that kept their texture against their baseline; the mean grey level against 25 / 220; the share of cells clipped to white | |
| moved | the displacement of the view against a **reference image** (the median of the frames of the learning period, so passing traffic is gone): up to 400 corners tracked with pyramidal Lucas-Kanade, checked forwards and backwards, and a RANSAC similarity fit; the shift is the largest displacement of the four corners and the centre of the frame | A consensus packed into a strip (a burned-in clock, a tree line) is not the view. A view that cannot be registered at all counts as moved if the picture still looks normal and differs from the reference. After 5 s steady at a new position the view becomes the reference and the event ends with "new view accepted". |

The baselines follow slow changes only while no fault condition is met, whether or not its
alarm has been raised yet, so a fault is never learned as normal. While the view is moving or the exposure is off, *blocked* and *blurred* are
not judged (their per-cell baselines no longer apply); while the picture is blocked, *blurred*
is not judged either.

**Simulated faults** ([`logic.py`](logic.py) `FaultInjector`): `blur` = Gaussian blur with
sigma `strength` px (optionally ramped in over `ramp` s); `cover` = a grey patch over `strength`
of the frame in a corner, blended at `opacity`; `shift` = a translation of `strength` px in
direction `direction_deg` plus a rotation of `rotation_deg` about the centre, the uncovered
border black; `dark` / `bright` = a gain of `strength`; `freeze` = the first frame of the fault
held until its end. `match_faults` then reports, for each fault, whether an event of the
expected kind overlapped it, the delay of the alarm, the error of the dated onset, the detected
duration and any other kind that fired meanwhile.

The tests in [`tests/test_camera_health.py`](../../tests/test_camera_health.py) need no model
and no sample video: on synthetic frames, the debouncer (hold, dating back, merging short
gaps, worst value), the measures (brightness leaves sharpness and contrast alone, blur lowers
sharpness, a cover flattens cells, the mapping residual ignores gain and clipping but not
another place), the registration (shift and rotation in pixels, another view lost, a strip
consensus rejected, a gain change tolerated); the monitor on synthetic traffic (nothing raised
with repeated frames, each simulated fault found as its kind within 1.5 s, a cut, a slow dusk,
a slowly revealed flat wall against a sudden one, a camera knocked to a new view and accepted);
the fault injector (ramp, cover geometry and opacity, shift, gains, freeze); the comparison of
events with faults; and end-to-end runs of the pipeline with and without faults.

## Measured on the sample video

600 frames, 1280×720, 30 fps, the default command end to end (decode + fault injection + measures + drawing +
H.264 encode):

| Hardware | Time | Speed |
|---|---|---|
| CPU - Intel Core i5-14600K | 6 s | 107.5 fps |
| GPU - NVIDIA RTX 5070 Ti | 6 s | 109.3 fps |

Both were measured in one session that ran every demo of the repository back to back on a
nearly idle machine: the six demos with earlier idle-machine timings came out within 6 % of them.

Nothing here runs on the GPU: the GPU row is the same CPU code run in the repository's CUDA
environment. The measures themselves cost about 5 ms per frame on average (95th percentile
8 ms), printed by every run and stored in the summary; the rest is decoding, drawing and
encoding.

The checks below ran the detector (the code of this folder, at the default settings) on eleven
sample clips of other projects, untouched and with simulated faults.

**1. False alarms on untouched clips.** Seven clips from cameras that should be fixed:

| Clip | Length | Events | Verdict |
|---|---|---|---|
| vehicle-counting (motorway, from a bridge) | 20 s | none | - |
| footfall-heatmap (crowd on a boulevard) | 13.2 s | none | - |
| zone-dwell-time (shopping centre) | 20 s | none | - |
| parking-occupancy (parking lot) | 20 s | none | - |
| turning-counts (junction) | 40 s | moved from 4.2 s to the end, worst 41 px | **real**: the view drifts slowly, by about 40 px over the clip (phase correlation between frames, then checked on the frames, below) |
| livestock-counting (cows) | 13.2 s | moved from 1.0 s to the end | **real**: hand-held, panning |
| conveyor-counting | 40 s | moved from 0.3 s to the end | **real**: hand-held (its README says so) |

![turning-counts at 2 s and at 19 s, with the same pixel grid](../../assets/camera-health/turning-counts-drift.png)

*turning-counts at 2 s and 19 s, the same crop and the same 50-pixel grid: the sign, the trees
and the kerb have moved by several grid cells.* So: zero false alarms on the four clips that
really are fixed; the three "fixed" clips that raised *moved* do move. A camera that drifts or
is held by hand is exactly what *moved* is for, but it means these three cannot be used for the
other checks.

**2. Simulated faults: right kind and delay.** Each fault kind was injected into four fixed
clips (traffic, crowd, shop, parking), one fault per run, from 5 to 9 s (the freeze from 5 to
7 s), at the default strengths (blur sigma 4 px with a 0.5 s ramp, cover 30 %, shift 20 px,
darken × 0.3, brighten × 2.5, freeze). Delay of the alarm after the fault started, in seconds:

| Fault → expected | vehicle-counting | footfall-heatmap | zone-dwell-time | parking-occupancy |
|---|---|---|---|---|
| blur → blurred | 0.67 | 0.67 | 0.72 | 0.67 |
| cover → blocked | 0.50 | 0.51 | 0.52 | 0.50 |
| shift → moved | 0.50 | 0.51 | 0.52 | 0.50 |
| darken → too dark | 0.50 | 0.51 | 0.52 | 0.50 |
| brighten → washed out | 0.50 | 0.51 | 0.52 | 0.50 |
| freeze → frozen | 1.00 | 1.01 | 1.00 | 1.00 |

All 24 were found as the right kind, with no other event in any run; the dated onsets were
exact except for the ramped blur (0.17-0.20 s late), and the detected durations matched the
faults (3.8 of 4.0 s for the ramped blur, all of it otherwise). The delays are the 0.5 s hold
(1 s for a freeze) rounded to whole frames (25 fps on zone-dwell-time).

**3. How weak a fault is still caught.** The same four clips, the same 4-second faults, the
strength stepped down; the weakest strength found as the right kind on each clip:

| Fault (steps tried) | vehicle-counting | footfall-heatmap | zone-dwell-time | parking-occupancy |
|---|---|---|---|---|
| blur sigma, px of the 720p frame (1, 1.25, 1.5, 2, 3) | 1.25 | 1.25 (2.4 s late) | 1.5 | 1.25 |
| opaque cover, share of the frame (10, 15, 20, 25 %) | 20 % | 25 % | 20 % | 25 % |
| cover of 30 %, opacity (60, 70, 80, 90 %) | 90 % | 90 % | 90 % | 90 % |
| shift, px (6, 8, 10, 12, 14) | 14 | 10 | 10 | 10 |
| rotation about the centre (0.25, 0.5, 0.75, 1°) | 0.5° | 0.75° (2.5 s late) | 1° | 1° |
| darken, gain (0.7, 0.6, 0.55, 0.5) | × 0.5 | × 0.55 | × 0.5 | × 0.5 |
| brighten, gain (1.6, 1.8, 2.0, 2.5) | × 1.8 | × 2.0 (1.7 s late) | × 2.5 | × 2.0 |
| freeze, s (0.9, 1.1) | 1.1 s | 1.1 s | 1.1 s | 1.1 s |

No weaker step raised an event of another kind. The limits follow from the thresholds and are
meant to be: a camera does not alarm for a 30 % dimmer evening or a 6-pixel wobble. A
semi-transparent cover (a dirty or misted lens) is caught only near-opaque, because the cells
behind it keep most of their texture; that is the main gap (see *Limitations*). A shift on the
bridge camera needs 14 px because its own 4-6 px shake pushes a 10-12 px shift back under the
release threshold. Brightening is caught later on bright scenes (the shopping centre needs
× 2.5) because cells that clip to white lose their texture and drop out of the brightness ratio
until 10 % of them are clipped. In separate runs, covers of 40-90 % were all found as
*blocked*; a 100 % cover makes every frame the same grey and is reported as *frozen*.

**4. Real events in other clips** (no simulated faults). Hand labels from a phase-correlation
motion series of each clip and the frames themselves:

| Clip | By hand | Detected |
|---|---|---|
| text-reading (reach stacker, port) | the camera moves at 12.5-13.8 s (about 76 px), in bursts at 24.0-26.4 s (about 170 px) and again from 31.4 s to the end; steady otherwise | moved from 12.51 s (alarm 13.01 s), ended 23.66 s "new view accepted"; moved from 24.12 s (alarm 24.63 s) to the end |
| wildlife-monitor (five trail-camera clips joined) | joins at 8, 18, 28 and 38 s | scene cut at 8.0, 18.0, 28.0 and 38.0 s; nothing else |
| fall-detection | hand-held throughout | moved from 0.3 s to the end |
| scene-parsing | filmed from a driving car | moved from 1.0 s to the end |

Both moves of the text-reading camera are found with the onset within 0.1 s of the hand label
(the second one starts at 24.0 s on the frames). The view after the first move only became the new reference at 23.7 s, 10 s after it
settled: from 17.6 s on, the view could often not be registered at all (`shift_px` = -1 in the
measures), most likely because the container truck in front of the camera covered more and
more of it, and each lost frame restarts the 5 s steadiness count. The third move comes before
the second view settled for 5 s, so it is part of the second event. Two of the wildlife joins are hard: at 28 s the same pond is filmed by the
same camera a day apart (elk, then deer), and the fox clip at 38 s is a dark night-vision
picture; all four are found, and the night clip, the letterboxed 4:3 clips and the burned-in
date strips raise nothing.

**CPU vs GPU environment.** Byte-identical per-frame measures, events and fault comparison.

## Limitations

- **The ground truth for faults is simulated.** Real blur comes with noise and focus breathing,
  real covers are dirt, spider webs, condensation or a hand, real darkness comes with noise and
  colour shifts. The injected faults show that the logic works, not how often a real fault of
  each kind is caught. The only real faults checked are camera motion and cuts (check 4).
- **Semi-transparent dirt or fog is missed** unless it is nearly opaque (check 3), and a cover
  under about 20 % of the frame is not reported.
- **A fully covered lens reads as *frozen***, not *blocked*: a uniform picture does not change
  from frame to frame. Both mean the camera shows nothing.
- **Learning.** Nothing is judged during the first 2 s or for 2 s after a cut or a newly
  accepted view; a fault already present at the start becomes the baseline. Faults that start
  within the first 2 s cannot be found (`run.py` warns).
- **Moving cameras.** A hand-held, panning or vehicle-mounted camera is *moved* for its whole
  length, and *blocked* and *blurred* are not judged while it moves. The project is for fixed
  cameras; for PTZ cameras the "new view accepted" rule ends each event 5 s after the camera
  settles.
- **Slow faults are learned.** The baselines adapt with time constants of 10-60 s while nothing
  is wrong, so dirt that builds up over hours, or a focus that drifts over minutes, is followed,
  not reported. Compare against a stored reference for that.
- **Thresholds are demo values**, set on these clips and the injected faults; a scene with
  little texture (fog, a blank wall, night) has fewer cells to judge and fewer corners to
  register.
- **Live streams that stop.** A stream that delivers nothing new for `detect.frozen_seconds` (1 s) or more
  and then resumes is reported as *frozen* over the gap (the frame index jumps with the wall
  clock). A stream silent for 10 s or more ends the run instead (the shared live reader,
  `core/video.py`, treats that as the end of the stream): the results are written, and no
  fault is reported for the silence at the end. Watch the process itself (or restart it) to
  catch a stream that has died.
- **Cost.** The measures take about 5 ms per frame on an idle CPU (15-50 ms on a busy one), a
  small share of the 33-40 ms a frame lasts at 25-30 fps, so one CPU core can watch several
  streams. Analysing every second or third frame would be enough for most of these faults.

## Sample videos

All clips are other projects' samples, used unchanged; see each project's credit and licence:

- [vehicle-counting: Sample video](../vehicle-counting/README.md#sample-video) (CC BY 3.0) -
  the default clip; the demo GIF, the chart and the annotated outputs are derived from it (with
  simulated faults added).
- [footfall-heatmap: Sample video](../footfall-heatmap/README.md#sample-video) (CC BY 3.0)
- [zone-dwell-time: Sample video](../zone-dwell-time/README.md#sample-video) (CC BY 3.0)
- [parking-occupancy: Sample video](../parking-occupancy/README.md#sample-video) (public
  domain, `PD-automated`)
- [turning-counts: Sample video](../turning-counts/README.md#sample-video) (CC0 1.0) - the
  drift image above is derived from it.
- [livestock-counting: Sample video](../livestock-counting/README.md#sample-video) (CC BY-SA 4.0)
- [conveyor-counting: Sample video](../conveyor-counting/README.md#sample-video) (CC BY-SA 4.0)
- [text-reading: Sample video](../text-reading/README.md#sample-video) (CC BY 3.0)
- [wildlife-monitor: Sample video](../wildlife-monitor/README.md#sample-video) (public domain,
  U.S. Fish and Wildlife Service)
- [fall-detection: Sample video](../fall-detection/README.md#sample-video) (CC BY-SA 4.0)
- [scene-parsing: Sample video](../scene-parsing/README.md#sample-video) (CC BY 3.0)

Annotated outputs of a clip are adaptations of that clip and follow its licence (share-alike for
the CC BY-SA ones). The chart contains no video content.

## Licence notes

There are no weights: camera-health uses no model, and its code is AGPL-3.0 like the rest of the repository.
