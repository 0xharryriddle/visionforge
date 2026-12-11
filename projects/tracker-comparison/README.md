<sub>[visionforge](../../README.md) › Under the hood</sub>

# Tracker comparison

Does the choice of tracker change the count? This project runs the detector **once** per frame
and feeds the **same detections** to the six trackers of Roboflow's
[`trackers`](https://github.com/roboflow/trackers) package (SORT, ByteTrack, OC-SORT, BoT-SORT,
C-BIoU, McByte), then counts with each of them exactly as the repository's counting demos do,
side by side.

<p align="center"><img src="../../assets/tracker-comparison/demo.gif" alt="Tracker comparison demo"></p>

| On the sample | Checked against | Time, CPU / GPU | Model |
|---|---|---|---|
| six trackers count 11-16 crossings (3-16 with defaults) | count by eye: 17-20 (footfall-heatmap) | 44 s / 29 s | `yolo26n-seg.pt`, 6.7 MB |

**Pipeline:** instance segmentation (YOLO-seg, the source project's model and classes) → boxes,
scores and classes copied to every tracker → per tracker: the repository's counting rule (line
crossing with `core.counting.LineCounter`, entry → exit gates, or distinct ids) and model-free
measures of the tracks (ids per object, track lengths, tracks that start mid-frame, probable
id breaks, the tracker's own time per frame).

**Contents:** [Quickstart](#quickstart) · [Fairness](#fairness-matched-settings-and-library-defaults) · [Interactive app](#interactive-app) · [Configuration](#configuration) · [How it works](#how-it-works) · [Measured](#measured-on-the-default-clip) · [Limitations](#limitations) · [Sample videos](#sample-videos) · [Licence notes](#licence-notes)

Each tile of the video is one tracker: boxes coloured by id (thick once counted), the line or
gates, and a header with the tracker's running count next to the count by eye, green when
inside it, amber or red when not.

The clips are the samples of six other projects, with their model, their line (or gates) and
their count by eye, copied into [`config.yaml`](config.yaml) with the place they come from.
Nothing is imported from another project folder, and no new model, dependency or video is
needed.

## Quickstart

From the repository root, after `pip install -e .` (see the [main README](../../README.md)):

```bash
python projects/tracker-comparison/run.py
```

This runs the default clip, the [footfall-heatmap](../footfall-heatmap) sample (a busy
pedestrian boulevard, 13.2 s), with all six trackers, each in two settings (see
[fairness](#fairness-matched-settings-and-library-defaults)), and writes to
`outputs/tracker-comparison/`:

| File | Content |
|---|---|
| `footfall-heatmap_annotated.mp4` | the grid: one 640×360 tile per tracker (matched settings) with its ids, its count and its time per frame |
| `footfall-heatmap_summary.json` | per tracker and settings: the constructor arguments used, the parameters with no counterpart, the count (and by direction), the error against the count by eye, the measures, every counting event (id, frame), every probable id break, the timing; and, for a line count, per tracker, the crossings where it disagrees with the reference tracker (ByteTrack; the first listed tracker when ByteTrack is not run), under `disagreements` (empty for gate and distinct-id counts) |
| `footfall-heatmap_summary.csv` | one row per tracker and settings (the table below) |
| `footfall-heatmap_tracks.csv` | one row per track: first and last frame, length, first and last position, mid-frame start / end |

Expected result (GPU run; the CPU run has the same counts and the same counting events, see
[measured](#measured-on-the-default-clip)):

```
tracker    settings  count  in  out  by_eye  error  ids  short_ids  median_track_s  mid_starts  breaks  rank
---------  --------  -----  --  ---  ------  -----  ---  ---------  --------------  ----------  ------  ----
ByteTrack   matched     16  10    6   17-20     -1   87         15            1.57          70      34     1
SORT        matched     15  10    5   17-20     -2  116         31            1.07          96      44     3
OC-SORT     matched     11   7    4   17-20     -6   63         11             1.8          47      15     7
BoT-SORT    matched     12   7    5   17-20     -5  104         32            0.83          85      54     6
C-BIoU      matched     12   7    5   17-20     -5   95         27            1.03          76      43     5
McByte      matched     12   7    5   17-20     -5   80         22            1.23          63      31     4
ByteTrack  defaults      5   2    3   17-20    -12   24          1            1.82          19       5    10
SORT       defaults     16  10    6   17-20     -1  146         48            0.87         123      75     2
OC-SORT    defaults      3   1    2   17-20    -14   31         16            0.47          25       8    12
BoT-SORT   defaults      5   2    3   17-20    -12   23          1             1.6          18       3     9
C-BIoU     defaults      4   2    2   17-20    -13   22          1            1.63          17       1    11
McByte     defaults      5   2    3   17-20    -12   22          1             1.7          17       1     8
```

The CSV also has the tracker's mean and 95th-percentile time per frame (`ms_mean`, `ms_p95`;
see the timing below). `error` is 0 inside the by-eye range and the distance to it outside;
`rank` sorts by `|error|`, then by fewer probable breaks, then by fewer ids.

### Every clip: `--clip all`

```bash
python projects/tracker-comparison/run.py --clip all          # about 10 min on the GPU
python projects/tracker-comparison/run.py --clip conveyor-counting vehicle-counting
python projects/tracker-comparison/run.py --clip turning-counts --trackers bytetrack cbiou
```

With more than one clip, each clip's four files are written as above (stem = clip name), plus
`benchmark.csv` / `benchmark.json` (one row per tracker and settings: the count and error on
every clip, the total `|error|`, breaks and ids, the rank) and `benchmark_chart.png`:

![Count per tracker and clip](../../assets/tracker-comparison/chart.png)

| Clip (source project) | What is counted | Count by eye, and where it comes from |
|---|---|---|
| `footfall-heatmap` | people crossing a line (both ways) | 17-20: [footfall-heatmap README](../footfall-heatmap/README.md#measured-on-the-sample-video), "roughly 9-11 "in" and 8-9 "out" crossings" |
| `vehicle-counting` | vehicles crossing a line | 21 (13 in / 8 out): [vehicle-counting README](../vehicle-counting/README.md#measured-on-the-sample-video), all 21 counted crossings "inspected one by one", and `yolo26x-seg.pt` gives the same count |
| `livestock-counting` | cows crossing a line | 8: [livestock-counting README](../livestock-counting/README.md#measured-on-the-sample-video), "Line crossings: 8 of 8" |
| `conveyor-counting` | suitcases crossing a line | 6: [conveyor-counting README](../conveyor-counting/README.md#measured-on-the-sample-video), "six cases come down the feed belt across the line" |
| `turning-counts` | complete entry → exit movements through three gates | 15: [turning-counts README](../turning-counts/README.md#measured-on-the-sample-video), "There are 15 complete movements" |
| `fruit-counting` | distinct lemon tracks of at least 5 frames | 31: [fruit-counting README](../fruit-counting/README.md#measured-on-the-sample-video), the last frame "shows about 31 lemons" |

Counts per clip, `--clip all` on the GPU (the CPU gives the same counts on the default clip;
the full benchmark was run on the GPU only). Bold: equal to the count by eye; no tracker reaches
the footfall range.

| Tracker | Settings | footfall (17-20) | vehicle (21) | livestock (8) | conveyor (6) | turning (15) | fruit (31) | Σ\|error\| | breaks | ids |
|---|---|---|---|---|---|---|---|---|---|---|
| ByteTrack | matched | 16 | **21** | **8** | **6** | 9 | 28 | 10 | 34 | 199 |
| SORT | matched | 15 | **21** | **8** | **6** | 9 | 29 | 10 | 46 | 241 |
| OC-SORT | matched | 11 | **21** | **8** | 5 | 9 | 32 | 14 | 18 | 184 |
| BoT-SORT | matched | 12 | **21** | **8** | 5 | 9 | 32 | 13 | 58 | 228 |
| C-BIoU | matched | 12 | **21** | **8** | 5 | **11** | 32 | 11 | 47 | 216 |
| McByte | matched | 12 | **21** | **8** | 5 | 10 | 32 | 12 | 33 | 201 |
| ByteTrack | defaults | 5 | 19 | **8** | 5 | 9 | 14 | 38 | 5 | 113 |
| SORT | defaults | 16 | **21** | **8** | **6** | 9 | **31** | 7 | 79 | 307 |
| OC-SORT | defaults | 3 | **21** | **8** | 2 | 5 | 24 | 35 | 10 | 140 |
| BoT-SORT | defaults | 5 | 19 | **8** | 3 | 8 | 14 | 41 | 5 | 116 |
| C-BIoU | defaults | 4 | 19 | 7 | 3 | 10 | 15 | 40 | 3 | 112 |
| McByte | defaults | 5 | 19 | **8** | 3 | 9 | 14 | 40 | 3 | 114 |

**What this says.**

1. **On easy clips the tracker does not matter.** With matched settings all six count the 21
   vehicles and the 8 cows; on vehicle-counting even the counting times agree.
2. **It matters with crowds, occlusion and weak detections** (footfall 11-16, conveyor 5-6,
   turning 9-11). The reasons are explained below with track ids; in short, ByteTrack and SORT
   keep or start tracks on weak detections that the BoT-SORT family and OC-SORT do not.
3. **The library defaults matter more than the tracker.** ByteTrack and the BoT-SORT family
   start a track only on a detection of score ≥ 0.7 by default, while these clips use detector
   thresholds of 0.2-0.3; with defaults they lose most of the footfall crossings and half the lemons. SORT
   (activation 0.25) and OC-SORT on vehicles are the exceptions. Compare trackers at matched
   thresholds, not at their defaults.
4. **A right count is not a clean track.** SORT with defaults has the smallest total error, but
   also by far the most ids (307) and probable breaks (79): a line count only needs an id to
   survive across the line, so fragmentation elsewhere costs nothing here, but it would in
   dwell times, speeds or a distinct-object count.
5. **ByteTrack, the repository's tracker, is best or tied in matched settings on four of six
   clips**; C-BIoU is better on turning-counts, and on fruit-counting the others are closer to
   the truth only through duplicates (see below). Those settings were tuned with ByteTrack, so
   this is not a neutral win.

## Fairness: matched settings and library defaults

Every tracker runs twice on the same detections:

- **matched**: the source project's `TrackerConfig` values are passed wherever a parameter of
  the tracker means the same thing; everything else stays at the library default.
- **defaults**: only the frame rate is passed (all six scale `lost_track_buffer`, 30 frames by
  default, by fps / 30).

**The source projects' settings were tuned with ByteTrack.** Every value under `clips.*.tracker`
was chosen, in its own project, by looking at ByteTrack's results on that clip. The matched
settings therefore favour ByteTrack, and a tracker that needs other values to do well is not
shown at its best here.

| `TrackerConfig` | ByteTrack | SORT | OC-SORT | BoT-SORT, C-BIoU, McByte |
|---|---|---|---|---|
| `track_activation_threshold` | same name | same name | `high_conf_det_threshold` (OC-SORT ignores detections below it; there is no separate activation) | same name |
| `high_conf_det_threshold` | same name | - (no low-score stage) | - | same name |
| `minimum_iou_threshold` | same name | same name | same name | - |
| `lost_track_buffer`, `minimum_consecutive_frames` | same name | same name | same name | same name |

In matched settings the BoT-SORT family also gets `instant_first_frame_activation=False`, so
tracks on the first frame need `minimum_consecutive_frames` too, as in every other tracker.

**Parameters with no counterpart** (left at the library default in both settings):

- **OC-SORT**: `direction_consistency_weight` (0.2) and `delta_t` (3), its observation-centric
  momentum.
- **BoT-SORT, C-BIoU, McByte**: three association thresholds instead of one,
  `minimum_iou_threshold_first_assoc` (0.2; McByte 0.1), `_second_assoc` (0.5) and
  `_unconfirmed_assoc` (0.3). The first and the unconfirmed ones apply to IoU × detection score
  ("fused"), not to plain IoU, so ByteTrack's `minimum_iou_threshold` cannot be carried over.
  These trackers also drop every detection with a score ≤ 0.1.
- **C-BIoU**: `buffer_ratio_first` (0.3) and `buffer_ratio_second` (0.5), how much the boxes
  are enlarged before the IoU.
- **BoT-SORT, McByte**: `enable_cmc` (on by default): camera-motion compensation by sparse
  optical flow on the frame. It is left on, as the library ships it; most of the six cameras are
  fixed, and its effect on the counts was not measured separately. It costs most of these two
  trackers' time per frame.
- **Off**: ReID (BoT-SORT's `reid_model`, needs extra weights) and McByte's mask manager (needs
  SAM / Cutie weights). McByte without its mask manager is close to BoT-SORT with a lower first
  threshold.

## Interactive app

```bash
python projects/tracker-comparison/app.py
```

Opens a Gradio app (http://127.0.0.1:7860; set `GRADIO_SERVER_PORT` for another port): pick a
sample clip (its line or gates and count by eye come with it) or upload a video, choose the
trackers and the settings, and get the grid video, the table and the JSON / CSV files. For your
own video, the chosen clip's model and tracker settings are used with a line you place with
sliders (or no line: distinct ids are counted). When only the first seconds of a sample are
processed, the count by eye (which is for the whole clip) is not compared.

## Configuration

Everything lives in [`config.yaml`](config.yaml); the main keys:

| Key | Default | Meaning |
|---|---|---|
| `clip` | `footfall-heatmap` | entry of `clips` to run (`--clip NAME ...` or `--clip all`) |
| `clips.<name>` | six entries | per clip: `source`, `model`, `tracker`, `count` (line or gates), `truth` (count by eye and its source), `measures`, `max_box_area`; merged under the top-level keys |
| `trackers` | all six | `bytetrack sort ocsort botsort cbiou mcbyte` (`--trackers`) |
| `settings` | `[matched, defaults]` | see [fairness](#fairness-matched-settings-and-library-defaults) (`--settings`) |
| `grid` | `matched` | which settings the video shows (`--grid`) |
| `reference` | `bytetrack` | the tracker the others are compared with, event by event (line counts); when it is not among `trackers`, the first listed tracker is used and a note says so |
| `tile_scale` | `0.5` | size of one tile relative to the input frame |
| `measures.border_margin` | `0.03` | a track starting this close to the border came in from outside |
| `measures.entry_zones` | per clip | where objects legitimately appear mid-frame (the far road); empty for the crowd |
| `measures.break_gap_seconds`, `break_distance` | `1.0`, `1.0` | a new id within 1 s and one box diagonal of where a lost track would be is a probable break |
| `measures.event_tolerance_seconds` | `1.0` | two trackers' crossings this close in time are the same event |

Command-line flags override the file. `--source` runs another video with the chosen clip's
model and tracker settings. The clip's count by eye is dropped, with a printed note, whenever
the run is not that whole clip counted with its own rule: `--source`, `--max-frames`, or a
`--line` / `--no-line` that changes the clip's line or gates:

```bash
python projects/tracker-comparison/run.py --clip vehicle-counting --settings matched
python projects/tracker-comparison/run.py --clip footfall-heatmap --source my.mp4 \
    --line 0.5 0.1 0.5 0.9 --set "model.classes=[person]"
python projects/tracker-comparison/run.py --clip footfall-heatmap --source my.mp4 --no-line  # distinct ids
```

Run `python projects/tracker-comparison/run.py --help` for the full list.

## How it works

| Step | Code | Notes |
|---|---|---|
| Detect | [`core/models`](../../core/models) | once per frame, with the clip's model, classes, confidence and input size; `max_box_area` as in conveyor-counting. Only boxes, scores and classes go on: copying full-resolution masks into twelve trackers per frame cost more than the trackers. |
| Track | [`zoo.py`](zoo.py) | `ComparedTracker` wraps each `trackers` class with the contract of `core.tracking.Tracker`: `update(detections)` returns only confirmed tracks, as rows of its input (masks and `data` stay aligned, the input is not modified), with the per-track class vote. It times the library's `update` call alone (`last_ms`). BoT-SORT and McByte also get the frame, for their camera-motion compensation. |
| Count | [`logic.py`](logic.py) | `CountKeeper`: a line (`core.counting.LineCounter`, once per id, as in the source projects), entry → exit gates (as turning-counts, without its id linking), or distinct ids of at least N frames (as fruit-counting). |
| Measure | [`logic.py`](logic.py) | model-free and unit-tested: `TrackTable`, `track_ends` (mid-frame starts and ends, outside the border margin and entry zones), `probable_breaks` (a track ends mid-frame and a new id starts within `break_gap_seconds` near where the old one would be, extrapolated with its velocity), `length_stats`, `timing_stats`, `truth_error`, `rank_rows`, `match_events`, `benchmark_rows`. |
| Draw | [`pipeline.py`](pipeline.py), [`benchmark.py`](benchmark.py) | the grid video; the chart (OpenCV, no new dependency). |

## Measured on the default clip

395 frames, 1280×720, 29.97 fps, `yolo26n-seg.pt` at `imgsz 960`, six trackers in two settings
(twelve tracker instances), the default command, end to end (decode + one inference + twelve tracker updates +
counting + drawing the 1920×720 grid + H.264 encode):

| Hardware | Time | Speed |
|---|---|---|
| CPU - Intel Core i5-14600K | 44 s | 9.0 fps |
| GPU - NVIDIA RTX 5070 Ti | 29 s | 13.4 fps |

Both were measured in one session that ran every demo of the repository back to back on a
nearly idle machine: the six demos with earlier idle-machine timings came out within 6 % of them.

In the same session footfall-heatmap's own default run (same model, input size and clip, one
tracker, no grid) took 38 s and 23 s. Most of the CPU time is the network, as in
footfall-heatmap; the GPU run is limited by the CPU work around it (twelve trackers, the
1920×720 grid, the encode).

The tracker's own time per frame (`ms_mean`, matched settings; GPU run / CPU run). These two
runs are not the timed session above: they were made while the machine was busy with other
programs, and times on another run differ:

| ByteTrack | SORT | OC-SORT | BoT-SORT | C-BIoU | McByte |
|---|---|---|---|---|---|
| 1.7 / 1.2 ms | 1.2 / 0.9 ms | 2.6 / 1.9 ms | 24.0 / 19.7 ms | 2.3 / 1.7 ms | 10.0 / 8.3 ms |

In the GPU run of the timing table above (13.4 fps, nearly idle machine) the same six took
0.6 / 0.5 / 0.9 / 11.7 / 0.8 / 4.9 ms: each two to three times less, in the same order. Compare
the trackers with each other within one run, not across runs.

BoT-SORT and McByte spend most of it in camera-motion compensation (sparse optical flow on the
frame, downscaled 2× for BoT-SORT and 6× for McByte); the four others are pure box arithmetic
and cost under 3 ms in both runs with 20-40 people in view.

**CPU vs GPU.** All twelve counts, the in / out split and every counting event (frame and
direction) are identical. The track measures (ids, short ids, mid-frame starts, breaks) differ
by at most one per row (ByteTrack matched: 88 ids
and 35 probable breaks on the CPU, 87 and 34 on the GPU), from a few detections whose score is
close to a threshold on one device and not the other.

### Where the trackers disagree, and why

Each line-count disagreement below (footfall, conveyor, vehicle, livestock) was found with the
JSON's `disagreements` (crossings that one tracker counts and ByteTrack does not, or the
reverse, within 1 s). That field only covers line counts and is empty for turning-counts
(gates) and fruit-counting (distinct ids): those cases come from each run's `events` (its
completed movements, its distinct ids) and the track table `<clip>_tracks.csv`, compared
with ByteTrack's. Every case was then followed frame by frame: the
detection scores of the object and the ids each tracker gives it, replayed from the same
detections. The footfall and fruit cases were also checked on the frames (crops and grid
frames); the conveyor, turning and vehicle ones only through the scores and ids. Ids are those of the run (`#20` = ByteTrack's
track 20). All in matched settings unless said otherwise.

<details>
<summary>Every disagreement followed with its ids and scores: footfall, conveyor, turning, fruit, vehicle and livestock</summary>

**footfall-heatmap: ByteTrack 16, SORT 15, OC-SORT 11, BoT-SORT family 12 (by eye 17-20).**

- **ByteTrack #20, "in" at 5.57 s.** A woman in white walking left in the mid-ground is hidden
  for about 0.4 s (frames 156-166) by two students walking in front of her. During the
  occlusion her detections score 0.22-0.25. ByteTrack keeps the track through the gap and
  re-associates the re-found detection (0.42) on the other side of the line: counted.
  BoT-SORT's track for her (#39) is lost at frame 153; its second stage, which uses the low
  detections, only matches tracks still being tracked (not lost ones), and the re-found
  detection would need IoU × score ≥ 0.2 to revive #39, so it starts a new id (#49) left of the
  line. Neither id crosses.
- **ByteTrack #8, "in" at 0.8 s.** During the crossing every detection of that person scores
  0.20-0.38, below the high threshold 0.4. BoT-SORT's id switches 8 → 13 at frame 16 and is
  lost at frame 20; the low detections cannot revive it.
- **ByteTrack #52 (7.64 s) and #85 (12.91 s).** BoT-SORT's ids for these people start late,
  right at the line (BoT-SORT #103 starts at frame 387 at x = 448.4 px; the line is at
  x = 448 px), so they never cross it. A new track in the BoT-SORT family must match high
  detections with IoU × score ≥ 0.3 to be confirmed, which weak detections (0.4-0.5) of a
  moving person do not reach for several frames.
- **OC-SORT** ignores detections below its threshold (0.3 here) altogether: it has no
  low-score stage, so the many 0.2-0.3 detections of this crowd are lost to it.
- **SORT, one extra "in" at 1.87 s (#24)**: a man in grey in the mid-ground behind the café
  tables, detected at 0.20-0.25 with a 9-frame gap, re-associated by SORT at IoU ≥ 0.1.
  Plausibly real but not confirmable by eye at this size.
- **Every tracker under-counts "out"** (4-6 against 8-9 by eye): those people are not, or only
  weakly, detected near the line, which no tracker can repair. The footfall-heatmap README
  reports the same.

**conveyor-counting: ByteTrack and SORT 6, the other four 5 (by eye 6).** All four miss the
case ByteTrack counts at 8.13 s (#3). It slides down the feed belt and is detected in only a few
frames, at 0.26-0.46, with gaps of 3, 9 and 13 frames, and moves 200 px between the last two
detections (frame 230 → 244). ByteTrack keeps #3 alive through the gaps and its Kalman
prediction plus the low IoU threshold (0.1) lets the last detection, below the line, join it.
BoT-SORT's id for the case disappears at frame 207; the later detections (0.26-0.43, all
below the high threshold 0.5, the default this clip keeps) cannot revive a lost track or confirm
a new one. OC-SORT drops
everything below 0.4. With library defaults (activation 0.7), cases detected at 0.25-0.6 never
start a track at all: 2-3 of 6 for OC-SORT and the BoT-SORT family.

**turning-counts: C-BIoU 11, McByte 10, the others 9 (by eye 15, of which 6 need
turning-counts' own id linking).** C-BIoU completes two movements that ByteTrack breaks:
a car from the far road to the left exit (1.8-7.5 s), where ByteTrack's id changes from #2 to
#7 after one frame without a match (frame 186), and a car from the far road to the side road
(7.4-16.1 s), which ByteTrack follows in three pieces (#8, #10, #14). C-BIoU enlarges the boxes
before computing the IoU (buffer ratios 0.3 and 0.5), so a box that jumps after a miss or an
occlusion still overlaps. This is the kind of break turning-counts repairs with its linking
step; these are probably two of its six linked movements, repaired here by the tracker itself.

**fruit-counting: ByteTrack 28, SORT 29, the other four 32 (by eye 31).** Closer to 31 is not
better here: in each of the four, 27-28 tracks last to the end of the clip, like ByteTrack's
28, and the other 4-5 are tracks that end mid-clip. In the close-up at the start, for instance, BoT-SORT
loses its #1 at frame 32 while ByteTrack keeps the same lemon; the lemon is then most likely
picked up again under a new id, more than 1 s later than the break measure looks. A
distinct-id count rewards fragmentation, so on this clip a few duplicates bring the count up to
the truth by accident.

**vehicle-counting, defaults: 19 for ByteTrack and the BoT-SORT family.** The two vehicles
counted at 3.7 and 6.1 s with matched settings are detected below 0.7 on their way to the line
(about 0.4-0.67), so with the default activation threshold 0.7 they never get a track. SORT
(0.25) and OC-SORT count all 21.

**livestock-counting, defaults: C-BIoU 7.** C-BIoU misses the crossing ByteTrack counts at
8.54 s (#11). Not investigated further.

</details>

### What the measures can and cannot say

- **The count against the count by eye is the only accuracy measure here.** It is
  ground truth for the count, from each source README, not for the tracks.
- **`trackers.eval` cannot be used on these clips.** The package's evaluation
  (`trackers.eval.evaluate_mot_sequence`: CLEAR MOT, HOTA, IDF1) matches the tracker's boxes to
  **box-level ground truth** in MOT format, frame by frame, and none of the six clips has any.
- **ids, short ids, mid-frame starts and probable breaks are proxies.** They need no ground
  truth but cannot tell a real new object from a broken track. In the footfall crowd, people
  constantly appear from behind others, so most mid-frame starts there are real; probable
  breaks (a new id where a lost track would be, within 1 s) are the better hint, and they can
  still pair two different people.

**Proposal (not built): a small hand-made ground truth.** Annotate boxes with persistent ids on
two clips, in MOT format (`frame,id,x,y,w,h,1,-1,-1,-1`), with CVAT or a similar tool:

- **conveyor-counting**, the six cases on the feed belt: about 150 frames around their
  crossings, at most 2 boxes per frame, about an hour of work. The disagreement above is there.
- **footfall-heatmap**, every 3rd frame (132 frames) of a band of ±150 px around the line,
  about 10-15 people per frame, about three hours.

Then `evaluate_mot_sequence(gt, tracker, metrics=["CLEAR", "HOTA", "Identity"])` per tracker,
on the tracker's output restricted to the annotated frames and band (anything outside would be
counted as false positives). That would give id switches and IDF1 per tracker instead of
proxies. The only code needed is an export of the `TrackTable` (ids and boxes per frame, which
the pipeline already keeps) to MOT format.

## Limitations

- **Six short clips, counted once.** Two to five disagreements per clip decide the ranking; a
  different clip, model or threshold could reorder it. This is a comparison on the repository's
  samples, not a benchmark of the trackers.
- **The matched settings favour ByteTrack** (tuned with it), and the BoT-SORT family's own
  three thresholds were not tuned at all. A fair "best settings per tracker" comparison would
  tune each tracker on a held-out clip.
- **No ReID, no mask manager.** BoT-SORT and McByte are run without their appearance and mask
  cues, which are what they are designed for in crowds. With them (and their extra weights) the
  footfall result could differ.
- **Detector errors limit every tracker.** All twelve runs under-count footfall "out" by people
  the detector misses near the line; a tracker cannot count what is not detected. On
  turning-counts the shortfall is mostly broken ids instead (see above).
- **Timings include camera-motion compensation** for BoT-SORT and McByte (most of their time).
  The tracker times are measured inside one Python process that also runs the detector and
  eleven other trackers, and they move with the machine's load (the GPU figures differ two to
  three times between the busy run and the idle one): compare them with each other within one run, not
  with published figures.
- **turning-counts without its id linking** (here the tracker itself is measured), so 9 is the
  expected ByteTrack result, not the project's 15.

## Sample videos

All six clips are other projects' samples, used unchanged; see each project's credit and
licence:

- [footfall-heatmap: Sample video](../footfall-heatmap/README.md#sample-video) (CC BY 3.0) -
  the default clip; the demo GIF is derived from it.
- [vehicle-counting: Sample video](../vehicle-counting/README.md#sample-video) (CC BY 3.0)
- [livestock-counting: Sample video](../livestock-counting/README.md#sample-video) (CC BY-SA 4.0)
- [conveyor-counting: Sample video](../conveyor-counting/README.md#sample-video) (CC BY-SA 4.0)
- [turning-counts: Sample video](../turning-counts/README.md#sample-video) (CC0 1.0)
- [fruit-counting: Sample video](../fruit-counting/README.md#sample-video) (CC BY-SA 4.0)

Annotated outputs of a clip are adaptations of that clip and follow its licence (share-alike for
the CC BY-SA ones). The chart contains no video content.

## Licence notes

- **`trackers`** ("Roboflow et al." in its package metadata), which provides all six trackers, is licensed
  **Apache-2.0** (the installed `trackers` 2.7.1 package metadata and its `LICENSE` file).
- **Ultralytics YOLO** and its pretrained weights (`yolo26n-seg.pt`, `yoloe-26n-seg-pf.pt`)
  are **AGPL-3.0**, like the code of this repository; see the
  [main README](../../README.md#licence). The COCO-trained `yolo26n-seg.pt` learned from COCO
  images, whose [terms of use](https://cocodataset.org/#termsofuse) say the COCO Consortium does
  not own their copyright and that their use must abide by the Flickr Terms of Use. For the
  training data of the open-vocabulary `yoloe-26n-seg-pf.pt` (used only by the
  `fruit-counting` clip), see the [fruit-counting](../fruit-counting/README.md) and
  [count-by-example](../count-by-example/README.md) READMEs.
- No weights or videos are stored in this project; the weights are downloaded by Ultralytics on
  first run.
