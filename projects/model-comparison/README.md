<sub>[visionforge](../../README.md) › Under the hood</sub>

# Model comparison

Does a bigger model change the count, and what does it cost? Every counting demo in this
repository defaults to the nano checkpoint. This project decodes each frame **once**, runs it
through several sizes of the same YOLO26 segmentation family (`yolo26n-seg.pt`,
`yolo26s-seg.pt`, `yolo26m-seg.pt`, `yolo26x-seg.pt` as an option), and gives every model its
**own** ByteTrack tracker and counter, built from the **same** settings: the source project's
detection thresholds, input size, tracker settings and counting rule. Only the checkpoint
changes between the tiles.

<p align="center"><img src="../../assets/model-comparison/demo.gif" alt="Model comparison demo"></p>

| On the sample | Checked against | Time, CPU / GPU | Model |
|---|---|---|---|
| nano 16 crossings, small 15 (medium 18 with `--models n s m`) | count by eye: 17-20 (footfall-heatmap) | 80 s / 18 s | `yolo26n-seg.pt` + `yolo26s-seg.pt`, 30 MB |

**Pipeline:** decode → per model: instance segmentation (timed around the model call) → the
source project's box filter → ByteTrack (a fresh one per model) → the source project's counting
rule (line crossings, or turning-counts' gate-to-gate movements with its id linking) → per
model: the count against the count by eye, every counting event matched in time against the
nano model's (added / lost), detection statistics and the cost (milliseconds per frame, the
ratio to nano measured on the same frames, weights size).

**Contents:** [Quickstart](#quickstart) · [Where the models disagree](#where-the-models-disagree-and-why) · [Interactive app](#interactive-app) · [Configuration](#configuration) · [How it works](#how-it-works) · [The cost](#the-cost) · [Measured](#measured-on-the-default-clip) · [Limitations](#limitations) · [Sample videos](#sample-videos) · [Licence notes](#licence-notes)

Each tile of the video is one model: boxes coloured by id (thick once counted), the line or
gates, and a header with its running count next to the count by eye (green when inside it,
amber when one off, red otherwise), its median time per frame, its ids and its detections on
this frame.

It is the sibling of [tracker-comparison](../tracker-comparison): same clips, same counting
rules, one other variable changed. The clips are the samples of five other projects, with
their model settings, their line (or gates) and their count by eye, copied into
[`config.yaml`](config.yaml) with the place they come from. Nothing is imported from another
project folder, and no new model family, dependency or video is needed.

## Quickstart

From the repository root, after `pip install -e .` (see the [main README](../../README.md)):

```bash
python projects/model-comparison/run.py
```

This runs the default clip, the [footfall-heatmap](../footfall-heatmap) sample (a busy
pedestrian boulevard, 13.2 s, where the models disagree most), with the nano and the small
model, and writes to `outputs/model-comparison/`:

| File | Content |
|---|---|
| `footfall-heatmap_annotated.mp4` | the grid: one 640×360 tile per model with its ids, its running count next to the count by eye, its time per frame |
| `footfall-heatmap_summary.json` | the source settings used for every model, the count by eye and its source; per model: the count (and by direction), every counting event (id, frame), the comparison with the reference (matched / added / lost events, with ids and times), detection statistics (per frame, score quantiles and histogram, the share below the tracker's high threshold), ids, short ids, probable breaks, the times (model call, network alone, tracker and counter, ratio to the reference) and the weights size |
| `footfall-heatmap_summary.csv` | one row per model (the table below) |
| `footfall-heatmap_events.csv` | one row per counting event of every model: `reference`, `matched` (with the reference's id and frame), `added` or `lost` |

On a fresh machine the default run downloads the two checkpoints into `weights/`:
6.7 MB (nano) + 23.5 MB (small) = **30 MB**. `--models n s m` adds 54.8 MB, `x` 142.1 MB.

Expected result (GPU run; the CPU run has the same counts and the same counting events, see
[measured](#measured-on-the-default-clip)):

```
model            weights_mb  count  in  out  by_eye  error  added  lost  det_per_frame  score_median  ids  short_ids  breaks  ms_model  ms_model_p95  x_reference  rank
---------------  ----------  -----  --  ---  ------  -----  -----  ----  -------------  ------------  ---  ---------  ------  --------  ------------  -----------  ----
yolo26n (nano)          6.7     16  10    6   17-20     -1                       18.12         0.425   87         15      34     64.79         81.31          1.0     1
yolo26s (small)        23.5     15   9    6   17-20     -2      0     1          20.12         0.494   90         10      33     68.48         84.14         1.07     2
```

`error` is 0 inside the by-eye range and the distance to it outside; `added` / `lost` are the
counting events this model has and the reference (nano, the first model) does not, and the
reverse, matched by direction within 1 s; `det_per_frame` and `score_median` describe the
detections the tracker gets; `ms_model` is the median time of the model call per frame,
`x_reference` the median over frames of this model's time divided by nano's on the same frame;
`rank` sorts by `|error|`, then by the cheaper model. The times in this block (`ms_model`,
`ms_model_p95`, `x_reference`) come from an earlier GPU run on a heavily loaded machine and are
not comparable with the idle-machine figures in [measured](#measured-on-the-default-clip); the
counts and events do not depend on the load.

### Every clip: `--clip all`

```bash
python projects/model-comparison/run.py --clip all --models n s m    # about 10 min on the GPU
python projects/model-comparison/run.py --models n s m               # the default clip, + medium
python projects/model-comparison/run.py --clip vehicle-counting --models n x
```

With more than one clip, each clip's four files are written as above (stem = clip name),
plus `benchmark.csv` / `benchmark.json` (one row per model: the count and error on every clip,
the total `|error|`, events added and lost against nano, the median time ratio to nano, the
rank) and `benchmark_chart.png`:

![Count and time per frame per model and clip](../../assets/model-comparison/chart.png)

| Clip (source project) | What is counted | Count by eye, and where it comes from |
|---|---|---|
| `vehicle-counting` | vehicles crossing a line | 21 (13 in / 8 out): [vehicle-counting README](../vehicle-counting/README.md#measured-on-the-sample-video), all 21 counted crossings "inspected one by one" |
| `footfall-heatmap` | people crossing a line (both ways) | 17-20 (9-11 in / 8-9 out): [footfall-heatmap README](../footfall-heatmap/README.md#measured-on-the-sample-video), "roughly 9-11 "in" and 8-9 "out" crossings" |
| `livestock-counting` | cows crossing a line | 8 (all in): [livestock-counting README](../livestock-counting/README.md#measured-on-the-sample-video), "Line crossings: 8 of 8" |
| `conveyor-counting` | suitcases crossing a line | 6 (all out, down the belt): [conveyor-counting README](../conveyor-counting/README.md#measured-on-the-sample-video), "six cases come down the feed belt across the line" |
| `turning-counts` | complete movements through three gates, with that project's id linking | 15 (far → left 10, far → side 2, left → far 1, left → side 1, side → far 1): [turning-counts README](../turning-counts/README.md#measured-on-the-sample-video), "There are 15 complete movements" |

These counts by eye were first collected in tracker-comparison's `config.yaml` and checked
again here against each source README; the directions for livestock and conveyor are read from
the same sentences (all eight cows walk past the same way, all six cases come down the belt).
fruit-counting is left out: its model is another family (open-vocabulary YOLOE, only nano and
small checkpoints), and its count of distinct ids rewards fragmentation, which tracker-comparison
showed brings the count up to the truth by accident; a model comparison there would mix the
two effects.

Counts per clip, `--clip all --models n s m` on the GPU (the CPU gives the same counts on the
default clip; the full benchmark was run on the GPU only). Bold: inside the count by eye.
`added` / `lost`: counting events against nano's, over the five clips. Time: the median over
the five clips of the per-frame ratio to nano, GPU and CPU (CPU: 60-frame runs of three clips,
see [the cost](#the-cost)).

| Model | Weights | vehicle (21) | footfall (17-20) | livestock (8) | conveyor (6) | turning (15) | Σ\|error\| | added | lost | time vs nano, GPU / CPU |
|---|---|---|---|---|---|---|---|---|---|---|
| `yolo26n-seg` (nano) | 6.7 MB | **21** | 16 | **8** | **6** | **15** | 1 | - | - | 1 / 1 |
| `yolo26s-seg` (small) | 23.5 MB | **21** | 15 | **8** | **6** | 14 | 3 | 0 | 2 | 1.05 / 1.9 |
| `yolo26m-seg` (medium) | 54.8 MB | **21** | **18** | **8** | **6** | **15** | 0 | 2 | 0 | 1.18 / 4.6 |

By direction, footfall: nano 10 in / 6 out, small 9 / 6, medium 10 / 8 (by eye 9-11 / 8-9).
On the other four clips every model has exactly the source project's split (13 / 8 vehicles,
8 cows in, 6 cases out, and the same five turning movements; small has one far → left less).
`yolo26x-seg` (extra-large, 142 MB, `--models n x` on the default clip): 17, 10 in / 7 out.

**What this says.**

1. **On three of five clips a bigger model changes nothing.** Vehicles, cows and suitcases
   are large and well separated: small and medium count the same objects as nano, event by
   event (every crossing matched within 1 s). The source READMEs found the same for `yolo26x`
   on the vehicles and for `s`/`m`/`x` on the cows.
2. **On the crowd, medium is the only one inside the count by eye** (18, against 17-20). It
   gets two "out" crossings that nano and small miss, both people walking side by side with
   someone else, whom the smaller models see as one box (see below). This is the error the
   footfall-heatmap README names as its main one.
3. **Small is not between nano and medium: it is the worst** (−1 on footfall, −1 on
   turning). Neither loss is a detection the small model cannot make: one is a person hidden
   for half a second whom small's tracker does not pick up again, the other a turning-counts
   link that misses its distance threshold by 6 pixels. Bigger models do not move every
   decision in the same direction; one or two such knife-edge events decide a whole row here.
4. **Bigger models detect more, and that costs ids.** Small and medium find 10-60 % more
   detections per frame than nano on every clip, with higher scores (median 0.49-0.51
   against 0.43 on footfall, 0.78 against 0.57 on conveyor). Where the extra detections are
   objects nobody counts (cows half hidden at the back of the herd, suitcases on the main
   carousel), they flicker in and out and double the ids: livestock 15 ids with nano, 33 with
   small and 11 probable breaks against 0; conveyor 18 against 34. A line count does not
   care; a distinct-object count or a dwell time would.
5. **The default thresholds were tuned with nano, and nano is the model that depends on them
   most.** See [the measured example](#thresholds-tuned-with-nano) below: raising them by 0.1
   costs nano 6 of its 16 footfall crossings and medium one.

## Where the models disagree, and why

Each disagreement below was found in the JSON's `vs_reference` (events one model counts and
nano does not, or the reverse, within 1 s), then followed frame by frame: every model's
detections and tracked boxes with their scores, logged per frame from the same run (GPU), and
2× crops of the source frames with each model's boxes drawn on them, looked at. Ids are those
of each model's own tracker (`n#20` = nano's track 20, `m#79` = medium's track 79). The line
on footfall is vertical at x = 448 px; "in" is walking right to left.

<details>
<summary>Every disagreement followed frame by frame: the footfall crowd, the turning-counts link, the extra ids on livestock and conveyor</summary>

**footfall-heatmap, medium +1 "out" at 8.78 s (m#47): a woman carrying a large white bag,
walking right next to another woman.** Medium picks her up at frame 250 left of the line, at
a score of only 0.23, partly hidden behind a man in a teal shirt and a woman in pink walking
the other way, and follows her across the line (frame 263). Nano and small see the pair only
once they are past the line (n#59 and s#59 start at frame 265, x = 466-467 px), as one box
around both women; that box never crosses, so neither counts. By frame 272 medium has two
boxes, one per woman. This is the "woman carrying a bag at 9 s" the footfall-heatmap README
lists among nano's missed "out" crossings.

**footfall-heatmap, medium +1 "out" at 11.34 s (m#79), and what nano's "in" at 11.11 s
really is.** A woman in white trousers and a man in a grey shirt walk left to right side by
side. Medium gives them two boxes from frame 315 on and counts both: the man (m#73) at frame
331, the woman (m#79) at frame 340. Nano and small see one box around both until frame 330
(n#46, s#67), which crosses and is counted "out" once (nano at 332). When the two separate,
nano's id #62 - until then a person standing in the background just right of the line
(bottom of the box at y = 469-471 px) - jumps onto the woman, who is left of the line
(frame 327 → 333, the bottom of the box drops to y = 489 px): the jump right to left over the
line is counted as an **"in"** for #62, and when the woman then really walks out over the
line, #62 has already been counted and nothing is added. Small does exactly the same with
its #69. Medium's own "in" at 11.41 s is that background person (m#33, a score of 0.24-0.56,
walking right to left from x = 466 to 410 px between frames 325 and 343), a real crossing
that the event matching pairs with nano's id jump because they lie 9 frames apart. So at
11 s nano and small count one real "out" and one id switch; medium counts two "out" and one
real "in". The footfall-heatmap README could not confirm its "in/out pair at 11.1 s" by eye;
this is what it was.

**footfall-heatmap, small −1 "in" at 5.57 s (n#20): the woman in white hidden behind two
students.** This is the person tracker-comparison follows at the same moment. She walks right
to left behind two students who walk the other way, and is hidden from frame 154 to 166. Nano
keeps finding her at 0.22-0.24 until frame 154, then loses her too, but its id #20 survives the
12-frame gap and is re-associated when she reappears (frame 168, x = 433 px, past the line):
counted. Small sees her more confidently before the occlusion (s#19, 0.29-0.75) but nothing at
all from frame 154 to 167 (one box covers her and the student next to her); at frame 168 it
detects her at 0.51 at the same place as nano, yet does not re-attach #19 and starts a new id
(#45, confirmed at frame 170) already past the line. Medium keeps one id through the
occlusion (m#36) and counts her. The difference is not what small can see but where its old
track's prediction ends up; one weak detection more or less before the gap decides it.

**turning-counts, small −1 far → left at 9.03 s: a link 6 pixels too far.** A car coming down
the far arm is hidden behind the orange truck waiting to turn (frames 219-245). turning-counts
links a new id appearing inside the junction to a vehicle lost there when it appears within
`link_distance` (0.1 × 1280 = 128 px) of where the lost one would be. Nano's new id (#9) starts
127.8 px from nano #4's predicted position: linked, and the joined route far → left is counted.
Small's track of the same car ends one frame later and slightly further on (s#6, frame 219),
its new id (#10) starts two frames earlier, and the distance is 133.8 px: no link, two
incomplete pieces, no movement. Medium links it. Both nano and small detect the car well
(scores 0.4-0.8 before and after); the loss is the linking threshold, tuned on nano's tracks
of this clip.

**livestock-counting and conveyor-counting: same counts, more ids.** Every crossing is matched
within 1 s by every model. Small and medium detect more objects that are never counted: cows
at the back of the herd (5.4 detections per frame for nano, 6.2-6.6 for small and medium)
and suitcases on the main carousel (2.8 against 3.9-4.4). These come and go behind other
objects, so the ids double (livestock: 15 → 33 / 32, with 11 / 10 probable breaks against 0;
conveyor: 18 → 34 / 39).

</details>

### Thresholds tuned with nano

The detection and tracker thresholds of each clip were chosen in its own project by looking
at nano's results, and bigger models score their detections higher (footfall median 0.43 for
nano, 0.49 small, 0.51 medium). One measured example, footfall, on the GPU, all three models
with the same changed thresholds:

| footfall-heatmap (by eye 17-20) | nano | small | medium |
|---|---|---|---|
| source settings (confidence 0.2, activation 0.3, high 0.4) | 16 (10 / 6) | 15 (9 / 6) | **18** (10 / 8) |
| all three raised by 0.1 (0.3, 0.4, 0.5) | 10 (6 / 4) | 11 (7 / 4) | **17** (9 / 8) |
| high threshold lowered to 0.3 | 15 (10 / 5) | 12 (7 / 5) | **19** (11 / 8) |

Medium stays inside the count by eye in all three settings; nano ranges from 10 to 16 and
small from 11 to 15. So the bigger model is not only more accurate here but much less
sensitive to the thresholds, and the source project's values are close to the best ones for
nano. A fair "best settings per model" comparison would tune each model on a clip it is not
evaluated on; this project deliberately keeps the source settings.

## Interactive app

```bash
python projects/model-comparison/app.py
```

Opens a Gradio app (http://127.0.0.1:7860; set `GRADIO_SERVER_PORT` for another port): pick a
sample clip (its settings, line or gates and count by eye come with it), tick the model sizes
(the smallest ticked is the reference), choose the device (`auto` or `cpu`) and how many
seconds to process, and get the grid video, the table and the JSON / CSV files. Loaded models
are kept between runs. When only the first seconds of a clip are processed, the count by eye
(which is for the whole clip) is not compared. On a CPU keep medium and extra-large to a few
seconds of video.

## Configuration

Everything lives in [`config.yaml`](config.yaml); the main keys:

| Key | Default | Meaning |
|---|---|---|
| `clip` | `footfall-heatmap` | entry of `clips` to run (`--clip NAME ...` or `--clip all`) |
| `clips.<name>` | five entries | per clip: `source`, `model`, `tracker`, `count` (line, or gates with turning-counts' `turning` rules), `truth` (count by eye, by direction, and its source), `measures`, `max_box_area`; merged under the top-level keys |
| `models` | `[n, s]` | sizes to compare, left to right (`--models`): letters of the clip model's family (`n s m l x`; `yolo26n-seg.pt` + `m` = `yolo26m-seg.pt`) or checkpoint files. The first is the reference the others' events are matched against |
| `model.weights` | `yolo26n-seg.pt` | the source project's checkpoint; the size letters are applied to its name (`--weights` changes the family) |
| `warmup` | `3` | calls of every model on a blank frame before the clock starts |
| `tile_scale` | `0.5` | size of one tile relative to the input frame |
| `measures.event_tolerance_seconds` | `1.0` | two models' counting events this close in time, in the same direction, are the same event |
| `measures.break_gap_seconds`, `break_distance`, `border_margin`, `entry_zones` | `1.0`, `1.0`, `0.03`, per clip | the probable-break measure, as in tracker-comparison |

Command-line flags override the file. `--source` runs another video with the chosen clip's
settings. The clip's count by eye is dropped, with a printed note, whenever the run is not that
whole clip counted with its own rule: `--source`, `--max-frames`, or a `--set` that changes the
clip's line or gates. `--set` reaches any key:

```bash
python projects/model-comparison/run.py --clip livestock-counting --models n s m x
python projects/model-comparison/run.py --models n m --set model.confidence=0.3
python projects/model-comparison/run.py --clip vehicle-counting --source my.mp4 \
    --set "count.line={start: [0.1, 0.6], end: [0.9, 0.6]}"
```

Run `python projects/model-comparison/run.py --help` for the full list.

## How it works

| Step | Code | Notes |
|---|---|---|
| Detect | [`pipeline.py`](pipeline.py) | Every model sees the frame right after it is decoded, in an order that rotates from frame to frame. `TimedYoloSegmenter` is `core`'s `yolo-seg` backend unchanged; it also keeps Ultralytics' own per-stage times. The clock runs around the whole `predict` call (Ultralytics preprocess, network, NMS, masks, conversion to `sv.Detections`), after `warmup` calls on a blank frame. |
| Filter | [`pipeline.py`](pipeline.py) | the source project's `max_box_area` (conveyor-counting); masks are dropped before tracking (nothing downstream uses them). |
| Track | [`core/tracking.py`](../../core/tracking.py) | one `Tracker` per model, all built from the clip's `tracker` settings. |
| Count | [`logic.py`](logic.py) | `CountKeeper`: `core.counting.LineCounter` (once per id, as the four line-counting projects), or `TurningCounter`, copied from [turning-counts](../turning-counts/logic.py) with its visits, U-turn rules and id linking. |
| Compare | [`logic.py`](logic.py) | model-free and unit-tested: `compare_events` (events matched to the reference's by direction and time, nearest first: matched, added, lost), `DetectionStats`, `TrackTable` / `track_ends` / `probable_breaks` (from tracker-comparison), `timing_stats`, `paired_ratio` (the median over frames of the per-frame time ratio), `comparison_rows`, `rank_rows`, `benchmark_rows`, `sized_checkpoint`. |
| Draw | [`pipeline.py`](pipeline.py), [`benchmark.py`](benchmark.py) | the grid video; the chart (OpenCV, no new dependency). |

**Reproduction first.** Before any comparison, the nano run here was checked against each
source project's own default run: on all five clips the count, the split by direction (or by
movement) **and every counting event (frame, tracker id, direction)** are identical to the
source project's output (GPU). The comparison therefore starts from exactly the numbers those
READMEs print.

**Why a per-frame ratio.** The machine this was built on was shared with other programs, so
absolute times are inflated and jump around. Every model runs on the same frame within a few
hundred milliseconds of the others, so a busy spell slows all of them alike; the median over
frames of `time(model) / time(nano)` on the same frame cancels most of it. The absolute times
are given too, with the load they were measured under.

## The cost

Time of the model call per frame relative to nano, measured on the same frames in the same
run (median over frames of the per-frame ratio), and the weights each model downloads:

| Model | Weights | CPU (i5-14600K): vehicle / footfall / livestock | GPU (RTX 5070 Ti): five clips |
|---|---|---|---|
| `yolo26n-seg` | 6.7 MB | 1 | 1 |
| `yolo26s-seg` | 23.5 MB | 1.86 / 1.92 / 1.79 | 1.04-1.16 |
| `yolo26m-seg` | 54.8 MB | 4.6 / 4.9 / 4.1 | 1.16-1.52 |
| `yolo26x-seg` | 142.1 MB | 8.2 / - / 6.4 | 1.39 (footfall) |

CPU: the first 60 frames of each clip (40 for `x`), `--device cpu`; GPU: the whole clips,
`--clip all --models n s m` and `--models n x`. The machine was heavily used by other programs
during all of these runs (every CPU core busy): nano's model call took 67-120 ms per frame on
the CPU instead of the 39 ms that livestock-counting's README measured on an idle machine, so
the absolute times are not given as results here. The ratios are the robust figure; they agree
with livestock-counting's idle per-frame times for small (73 / 39 ms = 1.9) and medium
(186 / 39 = 4.8), while its idle `x` (434 / 39 = 11) is well above the 6.4-8.2 measured here
under load.

**On the CPU a bigger model costs what its size suggests**: small about twice nano's time,
medium four to five times, extra-large six to eleven. **On this GPU, under load, it costs
little extra** (4-16 % for small, 16-52 % for medium): the network itself is a small part
of a model call there, and most of the time goes to CPU work around it (decoding the frame
into the network's input, NMS, scaling the masks to 1280×720, converting the result), which
does not depend on the model size and was slowed by the other programs. On an idle machine the
GPU ratios are expected to be larger, but stay far below the CPU's.

What that means for the default command on a CPU: footfall-heatmap alone takes 39 s there when
the machine is idle; adding the small model roughly doubles the model time (see
[measured](#measured-on-the-default-clip)); `--models n s m` on the same clip would take about
four minutes (an estimate from the ratios), and `--clip all --models n s m` on a CPU is a
matter of an hour or more.

## Measured on the default clip

395 frames, 1280×720, 29.97 fps, `yolo26n-seg.pt` and `yolo26s-seg.pt` at `imgsz 960`, the
default command, end to end (decode + three warm-up calls per model + two model calls + two tracker and counter
updates + drawing the 1280×360 grid + H.264 encode):

| Hardware | Time | Speed |
|---|---|---|
| CPU - Intel Core i5-14600K | 80 s | 5.0 fps |
| GPU - NVIDIA RTX 5070 Ti | 18 s | 21.4 fps |

Both were measured in one session that ran every demo of the repository back to back on a
nearly idle machine: the six demos with earlier idle-machine timings came out within 6 % of them.

For scale, footfall-heatmap's own default command (same clip, nano only, no grid) took
38 s and 23 s in that session. In those two runs the model call took 58 ms (nano) and 133 ms
(small) per frame on the CPU, 19 and 20 ms on the GPU (medians).

**CPU and GPU agree.** Both runs give the same counts, the same split by
direction, the same 16 + 15 counting events at the same frames, and the same comparison (small
loses nano's "in" at 5.57 s). They differ slightly in the detections themselves (18.11 against
18.12 detections per frame for nano, 88 against 87 ids, 35 against 34 probable breaks), which
shifts nano's tracker ids by one in two events (an "in" at 1.2 s, an "out" at 12.9 s) without
moving them in time.

**Accuracy check by eye.** The count by eye is the footfall-heatmap README's (17-20, 9-11 in
/ 8-9 out), which was not re-counted here. What was looked at here, frame by frame with every
model's boxes and scores (crops of the source frames at 2×), are the events where the models
disagree, described [above](#where-the-models-disagree-and-why): all four (one lost by small,
two added by medium, and the id switch behind nano's "in" at 11.1 s) are explained by what is
in the frames, and two of them are the cases the footfall-heatmap README names. The events
where all three models agree were not checked one by one here; on the four other clips the
nano events are the source projects' own (identical frame, id and direction), whose READMEs
checked them. The final frame of the default video shows nano at 16 (10 in / 6 out, amber:
one below the range) and small at 15 (9 / 6, red).

## Limitations

- **Five short clips, counted once.** One to three events per clip decide every difference
  in the table; a different clip, line or threshold could reorder the models. This is a
  comparison on the repository's samples, not a benchmark of the checkpoints.
- **The thresholds were tuned with nano.** Every value under `clips.*.model` and
  `clips.*.tracker` was chosen in its own project by looking at the nano model's results; a
  bigger model, whose scores are higher, may want others (see the measured example above). The
  comparison keeps them fixed on purpose, so only the checkpoint changes.
- **Matching events in time is not matching people.** Two events of the same direction within
  1 s are treated as the same; on footfall at 11.1 s nano's "in" (an id that jumped onto
  another person) is matched with medium's "in" of a different person who really crosses. The
  added / lost lists are where to look, not proof.
- **The time ratio depends on the hardware and the load.** On the GPU, under load, most of a
  model call is CPU work around the network (pre- and post-processing, masks at full
  resolution), so bigger models cost little extra there; on an idle machine with a fast CPU
  the GPU ratios would grow. The CPU ratios are close to the network's own scaling.
- **One decode, several models in one process.** The end-to-end time of this project is not
  the end-to-end time of a source project with a bigger model (the grid, several trackers);
  the model-call times and their ratios are the figures to carry over.
- **COCO classes only**, as in the source projects (no van, no pickup).

## Sample videos

All five clips are other projects' samples, used unchanged; see each project's credit and
licence:

- [footfall-heatmap: Sample video](../footfall-heatmap/README.md#sample-video) (CC BY 3.0) -
  the default clip; the demo GIF is derived from it.
- [vehicle-counting: Sample video](../vehicle-counting/README.md#sample-video) (CC BY 3.0)
- [livestock-counting: Sample video](../livestock-counting/README.md#sample-video) (CC BY-SA 4.0)
- [conveyor-counting: Sample video](../conveyor-counting/README.md#sample-video) (CC BY-SA 4.0)
- [turning-counts: Sample video](../turning-counts/README.md#sample-video) (CC0 1.0)

Annotated outputs of a clip are adaptations of that clip and follow its licence (share-alike for
the CC BY-SA ones). The chart contains no video content.

## Licence notes

- **Ultralytics YOLO** and its pretrained weights (`yolo26n-seg.pt`, `yolo26s-seg.pt`,
  `yolo26m-seg.pt`, `yolo26x-seg.pt`) are **AGPL-3.0**, like the code of this repository; see
  the [main README](../../README.md#licence). All four sizes are trained on COCO, whose
  [terms of use](https://cocodataset.org/#termsofuse) say the COCO Consortium does not own the
  copyright of the images and that their use must abide by the Flickr Terms of Use; the
  annotations are CC BY 4.0.
- ByteTrack comes from Roboflow's **`trackers`** package (Apache-2.0), through `core.tracking`.
- No weights or videos are stored in this project; the weights are downloaded by Ultralytics on
  first run.
