<sub>[visionforge](../../README.md) › Farm, nature and industry</sub>

# Conveyor counting

Count items moving past a fixed camera on a conveyor, production line or carousel, and report
the line's throughput: items per minute, the gap between consecutive items, and when the line
stopped or ran starved.

<p align="center"><img src="../../assets/conveyor-counting/demo.gif" alt="Conveyor counting demo"></p>

| On the sample | Checked against | Time, CPU / GPU | Model |
|---|---|---|---|
| 6 of 6 suitcases, both belt stalls flagged | crossing times seen by eye (all within 0.2 s) | 88 s / 28 s | `yolo26n-seg.pt` at 960 px, 6.7 MB |

**Pipeline:** instance segmentation (YOLO-seg, restricted to the item class) → multi-object
tracking (ByteTrack) → line-crossing count (`core.counting.LineCounter`, each item counted
**once**, however much it wobbles on the line) → throughput from the crossing times (rolling
rate, gaps, stoppages, time bins). Items still to come are drawn amber, counted items green; the
line and a "LINE STOPPED" tag turn red when nothing has crossed for a while.

**Contents:** [Quickstart](#quickstart) · [Interactive app](#interactive-app) · [Configuration](#configuration) · [How it works](#how-it-works) · [Measured](#measured-on-the-sample-video) · [Limitations](#limitations) · [Sample video](#sample-video) · [Licence notes](#licence-notes)

## Quickstart

From the repository root, after `pip install -e .` (see the [main README](../../README.md)):

```bash
python projects/conveyor-counting/run.py
```

This processes the bundled 40-second sample (suitcases coming down the feed belt of an airport
baggage carousel), downloading the model weights (6.7 MB) on first run, and writes to
`outputs/conveyor-counting/`:

| File | Content |
|---|---|
| `sample_annotated.mp4` | masks and ids (amber = still to come, green = counted), the counting line, a panel with items, rate per minute, time since the last item and status |
| `sample_summary.json` | total, mean and peak rate, mean and longest gap, every stoppage interval, the per-bin series, every crossing (time, frame, id, class, direction, gap) |
| `sample_summary.csv` | one row per time bin: `time,items,rate_per_min,stopped_s`, then `TOTAL` (`time` is `m:ss-m:ss`, with tenths when a bound is not a whole second, e.g. `0:02.5-0:05`) |
| `sample_crossings.csv` | one row per counted item: `item,time_s,frame_index,tracker_id,class,direction,gap_s` |

Expected result on the sample (identical on CPU and GPU):

```
time       items  rate_per_min  stopped_s
---------  -----  ------------  ---------
0:00-0:05      1          12.0        0.0
0:05-0:10      2          24.0        0.0
0:10-0:15      0           0.0       0.87
0:15-0:20      1          12.0       1.07
0:20-0:25      0           0.0       2.93
0:25-0:30      1          12.0       4.17
0:30-0:35      0           0.0        0.0
0:35-0:40      1          12.0       0.17
TOTAL          6           9.0        9.2

items 6  mean 9.0/min  peak 18.0/min  longest gap 13.1s  stoppages 3 (9.2s flagged)
```

Six cases come down the belt in the clip and all six are counted (see
[measured results](#measured-on-the-sample-video)). `stopped_s` is the time flagged as stopped
inside each bin: the belt really stalls twice, with a case waiting on it.

## Interactive app

```bash
python projects/conveyor-counting/app.py
```

Opens a Gradio app (http://127.0.0.1:7860; set `GRADIO_SERVER_PORT` for another port): upload a
video or click the sample, pick the item class (any COCO class: suitcase, bottle, cup, bowl,
apple, orange, book ...), drag the sliders to place the line (a preview shows it on the first
frame), set after how many seconds without an item the line counts as stopped, then get the
annotated video, the per-bin table and the JSON / CSV files.

## Configuration

Everything lives in [`config.yaml`](config.yaml); the main keys:

| Key | Default | Meaning |
|---|---|---|
| `source` | `../../assets/conveyor-counting/sample.mp4` | input video (relative to the config file) |
| `output_dir` | `../../outputs/conveyor-counting` | where results are written |
| `model.weights` | `yolo26n-seg.pt` | checkpoint; `yolo26s-seg.pt` … trade speed for accuracy |
| `model.imgsz` | `960` | inference size; `640` is faster but misses one case of the sample (see below) |
| `model.confidence` | `0.25` | detection threshold |
| `model.classes` | `[suitcase]` | COCO classes that are items (`--classes bottle cup`) |
| `model.device` | `auto` | GPU if usable, otherwise CPU |
| `line.start`, `line.end` | `[0.36, 0.50]`, `[0.74, 0.50]` | line end points, as fractions of the frame; put it across the belt |
| `line.anchor` | `center` | which point of the box must cross |
| `throughput.window_seconds` | `10` | rolling window of the live rate (60 is more usual on a real line) |
| `throughput.stop_after_seconds` | `6` | no item for longer than this flags the line as stopped / starved |
| `throughput.bin_seconds` | `5` | length of one row of the CSV |
| `max_box_area` | `0.25` | ignore "items" larger than this fraction of the frame (the belt segmented as one item) |
| `write_crossings` | `true` | also write `<stem>_crossings.csv` |
| `annotation.palette` | `["#ffb020", "#30c060"]` | colour of items still to come, colour of counted items |

Every item is counted once, the first time its anchor crosses the line, in either direction;
the JSON also splits the count by direction (on the sample all six are `out`).

Command-line flags override the file:

```bash
python projects/conveyor-counting/run.py \
    --source my_line.mp4 \
    --classes bottle \
    --line 0.5 0.1 0.5 0.9 \
    --stop-after 3 --window 60 --bin 10 \
    --model yolo26s-seg.pt --device cpu \
    --set line.min_frames=2                # any other config key
```

Run `python projects/conveyor-counting/run.py --help` for the full list.

## How it works

| Step | Code | Notes |
|---|---|---|
| Segment | [`core/models/yolo_seg.py`](../../core/models/yolo_seg.py) | YOLO26-seg pretrained on COCO, restricted to the item classes. [`logic.drop_oversized`](logic.py) then drops boxes larger than `max_box_area`: on the sample the model sometimes segments the whole feed belt as one 40-85 % "suitcase". |
| Track | [`core/tracking.py`](../../core/tracking.py) | ByteTrack (`trackers` package) with a per-track class vote. |
| Count | [`core/counting.py`](../../core/counting.py) | `LineCounter` counts each track id once. The pipeline remembers the counted ids to colour them green. |
| Throughput | [`logic.py`](logic.py) | Model-free, unit-tested: `rolling_rate` (items in the last `window` seconds, never extrapolated, so there is no start-up spike), `peak_rate` (best full window), `gaps`, `stoppages` (idle periods longer than `stop_after`, including a starved start and a stop still going at the end), `time_bins` (items, rate and flagged-stopped seconds per bin). |
| Draw | [`pipeline.py`](pipeline.py) | masks coloured by state, `#id class` labels, the line (red when stopped), an opaque panel, the stop tag under it. |

Time is `frame index / fps`, so the same code works on a live source (`--source 0` for a webcam).

## Measured on the sample video

1200 frames, 1280×720, 30 fps, `yolo26n-seg.pt`, end to end (decode + inference + tracking +
drawing + H.264 encode). Counts and crossing times are identical on CPU and GPU.

| Hardware | Input size | Time | Speed |
|---|---|---|---|
| CPU - Intel Core i5-14600K | 960 (default) | 88 s | 13.6 fps |
| GPU - NVIDIA RTX 5070 Ti | 960 (default) | 28 s | 42.5 fps |
| CPU - Intel Core i5-14600K | 640 | 91 s | 13.3 fps |
| GPU - NVIDIA RTX 5070 Ti | 640 | 36 s | 32.9 fps |

The two 960 rows were measured in one session that ran every demo of the repository back to
back on a nearly idle machine: the six demos with earlier idle-machine timings came out within
6 % of them. The two 640 rows are from an earlier session on a busy machine, so they overstate
what 640 costs. The clip is 40 seconds long, two to three times the length of the other samples.

**Accuracy.** Ground truth by eye: six cases come down the feed belt across the line, at about
3.0, 5.1, 8.1, 16.1, 29.3 and 35.3 s. The belt stops twice with a case waiting on it (about
9-16 s and 17-29 s).

| Setting | Counted | Correct | Missed | False |
|---|---|---|---|---|
| `yolo26n-seg.pt`, `imgsz 960` (default) | 6 | 6 | - | 0 |
| `yolo26n-seg.pt`, `--set model.imgsz=640` | 5 | 5 | the black case at 29.3 s | 0 |
| `yolo26s-seg.pt`, `--set model.imgsz=640` | 8 | 6 | - | 2 |

- **Default (nano, 960).** Counted at 3.03, 5.03, 8.13, 16.07, 29.17 and 35.33 s: all six,
  each within 0.2 s of the time seen by eye, no false count. Three idle periods are longer
  than `stop_after_seconds` and are flagged (9.2 s in all): the two real stalls, and the 6.2 s
  wait between the last two cases, which is only just over the 6 s threshold.
- **Nano at `imgsz 640`.** Faster (see the table above) but it loses the black case at 29.3 s.
  That case is detected with confidence 0.54-0.68 while it waits on the belt; at the moment it
  slides over the line the camera shakes, its box merges with the belt into one box covering
  half the frame (removed by `max_box_area`), and for about a second it is not detected at
  all. The track ends above the line, so it never crosses, and the 17-29 s stall and the
  following gap are reported as one 19.4 s stoppage. Lowering the confidence to 0.2 does not
  bring the case back and adds a false count.
- **Small model at 640.** All six cases, but also two false counts ("in" crossings at 15.9 and
  22.4 s, when a case on the main carousel passes the left end of the line while the camera
  moves). Its first count comes 2.8 s early, while the case is still waiting on the line.
  A larger model is not automatically better here; a larger input size is.

## Limitations

- **A fixed camera is the intended set-up.** The sample is hand-held: over the clip the belt
  moves by tens of pixels against the fixed line. That shake is what costs one case at the
  smaller input size (above). It also means the line has to be placed where it stays on the feed belt for the whole clip: around
  22-24 s and 36-39 s cases on the main carousel pass close to its left end. On a camera
  bolted above a belt, none of this applies.
- The count depends on detection right at the line: a case that is missed for a second while
  crossing (motion blur, merged with the belt) is not counted, and an id switch can count one
  twice. Raise `line.min_frames` against jitter, lower `confidence` or raise `imgsz` against
  misses, and check on your own footage.
- Only COCO classes. Bags on a carousel are mostly "suitcase"; duffels and soft bags are often
  not detected at all. Products COCO does not know need another backend (see
  [`fruit-counting`](../fruit-counting) for an open-vocabulary one).
- Touching items, such as a continuous stream of bottles, cannot be separated by a box detector.
  Count where the items are spaced out.
- The rolling rate under-reports during the first `window` seconds (it divides by the whole
  window); `peak_rate_per_min` only uses full windows, except on a video shorter than one
  window, where it is the mean rate over the whole video.

## Sample video

["Heathrow Airport Terminal 2 baggage carousel - 2017-08-18 - Andy Mabbett.ogv"](https://commons.wikimedia.org/wiki/File:Heathrow_Airport_Terminal_2_baggage_carousel_-_2017-08-18_-_Andy_Mabbett.ogv)
by Andy Mabbett, own work, via Wikimedia Commons, licensed
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) (the file page's licensing
section; it has no separate permission field). Changes: first 40 seconds, audio removed,
re-encoded to H.264. The sample, the demo GIF and the annotated outputs are derived from it and
shared under the same licence. A passer-by's hands and forearm are visible at the lower left;
the people in the background are cut off at shoulder height, and no face is recognisable.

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
