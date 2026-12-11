<sub>[visionforge](../../README.md) › Farm, nature and industry</sub>

# Livestock counting

Count farm animals in field footage: how many are in view right now, the peak, how many distinct
animals were tracked and - for animals filing through a gate or along a path - how many crossed
a line, each counted once.

<p align="center"><img src="../../assets/livestock-counting/demo.gif" alt="Livestock counting demo"></p>

| On the sample | Checked against | Time, CPU / GPU | Model |
|---|---|---|---|
| 8 cows across the line, peak 7 in view | each crossing checked by eye (8 of 8) | 19 s / 11 s | `yolo26n-seg.pt`, 6.7 MB |

**Pipeline:** instance segmentation (YOLO-seg, COCO classes `cow`, `sheep`, `horse`) → multi-object
tracking (ByteTrack) → per-frame count smoothed with a rolling median, peak, unique track ids,
and an optional line-crossing count (`supervision.LineZone`).

**Contents:** [Quickstart](#quickstart) · [Interactive app](#interactive-app) · [Configuration](#configuration) · [How it works](#how-it-works) · [Measured](#measured-on-the-sample-video) · [Limitations](#limitations) · [Sample video](#sample-video) · [Licence notes](#licence-notes)

## Quickstart

From the repository root, after `pip install -e .` (see the [main README](../../README.md)):

```bash
python projects/livestock-counting/run.py
```

This processes the bundled 13-second sample (a herd of cows leaving for summer pasture, filing
past a fixed camera), downloading the model weights (6.7 MB) on first run, and writes to
`outputs/livestock-counting/`:

| File | Content |
|---|---|
| `sample_annotated.mp4` | the video with masks, `#id cow` labels, the counting line and a live count panel |
| `sample_summary.json` | headline numbers, per-class stats, the count averaged per second of video, every line-crossing event (frame, id, class, direction) |
| `sample_summary.csv` | one row per class plus `TOTAL`: `class,peak,average,unique_ids,in,out,crossed` |

Expected result on the sample (identical on CPU and GPU):

```
class  peak  average  unique_ids  in  out  crossed
-----  ----  -------  ----------  --  ---  -------
cow       7      5.1          13   8    0        8
TOTAL     7      5.1          13   8    0        8

crossed the line  8
peak in view      7
unique ids        13 (estimate - tracker id switches inflate it)
```

**Reading the numbers.**

| Number | Meaning | Trust it? |
|---|---|---|
| `crossed` | animals whose box centre crossed the line, once per track id, by direction | the headline when the footage shows animals walking past (8 of 8 correct on the sample) |
| `peak` | largest *smoothed* number of animals in view at the same time | a lower bound in a dense herd: animals hidden behind others are not seen |
| `average` | mean smoothed count over the video | same caveat |
| `unique_ids` | track ids that lived at least `min_track_seconds` | an **estimate**: an animal the tracker loses and re-finds under a new id counts twice, an animal never detected long enough not at all |

`TOTAL`'s `peak` is the peak of the summed count, not the sum of the per-class peaks.

## Interactive app

```bash
python projects/livestock-counting/app.py
```

Opens a Gradio app (http://127.0.0.1:7860; set `GRADIO_SERVER_PORT` for another port): upload a video or click the sample, tick the animals to
count, switch the counting line on or off and place it with the sliders (a preview shows it on the
first frame), choose the confidence and the model, then get the annotated video, the count table
and the JSON/CSV files. A checkbox enables tiled inference for small, distant animals.

## Configuration

Everything lives in [`config.yaml`](config.yaml); the main keys:

| Key | Default | Meaning |
|---|---|---|
| `source` | `../../assets/livestock-counting/sample.mp4` | input video (relative to the config file) |
| `output_dir` | `../../outputs/livestock-counting` | where results are written |
| `model.backend` | `yolo-seg` | `core.models` backend; `yolo-seg-tiled` for small animals (see below) |
| `model.weights` | `yolo26n-seg.pt` | checkpoint; `yolo26s-seg.pt`, `yolo26m-seg.pt` … trade speed for accuracy |
| `model.imgsz` | `640` | inference size; larger helps small animals only (see measurements) |
| `model.confidence` | `0.3` | detection threshold |
| `model.classes` | `[cow]` | COCO classes to count: any of `cow`, `sheep`, `horse` |
| `tracker.minimum_iou_threshold` | `0.3` | stricter than the core default (0.1), so a lost id is not re-attached to another animal far away |
| `tracker.*` | | other ByteTrack settings |
| `counting.smoothing_seconds` | `0.5` | rolling-median window for the live count (0 = off) |
| `counting.min_track_seconds` | `1.0` | a track id must be seen this long to count as a unique animal |
| `line` | a vertical line at x = 0.68 | **optional**: delete the section (or pass `--no-line`) for a static herd |
| `line.start`, `line.end` | `[0.68, 0.95]`, `[0.68, 0.30]` | line end points, as fractions of the frame |
| `line.anchor` | `center` | which point of the box must cross |
| `line.min_frames` | `2` | frames an animal must stay on the far side before the crossing counts |
| `annotation.*` | | toggle masks / boxes / traces / labels |

**Direction.** Stand at `start` and look towards `end`: animals moving to your left are counted
"in", to your right "out". The arrow drawn on the line points in the "in" direction. On the sample
the line is drawn bottom to top, so the herd walking right to left is "in".

Command-line flags override the file:

```bash
python projects/livestock-counting/run.py \
    --source my_flock.mp4 \
    --classes sheep \
    --no-line \
    --conf 0.25 \
    --imgsz 960 \
    --model yolo26s-seg.pt \
    --device cpu \
    --set counting.smoothing_seconds=1.0   # any other config key
```

`--no-line` drops the counting line (static herd: live count, peak and unique ids only). Two more
examples - animals walking through a gate, and small animals seen from a drone:

```bash
python projects/livestock-counting/run.py --source gate.mp4 --line 0.5 0.9 0.5 0.1
python projects/livestock-counting/run.py --source drone.mp4 --classes sheep --no-line \
    --set model.backend=yolo-seg-tiled
```

Run `python projects/livestock-counting/run.py --help` for the full list.

## How it works

| Step | Code | Notes |
|---|---|---|
| Segment | [`core/models/yolo_seg.py`](../../core/models/yolo_seg.py) | Ultralytics YOLO26-seg pretrained on COCO, filtered to the configured animal classes. |
| Tiled segment (opt-in) | [`tiled.py`](tiled.py) | `yolo-seg-tiled`: `supervision.InferenceSlicer` runs the same model on overlapping 640 px tiles plus the whole frame; boxes and masks are moved back to frame coordinates and merged with IOS (intersection over the smaller area) suppression, so a half animal cut by a tile edge is dropped in favour of the whole one. Registered from this folder with `core.models.register_backend`. |
| Track | [`core/tracking.py`](../../core/tracking.py) | ByteTrack from Roboflow's `trackers` package with a per-track class vote. |
| Count | [`logic.py`](logic.py) | Model-free and unit-tested: `CountSmoother` (rolling median per class and total), `PeakTracker`, `SecondSeries` (count per second for the JSON), `UniqueTracks` (ids seen for at least `min_track_seconds`, majority class). |
| Cross | [`core/counting.py`](../../core/counting.py) | `LineCounter`: one count per track id, per direction and class. |
| Draw | [`pipeline.py`](pipeline.py) | masks, `#id class` labels, the line, the count panel (`now`, `peak`, `in`, `out`) and the unique-id estimate. Every number is computed from the tracked detections, which are also the ones drawn. |

The live count is the median of the last 0.5 s, so it ignores one-frame dropouts (an animal
hidden for a moment) and ghosts, at the cost of lagging a real change by about a quarter second.

## Measured on the sample video

397 frames, 1280×720, 30 fps, `yolo26n-seg.pt` at 640 px, end to end (decode + inference +
tracking + drawing + H.264 encode), on an otherwise idle machine:

| Hardware | Time | Speed |
|---|---|---|
| CPU - Intel Core i5-14600K | 19 s | 20.5 fps |
| GPU - NVIDIA RTX 5070 Ti | 11 s | 36.1 fps |

**Checked by eye.**

- **Line crossings: 8 of 8.** Stepping through the clip, eight cows walk past the camera and over
  the line (a black one, a red-and-white one behind it, a beige one, another red-and-white, a
  black-and-white Holstein, a white one walking behind it, a red-and-white with a bell, a large
  red-and-white one). Each of the 8 counted events is one of them, at the right moment. `yolo26s`,
  `yolo26m` and `yolo26x` (at 640 and 1280 px) count the same 8 crossings, within a few frames.
  With the core tracker default `minimum_iou_threshold: 0.1` the nano model counted 9: a stale
  track re-attached itself to a cow far away and "crossed" the line in one jump; 0.3 prevents it.
- **Live count: under-counts the back of the herd.** On frames 40, 119, 198, 277 and 337 the cows
  in the foreground are all segmented, but cows further down the path that show only a head or a
  rump between other animals mostly are not: by eye about 8, 8-9, 9-10, 9 and 6 cows are at least
  partly visible, the model segments 6, 7, 5, 6 and 4. The peak (7) is therefore a lower bound;
  `yolo26m`/`yolo26x` reach 9.
- **Unique ids: 13**, against roughly 16-18 distinct cows that appear (about 8 walk past, the rest
  are already walking away down the path at the start and are mostly hidden). Short tracks
  (2 ids under one second) are ignored.

**Model, input size and tiling** (per-frame inference time on the CPU, 8 sample frames, and the
full pipeline's result):

| Setting | ms / frame (CPU) | Crossings | Peak |
|---|---|---|---|
| `yolo26n-seg` 640 px (default) | 39 | 8 ✓ | 7 |
| `yolo26n-seg` 960 px | 58 | 9 (one extra) | 7 |
| `yolo26n-seg` 1280 px | 94 | 9 (one extra) | 7 |
| `yolo26n-seg` tiled (6 tiles + full frame) | 382 | 8, but one cow (at 8.5 s) missed and one extra event (at 5.9 s) | 7 |
| `yolo26s-seg` 640 px | 73 | 8 ✓ | 8 |
| `yolo26m-seg` 640 px | 186 | 8 ✓ | 9 |
| `yolo26x-seg` 640 px | 434 | 8 ✓ | 9 |

The cows here are large, so a larger input or tiles do not help; the nano model at 640 px gets the
headline number right at the lowest cost, and `yolo26s` only adds one to the peak for twice the
time. Tiling cuts big animals into pieces and only pays off for small ones: on a 720p clip of a
flock of 40+ sheep grazing on a hillside (not bundled), summed over 6 frames, the nano model finds
49 sheep at 640 px (32 ms/frame on the CPU), 64 at 960 px (55 ms), 69 at 1280 px (90 ms) and 85
tiled (443 ms), while `yolo26x-seg` at 1280 px finds 154 (1.6 s/frame). The tiled detections were
checked on a frame: they are whole sheep, not tile fragments. Hence `yolo-seg-tiled` is opt-in, for
elevated or drone footage of small animals, and the larger `model.imgsz` is the cheaper first step.

## Limitations

- **Occlusion in a herd.** Animals hidden behind others are not detected, so the live count and
  peak are lower bounds, and a cow walking on the far side of another can cross the line unseen.
  Place the line where animals pass one at a time and are large, as on the sample.
- **Unique ids are an estimate.** Every id switch (long occlusion, animals bunching up) adds one;
  animals never seen for `min_track_seconds` add none. For a count you can trust, use the line.
- **Small or aerial animals.** The nano model at 640 px misses sheep that are a few dozen pixels
  long; raise `model.imgsz`, use a larger model, or `yolo-seg-tiled` - all of them cost CPU time
  (see above), and none recovers a dense flock fully.
- **COCO classes only.** Goats, pigs, alpacas or poultry are not COCO classes; goats are usually
  reported as sheep. A calf next to its mother is just another `cow`.
- **The camera must be still for line counting.** If the camera pans, the line moves relative to
  the animals and crossings are miscounted.
- People and dogs walking with the herd are not counted (not in `model.classes`), and they occlude
  the animals - as at the end of the sample, where the drovers walk past.

## Sample video

[“Départ de la transhumance des Montbéliardes”](https://commons.wikimedia.org/wiki/File:D%C3%A9part_de_la_transhumance_des_Montb%C3%A9liardes.ogv)
by [Gzen92](https://commons.wikimedia.org/wiki/User:Gzen92), own work, 30 September 2012
(Hohrod, Haut-Rhin, France), via Wikimedia Commons, licensed
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Changes: taken from Wikimedia's
720p VP9 transcode of the original 1280×720 file (the whole 13.2 s), audio removed, re-encoded to
H.264. The bundled `sample.mp4`, the demo GIF and the annotated outputs are adaptations of it and
are shared under the same CC BY-SA 4.0 licence.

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
