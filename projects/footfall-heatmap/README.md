<sub>[visionforge](../../README.md) › People and places</sub>

# Footfall heatmap

Count the people crossing a line in a fixed-camera video, bin entries and exits over time, and map
where people walk and stand.

<p align="center"><img src="../../assets/footfall-heatmap/demo.gif" alt="Footfall heatmap demo"></p>

| On the sample | Checked against | Time, CPU / GPU | Model |
|---|---|---|---|
| 10 in / 6 out, up to 20 people in view | each crossing by eye: 12 of 16 confirmed | 39 s / 22 s | `yolo26n-seg.pt`, 6.7 MB |

**Pipeline:** instance segmentation (YOLO-seg, `person` only) → multi-object tracking (ByteTrack)
→ two outputs from the same tracks:

- **flow**: each person is counted **once**, in or out, when their feet cross the line; the
  crossings are aggregated into a time series (5-second bins by default);
- **heatmap**: the feet of every tracked person (bottom centre of the box) leave a Gaussian
  footprint on every frame. The map builds up on the video, and a final image shows it over a
  people-free background.

**Contents:** [Quickstart](#quickstart) · [Interactive app](#interactive-app) · [Configuration](#configuration) · [How it works](#how-it-works) · [Measured](#measured-on-the-sample-video) · [Limitations](#limitations) · [Sample video](#sample-video) · [Licence notes](#licence-notes)

![Final heatmap of the sample](../../assets/footfall-heatmap/heatmap.jpg)

## Quickstart

From the repository root, after `pip install -e .` (see the [main README](../../README.md)):

```bash
python projects/footfall-heatmap/run.py
```

This processes the bundled 13-second sample, downloading the model weights (6.7 MB) on first run,
and writes to `outputs/footfall-heatmap/`:

| File | Content |
|---|---|
| `sample_annotated.mp4` | the video with person masks, track ids, feet dots, the counting line, the heatmap building up, and a live panel (in / out / visible now / peak) |
| `sample_heatmap.png` | the final heatmap over a people-free background (per-pixel median of frames), with the line, the totals and a colour legend |
| `sample_summary.json` | totals in/out, peak simultaneous people (with when), the time-binned series, heatmap settings, every crossing event (track id, direction, frame, time) |
| `sample_summary.csv` | one row per time bin: `time,in,out,total,peak_visible`, then a `TOTAL` row |

The CSV is a time series because that is what footfall reports are read as ("how many came in
between 10:00 and 10:15"); the `TOTAL` row gives the headline numbers without a second file.
`peak_visible` is the most people tracked on one frame within the bin.

Expected result on the sample (identical counts on CPU and GPU):

```
time       in  out  total  peak_visible
---------  --  ---  -----  ------------
0:00-0:05   3    1      4            20
0:05-0:10   5    3      8            20
0:10-0:13   2    2      4            19
TOTAL      10    6     16            20
```

## Interactive app

```bash
python projects/footfall-heatmap/app.py
```

Opens a Gradio app (http://127.0.0.1:7860; set `GRADIO_SERVER_PORT` for another port): upload a video or click the sample, drag the sliders
to place the line (a preview shows it on the first frame), pick the time-bin length, then get the
annotated video, the heatmap image, the per-bin table and the JSON / CSV / PNG files.

## Configuration

Everything lives in [`config.yaml`](config.yaml); the main keys:

| Key | Default | Meaning |
|---|---|---|
| `source` | `../../assets/footfall-heatmap/sample.mp4` | input video (relative to the config file) |
| `output_dir` | `../../outputs/footfall-heatmap` | where results are written |
| `model.weights` | `yolo26n-seg.pt` | checkpoint; `yolo26s-seg.pt`, `yolo26m-seg.pt` … trade speed for accuracy |
| `model.confidence` | `0.2` | detection threshold, low because people in a crowd are partly hidden |
| `model.imgsz` | `960` | inference size; at 640 the nano model finds about half the people of this wide shot |
| `model.classes` | `[person]` | |
| `model.device` | `auto` | GPU if usable, otherwise CPU |
| `tracker.track_activation_threshold` | `0.3` | minimum confidence to start a track |
| `tracker.high_conf_det_threshold` | `0.4` | detections above it are matched first |
| `line.start`, `line.end` | `[0.35, 0.95]`, `[0.35, 0.55]` | line end points, as fractions of the frame |
| `line.anchor` | `bottom_center` | the feet must cross the line |
| `bin_seconds` | `5` | length of one bin of the time series (≥ 1 s) |
| `heatmap.anchor` | `bottom_center` | box point used as the person's position |
| `heatmap.sigma` | `0.015` | footprint spread, as a fraction of the frame height |
| `heatmap.percentile` | `95` | the colour scale saturates at this percentile of the heated area (100 = maximum) |
| `heatmap.gamma` | `0.5` | < 1 lifts faint paths |
| `heatmap.opacity`, `heatmap.image_opacity` | `0.7`, `0.8` | opacity of the hottest pixels on the video / on the final image |
| `heatmap.min_level` | `0.03` | heat below this is not drawn: the video is untouched where nobody walked |
| `heatmap.colormap` | `turbo` | also `jet`, `inferno`, `magma`, `plasma`, `viridis`, `hot` |
| `heatmap.show_on_video`, `heatmap.show_feet` | `true` | toggle the overlay and the feet dots on the video |
| `annotation.*` | | toggle masks / boxes / labels |

**Direction.** Stand at `start` and look towards `end`: people moving to your left are counted
"in", people moving to your right "out". With the default vertical line drawn bottom to top,
people walking right-to-left are "in". The arrow drawn on the line points in the "in" direction.
Swap `start` and `end` to flip it. For a shop door seen from inside, draw the line across the
doorway so that "in" points into the shop.

Command-line flags override the file:

```bash
python projects/footfall-heatmap/run.py \
    --source my_video.mp4 \
    --line 0.1 0.6 0.9 0.6 \
    --bin 15 \
    --conf 0.3 \
    --model yolo26s-seg.pt \
    --device cpu \
    --set heatmap.colormap=inferno          # any other config key
```

Run `python projects/footfall-heatmap/run.py --help` for the full list.

## How it works

| Step | Code | Notes |
|---|---|---|
| Segment | [`core/models/yolo_seg.py`](../../core/models/yolo_seg.py) | Ultralytics YOLO26-seg pretrained on COCO, `person` class only. |
| Track | [`core/tracking.py`](../../core/tracking.py) | ByteTrack from Roboflow's `trackers` package. |
| Count | [`core/counting.py`](../../core/counting.py) | `LineCounter` (on `supervision.LineZone`): one count per track id, in or out. |
| Time bins | [`logic.py`](logic.py) `time_bins` | crossing events and per-frame head counts → one row per bin, empty bins kept, last bin shortened to the end of the video. |
| Heat | [`logic.py`](logic.py) `HeatAccumulator` | one Gaussian footprint (peak 1) per person per frame, weighted `1 / fps` (on a live source that skipped frames, the time since the previous processed frame), so the map's values read as person-seconds. Kept at 1/4 resolution, upsampled for drawing. |
| Colour | [`logic.py`](logic.py) `normalise`, `blend_heat` | scale to [0, 1] saturating at a percentile, gamma, colormap; each pixel blended with opacity proportional to its heat, pixels below `min_level` left untouched. |
| Background | [`logic.py`](logic.py) `median_background` | per-pixel median of 40 to 80 frames spread over the frames processed (thinned out as the run goes on, so a run cut short by `--max-frames` or the app's limit is sampled as well as a whole video): people walking by disappear. |
| Wiring, drawing | [`pipeline.py`](pipeline.py) | `FootfallPipeline` implements `core.runner.FramePipeline`; `render_heatmap()` / `save_heatmap()` produce the final image, and the optional `finish()` writes it next to the standard outputs, so `run.py` and `app.py` both get it. |

**Why not `supervision.HeatMapAnnotator`?** It accumulates and draws in one call, stamps flat discs,
normalises by the maximum and blends the whole heated area at one fixed opacity. On this clip the
people sitting on the benches then dominate the maximum and every walkway fades to the same pale
blue. Keeping the accumulation separate makes it testable without a model and lets the same map be
drawn on the video and in the final image.

The heat and time-bin logic is unit-tested on synthetic data in
[`tests/test_footfall_heatmap.py`](../../tests/test_footfall_heatmap.py), with an end-to-end run
on a synthetic video and a fake model.

## Measured on the sample video

395 frames, 1280×720, 29.97 fps, `yolo26n-seg.pt` at `imgsz 960`, the default command end to end
(decode + inference + tracking + heat + drawing + H.264 encode):

| Hardware | Time | Speed |
|---|---|---|
| CPU - Intel Core i5-14600K | 39 s | 10.3 fps |
| GPU - NVIDIA RTX 5070 Ti | 22 s | 17.7 fps |

Measured on an otherwise idle machine. In the later session that timed every demo of the
repository back to back it took 38 s and 23 s; other READMEs quote those figures for scale.

**Accuracy check.** Every counted crossing was inspected on a contact sheet (a crop of the person
at the crossing frame with their track drawn on it), and the line was checked by hand on crops
taken every 0.2 s. 12 of the 16 counts are confirmed: a distinct person crossing in the stated
direction. The other 4 are in the dense mid-ground crowd and could not be confirmed by eye: two
"in" at 7.6 s and 7.9 s, and an in/out pair at 11.1 s. The much larger `yolo26x-seg.pt` at
`imgsz 1280` also reports crossings at those moments, but it calls the 11.1 s one "out". The nano
model **misses about three "out" crossings** where people walk shoulder to shoulder: one or two
men of a group at 7 s, and a woman carrying a bag at 9 s. It also misses the second person of a
pair walking in at 8.6 s. By eye the clip has roughly 9-11 "in" and 8-9 "out" crossings, against
10 and 6 counted. `yolo26x-seg.pt` counts 8 in and 9 out on the same line.

The heatmap is hottest along the walkway in front of the cafés and shops and on the benches where
people sit for the whole clip; the near walkway, used by fewer people, is cooler.

## Limitations

- **Groups walking side by side** are the main source of error: two people often get one mask,
  so one of them is not counted. A larger model (`--model yolo26m-seg.pt`) or a higher camera
  helps.
- **Feet are the bottom of the box.** When the legs are hidden (people sitting behind a bench,
  someone behind a table) the "feet" are where the visible body ends, so their heat sits a little
  too high in the image. The heatmap lives in image coordinates: with a camera at street level,
  distant areas are compressed and their heat looks smaller than it is (no ground-plane
  homography).
- **The heat measures time, not people:** someone sitting still for a minute makes a hotter spot
  than twenty people walking past. The colour scale saturates at the 95th percentile so the
  walkways stay visible, but dwell spots always come out red.
- An id switch (long occlusion) can count a person twice or not at all; each track counts once.
- The camera must be fixed: a moving camera smears the heatmap and breaks the median background.
- The time series is in video time (seconds from the start), not wall-clock time.

## Sample video

[“Sabana Grande Caracas. People walking on the Boulevard of Sabana Grande, famous in Caracas, Venezuela”](https://commons.wikimedia.org/wiki/File:Sabana_Grande_Caracas._People_walking_on_the_Boulevard_of_Sabana_Grande,_famous_in_Caracas,_Venezuela.webm)
by QuinteroP (Vicente Quintero), 2018, via Wikimedia Commons, licensed
[CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) (the `{{cc-by-3.0}}` tag sits in the
file page's description field). Changes: taken from Wikimedia's 720p transcode of the original
1080p file, full length kept (13.2 s), audio removed, re-encoded to H.264. The demo GIF, the
heatmap image and the annotated outputs are derived from it.

## Licence notes

The code in this folder is AGPL-3.0, like the rest of the repository. The default model,
`yolo26n-seg.pt`, is downloaded from Ultralytics on first run and is not part of the repository;
Ultralytics publishes its pretrained models under AGPL-3.0 (or its Enterprise licence). According
to the [Ultralytics segmentation docs](https://docs.ultralytics.com/tasks/segment/), the YOLO26
segmentation models are pretrained on the [COCO](https://cocodataset.org/) dataset. COCO's
[terms of use](https://cocodataset.org/#termsofuse) license the annotations under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) and state that the COCO Consortium does
not own the copyright of the images, whose use must abide by the Flickr Terms of Use. Whether such
terms reach weights trained on the data is not settled; check them for your use. See also
[Pretrained weights](../../README.md#pretrained-weights) in the main README.
