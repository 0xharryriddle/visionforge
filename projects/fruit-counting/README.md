<sub>[visionforge](../../README.md) › Farm, nature and industry</sub>

# Fruit counting

Name a fruit, and the demo counts it in a video: each fruit is segmented, tracked and counted once,
even when the camera moves.

<p align="center"><img src="../../assets/fruit-counting/demo.gif" alt="Fruit counting demo"></p>

| On the sample | Checked against | Time, CPU / GPU | Model |
|---|---|---|---|
| 28 lemons, each tracked once | about 31 lemons counted by eye on the last frame | 17 s / 12 s | `yoloe-26n-seg-pf.pt`, 16 MB |

**Pipeline:** open-vocabulary instance segmentation (YOLOE) → multi-object tracking (ByteTrack) →
counting. The count depends on the footage:

- **Fruit moving past a fixed camera** (conveyor, sorting line): give a **line**. Each fruit is
  counted once, when it crosses the line.
- **Camera moving over still fruit** (a crate, a tree): no line. The headline is the number of
  **distinct fruit tracked** ("seen"), next to the number **in view** in the current frame.

**Contents:** [Quickstart](#quickstart) · [Interactive app](#interactive-app) · [Configuration](#configuration) · [How it works](#how-it-works) · [Compared with COCO YOLO](#compared-with-coco-yolo) · [Measured](#measured-on-the-sample-video) · [Limitations](#limitations) · [Sample video](#sample-video) · [Licence notes](#licence-notes)

## Quickstart

From the repository root, after `pip install -e .` (see the [main README](../../README.md)):

```bash
python projects/fruit-counting/run.py
```

On first run this downloads one file, the prompt-free YOLOE-26 nano checkpoint
`yoloe-26n-seg-pf.pt` (16 MB), into `weights/`. Nothing else is downloaded or installed. The run
processes the bundled 9-second sample, in which a hand-held camera pulls back from a crate of
lemons, and writes these files to `outputs/fruit-counting/`:

| File | Content |
|---|---|
| `sample_annotated.mp4` | the video with masks, `#id lemon` labels and a live count panel |
| `sample_summary.json` | model and prompts used, distinct and peak counts per fruit (plus every line crossing when a line is set) |
| `sample_summary.csv` | one row per fruit: `class,unique,peak_in_view` (plus `crossed` with a line) |

Expected output (a GPU run; the counts are identical on CPU and GPU, the timing line is not):

```
source  .../assets/fruit-counting/sample.mp4
model   yoloe-26n-seg-pf.pt on cuda:0, prompts ['lemon']
frame 26/268 ( 9.7%)
...
class  unique  peak_in_view
-----  ------  ------------
lemon      28            28
TOTAL      28            28

268 frames in 11.7s (22.9 fps end to end)
```

## Interactive app

```bash
python projects/fruit-counting/app.py
```

This opens a Gradio app at http://127.0.0.1:7860 (set `GRADIO_SERVER_PORT` for another port).
Upload a video or click the sample, then type
the fruit to count (comma-separated, e.g. `orange, lemon`), edit the look-alike names counted
as each fruit (the synonyms, see below) and set the confidence. You can also
tick **Count crossings of a line** and place the line with the sliders; a preview shows it on the
first frame. You get back the annotated video, the count table and the JSON and CSV files. The
**Model** menu offers the nano, small and medium prompt-free checkpoints and the free-text
checkpoint, which needs an extra package (see below).

## Configuration

Everything lives in [`config.yaml`](config.yaml). The main keys:

| Key | Default | Meaning |
|---|---|---|
| `source` | `../../assets/fruit-counting/sample.mp4` | input video (relative to the config file) |
| `output_dir` | `../../outputs/fruit-counting` | where results are written |
| `model.backend` | `yoloe-seg` | the open-vocabulary backend ([`core/models/yoloe_seg.py`](../../core/models/yoloe_seg.py)); `yolo-seg` for plain COCO YOLO |
| `model.weights` | `yoloe-26n-seg-pf.pt` | `yoloe-26s-seg-pf.pt` / `yoloe-26m-seg-pf.pt` trade speed for accuracy; `yoloe-26n-seg.pt` for free text |
| `model.classes` | `[lemon]` | the fruit to count, called "prompts" below |
| `model.options.synonyms` | `{lemon: [apple, orange, mandarin orange]}` | look-alike names that are counted as that fruit (see "How it works") |
| `model.confidence` | `0.3` | detection threshold |
| `model.device` | `auto` | GPU if usable, otherwise CPU |
| `line` | `null` | `{start: [x, y], end: [x, y]}` as fractions of the frame to count crossings; `units`, `anchor`, `min_frames` as in `core.config.LineConfig` |
| `counting.min_track_frames` | `5` | frames a track needs before it counts as a distinct fruit (filters one-frame flickers) |
| `counting.max_box_area` | `null` | e.g. `0.25`: ignore boxes over 25 % of the frame, such as a whole bin segmented as one "fruit" |
| `tracker.*` | | ByteTrack settings |
| `annotation.*` | | toggle masks / boxes / traces / labels |

Command-line flags override the file:

```bash
python projects/fruit-counting/run.py \
    --source orchard.mp4 \
    --prompts "apple, pear" \
    --conf 0.25 \
    --model yoloe-26s-seg-pf.pt \
    --device cpu \
    --set "model.options={synonyms: {apple: [persimmon]}}"   # any other config key

python projects/fruit-counting/run.py --source conveyor.mp4 --line 0.5 0.05 0.5 0.95
python projects/fruit-counting/run.py --no-line             # drop a line set in the config
```

Synonyms of a fruit that is not among the prompts are ignored, so one config can hold groups
for several fruits. Run `python projects/fruit-counting/run.py --help` for the full list.

## How it works

| Step | Code | Notes |
|---|---|---|
| Segment | [`core/models/yoloe_seg.py`](../../core/models/yoloe_seg.py) | YOLOE-26 (Ultralytics) restricted to the prompts; see below. |
| Track | [`core/tracking.py`](../../core/tracking.py) | ByteTrack from Roboflow's `trackers` package, with one stable class per track. Ids survive the camera's 3x pull-back on the sample. |
| Count, no line | [`logic.py`](logic.py) | `FruitTally` counts tracks seen for at least `min_track_frames` frames, plus the per-frame and peak counts. Pure numpy and supervision, unit-tested. |
| Count, line | [`core/counting.py`](../../core/counting.py) | `LineCounter`: `supervision.LineZone` with one count per track id. |
| Draw | [`core/annotate.py`](../../core/annotate.py) | masks, `#id fruit` labels, the optional line and the count panel. |

[`pipeline.py`](pipeline.py) wires these together. It accepts an already-built segmenter, which
the app uses to keep the model loaded between runs.

**The backend.** `core/models/yoloe_seg.py` defines `YoloeSegmenter(Segmenter)` and decorates
it with `@register_backend("yoloe-seg")`; `config.yaml` selects it with
`model.backend: yoloe-seg`. It began as a file in this folder, registered from here without
touching `core/` (a project can still do that:
[`aerial-counting/backend.py`](../aerial-counting/backend.py) is an example), and moved into
`core` when other projects needed the same model. The class follows the core contract:

- `predict(frame)` returns `sv.Detections` with masks, confidences and class ids.
- `class_names` maps class ids to the prompts.
- The device comes from `core.device.select_device`.
- Checkpoints resolve to `weights/` through `core.paths.resolve_weights`.
- `drop_duplicates` runs when `model.duplicate_iou` is set.

**Two ways to prompt YOLOE.**

1. **Prompt-free (the default, `*-pf.pt`).** These checkpoints carry a built-in vocabulary of
   4,585 names and need no text encoder. The backend keeps only the vocabulary rows for the
   prompts: it slices the classification layers of the head, so the class competition happens
   among the prompts alone. This matters because filtering after the fact loses fruit. A lemon
   whose best name is "persimmon" would be dropped even if "lemon" scored nearly as high. A
   misspelt prompt fails with the closest vocabulary name (`'lemmon' (closest: lemon)`).
2. **Free text (`yoloe-26n-seg.pt`, opt-in).** Any phrase works ("ripe red apple"), but the
   prompts must be encoded by MobileCLIP. Ultralytics needs its CLIP tokenizer package for that:
   `pip install git+https://github.com/ultralytics/CLIP.git`, which also pulls `ftfy` and
   `regex`. On the first `set_classes` it also downloads `mobileclip2_b.ts` (254 MB). That is too
   much for the default, and the git package is not in the project's dependencies. Without the
   package the backend stops with an explanation. It does not let Ultralytics auto-install
   anything. When the package is present, the encoder file is downloaded into `weights/`
   (Ultralytics would otherwise drop it into the current directory). This path has not been run
   end to end here, because installing the package was out of scope.

**Synonyms.** The prompt-free vocabulary finds fruit well but names it badly. On the sample, most
lemons score highest as "apple", and a few as "orange" or "mandarin orange". Restricted to `lemon`
alone, the nano model keeps only a handful of them above any useful threshold. With
`synonyms: {lemon: [apple, orange, mandarin orange]}`, the backend gives the model all four
names and reports every one as `lemon`. The tracker then sees one class. The vocabulary name
that won is kept in `detections.data["tag"]`.

## Compared with COCO YOLO

COCO has three fruit classes (`banana`, `apple`, `orange`) and no lemon. The same video through
plain `yolo26n-seg.pt`:

```bash
python projects/fruit-counting/run.py --set model.backend=yolo-seg --set model.weights=yolo26n-seg.pt \
    --set "model.options={}" --prompts "orange, apple, banana" --output-dir outputs/fruit-counting-coco
```

| Model | Distinct lemons counted | Lemons in the last frame | What happens |
|---|---|---|---|
| `yoloe-26n-seg-pf.pt` + synonyms (default) | **28** | **28** | every lemon in the main crate is segmented and tracked to the end |
| `yolo26n-seg.pt`, COCO classes | 8 (6 "orange", 2 "apple") | 0 | finds a few close-up lemons as "orange", loses them all as the camera pulls back, then segments the **whole crate** as one "apple" |
| `yolo26n-seg.pt` at confidence 0.1 | 15 | about 6 | more fragments (peak 10 in view), still no usable count |

Ground truth is about 31 (see below). Lowering the COCO threshold does not help, because the
COCO model is missing a "lemon" concept, not confidence.

## Measured on the sample video

268 frames, 1280×720, 30 fps, `yoloe-26n-seg-pf.pt`, end to end (decode + inference + tracking +
drawing + H.264 encode), on an otherwise idle machine:

| Hardware | Pipeline | Whole command (incl. start-up) | Speed |
|---|---|---|---|
| CPU - Intel Core i5-14600K | 17 s | 21 s | 15.4 fps |
| GPU - NVIDIA RTX 5070 Ti | 12 s | 15 s | 23.0 fps |

The CPU and GPU runs give identical counts. The COCO comparison run takes 9.0 s on the GPU.

**Checked by eye.** The last frame shows about 31 lemons:

- **Main crate:** 25 lemons, in rows of 6, 7, 6 and 6. All 25 are segmented and tracked.
- **Neighbouring crate:** 6 lemons cut by the left edge of the frame. Three are tracked; the
  other three are barely visible.

There are no duplicates. All 28 tracks are alive in the last frame, each on a different lemon,
and ids 0 and 1 survive from the first frame to the last through the pull-back. **Result: 28
counted vs about 31 present (−3, −10 %), all misses at the frame edge.** The in-view count climbs
2 → 9 → 17 → 24 → 28 at 0.4, 2.7, 4.9, 6.2 and 8.9 s as the crate comes into view.

## Limitations

- **The prompt-free names are noisy.** The model finds round fruit reliably but often names it
  after a look-alike (lemons as "apple"), hence the synonyms. As a result it **cannot reliably
  tell similar fruit apart in one scene**. Counting "lemon" and "orange" separately in a mixed
  crate would mix them up. The free-text checkpoint is the better tool for that, at the cost of
  the extra package and download.
- "Seen" counts distinct tracks, so it is only as good as the tracker. A fruit that leaves the view
  and comes back gets a new id and is counted again; a long occlusion can do the same. This is
  fine for one sweep or pull-back like the sample; it is not right for a camera going back and
  forth along a tree.
- Fruit cut by the frame edge or heavily occluded is often missed, as are very small fruit; the
  nano model is tuned for speed.
- Masks sometimes bleed a little onto a neighbouring fruit when fruit touch, which does not
  affect the counts.
- The count panel covers the top-left corner of the frame, so labels under it are hidden.
- With a line, the result depends on where it is placed. Put it where fruit is well separated.
  The line mode is tested on synthetic video only; the bundled sample has no conveyor.
- The sample is 8.9 s long, which is shorter than the other demos. It is the whole clip.

## Sample video

["Lemon 1 2019-09-13.webm"](https://commons.wikimedia.org/wiki/File:Lemon_1_2019-09-13.webm)
by FASTILY, via Wikimedia Commons, licensed
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Changes: scaled from 1920×1080
to 1280×720, converted from 60 to 30 fps, any audio dropped, and re-encoded to H.264. The whole 8.9 s
clip is kept. The demo GIF and annotated outputs are derived from it and are shared under the
same licence.

## Licence notes

The code in this folder is AGPL-3.0, like the rest of the repository. The default model,
`yoloe-26n-seg-pf.pt`, is downloaded from Ultralytics on first run and is not part of the
repository; Ultralytics publishes the YOLOE checkpoints under AGPL-3.0. According to the
[Ultralytics YOLOE documentation](https://docs.ultralytics.com/models/yoloe/), they are trained
on Objects365, GQA and Flickr30k; the page states no licence for that data. The
[Objects365 download page](https://www.objects365.org/download.html) makes the dataset available
for academic purposes only (its annotations are CC BY 4.0), and the
[Flickr30k](https://shannon.cs.illinois.edu/DenotationGraph/) images are provided for
non-commercial research and education. Check those terms before any commercial use; more in
[Pretrained weights](../../README.md#pretrained-weights).
