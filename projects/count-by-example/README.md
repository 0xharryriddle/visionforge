<sub>[visionforge](../../README.md) › Farm, nature and industry</sub>

# Count by example

Count objects that have no class name. Draw a box around **one** of them (or a few) on a
reference frame; the model finds everything that looks like it on every frame, the tracker
follows each one, and every object is counted once. No class name, no training, no labelled
data.

<p align="center"><img src="../../assets/count-by-example/demo.gif" alt="Count by example demo"></p>

| On the sample | Checked against | Time, CPU / GPU | Model |
|---|---|---|---|
| 18 of 18 chocolate bars across the line | a slit image under the line, counted by eye | 45 s / 18 s | `yoloe-26n-seg.pt`, 12 MB |

**Pipeline:** visual-prompt embedding from the example boxes, computed **once** (YOLOE-26 nano,
`yoloe-26n-seg.pt`) → segmentation of every frame with that embedding in place of a class name →
multi-object tracking (ByteTrack) → each object counted once when it crosses a line
(`core.counting.LineCounter`), plus distinct tracks and the number in view. The other projects
in this repository all name their classes (`car`, `suitcase`, `lemon` ...); this one only
*shows* the model what to count.

**Contents:** [Quickstart](#quickstart) · [Choosing examples](#choosing-examples) · [Interactive app](#interactive-app) · [Configuration](#configuration) · [How it works](#how-it-works) · [Measured](#measured-on-the-sample-video) · [Limitations](#limitations) · [Sample video](#sample-video) · [Licence notes](#licence-notes)

## Quickstart

From the repository root, after `pip install -e .` (see the [main README](../../README.md)):

```bash
python projects/count-by-example/run.py
```

This processes the bundled 19.5-second sample (chocolate bars on a curved conveyor in a
chocolate factory) with two example bars boxed on its first frame, downloading the model weights
(12 MB) on first run, and writes to `outputs/count-by-example/`:

| File | Content |
|---|---|
| `sample_annotated.mp4` | masks and ids (amber = not counted, green = crossed the line), the line, a count panel and the example crops in the top-left corner |
| `sample_summary.json` | the counts, the examples (relative and pixel boxes, reference frame, how many objects they find on it), every line crossing (frame, id, direction), all settings |
| `sample_summary.csv` | one row: `object,crossed,in,out,unique,median_in_view,peak_in_view` |
| `sample_objects.csv` | one row per distinct object: `id,first_seen_s,last_seen_s,frames,mean_confidence` |
| `sample_frames.csv` | one row per frame: `frame,time_s,in_view` |
| `sample_examples.jpg` | the reference frame with the example boxes, to check what was asked |

Expected result on the sample (identical counts on CPU and GPU):

```
object  crossed  in  out  unique  median_in_view  peak_in_view
------  -------  --  ---  ------  --------------  ------------
bar          18  18    0      35            11.0            15
```

**Which count to read.** With a line (objects flowing past a fixed camera, as here) read
**crossed**: each object is counted once where it is easy to see, and it is the number checked
against a count by eye below (18 of 18). **unique** (tracks seen for at least
`min_track_frames`) is always reported but depends on everything the model sees anywhere in the
frame, which varies a lot with the example (14 to 41 on this clip, see below); read it on a
scene where every object stays in view and is not hidden, or use `--no-line` when there is no
flow.

## Choosing examples

From the command line, give each example as `x1,y1,x2,y2` in fractions of the reference image
(repeat the flag for several examples); they replace the boxes in `config.yaml`:

```bash
python projects/count-by-example/run.py \
    --source tray.mp4 \
    --example 0.31,0.82,0.34,0.88 --example 0.50,0.71,0.54,0.76 \
    --reference-frame 120 \
    --label cookie \
    --line 0.5 0.1 0.5 0.9
```

To find the fractions, open the frame in any image viewer and divide each pixel x by (width - 1)
and each pixel y by (height - 1); or use the app, which does it for you.

- **Several examples describe one kind of object.** Ultralytics merges all boxes of one prompt
  class into a single embedding, so two examples of the same thing in different poses (upright
  on the curve, lying across the belt) make one, broader description - not two classes.
- **Box the object tightly**, a whole object, typical of the ones to count. The example decides
  what "looks like it" means: a bar showing its smooth back finds smooth backs only (row `L2`
  below).
- **Reference.** `reference_frame: N` (`--reference-frame N`) takes frame N of the video (past
  its end, the last frame, with a warning); on a webcam or stream only frame 0 (the first frame
  received) is possible. `reference_image: some.jpg` (`--reference-image`) takes a still from
  elsewhere, for example a photo of the product taken once and reused on every video of the
  line.
- `label` is only the name drawn on the video and written in the outputs. **It is never given
  to the model**: the project uses no text prompt at all.

## Interactive app

```bash
python projects/count-by-example/app.py
```

Opens a Gradio app (http://127.0.0.1:7860; set `GRADIO_SERVER_PORT` for another port): upload
a video or click the sample, pick the reference frame with the slider, then **click two opposite
corners around an object** on the frame; repeat for more examples (Undo / Clear to correct).
On the sample, its two default examples are drawn already. Set the label, the confidence, the
input size and the counting line, press **Count**, and get the annotated video, the counts and
all the files. The clicks use the `select` event of a plain `gr.Image` (no extra component).

## Configuration

Everything lives in [`config.yaml`](config.yaml); the main keys:

| Key | Default | Meaning |
|---|---|---|
| `source` | `../../assets/count-by-example/sample.mp4` | input video (relative to the config file) |
| `output_dir` | `../../outputs/count-by-example` | where results are written |
| `model.backend` | `yoloe-visual` | this project's backend ([`backend.py`](backend.py)) |
| `model.weights` | `yoloe-26n-seg.pt` | YOLOE-26 segmentation that takes visual prompts; `yoloe-26s-seg.pt` ... are larger. Prompt-free `-pf.pt` checkpoints take no prompts and are refused |
| `model.imgsz` | `1024` | inference size; 640 is faster but misses objects with some examples (see below) |
| `model.confidence` | `0.1` | detection threshold (Ultralytics' own default for visual prompts is 0.05) |
| `model.device` | `auto` | GPU if usable, otherwise CPU |
| `examples.boxes` | two bars | example boxes `[x1, y1, x2, y2]` on the reference image |
| `examples.units` | `relative` | `relative` (0-1) or `pixel` |
| `examples.reference_frame` | `0` | frame the boxes were drawn on |
| `examples.reference_image` | `null` | an image file the boxes were drawn on, instead of a frame |
| `examples.label` | `bar` | name on the video and in the outputs (ASCII; not a prompt) |
| `examples.max_size_ratio` | `null` | e.g. `3`: drop detections 3 times larger or smaller than the examples (two touching objects found as one, a whole tray) |
| `line` | across the curve | counting line in fractions of the frame; `null` (`--no-line`) for distinct tracks only |
| `counting.min_track_frames` | `10` | frames a track needs before it counts as a distinct object |
| `tracker.*` | | ByteTrack settings |
| `annotation.palette` | amber, green | not counted / counted |

Flags: `--example X1,Y1,X2,Y2` (repeatable), `--reference-frame N`, `--reference-image PATH`,
`--label`, `--line X1 Y1 X2 Y2`, `--no-line`, `--imgsz`, plus the shared `--source`,
`--output-dir`, `--weights`, `--confidence`, `--device`, `--max-frames`, `--show` and
`--set KEY=VALUE` for any other key. Run `python projects/count-by-example/run.py --help`.

## How it works

| Step | Code | Notes |
|---|---|---|
| Prompt | [`backend.py`](backend.py) | Registers `model.backend: yoloe-visual` with `core.models` from this folder. `set_examples(image, boxes)` calls `YOLOE.predict(image, visual_prompts=..., refer_image=image)` once: the boxes become masks, the model's SAVPE module pools the image features under them into one 512-number embedding, and `set_classes(["object0"], embedding)` stores it in the model. Every later frame is a plain `predict(frame)`, no prompt work. |
| No text, guaranteed | [`backend.py`](backend.py) | Only `set_classes` *without* an embedding fetches the 254 MB MobileCLIP text encoder and pip-installs Ultralytics' CLIP package; the backend never calls it that way, and replaces the model's text-embedding method with one that raises, so no code path can reach it. Checked: nothing is downloaded besides the 12 MB weights, and the `clip` package stays absent. |
| Size check | [`logic.py`](logic.py) | Optional `max_size_ratio` against the examples' median box area (off by default; nothing on the sample needed it). |
| Track | [`core/tracking.py`](../../core/tracking.py) | ByteTrack on the boxes. |
| Count | [`logic.py`](logic.py), [`core/counting.py`](../../core/counting.py) | `LineCounter`: once per track, by direction. `ObjectTally`: distinct tracks seen for `min_track_frames`, number in view per frame. |
| Draw | [`pipeline.py`](pipeline.py) | `core` masks and labels coloured by state, the line, the count panel, and a strip of the example crops so the video shows what was asked for. |

**Cost of the prompt.** The embedding is computed once per video: about 0.3 s on the CPU,
including setting up the predictor. A frame then costs the same as a plain YOLOE frame
(at 640 px, about 40 ms on the CPU, measured on a busy machine). Re-deriving the embedding on
every frame, as calling `predict(..., visual_prompts=...)` per frame would, runs the backbone
twice per frame for nothing.

**The checkpoint.** `yoloe-26n-seg.pt` is Ultralytics' YOLOE-26 nano segmentation model
(open-vocabulary: text prompts, visual prompts, or a prompt-free vocabulary in the `-pf`
variant). Ultralytics reports 21.9 mask-free box mAP50-95 on LVIS minival for it with visual
prompts, against 24.7 with text prompts, and says visual prompts need no text encoder and that
their scores run low (hence its default `conf=0.05`). Source: the
[Ultralytics YOLOE documentation](https://docs.ultralytics.com/models/yoloe/).

## Measured on the sample video

585 frames, 1280×720, 29.97 fps, `yoloe-26n-seg.pt` at 1024 px, two examples, end to end
(decode + inference + tracking + drawing + H.264 encode):

| Hardware | Time | Speed |
|---|---|---|
| CPU - Intel Core i5-14600K | 45 s | 12.9 fps |
| GPU - NVIDIA RTX 5070 Ti | 18 s | 31.6 fps |

Both were measured in one session that ran every demo of the repository back to back on a
nearly idle machine: the six demos with earlier idle-machine timings came out within 6 % of them.

**Ground truth.** The count by eye was made on a slit image: the column of pixels under the
counting line, stacked over all 585 frames, where every bar that crosses shows as one brown
block (bars passing as a pair show as two). 18 bars cross, at frames 15-500; after about
frame 505 (16.8 s) the belt stops with a gap at the line, so nothing more crosses. Each
counted crossing was matched to one block (within 12 frames), and frames at 5 %, 30 %, 55 %,
80 % and 95 % of the output video were looked at.

**Default (two examples):** 18 counted, 18 correct, none missed, no false count, all in the
right direction. On the frames checked by eye:

| Frame (time) | Bars in view, about | Found | Curve and straight belt (found / there) | Incoming belt, left | Far belt, top right |
|---|---|---|---|---|---|
| 175 (5.8 s) | 24 | 13 | 12 / 13 | 1 / 5 | 0 / about 6 |
| 292 (9.7 s) | 26 | 11 boxes, 13 bars | 11 / 15 (one touching pair as one box) | 0 / 4 | 2 / about 7 (one box) |

The bars near the line, where the belt is bright and the bars face up, are found almost all the
time. Missed: bars on the incoming belt (smaller, half under a rail), bars on the far belt
(small, behind the handrail), and some bars on the straight belt that show a smooth face
(probably lying upside down; they look like `L2` below). Two touching bars are sometimes one box.
`unique` (35) was not checked bar by bar; it is pushed up by ids that break when a bar passes
under the handrail and pulled down by the bars that are never found.

**Which example you pick.** The same run with other examples (GPU, same settings, same line):

| Example(s) on frame 0 | Crossed (correct of 18) | unique | median in view | found on the reference frame |
|---|---|---|---|---|
| `P1` upright bar on the curve | 18 (18) | 27 | 8 | 9 |
| `P2` upright bar, end of the curve | 18 (18) | 25 | 6 | 6 |
| `T` tilted bar on the curve | 18 (18) | 32 | 9 | 12 |
| `L1` bar lying across the straight belt | 18 (18) | 39 | 12 | 14 |
| `L2` bar on the straight belt, **smooth side up** | **0** | 14 | 2 | 4 |
| `LL` diagonal bar on the incoming belt | 18 (18) | 41 | 14 | 17 |
| `P1` + `L1` (**default**) | 18 (18) | 35 | 11 | 14 |
| all six | 18 (18) | 38 | 13 | 16 |

- The **line count** is the robust number: 5 of the 6 single examples give exactly 18, with no
  false count, because the line is where every bar looks like every other one.
- The **whole-frame counts** are not: with one example, the median number in view ranges from 2
  to 14 and `unique` from 14 to 41 (6 to 14 and 25 to 41 without `L2`). An example from the
  incoming belt (`LL`) also finds the bars there; an upright one (`P2`) finds mostly upright
  ones. Two examples in different poses sit at the top of the range.
- **One example can break everything.** `L2` is an ordinary bar on the same belt, boxed just as
  tightly - but it shows its smooth back, without the squares. The model then looks for smooth
  brown rectangles and finds 4 on the reference frame and none at the line. Look at
  `sample_examples.jpg` and at how many objects the examples find on their own frame
  (`found_on_reference` in the JSON): a low number is the first sign of a bad example.
- **Input size and threshold.** At 640 px the default pair still gives 18 of 18, `P1` alone too,
  but `L1` alone drops to 13 (5 missed). With the default pair, confidence 0.05, 0.2 and 0.3
  all give 18 of 18 (`unique` 35, 34, 32). The defaults (1024 px, 0.1) leave a margin.
- The examples, the line, the input size and the threshold were all chosen on this same clip.

**Cross-check on another sample: `conveyor-counting`.** That project counts the suitcases on
its baggage-carousel clip by class name (`suitcase`, `yolo26n-seg.pt` at 960 px): 6 of 6, at
3.0, 5.1, 8.1, 16.1, 29.3 and 35.3 s by eye (see its README). The same clip run through this
project with its line (`--line 0.36 0.5 0.74 0.5`, default settings otherwise) and examples
boxed on frame 0:

| Example(s) | Counted | Correct | Missed | False |
|---|---|---|---|---|
| the red suitcase | 3 | 3 (3.0, 8.0, 35.3 s) | 3 (the dark cases) | 0 |
| the black suitcase | 4 | 2 (4.8, 16.1 s) | 4 | 2 ("in" at 18.0 and 24.9 s) |
| both | 6 | 6 (3.0, 5.1, 8.0, 16.1, 29.0, 35.3 s) | 0 | 0 |

With both examples, counting by example reaches the class-name count, 6 of 6, at the same
times. With one, it counts suitcases that look like that one: colour matters to the visual
prompt, while "suitcase" in a COCO model covers every colour. The class name is the better
tool when one exists; showing examples is for what has none, and needs examples that cover the
variety.

## Limitations

- **The example is the definition.** Objects that look different from every example (another
  face, colour or angle, much smaller in the frame) are missed, and look-alikes are found. Give
  two or three examples that cover the variety, and check `found_on_reference`.
- Whole-frame counts (`unique`, in view) swing several-fold with the choice of example on this
  clip; only the line count, taken where the objects are clear, is stable. Treat `unique` as
  indicative unless every object stays in clear view.
- Touching objects of the same kind are sometimes one box (a pair of bars here); `max_size_ratio`
  can drop such boxes, at the price of missing that pair.
- The embedding comes from one frame. If lighting or the product changes during the video, the
  examples may stop matching; re-run with examples from the new conditions.
- The sample's camera is not on a tripod: it drifts about 100 px sideways over the clip. The
  line is long enough to stay across the belt; on a shakier video, the line moves over the
  objects and can count one twice or miss one.
- The nano model is slow at 1024 px on a CPU (see the timings); `--imgsz 640` is faster (not
  timed here) and was enough with the default examples, but not with every single example.

## Sample video

[“Elite Factory in Nazareth Illit MVI 2706”](https://commons.wikimedia.org/wiki/File:Elite_Factory_in_Nazareth_Illit_MVI_2706.webm)
by [Deror avi](https://commons.wikimedia.org/wiki/User:Deror_avi), via Wikimedia Commons,
licensed [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) (own work, dated
4 December 2018, 11:20 on the file page; the licensing section reads `{{self|cc-by-sa-4.0}}`,
the permission field is empty and there is no warning template; it was taken during a
Wikimedia Israel "Elef Millim" (Thousand Words) photo trip to the factory). Changes: cut from the
Commons 720p version to 19.5 seconds starting at 0:03.5 (after the opening zoom), audio
removed, re-encoded to H.264 at 1280×720. The demo GIF and annotated outputs are derived from it
and are shared under the same licence.

## Licence notes

The code in this folder is AGPL-3.0 like the rest of the
repository, and so are the Ultralytics models; the weights are downloaded from Ultralytics on
first run (they are not part of the repository). Ultralytics' YOLOE page says its open-vocabulary
checkpoints are trained on Objects365 v1, GQA and Flickr30k, and does not break that down per
file. The [Objects365 download page](https://www.objects365.org/download.html) licenses the
annotations under CC BY 4.0 but says the dataset is "available for the academic purpose only",
and that the images are not the consortium's and stay under Flickr's terms; the GQA page states
no licence; the Flickr30k images are provided "for non-commercial research and/or educational
purposes" only ([Flickr30k page](https://shannon.cs.illinois.edu/DenotationGraph/)). Whether
such terms carry over to weights trained on the data is not settled: for anything commercial,
check the terms yourself. More in [Pretrained weights](../../README.md#pretrained-weights).
