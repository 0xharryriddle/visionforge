<sub>[visionforge](../../README.md) › People and places</sub>

# Scene parsing

Label every pixel of a street-level video - road, sidewalk, building, vegetation, sky, people,
vehicles - and turn the labels into numbers: how much of the view each class and each group
covers, frame by frame and over time. The headline figure is the **green view index** that urban
planners compute from street-level imagery (the share of the view that is vegetation), next to
the sky view and the road share.

<p align="center"><img src="../../assets/scene-parsing/demo.gif" alt="Scene parsing demo"></p>

| On the sample | Checked against | Time, CPU / GPU | Model |
|---|---|---|---|
| green view 69 % under the trees, 0 % in the old town | hand-drawn sky and trees on 3 frames | 57 s / 25 s | `yolo26n-sem.pt`, 3.5 MB |

**Pipeline:** semantic segmentation (YOLO26n-sem, trained on Cityscapes) → per-class pixel shares
(minus optional ignore regions such as the car's dashboard) → named groups of classes → mean /
minimum / maximum and time bins. Unlike the other projects there is nothing to detect or track:
every pixel gets one of 19 labels.

**Contents:** [Quickstart](#quickstart) · [Interactive app](#interactive-app) · [Configuration](#configuration) · [How it works](#how-it-works) · [Measured](#measured-on-the-sample-video) · [Limitations](#limitations) · [Sample video](#sample-video) · [Licence notes](#licence-notes)

## Quickstart

From the repository root, after `pip install -e .` (see the [main README](../../README.md)):

```bash
python projects/scene-parsing/run.py
```

This processes the bundled 20-second summer drive through Kranj (Slovenia), downloading the model
weights (3.5 MB) on first run, and writes to `outputs/scene-parsing/`:

| File | Content |
|---|---|
| `sample_annotated.mp4` | the video with a colour per class (Cityscapes colours), a colour key along the bottom and a panel with each group's share now and on average |
| `sample_summary.json` | mean share of every class and group; minimum and maximum of every group with their times; the headline (green view index, sky view, road); frames analysed; the ignore regions |
| `sample_summary.csv` | one row per class: `class,group,mean_pct,min_pct,max_pct` |
| `sample_timeline.csv` | one row per 2-second bin: the mean share of every group (`group_*_pct`) and every class (`class_*_pct`) |
| `sample_chart.png` | the group shares over time, drawn with OpenCV |

All shares are percentages of the *analysed* pixels: the frame minus the ignore regions (on the
sample, the dashboard and a toll sticker on the windscreen: 23.9 % of the frame).

Expected result on the sample (GPU; the CPU run differed by at most 0.02 percentage points):

```
class             group  mean_pct  min_pct  max_pct
-------------  --------  --------  -------  -------
road               road     16.59     5.29    31.38
sidewalk                     4.97     0.05    11.33
building          built     21.62     0.13    59.72
wall              built      2.23      0.0    11.53
fence             built      2.11      0.0    10.87
pole                         0.37      0.0     1.32
traffic light                0.01      0.0     0.44
traffic sign                 0.24      0.0     3.37
vegetation        green      34.3      0.0    67.64
terrain           green      0.82      0.0      5.0
sky                 sky     13.79     4.88    33.46
person           people      0.23      0.0     2.01
rider            people       0.0      0.0     0.44
car            vehicles      2.56     0.19    29.94
truck          vehicles      0.12      0.0     5.46
bus            vehicles       0.0      0.0      0.0
train          vehicles      0.02      0.0    10.02
motorcycle     vehicles       0.0      0.0      0.8
bicycle        vehicles       0.0      0.0     0.13

headline green_view_index 35.12%, sky_view 13.79%, road 16.59%
```

Per group (from `sample_summary.json` and `sample_timeline.csv`): the drive goes down a road
lined with trees in full leaf and then into the old town, and the numbers follow it - **green**
peaks at 68.7 % (0:04.9) and averages 53-64 % per 2-second bin from 0:02 to 0:12, then drops
to 0.0 % (0:14.4) between the old houses, where **built** peaks at 64.1 % (0:14.6); **sky** grows
from 4.9 % (0:05.5) under the trees to 33.5 % at the open junction at the end (0:19.9). The
vehicles maximum of 32.3 % (0:15.3) is a model error, not traffic - see "Is it right?" below.

![Group shares over time](../../assets/scene-parsing/chart.png)

## Interactive app

```bash
python projects/scene-parsing/app.py
```

Opens a Gradio app (http://127.0.0.1:7860; set `GRADIO_SERVER_PORT` to change it): upload a video
or click the sample, choose what to ignore (the sample's dashboard and windscreen sticker,
ticked when the sample is loaded; a strip along the bottom; or nothing - a preview shows it), the time bin and the model input size,
then get the annotated video, the headline figures, the chart, the per-class table and all files.

## Configuration

Everything lives in [`config.yaml`](config.yaml); the main keys:

| Key | Default | Meaning |
|---|---|---|
| `source` | `../../assets/scene-parsing/sample.mp4` | input video (relative to the config file) |
| `output_dir` | `../../outputs/scene-parsing` | where results are written |
| `model.weights` | `yolo26n-sem.pt` | semantic segmentation checkpoint; a non-semantic one is refused with a clear error |
| `model.imgsz` | `1024` | input size; the checkpoint was trained at 1024, `640` is faster and coarser |
| `model.device` | `auto` | GPU if usable, otherwise CPU |
| `ignore_regions` | dashboard, windscreen sticker | list of polygons (fractions of the frame) left out of every share; `[]` or `null` = whole frame |
| `groups.<name>.classes` | see below | classes added up into a group; names must be the model's (a typo fails with a suggestion) |
| `groups.<name>.color` | | colour of the group's line in the chart |
| `bin_seconds` | `2` | length of one row of the timeline CSV |
| `smoothing_seconds` | `0` | centred moving average before minimum, maximum and chart (means and bins always use raw values) |
| `overlay.opacity` | `0.5` | blend of the class colours over the video |
| `overlay.show_legend` | `true` | colour key along the bottom of the frame |
| `overlay.colors` | `{}` | per-class colour overrides; the rest use the official Cityscapes colours |

Default groups: **green** = vegetation + terrain, **sky**, **road**, **built** = building + wall +
fence, **people** = person + rider, **vehicles** = car + truck + bus + train + motorcycle +
bicycle. Sidewalk, pole, traffic light and traffic sign belong to no group (they still have their
own row in the class table). Add or change groups in the YAML or on the command line, for example
`--set "groups.paved={classes: [road, sidewalk]}"` (a group without a colour gets one).

Command-line flags override the file:

```bash
python projects/scene-parsing/run.py \
    --source my_walk.mp4 \
    --no-ignore \
    --bin 5 \
    --imgsz 640 \
    --device cpu \
    --set smoothing_seconds=0.5
```

analyses the whole frame of `my_walk.mp4` (no ignore regions), writes 5-second rows in the
timeline, runs the model at 640 pixels on the CPU and smooths the series over half a second
before taking minima and maxima. Run `python projects/scene-parsing/run.py --help` for the full
list. `--conf` exists because every project shares the flag, but it means nothing here: every
pixel is labelled.

## How it works

| Step | Code | Notes |
|---|---|---|
| Parse | [`semantic_model.py`](semantic_model.py) | Ultralytics `YOLO("yolo26n-sem.pt")`, task `semantic`. `result.semantic_mask.data` is an `(H, W)` uint8 map of class ids at the frame's resolution (the logits are upsampled to the frame before the argmax). The project owns this wrapper because `core.models.Segmenter` returns per-object `supervision.Detections`, which does not fit a per-pixel label map. |
| Measure | [`logic.py`](logic.py) | `np.bincount` of the class map outside the ignore regions → share per class; groups add their classes up. Unit-tested without a model. |
| Aggregate | [`logic.py`](logic.py) | mean / minimum / maximum (with times) per class and per group, mean per time bin, optional moving average. |
| Draw | [`pipeline.py`](pipeline.py), [`logic.py`](logic.py) | colour overlay through a 256-entry lookup table, the ignore regions darkened and outlined, the colour key, the panel (`core.annotate.draw_panel`) and the chart (OpenCV only). |

**The checkpoint.** `yolo26n-sem.pt` is Ultralytics' nano YOLO26 semantic segmentation model
(2.6 M parameters in the training architecture, 1.6 M fused), trained for 220 epochs at
`imgsz=1024` on [Cityscapes](https://www.cityscapes-dataset.com/) - 2,975 training images of
street scenes filmed from a car in 50 mostly German cities, with 19 classes - starting from the
COCO instance-segmentation checkpoint `yolo26n-seg.pt`. The
[Ultralytics semantic segmentation documentation](https://docs.ultralytics.com/tasks/semantic/)
reports **78.3 mIoU** on the Cityscapes validation set at 1024 × 2048 for this model (80.8 for the
small one, 83.6 for the extra-large one); the checkpoint's own training metadata records the same
value (mIoU 0.783, pixel accuracy 0.958) and `imgsz: 1024`, which Ultralytics uses by default
when predicting with it. Facts checked in the installed `ultralytics` 8.4 source
(`models/yolo/semantic/predict.py`, `engine/results.py`, `cfg/datasets/cityscapes.yaml`) and in
the checkpoint itself.

Cityscapes is exactly this kind of footage (a forward-facing camera in a car in a European
city), which is why the sample is a drive. Its "ego vehicle" pixels are marked *ignore* in the
training labels, so the model has no class for the car's own dashboard or bonnet and calls it
road - hence the ignore regions in the default config.

## Measured on the sample video

600 frames, 1280×720, 30 fps, `yolo26n-sem.pt` at `imgsz` 1024, the default command end to end
(decode + inference + shares + drawing + H.264 encode):

| Hardware | Time | Speed |
|---|---|---|
| CPU - Intel Core i5-14600K | 57 s | 10.5 fps |
| GPU - NVIDIA RTX 5070 Ti | 25 s | 24.3 fps |

Both were measured in one session that ran every demo of the repository back to back on a
nearly idle machine: the six demos with earlier idle-machine timings came out within 6 % of them.

**Is it right?** There are no ground-truth labels for this clip, so it was checked three ways:

1. **By eye**, on six evenly spaced frames (original next to overlay) and on every frame where a
   group jumps. Dependable here: road, sky, building, vegetation (crowns in full leaf are
   outlined closely, small sky gaps included), sidewalk, the stone wall and the fence along the
   tree-lined road, traffic sign, the cyclist. Weak: *pole* (thin lamp posts and sign posts are
   only partly found; the class gets 0.4 %), and one clear error: **from 0:14.5 to 0:16.3 the shaded
   facade on the right of the old-town street is labelled car** (and for three frames at 0:17.8,
   train), up to 30 % of the analysed pixels. That error is the vehicles maximum (32.3 %) and
   lifts the vehicles mean. The road minimum (5.3 % at 0:08.5) is a car passing close by plus a
   patch of road just above the dashboard that is also labelled car.
2. **By hand on three frames**: coarse polygons drawn by eye on the original frames (crowns
   outlined, as Cityscapes annotators do), compared with the model on the analysed pixels:

   | Frame | Sky by hand | Sky by model | Vegetation by hand | Vegetation by model |
   |---|---|---|---|---|
   | 0:05 - tree-lined road | 6.8 % | 6.1 % | 62.8 % | 64.0 % |
   | 0:11.7 - trees, then the first houses | 11.9 % | 10.7 % | 42.2 % | 42.9 % |
   | 0:18.3 - old-town junction | 28.6 % | 26.0 % | 2.8 % | 3.0 % |

   Vegetation agrees within 1.2 percentage points (IoU 0.94 and 0.89 on the two leafy frames);
   the model's sky is 0.7-2.6 points lower than the hand estimate (the hand polygons include the
   lamp posts, signs and wires in front of the sky). Inside the hand-drawn crowns of the two leafy
   frames only 6-8 % of the pixels are bright gaps, and the model labels 0.1-0.4 % of the crown
   area as sky: on leafy trees the green view index measures leaves, not crowns with sky in
   them.
3. **Against another model** (agreement, not ground truth): on twelve evenly spaced frames, the
   vehicle pixels (car + truck + bus) of `yolo26n-sem` and of the COCO instance masks of
   `yolo26n-seg` (confidence 0.25; the instance model's mask of the camera car itself is left
   out) overlap with an IoU of 0.51, the semantic model labelling 1.76 times as many pixels;
   without the frame at 0:15 (the facade error above) the IoU is 0.70 and the ratio 1.25. People
   cover 0.2 % of the view on average and the two models agree poorly on them (IoU 0.18): the
   semantic model labels small, distant pedestrians and a few bollards that the instance model
   does not find.

**Flicker.** Frame to frame, the group shares move by 0.1-1.7 percentage points on average
(`flicker_pct_per_frame` in the JSON; *built* and *green* move most, at the transitions). A
0.5-second moving average leaves the means unchanged and moves most minima and maxima by up to 3
points, but it halves the one-off errors: the vehicles maximum drops from 32.3 to 18.2 % and the
road minimum rises from 5.3 to 10.4 %. Smoothing is off by default, so the raw per-frame values
are reported, and available as `smoothing_seconds`.

## Limitations

- **The model knows Cityscapes.** 19 classes seen from a car in European cities in daylight.
  Other viewpoints (a drone, a pedestrian's phone pointing up), night, rain or other continents
  will be less accurate, and anything outside the 19 classes (water, a river bank, a tram, a
  shop sign) is forced into one of them.
- **Seasons.** On the summer sample the vegetation share matches leaves (see above). Leafless
  winter crowns are labelled as whole crowns, sky between the branches included, so a winter
  green view index measures crowns rather than foliage.
- **Shares of the image, not of the world.** Near objects fill more pixels: a parked van next to
  the camera can halve the share of everything else for a second. This is how the green view
  index is defined, but it is not an area on the ground.
- **The ignore regions are fixed polygons**, drawn for the sample's camera. Another car or
  camera position needs its own; the app's bottom-strip slider is the quick way. With
  `--no-ignore` the sample's dashboard is counted as road and the sticker as a mix of classes.
- **Shade and glass.** The nano model now and then reads a facade in deep shade, or a patch of
  road seen through the windscreen just above the dashboard, as a car (see above).
- Thin structures (poles, traffic lights, fences) are mostly missed by the nano model; the larger
  `yolo26s-sem.pt` ... `yolo26x-sem.pt` checkpoints score higher on Cityscapes (not tested here).

## Sample video

[“On the Road: Driving through Kranj”](https://commons.wikimedia.org/wiki/File:On_the_Road-_Driving_through_Kranj.webm)
by Renato Lozinšek, via Wikimedia Commons, licensed
[CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) (dashcam footage, dated 25 June
2021 on the file page and originally published on YouTube under that licence; the file page records a licence
review by LicenseReviewerBot on 19 February 2022 confirming the licence on YouTube on that date).
Changes: cut from 2:28 to 2:48 of the Commons 720p version (30 fps), audio removed, re-encoded to
H.264. The demo GIF, the chart and the annotated outputs are derived from it.

## Licence notes

The code of this project is AGPL-3.0, like the rest of the repository. The default weights,
`yolo26n-sem.pt`, are not part of the repository: Ultralytics' code downloads them on first run.
They were trained on Cityscapes, and the
[Cityscapes licence](https://www.cityscapes-dataset.com/license/) makes the dataset freely
available "for non-commercial purposes", allows derivative works as far as they are abstract
representations of the dataset, naming models trained on it as an example, and states that
neither the dataset nor any derivative work may be used for commercial purposes. The
[Ultralytics semantic segmentation page](https://docs.ultralytics.com/tasks/semantic/) says only
that the models are pretrained on Cityscapes; it does not say what that licence means for the
weights. So treat `yolo26n-sem.pt` as non-commercial unless Ultralytics or the Cityscapes team
tell you otherwise, and train on your own or permissively licensed data for anything commercial.
See also [Pretrained weights](../../README.md#pretrained-weights) in the main README.
