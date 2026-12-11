<sub>[visionforge](../../README.md) › People and places</sub>

# Zone dwell time

How many people visit each area of a shop, and how long they stay: per-zone occupancy, unique
visitors and the dwell time of every visit, from a fixed camera.

<p align="center"><img src="../../assets/zone-dwell-time/demo.gif" alt="Zone dwell time demo"></p>

| On the sample | Checked against | Time, CPU / GPU | Model |
|---|---|---|---|
| 4 visitors at the entrance, 5.8 s on average | all 6 visits by eye, enter and exit to the frame | 35 s / 14 s | `yolo26n-seg.pt`, 6.7 MB |

**Pipeline:** instance segmentation (YOLO-seg, `person` only) → multi-object tracking
(ByteTrack) → zone membership by the feet (`supervision.PolygonZone`) → per-(person, zone) visit
bookkeeping with a grace period and a minimum dwell ([`logic.py`](logic.py)).

**Contents:** [Quickstart](#quickstart) · [Interactive app](#interactive-app) · [Configuration](#configuration) · [How it works](#how-it-works) · [Measured](#measured-on-the-sample-video) · [Limitations](#limitations) · [Sample video](#sample-video) · [Licence notes](#licence-notes)

## Quickstart

From the repository root, after `pip install -e .` (see the [main README](../../README.md)):

```bash
python projects/zone-dwell-time/run.py
```

This processes the bundled 20-second sample (a supermarket entrance with a trolley bay),
downloading the model weights (6.7 MB) on first run, and writes to `outputs/zone-dwell-time/`:

| File | Content |
|---|---|
| `sample_annotated.mp4` | the video with the zones, person masks, `#id dwell` timers and a live statistics panel |
| `sample_summary.json` | settings, per-zone statistics (with the polygon in pixels) and every visit: track id, zone, enter/exit frame and time, dwell seconds, whether it was still in progress when the video ended |
| `sample_summary.csv` | one row per zone: `zone,visitors,visits,avg_dwell_s,max_dwell_s,total_dwell_s,peak_occupancy,mean_occupancy` |

Expected result on the sample (identical on CPU and GPU):

```
zone         visitors  visits  avg_dwell_s  max_dwell_s  total_dwell_s  peak_occupancy  mean_occupancy
-----------  --------  ------  -----------  -----------  -------------  --------------  --------------
entrance            4       4          5.8          8.2           23.4               2            1.15
trolley bay         1       2          4.3          6.5            8.7               1            0.43
```

Reading it: four people crossed the entrance area, spending 3 to 8 seconds there (the longest
is a man pushing a trolley to the gates). He had pulled it out of the trolley bay (6.5 s there),
and at the end of the clip he is back in the bay for a second visit, still in progress - hence
1 visitor but 2 visits. `mean_occupancy` is the
average number of people in the zone per frame.

## Interactive app

```bash
python projects/zone-dwell-time/app.py
```

Opens a Gradio app (http://127.0.0.1:7860; set `GRADIO_SERVER_PORT` for another port). Zones belong to a camera, so it starts on the sample
with the zones of `config.yaml`, previewed on the first frame. Upload your own video, edit the
zones as YAML or JSON text (*Preview zones* redraws them), set the grace period, minimum dwell,
model and confidence, then get the annotated video, the per-zone table, the list of visits and
the JSON/CSV files.

## Configuration

Everything lives in [`config.yaml`](config.yaml); the main keys:

| Key | Default | Meaning |
|---|---|---|
| `source` | `../../assets/zone-dwell-time/sample.mp4` | input video (relative to the config file) |
| `output_dir` | `../../outputs/zone-dwell-time` | where results are written |
| `model.weights` | `yolo26n-seg.pt` | checkpoint; `yolo26s-seg.pt`, `yolo26m-seg.pt` … trade speed for accuracy |
| `model.confidence` | `0.25` | detection threshold |
| `model.imgsz` | `960` | inference size; 640 misses people half-hidden by the gates (see below) |
| `model.classes` | `[person]` | COCO classes to keep |
| `model.device` | `auto` | GPU if usable, otherwise CPU |
| `tracker.track_activation_threshold` | `0.4` | minimum confidence to start a track (0.5 by default in `core`) |
| `zones` | `entrance`, `trolley bay` | list of `{name, points}`; points are fractions of the frame, at least 3, names unique; add `units: pixel` to a zone for pixels |
| `dwell.anchor` | `bottom_center` | box point tested against the zones (`center`, `bottom_left`, …) |
| `dwell.grace_seconds` | `1.0` | a gap up to this long (detection dropout, a step over the edge) does not split a visit |
| `dwell.min_dwell_seconds` | `1.0` | shorter stays are passers-by: not reported as visits or visitors (counted in `short_visits_ignored`) |
| `panel` | `bottom-left` | corner of the statistics panel |
| `annotation.color_by` | `class` | `class` colours each person like the zone they stand in (navy: no zone); `track` gives one colour per person |
| `tracker.*`, `annotation.*` | | other ByteTrack and drawing settings |

**Zones** are drawn on the floor, because membership is decided by the feet. A zone file (for
`--zones` or the app) is either a list of zones or a mapping with a `zones` key, in YAML or JSON:

```yaml
- name: checkout queue
  points: [[0.55, 0.60], [0.95, 0.60], [0.95, 0.95], [0.55, 0.95]]
- name: shelf
  points: [[0.05, 0.50], [0.40, 0.45], [0.45, 0.70], [0.05, 0.80]]
```

Zones may overlap; a person standing in two zones is timed in both, and is coloured and labelled
with the first one in the list.

Command-line flags override the file:

```bash
python projects/zone-dwell-time/run.py \
    --source my_video.mp4 \
    --zones my_zones.yaml \
    --grace 2 --min-dwell 3 \
    --anchor bottom_center \
    --conf 0.3 \
    --model yolo26s-seg.pt \
    --device cpu \
    --set tracker.lost_track_buffer=60     # any other config key
```

Run `python projects/zone-dwell-time/run.py --help` for the full list.

## How it works

On the video, each person is coloured like the zone they stand in and carries a running timer
(`#5 5.2s`); the panel shows, per zone, who is there now, how many distinct visitors there have
been, and the average and longest visit so far.

| Step | Code | Notes |
|---|---|---|
| Segment | [`core/models/yolo_seg.py`](../../core/models/yolo_seg.py) | Ultralytics YOLO26-seg pretrained on COCO, `person` class only. |
| Track | [`core/tracking.py`](../../core/tracking.py) | ByteTrack from Roboflow's `trackers` package: a stable id per person while they stay visible. |
| Membership | [`logic.py`](logic.py) `Zone` | `supervision.PolygonZone` tests one anchor point per person against each polygon. |
| Visits | [`logic.py`](logic.py) `ZoneDwell` | One open visit per (track, zone). A visit stays open through gaps of up to `grace_seconds`, closes after a longer absence (a return starts a new visit), and is reported only if it lasts `min_dwell_seconds`. Dwell = `(exit_frame - enter_frame + 1) / fps`, gaps included. Visitors = distinct track ids with a reported visit. Unit-tested on synthetic tracks in [`tests/test_zone_dwell_time.py`](../../tests/test_zone_dwell_time.py). |
| Draw | [`pipeline.py`](pipeline.py), [`core/annotate.py`](../../core/annotate.py) | zones, masks coloured by zone, `#id 12.4s` timers, a dot on each person's anchor, the statistics panel. |

**Why the feet.** A zone such as "trolley bay" or "checkout queue" is an area of floor, and the
question is "who is standing there". The bottom-centre of a person's box is where they stand: it
does not depend on their height, and a person standing just outside a zone but leaning over it
(or whose torso overlaps it because the camera looks down at an angle) is correctly outside. The
box centre would place a tall person standing in front of a zone inside it. The dot drawn on each
person shows exactly which point is tested. Use `center` for a camera looking straight down,
where the box centre is the person's position.

**Why not `PolygonZone.time_in_zone`.** supervision 0.33 can time stays itself, but it gives no
visit log, no minimum dwell and no visitor count; this project uses `PolygonZone` only for the
membership test and keeps its own, unit-tested, visit bookkeeping.

## Measured on the sample video

500 frames, 1280×720, 25 fps, `yolo26n-seg.pt` at `imgsz` 960, the default command end to end
(decode + inference + tracking + drawing + H.264 encode), on an otherwise idle machine:

| Hardware | Time | Speed |
|---|---|---|
| CPU - Intel Core i5-14600K | 35 s | 14.4 fps |
| GPU - NVIDIA RTX 5070 Ti | 14 s | 36.2 fps |

In the later session that timed every demo of the repository back to back it took 33 s and
14 s; other READMEs quote those figures for scale.

**Accuracy check.** The six visits in `sample_summary.json` were checked against the footage, on
frames sampled every second and frame by frame around each enter and exit: each is a real
person, in the right zone, and the enter/exit frames are the frames where their feet cross the
zone edge (or where they walk into the picture). `yolo26m-seg.pt` gives the same visitors and
visits, with dwell times within 0.1 s. `yolo26x-seg.pt` gives the same trolley-bay figures and
one more entrance visitor: a man leaving the shop who crosses the entrance in about one second,
half hidden by the gate, which the nano model never detects confidently enough to track (5
visitors and 4.9 s average instead of 4 and 5.8 s). With 640-pixel inference (the `core`
default) the nano model also loses the first shopper at the gate 1.2 s early, hence
`imgsz: 960`. On this clip tracking is continuous, so the grace period only smooths dwell times
by a few frames (`--grace 0` gives the same visitors and visits).

The sample's zones stop at the gates on purpose. A third zone "inside the store" was tried and
dropped: people behind the gates are small, and their feet are hidden by the gate signs, so the
bottom of their box is not where they stand. The nano, medium and extra-large models found 7,
10 and 13 visitors there - not a number worth publishing.

## Limitations

- **Feet must be visible.** When the lower body is hidden (by a counter, a trolley, a gate sign,
  another person), the box bottom moves up and the person may be placed in the wrong zone.
  Draw zones where the floor is visible, and keep the camera high enough to see over obstacles.
- **Visitors are track ids.** If the tracker loses a person (long occlusion, crowd) and gives them
  a new id, they count as a new visitor and their visit is split; if two people swap ids, their
  visits are mixed up. The grace period does not bridge an id change.
- **Edge effects.** A visit already in progress when the video starts, or by someone who walks
  into the picture inside a zone, is timed from the first frame the person is tracked (a track
  is confirmed on its second frame); one still in progress at the end is flagged
  `in_progress_at_end` - both are lower bounds.
- **Zones are per camera.** Coordinates are relative to the frame, so they survive a change of
  resolution but not a moved or zoomed camera.
- **Not a privacy tool.** It stores no images of people, only track ids and times, but the
  annotated video shows them; follow the rules that apply to camera analytics where you use it.
- Speed is bounded by full-resolution mask handling and video encoding, not only by the network.

## Sample video

[“Christmas Shopping Centre in Ljubljana; Christmas - shopping trollies part 2”](https://commons.wikimedia.org/wiki/File:Christmas_Shopping_Centre_in_Ljubljana;_Christmas_-_shopping_trollies_part_2.webm)
by Sounds of Changes (video recording: Barbara Rezar Grilc; sound recording: Dušan Oblak), via
Wikimedia Commons, licensed [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) (the file
page's licensing section; its permission field reads "CC-BY 4.0"). Changes: trimmed to 36-56 s,
downscaled from 1080p to 720p, resampled from 50 to 25 fps, audio removed, re-encoded to H.264.
The demo GIF and annotated outputs are derived from it.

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
