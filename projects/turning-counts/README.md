<sub>[visionforge](../../README.md) › Traffic and roads</sub>

# Turning counts

Count the turning movements at a junction: which arm each vehicle came in by and which arm it
left by, as an origin-destination matrix.

<p align="center"><img src="../../assets/turning-counts/demo.gif" alt="Turning counts demo"></p>

| On the sample | Checked against | Time, CPU / GPU | Model |
|---|---|---|---|
| 15 movements at a T-junction, 3 incomplete tracks | every vehicle followed by eye: 15 of 15 | 72 s / 27 s | `yolo26n-seg.pt` at 960 px, 6.7 MB |

**Pipeline:** instance segmentation (YOLO-seg) → multi-object tracking (ByteTrack) → one named
**gate** per arm of the junction. The first gate a vehicle is seen in is its **origin**, the last
one its **destination**: every vehicle gives **one** movement, or none, with the reason why.

**Contents:** [Quickstart](#quickstart) · [Interactive app](#interactive-app) · [Configuration](#configuration) · [How it works](#how-it-works) · [Measured](#measured-on-the-sample-video) · [Limitations](#limitations) · [Sample video](#sample-video) · [Licence notes](#licence-notes)

## Quickstart

From the repository root, after `pip install -e .` (see the [main README](../../README.md)):

```bash
python projects/turning-counts/run.py
```

This processes the bundled 40-second sample (a T-junction with three arms), downloading the model
weights (6.7 MB) on first run, and writes to `outputs/turning-counts/`:

| File | Content |
|---|---|
| `sample_annotated.mp4` | the video with masks, the gates with live in/out counts, each vehicle coloured by its origin arm (grey until known) with a short trail and an `#id class origin>destination` label, and the matrix as a live panel |
| `sample_summary.json` | the matrix, in/out totals per arm, counts per movement and class, the incomplete tracks by reason, and every vehicle |
| `sample_summary.csv` | one row per origin-destination pair: `origin,destination,movement,count,share_pct` |
| `sample_vehicles.csv` | one row per vehicle: id (and linked tracker ids), class, origin and entry time, destination and exit time, seconds inside the junction, status |

Expected result on the sample (identical on CPU and GPU):

```
origin  destination      movement  count  share_pct
------  -----------  ------------  -----  ---------
left           left  left -> left      0        0.0
left            far   left -> far      1        6.7
left           side  left -> side      1        6.7
far            left   far -> left     10       66.7
far             far    far -> far      0        0.0
far            side   far -> side      2       13.3
side           left  side -> left      0        0.0
side            far   side -> far      1        6.7
side           side  side -> side      0        0.0

15 completed movements, 3 incomplete tracks (1 never_left, 0 never_entered, 0 inside_only, 2 in_progress)
```

A vehicle without a movement is reported with one of these reasons:

| Reason | Meaning |
|---|---|
| `never_left` | came in through a gate, then was lost inside the junction |
| `never_entered` | first seen inside the junction (or already past its gate when the video starts), then left through a gate |
| `inside_only` | never seen in any gate |
| `in_progress` | still in view at the end of the video |

## Interactive app

```bash
python projects/turning-counts/app.py
```

Opens a Gradio app (http://127.0.0.1:7860; set `GRADIO_SERVER_PORT` for another port) with the sample and its gates loaded. Edit the gates
(YAML or JSON, previewed on the first frame), choose the model and inference size, then get the
annotated video, the matrix, the movement table, the vehicle list and the JSON/CSV files.

## Configuration

Everything lives in [`config.yaml`](config.yaml); the main keys:

| Key | Default | Meaning |
|---|---|---|
| `source` | `../../assets/turning-counts/sample.mp4` | input video (relative to the config file) |
| `output_dir` | `../../outputs/turning-counts` | where results are written |
| `model.weights` | `yolo26n-seg.pt` | checkpoint; `yolo26s-seg.pt`, `yolo26m-seg.pt` … trade speed for accuracy |
| `model.imgsz` | `960` | inference size; the cars on the far arm are small (at 640, 3 of the 15 movements are lost) |
| `model.confidence` | `0.3` | detection threshold |
| `model.classes` | `[bicycle, car, motorcycle, bus, truck]` | COCO classes to keep |
| `model.device` | `auto` | GPU if usable, otherwise CPU |
| `tracker.lost_track_buffer` | `60` | frames a lost track is kept; cars hide behind each other on the main road |
| `gates` | `left`, `far`, `side` | one polygon per arm: a `name` and `points` as fractions of the frame (`units: pixel` for pixels) |
| `turning.anchor` | `bottom_center` | box point tested against the gates: where the vehicle touches the road |
| `turning.min_frames` | `3` | frames in a gate before a visit counts |
| `turning.merge_seconds` | `1.0` | a gate re-entered within this long is the same visit (a wobble on its edge) |
| `turning.uturn_distance` | `0.08` | fraction of the frame width a vehicle must get away from a gate before coming back to it is a U-turn |
| `turning.link_seconds`, `turning.link_distance` | `1.5`, `0.1` | continue a vehicle lost inside the junction with a new tracker id that appears within this long and this fraction of the frame width of where it would be |
| `turning.min_track_seconds` | `0.3` | shorter tracks are detector noise |
| `turning.end_seconds` | `0.5` | a vehicle seen this close to the end is still in progress |
| `trace_seconds`, `panel` | `1.5`, `top-left` | trail length and the corner of the matrix panel |

**Drawing gates.** Draw each gate across its arm, deep enough that a vehicle spends at least
`min_frames` frames inside it (fast cars close to the camera need a wide gate), and where the
vehicles are still large and well separated. Gates are polygons rather than lines because tracks
often start or end already inside an arm (at the frame edge, or far away), where a line would
never be crossed. Gates belong to one camera view: redraw them for another video.

Command-line flags override the file; `--gate` (repeat it once per arm) replaces all the gates:

```bash
python projects/turning-counts/run.py \
    --source my_junction.mp4 \
    --gate north 0.40 0.00 0.60 0.00 0.60 0.10 0.40 0.10 \
    --gate east  0.90 0.40 1.00 0.40 1.00 0.60 0.90 0.60 \
    --gate south 0.40 0.90 0.60 0.90 0.60 1.00 0.40 1.00 \
    --device cpu \
    --set turning.link_seconds=0                # any other config key
```

Run `python projects/turning-counts/run.py --help` for the full list.

## How it works

| Step | Code | Notes |
|---|---|---|
| Segment | [`core/models/yolo_seg.py`](../../core/models/yolo_seg.py) | Ultralytics YOLO26-seg pretrained on COCO, filtered to vehicle classes, at 960 px. |
| Track | [`core/tracking.py`](../../core/tracking.py) | ByteTrack with a per-track class vote. |
| Route | [`logic.py`](logic.py) | For each vehicle, the runs of frames its anchor spends in each gate become **visits**; runs shorter than `min_frames` are dropped. Two visits of the same gate are merged when the vehicle was out only briefly **or** never got `uturn_distance` away from it, so a wobble or a car waiting at the give-way line is not a U-turn; a real U-turn gives the same gate at both ends. |
| Movement | [`logic.py`](logic.py) | Two or more visits: origin = first gate, destination = last, entry time = last frame in the origin gate, exit time = first frame in the destination gate. One visit is an entry or an exit depending on which end of the track it is closer to; that gives the incomplete reasons above. |
| Link | [`logic.py`](logic.py) | When the tracker loses a vehicle behind another one inside the junction and gives it a new id, the new id continues the vehicle if it appears outside every gate, soon enough and close to where the lost vehicle would be by then. A new id inside a gate is always a new vehicle. |
| Matrix | [`logic.py`](logic.py) | Counts of completed movements (rows = from, columns = to, diagonal = U-turns), in/out totals per arm, one row per pair. All of `logic.py` is unit-tested without a model. |
| Draw | [`pipeline.py`](pipeline.py) | gates and tags, trails, masks and labels coloured by origin, the matrix panel; `core/annotate.py` does the drawing. |

## Measured on the sample video

1200 frames, 1280×720, 30 fps, `yolo26n-seg.pt` at 960 px, the default command end to end
(decode + inference + tracking + drawing + H.264 encode):

| Hardware | Time | Speed |
|---|---|---|
| CPU - Intel Core i5-14600K | 72 s | 16.6 fps |
| GPU - NVIDIA RTX 5070 Ti | 27 s | 44.8 fps |

Both were measured in one session that ran every demo of the repository back to back on a
nearly idle machine: the six demos with earlier idle-machine timings came out within 6 % of them.
The clip is 40 seconds long, two to three times the length of most other samples.

Accuracy check: every vehicle in the clip was followed by eye. There are 15 complete movements
(far → left 10, far → side 2, left → far 1, left → side 1, side → far 1) and two vehicles still
in the junction at the end (the orange truck waiting to turn, and a car behind it); the run counts
exactly these, and each of the 15 counted vehicles is the right one with the right origin and
destination. Below, *westbound* means coming from the `far` arm (far → left, far → side) and
*eastbound* going towards it (left → far). The one `never_left` track is a short fragment of a
car far up the road, cut off when the eastbound car drove past in front of it; the rest of that
car is counted correctly under its own id. Six of the 15 movements needed linking (five
far → left, one far → side): on this clip the westbound cars are hidden behind vehicles waiting
to turn into the side road. With linking off (`turning.link_seconds=0`) all six
are lost: 9 movements and 15 incomplete tracks.

How far to trust the 15 of 15: the gates, the inference size and the link settings were chosen
on this same clip, so it shows the method can be made to work on this junction, not how it does
on one it has not seen. On the 17 seconds before the cut (not part of the sample), the same
settings linked an eastbound car to a westbound one.

## Limitations

- The gates must fit the camera view: too shallow, and fast vehicles close to the camera skip
  them between two frames; too far up an arm, and the small model misses distant vehicles.
- Occlusion is the main source of error. Linking repairs a lost track inside the junction, but
  a wrong link is possible in dense traffic, and a vehicle lost and found again inside a gate is
  counted as a new vehicle (an extra `never_left`).
- A vehicle that is already past its origin gate when the video starts, or still before its
  destination gate when it ends, has no movement; cut recordings at quiet moments.
- Only the classes in `model.classes` are counted: no pedestrians.
- COCO has no "van" class: vans are reported as cars or trucks, and can flip between the two.

## Sample video

[“Gau-Bischofsheim - Eine Minute an der L 415”](https://commons.wikimedia.org/wiki/File:Gau-Bischofsheim_-_Eine_Minute_an_der_L_415.webm)
by ManuelB701, via Wikimedia Commons, released into the public domain under
[CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) (the file page's licensing
section). Changes: cut to 17-57 s of the original, scaled from 1080p to 720p, audio removed,
re-encoded to H.264. The demo GIF and annotated outputs are derived from it. The description calls
the road the L 415, while the file's category names it Landesstraße 425.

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
