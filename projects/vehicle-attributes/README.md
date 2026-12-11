<sub>[visionforge](../../README.md) › Traffic and roads</sub>

# Vehicle attributes

Give every counted vehicle a searchable entry - crossing time, direction, class and a **colour
name measured from its mask pixels** - then find e.g. every red car that went in.

<p align="center"><img src="../../assets/vehicle-attributes/demo.gif" alt="Vehicle attributes demo"></p>

| On the sample | Checked against | Time, CPU / GPU | Model |
|---|---|---|---|
| 11 black, 5 silver/grey, 3 white, 1 blue, 1 unknown | named by eye first: 14 of 17 nameable agree | 28 s / 17 s | `yolo26n-seg.pt`, 6.7 MB |

**Pipeline:** instance segmentation (YOLO-seg) → multi-object tracking (ByteTrack) → the
counting rule of the source project, unchanged (the line of
[vehicle-counting](../vehicle-counting/README.md), or the junction gates of
[turning-counts](../turning-counts/README.md)) → for each counted vehicle, its body-paint pixels
from its largest unoccluded frames, corrected to the road next to it, read in CIELAB and named
from a fixed vocabulary with a confidence → a log you can search.

The colour belongs to the counting event: the vehicles described are exactly the ones the source
project counts, with the time, direction and class of that count. No number plate is read, no
make or model is claimed and no driver is identified (see [Privacy](#privacy)).

**Contents:** [Quickstart](#quickstart) · [Search](#search) · [Second clip](#second-clip-the-junction) · [Interactive app](#interactive-app) · [Configuration](#configuration) · [How a colour is named](#how-a-colour-is-named) · [Light and dark neighbours](#light-and-dark-neighbours) · [No size](#why-there-is-no-size) · [Privacy](#privacy) · [Is it right?](#is-it-right) · [Measured](#measured-on-the-sample-video) · [Limitations](#limitations) · [Sample videos](#sample-videos) · [Licence notes](#licence-notes)

## Quickstart

From the repository root, after `pip install -e .` (see the [main README](../../README.md)):

```bash
python projects/vehicle-attributes/run.py
```

This processes vehicle-counting's 20-second motorway sample (no new video), downloading the
model weights (6.7 MB) on first run, and writes to `outputs/vehicle-attributes/`:

| File | Content |
|---|---|
| `sample_annotated.mp4` | the video: every counted vehicle labelled (`#4 black car`) with a tag and mask in its measured colour, uncounted ones faint grey, the line and a colour-by-direction panel |
| `sample_summary.json` | model, count rule, every colour rule, the search, colour counts and every counted vehicle with its measurements |
| `sample_summary.csv` | the colour mix: one row per colour, `in`, `out`, `total` (and `match` when searching) |
| `sample_vehicles.csv` | one row per counted vehicle: `time_s`, `id`, `tracker_ids`, `direction`, `class`, `colour`, `colour_confidence`, `measured_colour`, `colour_share`, mean `L`, `a`, `b` of the pixels behind the name, `rgb_hex`, `light_l`, `dark_l`, `frames_pooled`, `paint_px_per_frame`, `road_reference_share`, `matches` |
| `sample_sheet.png` | contact sheet: one tight crop per counted vehicle with its swatch, label, direction, time and confidence |
| `sample_colours.png` | chart of the colour mix by direction |

Expected result on the sample (identical on CPU and GPU):

```
colour       in  out  total
-----------  --  ---  -----
white         1    2      3
silver/grey   2    3      5
black         8    3     11
blue          1    0      1
unknown       1    0      1
TOTAL        13    8     21
```

21 vehicles, 13 in and 8 out, 19 cars and 2 trucks - vehicle-counting's count. The `unknown`
is the white trailer truck with a red cab (red covers 28 % of its paint, too close to the 25 %
threshold to say "red" or "white"); the blue one is the truck with the blue trailer.

![Colour mix by direction](../../assets/vehicle-attributes/colours.png)

## Search

```bash
python projects/vehicle-attributes/run.py --where "color=red direction=in"
python projects/vehicle-attributes/run.py --where "color=white|silver/grey direction=out after=5"
python projects/vehicle-attributes/run.py --where "class=truck before=16"
```

| Key | Values | Meaning |
|---|---|---|
| `color` (or `colour`) | `white`, `silver/grey`, `black`, `red`, `yellow/orange`, `brown/beige`, `green`, `blue`, `unknown` | the reported name |
| `direction` | `in`, `out` - or with junction gates a movement such as `far->left` | the counted direction |
| `class` | a class of the model, e.g. `car`, `truck` | the tracked class |
| `after`, `before` | seconds (`5`, `12.5s`) | crossing time, inclusive |

Terms are combined with AND; `|` lists alternatives within one key (OR). Case does not matter.
With a search, only matching vehicles get their colour tag and a yellow box in the video, the
other counted ones stay grey like uncounted traffic; the panel shows the number of matches,
the CSVs a `matches` / `match` column and the contact sheet draws a frame around the matching tiles. An
unknown key, an unknown value, a key given twice, a missing `=`, a bad number or
`after` > `before` stops the run with a message naming the problem and the allowed values,
before any frame is processed. With no search, every counted vehicle is labelled.

Searching for `white` on this camera should usually be `white|silver/grey`, and `black` should
be `black|silver/grey` (see [Light and dark neighbours](#light-and-dark-neighbours)).

## Second clip: the junction

```bash
python projects/vehicle-attributes/run.py --config projects/vehicle-attributes/junction.yaml
```

[`junction.yaml`](junction.yaml) uses turning-counts' sample with turning-counts' settings
(gates `left`, `far`, `side`, `imgsz` 960, `lost_track_buffer` 60, the `turning:` block):
"counted" means a complete origin → destination movement, and the direction is that movement.
The counting code is [`turning.py`](turning.py), a copy of turning-counts' `logic.py` (projects
never import from each other). Output in `outputs/vehicle-attributes-junction/`:

```
colour       far->left  left->far  far->side  left->side  side->far  total
-----------  ---------  ---------  ---------  ----------  ---------  -----
white                3          0          1           0          1      5
silver/grey          2          0          1           1          0      4
black                1          1          0           0          0      2
red                  4          0          0           0          0      4
TOTAL               10          1          2           1          1     15
```

15 complete movements, as in turning-counts. Search with e.g. `--where "color=red direction=far->left"`.

## Interactive app

```bash
python projects/vehicle-attributes/app.py
```

Opens a Gradio app (http://127.0.0.1:7860; set `GRADIO_SERVER_PORT` for another port) with the motorway sample loaded. Choose the counting
set-up (the line, movable with sliders and used for uploads, or the junction gates, which only
fit the junction sample), type a search or click an example, and get the annotated video, the
vehicle table, the contact sheet, the colour mix (table and chart) and all files. Both samples
are offered as examples with their set-up.

## Configuration

Everything lives in [`config.yaml`](config.yaml) (motorway) and [`junction.yaml`](junction.yaml);
`model`, `tracker` and `line` / `gates` + `turning` are copied unchanged from the source projects.

| Key | Default | Meaning |
|---|---|---|
| `source`, `output_dir` | the motorway sample, `outputs/vehicle-attributes` | relative to the config file |
| `model.*`, `tracker.*` | as vehicle-counting | `yolo26n-seg.pt`, confidence 0.3, vehicle classes |
| `line` | as vehicle-counting | counting line (`start`/`end`, fractions of the frame) |
| `gates`, `turning.*` | (junction.yaml) as turning-counts | junction gates (`points`); give `line` or `gates`, not both |
| `query` | `""` | the search (`--where`) |
| `colour.frames` | `5` | largest clean frames pooled per vehicle |
| `colour.max_occlusion` | `0.1` | a frame is not clean when other masks cover more of its box, or the box touches the frame edge |
| `colour.erode_fraction` | `0.05` | mask edge dropped, as a fraction of the box's shorter side |
| `colour.bottom_fraction` | `0.2` | bottom share of the mask dropped (wheels, underside, shadow) |
| `colour.specular_l` | `97` | raw L* from which a pixel is a highlight |
| `colour.reference` | `road` | normalise to the road next to the vehicle; `none` = raw pixels (`--reference`) |
| `colour.chroma` | `20` | C* from which a pixel is coloured |
| `colour.colour_share` | `0.25` | share of paint pixels a hue needs to name the vehicle |
| `colour.white_l`, `colour.black_l` | `84`, `33` | lightness thresholds of white and black |
| `colour.unknown_below` | `0.4` | confidence below which the name is `unknown` |
| `colour.min_pixels` | `150` | paint pixels per frame below which the vehicle is `unknown` (small / far) |
| `panel`, `sheet_columns` | `top-left`, `6` | panel corner, tiles per row on the contact sheet |

Every key can be overridden: flags of the shared parser (`--source`, `--conf`, `--model`,
`--device`, `--max-frames`, `--set colour.white_l=80` …) plus `--where`, `--reference` and
`--line X1 Y1 X2 Y2` (the counting line, as in vehicle-counting; with `junction.yaml` add
`--set gates=null`). Run `python projects/vehicle-attributes/run.py --help` for the list.

## How a colour is named

All decisions are in [`logic.py`](logic.py), tested without a model in
[`tests/test_vehicle_attributes.py`](../../tests/test_vehicle_attributes.py).

1. **Paint pixels.** From the segmentation mask: erode by 5 % of the box's shorter side (the
   edge mixes car and road), drop the bottom 20 % of the mask's height (wheels, the dark
   underside, the shadow) and drop highlights (raw L* ≥ 97). Windows, tyres and trim are not cut
   out by shape; steps 4-5 are built so they do not decide the name.
2. **Road reference.** A ring 4 px wide around the mask, below the vehicle's mid-height and off
   every other vehicle's mask, with 15 < L* < 85 and within 12 a*b* units of the ring's median
   tint, is the road (no reference when fewer than 100 such pixels remain, or when that median
   tint is stronger than C* 30, e.g. grass). Its median in linear RGB is scaled per channel to a
   neutral grey of luminance 0.18 (L* ≈ 50), gains limited to ¼-4×; every paint pixel gets the
   same gains. This removes the camera's colour cast and exposure. Without a usable road the raw
   pixels are used; `road_reference_share` in the CSV says how many pooled frames had one.
3. **Pooling.** Per track, the 5 largest *clean* frames (box clear of the frame edge, ≤ 10 % of
   the box covered by other vehicles' masks) are kept, 4000 paint pixels at most per frame;
   other frames only if a vehicle never has a clean one. A vehicle that turned into a new
   track at a junction pools all its tracks.
4. **Hue.** In CIELAB (D65), a pixel is *coloured* when C* = √(a*² + b*²) ≥ 20 and L* ≥ 12, and
   is then named by its hue angle h = atan2(b*, a*):

   | Name | Hue h (degrees) | Extra rule | For orientation |
   |---|---|---|---|
   | red | 335-360 and 0-50 | | sRGB red is at 40 |
   | yellow/orange | 50-105 | C* ≥ 35 and L* ≥ 45 | orange 60, yellow 103 |
   | brown/beige | 50-105 | C* < 35 or L* < 45 | brown is C* 49 / L* 37, tan C* 25 |
   | green | 105-190 | | green 136, cyan 196 |
   | blue | 190-335 | purple counts as blue | blue 306, purple 328 |

   If one hue name holds **at least 25 % of all paint pixels**, that is the colour (glass,
   tyres and shadows are grey, so a fully painted red car reaches 40-60 %).
5. **Lightness**, when no hue reaches 25 %: **white** if the 75th percentile of L* is ≥ 84
   (the upper quartile reads a light body above its dark windows), else **black** if the 60th
   percentile is < 33 (most of the car is dark), else **silver/grey**.
6. **Confidence** = min(dominance, margin) × size, with dominance = share of paint pixels behind
   the name / 0.45 (capped at 1), margin = distance of the top hue share from 25 % / 0.10 (a car
   that is 25 % red is half red, half not; capped at 1), size = √pixels per frame, ramped from
   0 at 150 to 1 at 1500. **Below 0.4 the name is `unknown`**; the CSV keeps the
   `measured_colour`. Fewer than 150 paint pixels per frame is `unknown` outright (far or tiny).
7. **Reported colour** = the mean L*a*b* of the pixels behind the name (`L`, `a`, `b`,
   `rgb_hex`); the swatches in the video and on the sheet show it.

The label in the video is the colour measured *so far* (it can change while a vehicle grows
nearer); the files use every frame of each vehicle. On the motorway sample the name shown at
the moment of counting is the final name for all 21 vehicles (checked on a run that recorded
both).

## Light and dark neighbours

The method confuses neighbours in lightness: **white ↔ silver/grey** (light silver under a
bright sky, or a dark road as reference that lifts everything) and **black ↔ silver/grey**
(dark grey in shade; glossy black reflecting an overcast sky). These are reported as *light
pair* and *dark pair* errors and counted as half errors below. Search both with
`color=white|silver/grey` or `color=black|silver/grey`.

## Why there is no size

Size was optional and is left out because it cannot be told apart from these cameras. At the
counting line the "in" cars of the motorway cover 2862-3810 mask pixels - a small city car
2934, an estate 3186, a mid-size SUV 3810 - so a city car and an estate differ by about as much
as one car's mask changes from frame to frame; at the junction a compact SUV (10236 px) comes
out smaller than a small city car (10974) and a small hatchback (11756), because the distance
to the camera dominates. A size class would need a calibrated ground plane (as in
traffic-state) and was out of scope. The class (car / truck / bus / motorcycle) is the model's.

## Privacy

- **No number plate is read.** No text recognition runs; the contact sheet shows each vehicle
  resampled to at most 140 px along its long side (whatever the camera's resolution), so a
  plate gets at most ~35 px for its 7-8 characters; on both samples, zoomed 3×, every plate on
  the sheet is an unreadable smudge. The annotated video shows the source frames as they are.
- **No make or model is claimed.** Only colour, direction, class and time are reported.
- **No driver is identified**, and nothing ties a vehicle across clips or to a person. The
  junction sample's van carries its company's lettering, as in the source video.

## Is it right?

Every counted vehicle of both clips (and of the parking-occupancy sample, as a held-out third
check of the naming alone) was **labelled by eye before the method was run**, on crops of its
largest frames (zoomed for the dark ones) - "cannot tell" where the honest answer is that. Bar:
at least 80 % the same name, at most 10 % confidently wrong (confidence ≥ 0.4 and not a
light/dark neighbour).

**Counts.** Motorway 21 (13 in, 8 out; 19 cars, 2 trucks) on CPU and GPU, with the same names,
times and directions (the measured L*a*b* differ in the first decimal at most); junction 15
complete movements on the GPU - the source projects' numbers.

**Motorway** (21 vehicles, 17 nameable by eye): 14 the same (82 %), 2 dark-pair (dark grey
named black), 1 unknown (the red-cab truck), **0 confidently wrong**; 88 % with pairs as half.
The 4 "cannot tell" (black or very dark blue in the shade) are all named black.

| by eye \ method | white | silver/grey | black | blue | unknown |
|---|---|---|---|---|---|
| white | 3 | . | . | . | 1 |
| silver/grey | . | 5 | 2 | . | . |
| black | . | . | 5 | . | . |
| blue | . | . | . | 1 | . |
| cannot tell | . | . | 4 | . | . |

**Junction** (15 vehicles, all nameable): 12 the same (80 %), 1 dark-pair (a glossy black hatchback
reflecting the overcast sky, named silver/grey), **2 confidently wrong (13 %)**: a champagne
city car named white (0.56) and a dark blue hatchback named black (1.00); 83 % with pairs as
half. **The junction misses the bar's 10 % limit on confidently wrong names** (2 of 15 is 13 %);
it meets the 80 %. Pooled over both clips the result is 26 of 32 the same (81 %) and 2
confidently wrong (6 %).

| by eye \ method | white | silver/grey | black | red |
|---|---|---|---|---|
| white | 4 | . | . | . |
| silver/grey | . | 3 | . | . |
| black | . | 1 | 1 | . |
| red | . | . | . | 4 |
| brown/beige | 1 | . | . | . |
| blue | . | . | 1 | . |

**Both clips** (32 nameable): 26 the same (81 %), 86 % with pairs as half, 2 confidently wrong
(6 %). The motorway passes the bar on its own; the junction meets the 80 % but not the 10 %.

**Parking (held out, never looked at while tuning)** - 9 parked cars of
[parking-occupancy](../parking-occupancy/README.md)'s sample, named from the same kind of
pooled pixels: 5 the same (56 %), 3 light-pair (silver cars named white: the dark new asphalt as
reference lifts everything), 1 confidently wrong (a maroon car cut by the frame edge, named
silver/grey); 72 % with pairs as half, 11 % confidently wrong. It does not meet the bar: on a
lot with fresh dark asphalt, use `color=white|silver/grey`.

| by eye \ method | white | silver/grey | red |
|---|---|---|---|
| white | 3 | . | . |
| silver/grey | 3 | 1 | . |
| red | . | 1 | 1 |

**What was tuned where.** The labels were written first. The thresholds (chroma 20, share 25 %,
white 84 at the 75th percentile, black 33 at the 60th, confidence 0.4) were then chosen looking at
the statistics of **both** the motorway and the junction vehicles, so those two results are
fitted, not tested; the parking clip is the only untouched check. Varying the pooled frames
(3-12), the erosion (3-8 %) and the bottom cut (10-30 %) changes the results by at most one
vehicle per clip.

**The road reference, measured.** The same rules on raw pixels (`--reference none`):

| Clip | Same name, with road reference | without | Confidently wrong, with | without |
|---|---|---|---|---|
| motorway | 82 % (88 % with pairs as half) | 71 % (79 %) | 0 % | 12 % |
| junction | 80 % (83 %) | 33 % (50 %) | 13 % | 27 % |
| parking | 56 % (72 %) | 67 % (72 %) | 11 % | 22 % |

The junction was filmed under an overcast sky with a dim exposure: its white cars have raw
upper-quartile L* of 64-78, where the motorway's silver cars sit (65-73), so no single raw
white threshold serves both; retuning the raw thresholds still left the junction at ≤ 67 % and
≥ 20 % confidently wrong. On the parking lot the reference trades two right names for fewer
confident errors.

## Measured on the sample video

600 frames, 1280×720, 30 fps, `yolo26n-seg.pt`, the default command end to end (decode +
inference + tracking + colour measurement + drawing + H.264 encode + contact sheet and chart):

| Hardware | Time | Speed |
|---|---|---|
| CPU - Intel Core i5-14600K | 28 s | 21.2 fps |
| GPU - NVIDIA RTX 5070 Ti | 17 s | 34.7 fps |

Both were measured in one session that ran every demo of the repository back to back on a
nearly idle machine: the six demos with earlier idle-machine timings came out within 6 % of them.
For scale, vehicle-counting took 26 s and 14 s in that session. Of the extra work per
frame, measuring the colours takes about 16 ms and drawing about 15 ms (profiled on 200 frames
on a busy machine).

## Limitations

- **Dark blue reads as black.** Overcast sky reflections give the black cars of the motorway the
  same bluish b* (-8 to -12) as a dark blue car; below L* ≈ 30 the two cannot be separated from
  these pixels.
- **Beige and champagne read as white or grey**: their chroma (≈ 5-10) is far below any
  threshold that keeps grey cars grey.
- **Glossy black under an overcast sky** reflects it and can be named silver/grey.
- **Two-tone vehicles** (a red cab, a blue trailer) get the share that dominates, or `unknown`.
- **The reference assumes grey asphalt.** Fresh dark asphalt brightens every vehicle (silver →
  white), a reddish or wet road tints them; road markings and kerbs in the ring are filtered by
  lightness only.
- Thresholds were fitted to two clips (see above); a new camera may need `white_l` / `black_l`.
- Counting has the source projects' limits (line position, id switches, no "van" class).
- The colour shown in the video is provisional; the files are final.

## Sample videos

Both clips are other projects' samples, used unchanged; see each project's credit and licence:

- Motorway (default): the clip of [vehicle-counting](../vehicle-counting/README.md#sample-video),
  [“Motorway A40 - on bridge above the traffic”](https://commons.wikimedia.org/wiki/File:Motorway_A40_-_on_bridge_above_the_traffic.webm)
  by Kathinka Engels / Sounds of Changes, via Wikimedia Commons,
  [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/).
- Junction: the clip of [turning-counts](../turning-counts/README.md#sample-video),
  [“Gau-Bischofsheim - Eine Minute an der L 415”](https://commons.wikimedia.org/wiki/File:Gau-Bischofsheim_-_Eine_Minute_an_der_L_415.webm)
  by ManuelB701, via Wikimedia Commons, [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/).
- Held-out naming check only (no output is published): the clip of
  [parking-occupancy](../parking-occupancy/README.md#sample-video), marked public domain on
  Wikimedia Commons.

The demo GIF, the chart and the annotated outputs are adaptations of these clips and follow
their licences (attribution for the motorway clip).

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
