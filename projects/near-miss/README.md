<sub>[visionforge](../../README.md) › Traffic and roads</sub>

# Near miss

Traffic-safety surrogate measures at a roundabout filmed from above: the post-encroachment time
(PET) between every entering car and the circulating car it slots in front of or behind, with
the smallest gaps flagged as near misses, ranked, and shown as a frame pair each.

<p align="center"><img src="../../assets/near-miss/demo.gif" alt="Near miss demo"></p>

| On the sample | Checked against | Time, CPU / GPU | Model |
|---|---|---|---|
| 13 interactions, 9 near misses (PET under 1 s) | 16 interactions timed by eye: 13 found, none false | 143 s / 50 s | `yolo26n-obb.pt` at 1024 px, 6 MB |

**Pipeline:** oriented-box detection (YOLO26-OBB, trained on the DOTA aerial dataset) →
multi-object tracking (ByteTrack) → visits of each car to a **conflict area** per entry, with
its role (entering or circulating) from the approach lane it came down → each arrival paired
with the last car of the other stream to leave → PET, near misses under a threshold.

**Contents:** [Quickstart](#quickstart) · [Post-encroachment time](#post-encroachment-time) · [Interactive app](#interactive-app) · [Configuration](#configuration) · [How it works](#how-it-works) · [Measured](#measured-on-the-sample-video) · [Limitations](#limitations) · [Sample video](#sample-video) · [Licence notes](#licence-notes)

## Quickstart

From the repository root, after `pip install -e .` (see the [main README](../../README.md)):

```bash
python projects/near-miss/run.py
```

This processes the bundled 40-second sample (a drone hovering straight above a four-arm
roundabout), downloading the model weights (6 MB) on first run, and writes to
`outputs/near-miss/`:

| File | Content |
|---|---|
| `sample_annotated.mp4` | the video with the conflict areas (green) and approach lanes (grey outlines), every car's rotated box coloured by its role (orange entering, cyan circulating, grey before its first visit), the PET of each new interaction next to its area (red for a near miss), a table per area and the five smallest PETs so far |
| `sample_summary.json` | counts per area, the ranked near misses, the PET definition, the areas in pixels, all settings |
| `sample_summary.csv` | one row per area plus `ALL`: `area,entering,circulating,unknown,interactions,near_misses,min_pet_s,median_pet_s` |
| `sample_interactions.csv` | one row per interaction: `time_s,area,pet_s,near_miss,rank,first_id,first_role,first_leaves_s,second_id,second_role,second_arrives_s` |
| `sample_visits.csv` | one row per visit of a car to an area: `area,id,role,decided_by,enters_s,leaves_s,frames` |
| `sample_nearmiss_01.jpg` ... | one per near miss, numbered by rank: the first car's last frame in the area next to the second car's first frame in it |

Expected result on the sample (identical on CPU and GPU):

```
area   entering  circulating  unknown  interactions  near_misses  min_pet_s  median_pet_s
-----  --------  -----------  -------  ------------  -----------  ---------  ------------
north         9            3        0             3            3        0.2           0.5
west          5            5        0             7            4       0.23          0.97
south         1            7        1             2            1       0.53          1.43
east          3            4        0             1            1       0.63          0.63
ALL          18           19        1            13            9        0.2          0.67

13 entering/circulating interactions, 9 near misses (PET < 1 s):
   1. north    PET 0.20 s  at  38.34 s  (#20 circulating then #26 entering)
   2. west     PET 0.23 s  at  36.97 s  (#25 circulating then #24 entering)
   3. north    PET 0.50 s  at  26.99 s  (#16 circulating then #19 entering)
   4. south    PET 0.53 s  at  12.78 s  (#4 circulating then #9 entering)
   5. west     PET 0.63 s  at   8.04 s  (#3 circulating then #4 entering)
   6. east     PET 0.63 s  at  18.22 s  (#9 circulating then #10 entering)
   7. west     PET 0.67 s  at   6.14 s  (#2 entering then #3 circulating)
   8. north    PET 0.73 s  at   3.14 s  (#1 circulating then #3 entering)
   9. west     PET 0.97 s  at  17.72 s  (#8 entering then #13 circulating)
```

Counts are of visits, so a car that passes two areas counts in both; the one `unknown` is a
circulating car whose track began inside the south area (it takes part in no interaction).
Nine near misses: eight clearly under 1 s by eye, and the ninth (0.97 s) is one of two that
sit on the threshold (see [Measured](#measured-on-the-sample-video)).

The frame pair of the smallest one, `sample_nearmiss_01.jpg`: the circulating car (cyan) has
just cleared the north conflict area when the entering car (orange) reaches it, 6 frames later.

<p align="center"><img src="../../assets/near-miss/nearmiss_north.jpg" width="640" alt="Frame pair of the smallest PET on the sample: a circulating car leaves the north conflict area, an entering car reaches it 0.20 s later"></p>

Other thresholds and models from the command line:

```bash
python projects/near-miss/run.py --threshold 1.5             # near miss = PET under 1.5 s
python projects/near-miss/run.py --weights yolo26s-obb.pt    # finds more dark cars, see Measured
python projects/near-miss/run.py --source my_roundabout.mp4 --config my_areas.yaml
```

## Post-encroachment time

PET is a standard surrogate safety measure: instead of waiting for crashes, it measures how
close two road users came to using the same piece of road at the same time.

- A **conflict area** is drawn at each entry, on the patch just past the give-way line where
  the entering lane and the circulating lane share road. A car is **in** the area while its
  rotated box overlaps it (touching is enough, `pet.min_overlap: 0`).
- **PET** = the first frame the second car is in the area minus the last frame the first car
  was in it, divided by the frame rate. 0.20 s on the sample is 6 frames at 29.97 fps; the
  frame rate limits the resolution to 0.03 s.
- Only pairs from **different streams** count: an entering car and a circulating car, in
  either order (circulating car clears the area, entering car pulls in behind it; or the
  entering car pulls out and a circulating car arrives behind it). Two circulating cars one
  after the other are following traffic, not a conflict.
- **Each arrival** is paired with the last car of the other stream to have **left** the area
  before it arrived. Three entering cars that slot in behind one circulating car give three
  pairs, each with its own PET. Pairs more than `pet.window_seconds` (3 s) apart are separate
  traffic, not an interaction.
- A **near miss** is an interaction with PET under `pet.threshold_seconds` (1 s by default;
  1 to 1.5 s are common choices in the literature). PET of zero or less would mean both cars
  were in the area at once; that did not happen on the sample.

**The shadow bias.** The model's rotated box covers the car and, on this sunny clip, part of
its shadow, so a box touches the area a little before the car body does and leaves it a little
after. Both ends move towards each other and **PET reads short**: on the sample by 0.06 s on
average (0 to 0.13 s) against PETs read by eye from the car bodies. A near
miss is flagged on the box values; a gap just over the threshold can be flagged on a sunny
day and not on an overcast one.

**Time to collision** is not reported. It needs speeds and paths projected forward, and there
was no way on this clip to check it against anything; PET only needs the times a car enters
and leaves an area, which can be read off the frames.

## Interactive app

```bash
python projects/near-miss/app.py
```

Opens a Gradio app (http://127.0.0.1:7860; set `GRADIO_SERVER_PORT` for another port) with the
sample and its conflict areas loaded. Edit the areas (YAML or JSON, previewed on the first
frame), choose the threshold, the model and the confidence, then get the annotated video, the
ranked near misses with their frame pairs, the table per area and the JSON/CSV files.

## Configuration

Everything lives in [`config.yaml`](config.yaml); the main keys:

| Key | Default | Meaning |
|---|---|---|
| `source` | `../../assets/near-miss/sample.mp4` | input video (relative to the config file) |
| `output_dir` | `../../outputs/near-miss` | where results are written |
| `model.weights` | `yolo26n-obb.pt` | `yolo26s-obb.pt` (21 MB) finds more dark cars at 2.4 times the CPU time (see [Measured](#measured-on-the-sample-video)) |
| `model.imgsz` | `1024` | the size the DOTA checkpoints were trained at; cars are 60-90 px long on the sample |
| `model.confidence` | `0.25` | detection threshold |
| `model.classes` | `[small vehicle, large vehicle]` | DOTA classes kept |
| `tracker.lost_track_buffer` | `60` | frames a lost track is kept: dark cars blink in and out of detection |
| `conflicts` | `north`, `west`, `south`, `east` | one per entry: a `name`, a `zone` (the conflict area) and an `approach` (the arm's inbound lane), each `{points: [[x, y], ...]}` as fractions of the frame (`units: pixel` for pixels) |
| `pet.threshold_seconds` | `1.0` | near miss: PET under this (`--threshold`) |
| `pet.window_seconds` | `3.0` | longer gaps are not interactions |
| `pet.min_frames` | `3` | frames in an area before a visit counts (a box grazing a corner is not a visit) |
| `pet.merge_seconds` | `1.0` | a car back in the same area this soon continues its visit (the detector lost it for a moment) |
| `pet.min_overlap` | `0.0` | share of the box that must be inside the area; 0 = touching it |
| `pet.lookback_seconds` | `3.0` | how far back "was it in the approach lane?" looks |
| `pet.min_history_seconds` | `0.2` | a car seen at least this long before the area, never in the approach, is circulating |
| `snapshots` | `true` | write the frame pair of every near miss (`--no-snapshots`) |

**Drawing the areas.** Run `python -m core.draw --project near-miss` and click the points on a
frame of your own video. Put each `zone` where an entering car first moves into the
circulating lane, just past the give-way line, and big enough that a car spends at least
`min_frames` frames in it. The `approach` covers the inbound lane up to the give-way line and
must not reach into the circle: a circulating car that passed through it would be taken for an
entering one. Areas belong to one camera view: redraw them for another video.

## How it works

| Step | Code | Notes |
|---|---|---|
| Detect | [`backend.py`](backend.py) | Ultralytics YOLO26-OBB pretrained on DOTA v1 at 1024 px, "small vehicle" and "large vehicle"; the four rotated corners travel in `detections.data`. Copied from aerial-counting's backend (projects do not import each other). |
| Track | [`core/tracking.py`](../../core/tracking.py) | ByteTrack on the upright envelopes of the rotated boxes. |
| Visit | [`logic.py`](logic.py) | For each car and area, the runs of frames in which the rotated box overlaps the area (exact convex intersection); runs shorter than `min_frames` are dropped, gaps up to `merge_seconds` are bridged. |
| Role | [`logic.py`](logic.py) | **Entering** if the centre of the car's box was in that area's approach lane during the `lookback_seconds` before the visit, or is during the visit (a track that starts with the car already touching the area); **circulating** if the car was seen for `min_history_seconds` before the visit and never in the approach; otherwise **unknown**, and the visit takes no part in any pair. Deciding unknown roles from the direction of motion was tried and dropped: at the south arm of the sample the entering lane joins the circle at a shallow angle, both streams cross the area in nearly the same direction, and it produced a false near miss. |
| PET | [`logic.py`](logic.py) | Each arrival paired with the last car of the other stream to leave, as above; recomputed every frame (open visits count with their last frame so far), final once the first car has left for good. |
| Draw and snapshot | [`pipeline.py`](pipeline.py) | Areas, role-coloured boxes, the flash of each new PET, the two panels and the colour key. The last few seconds of every area are kept as JPEG crops in memory, so the frame pair of a near miss can be cut out once both ends are known; this also works on a live stream. |

Everything in `logic.py` is unit-tested without a model, and the whole pipeline runs in the
tests on a synthetic top-down video with a fake detector (`tests/test_near_miss.py`).

## Measured on the sample video

1199 frames, 1280×720, 29.97 fps, `yolo26n-obb.pt` at 1024 px, the default command end to end
(decode + inference + tracking + drawing + H.264 encode):

| Hardware | Time | Speed |
|---|---|---|
| CPU - Intel Core i5-14600K | 143 s | 8.4 fps |
| GPU - NVIDIA RTX 5070 Ti | 50 s | 23.8 fps |

These timings were measured while other programs were using the machine, so idle-machine times
will be shorter. With `--weights yolo26s-obb.pt` the CPU run took 344 s (3.5 fps, partly while
tests ran alongside) and the GPU run 61 s (19.6 fps). The CPU and GPU runs gave identical
results (every row of all three CSV files) with each model.

**Accuracy check.** I went through the clip by eye area by area (a crop of each area every
0.33 s), listed every car that passed through and whether it came down that arm's approach or
round the circle, and paired them by the rule above: **16 interactions** (north 5, west 8, south
2, east 1). For each one I then read the frames one by one, enlarged, and noted the last frame
the first car's **body** touched the area and the first frame the second car's did (reading
error about one frame, 0.03 s; two dark cars whose bumpers merge with their shadows, about two
frames).

<details>
<summary>All 16 interactions: PET by eye and by each model</summary>

| Area | Second car arrives (by eye) | Pair | By eye | `yolo26n-obb` (default) | `yolo26s-obb` |
|---|---|---|---|---|---|
| north | 3.2 s | circulating, then entering | 0.80 | 0.73 | 0.67 |
| west | 6.2 s | entering, then circulating | 0.77 | 0.67 | 0.70 |
| west | 8.1 s | circulating, then entering | 0.67 | 0.63 | 0.63 |
| west | 10.5 s | entering, then circulating | 1.53 | 1.47 | 1.47 |
| south | 12.8 s | circulating, then entering | 0.63 | 0.53 | 0.53 |
| west | 15.3 s | circulating, then entering | 1.07 | 1.07 | 1.03 |
| south | 16.7 s | entering, then circulating | 2.47 | 2.34 | 2.40 |
| west | 17.7 s | entering, then circulating | 1.00 | 0.97 | 1.03 |
| east | 18.2 s | circulating, then entering | 0.63 | 0.63 | 0.60 |
| north | 21.8 s | circulating, then entering (two dark SUVs) | 0.97 | missed | 1.20 |
| west | 25.0 s | entering, then circulating (two dark SUVs) | 1.50 | missed | missed |
| north | 25.4 s | entering (dark SUV), then circulating | 1.80 | missed | 1.74 |
| north | 27.0 s | circulating, then entering | 0.50 | 0.50 | 0.43 |
| west | 37.0 s | circulating, then entering | 0.33 | 0.23 | 0.23 |
| north | 38.5 s | circulating, then entering | 0.33 | 0.20 | 0.27 |
| west | 39.6 s | circulating, then entering (queued behind the 37.0 s car) | 2.94 | 2.87 | 2.90 |

</details>

- **`yolo26n-obb` (default): 13 of the 16 interactions, no false ones.** All 13 have the
  right pair of cars, in the right order and with the right roles. Its PETs are 0 to 0.13 s
  short of the values by eye, 0.06 s on average (the shadow bias above). It misses the three
  interactions that involve two dark SUVs at 20-26 s, which it does not detect in enough
  frames near the areas.
- **Near misses.** By eye 8 interactions are clearly under 1 s, and two sit on the threshold
  (1.00 s and 0.97 s, both within the reading error of 1 s). The default run flags the 8, plus
  one of the two on the threshold (west at 17.7 s: 0.97 s, 1.00 s by eye); the other (north at
  21.8 s) is one of the interactions it misses.
- **`yolo26s-obb`: 15 of 16, no false ones.** It finds the dark SUVs at the north arm but not
  at the west one. Its PETs are within 0.13 s of the values by eye and 0.06 s short on
  average, except at north 21.8 s, where it finds the dark entering SUV only once it is well
  into the area: 1.20 s against 0.97 s by eye, so that borderline near miss is not flagged
  either. It flags exactly the 8 clear near misses and neither of the two on the threshold.

**Why the nano model.** The small model finds two more of the 16 interactions, both above the
threshold as it measures them (1.20 s and 1.74 s), so the near-miss lists of the two models
differ only in the 0.97 s pair on the threshold. It costs 3.7 times the download (21.7 MB
against 5.9 MB) and 2.4 times the CPU time (344 s against 143 s on this busy machine, far past
the two minutes a demo on a CPU should take). That is not clearly better for this demo's
output, so the default is the smallest model that meets the bar. Where dark cars are common,
or on a GPU (61 s against 50 s), `--weights yolo26s-obb.pt` is worth its cost: a missed
interaction is a near miss that may never be seen.

How far to trust this: the conflict areas, the approach lanes and the 3 s window were drawn and
chosen on this same clip, so it shows the method works on this roundabout with these settings,
not how it does on one it has not seen.

## Limitations

- **Dark cars.** The DOTA-trained detector misses dark vehicles in some frames, the more so in
  shadow; a missed car is a missed interaction, and one found late reads a longer PET. The
  default nano model misses 3 of the 16 interactions on the sample this way; the small model
  misses 1.
- **Shadows** make PET read short by about 0.06 s on this sunny clip (up to 0.13 s); the bias
  depends on the sun and on the direction each car travels.
- **The camera must not move.** The areas are fixed pixel polygons: a drone drifting or
  turning moves the road under them. The sample's drone hovers without visible drift.
- **Straight down only.** The detector was trained on images taken from directly above; an
  oblique camera needs another detector, and the areas would be in the wrong perspective for
  PET to mean the same thing at every entry.
- **Only entering against circulating.** Exiting cars, pedestrians and cyclists are not
  considered; neither are rear-end conflicts within one stream.
- **The roles rest on the approach lanes.** A car whose track begins only at the area (it was
  hidden or undetected on the approach) gets no role and no pair; a car that leaves the circle
  and comes back in is taken as entering again.
- **Frame-rate resolution.** PET is measured in whole frames: 0.03 s at 30 fps, 0.07 s at
  15 fps.
- Not a validated safety study: a demo of the measure on one 40-second clip.

## Sample video

["An aerial view of a roundabout with cars driving through it"](https://www.pexels.com/video/an-aerial-view-of-a-roundabout-with-cars-driving-through-it-8918404/)
by Jack Kennedy, on Pexels, published 26 July 2021, free to use under the
[Pexels License](https://www.pexels.com/license/). Changes: the Pexels 720p version cut to
238-278 s (40 s), audio removed, re-encoded to H.264 with `python -m core.media clip`. The demo
GIF, the frame-pair image and the annotated outputs are derived from it.

## Licence notes

The code in this folder is AGPL-3.0 like the rest of the repository, and the weights,
`yolo26n-obb.pt` (or `yolo26s-obb.pt`), are downloaded from Ultralytics on first run (they are
not part of the repository); Ultralytics publishes its pretrained models under AGPL-3.0. They
were trained on DOTA v1, whose images and annotations are for academic use only. The
[Ultralytics documentation](https://docs.ultralytics.com/datasets/obb/dota-v2/) says
Ultralytics reads that restriction as applying to the dataset, not to weights trained on it,
and asks users to review the [DOTA terms](https://captain-whu.github.io/DOTA/dataset.html) for
their own use. The Pexels License allows the clip to be used and modified for free, but not to
be sold unaltered or redistributed on other stock photo or video platforms. More in
[Pretrained weights](../../README.md#pretrained-weights).
