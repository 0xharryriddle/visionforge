<sub>[visionforge](../../README.md) › Farm, nature and industry</sub>

# Wildlife monitor

Camera-trap triage: a trail camera records hours of mostly empty footage, and this demo turns it
into a **visit log** - one row per visit with the species, start, end, duration, the most animals
in view at once and the best snapshot of the visit - plus a contact sheet, a timeline and the
share of the footage in which no animal is seen.

<p align="center"><img src="../../assets/wildlife-monitor/demo.gif" alt="Wildlife monitor demo"></p>

| On the sample | Checked against | Time, CPU / GPU | Model |
|---|---|---|---|
| 5 of 5 visits, start and end within 0.1 s; species 2 of 5 | every clip checked frame by frame by eye | 31 s / 18 s | `yoloe-26n-seg-pf.pt`, 16 MB |

**Pipeline:** open-vocabulary instance segmentation (YOLOE, prompt-free) on every frame, with the
camera's burned-in status bar blanked → the frames with animals are grouped into **visits** (a
visit goes on while an animal reappears within a few seconds; a cut to the next clip of the
memory card ends it; a visit shorter than a second is a false trigger) → per visit a
confidence-weighted **species vote**, the **most animals at once**, and the **best frame**
(large, confident, sharp, fully inside the picture).

The model finds animals far better than it names them. On the sample every visit is found with
the right start and end, but only two of the five are given the right species (see
[Measured on the sample video](#measured-on-the-sample-video)). Read the species column as a hint
and the snapshot as the answer.

**Contents:** [Quickstart](#quickstart) · [Interactive app](#interactive-app) · [Configuration](#configuration) · [How it works](#how-it-works) · [Measured](#measured-on-the-sample-video) · [Limitations](#limitations) · [Sample video](#sample-video) · [Licence notes](#licence-notes)

## Quickstart

From the repository root, after `pip install -e .` (see the [main README](../../README.md)):

```bash
python projects/wildlife-monitor/run.py
```

On first run this downloads one file, the prompt-free YOLOE-26 nano checkpoint
`yoloe-26n-seg-pf.pt` (16 MB), into `weights/`. Nothing else is downloaded or installed. The run
processes the bundled 46-second sample, five trail-camera clips played one after another like
the contents of a memory card, and writes these files to `outputs/wildlife-monitor/`:

| File | Content |
|---|---|
| `sample_annotated.mp4` | the video with masks and `name confidence` labels per animal, the status bar shaded, a panel with the clip, time, animals in view, the current visit and its species vote so far, visits so far and the empty share so far, and a `clip N` tag at every cut |
| `sample_summary.json` | model and settings, the clips, the visits (with every name's share of the vote), the rejected false triggers with their reason, visits and seconds per species, the empty share |
| `sample_summary.csv` | the visit log: `visit,clip,species,start_s,end_s,duration_s,most_at_once,ended,snapshot_s,votes,snapshot` |
| `sample_snapshots/visit_NN_<species>.jpg` | the best frame of each visit, the animal boxed, with a caption |
| `sample_contact_sheet.png` | the best frame of every visit on one page |
| `sample_timeline.png` | the footage on one strip: clips, visits coloured by species, animals in view per frame, rejected false triggers |

Expected output (a GPU run; the table is identical on CPU and GPU, the timing line is not):

```
source  .../assets/wildlife-monitor/sample.mp4
model   yoloe-26n-seg-pf.pt on cuda:0, names ['deer', 'moose', 'bison', 'wolf', 'coyote', 'fox', 'bear', 'goose', 'duck', 'swan', 'animal', 'bird']
frame 69/690 (10.0%)
...
visit  clip  species  start_s  end_s  duration_s  most_at_once        ended  snapshot_s                              votes             snapshot
-----  ----  -------  -------  -----  ----------  ------------  -----------  ----------  ---------------------------------  -------------------
1         1    goose      0.0    8.0         8.0             6   clip ended         6.1      goose 91% / duck 8% / deer 1%   visit_01_goose.jpg
2         2    moose      8.0   18.0        10.0             1   clip ended         8.1  moose 48% / animal 43% / bison 9%   visit_02_moose.jpg
3         3  animal?     18.0   28.0        10.0             1   clip ended        19.1      animal 91% / bear 4% / fox 3%  visit_03_animal.jpg
4         4     deer     28.0   32.5         4.5             2    left view        28.3    deer 49% / animal 41% / duck 5%    visit_04_deer.jpg
5         5  animal?     38.0   46.0         8.0             2  video ended        44.3                        animal 100%  visit_05_animal.jpg

690 frames in 17.5s (39.5 fps end to end)
...
5 visits in 46.0 s of footage (5 clips); 11.9 % without an animal; 0 false trigger(s) rejected
```

`species` ends in `?` when the model only said "animal" (see `generic` below), and `ended` says
why a visit closed:

| `ended` | Meaning |
|---|---|
| `left view` | no animal for longer than `gap_seconds` |
| `clip ended` | a cut to the next clip of the memory card |
| `video ended` | still in view on the last frame |

A candidate shorter than `min_seconds` is not a visit; it is listed under `rejected` in the JSON
with its reason (`too short: 0.2 s < 1 s`) and drawn as a grey tick on the timeline.

![Contact sheet of the sample](../../assets/wildlife-monitor/contact_sheet.png)

![Timeline of the sample](../../assets/wildlife-monitor/timeline.png)

## Interactive app

```bash
python projects/wildlife-monitor/app.py
```

Opens a Gradio app (http://127.0.0.1:7860; set `GRADIO_SERVER_PORT` for another port). Upload footage or click the sample, edit the names to
look for and the generic names, the confidence, the gap that ends a visit and the shortest visit,
and choose whether the footage is several clips in a row and whether to ignore the status bar
(ticked for the sample, unticked for an upload: the bar's position is the sample camera's).
You get the annotated video, the visit table, the contact sheet, the timeline, and the JSON, CSV
and snapshot files. The **Model** menu offers the nano and small prompt-free checkpoints.

## Configuration

Everything lives in [`config.yaml`](config.yaml). The main keys:

| Key | Default | Meaning |
|---|---|---|
| `source` | `../../assets/wildlife-monitor/sample.mp4` | input video (relative to the config file) |
| `output_dir` | `../../outputs/wildlife-monitor` | where results are written |
| `model.backend` | `yoloe-seg` | the open-vocabulary backend, [`core/models/yoloe_seg.py`](../../core/models/yoloe_seg.py) |
| `model.weights` | `yoloe-26n-seg-pf.pt` | `yoloe-26s-seg-pf.pt` is the larger prompt-free checkpoint |
| `model.classes` | `[deer, moose, bison, wolf, coyote, fox, bear, goose, duck, swan, animal, bird]` | names to look for, from the checkpoint's 4,585-name vocabulary; set them to the species your camera can see |
| `model.confidence` | `0.25` | detection threshold |
| `model.device` | `auto` | GPU if usable, otherwise CPU |
| `ignore` | the bottom 7 % of the frame | polygons (`name`, `points` as fractions of the frame) blanked before the model sees the frame: the camera's status bar |
| `visits.gap_seconds` | `5.0` | a visit goes on while an animal reappears within this long |
| `visits.min_seconds` | `1.0` | shorter candidates are false triggers |
| `visits.hold_seconds` | `0.5` | a number of animals counts as "at once" when it holds this long |
| `visits.generic` | `[animal, bird]` | names that make a visit but name no species |
| `visits.min_species_share` | `0.25` | the specific names need this share of a visit's votes, otherwise it is reported as `animal?` |
| `visits.cut_threshold` | `0.05` | frame change that marks a cut between clips; `null` for one continuous recording |
| `visits.min_box_area`, `visits.max_box_area` | `0`, `null` | ignore detections outside this size range (fractions of the frame) |
| `snapshots.*` | | weights of the best-frame score (see "How it works") and the contact sheet's columns |
| `annotation.*` | | masks / labels; animals are always coloured by name |

Command-line flags override the file:

```bash
python projects/wildlife-monitor/run.py \
    --source card.mp4 \
    --species "deer, fox, raccoon, animal" \
    --gap 60 \
    --min-visit 2 \
    --no-cuts \
    --device cpu \
    --set "ignore=[{name: status bar, points: [[0, 0.95], [1, 0.95], [1, 1], [0, 1]]}]"

python projects/wildlife-monitor/run.py --no-ignore                 # no status bar to blank
python projects/wildlife-monitor/run.py --weights yoloe-26s-seg-pf.pt
```

A name outside the vocabulary fails with the closest names it does contain. The vocabulary has
deer, roe deer, fawn, moose, reindeer, antelope, bison, wolf, coyote, fox, bear, brown bear,
mountain lion, bobcat, badger, beaver, otter, raccoon, squirrel, rabbit, goose, duck, swan, owl,
eagle, turkey and many more, but **no elk, boar, lynx, hare, skunk or porcupine**. List them all
in Python with `from ultralytics import YOLOE; YOLOE("weights/yoloe-26n-seg-pf.pt").names`
(after a first run has downloaded the checkpoint). Run
`python projects/wildlife-monitor/run.py --help` for every flag.

The gap that ends a visit is 5 s here because the sample is short. For real camera-trap data use
minutes: ecologists often count detections of the same species less than 30 minutes apart as one
event. For one long recording from a single camera, turn the cut detection off (`--no-cuts`).

## How it works

| Step | Code | Notes |
|---|---|---|
| Blank | [`pipeline.py`](pipeline.py) | the `ignore` polygons are painted black on a copy of the frame before inference, so the status bar's date, temperature and logo can never become an "animal" |
| Segment | [`core/models/yoloe_seg.py`](../../core/models/yoloe_seg.py) | YOLOE-26 nano prompt-free, its built-in vocabulary cut down to `model.classes`, so the names compete only with each other |
| Cut | [`logic.py`](logic.py) `CutDetector` | the median change of a 64×36 grey thumbnail between two frames. On a fixed camera a moving animal changes only the pixels it covers, so the median stays near 0; a cut to another clip (another time of day, another camera) changes almost every pixel |
| Visits | [`logic.py`](logic.py) `VisitLog` | a visit starts on the first frame with an animal and goes on while an animal reappears within `gap_seconds`; a cut ends it; one shorter than `min_seconds` is rejected. Start = first frame with an animal, end = end of the last one |
| Species | [`logic.py`](logic.py) `species_vote` | every detection of every frame of the visit votes for its name with its confidence. The specific names (not `generic`) must hold `min_species_share` of the votes together, and the largest wins; otherwise the visit is `animal?`. The table shows the top three shares |
| At once | [`logic.py`](logic.py) `peak_count` | the largest number of animals held for `hold_seconds` (frames with that many or more, uninterrupted by a frame with fewer), so one frame with a double detection does not count; frames inside a visit where the model found no animal are dropouts and neither count nor break the run, so an animal found only on every other frame is still 1 |
| Snapshot | [`logic.py`](logic.py) `snapshot_score` | per animal: size (√(area / 10 % of the picture), capped at 1) × confidence × sharpness (variance of the Laplacian of the box, s / (s + 100)) × 0.4 if the box touches the picture's edge, a black bar or the status bar. The black bars of a 4:3 clip in a 16:9 frame are found per frame (`content_bounds`). The visit's snapshot is its frame with the best-scoring animal |
| Report | [`report.py`](report.py) | captioned snapshots, contact sheet and timeline, drawn with OpenCV |

[`pipeline.py`](pipeline.py) wires these together. All of `logic.py` and `report.py` works without
a model and is unit-tested in [`tests/test_wildlife_monitor.py`](../../tests/test_wildlife_monitor.py),
together with an end-to-end run on a synthetic two-clip video with a fake model. Nothing is
tracked: a visit needs to know that animals are there and how many, not which one is which.

**Why "animal" and "bird" are in the class list.** The vocabulary is cut down to the listed names,
so an animal is found only if one of them scores above the threshold. With ten species names
alone, the infrared clip of the foxes gave a detection on 1 of its 120 frames; with "animal" added
it gives detections on all 120, under that name. A generic name keeps such an animal in the log
as `animal?` instead of losing it.

## Measured on the sample video

690 frames, 1280×720, 15 fps, `yoloe-26n-seg-pf.pt`, end to end (decode + inference + drawing +
H.264 encode):

| Hardware | Time | Speed |
|---|---|---|
| CPU - Intel Core i5-14600K | 31 s | 22.5 fps |
| GPU - NVIDIA RTX 5070 Ti | 18 s | 39.5 fps |

Both were measured in one session that ran every demo of the repository back to back on a
nearly idle machine: the six demos with earlier idle-machine timings came out within 6 % of them.
The whole command, start-up included, took 34 s and 21 s.

The CPU run (CPU-only PyTorch) and the GPU run give the same table and pick the same snapshot
frames. Underneath, the two differ on one frame of the geese clip (7 geese against 6 in view,
visible on the timeline) and in the third decimal of two vote shares in the JSON.

### Checked by eye, visit by visit

Every clip was looked at frame by frame around each appearance and disappearance, and the
animals counted on enlarged frames.

| Visit | What the clip shows | Reported | Species | Most at once (eye / run) | Start and end |
|---|---|---|---|---|---|
| 1 (clip 1, day, 0-8 s) | Canada geese feeding along the track: seven near the camera and an eighth further off by the water | `goose` (goose 91 %, duck 8 %) | right | 8 / 6 (7 on single frames) | the whole clip, as by eye |
| 2 (clip 2, day, 8-18 s) | a black wolf walks past close to the camera and out of view at 12.4 s, then is seen again from 14.8 s, small, far up the track | `moose` (moose 48 %, animal 43 %, bison 9 %) | **wrong**: "wolf" never gets a vote | 1 / 1 | the whole clip, as by eye; the run's gap is 12.1-14.2 s, by eye 12.4-14.8 s, and it stays inside the visit |
| 3 (clip 3, day, 18-28 s) | an elk cow walks past filling half the frame, out of view at 22.8 s; her calf comes in at 25.2 s | `animal?` (animal 91 %, bear 4 %, fox 3 %) | not named; there is no "elk" in the vocabulary | 1 / 1 | the whole clip; gap 22.5-25.3 s (by eye 22.8-25.2 s) inside the visit |
| 4 (clip 4, day, 28-38 s) | a white-tailed deer doe and her fawn, out of view at 32.6 s; then 5.4 s of empty track | `deer` (deer 49 %, animal 41 %) | right | 2 / 2 | 28.0-32.5 s, by eye 28.0-32.6 s |
| 5 (clip 5, infrared, 38-46 s) | a red fox vixen and three kits at night, close to the camera, overlapping | `animal?` (animal 100 %) | not named; "fox" never gets a vote | 4 / 2 | the whole clip, as by eye |

**Result:** 5 of 5 visits found, each with its start and end within 0.1 s of what is seen (four of
them run from cut to cut), no visit split in two and none invented. Species: 2 right (goose,
deer), 1 wrong (the wolf as "moose"), 2 left unnamed (the elk, which the vocabulary cannot name,
and the foxes at night). Most at once: right for the wolf, elk and deer, short by 2 for the geese
and the foxes. The empty share, 11.9 % (the 5.5 s from the end of the deer visit at 32.5 s to the next cut),
matches the footage.

**False visits.** None. No candidate was rejected as a false trigger, no frame of the empty
stretches (the 5.4 s of empty track after the deer, the 2 s gaps in the wolf and elk clips) has a
detection, and the long shadows on the track in the elk clip were never detected. Inside visits
the model makes small mistakes that the visit logic absorbs: the fawn is called "goose" on some
frames, and the elk cow gets a second, overlapping detection on a few frames (the hold of 0.5 s
keeps the count at 1).

**The status bar.** Both cameras burn a bar into the bottom of the picture (logo, moon phase,
temperature, date, time). With this class list, the run without blanking (`--no-ignore`) gives
the same five visits and no detection inside the bar; the unrestricted vocabulary, though, labels
the bar's text as "blog", "copy" and "history". The blanking is a safeguard for other class lists
and cameras. Its cost here: the 4:3 clips have a thinner bar, so the 7 % band also blanks the
bottom 25 pixels of their picture.

**Infrared against daylight.** The infrared visit is found as well as the daylight ones - every
frame of it has a detection - but the model cannot name anything in it and sees 2 animals where
there are 4: the kits press against their mother and the masks merge (their edges are often cut
straight along a box side). In daylight it names 2 of 4 visits right.

**Species naming.** Restricted to a list of names, the prompt-free model still mixes up animals
that look nothing alike: before choosing the default list, three lists were tried on this reel.
With 19 North American species the wolf was "moose" (74 %), the elk "mountain lion" (59 %) and
the foxes "bobcat" (63 %). With 10 species and no generic name, the wolf was "moose" (91 %) and
the foxes were not found at all. The default list (10 species + "animal", "bird") is the third.
The larger `yoloe-26s-seg-pf.pt` does not name more of them right: it calls the wolf, the elk
and the foxes `animal?` (the wolf with 19 % "bison"), the geese and the deer right, and also counts
6 geese and 2 foxes. A free-text YOLOE checkpoint or a dedicated camera-trap classifier would be
the next step for naming; neither is part of this demo.

**What was tuned on this clip.** The class list (above), the cut threshold (the measured change is
0.08-0.29 at the four cuts and at most 0.035 inside the clips; 0.05 is between), and the 5 s gap,
which keeps the wolf's return and the elk calf in the visit they belong to. The snapshot weights
and the hold time were set beforehand and not changed. So the visit timings show the method works
on this reel; the species results are what to expect.

## Limitations

- **Species names are unreliable.** See above. The visit log is a triage tool: it tells you where
  in hours of footage to look, with a snapshot; it does not replace a person naming the species.
  Only names in the vocabulary can be reported; elk, boar, lynx and hare cannot.
- **Groups are undercounted** when animals overlap (the fox family) or are small and far away
  (the eighth goose). "Most at once" is a lower bound.
- **Visits are per clip.** The demo treats each clip as a separate visit even when the same
  animal is in the next one; on a real card, set `gap_seconds` in minutes and group clips by the
  camera's own timestamps (not read here: the status bar is blanked, not read).
- **The cut detector** assumes a fixed camera. A camera that pans, or a sudden flash of light in
  one clip, can create a cut; two clips that start and end on nearly the same picture can hide
  one. `--no-cuts` or a different `cut_threshold` fixes either for a given card.
- **The status-bar band** is drawn for these two cameras; draw your own (`ignore`).
- Masks of a large animal close to the camera are sometimes cut along a straight line; boxes and
  counts are not affected.
- A visit shorter than `min_seconds` is dropped as a false trigger, so a bird crossing the frame
  in half a second is lost.
- The reel has little empty footage (11.9 %), unlike a real card; it was not padded with
  invented empty footage.

## Sample video

The sample is five public-domain trail-camera clips of the U.S. Fish and Wildlife Service, joined
in the order of the dates burned into them, from two cameras at the National Elk Refuge in
Wyoming (a Foxelli camera filming at 1280×720 and a CampPark T80 filming at 1728×1296). The wolf,
geese, elk and deer clips show the same pond and track; the fox clip shows a den site at night.

| Reel | Clip (Wikimedia Commons file page) | Seconds used | Date on the file page | Licence review on the page |
|---|---|---|---|---|
| 0-8 s | [Canada Geese on Trail Camera (50222797812).webm](https://commons.wikimedia.org/wiki/File:Canada_Geese_on_Trail_Camera_(50222797812).webm) | 0-8 of 10 | 13 August 2020 | not yet reviewed ("Flickr review needed") |
| 8-18 s | [Wolf on Trail Camera.webm](https://commons.wikimedia.org/wiki/File:Wolf_on_Trail_Camera.webm) | 0-10 (all) | 13 August 2020 | reviewed 7 February 2021 |
| 18-28 s | [Elk at National Elk Refuge.webm](https://commons.wikimedia.org/wiki/File:Elk_at_National_Elk_Refuge.webm) | 0-10 (all) | 13 July 2021 | reviewed 9 February 2024 |
| 28-38 s | [White-tailed Deer at National Elk Refuge (1).webm](https://commons.wikimedia.org/wiki/File:White-tailed_Deer_at_National_Elk_Refuge_(1).webm) | 0-10 (all) | 13 July 2021 | reviewed 12 February 2024 |
| 38-46 s | [Fox Squad on the National Elk Refuge.webm](https://commons.wikimedia.org/wiki/File:Fox_Squad_on_the_National_Elk_Refuge.webm) | 0-8 of 20 | 18 May 2022 | not yet reviewed ("License review needed") |

All five: author USFWS Mountain-Prairie (video credit Kari Cieszkiewicz/USFWS), via Wikimedia
Commons; public domain as works of a U.S. Fish and Wildlife Service employee made in the course
of official duties ([`PD-USGov-FWS`](https://commons.wikimedia.org/wiki/Template:PD-USGov-FWS)),
imported from the
[USFWS Mountain-Prairie Flickr stream](https://www.flickr.com/photos/usfwsmtnprairie/). Two of
the pages still wait for a reviewer to confirm the licence on Flickr; the pages carry no other
warning. Public domain status as a U.S. federal work is clear in the United States.

**Changes.** Commons' own VP9 transcodes were used (720p for four clips, 1080p for the fox, which
has no 720p transcode), not the original files. A throwaway script joined them with the ffmpeg
bundled with `imageio-ffmpeg` (`python -m core.media` clips and makes GIFs but does not join):
each clip trimmed to the seconds above, scaled to 720 pixels high, the three 4:3 clips padded
with black bars at the sides to 1280×720 (not cropped, so the whole picture is kept, the elk's
head included), converted from 30 to 15 fps, the audio dropped, and the five joined with hard
cuts into a near-lossless intermediate:

```bash
ffmpeg -ss 0 -t 8 -i geese.webm -ss 0 -t 10 -i wolf.webm -ss 0 -t 10 -i elk.webm \
       -ss 0 -t 10 -i deer.webm -ss 0 -t 8 -i fox.webm -filter_complex \
  "[0:v]scale=-2:720:flags=lanczos,pad=1280:720:(ow-iw)/2:0:black,setsar=1,fps=15,format=yuv420p[v0];
   ... the same for [1:v] to [4:v] ...;
   [v0][v1][v2][v3][v4]concat=n=5:v=1:a=0[out]" \
  -map "[out]" -an -map_metadata -1 -c:v libx264 -preset slow -crf 12 reel.mp4
python -m core.media clip reel.mp4 assets/wildlife-monitor/sample.mp4 --crf 30
```

Nothing was added or removed inside a clip: no empty stretches were made up and no animal was
pasted in. The final file is H.264, 1280×720, 15 fps, 46 s, 5.5 MB. The demo GIF, the contact
sheet, the timeline and the annotated outputs are derived from it.

## Licence notes

The code is AGPL-3.0 like the rest of the repository, and Ultralytics publishes the YOLOE
checkpoints under AGPL-3.0 too. According to the
[Ultralytics YOLOE documentation](https://docs.ultralytics.com/models/yoloe/), the YOLOE models
are trained on Objects365v1, GQA and Flickr30k, and a prompt-free checkpoint is made from a
trained text-prompt model; its 4,585 names are the tag list of Recognize Anything Plus (RAM++).
The page gives no licence for that training data. Two of those datasets restrict their images:
the [Flickr30k Entities project](https://github.com/BryanPlummer/flickr30k_entities) provides the
images only "for non-commercial research and/or educational purposes", and the
[Objects365 download page](https://www.objects365.org/download.html) says the dataset is
"available for the academic purpose only" (its annotations are CC BY 4.0; its images are not the
consortium's and stay under Flickr's terms). Whether such terms reach weights trained on the data
is not settled; check them before any commercial use. More in
[Pretrained weights](../../README.md#pretrained-weights).
