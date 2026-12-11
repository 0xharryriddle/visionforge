<sub>[visionforge](../../README.md) › Safety, sport and camera operations</sub>

# PPE compliance

For every tracked worker: is a **hard hat** worn, is a **high-visibility vest** worn - debounced
per person, with the compliance share over time and a log of every violation with a snapshot.

<p align="center"><img src="../../assets/ppe-compliance/demo.gif" alt="PPE compliance demo"></p>

> [!NOTE]
> **A demo, not a safety system.** It judges what one camera sees, it recognises a vest by its
> colour only, and it was checked on one 35-second sample (see [Limitations](#limitations)).

| On the sample | Checked against | Time, CPU / GPU | Model |
|---|---|---|---|
| 6 people, 4 violations, all right | each person labelled by eye, every 0.5 s | 85 s / 39 s | `yolo26n-seg.pt` + `yoloe-26n-seg-pf.pt`, 23 MB |

**Pipeline:** instance segmentation of people (YOLO-seg) → multi-object tracking (ByteTrack),
reset at every scene cut → 2.5 times a second per person: prompt-free YOLOE on the person's
crop names what is on the head (safety helmet, helmet, cap, hair ...), and the share of
fluorescent yellow/lime or orange pixels in the person's mask on the torso decides the vest →
per-person vote over 1.5 s → compliance share over time, violation log with a snapshot each.

**Contents:** [Quickstart](#quickstart) · [Interactive app](#interactive-app) · [Configuration](#configuration) · [How it works](#how-it-works) · [Measured](#measured-on-the-sample-video) · [Limitations](#limitations) · [Sample video](#sample-video) · [Licence notes](#licence-notes)

## Quickstart

From the repository root, after `pip install -e .` (see the [main README](../../README.md)):

```bash
python projects/ppe-compliance/run.py
```

This processes the bundled 35-second sample - two construction-site shots joined, with a cut at
20.0 s - downloading the two models (6.7 MB and 16 MB) on first run, and writes to
`outputs/ppe-compliance/`:

| File | Content |
|---|---|
| `sample_annotated.mp4` | every person masked green (compliant), red (in violation), amber (not decided yet) or grey (too small to judge), with a tag such as `#5 hat ok vest NO`, and a panel: people in view, compliant, in violation, compliance now and so far, violations logged |
| `sample_summary.json` | models, every rule and threshold, scene cuts, per-shot compliance, every violation and every person |
| `sample_summary.csv` | one row per person: shot, first and last seen, `hard_hat` and `vest` verdict, compliant share of their time, violations |
| `sample_violations.csv` | one row per violation: person, shot, `start_s`, `end_s`, `duration_s`, what was missing, when it was confirmed, how it ended (`complied`, `left view`, `scene cut`, `video end`), the snapshot file |
| `sample_violations.png` | contact sheet of the violation snapshots |
| `sample_snapshots/` | one JPEG per violation: the person's crop, everything outside their mask dimmed |
| `sample_timeline.csv` | per second: people in view, compliant, in violation, pending, too small, `compliance_pct` |
| `sample_readings.csv` | every single measurement before the debounce: head item and its confidence, hi-vis share, the readings and the states after them |

Expected result (the same on CPU and GPU):

```
person  shot  from_s   to_s  hard_hat  vest  compliant_pct  violations
------  ----  ------  -----  --------  ----  -------------  ----------
1          1    0.04  19.96       yes    no              0           1
2          1    0.04  19.96        no    no              0           1
3          1    0.04   17.2        no    no              0           1
4          2   20.04  34.96       yes   yes            100           0
5          2   20.04  34.96       yes    no              0           1
6          2   20.04  34.96       yes   yes            100           0

scene cuts at [20.0] s; compliance 29.1 % of decided person-time; 4 violations:
  #1   person 1   shot 1    0.04- 19.96 s  no vest                (scene cut)
  #2   person 2   shot 1    0.04- 19.96 s  no hard hat, no vest   (scene cut)
  #3   person 3   shot 1    0.04- 17.20 s  no hard hat, no vest   (left view)
  #4   person 5   shot 2   20.04- 34.96 s  no vest                (video end)
```

Shot 1 (indoors): a worker in a hard hat without a vest, a worker in a cap and overalls, and a
visitor in a suit who walks out at 17.2 s - all three in violation for as long as they are seen.
Shot 2 (outdoors): two workers in hard hats and vests (compliant throughout) and one in a hard
hat and a dark work jacket with orange piping, which is not a vest. Compliance is 0 % in shot 1
and 67 % in shot 2 (29.1 % of all decided person-time). Far-away people in the background of
shot 2 are shorter than 20 % of the frame and are not judged.

![Violation snapshots](../../assets/ppe-compliance/violations.png)

Other choices:

```bash
python projects/ppe-compliance/run.py --require hard_hat                # hard hats only
python projects/ppe-compliance/run.py --ppe-model yoloe-26s-seg-pf.pt   # the larger head model
python projects/ppe-compliance/run.py --source site.mp4 --no-scene-cuts # one fixed camera
python projects/ppe-compliance/run.py --source 0 --show                 # a webcam, live
```

## Interactive app

```bash
python projects/ppe-compliance/app.py
```

Opens a Gradio app (http://127.0.0.1:7860; set `GRADIO_SERVER_PORT` for another port) with the
sample loaded. Choose what every worker must wear, the head model (nano or small), the hi-vis
share that counts as a vest and whether to reset tracking at scene cuts; you get the annotated
video, a one-line result, the people and violation tables, the snapshot sheet, a chart of the
compliance share over time and all files.

## Configuration

Everything lives in [`config.yaml`](config.yaml); every key can be overridden with
`--set KEY=VALUE`.

| Key | Default | Meaning |
|---|---|---|
| `require` | `[hard_hat, vest]` | what every worker must wear (`--require`) |
| `model.*` | `yolo26n-seg.pt`, `person`, confidence 0.3 | the person model (`--model`, `--conf`) |
| `ppe_model.weights` | `yoloe-26n-seg-pf.pt` | the head model (`--ppe-model`); `yoloe-26s-seg-pf.pt` is the larger option |
| `ppe_model.classes` | 5 head and 8 body names | the names YOLOE chooses among on each crop |
| `ppe_model.confidence`, `imgsz` | `0.05`, `640` | low on purpose: the most confident head item decides |
| `min_person_height` | `0.2` | people shorter than this share of the frame height are "too small" |
| `hat.hat_names` | `safety helmet`, `helmet` | a head item with one of these names is a hard hat |
| `hat.head_names` | the hat names, `baseball hat`, `cap`, `hair` | items that can answer the head question |
| `hat.head_band` | `[-0.1, 0.3]` | the item's centre must lie between 10 % above the box top and 30 % down it |
| `hat.min_coverage` | `0.1` | the person's own mask must cover at least this share of the item's box, and no other person's mask more |
| `hat.min_confidence` | `0.1` | a weaker hat name reads as "no hat" |
| `vest.yellow_*`, `vest.orange_*` | hue 24-45, S ≥ 60, V ≥ 140; hue 172-18, S ≥ 120, V ≥ 120 | hi-vis colours in OpenCV HSV (hue 0-180) |
| `vest.torso_band` | `[0.15, 0.55]` | rows of the person box measured |
| `vest.min_share` | `0.05` | share of the mask pixels there that must be hi-vis (`--vest-share`) |
| `debounce.check_every_s` | `0.4` | time between two measurements of one person |
| `debounce.window_s`, `min_votes`, `agree` | `1.5`, `3`, `0.6` | a state is set or changed when 60 % of at least 3 known readings in the last 1.5 s agree |
| `debounce.lost_s` | `2.0` | unseen this long: the person left, an open violation is closed |
| `scene_cut.enabled`, `threshold` | `true`, `0.3` | reset tracking when the colour histogram jumps (`--no-scene-cuts`) |
| `timeline_bin_s` | `1.0` | bin of the compliance timeline |
| `panel` | `bottom-right` | corner of the panel |

## How it works

All decisions are in [`logic.py`](logic.py), tested without a model in
[`tests/test_ppe_compliance.py`](../../tests/test_ppe_compliance.py).

1. **People.** `yolo26n-seg.pt` segments people; ByteTrack follows them. A person whose box is
   shorter than 20 % of the frame height is drawn grey and not judged.
2. **Scene cuts.** The colour histogram of a 96 × 54 copy of each frame is compared with the
   previous one (Bhattacharyya distance). From 0.3 the frame starts a new shot: the tracker is
   reset, open violations end (`scene cut`) and the people of the new shot get new numbers. On
   the sample the cut measures 0.75 and nothing else more than 0.10; on 8 other samples of the
   repository and the harder clip below no frame within a shot measures more than 0.18, and the
   4 cuts of the wildlife-monitor clip measure 0.34-0.74.
3. **Hard hat.** Each person's box, widened by 12 % to each side, 8 % up and 3 % down, is cut out
   and given to prompt-free YOLOE, restricted to 13 names: `safety helmet`, `helmet`,
   `baseball hat`, `cap`, `hair` and 8 body names (`safety vest`, `vest`, `jacket`,
   `business suit`, `shirt`, `coverall`, `overall`, `coat`) so that the torso gets a body name
   rather than a head name. Of what it finds (confidence ≥ 0.05), the **head item** is the most
   confident head name whose centre lies in the top 30 % of the person box (or just above it)
   and whose box is covered at least 10 % by this person's mask and by nobody else's more. A
   head item named `safety helmet` or `helmet` with confidence ≥ 0.1 reads **yes**; a cap, hair
   or weaker helmet reads **no**; no head item at all reads **unknown** (the head may be hidden
   or outside the frame).
4. **Vest.** In the rows 15 %-55 % down the person box, the share of the person's mask pixels that
   are fluorescent yellow-to-lime (hue 48-90°, saturated, bright) or orange-red (hue 344-36°)
   is measured; 5 % or more reads **yes**. The share is 0.15-0.46 for the orange vest of the
   sample, 0.07-0.35 for the lime one (a laptop covers part of it), at most 0.032 for anyone
   without a vest (the orange piping of a work jacket: 0.006-0.017).
5. **Debounce.** Both readings are taken every 0.4 s per person (the first at once). Per person
   and item, a state (yes / no) is set only when 60 % of at least 3 known readings within the
   last 1.5 s agree, so a state needs about a second to appear and a single odd reading never
   changes it; unknown readings keep the state as it is.
6. **Status and violations.** A person is *compliant* when every required item is yes, *in
   violation* when one is no, *not decided yet* otherwise. A violation opens when a required
   item's state becomes no (its start is the first "no" reading of that run, not the moment it
   was confirmed) and closes when no required item is no any more (`complied`), when the person
   has not been seen for 2 s (`left view`), at a scene cut or at the end of the video. Items
   missing at any time during it are listed. The snapshot is the largest crop among the "no"
   readings, with everything outside the person's mask dimmed.
7. **Compliance share** = compliant person-seconds / (compliant + in-violation person-seconds);
   people not yet decided or too small are left out. It is reported over the whole video, per
   shot, per person and per second (`sample_timeline.csv`).

The head model runs only for the people who are due for a reading - about 7 crops per second of
video on the sample rather than 75 - which is what keeps the CPU time near a minute and a half.

## Measured on the sample video

875 frames, 1280×720, 25 fps, `yolo26n-seg.pt` + `yoloe-26n-seg-pf.pt`, the default command end
to end (decode, both models, tracking, drawing, H.264 encode, snapshots):

| Hardware | Time | Speed |
|---|---|---|
| CPU - Intel Core i5-14600K | 85 s | 10.3 fps |
| GPU - NVIDIA RTX 5070 Ti | 39 s | 22.5 fps |

The timings were measured while other programs were using the machine (the fastest of
several runs; the slowest took 119 s on the CPU and 61 s on the GPU), so idle they are likely
lower. The CPU and GPU runs give the same people, verdicts, violations, times and shares.

**Is it right?** The annotated output was looked at in 1-second steps (35 frames), every
person's tag checked against what they wear: nobody changes PPE during the clip, so each of the 6
people has one true answer - shot 1: hard hat without a vest, neither (cap), neither (visitor
in a suit); shot 2: both, hard hat without a vest (work jacket with orange piping), both.
Tracking kept every person on one id from entry to exit (or to the cut), and the cut at 20.0 s
was found to the frame.

- **Per frame** (every 0.5 s, 70 frames, from the states in `sample_readings.csv`): 199
  person-frames; 193 decided, **all 193 right** for both items; 6 not decided yet (the first
  second of each shot, while the vote fills up).
- **Per single reading, before the debounce** (257 readings of the 6 people): hard hat 252
  right, 4 wrong (a helmet called a cap once, a cap called a helmet 3 times), 1 unknown; vest
  257 of 257 right.
- **Per person**: 6 of 6 verdicts right on both items; **4 violations, all real**, none missed,
  none split: the three people of shot 1 from their first second until the cut or until the
  visitor leaves, and the worker in the work jacket for all of shot 2.

**Which thresholds were tuned where.** The approach and every threshold (the prompts, the head
band, the hi-vis colours, 0.05) come from the feasibility check made before this project, on
hand labels of these two shots and of a third clip; the debounce (3 readings in 1.5 s) and the
person-size cut were set here, and the cut threshold from the distances measured on this and 9
other clips. So the sample result is a fitted one, not an independent test - the harder clip
below is the better guide to what to expect elsewhere.

**The larger head model.** With `--ppe-model yoloe-26s-seg-pf.pt` (40 MB) the sample gives the
same result (single readings: hard hat 254 of 257 right, 3 wrong); it took 56 s on the GPU in
a run where nano took 39-61 s on the same busy machine.
Nano is the default because it already gets every person and violation of the sample right;
small is better on the harder clip below.

**A harder clip (not in the repository).** Mixkit 23236, "Three engineers working on a solar
panel field" (32 s, a gimbal shot walking with three people in the sun), run the same way:

- The feasibility check's hand labels, per person-frame every 0.5 s: hard hat right for **87.9 %
  with nano** and **96.7 % with small**; vest right for 82.6 % (backlit vests read too dark).
- This project's output, checked by eye per person: of 6 violations logged, 2 are real (the man
  in a suit without a vest, counted twice because the camera swings round and he gets a new id)
  and **4 are false "no vest"** while a lime or orange vest is backlit or turned away; nano also
  calls the white helmet of the man in a suit "no hard hat" (against the bright sky), which
  small gets right.

## Limitations

- **A vest is a colour.** Anything fluorescent yellow, lime or orange on the torso counts (an
  orange T-shirt, a high-visibility jacket), and a real vest is missed when it is backlit, in
  deep shade, dirty, or turned away from the camera (82.6 % per frame on the harder clip, and 4
  false violations of 6 there). Dark orange or brown at full brightness can pass the orange rule.
- **A hard hat is a name.** The head item is what the open-vocabulary model calls it; a
  helmet-coloured cap, a bicycle helmet or a hood can be called either. Nano misses some white
  helmets against a bright sky (87.9 % per frame on the harder clip, small 96.7 %).
- **People must be large enough**: shorter than 20 % of the frame height they are not judged at
  all - the far-away workers of the sample are not checked. A wide site view needs a camera
  closer to the people or a lower `min_person_height` (and expect worse readings).
- **The first second of every person is "not decided yet"**, by design of the debounce; a person
  seen for less than about a second is never judged.
- **Ids follow the tracker**: a person hidden for longer than the tracker keeps them, or seen
  again after a camera swing, becomes a new person with a new violation.
- **Scene cuts are found by colour**: a hard cut to a place with very similar colours, or a
  slow dissolve, is not detected; a sudden lighting change (a flash) could be taken for a cut.
- Thresholds were fitted to the sample and one other clip (see above); new cameras, uniforms or
  lighting may need `vest.min_share`, the hi-vis colours or `hat.min_confidence`.
- It does not read gloves, glasses, boots or harnesses, and it does not identify anybody.

## Sample video

Two shots of 25 fps, 1280×720 stock footage, both by FrameStock on
[Mixkit](https://mixkit.co/), published under the **Mixkit Restricted License** (the pages say:
free to download "for personal use only, under the Mixkit Restricted License"):

- [“Woman talks to builders and walks away”](https://mixkit.co/free-stock-video/woman-talks-to-builders-and-walks-away-24053/)
  (Mixkit 24053, published 2020-08-28): 8.0-28.0 s, the first 20 s of the sample;
- [“Men on constructions site checking the blueprint”](https://mixkit.co/free-stock-video/men-on-constructions-site-checking-the-blueprint-23511/)
  (Mixkit 23511, published 2020-08-21): 0.0-15.0 s, the last 15 s.

Each part was cut from the 720p download with `python -m core.media clip`, the two were joined
end to end (cut at 20.0 s) and re-encoded once more with `core.media clip` (silent H.264, 4.3 MB,
metadata stripped). The demo GIF, the snapshot sheet and the annotated outputs are derived from
these clips.

## Licence notes

The code in this folder is AGPL-3.0, like the rest of the repository. The two default models
are downloaded from Ultralytics on first run and are not part of the repository; Ultralytics
publishes its pretrained models under AGPL-3.0 (or its Enterprise licence).

- `yolo26n-seg.pt` (people): according to the
  [Ultralytics segmentation docs](https://docs.ultralytics.com/tasks/segment/), the YOLO26
  segmentation models are pretrained on the [COCO](https://cocodataset.org/) dataset. COCO's
  [terms of use](https://cocodataset.org/#termsofuse) license the annotations under
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) and state that the COCO Consortium
  does not own the copyright of the images, whose use must abide by the Flickr Terms of Use.
  Whether such terms reach weights trained on the data is not settled; check them for your use.
- `yoloe-26n-seg-pf.pt` (the head question; also `yoloe-26s-seg-pf.pt`): according to the
  [Ultralytics YOLOE documentation](https://docs.ultralytics.com/models/yoloe/), the YOLOE
  checkpoints are trained on Objects365, GQA and Flickr30k; the page states no licence for that
  data. The [Objects365 download page](https://www.objects365.org/download.html) makes the
  dataset available for academic purposes only (its annotations are CC BY 4.0), and the
  [Flickr30k](https://shannon.cs.illinois.edu/DenotationGraph/) images are provided for
  non-commercial research and education. Check those terms before any commercial use.

The sample clips are under the Mixkit Restricted License (personal, non-commercial use); they
are included here only, cut and joined, as the demo's input, not for redistribution as stock
footage - do not reuse the sample or the outputs made from it commercially. More in
[Pretrained weights](../../README.md#pretrained-weights).
