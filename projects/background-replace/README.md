<sub>[visionforge](../../README.md) › People and places</sub>

# Background replace

Separate the main subject - one or two people, and whatever they hold - from the room, then blur
the background or replace it with a picture or a colour, like a video-call background. You also
get the alpha matte as a video and a cut-out PNG, with the edge quality and the flicker
measured.

<p align="center"><img src="../../assets/background-replace/demo.gif" alt="Background replace demo"></p>

| On the sample | Checked against | Time, CPU / GPU | Model |
|---|---|---|---|
| Subject kept in 360/360 frames, phone and folder too | 900 keyed green-screen frames: boundary IoU 0.60, flicker 0.34 px; 24 frames by eye: 19 clean | 120 s / 44 s | `yolo26m-seg.pt` 54.8 MB + `yolo26n-pose.pt` 7.9 MB |

**Pipeline:** instance segmentation with full-resolution masks (YOLO26-seg: people and 44
carriable COCO classes) → the one or two largest people are the subject → objects that touch
them and have a hand on them (wrists and elbows from YOLO26-pose) join the subject → the hard
mask is smoothed over time where the picture is still → eroded 1 px and feathered → composited
over a blurred, picture or colour background.

**Contents:** [Quickstart](#quickstart) · [Interactive app](#interactive-app) · [Configuration](#configuration) · [How it works](#how-it-works) · [Measured](#measured-on-the-sample-video) · [Edge quality and flicker](#edge-quality-and-flicker-against-ground-truth) · [Limitations](#limitations) · [Sample video](#sample-video) · [Licence notes](#licence-notes)

## Quickstart

From the repository root, after `pip install -e .` (see the [main README](../../README.md)):

```bash
python projects/background-replace/run.py
```

This processes the bundled 12-second sample (a woman at a desk with a laptop picks up her phone,
puts it down and holds up a folder). On the first run it downloads the segmentation weights
(54.8 MB) and the pose weights (7.9 MB). **On a CPU this takes about 2 minutes** (see
[Measured](#measured-on-the-sample-video)); `--model yolo26n-seg.pt` is twice as fast and
cuts off hands and arms more often. Results go to `outputs/background-replace/`:

| File | Content |
|---|---|
| `sample_annotated.mp4` | the subject over the new background, with a small panel (top left) and the alpha matte in the bottom-right corner (`output.show_panel` / `output.show_matte_inset` turn them off) |
| `sample_matte.mp4` | the alpha matte alone as a grey video (white = subject), for an editor's track matte |
| `sample_cutout.png` | the frame at 4.5 s with transparency (`output.cutout_time`) |
| `sample_summary.json` | settings, frames with a subject, frames with two subjects, frames per held object class, mean matte share, mean and 95th-percentile flicker |
| `sample_summary.csv` | one row per second: `second,frames,subjects,held_frames,held_objects,matte_pct,flicker_px` |
| `sample_frames.csv` | one row per frame: `time_s,frame,people,subjects,held_objects,matte_pct,flicker_px,matte_held` |

The panel reads: **subjects** - people kept as the subject; **held** - objects added to them in
this frame; **matte** - share of the frame that is subject; **flicker** - how much the matte
moved where the picture did not, in pixels of edge movement (see [How it works](#how-it-works)).

Expected result on the sample (GPU; CPU agrees, see below):

```
second  frames  subjects  held_frames            held_objects  matte_pct  flicker_px
------  ------  --------  -----------  ----------------------  ---------  ----------
0           30         1           29                  laptop      14.82       1.259
1           30         1           30                  laptop      14.89       0.098
2           30         1           30                  laptop      15.59       0.225
3           30         1           30                  laptop      16.11       0.265
4           30         1           30       cell phone laptop      14.78       0.178
5           30         1           30       cell phone laptop      14.87       0.215
6           30         1           30  book cell phone laptop      14.81       0.481
7           30         1           30                  laptop      14.79        0.27
8           30         1           30                  laptop      14.95       0.156
9           30         1           30                  laptop      14.75       0.746
10          30         1           30                  laptop      15.95       0.633
11          30         1           30             book laptop      16.81       0.192

subject in 360/360 frames, matte 15.3% of the frame, flicker 0.391 px; held objects (frames): book 15, cell phone 41, laptop 423
```

She is the subject in every frame; nobody else is in the picture. `held_objects` lists what was
added to her in that second, and the counts are object-frames: the laptop she types on is held
in 359 of 360 frames (from the second frame: a hand must be on it twice in a row), and the
folder she holds up is also called a "laptop" by the model (from 9.6 s, without a break from
10.0 s), in 14 frames a "book" as well, hence 423 laptop frames. The phone is attached in 41
frames between 4.3 and 6.8 s, while she holds it; in the frames between, the model either finds
no phone or segments it as part of her hand. The book in second 6 is a notebook under the
phone, attached for one frame. Flicker is highest in second 0 (the laptop joins the matte at frame 2, which counts as a jump)
and in seconds 9-10 (her hand reaching behind the laptop for the folder).

Other backgrounds:

```bash
python projects/background-replace/run.py --background blur              # the real room, blurred
python projects/background-replace/run.py --background image --image beach.jpg
python projects/background-replace/run.py --background colour --colour "#00b140"
python projects/background-replace/run.py --background matte             # the matte only
python projects/background-replace/run.py --source 0 --show              # webcam, q to stop
```

## Interactive app

```bash
python projects/background-replace/app.py
```

This opens a Gradio app at http://127.0.0.1:7860. Set `GRADIO_SERVER_PORT` to use another port.
Upload a video or click the sample, choose the background (picture, blur, colour or matte), how
many people to keep, whether held objects are kept, the temporal smoothing and the model, then
get the new video, the cut-out PNG, the per-second table and the files (matte video included).
The default model is slow on a CPU; `yolo26n-seg` in the model menu gives a quick preview.

## Configuration

Everything lives in [`config.yaml`](config.yaml); the main keys:

| Key | Default | Meaning |
|---|---|---|
| `source` | `../../assets/background-replace/sample.mp4` | input video (relative to the config file); a webcam index or stream URL also works |
| `output_dir` | `../../outputs/background-replace` | where results are written |
| `model.backend` | `yolo-seg-retina` | the core YOLO-seg backend with full-resolution masks ([`backend.py`](backend.py)) |
| `model.weights` | `yolo26m-seg.pt` | `yolo26n-seg.pt` / `yolo26s-seg.pt` are faster and less accurate (measured below) |
| `model.confidence` | `0.15` | detection threshold for objects; people need `subject.min_confidence` |
| `model.imgsz` | `640` | inference size; 960 measured no better and is slower |
| `subject.max_subjects` | `2` | at most this many people are the subject, largest first |
| `subject.min_relative_area` | `0.25` | a second person must be at least a quarter of the largest one's area: the audience behind a speaker is not the subject |
| `subject.min_area` | `0.01` | nobody covering less than 1 % of the frame is the subject |
| `subject.incumbent_bonus` | `1.5` | last frame's subject ranks as if 1.5x larger, so the choice does not flip between two similar people |
| `subject.border_px` | `6` | a mask that stops this close to the frame edge is carried out to it |
| `held.enabled` | `true` | add held objects to the subject (runs the pose model, only when an object touches the subject) |
| `held.classes` | 44 COCO classes | what can be held: bags, phone, cup, bottle, laptop, book, sports gear ... ([`logic.py`](logic.py) `HELD_CLASSES`) |
| `held.confirm_frames` | `2` | a hand must be on the object in 2 frames in a row |
| `held.keep_frames` | `15` | an attached object stays attached 0.5 s after a hand was last on it, while it touches the subject |
| `held.hand_extent`, `held.hand_reach` | `0.4`, `0.08` | where the hand is: up to 0.4 arm-lengths beyond the wrist, give or take 0.08 |
| `held.close_px` | `4` | fills the thin gap between a held object's mask and the hand's |
| `matte.temporal` | `0.6` | weight of the previous frame on still pixels (0 = off) |
| `matte.static_threshold` | `6` | a pixel is still when its brightness changed by less than 6 of 255 |
| `matte.edge_band_px` | `4` | smoothing only within 4 px of the outline (0 = every still pixel) |
| `matte.erode_px`, `matte.feather_sigma` | `1`, `1.2` | the edge step: erode 1 px, Gaussian feather of sigma 1.2 px |
| `matte.hold_frames` | `5` | if the subject is missed, keep the last matte this many frames |
| `background.mode` | `image` | `image`, `blur`, `colour` or `matte` |
| `background.image` | `null` | a picture (scaled to cover the frame); `null` = the built-in studio backdrop |
| `background.colour`, `background.blur_sigma` | `#1f6f5c`, `18` | for `colour` and `blur` |
| `output.*` | | panel, matte inset, matte video, cut-out time |

Command-line flags override the file:

```bash
python projects/background-replace/run.py \
    --source my_video.mp4 \
    --background blur \
    --subjects 1 \
    --no-held \
    --model yolo26s-seg.pt \
    --device cpu \
    --set matte.temporal=0.4        # any other config key
```

Run `python projects/background-replace/run.py --help` for the full list.

## How it works

| Step | Code | Notes |
|---|---|---|
| Segment | [`backend.py`](backend.py) | Ultralytics YOLO26-seg pretrained on COCO, `person` plus the held classes, with `retina_masks=True`: the shared `yolo-seg` backend scales 160-px mask prototypes up after thresholding, which leaves 2-px steps along every edge; this asks Ultralytics to upsample them to the frame first. |
| Subject | [`logic.py`](logic.py) `select_subjects` | People above 0.3 confidence, ranked by mask area; a person mostly inside last frame's subject ranks 1.5x larger. The first is the subject; a second one only if at least a quarter of the largest. The full-resolution masks stop 3-4 px short of the bottom of a 720p frame (the edge the letterbox padding went on), so a mask within 6 px of the frame edge is carried out to it (`extend_to_border`); without this a person cut off by the frame stands on a thin line of the old room. |
| Held objects | `HeldObjects`, `hands_from_keypoints`, `contact_fraction`, `close_gaps` | See below. |
| Matte | `MatteFilter`, `refine_edges` | Temporal step, then edge step (below). |
| Composite | `masked_blur`, `cover_fit`, `composite`, `studio_backdrop` | `alpha x frame + (1 - alpha) x background`. The blur mode blurs only the background (`blur(frame x (1 - alpha)) / blur(1 - alpha)`, at quarter resolution), so the person's colours do not bleed into a halo around them. |
| Measure | `flicker_px`, `per_second`, `per_frame_rows` | Flicker per frame, the tables. |
| Wire | [`pipeline.py`](pipeline.py) | the models, panel, matte inset, matte video, cut-out, JSON/CSV. |

**The opposite error tolerance to [privacy-blur](../privacy-blur).** There, covering too much
is the safe mistake, so masks are dilated and every detection is covered. Here, every extra
pixel shows a piece of the room around the person and every missing pixel cuts a piece off
them, so the mask is used as tight as the model gives it (eroded by 1 px, never dilated), and
only the main subject is kept: the model also segments people in the background, posters and
passers-by.

**Held objects.** A COCO model segments a phone or a bag as an object of its own and cuts it out
of the hand that holds it; every model size does. So the carriable classes are segmented too,
and an object joins the subject when three things hold:

1. its outline touches the subject's mask (at least 5 % of it within 3 px);
2. a hand is on it. The pose model gives wrists and elbows, not hands, so the hand is the line
   from the wrist 0.4 arm-lengths further along the forearm, and the object must come within
   0.08 arm-lengths of that line (the arm length is the longest of forearm, upper arm and
   shoulder width in the picture, so a forearm pointing at the camera does not shrink it);
3. the hand was on it in two frames in a row. Once attached, it stays while it touches the
   subject and a hand was on it within the last 0.5 s.

Touching alone is not enough: on the sample a shelf of binders behind the woman's shoulder
touches her mask in most frames. Hand on it in one frame is not enough either: the pose model
sometimes puts a wrist hidden behind the laptop next to the binders for a single frame. The
pose model only runs in frames where an object touches the subject. Then gaps up to about 8 px
between the object's mask and the hand's are closed (two masks rarely meet exactly). The model
calls things by the nearest COCO name: the folder on the sample is a "laptop" (sometimes also a
"book"), the kettlebell of [exercise-counter](../exercise-counter)'s sample a "frisbee" - which
is why `laptop`, `frisbee` and `sports ball` are in the list.

**Temporal step.** A segmentation model sees each frame on its own, so the edge of a person
sitting still jumps back and forth by a pixel or two from frame to frame. A running average of
the mask would calm it but drag a moving hand behind. Here the average (60 % previous frame,
40 % new mask) is applied **only to pixels whose brightness changed by less than 6 of 255**
since the previous frame (absolute difference, 5x5 box average); everywhere else the new mask
is taken as it is, and so is everything more than 4 px from the new mask's outline (a phone put
down on the desk leaves the matte at once instead of fading out). Moving parts follow the model
at once; still edges stop flickering.

**Edge step.** Model masks leave a 1-2 px fringe of the old background around the person. The
matte is eroded by 1 px and feathered with a Gaussian of sigma 1.2 px. A guided filter was
tried first and made a 5-10 px halo; this simple step measured better (below).

**Flicker, as measured on any video.** For each frame: the sum of `|alpha - previous alpha|`
over the pixels that did not change in the picture, divided by the length of the subject's
outline. An outline that jumps 1 px back and forth along its whole length scores 1.0 px; a
still matte over a still scene scores 0. Real movement is excluded because it changes the
picture too. The first frame has no value.

All decisions are in the model-free [`logic.py`](logic.py), unit-tested with synthetic masks and
keypoints in [`tests/test_background_replace.py`](../../tests/test_background_replace.py); the
test file also runs the whole pipeline end to end with fake segmentation and pose models.

## Measured on the sample video

360 frames, 1280×720, 29.97 fps, `yolo26m-seg.pt` with `yolo26n-pose.pt`, the default command
end to end (decode + segmentation + pose + matte + compositing + panel + two H.264 encodes):

| Hardware | Time | Speed |
|---|---|---|
| CPU - Intel Core i5-14600K | 120 s | 3.0 fps |
| GPU - NVIDIA RTX 5070 Ti | 44 s | 8.1 fps |

Both were measured while other programs were using the machine; the lead re-times every demo
later. On the GPU most of the time goes outside the models (full-resolution masks, compositing
and the two video encodes), which is why it is only 2.7 times faster than the CPU. The CPU and
GPU runs agree: the same per-second table, the same held-object frames, matte share within 0.01
percentage points and flicker within 0.03 px in every frame.

### Model size

The bar was keeping all of her: the hand reaching across the desk, and the phone while she
holds it. The default command with only the model changed:

| Model | Weights | CPU time | Reaching hand lost (12 frames checked) | Phone attached | Flicker | Boundary IoU, green screen |
|---|---|---|---|---|---|---|
| `yolo26n-seg` | 6.7 MB | 55 s | 5 | never | 2.03 px | 0.40 |
| `yolo26s-seg` | 23.5 MB | 74 s | 3 | 20 frames | 0.77 px | 0.45 |
| **`yolo26m-seg`** | **54.8 MB** | **120 s** | **0** | **41 frames** | **0.39 px** | **0.60** |

The twelve frames are every 30th from frame 15, compared side by side as mattes; nano and small
cut her arm off at the wrist or the elbow when she reaches for the phone or the papers (frames
75, 195 and 255 for both, 105 and 225 for nano). Only the medium model meets the bar, so it is
the default although it is the slowest; the large models were not tried. The flicker of the
smaller models is high because whole pieces of the arm come and go.

### Accuracy, by eye

24 frames of the default output, every 15th from frame 7, were compared with the input at full
size. 19 are clean. In five something is visibly wrong:

- frame 112 (3.7 s): the phone she is picking up is not part of her yet (it joins at 4.3 s);
- frame 127 (4.2 s): the phone, held flat and seen edge on, is mostly missing from her hand;
- frames 232 and 277 (7.7 s, 9.2 s): fingertips reaching behind the laptop are cut off;
- frame 307 (10.2 s): a piece of the dark chair back stays next to the folder.

The binders on the shelf behind her shoulder are never kept. **The held-object thresholds
(`held.hand_reach`, `held.confirm_frames`) and `matte.edge_band_px` were set on this clip**: the
reach is the smallest that keeps the phone, two frames in a row is what keeps the binders out,
and the band of 4 px is what stops a put-down notebook fading out over five frames (with no band
the sample's mean flicker is 0.355 px instead of 0.391, but the ghost shows). The edge and
temporal steps came from the scouting work and were measured on the green-screen clips below,
not tuned on the sample.

## Edge quality and flicker against ground truth

The sample has no true matte, so the edges were measured on video that has one: three
green-screen clips of people (credited under [Sample video](#sample-video)), keyed and put on
two people-free backgrounds, 150 frames each, 900 frames in all. Keying gives the exact alpha
of the composite; the pipeline only ever sees the composite. The chroma key is used only to make
this ground truth, never for the demo's output.

- **Key:** greenness `G - max(R, B)`; alpha 1 below 20, 0 above 60, linear between; specks and
  holes under 400 px removed; green spill on the person pulled back to `max(R, B)`. One keyed
  frame per clip was checked by eye on a magenta background (`--save-key`).
- **Backgrounds:** the middle frames of the [wildlife-monitor](../wildlife-monitor) and
  [text-reading](../text-reading) samples (no people in either).
- **Metrics,** per frame, then averaged: mask IoU; **boundary IoU** (Cheng et al. 2021: the IoU
  of the 5-px inner bands along both outlines, which ignores the easy interior); **band error**,
  the mean absolute alpha error within 10 px of the true outline; **outline distance**, the mean
  distance in px between the two outlines, both ways; **flicker** as defined
  [above](#how-it-works). The keyed truth itself flickers 0.034 px.

All 900 frames, `imgsz` 640:

| Model | Steps | IoU | Boundary IoU | Band error | Outline distance | Flicker |
|---|---|---|---|---|---|---|
| `yolo26n-seg` | none | 0.956 | 0.298 | 0.132 | 14.4 px | 0.89 px |
| `yolo26n-seg` | edge + temporal | 0.959 | 0.404 | 0.110 | 13.9 px | 0.65 px |
| `yolo26s-seg` | none | 0.969 | 0.332 | 0.118 | 12.9 px | 0.64 px |
| `yolo26s-seg` | edge + temporal | 0.974 | 0.450 | 0.096 | 12.4 px | 0.45 px |
| `yolo26m-seg` | none | 0.977 | 0.516 | 0.073 | 8.9 px | 0.44 px |
| `yolo26m-seg` | edge only | 0.978 | 0.597 | 0.071 | 8.7 px | 0.42 px |
| `yolo26m-seg` | temporal only | 0.977 | 0.524 | 0.074 | 9.0 px | 0.31 px |
| **`yolo26m-seg`** | **edge + temporal (default)** | **0.978** | **0.602** | **0.070** | **8.7 px** | **0.34 px** |
| `yolo26m-seg` | default without held objects | 0.971 | 0.569 | 0.074 | 10.7 px | 0.28 px |

"none" is the model's mask as it is (with held objects); the edge step is the 1-px erosion and
1.2-px feather, the temporal step the motion-gated average.

- **The model size matters most.** Going from nano to medium raises boundary IoU from 0.40 to
  0.60 and halves the flicker. The smaller models' outlines cut across hair and fingers more
  loosely; the edge step narrows the fringe this leaves but cannot move the outline.
- **The edge step** adds 0.08-0.11 boundary IoU for every model; on the dancer, whose edges are
  mostly sharp, the medium model's band error is higher with it than without (0.063 against
  0.052): the erosion takes a pixel of real hair off.
- **The temporal step** cuts flicker by about 30 % for every model and changes no accuracy
  figure by more than 0.02.
- **Held objects** add the phone to the man's hand: outline distance 7.4 → 3.0 px on that clip.
  They also add flicker (0.28 → 0.34 px), because an object joining or leaving the subject is a
  jump of the matte.
- **What the outline distance shows:** it is 1.1 px on the dancer but 22 px on the reporter,
  whose microphone (no COCO class) is missing in every frame, and whose other hand comes into
  the frame from below, not joined to her body, and is often missed.
- `imgsz 960` with the medium model was no better (boundary IoU 0.559, outline distance 14.4
  px, flicker 0.43 px) and slower, so the default stays at 640.

<details><summary>Per clip, default steps</summary>

| Clip | Model | IoU | Boundary IoU | Band error | Outline distance | Flicker | Truth flicker |
|---|---|---|---|---|---|---|---|
| 28306 dancer | n | 0.962 | 0.428 | 0.119 | 4.8 px | 0.61 px | 0.040 px |
| 28306 dancer | s | 0.975 | 0.517 | 0.092 | 3.2 px | 0.49 px | 0.040 px |
| 28306 dancer | m | 0.987 | 0.702 | 0.063 | 1.1 px | 0.14 px | 0.040 px |
| 28293 reporter | n | 0.929 | 0.327 | 0.110 | 31.4 px | 0.94 px | 0.049 px |
| 28293 reporter | s | 0.978 | 0.473 | 0.094 | 13.5 px | 0.44 px | 0.049 px |
| 28293 reporter | m | 0.957 | 0.503 | 0.080 | 21.9 px | 0.68 px | 0.049 px |
| 28286 man on the phone | n | 0.987 | 0.457 | 0.102 | 5.4 px | 0.40 px | 0.012 px |
| 28286 man on the phone | s | 0.968 | 0.360 | 0.103 | 20.5 px | 0.41 px | 0.012 px |
| 28286 man on the phone | m | 0.991 | 0.602 | 0.069 | 3.0 px | 0.20 px | 0.012 px |

Each row averages the clip on both backgrounds (300 frames). The small model does better than
the medium one on the reporter and much worse on the man on the phone: the averages above hide
that the models fail on different frames.

</details>

To reproduce (about 20 minutes on the GPU, longer on a CPU), download the three 720p files
into a folder outside the repository and run, from the repository root:

```bash
curl -L -o gs/28306-720.mp4 https://assets.mixkit.co/videos/28306/28306-720.mp4
curl -L -o gs/28293-720.mp4 https://assets.mixkit.co/videos/28293/28293-720.mp4
curl -L -o gs/28286-720.mp4 https://assets.mixkit.co/videos/28286/28286-720.mp4
python projects/background-replace/evaluate.py \
    --clip gs/28306-720.mp4:20:60 --clip gs/28293-720.mp4:20:60 --clip gs/28286-720.mp4:20:60 \
    --save-key                                  # add --models yolo26m-seg.pt --imgsz 960 for the last line
```

It prints the table above and writes `eval_summary.json`, `eval_frames.csv` (every frame,
model and variant), `eval_edges.png` (one zoomed frame per model) and the key checks to
`outputs/background-replace-eval/`. The thresholds `20:60` were chosen by looking at the key
checks; nothing in the pipeline was tuned on these clips.

## Limitations

- **The model sees outlines, not hair.** The matte is a segmentation mask with a 1.2-px
  feather, not a true alpha matte: loose hair, fingers, thin straps and motion blur get a hard,
  slightly rounded edge, and gaps between an arm and the body are filled or opened a few frames
  late. Measured against ground truth [above](#edge-quality-and-flicker-against-ground-truth).
- **Hands are the weakest part.** A hand reaching out quickly is sometimes cut off at the wrist
  for a frame or two with `yolo26m-seg`, and often with the smaller models (see
  [Measured](#measured-on-the-sample-video)).
- **Held objects are COCO objects only.** Something the model has no class for (a microphone,
  a tablet seen edge on, a tool) stays cut out of the hand: the reporter's microphone in the
  measurement above is missing from every frame. An object found under the wrong name
  still works if that name is in `held.classes`.
- **Anything the hands are on counts as held.** On the sample the laptop she types on is part
  of the subject in almost every frame, which is what a video-call background should do, but a
  desk, chair or bicycle is not in the list and would not be kept. The phone lying on the desk
  joins the subject while her hand is on it.
- **The held-object thresholds were tuned on the sample**: the hand reach (0.08 arm lengths) is
  the smallest that keeps the phone in her hand, and two frames in a row is what stops the
  binders on the shelf behind her joining for a frame. Other camera angles may need
  `held.hand_reach` or `held.confirm_frames` changed.
- **A still camera is assumed for the temporal step.** With a moving camera every pixel changes,
  so the smoothing simply switches itself off (no harm, no benefit). A person who stays perfectly
  still while the model's mask changes will see that change spread over a few frames.
- **The largest people are the subject.** In a group shot where everybody is similar in size,
  only two are kept (`subject.max_subjects`); the third is replaced with the background.
- **Not real time.** 3 fps on a CPU and 8 fps on the GPU with the default model, 6.5 fps on a
  CPU with `yolo26n-seg` (see [Measured](#measured-on-the-sample-video)): fine for recorded
  video, too slow for a live call.

## Sample video

["Young female employee having a video call with a client"](https://mixkit.co/free-stock-video/young-female-employee-having-a-video-call-with-a-client-4844/)
(Mixkit 4844) by `stockyana` (the Mixkit profile; no other name is shown), on
[Mixkit](https://mixkit.co/), free for commercial or personal use under the Mixkit Stock Video
Free License, as the page states; no date is shown. Changes: the whole 12.0-second 1280×720,
29.97 fps download, re-encoded to H.264 with `python -m core.media clip` (no audio, no
metadata). The demo GIF, the cut-out and the annotated outputs are derived from it.

The edge measurement used three green-screen clips by `arvizum` on Mixkit, under the same
Mixkit Stock Video Free License (no dates shown). They are **not** in the repository; the
steps above download them:

| Clip | Page | Used |
|---|---|---|
| 28306 | ["Girl dancing with her earphones on a green background"](https://mixkit.co/free-stock-video/girl-dancing-with-her-earphones-on-a-green-background-28306/) | the first 150 frames (6.3 s at 24 fps) of the 720p file, keyed |
| 28293 | ["Female reporter reporting with microphone in hand on a chroma green background"](https://mixkit.co/free-stock-video/female-reporter-reporting-with-microphone-in-hand-on-a-chroma-28293/) | the first 5 s, every second frame (59.94 fps file), keyed |
| 28286 | ["Man on a green screen on a phone call"](https://mixkit.co/free-stock-video/man-on-a-green-screen-on-a-phone-call-28286/) | the first 5 s, every second frame (59.94 fps file), keyed |

## Licence notes

The code in this folder is AGPL-3.0, like the rest of the repository. The default models,
`yolo26m-seg.pt` and `yolo26n-pose.pt`, are downloaded from Ultralytics on first run and are not
part of the repository; Ultralytics publishes its pretrained models under AGPL-3.0 (or its
Enterprise licence). According to the [Ultralytics segmentation docs](https://docs.ultralytics.com/tasks/segment/)
and [pose docs](https://docs.ultralytics.com/tasks/pose/), the YOLO26 segmentation and pose models
are pretrained on the [COCO](https://cocodataset.org/) dataset. COCO's
[terms of use](https://cocodataset.org/#termsofuse) license the annotations under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) and state that the COCO Consortium does
not own the copyright of the images, whose use must abide by the Flickr Terms of Use. Whether such
terms reach weights trained on the data is not settled; check them for your use. The Mixkit
Stock Video Free License allows the sample to be used and modified for free, but not to be
redistributed unaltered as stock footage; it is included here only re-encoded, as the demo's
input. The green-screen clips of the measurement are not in the repository. See also
[Pretrained weights](../../README.md#pretrained-weights) in the main README.
