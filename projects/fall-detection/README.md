<sub>[visionforge](../../README.md) › Safety, sport and camera operations</sub>

# Fall detection

Detect falls from body pose. For every person: the fast transition from upright to the ground
(a **fall**), how long they stay down, whether they sit up or get up again, and an **alarm** when
someone lies on the ground longer than N seconds. Lying down slowly or bowing down to the floor is
reported separately (**got down**), not as a fall.

<p align="center"><img src="../../assets/fall-detection/demo.gif" alt="Fall detection demo"></p>

> [!NOTE]
> **This is a demo, not a medical or safety device.** It was checked on one staged clip, and its
> thresholds were tuned on that same clip (see [How well it works](#how-well-it-works)); do not
> use it to watch over anyone.

| On the sample | Checked against | Time, CPU / GPU | Model |
|---|---|---|---|
| 7 of 9 throws found within 0.3 s; 1 alarm (the pin) | every throw and the pin labelled by eye | 36 s / 19 s | `yolo26n-pose.pt`, 8 MB |

**Pipeline:** pose estimation (YOLO-pose, 17 COCO joints) → multi-object tracking (ByteTrack) →
posture per frame from the torso angle, the box shape and the legs → debounced state machine per
person (upright → low → down → sat up / got up) → events, with broken tracks linked back to the
person who fell.

**Contents:** [Quickstart](#quickstart) · [Interactive app](#interactive-app) · [Configuration](#configuration) · [How it works](#how-it-works) · [Measured](#measured-on-the-sample-video) · [How well it works](#how-well-it-works) · [Limitations](#limitations) · [Sample video](#sample-video) · [Licence notes](#licence-notes)

## Quickstart

From the repository root, after `pip install -e .` (see the [main README](../../README.md)):

```bash
python projects/fall-detection/run.py
```

**What the sample shows.** The bundled clip is from a public aikido demonstration at the Nippon
Budokan. Every fall in it is a **staged throw by trained people**, not an accident. The camera is
**hand-held**: it pans to follow the pairs and zooms now and then, so the box height of a person
means nothing from one second to the next. That is why the "height against the standing height"
signal is **switched off** by default (`detection.use_height: false`); with a fixed camera that
does not zoom you can switch it on and get a third, independent vote for "on the ground".

This processes the bundled 36.5-second sample (nine throws, one held pin). On the first run it
downloads the pose weights (8 MB). Results go to `outputs/fall-detection/`:

| File | Content |
|---|---|
| `sample_annotated.mp4` | the video with skeletons, a box per person coloured by state (green upright, yellow low, orange down, red alarm), labels such as `P3 fall` / `P3 down 4.2 s`, an orange `fall` banner for two seconds after each fall, a red `P3 down 4.2 s (> 3 s)` banner while the alarm is on, and a panel with each person's state, falls, other times on the ground (got down + found down) and alarms |
| `sample_summary.json` | model and every detection setting, the totals (falls, got down, found down, recovered, alarms, track links), every link, the per-person table and every event |
| `sample_summary.csv` | one row per person: `person,tracks,falls,got_down,found_down,recovered,alerts,longest_down_s,state,seen_s,torso_share,first_seen_s` |
| `sample_events.csv` | one row per event: `event,person,kind,start_s,down_s,descent_s,drop,time_down_s,recovered,end_s,status,alert,alert_s,signal,linked,tracks` |
| `sample_signals.csv` | one row per person per frame: `frame,time_s,person,track,torso_deg,aspect,knee_deg,height_ratio,posture,signal,state` |
| `sample_torso.png` | the torso angle of every person over time, with the two thresholds, the time on the ground (orange) and the alarms (red) |

In the events table, `kind` is `fall`, `got_down` or `found_down` (first seen already on the
ground). `start_s` is the last upright moment, `down_s` the first moment on the ground, and
`descent_s` the time between them. `drop` is how far the hips came down, in body heights.
`time_down_s` is the time lying, up to `end_s`. `status` is `recovered` (stood up), `sat_up`
(sitting or kneeling up, not yet standing), `down_at_end` or `lost` (the person was no longer
detected). `alert` says whether the alarm was raised, and `signal` which signal(s) said "lying" on
the confirming frame (`torso`, `aspect`, `height`). `linked` means the person's track broke and was
joined back, and `tracks` lists the tracker ids involved.

Expected result on the sample (CPU): the `events` line the run prints, then the main columns of
`sample_events.csv` (the console table below that line is the per-person one). The GPU finds the
same falls at the same times; it differs only in how the one pin is split into events (see
[CPU and GPU](#cpu-and-gpu)):

```
events    falls 7, got down 0, found down 1, alarms 1, track links 6

event  person  kind        down_s  descent_s  drop  time_down_s  status     alert_s  signal        tracks
1      2       fall          1.27       0.77  0.72         0.43  recovered           torso         1 2
2      1       fall          5.97       0.60  0.36         0.30  recovered           aspect        0 3
3      1       fall          7.61       0.13  0.14         0.67  lost                aspect        0 3
4      2       fall         11.95       0.10  0.10         0.30  recovered           aspect        1 2 5
5      3       fall         13.38       0.20  0.10         0.50  recovered           torso         4
6      5       fall         17.58       0.50  0.20         0.83  recovered           aspect        7 9
7      6       found_down   18.65                          6.87  recovered  21.65    torso+aspect  7
8      9       fall         32.83       0.33  0.54         2.44  recovered           torso         12 13
```

Two levels are reported, and they answer different questions:

- **fall**: a fast upright-to-ground transition. Most throws in the sample are followed by a
  roll back onto the feet within a second; these are falls, but nobody is *down* for long.
- **alarm**: still lying after `alert_seconds` (3 s). On the sample only the pinned person stays
  down long enough (event 7).

## Interactive app

```bash
python projects/fall-detection/app.py
```

This opens a Gradio app at http://127.0.0.1:7860. Set `GRADIO_SERVER_PORT` to use another port.

1. Upload a video or click the sample.
2. Optionally set the alarm time, the longest descent that still counts as a fall, the torso
   angle above which someone is lying, and the person confidence. Tick the height signal only
   for a fixed camera that does not zoom.

The app returns the annotated video, the events table, the torso-angle chart, the per-person
table and all the files.

## Configuration

Everything lives in [`config.yaml`](config.yaml); the main keys:

| Key | Default | Meaning |
|---|---|---|
| `source` | `../../assets/fall-detection/sample.mp4` | input video (relative to the config file); a webcam index or stream URL also works |
| `output_dir` | `../../outputs/fall-detection` | where results are written |
| `model.weights` | `yolo26n-pose.pt` | `yolo26s-pose.pt`, `yolo26m-pose.pt` … trade speed for accuracy |
| `model.confidence` | `0.1` | person detection threshold. Low on purpose: people lying on the floor are detected with much lower confidence than people standing (see [Limitations](#limitations)) |
| `tracker.track_activation_threshold` | `0.2` | so that someone already on the floor can start a track |
| `detection.min_joint_confidence` | `0.4` | joints below this are not used |
| `detection.torso_up_deg` / `torso_down_deg` | `35` / `60` | torso angle from vertical: upright at or below, lying at or above; in between is "low" |
| `detection.aspect_up` / `aspect_down` | `0.75` / `1.2` | box width / height, the fallback when the torso joints are not confident |
| `detection.knee_folded_deg` | `110` | a knee angle below this means kneeling or sitting on the heels: "low", not upright |
| `detection.legs_out_deg` | `55` | hips → ankles further than this from vertical means sitting on the floor: "low" |
| `detection.use_height` | `false` | let the box height against the person's standing height vote (`height_up` 0.75, `height_down` 0.45). Only for a fixed camera |
| `detection.fall_max_seconds` | `1.0` | the longest descent (last upright frame → first frame on the ground) that is a fall |
| `detection.min_drop` | `0.05` | … and the hips must also come down this far, in body heights. A deep bow from kneeling tips the torso just as fast, but the hips stay where they are |
| `detection.confirm_down_seconds` / `confirm_up_seconds` | `0.2` / `0.3` | how long a posture must last before it counts |
| `detection.confirm_sit_seconds` | `1.0` | sitting or kneeling up this long ends the time on the ground |
| `detection.alert_seconds` | `3.0` | the alarm: lying longer than this |
| `detection.link_seconds` / `link_distance` | `1.0` / `1.5` | a new track that starts not upright within 1 s and 1.5 standing heights of a track that ended continues that person |
| `detection.lost_seconds` | `1.0` | someone on the ground who is not seen for this long (and past `link_seconds`) ends as `lost` right away, so the video and a live view stop showing them as down; if they come back they start over |
| `banner_seconds` | `2.0` | how long the `fall` banner stays on the video |
| `annotation.palette` | grey, green, yellow, orange, red | box colours for unknown, upright, low, down, alarm |

Command-line flags override the file:

```bash
python projects/fall-detection/run.py \
    --source my_video.mp4 \
    --alert 10 --fall-max 0.8 \
    --use-height \
    --device cpu \
    --set detection.torso_down_deg=65     # any other config key

python projects/fall-detection/run.py --source 0 --show   # live webcam, q to stop
```

Run `python projects/fall-detection/run.py --help` for the full list.

## How it works

| Step | Code | Notes |
|---|---|---|
| Pose | [`core/models/yolo_pose.py`](../../core/models/yolo_pose.py) | Ultralytics YOLO26-pose pretrained on COCO: a box and 17 keypoints (x, y, confidence) per person. |
| Track | [`core/tracking.py`](../../core/tracking.py) | ByteTrack, with a low activation threshold so that people already on the floor get an id. |
| Features | [`logic.py`](logic.py) `measure` | Torso angle (hip midpoint → shoulder midpoint, 0° upright, 90° lying; needs one confident shoulder and hip), box aspect ratio, knee angle of the straighter leg, hips → ankles direction, height of the hips, and - optionally - box height / standing height (median over the last 3 s upright). |
| Posture | `classify_posture` | The torso leads: upright, in between, or lying. The box aspect can only turn "in between" into "lying" (a body across the image whose joints are placed half-way); it never overrules an upright torso, because a standing person with the arms stretched out has a wide box too. Without torso joints the box decides alone, and the event records `aspect` as the signal. Folded knees or legs out in front turn "upright" into "low". |
| States + events | `FallStateMachine` | Debounced: a posture must last `confirm_*_seconds`. A confirmed stretch of lying opens an event. **Fall** if the descent from the last confirmed upright frame took ≤ `fall_max_seconds` *and* the hips came down by ≥ `min_drop` body heights; otherwise **got down**; **found down** if the person was never seen upright. The time on the ground ends when they stand up (`recovered`) or have been sitting or kneeling up for `confirm_sit_seconds` (`sat_up`; standing up later still marks the event recovered). The alarm fires once they have been *lying* for `alert_seconds`. |
| Broken tracks | `FallAnalytics` | A tracker often loses a person in the middle of a throw and gives them a new id on the floor. A new track that starts not upright, within `link_seconds` and `link_distance` of where a track ended, continues that person and their open event; the summary counts these links. If the old id comes back later, the tracker has put it on someone else (usually the partner kneeling next to the person on the floor), so it starts a new person instead of moving the first one. |
| Draw | [`pipeline.py`](pipeline.py) | Skeletons (colour per person), boxes (colour per state), neutral labels (`P3 fall`, `P3 down 4.2 s`), banners and the panel; the torso chart is drawn with OpenCV. |

All timing uses the frame index on the video clock (`index / fps`), so a live source that skips
frames still measures the right durations; a test feeds every third frame and checks this.

All decisions are in the model-free [`logic.py`](logic.py), which is unit-tested with synthetic
poses (falls, slow lying down, crouching, a quick bow from kneeling, sitting up, missing joints,
broken and re-used track ids, two people) in
[`tests/test_fall_detection.py`](../../tests/test_fall_detection.py). The test file also runs the
full pipeline end to end with a fake pose backend.

## Measured on the sample video

1094 frames, 1280×720, 29.97 fps, `yolo26n-pose.pt`, the default command end to end (decode + inference + tracking +
drawing + H.264 encode):

| Hardware | Time | Speed |
|---|---|---|
| CPU - Intel Core i5-14600K | 36 s | 30.1 fps |
| GPU - NVIDIA RTX 5070 Ti | 19 s | 56.6 fps |

Both were measured in one session that ran every demo of the repository back to back on a
nearly idle machine: the six demos with earlier idle-machine timings came out within 6 % of them.

### CPU and GPU

Both give the same falls, at the same times, with the same descent and drop, for events 1-6 and
the last one, and the same time on the ground for all of these but event 6 (throw 7), which ends
when the id swaps (below). The torso angles agree to 0.1° for as long as the tracker gives
both the same ids. They differ at the pin (17.6-25.3 s), where the two people overlap on the floor
and ByteTrack hands out ids differently on the two backends:

| | CPU (the default output above) | GPU |
|---|---|---|
| throw 7 | fall 17.58 on track 7, ended at 18.42 when the id swapped | fall 17.58 on track 7, ended at 18.35 when the id swapped |
| the pin | `found_down` 18.65 (track 7 back on the pinned person, as a new person), alarm **21.65**, up 25.53 | a second `fall` 19.12 (new track 9, linked back), alarm **22.12**, up 25.53 |
| extra | - | `found_down` 21.55 on a box around both people, 1.9 s, `lost` |
| totals | falls 7, found down 1, alarms 1 | falls 8, found down 1, alarms 1 |

## How well it works

Every throw and every hard negative in the sample was labelled by eye first, by stepping through
contact sheets at 0.2 s intervals; then the events above were compared with the labels. Times are
seconds into the sample. "Delay" is the detected `down_s` minus the moment the body reached the
floor by eye (negative: confirmed while still going down).

| # | By eye | Detected | Result | Delay |
|---|---|---|---|---|
| 1 | 1.4 s thrown, on all fours at 1.6, up at 2.0 | fall 1.27 | found | -0.1 s |
| 2 | 5.9 s somersault, lying at 6.0, up at 6.6 | fall 5.97 | found | +0.1 s |
| 3 | 7.8 s thrown forward, up at about 8.6 | fall 7.61 (`lost`: the track ended) | found | -0.2 s |
| 4 | 9.7 s lands, rising again by 10.0 | - | **missed**: on the floor for about 0.3 s under a new track id, never confirmed | - |
| 5 | 12.1 s thrown forward onto the hands, up at 12.6 | fall 11.95 | found | -0.15 s |
| 6 | 13.7 s flipped, sitting at 14.0, up at 14.8 | fall 13.38 | found | -0.3 s |
| 7 | 17.6 s thrown and **pinned face down until 25.3 s** | fall 17.58; then `found_down` 18.65 → alarm 21.65, up 25.53 (GPU: a second fall 19.12 → alarm 22.12) | found; alarm **1.05 s late** (GPU 1.5 s); the pin is split into two events | 0.0 s |
| 8 | 33.0 s thrown, lying at 33.2, lunges back in | fall 32.83 | found | -0.2 s |
| 9 | 35.0 s the same person thrown again, up at 35.4 | merged into event 8 | **missed** as an event of its own | - |

- **Falls:** 7 of the 9 throws were found at the right moment, all within 0.3 s of the body
  reaching the floor. Throw 4 was a very short touch-down, and throw 9 came while the same person
  was still counted as down from throw 8 (they never stood fully upright in between).
- **Alarm against pins:** the sample has one pin (7.7 s face down). The alarm fired on the pinned
  person at 21.65, 4.05 s after the landing instead of 3 s (GPU: 22.12, 4.5 s). During the pin the
  tracker moved the pinned person's id onto the partner kneeling beside them, which ended event 6
  early as `recovered`; the pinned person was then picked up again as a separate event, and the 3 s
  count restarted there. The event ends at 25.53, when they kneel up (25.3 by eye).
- **False events:** on the CPU, none that is not a real fall, but the pin is counted twice (the
  short fall, event 6, and the `found_down` with the alarm, event 7, are the same person). On the
  GPU the pin is also counted twice (two falls), and there is one phantom `found_down` on a box
  that spans the kneeling partner and the pinned person together (1.9 s, then `lost`). None of
  these raised a second alarm.
- **Hard negatives in the sample:** the partner kneeling over the pinned person for 7 s, people
  on their hands and knees while getting up, and people walking and changing partners from 26 to
  32 s. None of them gave an event of its own (apart from the merged box on the GPU). Seen from behind,
  a kneeling partner is shown as `upright`, because their legs are hidden.
- **Hard negatives outside the sample** (same video, same code and settings, run on the whole
  4:34 video): a performer kneeling in seiza makes a deep bow at the start (0.4-7 s), and another
  at the end (268-272 s). Both gave `got_down` (hip drop 0.01 and 0.02, 2.2 s and 1.8 s, no alarm),
  not a fall. Two performers waiting in seiza at the edge of the mat (0.4-9 s) gave no events.
  `min_drop` (0.05) sits between these bows and the smallest hip drop of a real throw on the
  sample (0.10, events 4 and 5), so it is tuned on this video.

Choosing the stretch: the camera's pan and zoom were measured over the whole video (sparse optical
flow between frames). The calmest 35-second window with standing throws (88-122 s) has its one pin
hidden under the partner: the pinned person is never detected there, so the alarm cannot be shown.
The calmest window overall (143-180 s) consists of techniques done from kneeling, with few falls
from standing. The opening 44 s contain the bow, but only 4 or 5 of their 9 throws are found (two
thrown people are not detected at all while on the floor). The sample (16.1-52.6 s) has a little
more pan and no zoom, and its pin is visible.

## Limitations

- **One staged clip, tuned on itself.** The thresholds (`torso_*`, `aspect_*`, `min_drop`,
  `fall_max_seconds`) and the detector settings were chosen while looking at this clip, and the
  numbers above come from the same clip. Real falls of older people are slower and messier than
  trained throws: someone sliding down a wall can look like "got down".
- **The nano model is weak on people lying on the floor.** On the sample, the median detection
  confidence is 0.85 for people classed upright and 0.38 for people classed lying, and a quarter
  of the lying detections score below 0.3. That is why `model.confidence` is 0.1. On a judo clip
  checked before this one (Nage no Kata, Wikimedia Commons, not bundled), people lying flat were
  detected at 0.05-0.45, often vanished altogether while flat, and came back under a new id about
  0.9 s after landing. Only 2 of 6 throws had a clean upright-to-ground transition there. In the
  whole aikido video, two thrown people in the opening 20 s were not detected at all while on the
  floor, and in the 88-122 s stretch a pinned person was never detected during 10 s on the floor.
  A person the model does not see cannot raise an alarm.
- **Pins and partners confuse the tracker.** When two people overlap on the floor, ByteTrack can
  swap ids or put one box around both. The linking logic repairs some of this, but on the sample
  it still splits the one pin into two events, raises the alarm 1-1.5 s late, and on the GPU adds
  a phantom `found_down`. How the ids are handed out also differs between the CPU and GPU builds.
- **Hand-held camera.** Pan and zoom make the box height meaningless, so `height` is off and only
  the torso angle and the box shape decide. A fixed camera would allow the height signal (switch
  it on with `--use-height`) and a fixed floor line.
- **Bending over is not lying.** The torso angle of someone bent forward at the waist on their feet
  (being led down in an arm lock, for example) reads as lying. In the 88-122 s stretch this
  confirmed one fall 1 s before the person reached the floor.
- **Kneeling seen from behind looks upright.** The knee and leg checks need the legs to be visible.

## Sample video

["Ueshiba Mitsuteru (Nippon Budokan, 2017)"](https://commons.wikimedia.org/wiki/File:Ueshiba_Mitsuteru_(Nippon_Budokan,_2017).webm)
by Guillaume Erard (Commons user Aikitech), via Wikimedia Commons, licensed
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).

- **Licence.** The file page gives the source as the uploader's own work and the licence as CC
  BY-SA 4.0. It is dated 27 May 2017 on the file page. The page has no licence-review,
  personality-rights or other warning notice.
- **Content.** A public aikido demonstration at the Nippon Budokan, Tokyo: staged throws by trained
  performers. The audience and officials behind the mat are in the background.
- **Changes.** Cut from the 720p transcode served by Commons, 16.1 to 52.6 s (36.5 s), no crop,
  audio and metadata removed, re-encoded to H.264 with `python -m core.media clip`.
- **Share-alike.** The sample, the demo GIF and the annotated output frames are adaptations, so
  they are shared under the same CC BY-SA 4.0 licence.

## Licence notes

The code in this folder is AGPL-3.0, like the rest of the repository. The default model,
`yolo26n-pose.pt`, is downloaded from Ultralytics on first run and is not part of the repository;
Ultralytics publishes its pretrained models under AGPL-3.0 (or its Enterprise licence). According
to the [Ultralytics pose docs](https://docs.ultralytics.com/tasks/pose/), the YOLO26 pose models are
pretrained on the [COCO](https://cocodataset.org/) keypoints dataset. COCO's
[terms of use](https://cocodataset.org/#termsofuse) license the annotations under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) and state that the COCO Consortium does
not own the copyright of the images, whose use must abide by the Flickr Terms of Use. Whether such
terms reach weights trained on the data is not settled; check them for your use. See also
[Pretrained weights](../../README.md#pretrained-weights) in the main README.
