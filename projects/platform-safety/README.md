<sub>[visionforge](../../README.md) › Safety, sport and camera operations</sub>

# Platform safety

Who steps beyond the platform-edge line, for how long, and what the train is doing at that
moment - arriving, standing or leaving - from one camera on a railway platform.

<p align="center"><img src="../../assets/platform-safety/demo.gif" alt="Platform safety demo"></p>

> [!NOTE]
> **A demo, not a safety system.** It runs a small general-purpose model on one 40-second clip,
> misses people it cannot see, and has not been validated for any operational use. Do not use it
> to protect anyone.

| On the sample | Checked against | Time, CPU / GPU | Model |
|---|---|---|---|
| 7 boardings, no violations | every event by eye; feet and train state hand-labelled | 105 s / 78 s | `yolo26n-seg.pt`, 6.7 MB |

**Pipeline:** instance segmentation (YOLO-seg, `person` and `train`) → people tracked with
ByteTrack → each person's foot point tested against the danger strip between the safety line and
the platform edge, with an enter/leave debounce, into events ([`logic.py`](logic.py)
`LineWatch`) → the train state from how much of the track zone train masks cover and how much
they move (`TrainStateMachine`) → the geometry follows a hand-held camera
([`camera.py`](camera.py)).

**Contents:** [Quickstart](#quickstart) · [Interactive app](#interactive-app) · [Configuration](#configuration) · [How it works](#how-it-works) · [Measured](#measured-on-the-sample-video) · [Limitations](#limitations) · [Sample video](#sample-video) · [Licence notes](#licence-notes)

## Quickstart

From the repository root, after `pip install -e .` (see the [main README](../../README.md)):

```bash
python projects/platform-safety/run.py
```

This processes the bundled 40-second sample (Shinjuku, platform 12: a train arrives, stops and
passengers board), downloading the model weights (6.7 MB) on first run, and writes to
`outputs/platform-safety/`:

| File | Content |
|---|---|
| `sample_annotated.mp4` | the video with the strip, edge and track zone, people, timers, the panel and the train-state tag |
| `sample_summary.json` | settings, train transitions (back-dated, with the frame that confirmed each), every event, totals per train state, a per-second timeline |
| `sample_summary.csv` | the event log: `event,person,start_s,end_s,seconds,train,kind,closest_pct` |
| `sample_events.csv` | the event log with every field: seconds per train state, in progress at the end, closest approach in m if `strip_width_m` is set (only the header when there is no event) |
| `sample_train_states.csv` | one row per train state plus `TOTAL`: `video_s,events,person_s_beyond` |
| `sample_timeline.csv` | one row per second: train state, people on the platform, people beyond the line |
| `sample_timeline.png` | the train-state band and one bar per event (red: violation, green: boarding) |
| `sample_train_signals.csv` | per frame: train presence and motion and the back-dated state, to check or re-tune the thresholds without re-running the model |

In the video, the strip turns red while someone is beyond the line; people are green behind it,
red beyond it, amber beyond it while the train stands (boarding) and carry `#id 2.4s` timers;
the panel and the bottom tag show the live train state. The live state is confirmed with a delay
(a stop after 1 s), so in the video the first passenger is red for about a second before turning
amber; the event log uses the back-dated state and calls it boarding.

Expected result on the sample (GPU; on CPU the same events, with event 1 starting one frame
earlier and *arriving* 0.13 s later, from tiny differences in the masks):

```
event  person  start_s  end_s  seconds     train      kind  closest_pct
-----  ------  -------  -----  -------  --------  --------  -----------
1          #2    18.33  19.03      0.7  standing  boarding           16
2          #0    19.13  19.97     0.83  standing  boarding           47
3          #1    19.93   34.2    14.27  standing  boarding           62
4         #37    33.13  34.63      1.5  standing  boarding           56
5         #30    34.73  36.23      1.5  standing  boarding           52
6         #38     35.5   38.7      3.2  standing  boarding           72
7         #45    36.47   38.9     2.43  standing  boarding           74
```

and per train state (`sample_train_states.csv`):

```
train_state  video_s  events  person_s_beyond
none            6.5        0              0.0
arriving      11.77        0              0.0
standing      21.73        7            24.43
departing       0.0        0              0.0
TOTAL          40.0        7            24.43
```

Reading it: the track is empty for 6.5 s (a train on the next track leaves meanwhile and is
not counted), the orange train is *arriving* from 6.5 s and *standing* from 18.3 s. Nobody
steps past the tactile strip before it stops. From the moment it stops, passengers walk to the
first door: seven events, all `boarding` because the train stood throughout each of them.
`closest_pct` is how far into the strip the person's feet got (0 % = on the safety line, 100 %
= on the platform edge). Event 3 is long because the queue at that door is never empty for 14 s
and the tracker keeps one id on it (see the accuracy check below). The sample ends with the
train still standing; the departure is in the full clip (below).

## Interactive app

```bash
python projects/platform-safety/app.py
```

Opens a Gradio app (http://127.0.0.1:7860; set `GRADIO_SERVER_PORT` for another port). The geometry belongs to a camera, so the app starts
on the sample with the geometry of `config.yaml`, previewed on the first frame. Upload your own
video, edit the geometry as YAML or JSON text (*Preview geometry* redraws it), tick or untick
*Camera moves*, set the enter and leave times, model and confidence, then get the annotated
video, the timeline, the event log, the totals per train state and the files.

## Configuration

Everything lives in [`config.yaml`](config.yaml); the main keys:

| Key | Default | Meaning |
|---|---|---|
| `source` / `output_dir` | sample / `../../outputs/platform-safety` | relative to the config file |
| `model.weights` | `yolo26n-seg.pt` | checkpoint; `yolo26s-seg.pt`, `yolo26m-seg.pt` … trade speed for accuracy |
| `model.classes` | `[person, train]` | COCO `train` also covers metro cars and trams |
| `geometry.edge`, `geometry.safety_line` | sample | two polylines along the platform, same direction; the danger strip is between them |
| `geometry.track` | sample | polygon of this platform's track: where the train is looked for; feet inside it are ignored |
| `geometry.platform` | sample | polygon of the watched platform; feet outside it are ignored (optional) |
| `geometry.strip_width_m` | `null` | real width of the strip, to report the closest approach to the edge in metres |
| `camera.follow` | `true` | move the geometry with the camera (`--fixed` turns it off for a fixed camera) |
| `camera.features`, `camera.scale` | `1500`, `1.0` | ORB features per frame (3000 gave the same transforms within about 1 px on the sample, 2.5 times slower); `scale: 0.5` finds them on a half-size frame, twice as fast, but its ~2 px errors made a standing train look moving at the end of the sample |
| `people.foot` | `box` | foot point: bottom-centre of the box, or `mask`: the lowest band of the mask |
| `people.enter_seconds` / `leave_seconds` | `0.3` / `0.5` | net time beyond / behind the line before an event starts / ends |
| `people.rejoin_seconds` / `rejoin_distance` | `1.0` / `0.05` | a track lost beyond the line hands its event to a new id that appears within this time and share of the frame width |
| `people.hidden_feet` | `true` | feet cut off by the frame or covered by someone in front count as unknown, not as behind |
| `people.ignore_in_train` | `true` | a foot point on a train mask (someone inside the train, a reflection) is ignored |
| `train.present_coverage` / `absent_coverage` | `0.005` / `0.002` | share of the track zone covered by train masks for a train to be there / gone |
| `train.moving_threshold` / `still_threshold` | `0.08` / `0.015` | share of the train's pixels in the zone that changed over `motion_gap_seconds` (0.2 s) |
| `train.present_seconds`, `absent_seconds`, `moving_seconds`, `still_seconds` | `0.3`, `0.5`, `0.5`, `1.0` | how long a signal must hold before the state changes |
| `timeline_seconds`, `panel`, `tracker.*`, `annotation.*` | | timeline step, panel corner, other ByteTrack and drawing settings |

**Drawing the geometry for another camera.** Open the first frame (the app's preview, or
`python -m core.media frames`) and read off fractions of the frame:

- `edge`: the platform edge, from near to far.
- `safety_line`: the line people must stay behind, in the same direction. Where the rule is
  "not past the tactile strip", use the strip's track-side edge.
- `track`: the track bed next to this platform. Keep it to the part that only a train on this
  track can cover: at the far end a train on the next track hangs over it in the image (that is
  why the sample's zone starts at y = 0.55).
- `platform`: the platform floor you watch, so people on the far platform or the concourse do
  not count.

A geometry file (for `--geometry` or the app) holds those keys, or a mapping with a `geometry`
key, in YAML or JSON:

```yaml
edge: [[0.42, 1.0], [0.356, 0.699], [0.315, 0.549], [0.286, 0.469]]
safety_line: [[0.262, 1.0], [0.268, 0.699], [0.271, 0.549], [0.266, 0.469]]
track: [[0.42, 1.0], [0.356, 0.699], [0.315, 0.549], [0.337, 0.549], [0.402, 0.659], [0.522, 0.799], [0.622, 1.0]]
platform: [[0.0, 0.4], [0.292, 0.399], [0.286, 0.469], [0.315, 0.549], [0.356, 0.699], [0.42, 1.0], [0.0, 1.0]]
strip_width_m: 0.8
```

Command-line flags override the file:

```bash
python projects/platform-safety/run.py \
    --source my_platform.mp4 \
    --geometry my_platform.yaml \
    --fixed \
    --enter 0.5 --leave 1 \
    --model yolo26s-seg.pt \
    --set train.still_seconds=2     # any other config key
```

## How it works

| Step | Code | Notes |
|---|---|---|
| Segment | [`core/models/yolo_seg.py`](../../core/models/yolo_seg.py) | YOLO26-seg pretrained on COCO; people and trains are split by class. |
| Camera | [`camera.py`](camera.py) `CameraMotion` | ORB features on the static scene (people and trains masked out) matched to the first frame; a RANSAC similarity transform moves the geometry onto each frame. Rejected estimates (too few inliers, a jump) keep the previous transform. |
| Track | [`core/tracking.py`](../../core/tracking.py) | ByteTrack on the people only. |
| Where are the feet | [`logic.py`](logic.py) `foot_points`, `PlatformGeometry.locate`, `feet_hidden` | beyond (in the strip), behind, ignored (off the platform, on the track, on a train mask) or hidden. |
| Events | `LineWatch` | per track, a leaky counter of evidence: an event starts after `enter_seconds` net beyond the line, back-dated to the first frame of that run, and ends after `leave_seconds` net behind it. Hidden and ignored frames are no evidence either way. |
| Train state | `TrainStateMachine`, `coverage`, `motion_score` | presence and motion with hysteresis; changes are back-dated to the start of the run that confirmed them. |
| Report | `event_record`, `state_totals`, `Timeline` | event log, totals per train state, timeline. |

**Boarding is not a violation.** While a train stands at the platform, people have to cross the
line to get on and off. An event whose every frame falls in the `standing` state is logged as
`kind: boarding` (amber in the video); one that overlaps `none`, `arriving` or `departing` even
for a frame is a `violation` (red), with the seconds spent in each state in the event log. So a
passenger who is still beyond the line when the doors close and the train starts to move turns
into a violation. The train state used for this is the back-dated one, so a train that is
confirmed standing one second after it stopped does not turn the first boarder into a violation.

**Who is ignored.** People whose foot point lies outside the `platform` polygon (the far
platform), inside the `track` zone (someone inside a train standing at the platform: their feet
are on the train floor, above the track bed in the image), or standing on a train mask - the
floor just below their feet is train, which is true of reflections in the windows and of
people seen through them, and not of someone standing in front of the train - never start or
extend an event.

**Which train signal, and why.** Two signals, both measured inside the track zone:

- *Presence*: the share of the zone covered by train masks. A train at the platform covers most
  of it, an empty track none of it. The zone is drawn so that nothing else can cover it (see
  above), so the threshold can be very low (0.5 %), which catches a train as soon as its front
  enters the zone rather than when it fills a third of it.
- *Motion*: the share of the train's pixels in the zone (people masked out) whose grey level
  changed over the last 0.2 s, after the earlier frame has been warped by the camera's own
  motion. A standing train is still apart from noise, reflections and passengers' shadows; a
  moving one changes everywhere. Comparing with a frame 0.2 s back instead of the previous one
  makes the threshold independent of the frame rate and shows a slow start sooner.

The mask's own movement (its bounding box sliding) was not used: the train fills the frame edge
to edge while standing and leaving, so its box hardly changes, and box jitter on a hand-held
clip is larger than a train's first second of motion. Frame differencing inside the mask sees
the train's texture move from the first centimetres.

## Measured on the sample video

1200 frames, 1280×720, 30 fps, `yolo26n-seg.pt` at `imgsz` 640, the default command end to end (decode + inference +
camera-motion estimate + tracking + drawing + H.264 encode):

| Hardware | Time | Speed |
|---|---|---|
| CPU - Intel Core i5-14600K | 105 s | 11.4 fps |
| GPU - NVIDIA RTX 5070 Ti | 78 s | 15.5 fps |

Both were measured in one session that ran every demo of the repository back to back on a
nearly idle machine: the six demos with earlier idle-machine timings came out within 6 % of them.

About half of the time per frame goes to the ORB camera-motion estimate (detection and
matching); `--fixed` skips it for a fixed camera.

**Every event checked by eye.** The seven events of the sample were checked on the annotated
video and on the raw frames (every 0.3 s for 18.2-20.4 s, every second for 20-40 s, and the
door area every 2 s for 20-34.5 s):

| Event | Verdict | What happens |
|---|---|---|
| 1 `#2` 18.3-19.0 s | true | first passenger steps past the strip to the door as the train stops |
| 2 `#0` 19.1-20.0 s | true | second passenger, same door |
| 3 `#1` 19.9-34.2 s | true, but several people | the queue at the first door is never empty for 14 s; one id stays on it while passengers push in one after another |
| 4 `#37` 33.1-34.6 s | true | a passenger at the door |
| 5 `#30` 34.7-36.2 s | true | a passenger at the door |
| 6 `#38` 35.5-38.7 s | true | the last group boarding |
| 7 `#45` 36.5-38.9 s | true | the last group boarding |

False events: none. Missed: no one was beyond the line outside these events; but at 26 s (44 s
of the full clip, one of the hand-labelled frames below) two people stand in the doorway and only one is tracked, so
person-seconds beyond the line are undercounted in a crowd. No violation happens in the clip:
before the train stops everyone waits on or behind the tactile strip.

**Feet versus the line (gate 1).** On the full 112-second Commons clip (this sample is 18-58 s of
it), the model ran on frames every 2-6 s (24 frames, 106 detected people) and every person was
labelled by eye as beyond the line, behind it, or cannot tell (feet hidden, or a shoe on each
side). This is the per-frame decision (foot point, geometry moved by the camera
compensation, hidden-feet test), before the debounce. Of the 101 people whose position could be
told, the pipeline put 100 on the same side (99 %): all 7 people beyond the line (all at an open door) and 93 of 94 behind it - many of them
queueing on the tactile strip a few pixels from the line, none of whom was put beyond it. The one
disagreement is a person whose feet the pipeline called hidden while they were visible. Of the
5 people that cannot be told, the pipeline put one beyond the line (a man walking along the
line, one shoe on each side) and called the other four hidden.

**Train state (gate 2).** On the same full clip (arrival, stop, departure, track empty again),
the state changes were labelled by eye and compared with the pipeline at full resolution:

| Change | By eye | Pipeline (back-dated) | Live (on the video) |
|---|---|---|---|
| none → arriving (front enters the track zone) | 24.4 s | 24.7 s (+0.3) | 24.9 s (+0.5) |
| arriving → standing | 36.3 s | 36.2 s (−0.1) | 37.2 s (+0.9) |
| standing → departing | 84.0 s | 84.2 s (+0.2) | 84.7 s (+0.7) |
| departing → none | 109.8 s | 109.8 s (0.0) | 110.3 s (+0.5) |

The back-dated history (used for the event log, the totals and the timeline) is within 0.3 s;
the live state drawn on the video lags by the confirmation time (`still_seconds` 1 s,
`moving_seconds`, `present_seconds` and `absent_seconds` under 0.5 s). Two details were tuned on
this clip and are documented in `config.yaml`: the track zone starts at y = 0.55, because above
it the train on the next track covered 3-4 % of the zone all the time, and
`moving_threshold` is 0.08, because boarding crowds moved the standing train's pixels by up to
0.075 (0.04 gave a false 0.5 s departure at 53 s). Over the clip, presence stays at or below
0.001 before the train comes and above 0.008 from 25 s until it leaves; motion stays below 0.076 while
it stands. On the sample, run on its own, single readings reach 0.084 at 38.5-39.3 s of the sample
(56.5-57.3 s of the full clip), where
the hand-held camera jerks by 3-4 px a frame (growing the person masks did not change them); they
last well under the 0.5 s needed to confirm a departure, but the margin there is thin.
`sample_train_signals.csv` holds both signals per frame to re-check them.

On the full clip the pipeline found 12 events between 36 and 69 s: 7 in the part the sample
covers (ids and times differ slightly, since tracking started 18 s earlier) and 5 more at the
doors up to 69 s, which were not all checked by eye. All of them fall while the train stands,
none in the 26 s of departure.

## Limitations

- **Not a safety system** (see the top). It only knows what the model sees: a person hidden by
  others, by a pillar or by the edge of the frame is not watched, and a missed detection is a
  missed alarm.
- **Feet must be visible.** The foot point is the bottom of the box; when the lower body is
  hidden the box bottom moves up and the person seems further from the edge. Such cases are
  treated as unknown rather than behind, but they are not watched.
- **Geometry per camera.** It is drawn on the first frame. Camera-motion compensation copes with
  the drift of a hand-held camera (tens of pixels), not with a camera that pans to another
  view.
- **The train state needs a clean track zone.** A zone that a train on the next track can cover
  makes that train look present; a camera that sees no part of the track bed cannot tell
  standing from gone.
- **Boarding is decided by the train state, not by the doors.** Someone who walks along the
  edge while the train stands is logged as boarding, not as a violation.
- **Tracks are ids.** An id switch inside the strip is bridged within `rejoin_seconds` and
  `rejoin_distance`; a longer loss splits the event in two.
- **Not a privacy tool.** It stores no images of people, only ids and times, but the annotated
  video shows them; follow the rules that apply to camera analytics where you use it.

## Sample video

["Treinstel E233-0 T6 als een sneltrein uit Tokio naar Takao (treinnummer 1507T) komt aan op
spoor 12 in Shinjuku en vertrekt, 13 december 2011"](https://commons.wikimedia.org/wiki/File:Treinstel_E233-0_T6_als_een_sneltrein_uit_Tokio_naar_Takao_(treinnummer_1507T)_komt_aan_op_spoor_12_in_Shinjuku_en_vertrekt,_-13_december_2011_ca_15%EF%BC%9A48.webm)
by E2333333 (from the YouTube video "E233系0番台中央特快高尾行き新宿駅到着・発車"), via Wikimedia
Commons, licensed [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) (licence review
on the file page: confirmed on 7 November 2024; no other warnings on the page). Dated
13 December 2011, about 15:48, on the file page; the Commons file is 0:15-2:07 of the YouTube
video. Changes: trimmed to 18-58 s of the Commons file (from its 720p transcode), audio removed,
re-encoded to H.264. The demo GIF and annotated outputs are derived from it.
The clip was filmed hand-held; that is why the project includes camera-motion compensation.

## Licence notes

The code of this repository and the Ultralytics YOLO26 models are AGPL-3.0
([Ultralytics licence](https://ultralytics.com/license); Ultralytics also sells an enterprise
licence). The default model, `yolo26n-seg.pt`, is downloaded from Ultralytics on first run and
is not part of the repository. The weights were trained on COCO, whose terms of use put the
annotations under CC BY 4.0 and leave the images to the Flickr terms of use of their owners;
COCO's `train` class is what this project uses to find trains. See also
[Pretrained weights](../../README.md#pretrained-weights) in the main README.
