<sub>[visionforge](../../README.md) › Traffic and roads</sub>

# Path patterns

Learn the routes that traffic takes through a fixed camera view from the trajectories alone,
with no lines or zones drawn, then flag the trajectories that fit none of them.

<p align="center"><img src="../../assets/path-patterns/demo.gif" alt="Path patterns demo"></p>

| On the sample | Checked against | Time, CPU / GPU | Model |
|---|---|---|---|
| 17 trajectories: 3 routes, 3 unusual one-off turns | every vehicle labelled by eye; injected tracks | 95 s / 30 s | `yolo26n-seg.pt` at 960 px, 6.7 MB |

**Pipeline:** instance segmentation (YOLO-seg) → multi-object tracking (ByteTrack) → one
**ground point** per object per frame → broken tracks re-joined → every trajectory resampled
to a fixed-length **path** → paths that run alike, **in the same direction**, clustered into
**routes** (the number of routes is not given) → each trajectory scored against the routes,
and flagged **off route**, **wrong way** or **stopped**.

**Contents:** [Quickstart](#quickstart) · [What "unusual" means](#what-unusual-means-here) · [Interactive app](#interactive-app) · [Configuration](#configuration) · [How it works](#how-it-works) · [Measured](#measured-on-the-sample-video) · [Accuracy check](#accuracy-check) · [Limitations](#limitations) · [Sample video](#sample-video) · [Licence notes](#licence-notes)

## Quickstart

From the repository root, after `pip install -e .` (see the [main README](../../README.md)):

```bash
python projects/path-patterns/run.py
```

This processes the 40-second T-junction clip of [turning-counts](../turning-counts/README.md).
On first run it downloads the model weights (6.7 MB). The video is read **twice**: first the
model and tracker run and the routes are learned; then the video is drawn. The run writes to
`outputs/path-patterns/`:

| File | Content |
|---|---|
| `sample_annotated.mp4` | the routes as coloured arrows with their letters. Each vehicle is tinted by the route it is on as soon as only one route fits its path so far (grey with `?` until then). Unusual vehicles are red with the reason (`#5 OFF ROUTE`), from the moment their path showed it. A short trail follows each vehicle, and a panel gives the vehicles per route so far |
| `sample_routes.png` | the routes picture (drawn with OpenCV): every usable track as a faint grey line, unusual ones dashed red, each route as a bold arrow, and a legend with objects, share and typical speed per route and the unusual trajectories with their reasons |
| `sample_summary.json` | the model and every setting (relative and in pixels), and each route with its path, count, share, speed, spread and how often its traffic stops along it. Also the unusual trajectories with reasons and times, and the assignment stability (below) |
| `sample_summary.csv` | one row per route: `route,objects,share_pct,speed_px_s,spread_px,length_px,from_xy,to_xy` (`from_xy`/`to_xy` are the route's ends as fractions of the frame) |
| `sample_trajectories.csv` | one row per trajectory: id (and the tracker ids joined into it), class, first and last time, length, status (`on_route`, `unusual`, `too_short`, `no_routes`), route, score, the routes that fit, flags with their times, longest stop |
| `sample_routes.json` | the learned routes, to score later videos of the same view with `--routes` |

Expected result on the sample (GPU). The CPU run finds the same routes with the same members,
counts and shares, and the same three flags at the same times. Its pixel measures differ by a
few pixels (route B: 151 px/s, spread 38.7 px, 1082 px; route C: 109 px/s; 74 % / 4.9 s),
because the model's masks differ slightly between the two.

```
route  objects  share_pct  speed_px_s  spread_px  length_px    from_xy      to_xy
-----  -------  ---------  ----------  ---------  ---------  ---------  ---------
A           10       58.8         163       14.7        842  0.75 0.33  0.09 0.42
B            2       11.8         152       38.6       1085  0.76 0.35  0.85 0.63
C            2       11.8         110       14.7        297  0.92 0.49  0.70 0.39

17 trajectories, 3 routes, 3 unusual (3 off_route, 0 wrong_way, 0 stopped)
route known after a median 75 % of a path (5.0 s)
```

Route A is the main road from the far end to the left (10 cars). B is the far end into the side
road: those cars drive past its mouth and turn back into it. C is the side road out towards the far
end: a van, plus a car that only just appeared at the end of the clip. The three unusual
trajectories are the three movements made by one vehicle each: a car from the left to the
far end (#5), a car from the left into the side road (#20) and the orange truck turning left
out of the side road (#21).

![Routes learned on the sample](../../assets/path-patterns/routes.png)

## What "unusual" means here

**Unusual means unlike the routes seen in the learning video, and nothing else.** It does not
mean dangerous, illegal or wrong. It says nothing about any driver or person. On the sample,
all three unusual vehicles make perfectly ordinary turns. They are flagged only because each
was the only vehicle to make that turn in 40 seconds.

| Flag | When | Dated at |
|---|---|---|
| `off_route` | no route fits: the path's distance to the nearest route is more than `routes.unusual` (3) times that route's **spread** (the typical distance of its own members from it) | the first moment the path so far fits no route (checked every 5 frames) |
| `wrong_way` | the path is off route, but the same path driven backwards fits a route | as above |
| `stopped` | the object stood still (slower than `stops.speed`) for at least `stops.seconds` (4 s) on a stretch of its route where fewer than a quarter of that route's objects stopped. A queue at a give-way line is normal; a stop where the route's traffic flows is not | when the stop had lasted `stops.seconds` |

The score in the trajectories table is that distance divided by the spread. Below 3 means on
the route.

### Learning and scoring on the same video is the weak form

By default the routes are learned from the video and the same video is scored against them.
This is enough for a demo, but it has two built-in faults:

- **A frequent event becomes a route.** If three cars had driven the wrong way, they would make
  a route of their own (with the default `min_objects: 2`) and none would be flagged.
- **A rare but ordinary movement is unusual.** All three flags on the sample are of this kind.

A real setup separates the two:

1. Record the view for long enough to see every normal movement several times: days, not
   seconds, and covering rush hour, quiet hours and night.
2. Learn the routes from that recording with a higher `min_objects`. Look at the routes
   picture and drop or keep routes by hand: the JSON file is plain text.
3. Score new video against the saved routes with `--routes`, from the same camera position.
   The routes are paths in pixels, so a moved or zoomed camera invalidates them.
4. Learn again when the road layout or the camera changes.
5. Calibrate the camera if speeds are needed in real units. Here speeds are in **pixels per
   second** along the path, because there is no calibration, and perspective makes them
   meaningless across routes: a car near the camera covers more pixels per second.

### Saving routes and scoring later video (deployment mode)

Learn the routes on one recording and save them, then score another video of the same view
with them:

```bash
python projects/path-patterns/run.py --source recording.mp4 --save-routes routes.json   # learn, keep
python projects/path-patterns/run.py --source later.mp4 --routes routes.json            # score
```

The second command takes a live source just as well, for example
`--source rtsp://<camera-address>/stream --routes routes.json --show`. Without `--source`, the
first command learns on the sample.

With `--routes` nothing is learned, and the video is read **once**, live, as a deployed camera
would be. Tracks are re-joined as they break. A vehicle gets its route as soon as only one route
fits its path so far, and is flagged as soon as its path shows it. This also works for a webcam
index or a stream URL (`--source rtsp://...`; checked with the sample streamed over UDP). Learning needs a file, because every trajectory
must be seen before the first frame can be drawn. Saved routes are rescaled to another
resolution of the same view; a file from a frame of a different shape is refused. The judging
thresholds (`routes.unusual`, `stops.*`) come from the current config, while the route
geometry comes from the file.

Checked on the sample, one pass each:

- **Scoring the clip with its own saved routes** gives the same result as the default run:
  17 trajectories, the same route for every one and the same three flags. The live linking
  makes the same six links as the linking done after the whole video.
- **Learning on the first 20 s (`--max-frames 600`) and scoring all 40 s** is closer to a
  deployment, and shows its weak spot. Only routes A and B are learned, because no vehicle
  left the side road in the first 20 s. Car #19, which comes after the learning window, is
  assigned to A. #5, #20 and #21 are flagged as before. The van and the car leaving the side
  road (#22, #23) are now flagged `off_route` too: an ordinary movement missing from the
  learning recording is unusual.

## Interactive app

```bash
python projects/path-patterns/app.py
```

Opens a Gradio app (http://127.0.0.1:7860; set `GRADIO_SERVER_PORT` for another port) with the sample loaded (the motorway clip of
vehicle-counting is a second example). Upload another fixed-camera traffic video or keep the
sample. Set the route similarity threshold, the minimum objects per route and the unusual
threshold. You get the annotated video, the routes picture, the routes table, the trajectories
table and the files, including the routes file for `run.py --routes`.

## Configuration

Everything lives in [`config.yaml`](config.yaml). Distances are **fractions of the frame
diagonal** (1469 px at 720p) so that the settings carry over between resolutions. The main keys:

| Key | Default | Meaning |
|---|---|---|
| `source` | `../../assets/turning-counts/sample.mp4` | input video (relative to the config file) |
| `output_dir` | `../../outputs/path-patterns` | where results are written |
| `model.*` | `yolo26n-seg.pt`, 960 px, confidence 0.3, vehicle classes | copied from [turning-counts](../turning-counts/config.yaml), which runs this clip; the cars on the far arm are small |
| `tracker.lost_track_buffer` | `60` | copied from turning-counts: cars hide behind each other on the main road |
| `ground_point` | `mask_bottom` | `mask_bottom`: the lowest row of the mask, at the mean column of its bottom band (vehicles; from [traffic-state](../traffic-state/README.md)). `bottom_center`: the middle of the box's bottom edge (people) |
| `routes.points` | `24` | positions each path is resampled to |
| `routes.threshold` | `0.035` | two tracks further apart than this, measured both ways, are not one route (`--threshold`) |
| `routes.direction_weight` | `0.2` | added at every point where the two paths run opposite ways, so A→B is never B→A |
| `routes.quantile` | `0.9` | the distance of a path from another is the 90th percentile of its points' distances |
| `routes.min_objects` | `2` | objects a group needs to be a route (`--min-objects`) |
| `routes.unusual` | `3.0` | off route beyond this many spreads (`--unusual`) |
| `routes.min_spread` | `0.01` | floor of a route's spread, so a route of two identical paths does not flag everything |
| `routes.min_length` | `0.05` | tracks whose extent (bounding-box diagonal) stays below this are not used |
| `routes.min_assign_length` | `0.03` | a live path is matched to the routes once its path length (along the path, as a fraction of the diagonal) reaches this |
| `stops.seconds`, `stops.speed` | `4.0`, `0.01` | a stop is at least this long, slower than this fraction of the diagonal per second |
| `stops.normal_fraction` | `0.25` | stopping is normal on a stretch where at least this share of the route's objects stopped |
| `linking.seconds`, `linking.distance` | `1.5`, `0.25` | re-join a track that ended away from the frame border with one that starts within this long and this fraction of the frame width; `0` turns it off |
| `trace_seconds`, `panel`, `route_palette` | `1.5`, `bottom-left`, 8 colours | trail length, panel corner, one colour per route (red is kept for unusual) |

Command-line flags override the file:

```bash
python projects/path-patterns/run.py \
    --source my_junction.mp4 \
    --threshold 0.05 --min-objects 5 --unusual 4 \
    --device cpu \
    --set ground_point=bottom_center            # any other config key
```

Run `python projects/path-patterns/run.py --help` for the full list.

## How it works

| Step | Code | Notes |
|---|---|---|
| Segment | [`core/models/yolo_seg.py`](../../core/models/yolo_seg.py) | Ultralytics YOLO26-seg pretrained on COCO, vehicle classes only, at 960 px. |
| Track | [`core/tracking.py`](../../core/tracking.py) | ByteTrack with a per-track class vote. |
| Ground point | [`pipeline.py`](pipeline.py) | Where the vehicle touches the road: the lowest row of its mask, at the mean column of the mask's bottom 6 %. A box's bottom-centre is pulled sideways by the visible flank of a vehicle seen at an angle. Copied from traffic-state. Points of boxes touching the frame edge are dropped: a cut-off vehicle's lowest point is not where it stands. |
| Link | [`logic.py`](logic.py) | A small detector loses a car behind another one, and the tracker gives it a new id. A minimal form of turning-counts' linking rule applies, with the frame border in the role of its gates. A track that ended away from the border is continued by one that starts away from the border within 1.5 s. The new track must start ahead of the old one in its direction of travel, move the same way, and be no further than its speed allows. Candidates are taken best first. |
| Path | [`logic.py`](logic.py) | Each track is smoothed (0.2 s) and resampled to 24 points equally spaced along its length, so a slow and a fast car on one route give the same path. |
| Distance | [`logic.py`](logic.py) | `d(A\|B)`: for each point of A, the distance to B's polyline plus `direction_weight × (1 − cos)/2`, where cos compares A's heading with B's at the nearest point. The 90th percentile of these is the distance. It is small when A lies along B in the same direction, even if A covers only part of B: a track that started late or ended early still fits its route. |
| Cluster | [`logic.py`](logic.py) | Average-linkage agglomerative clustering (numpy) on `max(d(A\|B), d(B\|A))`, merged while below `routes.threshold`. A shorter group whose middle track lies along exactly one longer group joins it. One that lies along several (a stretch shared by two routes) belongs to none. Groups with at least `min_objects` objects are routes. |
| Route | [`logic.py`](logic.py) | The **medoid** (the member path closest to all others) is the route's path. The **spread** is the RMS distance of its members from it. The **speed** is the members' median path length over their time in view, in px/s. The **share** is its objects over all usable trajectories. The **stop fraction** is, for each tenth of the route, the share of members that stopped there. |
| Judge | [`logic.py`](logic.py) | The score is the distance to the nearest route divided by its spread, giving the three flags above. Every 5 frames the path so far is judged, to date the flag. |
| Draw | [`pipeline.py`](pipeline.py), [`chart.py`](chart.py) | Route arrows (drawn once and blended where they have pixels), masks and labels tinted by route, red for unusual, trails, the panel, and the routes picture. `core/annotate.py` draws the masks and labels. |

All decisions are plain array functions in `logic.py` and are unit-tested without a model
(`tests/test_path_patterns.py`). The tests cover: two crossing routes; a route and its
reverse; a partial track joining its route; a stretch shared by two routes; a wanderer;
a backwards track; a stopper, and a stop where everyone waits; five routes; a single track;
too few objects; linking, after the whole video and live; and saving, loading and rescaling.
Two end-to-end runs (learn, and score from a saved file) use a colour-threshold fake model.

**Two passes, and what they cost.** Routes need every trajectory before the first frame can be
coloured, so learning mode reads the video twice.
[`PathPatternsPipeline.detect`](pipeline.py) runs the model and the tracker over the whole
file and keeps what the drawing needs for every tracked object: box, id, class, ground point,
and the mask cropped to its box and bit-packed. That is 2807 objects and about 6 MB for the
sample, against 2.6 GB for full-frame masks. The routes are learned from them. Then the
standard `core.runner.run_pipeline` replays the video and draws from the kept objects without
the model. No core code was changed for this. The second pass costs a second decode, the
drawing and the H.264 encode. In earlier profiling runs on a fully loaded machine (not the
timings below) it took 8 to 9 s of 87 to 100 s on the CPU (first 400 frames) and 25 s of 92 s on
the GPU (the whole clip). Learning the routes from the
kept objects takes under a second.

## Measured on the sample video

1200 frames, 1280×720, 30 fps, `yolo26n-seg.pt` at 960 px, the default command end to end for
both passes (decode + inference + tracking, then decode + drawing + H.264 encode):

| Hardware | Time | Speed |
|---|---|---|
| CPU - Intel Core i5-14600K | 95 s | 12.6 fps |
| GPU - NVIDIA RTX 5070 Ti | 30 s | 39.5 fps |

Both were measured in one session that ran every demo of the repository back to back on a
nearly idle machine: the six demos with earlier idle-machine timings came out within 6 % of them.
turning-counts, which does the same model work on the same clip in one pass, took
72 s and 27 s in that session. Path-patterns is not much slower even though it reads the video
twice: the model runs only once, and the second pass draws without it.

## Accuracy check

This check was run before the project code was written. The settings above were then frozen.
**`routes.threshold` (0.035) was tuned on the T-junction clip**, and so was everything that
was chosen by looking at it. The checks on that clip show that the method can be made to work
there, not how it does on a view it has not seen.

**Routes against the hand labels.** Every vehicle in the T-junction clip was labelled by eye
from crops of its track, using turning-counts' accuracy check as the answer key: 15 complete
movements, the truck still turning at the end, and a car behind it. Each learned group of
tracks (routes, and groups too small to be routes) against the labels:

| Group | far → left | far → side | left → far | left → side | side → far | side → left (truck, unfinished) | partial |
|---|---|---|---|---|---|---|---|
| Route A | 10 | | | | | | |
| Route B | | 2 | | | | | |
| Route C | | | | | 1 | | 1 |
| single (#5) | | | 1 | | | | |
| single (#20) | | | | 1 | | | |
| single (#21) | | | | | | 1 | |

Every complete movement is in a group of its own movement (15 of 15), counting C as pure: its
second member is a car that appeared at the end of the clip and whose movement is unknown. Not
counting it, the purity is 14 of 15. The two movements with two or more vehicles (far → left,
far → side) each have their own route, and no group mixes opposite directions. Linking matters:
6 of the 15 movements are two tracker ids. Without linking, only 8 of 15 land in a pure group,
because their first halves form stub groups shared by A and B. At `routes.threshold: 0.04` the
two side-road movements and the partial car merge into one wide route (spread 62 px), and the
lane-shift test below drops to 0 of 10.

**Injected anomalies.** Trajectories of this clip were altered and scored against its routes:

| Injected | How | Flagged | With the right reason |
|---|---|---|---|
| reversed | every route member driven backwards | 14 / 14 | 14 `wrong_way` |
| spliced | first half of one complete track, a straight bridge, second half of another, for every pair whose result is a movement no route makes | 81 / 81 | 81 `off_route` |
| lane-shifted | every far → left track moved by the measured offset into the opposite lane (left → far) | 7 / 10 | 7 `off_route` |
| stopped 6 s | a 6-s stop at 30 %, 50 % and 70 % of every route member's path | 42 / 42 | 42 `stopped` |
| stopped 2 s (control) | as above, shorter than `stops.seconds` | 0 / 42 | - |
| none | the route members as they are | 0 / 14 | - |

The three lane-shifted tracks that were missed lie within 3 spreads of route A, because the
far lane is only a few pixels away on the far arm. Perspective squeezes the far part of the
view, and the distances are in pixels.

**Real flagged tracks**, with verdicts from looking at the frames:

| Clip | Flagged | Verdict |
|---|---|---|
| T-junction (default) | #5 at 5.7 s, #20 at 26.4 s, #21 at 34.6 s, all `off_route` | ordinary turns, each made once in the clip (left → far, left → side, the truck side → left). Unusual by this project's definition; false alarms in the everyday sense. |
| Motorway (vehicle-counting clip) | none of 24 | 4 routes, one per lane: towards the camera 10 and 6 objects, away 5 and 3. traffic-state counts 8, 5, 5 and 3 vehicles in those lanes (it counts vehicles crossing a line, this counts trajectories, so some differences are expected). By eye the routes are right. |
| Pedestrians (footfall-heatmap clip, `ground_point=bottom_center`) | 31 of 40 | about 21 are tracking artefacts: people sitting or standing behind benches, a ground point that jumps when a person is half hidden, id switches. About 10 are ordinary walkers away from the two main walkways. **None is truly odd: the method does not work on this scene** (below). |

**When is the route known?** A vehicle is assigned live, as soon as exactly one route fits its
path so far. On the T-junction its route is settled for good after a median of **75 % of its
path (5.0 s)**, at most 84 %. Routes A and B share their first half: a car from the far end
cannot be told apart until it passes the side road's mouth. On the motorway, where the lanes
are apart from the start, it is a median of 21 % (1.1 s).

## Limitations

- **The routes are as good as the trajectories.** Occlusion breaks tracks and moves ground
  points. Linking repairs the common case, but a wrong link would join two vehicles into one
  odd path.
- **Pedestrian scenes do not work.** People stand, sit, mill around and are hidden by benches
  and each other. On the footfall clip 31 of 40 trajectories are flagged and two of the four
  "routes" are artefacts. The method assumes traffic that flows along lanes.
- Distances are in pixels. Perspective makes a route near the camera look wider and one far
  away narrower, so the same threshold is looser close up and stricter far away. Neighbouring
  lanes far from the camera can merge, and a lane change there can go unflagged.
- A short clip has few examples of each route. With `min_objects: 2`, two odd tracks that
  happen to agree make a route, and a movement seen once is always unusual (see the weak form
  above).
- Routes that share a stretch cannot be told apart on that stretch: such vehicles stay grey
  (`?`) until they diverge.
- Stops are judged against how often the route's own members stopped at that point. With few
  members, a single queue makes stopping there normal. On the sample no stop reached 4 s: the
  waiting truck stood still for about 3.5 s by its ground point.
- A cut in the video looks like movement. In a test with the sample streamed in a loop over
  UDP (`--routes`, 15 s), two of the four flags were vehicles on either side of the loop's
  seam, joined into one track. The other two were the same as in the default run.
- Learning reads the video twice and keeps the objects in memory (about 6 MB per 40 s here), so
  it is for recordings. Use `--routes` for a camera or a stream.
- COCO has no "van" class: vans are reported as cars or trucks.

## Sample video

The clip of [turning-counts](../turning-counts/README.md#sample-video), reused unchanged:
[“Gau-Bischofsheim - Eine Minute an der L 415”](https://commons.wikimedia.org/wiki/File:Gau-Bischofsheim_-_Eine_Minute_an_der_L_415.webm)
by ManuelB701, via Wikimedia Commons, released into the public domain under
[CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/). Changes, made for turning-counts:
cut to 17-57 s, scaled to 720p, audio removed, re-encoded to H.264. The demo GIF, the routes
picture and the annotated outputs are derived from it.

The accuracy check also used two other projects' samples, unchanged; see their credits:
[vehicle-counting: Sample video](../vehicle-counting/README.md#sample-video) (CC BY 3.0) and
[footfall-heatmap: Sample video](../footfall-heatmap/README.md#sample-video) (CC BY 3.0).
Outputs made from a clip are adaptations of that clip and follow its licence.

## Licence notes

The code in this folder is AGPL-3.0, like the rest of the repository. The default model,
`yolo26n-seg.pt`, is downloaded from Ultralytics on first run and is not part of the
repository. Ultralytics publishes its pretrained models under AGPL-3.0 (or its Enterprise
licence). According to the
[Ultralytics segmentation docs](https://docs.ultralytics.com/tasks/segment/), the YOLO26
segmentation models are pretrained on the [COCO](https://cocodataset.org/) dataset. COCO's
[terms of use](https://cocodataset.org/#termsofuse) license the annotations under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). They state that the COCO Consortium
does not own the copyright of the images, whose use must abide by the Flickr Terms of Use.
Whether such terms reach weights trained on the data is not settled; check them for your use.
More in [Pretrained weights](../../README.md#pretrained-weights).
