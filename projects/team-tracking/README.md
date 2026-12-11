<sub>[visionforge](../../README.md) › Safety, sport and camera operations</sub>

# Team tracking

Track every player in a team-sport video and tell the two teams apart by kit colour, without any
training or configured colours, then show where each team played.

<p align="center"><img src="../../assets/team-tracking/demo.gif" alt="Team tracking demo"></p>

| On the sample | Checked against | Time, CPU / GPU | Model |
|---|---|---|---|
| 92 of 96 checked people on the right team | 8 frames by eye; 35 hand-labelled tracks | 46 s / 19 s | `yolo26n-seg.pt`, 6.7 MB |

**Pipeline:** instance segmentation (YOLO-seg, `person`) → multi-object tracking (ByteTrack) →
shirt colour of each player from the pixels **inside its mask** (CIE Lab, grass removed) →
two-kit k-means fitted on the first seconds → per-track majority vote. People far from both kits
(referees, stewards, spectators) become **other**. Team **A** is always the lighter kit.

**Contents:** [Quickstart](#quickstart) · [Interactive app](#interactive-app) · [Configuration](#configuration) · [How it works](#how-it-works) · [Measured](#measured-on-the-sample-video) · [Limitations](#limitations) · [Sample video](#sample-video) · [Licence notes](#licence-notes)

## Quickstart

From the repository root, after `pip install -e .` (see the [main README](../../README.md)):

```bash
python projects/team-tracking/run.py
```

This processes the bundled 18-second rugby sevens sample, downloading the model weights on first
run, and writes to `outputs/team-tracking/`:

| File | Content |
|---|---|
| `sample_annotated.mp4` | masks and `#id A` / `#id B` / `#id other` labels coloured by team, and a live panel with the number of each team in view |
| `sample_summary.json` | the two learned kit colours, players tracked / mean / peak in view per team, tracks whose team vote changed, identity switches, and every track with its votes |
| `sample_summary.csv` | one row per team: `team,kit,kit_hex,players_tracked,mean_in_view,peak_in_view` |
| `sample_positions.png` | for coaches: one map per team, heat = where the team spent its time, dot = average position of each player |

Expected result on the sample (GPU shown). The CPU gives the same kits and the same team for
every track. The only differences are `mean_in_view` of 5.65 instead of 5.64 for B, because
detection differs in a few frames, and two late tracks numbered the other way round.

```
team    kit  kit_hex  players_tracked  mean_in_view  peak_in_view
-----  ----  -------  ---------------  ------------  ------------
A      blue  #4482c3               20          4.14             7
B       red  #a16179               16          5.64             7
other     -        -               10          1.93             5
```

`players_tracked` counts **tracker identities** that were on screen for at least 1 s, not
people: a player who leaves the frame and comes back, or who is hidden in a ruck, gets a new id.
At most 7 players per side are on the pitch, which `peak_in_view` matches. `kit_hex` is the
measured shirt colour (sunlit and shaded pixels together), so it looks duller than the kit.

## Interactive app

```bash
python projects/team-tracking/app.py
```

Opens a Gradio app (http://127.0.0.1:7860, or the port in `GRADIO_SERVER_PORT`): upload a video
or click the sample, optionally change how long the kits are learned, the "other" threshold, the
grass filter, the model and its input size, then get the annotated video, the position map, the
per-team table and the JSON/CSV/PNG files.

## Configuration

Everything lives in [`config.yaml`](config.yaml); the main keys:

| Key | Default | Meaning |
|---|---|---|
| `source` | `../../assets/team-tracking/sample.mp4` | input video (relative to the config file); a webcam index or stream URL also works |
| `output_dir` | `../../outputs/team-tracking` | where results are written |
| `model.weights` | `yolo26n-seg.pt` | checkpoint; `yolo26s-seg.pt`, `yolo26m-seg.pt` … trade speed for accuracy |
| `model.imgsz` | `960` | inference size; raised from 640 because players far away are small |
| `model.confidence` | `0.25` | detection threshold |
| `teams.fit_seconds` | `3.0` | the kit colours are learned on this first part of the video, then fixed |
| `teams.band` | `[0.15, 0.5]` | the shirt: this vertical band of the box (from the top), inside the mask |
| `teams.drop_green` | `true` | ignore grass-coloured pixels; **set `false` if a team wears green** |
| `teams.lightness_weight` | `0.5` | below 1, sun and shade on the same kit stay close |
| `teams.outlier_factor` | `3.5` | farther than this × a kit's spread from both kits → `other` |
| `teams.min_share` | `0.2` | a colour cluster smaller than this share is not a team (it is set aside as `other`) |
| `teams.switch_seconds` | `1.0` | this long of votes (80 %) for another team = the tracker moved the id onto another person |
| `teams.min_track_seconds` | `1.0` | shorter tracks are not counted as players |
| `positions.sigma` | `0.025` | spread of each footprint on the map, as a fraction of the frame height |
| `tracker.*`, `annotation.*` | | ByteTrack settings; masks / boxes / labels |

Command-line flags override the file:

```bash
python projects/team-tracking/run.py \
    --source my_match.mp4 \
    --fit-seconds 5 \
    --imgsz 1280 \
    --model yolo26s-seg.pt \
    --device cpu \
    --set teams.drop_green=false          # any other config key
```

Run `python projects/team-tracking/run.py --help` for the full list.

## How it works

| Step | Code | Notes |
|---|---|---|
| Segment | [`core/models/yolo_seg.py`](../../core/models/yolo_seg.py) | YOLO26-seg pretrained on COCO, `person` only, at `imgsz` 960. |
| Track | [`core/tracking.py`](../../core/tracking.py) | ByteTrack. |
| Kit colour | [`logic.py`](logic.py) `colour_feature` | Shirt band of the mask → CIE Lab → grass removed by hue angle (112-175°, so yellow kits survive) → median of the more saturated half of the pixels (skin, white numbers and shadow fall in the other half). Lightness is down-weighted. |
| Two kits | `fit_teams` | k-means (numpy, k-means++ seeding, 8 restarts, fixed seed) on all features of the first `fit_seconds`. A cluster with less than 20 % of the samples (a referee in a loud colour) is set aside and the fit repeated. Each kit's spread is the median distance of its members after trimming. |
| Other | `TeamModel.assign` | farther than `outlier_factor` × spread from the nearest kit → `other`. Distance *beyond* a kit, away from the other kit (a red shirt in full sun is redder than the red centre), does not count. |
| One team per track | `TeamVoter`, `TeamAssigner` | majority vote of the per-frame labels; ties keep the previous team. During the warm-up the kits are refitted about 6 times a second and all votes recast, so the video is coloured from the first frame ("learning kits" in the panel). The kits are fixed at the end of `fit_seconds` once 40 features of at least 4 tracks were seen; with fewer people, at the latest after 3 × `fit_seconds`. When one second of votes says another team, the tracker has switched the id onto another person: the track restarts, and both people are counted. |
| Map | `PositionMap`, `tint` | feet positions per team on a ¼-resolution grid, weighted by time, blurred, painted over the median background. |

All decisions are in [`logic.py`](logic.py), which has no model dependency and is unit-tested
(red vs blue on grass, a yellow or black referee becomes `other`, a majority survives wrong frames,
an identity switch restarts a track, team names do not depend on cluster order or seed). Time is
counted from frame-index differences, so the in-view and map weights stay right when frames are
dropped (live sources).

**Ball tracking** is not included: the ball is tiny at this distance and COCO's `sports ball` is
unreliable on the nano model. It would be a separate detector.

## Measured on the sample video

540 frames, 1280×720, 30 fps, `yolo26n-seg.pt` at `imgsz` 960, the default command end to end (decode + inference +
tracking + colour features + drawing + H.264 encode):

| Hardware | Time | Speed |
|---|---|---|
| CPU - Intel Core i5-14600K | 46 s | 11.7 fps |
| GPU - NVIDIA RTX 5070 Ti | 19 s | 29.1 fps |

Both were measured in one session that ran every demo of the repository back to back on a
nearly idle machine: the six demos with earlier idle-machine timings came out within 6 % of them.

**Accuracy, by eye**, on 8 frames spread over the clip (0.9 s … 17.1 s), with boxes drawn instead
of masks. Rows are what the person is, columns what the pipeline shows:

| truth \ shown | A (blue) | B (red) | other |
|---|---|---|---|
| sky-blue player, 33 | **32** | 0 | 1 |
| red player, 48 | 1 | **46** | 1 |
| referee / touch judge / steward, 15 | 1 | 0 | **14** |

92 of 96 visible, separately detected people are right (96 %). The four errors: the referee during
the first second, while the kits are still being learned (shown as A); a red player inside a ruck
whose mask also covered other players (other); a red player who got the id of a blue player just
before (A, corrected 1 s later by the switch rule); a blue player lying flat on the grass
(other). There are no goalkeepers in rugby sevens. The referee and touch judges (white shirt,
black shorts) and the steward in a yellow vest are `other` once the kits are fixed. Players who
overlap in a ruck are often one mask: that mask votes for whichever kit dominates its shirt band
or, if mixed, `other`; players fully hidden in the ruck are not counted.

Track by track, against a hand-labelled set of 35 long tracks: all 15 blue and 11 red tracks get
the right team; 7 of 9 official/steward tracks are `other`, and the other two are ids that the
tracker moved from the referee onto a red player, which the pipeline detects (the referee part is
`other`, the red part `B`).

## Limitations

- **Rucks, scrums and tackles.** Overlapping players merge into one mask and get one (often
  `other`) label, and the tracker swaps ids there. The switch rule repairs the team within a
  second, but `players_tracked` is a count of ids, not of people.
- **A white referee next to a light kit.** Here the referee is closer to the sky-blue kit than to
  the red one; with a white kit he would need a different shirt colour to be told apart.
- **Spectators, stewards and substitutes** near the touchline are detected too. A steward in a
  yellow vest is `other`; a spectator in a team's colours would be counted for that team.
- **Green kits** are partly removed with the grass: set `teams.drop_green: false`.
- **Moving camera.** The sample camera pans and zooms, so the position map is in image
  coordinates and only roughly shows the field (left / right, near / far). A true pitch map needs
  a homography per frame.
- The kits must both be on screen during the first `fit_seconds`.
- Speed is bounded by full-resolution masks, per-player colour work and video encoding, not only
  by the network.

## Sample video

[“2024 World Rugby Sevens Challenger Montevideo - Men's Sunday V1”](https://commons.wikimedia.org/wiki/File:2024_World_Rugby_Sevens_Challenger_Montevideo_-_Men%27s_Sunday_V1.webm)
by NaBUru38 (own work), via Wikimedia Commons, licensed
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The file page does not name the
match; its Commons categories are the Uruguay and Chile national sevens teams, which fits the
sky-blue and red kits. Changes: the Commons 720p transcode was trimmed to the first 18 seconds, audio removed,
re-encoded to H.264 (`python -m core.media clip … --start 0 --duration 18 --height 720`). The
sample, the demo GIF and the annotated outputs are derived from it and are shared under the same
licence.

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
See also [Pretrained weights](../../README.md#pretrained-weights) in the main README.
