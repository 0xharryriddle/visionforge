<sub>[visionforge](../../README.md) › Under the hood</sub>

# Re-identification linking

A tracker gives a person a **new id** when it loses them for a moment: behind a shelf, behind
another shopper, in a scrum. This project repairs that after the fact: when a track ends and
another starts soon after, nearby, and the **appearance** of the person (a re-identification
network) matches, the new id is linked to the old one ("#31 = #12"). Links form chains, chains
form people, and counts that depend on ids (visitors, dwell times) are measured before and after.

<p align="center"><img src="../../assets/reid-linking/demo.gif" alt="Re-identification linking demo"></p>

> [!IMPORTANT]
> **Research only.** The appearance encoder was trained on MSMT17, a dataset released for
> academic research only, with no commercial use (see [licence notes](#licence-notes)): use this
> project for research and demos, not in a product.

| On the sample | Checked against | Time, CPU / GPU | Model |
|---|---|---|---|
| 18 tracker ids → 15 people, with 3 appearance links | every link checked by eye: 3 of 3 right | 34 s / 14 s | `yolo26n-seg.pt` 6.7 MB + `yolo26n-reid.onnx` 9.9 MB |

**Pipeline:** instance segmentation (YOLO-seg, `person`) → ByteTrack, both exactly as the source
project runs them → the best crops of the first and last 1.5 s of every track, cut out with the
person's mask → the appearance encoder `yolo26n-reid.onnx` on those crops only → candidate
pairs (a track that ended, a track that started up to 2.5 s later near where the first one would
be) → three linkers compared: **none**, **motion only** (the rule of
[turning-counts](../turning-counts)) and **appearance + motion** (similarity ≥ 0.60), each a
one-to-one assignment → the video drawn again with the linked identities, and the dwell rule of
[zone-dwell-time](../zone-dwell-time) before and after.

**Contents:** [Quickstart](#quickstart) · [Interactive app](#interactive-app) · [Configuration](#configuration) · [How it works](#how-it-works) · [Measured](#measured-on-the-sample-videos) · [Limitations](#limitations) · [Sample videos](#sample-videos) · [Licence notes](#licence-notes)

This is **re-identification within one short clip, to repair tracks**. It does not recognise
anybody: there are no names and no identities, only "#12 again", within one video. It is not,
and must not be used as, a way to find a person across cameras or across days.

The samples are three other projects' clips, with their detector, tracker and (for
zone-dwell-time) zones copied into [`config.yaml`](config.yaml) with the place they come from.
Nothing is imported from another project folder. One file is new for this project: the
re-identification encoder, downloaded on first run (see [licence notes](#licence-notes) - read
them before using it for anything but a demo).

## Quickstart

From the repository root, after `pip install -e .` (see the [main README](../../README.md)):

```bash
python projects/reid-linking/run.py
```

This runs the default clip, the [zone-dwell-time](../zone-dwell-time) sample (a supermarket
entrance, 20 s), downloads `yolo26n-reid.onnx` (9.9 MB) into `weights/` the first time, and
writes to `outputs/reid-linking/`:

| File | Content |
|---|---|
| `zone-dwell-time_annotated.mp4` | every person in one colour that survives the break; labels `#12` or `#12 (#31)` (person, then tracker id when it differs); at each link a line from where the old track ended, a flashing ring and a tag `#31 = #12, 0.83` (new id = person, similarity) for 1.5 s; a panel with tracker ids, people and links so far |
| `zone-dwell-time_summary.json` | settings, encoder (input size, device, crops embedded, ms per crop), timing of both passes, people per linker, every link with its time, gap, distance and similarity, the similarity of linked and rejected candidates (summary and histogram), dwell per linker and zone |
| `zone-dwell-time_summary.csv` | one row per linker and zone: `linker,ids,people,links,zone,visitors,visits,median_dwell_s,mean_dwell_s,max_dwell_s,total_dwell_s` |
| `zone-dwell-time_links.csv` | one row per link of the motion and the appearance linker |
| `zone-dwell-time_candidates.csv` | every candidate pair: gap, distance, similarity, which gates it passes, which linker linked it |
| `zone-dwell-time_visits.csv` | every visit per linker: person, zone, the tracker ids it is made of, enter / exit time, dwell |
| `zone-dwell-time_similarity.png` | histogram of the similarity of the candidates inside the appearance gate, linked and rejected, with the threshold |
| `zone-dwell-time_links.jpg` | contact sheet: for every link, the crop the encoder saw on each side, the similarity, time and gap - for checking the links by eye |

Expected result on the sample (the same links and table on CPU and GPU):

```
linker      ids  people  links         zone  visitors  visits  median_dwell_s  mean_dwell_s  max_dwell_s  total_dwell_s
----------  ---  ------  -----  -----------  --------  ------  --------------  ------------  -----------  -------------
none         18      18      0     entrance         4       4             6.0           5.8          8.1           23.3
none         18      18      0  trolley bay         1       2             4.3           4.3          6.5            8.7
motion       18      13      5     entrance         4       4             6.0           5.8          8.1           23.3
motion       18      13      5  trolley bay         1       2             4.3           4.3          6.5            8.7
appearance   18      15      3     entrance         4       4             6.0           5.8          8.1           23.3
appearance   18      15      3  trolley bay         1       2             4.3           4.3          6.5            8.7
```

Reading it: the tracker used 18 ids. Appearance + motion made 3 links (18 ids → 15 people),
all three right by eye; motion alone made 5, of which 4 are wrong (see
[measured](#measured-on-the-sample-videos)). On this clip **no dwell figure changes**: the three
breaks happen behind the gates and shelves, outside both zones, so every visit was already
one track. The other two clips show the effect on time in view.

Other clips:

```bash
python projects/reid-linking/run.py --clip footfall-heatmap   # busy boulevard, many breaks
python projects/reid-linking/run.py --clip team-tracking      # rugby: the hard case, same kits
```

## Interactive app

```bash
python projects/reid-linking/app.py
```

Opens a Gradio app (http://127.0.0.1:7860; set `GRADIO_SERVER_PORT` for another port): pick a
sample clip or upload a video, set the similarity threshold, the longest break and the linker
drawn, and get the video, the links table, the before / after table and the files. Your own
video uses the chosen clip's detector and tracker settings, no zones (dwell = time in view), and
its links have been checked by nobody.

## Configuration

Everything lives in [`config.yaml`](config.yaml); the main keys:

| Key | Default | Meaning |
|---|---|---|
| `clip` | `zone-dwell-time` | entry of `clips` to run (`--clip`) |
| `clips.<name>` | three entries | per clip: `source`, `model`, `tracker`, `zones`, `dwell` copied from the source project; merged under the top-level keys |
| `reid.weights` | `yolo26n-reid.onnx` | the encoder, downloaded into `weights/` on first run |
| `reid.imgsz` | `224` | square input size (see [how it works](#how-it-works)); `null` = the file's metadata (448) |
| `reid.crop` | `mask` | `mask`: pixels outside the person's mask painted grey (`reid.fill`, 114); `box`: the plain box |
| `reid.device` | `auto` | GPU only with a CUDA build of ONNX Runtime; the plain `onnxruntime` package runs on CPU |
| `reid.batch` | `16` | crops per ONNX Runtime call |
| `selection.window_seconds` | `1.5` | the last / first 1.5 s of observations of a track describe the person at the break |
| `selection.frames` | `3` | crops per side, pooled (mean of unit vectors) |
| `selection.max_covered`, `min_confidence`, `border_margin` | `0.15`, `0.4`, `4` | a good crop: at most 15 % under other people's boxes, confidence ≥ 0.4, not touching the border |
| `link.linker` | `appearance` | the linker drawn in the video (`--linker`; all three are always measured) |
| `link.threshold` | `0.60` | appearance similarity a pair needs (`--threshold`) |
| `link.max_gap_seconds`, `max_distance` | `2.5`, `0.2` | appearance gate: break ≤ 2.5 s (`--max-gap`), new start ≤ 0.2 frame widths from where the old track would be |
| `link.motion_gap_seconds`, `motion_distance` | `1.5`, `0.1` | motion-only gate: turning-counts' `link_seconds` and `link_distance` |
| `link.min_track_frames` | `3` | shorter tracks take no part |
| `dwell.anchor`, `grace_seconds`, `min_dwell_seconds` | `bottom_center`, `1.0`, `1.0` | zone-dwell-time's visit rule |
| `flash_seconds` | `1.5` | how long the video shows a new link |
| `contact_sheet` | `true` | write `<clip>_links.jpg` |

Command-line flags override the file (`--source`, `--weights`, `--confidence`, `--device`,
`--max-frames`, `--set KEY=VALUE` from the shared `core.cli` flags, plus `--clip`,
`--threshold`, `--max-gap`, `--linker`). `--source` runs another video with the chosen clip's
detector and tracker and **no zones**:

```bash
python projects/reid-linking/run.py --clip footfall-heatmap --threshold 0.7
python projects/reid-linking/run.py --source my.mp4 --set "zones=[{name: door, points: [[0.1,0.5],[0.4,0.5],[0.4,0.9],[0.1,0.9]]}]"
```

## How it works

| Step | Where | What |
|---|---|---|
| Detection, tracking | [`pipeline.py`](pipeline.py) `analyse`, `core.models`, `core.tracking` | The source project's model and ByteTrack settings, unchanged. Boxes, ids and masks (cut to their box, bit-packed) are kept in memory for pass 2. |
| Crop selection | [`logic.py`](logic.py) `covered_fractions`, `crop_quality`, `CropSelector` | Per observation: covered = share of the box under other tracked people's boxes; good = covered < 0.15, confidence ≥ 0.4, not at the border; score = height × confidence × (1 − covered). Per track, the 3 best good crops of the first and of the last 1.5 s of observations (the least bad ones if none is good). Memory: one window per live track; tracks that can no longer continue are shrunk to their selection. |
| Embedding | [`reid_model.py`](reid_model.py) | Only the sides that take part in a candidate pair are embedded, in batches of 16. The crop is the box widened by 2 % + 10 px (Ultralytics' `save_one_box`), pixels outside the mask painted grey 114, BGR → RGB, ÷ 255, resized to 224 × 224 (bilinear, float32; no letterbox, no mean / std), as Ultralytics' own `ReID` does. A 512-number vector per crop; the 3 of a side are averaged as unit vectors. |
| Candidates | `logic.candidates` | Old track ended at frame *a*, new track started at *b*, 1 ≤ *b − a* ≤ 2.5 s; the new track's first box centre is within 0.2 frame widths of where the old one would be by then (its velocity over its last 5 observations, turning-counts' prediction). |
| Linkers | `logic.link_motion`, `link_appearance`, `assign` | **Motion only**: gap ≤ 1.5 s and distance ≤ 0.1 W (turning-counts' `link_seconds` and `link_distance`): as many links as possible, and among those the smallest total distance. **Appearance + motion**: gap ≤ 2.5 s, distance ≤ 0.2 W, cosine similarity ≥ 0.60: as many links as possible, and among those the largest total similarity. Both are one-to-one (Hungarian method, `scipy.optimize.linear_sum_assignment`): a track continues at most one track and is continued by at most one. |
| People | `logic.identities` | Chains of links: A → B → C are one person, labelled with the first id, A. |
| Dwell | `logic.visits`, `identity_samples`, `dwell_rows` | zone-dwell-time's rule (visit continues through gaps ≤ grace, reported if ≥ min dwell, dwell = exit − enter + 1 frames), per tracker id (none) and per person (motion, appearance). At a link whose two ends are in the same zone, the hidden frames count as inside: the person was there, behind something. With no zones, the zone is "in view". |
| Pass 2 | `pipeline.py` `start` / `process` / `finish` | `core.runner.run_pipeline` decodes the video again; every frame is drawn from the cache with the final identities; the CSVs, chart and contact sheet are written at the end. |

All decisions are in [`logic.py`](logic.py) and unit-tested on synthetic tracks and embeddings in
[`tests/test_reid_linking.py`](../../tests/test_reid_linking.py), with a fake encoder; the
pipeline is tested end to end on a synthetic video in which motion links the wrong person and
appearance the right one.

**Why two passes.** A link is known only when the new track has been seen for a while, but
`core.runner` writes each frame as it is processed. So pass 1 runs detection, tracking,
embedding and linking over the whole video, and pass 2 decodes it again and draws. Cost: the
video is decoded twice, and the masks of every frame are kept in memory (bit-packed, about
3 MB for the default clip, 7 MB for footfall); drawing (masks, H.264 encoding) is pass 2's share of the time. The
command prints both passes' times. It also means a webcam or stream cannot be processed (it is
refused with a message): record it first.

**Choices, measured** (on pairs labelled by eye, see below):

- *Mask cut, not the plain box.* At the break the box often holds a neighbour or a shelf; with
  the pixels outside the person's mask painted grey, the area under the ROC curve on the
  labelled footfall pairs (strict labels) rose from 0.77 to 0.87 at 448 px and from 0.86 to
  0.91 at 224 px.
- *The ends of the tracks, not the whole track.* Crops from the whole track separate worse
  (0.80 instead of 0.87): the person at the break is what matters, and tracks drift.
- *224 px, not the 448 of the file's metadata.* The ONNX input is dynamic; its metadata says
  `imgsz [448, 448]` and the Ultralytics docs list the encoders at 448, but Ultralytics'
  `ReID` reads only a static size from the file and otherwise uses 224. Measured: 224 with the
  mask cut separates the footfall pairs at least as well (AUC 0.91 vs 0.87; both 1.00 on
  zone-dwell-time) at about a third of the time per crop. This choice was made on the same
  labelled pairs that are reported below - say so, because it is a form of tuning.
- *Own ONNX Runtime session, not Ultralytics' encoder.* Ultralytics' ONNX backend calls
  `check_requirements("onnx")` (a pip install at run time; `onnx` is not a dependency here), and
  importing `ultralytics.trackers` runs `check_requirements("lap")`. Checked once (with
  auto-install off): Ultralytics' `ReID` and this wrapper give the same embedding - cosine
  ≥ 0.996, and 0.99999994 once the resize is done in float32, as here.

## Measured on the sample videos

### Default command

500 frames, 1280×720, 25 fps, `yolo26n-seg.pt` at `imgsz` 960 and `yolo26n-reid.onnx` at
224 px, the default command, both passes, end to end:

| Hardware | Time | Speed |
|---|---|---|
| CPU - Intel Core i5-14600K | 34 s | 14.9 fps |
| GPU - NVIDIA RTX 5070 Ti | 14 s | 35.2 fps |

Both were measured in one session that ran every demo of the repository back to back on a
nearly idle machine: the six demos with earlier idle-machine timings came out within 6 % of them.
zone-dwell-time's own single-pass run took 33 s and 14 s in that session; the second pass
(decoding again, drawing and encoding) is most of the difference.

The encoder runs on CPU in both cases (the repository's `onnxruntime` has no CUDA support). The
default run embeds **45 crops** of 12 tracks (of 18), at about 1.3 ms per crop on an idle CPU
(5.5 ms on a busy one; batches of 16, 224 px); at 448 px it is about 3 times slower. On the
busier footfall clip: 386 crops of 86 tracks, about 5 ms each on the busy machine.

The `500 frames in … s` line that `run.py` prints under the table (from `core.cli`) counts pass
2 only; the last line, `time`, gives both passes and the total used here.

CPU and GPU give the same links, people and dwell table. The similarities differ in the second
decimal (for example 0.85 / 0.83 for `#17 = #13`): the detector's boxes and masks differ
slightly between the two, so the crops do.

### Feasibility check: labelled pairs

Before building the project, candidate pairs were labelled by eye from frame strips around
each break: **all 17** candidates of zone-dwell-time (gap ≤ 3 s, ≤ 0.25 frame widths), and **78
of the 547** of footfall-heatmap (every pair the motion rule or tracker-comparison's break rule
would make, plus 24 random and near alternatives). Labels: same person, different, unclear
(left out). Footfall got two labellings: **strict**, by the frames at the break; and
**lenient**, made after looking at the last frames of every old track - in several pairs the
old track's last 2-6 frames have slid onto a bystander, and the pair is the right continuation
of the person who was tracked until then. The lenient labels change 5 pairs: 3 to same, and 2
away from same (one to different, one to unclear).

Precision and recall of "link if similarity ≥ threshold" on the labelled pairs (shipped
setting: mask cut, 224 px, 3 best crops of the last / first 1.5 s; no one-to-one step):

| Threshold | zone-dwell-time (3 same, 13 different) | footfall, lenient (12 same, 62 different) | footfall, strict (11 same, 64 different) |
|---|---|---|---|
| 0.45 | 3 right, 0 wrong: P 1.00, R 1.00 | 10 / 8: P 0.56, R 0.83 | 9 / 10: P 0.47, R 0.82 |
| 0.50 | 3 / 0: P 1.00, R 1.00 | 10 / 5: P 0.67, R 0.83 | 8 / 7: P 0.53, R 0.73 |
| 0.55 | 3 / 0: P 1.00, R 1.00 | 9 / 2: P 0.82, R 0.75 | 7 / 4: P 0.64, R 0.64 |
| **0.60** | **3 / 0: P 1.00, R 1.00** | **9 / 1: P 0.90, R 0.75** | 7 / 3: P 0.70, R 0.64 |
| 0.65 | 2 / 0: P 1.00, R 0.67 | 8 / 0: P 1.00, R 0.67 | 6 / 2: P 0.75, R 0.55 |
| 0.70 | 1 / 0: P 1.00, R 0.33 | 8 / 0: P 1.00, R 0.67 | 6 / 2: P 0.75, R 0.55 |
| 0.75 | 1 / 0: P 1.00, R 0.33 | 6 / 0: P 1.00, R 0.50 | 5 / 1: P 0.83, R 0.45 |

Motion only on the same pairs (turning-counts' rule, gap ≤ 1.5 s, ≤ 0.1 W, nearest): 8 right,
33 wrong on footfall (lenient; 8 / 34 strict); 1 right, 3 wrong on zone-dwell-time.

**The threshold was chosen on one clip and checked on the other.** Chosen on footfall (lenient):
0.60, the lowest threshold with precision ≥ 0.9; on zone-dwell-time, which played no part, 0.60
links 3 of 3 with no wrong link. The other way round, a threshold in the gap of
zone-dwell-time's pairs (0.43-0.65, midpoint 0.54) gives P 0.82, R 0.75 on footfall (lenient).

**The bar** - some threshold with ≥ 90 % precision while linking at least half of the true
continuations, and appearance + motion better than motion alone - is met on zone-dwell-time
and on footfall with the lenient labels. **With the strict labels it is not met on footfall**
(best: P 0.83 at R 0.45). The difference is exactly the tracker's own drift at the end of
tracks: the linker joins the right person, but the old track's last frames already show
someone else.

### Every link of the default threshold, checked by eye

Running the project (with the one-to-one step) and checking **every** link it made on the
contact sheet, on crops across each track's life, and where needed on frame strips:

| Clip | Appearance + motion | Motion only |
|---|---|---|
| zone-dwell-time | 3 links, **3 right** (`#11 = #10` woman with a teal bag behind a trolley, 0.7 s; `#12 = #9` man in a red jacket hidden behind another shopper, 1.6 s; `#17 = #13` woman hidden by a man in a dark jacket, 2.1 s) | 5 links, 1 right, **4 wrong** (`#4 = #2`, `#13 = #12`, `#15 = #13`, `#16 = #15`: a new person starting where someone else disappeared) |
| footfall-heatmap | 23 links: **23 right** at the break (lenient); **4 wrong** with the strict reading - `#51 = #45`, `#83 = #66`, `#57 = #35` (the old track's last frames on a bystander) and `#32 = #10` (the new track's first 0.7 s on another man before it settles on the woman) | 48 links: on the 32 that are labelled pairs, 6 right, 26 wrong |
| team-tracking | 13 links: 4 right (`#22 = #2` the ball carrier, `#42 = #28` the medic, `#34 = #29` number 9, `#15 = #3` the referee), **2 wrong** (`#24 = #0`: a red player standing up 6 frames after #0 went down in a tackle, elsewhere; `#38 = #24`: number 10 joined to another red player), 7 that cannot be checked (same kit, no number visible) | 13 links, not checked |

The linker never linked across kits on the rugby clip: the 12 candidate pairs whose two sides
wear different kits have similarities 0.05-0.48, all below the threshold. Within one kit (sorted by an automatic shirt-colour check: 33
pairs, including the referee and the medic with themselves) the similarities run from 0.03
to 0.78 with a median of 0.60, and different players of one team score as high as the same
player. **Appearance helps between teams and fails within one.** Use it on uniformed people
only with a much higher threshold, or not at all.

Wrong links are worse than missed ones: a wrong link merges two people's visits and moves one
person's dwell time onto another. That is why the threshold is where precision, not recall, is
high; the price is the missed continuations (on footfall, the labelled ones at 0.32, 0.39 and
0.52: heavily occluded crops on one side, or a side seen only from the back).

### What it does to the counts

| Clip | Tracker ids | People: motion only | People: appearance + motion | Dwell (median), none → motion → appearance |
|---|---|---|---|---|
| zone-dwell-time | 18 | 13 | 15 | unchanged in both zones (the breaks are outside the zones) |
| footfall-heatmap (in view) | 87 | 39 | 64 | 3.2 → 8.7 → 4.5 s; visitors ≥ 1 s 56 → 33 → 43 |
| team-tracking (in view) | 48 | 35 | 35 | 4.0 → 4.8 → 5.8 s |

On footfall, motion-only linking halves the number of people, mostly by wrong links (a
crowd, where the nearest new track is often somebody else), and inflates time in view; the
appearance linker removes about a quarter of the ids with links that are right at the break.

"People" is still not a count of persons: the tracker also **switches** within a track (on
footfall, track #2 starts on a man in a dark suit and ends on a woman in white; #40 starts on a
seated boy and ends on a walking woman), and linking carries such a track's mistake into its chain.
Linking repairs breaks; it cannot repair switches.

## Limitations

- **Same clothes.** Uniforms, team kits, staff in the same shirt, school groups: the encoder
  sees the clothes, and identical clothes look identical (see team-tracking).
- **Back and front.** A person seen from the back on one side and from the front on the other
  can score low; a different person in similar colours can score high (the wrong labelled
  footfall pair `#9` / `#59` scores 0.61; the one-to-one step dropped it only because `#54`,
  the right continuation of `#9`, scored 0.79).
- **Small and occluded crops.** Below roughly 60 px of height or with a neighbour in front,
  the crop is mostly someone else or blur; these sides are scored with their least bad crop and
  are the source of most misses.
- **Drift at the ends of tracks.** The tracker's last or first frames can be on another
  person; the selection takes the best crops of 1.5 s, which usually avoids them, but not
  always (the strict-label failures).
- **One short clip, one camera.** Lighting, pose and clothes are stable over 2.5 s; this says
  nothing about longer gaps, other cameras or other days, and it was not tested there.
- **Small labelled set.** 16 + 75 labelled pairs on two clips, labelled by one person; the
  precision figures have wide error bars. The threshold of 0.60 suits these two scenes; check
  the contact sheet before trusting another scene.
- **Training data with restricted terms** (below): the encoder's training set is
  academic-use-only, with no commercial use.
- **Offline only.** The whole video is needed before the first frame can be drawn.
- **Busy scenes.** Two links at the same moment draw their tags on top of each other (on the
  default clip at 14.4 s); the links CSV and the contact sheet have them all.

## Sample videos

All three clips are other projects' samples, used unchanged; see each project's credit and
licence:

- [zone-dwell-time: Sample video](../zone-dwell-time/README.md#sample-video) (CC BY 3.0) - the
  default clip; the demo GIF is derived from it.
- [footfall-heatmap: Sample video](../footfall-heatmap/README.md#sample-video) (CC BY 3.0)
- [team-tracking: Sample video](../team-tracking/README.md#sample-video) (CC BY-SA 4.0)

Annotated outputs and contact sheets of a clip are adaptations of that clip and follow its
licence (share-alike for team-tracking). The similarity chart contains no video content.

## Licence notes

- **The re-identification encoder `yolo26n-reid.onnx`** is downloaded from the Ultralytics
  assets release
  [v8.4.0](https://github.com/ultralytics/assets/releases/tag/v8.4.0) (the file was added to
  the release after it was published; the release notes do not mention it). Its embedded
  metadata says `license: AGPL-3.0` and `description: Ultralytics YOLO26n-reid-2psa model
  trained on ultralytics/cfg/datasets/MSMT17-v1.yaml`; its 1041 output classes match the 1041
  training identities of MSMT17. The [Ultralytics licence page](https://www.ultralytics.com/license)
  says Ultralytics YOLO trained models fall under AGPL-3.0 by default (an Enterprise licence is
  the alternative). The Ultralytics
  [tracking docs](https://docs.ultralytics.com/modes/track/) list the encoders but do not state
  their training data.
- **MSMT17, the training data, is not open.** Its
  [release agreement](https://www.pkuvmc.com/agreement/RELEASE_AGREEMENT-MSMT17.pdf) (Peking
  University's NELVT, reached from [the dataset page](https://www.pkuvmc.com/dataset/dataset.html),
  which asks for a signed agreement) makes the dataset available for academic purposes only,
  case by case, for scientific research only and not for any commercial purpose, with no
  redistribution, and keeps the copyright of the images. Whether that binds weights trained on
  it is **not stated** by Ultralytics or by the agreement. Treat the encoder as research-only
  until you have checked; this project downloads it for a demo and stores none of it.
- **Ultralytics YOLO** and `yolo26n-seg.pt` are **AGPL-3.0**, like the code of this
  repository; see the [main README](../../README.md#licence). The COCO-trained detector
  learned from COCO images, whose [terms of use](https://cocodataset.org/#termsofuse) say the
  COCO Consortium does not own their copyright and that their use must abide by the Flickr
  Terms of Use.
- **SciPy** (`linear_sum_assignment`) is BSD-licensed (its installed licence text); it is
  already installed as a dependency of `supervision`.
- No weights or videos are stored in this project.
