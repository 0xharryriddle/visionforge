<sub>[visionforge](../../README.md) › People and places</sub>

# Video search

Ask a video when something is in it: "bus", "trash can", "dog". The video is **indexed once** by
an open-vocabulary model that writes down everything it sees, under its own names; after that,
every question is **answered from the index in milliseconds, without the model**, as a list of
**moments** - the time segments in which the thing is visible, with the peak confidence, how
many at once, where in the picture, and the best frame.

<p align="center"><img src="../../assets/video-search/demo.gif" alt="Video search demo"></p>

| On the sample | Checked against | Time, CPU / GPU | Model |
|---|---|---|---|
| bus in 6 moments, trash can from 0:21, no dog | 9 queries on 3 clips labelled by eye first | 24 s / 13 s | `yoloe-26n-seg-pf.pt`, 16 MB |

**Pipeline:** open-vocabulary segmentation (YOLOE-26 nano prompt-free, one frame every 0.25 s)
→ boxes linked to the previous sampled frame → an index file → queries mapped onto vocabulary
names → moments, found in the index without the model ([`logic.py`](logic.py)).

**Contents:** [Quickstart](#quickstart) · [Interactive app](#interactive-app) · [Configuration](#configuration) · [How it works](#how-it-works) · [Measured](#measured-on-the-sample-video) · [Limitations](#limitations) · [Sample videos](#sample-videos) · [Licence notes](#licence-notes)

**What you can ask for.** The model is the prompt-free YOLOE-26 nano checkpoint, which knows a
**fixed vocabulary of 4,585 names** (the tag list of Recognize Anything Plus, RAM++:
[`vocabulary.txt`](vocabulary.txt)). A query must be one of those names, or a word this project
maps onto them: a plural ("buses"), a synonym or a word that is not in the vocabulary ("lorry",
"rucksack", "suitcase", "trash can"), or a broader term that stands for several names ("truck"
also finds "trailer truck" and "fire truck"; "vehicle" finds cars, trucks, buses, vans ...).
**It cannot search for arbitrary phrases, attributes or actions**: "red car", "person running" or
"man with a dog" are not understood (the first two get the suggestion "car" or "person"). Free
text would need YOLOE's text-prompt checkpoint and its MobileCLIP text encoder (a 254 MB download
and an extra package), which this repository does not depend on; see
[fruit-counting](../fruit-counting/README.md#how-it-works) for the two ways YOLOE can be
prompted.

**Kinds of objects, never a particular person.** The search finds kinds of things. It does not
identify anyone and must not be used to look for a particular person. The vocabulary contains
names that describe people by gender, age, ethnicity or nationality, religion, traditional dress,
appearance or skin colour ("woman", "child", "beard" ...). Those 87 names are on a deny-list in
[`logic.py`](logic.py) (`DENIED`): they are taken out of the model's vocabulary before indexing,
so they are never stored, and a query or `--list` never shows them. Asking for one answers
"describes people by ...; try 'person'".

## Quickstart

From the repository root, after `pip install -e .` (see the [main README](../../README.md)):

```bash
python projects/video-search/run.py
```

On first run this downloads one file, the prompt-free YOLOE-26 nano checkpoint
`yoloe-26n-seg-pf.pt` (16 MB), into `weights/`. Nothing else is downloaded or installed. The run
indexes the 29-second bus-stop clip of [queue-monitor](../queue-monitor) (people boarding a
shuttle bus, faces blurred) and then answers the four example queries of `config.yaml`:
`person`, `bus`, `trash can` and `dog`. The answers, from the output:

```
searching sample.mp4 (118 frames looked at, 29.4 s) at confidence >= 0.3
  'person': 1 moment(s), 29.4 s in all (searched: person, pedestrian, passenger, ...).
  'bus': 6 moment(s), 8.8 s in all (searched: bus, city bus, tour bus, decker bus, school bus, minibus).
  'trash can': 1 moment(s), 8.4 s in all (searched: waste container, bin, recycling bin, garbage).
  'dog': not found at confidence 0.30 (only weak or one-frame detections: French bulldog x1, bichon x1).
```

<details><summary>The whole output: the names in the index and every moment found</summary>

```
source  .../assets/queue-monitor/sample.mp4
model   yoloe-26n-seg-pf.pt on cuda:0, 4,498 names (87 left out: they describe people), one frame every 0.25 s
...
name                  frames  share_pct  first_s  last_s  peak_conf
--------------------  ------  ---------  -------  ------  ---------
person                   118      100.0      0.0   29.25       0.88
community                102       86.4      0.0   29.25       0.96
shelter                  101       85.6      0.0   28.75       0.85
...
waste container           34       28.8     21.0   29.25       0.82
...
bus                       22       18.6      0.0   28.25       0.83

353 frames in 6.9s (50.9 fps end to end)
...
index    141 KB (288 KB per minute of video), 4163 detections, 129 names

searching sample.mp4 (118 frames looked at, 29.4 s) at confidence >= 0.3
  'person': 1 moment(s), 29.4 s in all (searched: person, pedestrian, passenger, ...).
  'bus': 6 moment(s), 8.8 s in all (searched: bus, city bus, tour bus, decker bus, school bus, minibus).
  'trash can': 1 moment(s), 8.4 s in all (searched: waste container, bin, recycling bin, garbage).
  'dog': not found at confidence 0.30 (only weak or one-frame detections: French bulldog x1, bichon x1).

query      moment     status  start_s  end_s  duration_s  peak_conf  most_at_once   where  best_s                names
---------  ------  ---------  -------  -----  ----------  ---------  ------------  ------  ------  -------------------
person          1      found      0.0  29.42       29.42       0.88            14   right    18.0          person 1107
bus             1      found      0.0    2.5         2.5       0.81             1  centre     0.0                bus 5
bus             2      found      4.5    5.0         0.5        0.8             1  centre    4.75                bus 2
bus             3      found    14.25  15.25         1.0        0.8             1  centre   14.25                bus 2
bus             4      found     19.5  21.25        1.75       0.83             1   right    20.0                bus 5
bus             5      found    23.25  23.75         0.5       0.81             1  centre    23.5                bus 2
bus             6      found     26.0   28.5         2.5       0.82             1   right    26.5                bus 5
trash can       1      found     21.0  29.42        8.42       0.82             1    left    29.0   waste container 34
dog             -  not found

answered in 67 ms from the index (no model loaded)
```

</details>

The bus is there for the whole clip, but the model calls it "bus" in only a fifth of the frames
(see [Measured on the sample video](#measured-on-the-sample-video)), so the answer is six short
moments. That is exactly what `--list` is for: it shows that the same bus is mostly
"recreational vehicle", which you can then ask for as well.

The two stages can be run apart, and a search never loads the model:

```bash
python projects/video-search/run.py --index-only                         # index, no queries
python projects/video-search/run.py --search-only --list                 # what is in the index?
python projects/video-search/run.py --search-only -q bus -q "recreational vehicle"
python projects/video-search/run.py --search-only -q "trucks, lorry" --video full
python projects/video-search/run.py --source assets/turning-counts/sample.mp4 \
    --output-dir outputs/video-search-junction -q car -q truck -q van -q bicycle
```

Files written to `outputs/video-search/` (`sample` is the video's file name):

| File | Stage | Content |
|---|---|---|
| `sample_index.json` | index | the index: video size and fps, the sampled frames, and one row per detection `[frame, name, confidence x 1000, x0, y0, x1, y1, link]` |
| `sample_names.csv` | index | every name in the index, most frequent first: `name,frames,share_pct,first_s,last_s,peak_conf` (what `--list` prints) |
| `sample_annotated.mp4` | index | the indexing pass: every box the model gives, with its name, on the frames it looked at |
| `sample_summary.json`, `sample_summary.csv` | index | model, sampling, index size; the 15 most frequent names |
| `sample_moments.csv` | search | one row per moment: `query,moment,status,start_s,end_s,duration_s,peak_conf,most_at_once,where,best_s,names`; a query without moments gets one row with its status |
| `sample_search.json` | search | every query: status, message, the names searched, suggestions, the names seen, and every moment with its best frame and box |
| `sample_counts.csv` | search | per sampled frame (`time_s`), how many of each query's things are in view |
| `sample_contact_sheet.png` | search | the best frame of every moment, boxed and captioned |
| `sample_timeline.png` | search | one row per query: the moments, and a tick for every sampled frame with a hit |
| `sample_moments.mp4` | search | only the moments, boxed and captioned (`--video full`: the whole video, `sample_matches.mp4`; `--video none`: no video) |

![Contact sheet of the sample](../../assets/video-search/contact_sheet.png)

![Timeline of the sample](../../assets/video-search/timeline.png)

`status` is `found`, `not found` (the names exist but are not in this video, or only below the
threshold or on a single frame - an answer, not an error), `unknown` (no vocabulary name; the
message suggests the closest ones), `denied` (a name that describes people) or `empty index`.

## Interactive app

```bash
python projects/video-search/app.py
```

Opens a Gradio app (http://127.0.0.1:7860; set `GRADIO_SERVER_PORT` for another port). Pick a sample (six clips of other projects) or
upload a video, press **Index** once, then type queries as often as you like: beside the query box
is the list of what the model saw, most frequent first. Each search gives the moments table, the
contact sheet, the timeline, a result video (only the moments, the whole video, or none) and the
files. The **Model** menu offers the nano and small prompt-free checkpoints.

## Configuration

Everything lives in [`config.yaml`](config.yaml). The main keys:

| Key | Default | Meaning |
|---|---|---|
| `source` | `../../assets/queue-monitor/sample.mp4` | input video (relative to the config file) |
| `output_dir` | `../../outputs/video-search` | where results are written |
| `model.backend` | `yoloe-seg` | the open-vocabulary backend, [`core/models/yoloe_seg.py`](../../core/models/yoloe_seg.py) |
| `model.weights` | `yoloe-26n-seg-pf.pt` | `yoloe-26s-seg-pf.pt` is the larger prompt-free checkpoint |
| `model.classes` | `[]` | empty: the whole vocabulary minus the deny-list; a list indexes only those names. Each must be a name of the vocabulary (free text is refused) and denied names are dropped; `model.options.synonyms` is refused, since it would send prompts past the deny-list |
| `model.confidence` | `0.1` | lowest confidence stored in the index |
| `index.every_s` | `0.25` | the model looks at one frame every 0.25 s (every 3rd frame at 12 fps, every 8th at 30 fps) |
| `index.link_iou` | `0.3` | a box overlapping a box of the previous sampled frame by this much is linked to it (the same object) |
| `index.draw_confidence`, `index.max_draw_area` | `0.3`, `0.5` | what the indexing video draws: boxes covering more than half the frame are scene names ("community", "harbor") and are stored but not drawn |
| `search.queries` | `[person, bus, trash can, dog]` | example queries of the default command |
| `search.confidence` | `0.3` | hits below this are ignored (it can be lowered down to `model.confidence` without indexing again) |
| `search.gap_s` | `1.0` | hits closer than this are one moment |
| `search.min_hits` | `2` | a moment needs hits on at least 2 sampled frames |
| `search.follow_tracks` | `null` | opt-in, e.g. `0.2`: see "Following linked objects" below |
| `search.video` | `moments` | result video: `moments`, `full` or `none` |
| `search.pad_s`, `search.columns`, `search.list_limit` | `0.5`, `4`, `40` | video kept around each moment; contact-sheet columns; rows of `--list` |

Flags (on top of the shared `--source --output-dir --weights --confidence --device --max-frames
--show --set KEY=VALUE`; `--confidence` is the index's `model.confidence`):

| Flag | Meaning |
|---|---|
| `--query`, `-q` | what to look for; repeatable or comma-separated; replaces `search.queries` |
| `--index-only` / `--search-only` | run one stage; `--search-only` reads `<output-dir>/<video stem>_index.json` (or `--index PATH`) |
| `--list [N]` | print the names in the index, most frequent first |
| `--threshold` | `search.confidence` |
| `--video {none,moments,full}` | `search.video` |
| `--follow-tracks [SHARE]` | `search.follow_tracks` (0.2 when given without a value) |
| `--every` | `index.every_s` |

## How it works

| Step | Code | Notes |
|---|---|---|
| Sample | [`pipeline.py`](pipeline.py) | a `core.runner` pipeline; the model runs on one frame every `index.every_s`, the other frames show the last boxes |
| Detect | [`core/models/yoloe_seg.py`](../../core/models/yoloe_seg.py) | YOLOE-26 nano prompt-free with its whole vocabulary minus the deny-list (4,498 names) competing for every box; class-agnostic NMS and the backend's duplicate filter leave one name per object |
| Link | [`logic.py`](logic.py) `TrackLinker` | each box is linked to the box of the previous sampled frame it overlaps most (IoU >= 0.3), whatever their names: cheap, and enough to say "the same object, 0.25 s later" |
| Store | [`logic.py`](logic.py) `VideoIndex` | the `finish` hook writes `<stem>_index.json` |
| Map the query | [`logic.py`](logic.py) `map_query` | lower case, articles dropped; denied names refused; exact name, else a singular ("buses", "people", "trash cans"), each expanded through `SYNONYMS` (recursively: "vehicle" -> "car" -> "suv"); otherwise "unknown" with suggestions: names inside the query ("red car" -> "car") and names spelled like it ("umbrela" -> "umbrella") |
| Moments | [`logic.py`](logic.py) `find_moments` | every detection of a searched name at `search.confidence` or more is a hit; a hit on a sampled frame stands for the time up to the next sampled frame; hits less than `gap_s` apart are one moment (a name that flickers off for a frame or two does not split it); moments with fewer than `min_hits` sampled frames are dropped |
| Describe | [`logic.py`](logic.py) | peak confidence, most at once (hits on one sampled frame), distinct linked objects, the names that matched, and the **best frame**: the hit with the highest confidence x size (sqrt of the box's share of the frame / 5 %, capped at 1) x 0.7 if the box touches the frame's edge; "where" is the third of the picture its centre is in. Moments are ranked by peak confidence x sqrt(sampled frames with a hit) |
| Answer | [`logic.py`](logic.py) `search`, [`results.py`](results.py) | `found` / `not found` / `unknown` / `denied` / `empty index`, with a sentence; then the CSV, JSON, contact sheet, timeline and result video |
| Draw | [`report.py`](report.py) | OpenCV only |

**The synonym table** (`SYNONYMS` in `logic.py`, 63 entries) was written from the
vocabulary, not from the clips: for each common kind of thing, the vocabulary names that are the
same thing or a kind of it, and words people use that are not in the vocabulary. It is needed
because the vocabulary splits one object over near-synonyms and the model gives every box only
its single best name: on the junction clip, cars come back as "car", "suv", "family car" and
"ford"; the orange tipper truck as "truck", "fire truck" and "land vehicle". The table keeps to
what things *are*: it does not add the model's mistakes ("ambulance" for a white van,
"recreational vehicle" for the bus) to the queries, so those show up as missed time, not as
quietly widened answers. Tests check that every entry points at real vocabulary names and never
at a denied one.

**The deny-list** (`DENIED`, 87 names, each with its reason; all 87 are names of the real
vocabulary, which a test checks against `vocabulary.txt`):

| Reason | Names |
|---|---|
| gender | man, woman, boy, girl, mr, dude, businessman, business woman, fashion girl, flower girl, mother, father, daughter, grandfather, grandmother, bride, groom, bridesmaid, king, queen, prince, princess, duchess, maid, geisha |
| age | baby, newborn, toddler, child, child actor, teenager, youth, adult, senior, grandparent |
| ethnicity or nationality | French, caribbean, tribe, afro |
| religion | monk, nun, bishop, pope, preacher, prophet, pilgrim, disciple, religion, religious, prayer, worship, headscarf, veil, skullcap |
| traditional dress | sari, kimono, cheongsam, hanfu, kilt, sombrero |
| appearance | beard, bangs, braid, brunette, freckle, hair color, hairstyle, haircut, long hair, short hair, pigtail, ponytail, shirtless, tattoo, scar, wrinkle, skin, beautiful, beauty, stunning, bodybuilder |
| skin colour | black, white, brown, yellow, red, tan |

Names of occupations and roles ("worker", "police", "tourist", "fireman", "cowboy") are kept:
they describe what someone does, not who they are. Things such as "wheelchair" and "baby
carriage" are objects and are kept. The colour words go because "black", "white" and so on are
also skin-colour words; colours are not searchable anyway. "French" is denied as a bare name;
"French fries" and "French bulldog" are not.

**Following linked objects (opt-in).** The bus of the sample is one object, linked from frame to
frame, but named "bus" on only a fifth of them. With `--follow-tracks 0.2`, a linked object
whose detections carry a searched name at least 20 % of the time counts as a hit on all its
frames, whatever it was called there. This was added *after* the feasibility gate below and its
share was chosen on the gate clips, so it is not the default; what it changes there is in the
table below.

**Searching never loads the model.** `logic.py` imports only the standard library, `report.py`
and `results.py` OpenCV and numpy, and `pipeline.py` imports the model, torch and supervision
only when a pipeline is built (a test checks that importing the search side leaves `torch`,
`ultralytics` and `supervision` unloaded). `--search-only` on the sample answers the four queries in 20-70 ms
once Python has started; the whole command took 4-12 s on this (busy) machine, most of it
starting Python and writing the pictures and the moments video (`--video none` skips the video).

## Measured on the sample video

353 frames, 1280x720, 12 fps (29.4 s), the model on 118 of them (one every 0.25 s),
`yoloe-26n-seg-pf.pt`. Time and speed of the indexing pass, as the runner prints them (decode +
inference + drawing + H.264 encode of the indexing video):

| Hardware | Time | Speed |
|---|---|---|
| CPU - Intel Core i5-14600K | 19 s | 18.3 fps |
| GPU - NVIDIA RTX 5070 Ti | 7 s | 50.9 fps |

Both were measured in one session that ran every demo of the repository back to back on a
nearly idle machine: the six demos with earlier idle-machine timings came out within 6 % of them.
The whole default command, indexing plus the four searches and their files, took 24 s on
the CPU and 13 s on the GPU. The two runs give the same answers: the same moments table and
the same names list (a few low-confidence boxes round differently).

**Index size and cost per minute of video.** The index is 288 KB per minute of video for the
crowded bus stop (4,163 detections, 129 names), 202 KB for the station and 88 KB for the junction
(fewer things in view). In the idle session above, indexing took about 14 s per minute of the
bus-stop video (12 fps) on the GPU and about 39 s on the CPU. Earlier runs on a busy GPU took
about 56 s per minute of the bus-stop video and 61 s per minute of the 30 fps junction video at
the same 4 samples per second, and a very busy CPU 22.5 min per minute of the bus-stop video. Scoring the whole 4,585-name vocabulary costs: the same nano checkpoint
restricted to one class took 0.31 s per CPU inference at best, against 0.76 s for the full
vocabulary. Searching does not grow with the video beyond reading the index.

### Feasibility gate: does it find things, and only those?

Before this project was written, the model was run over three of the repository's clips and nine
queries were chosen and labelled **before** scoring: for six things that are clearly there, the
seconds in which each is visible were written down by eye from one frame per second; three
plausible things that are not there were added to see whether anything comes back. A returned
moment counts as right when most of the seconds it covers show the thing (and its best frame was
checked by eye); recall is the share of the visible seconds covered by a moment. Default
settings, numbers from the final index files:

| Clip | Query | Seen by eye | Moments returned | Precision | Recall | What happens |
|---|---|---|---|---|---|---|
| turning-counts (40 s) | car | 0-27 s, 38-39 s (distant cars included) | 4 | 3/4 | 29/30 | the third moment, 32.8-33.6 s, is a white panel van called "car" |
| turning-counts | truck | 29-39 s (orange tipper truck) | 2 | 2/2 | 7/11 | the truck is "fire truck", "truck" and "land vehicle" in turn; 30-33 s it is only "land vehicle", which "truck" does not include |
| turning-counts | van | 8-11 s (white VW Caddy), 33-39 s (white panel van) | 0 | - | 0/11 | **fails**: the Caddy is "suv" or "car", the panel van "ambulance"; "van" itself only on 2 frames |
| queue-monitor (29.4 s) | bus | 0-29 s | 6 | 6/6 | 10/30 | the bus is "recreational vehicle" or "butchers shop" on four frames in five |
| queue-monitor | trash can | 21-29 s (green bin, hidden by the crowd before) | 1 | 1/1 | 9/9 | as "waste container" |
| platform-safety (40 s) | train | 0-39 s | 1 | 1/1 | 40/40 | |
| turning-counts | bicycle (absent) | - | 0 | | | nothing |
| queue-monitor | dog (absent) | - | 0 | | | "not found": two single-frame dog names below the threshold |
| platform-safety | bus (absent) | - | 1 | 0/1 | | **false**: 6.7-9.9 s, a commuter train arriving on the far track is "bus" |

**Result:** over the six present queries, 13 of 14 returned moments are right (**93 %
precision**) and they cover 95 of 131 visible seconds (**73 % recall**); one query fails (van:
nothing returned); two of the three absent queries return nothing. The bar set beforehand
(precision >= 80 %, recall >= 60 %, at most one present query failing, at least two absent
queries empty) is met. Before scoring, "suitcase" on the station clip and "backpack" at the bus
stop were dropped because they could not be labelled reliably by eye (no suitcase is clearly
visible; the backpacks are small and hidden in the crowd); "van" and "trash can" replaced them.

The result hardly depends on the settings (measured on the probe runs that preceded the
project, the same model with no deny-list): sampling every 0.1, 0.2, 0.3, 0.5 or 1 s gives
93-100 % precision and 69-74 % recall, and a search threshold anywhere from 0.2 to 0.4 gives the
same moments (they are made of the model's confident boxes). `every_s: 0.25` was chosen because
the quality is flat down to 0.3 s and drops slightly at 0.5 s while the moments' edges stay
within a quarter of a second. Neither the threshold nor the gap was changed after the gate.

With `--follow-tracks 0.2` (added after the gate, see above): precision 10/11, recall 107/131
(82 %); the truck becomes one moment covering all 11 seconds and the bus 18 of 30 seconds, while
the van and the station's false "bus" are unchanged. The larger `yoloe-26s-seg-pf.pt`
(`--weights yoloe-26s-seg-pf.pt`, measured after the gate, not the default): precision 11/12,
**recall 116/131 (89 %)**, no present query failing and all three absent queries empty - it
names the vans "van" (7 of 11 s) and the bus "bus" far more often (19 of 30 s), and sees no bus
at the station; the junction's white van is still "car" for one moment. It took 50 s instead of
27 s to index the bus-stop clip on the (busy) GPU and 0.90 s against 0.76 s per CPU inference at
best.

The gate's contact sheets and timelines are not in the repository; they are reproduced by
indexing the three clips and searching with the queries above.

### What the model sees, by eye

The prompt-free vocabulary mixes object names with scene words, and the model uses both:
whole-frame boxes named "community", "shelter", "mulch", "earthquake" or "butchers shop" are
among the most frequent names on the sample. They are stored (someone may want "harbor") but are
not drawn on the indexing video, and they rarely get in the way of an object query. Ordinary
objects are found well: every person is "person" (the model hardly ever uses the denied names:
on the three gate clips, probed without the deny-list, it gave "French" on 129 frames of the
station clip and "senior", "afro" and "tribe" once or twice, nothing else), the bin
is "waste container" whenever it is in view, the trains are "train". Naming is the weak part:
the bus is "bus" on 22 of 118 frames, "recreational vehicle" on 63; vans are "suv" or
"ambulance"; the road signs at the junction are "flag", "traffic sign" or "stop sign".

## Limitations

- **A fixed vocabulary, one name per box.** Only the 4,585 names (and the words mapped onto
  them) can be searched; no attributes ("red"), actions ("running") or relations ("person
  next to a bus"). Every box carries only the model's single best name, so a thing the model
  prefers to call something else is missed: check `--list` and ask for that name as well.
- **Names are often wrong in a consistent way** (the bus as "recreational vehicle", white vans
  as "ambulance" or "suv"). The moments are only as good
  as the model's naming; the contact sheet is there to check them.
- **Absent things are not always absent**: a commuter train seen head-on was "bus" for 3 s.
- **Sampling** at 0.25 s misses things visible for less than about half a second
  (`min_hits: 2`); lower `index.every_s` (more cost) or `search.min_hits` (more flicker).
- **The link between frames** is a greedy IoU match with the previous sampled frame only; it
  breaks when an object is missed for one sample or two boxes overlap, so "objects linked"
  overcounts, and `--follow-tracks` can only follow an object as far as its links hold.
- **Scene names** (whole-frame boxes) are searched like objects: "harbor" may "find" a car
  park. They are stored because they cannot be told apart from big objects by name alone.
- **The index is per video**; there is no search across many videos at once.
- The synonym table is small and English only; a word it does not know is "unknown" even when
  a near-synonym is in the vocabulary (the suggestions usually show it).

## Sample videos

All clips are other projects' samples, used unchanged; see each project's credit and licence:

- [queue-monitor: Sample video](../queue-monitor/README.md#sample-video) (U.S. National Park
  Service, public domain per the NPS b-roll page; faces blurred by that project) - the default
  clip; the demo GIF, the contact sheet and the timeline are derived from it. No NPS endorsement
  is implied.
- [turning-counts: Sample video](../turning-counts/README.md#sample-video) (CC0 1.0) - gate clip.
- [platform-safety: Sample video](../platform-safety/README.md#sample-video) (CC BY 3.0) - gate
  clip.
- The app also offers [zone-dwell-time](../zone-dwell-time/README.md#sample-video) (CC BY 3.0),
  [wildlife-monitor](../wildlife-monitor/README.md#sample-video) (public domain, U.S. Fish and
  Wildlife Service) and [footfall-heatmap](../footfall-heatmap/README.md#sample-video)
  (CC BY 3.0).

Annotated outputs of a clip are adaptations of that clip and follow its licence.

## Licence notes

The code is AGPL-3.0 like the rest of the repository, and Ultralytics publishes the YOLOE
checkpoints under AGPL-3.0 too. According to the
[Ultralytics YOLOE documentation](https://docs.ultralytics.com/models/yoloe/) (checked December
2026), the open-vocabulary YOLOE checkpoints are trained on Objects365v1, GQA and Flickr30k; a
prompt-free checkpoint starts from the trained text-prompt model and updates one module; and its
built-in 4,585-name vocabulary is the tag set used by Recognize Anything Plus (RAM++). The page
gives no separate training data for YOLOE-26 and states no licence for the training data. Two of
those datasets restrict their images: the
[Flickr30k Entities project](https://github.com/BryanPlummer/flickr30k_entities) provides the
images only "for non-commercial research and/or educational purposes", and the
[Objects365 download page](https://www.objects365.org/download.html) says the dataset is
"available for the academic purpose only". Whether such terms reach weights trained on the data
is not settled; check them before any commercial use. See also
[Pretrained weights](../../README.md#pretrained-weights) in the main README.

[`vocabulary.txt`](vocabulary.txt) is the checkpoint's list of class names, written out from
`YOLOE("yoloe-26n-seg-pf.pt").names` so that a search can map and suggest words without loading
the model. It is the RAM++ tag list, which the
[recognize-anything](https://github.com/xinyu1205/recognize-anything) repository publishes under
the Apache-2.0 licence.
