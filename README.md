<h1 align="center">visionforge</h1>

<p align="center">
  <b>36 computer-vision demos. One command each. Every result checked against the footage.</b>
</p>

<p align="center">
  <a href=".github/workflows/tests.yml"><img src="https://github.com/linhlln1104/visionforge/actions/workflows/tests.yml/badge.svg" alt="tests"></a>
  <img src="assets/readme/badge-python.svg" alt="python 3.11 to 3.13">
  <img src="assets/readme/badge-device.svg" alt="runs on CPU or GPU">
  <img src="assets/readme/badge-demos.svg" alt="36 demos">
  <a href="#licence"><img src="assets/readme/badge-licence.svg" alt="licence AGPL-3.0"></a>
</p>

<p align="center">
  <img src="assets/readme/hero.gif" width="100%" alt="Eight of the demos running on their sample videos: aerial counting, fruit counting, scene parsing, team tracking, parking occupancy, livestock counting, depth distance and privacy blur">
</p>

<p align="center">
  <a href="#quickstart">Quickstart</a> ·
  <a href="#the-demos">The demos</a> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="#development">Development</a> ·
  <a href="#licence">Licence</a>
</p>

Small, self-contained demos for traffic, retail, farms, wildlife, industry, logistics, sport,
privacy, cities, aerial survey, safety, camera operations and video search, plus four tools that
test the models and trackers themselves - all on one shared core. Each one runs with a single
command on a bundled, openly licensed sample video, on CPU or GPU, and writes an annotated video,
a JSON summary and CSV tables.

## Why it is worth a look

- **Measured, not just shown.** Every project README checks its output against the footage -
  counts by eye, hand labels, known distances - and says where the small default model gets it
  wrong.
- **Runs anywhere.** Nano models by default, a bigger one only where the README shows nano falls
  short; most demos take under a minute and a half on a desktop CPU. A webcam or a stream works in place of the sample.
- **One core, thin projects.** Every demo is a short pipeline over the same model interface,
  tracker, counting rules, video writer, CLI and Gradio app. `python -m core.new` starts a new one.
- **Tested without a model.** The decision logic of every project is unit-tested on synthetic
  tracks and videos, and CI runs the tests on Linux and Windows, Python 3.11 to 3.13.
- **Honest about the limits.** Each README has a Limitations section, and the licences of the
  pretrained weights are spelled out below.

## The demos

Each tile is cut from that project's real output on its sample; click it for the full README,
with the command, the measured accuracy and the timings.

### Traffic and roads

<table>
<tr>
<td width="33%" valign="top">
<a href="projects/vehicle-counting"><img src="assets/vehicle-counting/thumb.gif" width="288" alt="vehicle-counting demo"></a><br>
<b><a href="projects/vehicle-counting">vehicle-counting</a></b><br>
<sub>Counts each vehicle once at a line, by class and direction.<br>Sample: <b>13 in / 8 out, each checked by eye</b></sub>
</td>
<td width="33%" valign="top">
<a href="projects/parking-occupancy"><img src="assets/parking-occupancy/thumb.gif" width="288" alt="parking-occupancy demo"></a><br>
<b><a href="projects/parking-occupancy">parking-occupancy</a></b><br>
<sub>Free or occupied for every bay of a car park, debounced.<br>Sample: <b>15 of 19 bays taken, then a car leaves</b></sub>
</td>
<td width="33%" valign="top">
<a href="projects/speed-estimation"><img src="assets/speed-estimation/thumb.gif" width="288" alt="speed-estimation demo"></a><br>
<b><a href="projects/speed-estimation">speed-estimation</a></b><br>
<sub>km/h on the road plane from a four-point calibration.<br>Sample: <b>cars average 107 km/h free-flowing, 41 km/h queued</b></sub>
</td>
</tr>
<tr>
<td width="33%" valign="top">
<a href="projects/turning-counts"><img src="assets/turning-counts/thumb.gif" width="288" alt="turning-counts demo"></a><br>
<b><a href="projects/turning-counts">turning-counts</a></b><br>
<sub>Origin-destination matrix of turning movements at a junction.<br>Sample: <b>15 of 15 movements match a count by eye</b></sub>
</td>
<td width="33%" valign="top">
<a href="projects/traffic-state"><img src="assets/traffic-state/thumb.gif" width="288" alt="traffic-state demo"></a><br>
<b><a href="projects/traffic-state">traffic-state</a></b><br>
<sub>Flow, density, speed and headways; names each carriageway's state.<br>Sample: <b>21 of 21 crossings within 0.1 s of hand labels</b></sub>
</td>
<td width="33%" valign="top">
<a href="projects/vehicle-attributes"><img src="assets/vehicle-attributes/thumb.gif" width="288" alt="vehicle-attributes demo"></a><br>
<b><a href="projects/vehicle-attributes">vehicle-attributes</a></b><br>
<sub>Searchable vehicle log with colour names measured in CIELAB.<br>Sample: <b>14 of 17 nameable colours agree, none confidently wrong</b></sub>
</td>
</tr>
<tr>
<td width="33%" valign="top">
<a href="projects/path-patterns"><img src="assets/path-patterns/thumb.gif" width="288" alt="path-patterns demo"></a><br>
<b><a href="projects/path-patterns">path-patterns</a></b><br>
<sub>Learns the routes with no lines drawn, flags trajectories unlike them.<br>Sample: <b>3 routes and 3 one-off turns</b></sub>
</td>
<td width="33%" valign="top">
<a href="projects/aerial-counting"><img src="assets/aerial-counting/thumb.gif" width="288" alt="aerial-counting demo"></a><br>
<b><a href="projects/aerial-counting">aerial-counting</a></b><br>
<sub>Drone footage: rotated boxes, size and heading of every object.<br>Sample: <b>44 objects; by eye 43 vehicles and a sign</b></sub>
</td>
<td width="33%" valign="top">
<a href="projects/depth-distance"><img src="assets/depth-distance/thumb.gif" width="288" alt="depth-distance demo"></a><br>
<b><a href="projects/depth-distance">depth-distance</a></b><br>
<sub>Distance to every vehicle from one ordinary camera (a demo).<br>Sample: <b>which of two is nearer: right for 97 % of pairs</b></sub>
</td>
</tr>
<tr>
<td width="33%" valign="top">
<a href="projects/near-miss"><img src="assets/near-miss/thumb.gif" width="288" alt="near-miss demo"></a><br>
<b><a href="projects/near-miss">near-miss</a></b><br>
<sub>Post-encroachment time at a roundabout; near misses ranked.<br>Sample: <b>13 of 16 conflicts found, 9 near misses</b></sub>
</td>
</tr>
</table>

### People and places

<table>
<tr>
<td width="33%" valign="top">
<a href="projects/zone-dwell-time"><img src="assets/zone-dwell-time/thumb.gif" width="288" alt="zone-dwell-time demo"></a><br>
<b><a href="projects/zone-dwell-time">zone-dwell-time</a></b><br>
<sub>People in named zones and how long each one stays.<br>Sample: <b>4 visitors at the entrance, 5.8 s on average</b></sub>
</td>
<td width="33%" valign="top">
<a href="projects/footfall-heatmap"><img src="assets/footfall-heatmap/thumb.gif" width="288" alt="footfall-heatmap demo"></a><br>
<b><a href="projects/footfall-heatmap">footfall-heatmap</a></b><br>
<sub>In/out counts per time bin and a heatmap of where people go.<br>Sample: <b>10 in / 6 out, up to 20 people in view</b></sub>
</td>
<td width="33%" valign="top">
<a href="projects/queue-monitor"><img src="assets/queue-monitor/thumb.gif" width="288" alt="queue-monitor demo"></a><br>
<b><a href="projects/queue-monitor">queue-monitor</a></b><br>
<sub>Queue length, people served per minute, the wait if you join now.<br>Sample: <b>16 served in 29 s, wait about 20 s</b></sub>
</td>
</tr>
<tr>
<td width="33%" valign="top">
<a href="projects/privacy-blur"><img src="assets/privacy-blur/thumb.gif" width="288" alt="privacy-blur demo"></a><br>
<b><a href="projects/privacy-blur">privacy-blur</a></b><br>
<sub>Blurs every person with fail-safe rules and a measured leak rate.<br>Sample: <b>everyone in the foreground covered</b></sub>
</td>
<td width="33%" valign="top">
<a href="projects/scene-parsing"><img src="assets/scene-parsing/thumb.gif" width="288" alt="scene-parsing demo"></a><br>
<b><a href="projects/scene-parsing">scene-parsing</a></b><br>
<sub>Labels every pixel and follows the green view index over a drive.<br>Sample: <b>69 % under the trees, 0 % in the old town</b></sub>
</td>
<td width="33%" valign="top">
<a href="projects/video-search"><img src="assets/video-search/thumb.gif" width="288" alt="video-search demo"></a><br>
<b><a href="projects/video-search">video-search</a></b><br>
<sub>Index once with 4,585 names, then search without the model.<br>Sample: <b>bus, trash can, no dog: answered in about 40 ms</b></sub>
</td>
</tr>
<tr>
<td width="33%" valign="top">
<a href="projects/crowd-map"><img src="assets/crowd-map/thumb.gif" width="288" alt="crowd-map demo"></a><br>
<b><a href="projects/crowd-map">crowd-map</a></b><br>
<sub>A metric bird's-eye map of a crowd from one camera.<br>Sample: <b>65 people on 294 m², walking at 1.19 m/s</b></sub>
</td>
<td width="33%" valign="top">
<a href="projects/background-replace"><img src="assets/background-replace/thumb.gif" width="288" alt="background-replace demo"></a><br>
<b><a href="projects/background-replace">background-replace</a></b><br>
<sub>Blurs or replaces the room behind people, held objects kept.<br>Sample: <b>subject in 360 of 360 frames</b></sub>
</td>
</tr>
</table>

### Farm, nature and industry

<table>
<tr>
<td width="33%" valign="top">
<a href="projects/livestock-counting"><img src="assets/livestock-counting/thumb.gif" width="288" alt="livestock-counting demo"></a><br>
<b><a href="projects/livestock-counting">livestock-counting</a></b><br>
<sub>Live count, peak and a gate line for cows, sheep or horses.<br>Sample: <b>8 of 8 cows through the gate</b></sub>
</td>
<td width="33%" valign="top">
<a href="projects/fruit-counting"><img src="assets/fruit-counting/thumb.gif" width="288" alt="fruit-counting demo"></a><br>
<b><a href="projects/fruit-counting">fruit-counting</a></b><br>
<sub>Type a fruit's name and count it with open-vocabulary YOLOE.<br>Sample: <b>28 lemons, about 31 by eye</b></sub>
</td>
<td width="33%" valign="top">
<a href="projects/wildlife-monitor"><img src="assets/wildlife-monitor/thumb.gif" width="288" alt="wildlife-monitor demo"></a><br>
<b><a href="projects/wildlife-monitor">wildlife-monitor</a></b><br>
<sub>Trail-camera footage becomes a visit log with snapshots.<br>Sample: <b>5 of 5 visits found, start and end within 0.1 s</b></sub>
</td>
</tr>
<tr>
<td width="33%" valign="top">
<a href="projects/conveyor-counting"><img src="assets/conveyor-counting/thumb.gif" width="288" alt="conveyor-counting demo"></a><br>
<b><a href="projects/conveyor-counting">conveyor-counting</a></b><br>
<sub>Items per minute, gaps between items and belt stops.<br>Sample: <b>6 of 6 suitcases, both stalls flagged</b></sub>
</td>
<td width="33%" valign="top">
<a href="projects/count-by-example"><img src="assets/count-by-example/thumb.gif" width="288" alt="count-by-example demo"></a><br>
<b><a href="projects/count-by-example">count-by-example</a></b><br>
<sub>Box one object and count everything that looks like it.<br>Sample: <b>18 of 18 chocolate bars, no class name needed</b></sub>
</td>
<td width="33%" valign="top">
<a href="projects/text-reading"><img src="assets/text-reading/thumb.gif" width="288" alt="text-reading demo"></a><br>
<b><a href="projects/text-reading">text-reading</a></b><br>
<sub>Reads text across frames and merges it into one searchable log.<br>Sample: <b>14 of 17 legible texts read exactly</b></sub>
</td>
</tr>
</table>

### Safety, sport and camera operations

<table>
<tr>
<td width="33%" valign="top">
<a href="projects/fall-detection"><img src="assets/fall-detection/thumb.gif" width="288" alt="fall-detection demo"></a><br>
<b><a href="projects/fall-detection">fall-detection</a></b><br>
<sub>Falls from body pose, with an alarm if someone stays down (a demo).<br>Sample: <b>7 of 9 staged throws found within 0.3 s</b></sub>
</td>
<td width="33%" valign="top">
<a href="projects/platform-safety"><img src="assets/platform-safety/thumb.gif" width="288" alt="platform-safety demo"></a><br>
<b><a href="projects/platform-safety">platform-safety</a></b><br>
<sub>Who steps beyond the platform edge, and what the train is doing.<br>Sample: <b>7 boardings, no violations</b></sub>
</td>
<td width="33%" valign="top">
<a href="projects/ppe-compliance"><img src="assets/ppe-compliance/thumb.gif" width="288" alt="ppe-compliance demo"></a><br>
<b><a href="projects/ppe-compliance">ppe-compliance</a></b><br>
<sub>Hard hat and hi-vis vest per worker, with a violation log (a demo).<br>Sample: <b>6 of 6 people, 4 of 4 violations right</b></sub>
</td>
</tr>
<tr>
<td width="33%" valign="top">
<a href="projects/lifting-posture"><img src="assets/lifting-posture/thumb.gif" width="288" alt="lifting-posture demo"></a><br>
<b><a href="projects/lifting-posture">lifting-posture</a></b><br>
<sub>Trunk and knee angles per lift, and time bent over 60° (a demo).<br>Sample: <b>3 of 3 lifts, trunk within 7° of labels</b></sub>
</td>
<td width="33%" valign="top">
<a href="projects/camera-health"><img src="assets/camera-health/thumb.gif" width="288" alt="camera-health demo"></a><br>
<b><a href="projects/camera-health">camera-health</a></b><br>
<sub>Blur, cover, shift, darkness, freeze and cuts, with no model at all.<br>Sample: <b>4 of 4 simulated faults, no false alarm</b></sub>
</td>
<td width="33%" valign="top">
<a href="projects/exercise-counter"><img src="assets/exercise-counter/thumb.gif" width="288" alt="exercise-counter demo"></a><br>
<b><a href="projects/exercise-counter">exercise-counter</a></b><br>
<sub>Repetitions, tempo and range of motion from body pose.<br>Sample: <b>5 of 5 squats, 1.6 s each</b></sub>
</td>
</tr>
<tr>
<td width="33%" valign="top">
<a href="projects/team-tracking"><img src="assets/team-tracking/thumb.gif" width="288" alt="team-tracking demo"></a><br>
<b><a href="projects/team-tracking">team-tracking</a></b><br>
<sub>Splits players into two teams by kit colour learned from the video.<br>Sample: <b>92 of 96 checked people on the right team</b></sub>
</td>
<td width="33%" valign="top">
<a href="projects/ball-trajectory"><img src="assets/ball-trajectory/thumb.gif" width="288" alt="ball-trajectory demo"></a><br>
<b><a href="projects/ball-trajectory">ball-trajectory</a></b><br>
<sub>A volleyball rally's ball path split into flights and contacts.<br>Sample: <b>8 flights; ball right on 61 of 81 frames</b></sub>
</td>
</tr>
</table>

### Under the hood: testing the models and trackers

<table>
<tr>
<td width="33%" valign="top">
<a href="projects/tracker-comparison"><img src="assets/tracker-comparison/thumb.gif" width="288" alt="tracker-comparison demo"></a><br>
<b><a href="projects/tracker-comparison">tracker-comparison</a></b><br>
<sub>Same detections, six trackers: does the count change?<br>Sample: <b>11 to 16 crossings against 17-20 by eye</b></sub>
</td>
<td width="33%" valign="top">
<a href="projects/model-comparison"><img src="assets/model-comparison/thumb.gif" width="288" alt="model-comparison demo"></a><br>
<b><a href="projects/model-comparison">model-comparison</a></b><br>
<sub>What a bigger model buys: nano against small (and medium).<br>Sample: <b>on most clips little or nothing</b></sub>
</td>
<td width="33%" valign="top">
<a href="projects/stress-test"><img src="assets/stress-test/thumb.gif" width="288" alt="stress-test demo"></a><br>
<b><a href="projects/stress-test">stress-test</a></b><br>
<sub>Degrades the picture step by step until the count breaks.<br>Sample: <b>blur: 21 of 21 at 2 px, broken at 6</b></sub>
</td>
</tr>
<tr>
<td width="33%" valign="top">
<a href="projects/reid-linking"><img src="assets/reid-linking/thumb.gif" width="288" alt="reid-linking demo"></a><br>
<b><a href="projects/reid-linking">reid-linking</a></b><br>
<sub><b>Research only.</b> Re-links broken tracks by appearance.<br>Sample: <b>18 tracker ids become 15 people</b></sub>
</td>
</tr>
</table>

<details>
<summary><b>All 36 projects in one table</b>: what each does and its full result on the sample</summary>

| Domain | Project | What it does, and its result on the bundled sample |
|---|---|---|
| Traffic | [vehicle-counting](projects/vehicle-counting) | Segments and tracks vehicles and counts each one once when it crosses a line, by direction and class.<br><br>**Sample:** 13 in / 8 out (19 cars, 2 trucks). |
| Traffic | [parking-occupancy](projects/parking-occupancy) | Tells which bays of a fixed car-park camera are free or occupied, from the vehicle masks inside each bay polygon, with debouncing; logs every state change.<br><br>**Sample:** 15 of 19 bays occupied, one car leaves, 14 of 19. |
| Traffic | [speed-estimation](projects/speed-estimation) | Maps each vehicle onto the road plane with a four-point calibration (homography) and reports its speed in km/h, per direction and class, with the vehicles above a threshold.<br><br>**Sample:** 23 vehicles; cars average 107 km/h on the free carriageway and 41 km/h in the queue on the other one. |
| Traffic | [turning-counts](projects/turning-counts) | Follows each vehicle through a junction from the arm it comes in by to the arm it leaves by and builds the origin-destination matrix of turning movements, with a reason for every vehicle it could not complete.<br><br>**Sample:** 15 of 15 movements at a T-junction match a count by eye. |
| Traffic | [traffic-state](projects/traffic-state) | Measures what traffic engineers describe a road with - flow at a line, density and speed on a stretch of known length, time headways per lane - and names each carriageway's state (free flow, dense, queueing) with stated thresholds.<br><br>**Sample:** the slow carriageway carries more traffic (13 vehicles in 20 s at 42 km/h: dense) than the fast one (8 vehicles at 107 km/h: free flow); all 21 line crossings match hand labels within 0.1 s, in the right lane. |
| Traffic | [vehicle-attributes](projects/vehicle-attributes) | Gives every counted vehicle a searchable entry - crossing time, direction, class and a colour name measured from its mask pixels in CIELAB against the road (with a confidence, or "unknown") - and marks only the matches of a query such as `color=red direction=in`. Reads no plates and claims no make or model.<br><br>**Sample:** 21 motorway vehicles: 11 black, 5 silver/grey, 3 white, 1 blue, 1 unknown; 14 of the 17 a person can name get the same name, none confidently wrong. |
| Traffic | [path-patterns](projects/path-patterns) | Learns the routes vehicles take through a fixed camera view from their trajectories alone (no lines or zones drawn), then flags trajectories unlike them: off route, wrong way, or stopped where traffic flows. Saved routes score later video, live streams included, in one pass.<br><br>**Sample:** T-junction - 17 trajectories make 3 routes (10, 2 and 2 vehicles, each a single turning movement) and 3 unusual ones, each a turn made only once; in a check with injected tracks, every reversed and spliced track was flagged and no normal one. |
| Traffic | [near-miss](projects/near-miss) | Traffic-safety surrogate measure at a roundabout filmed from above: post-encroachment time (PET) between an entering and a circulating car in a conflict area at each entry, from rotated boxes; gaps under 1 s are ranked as near misses, each with its frame pair.<br><br>**Sample:** 13 of the 16 entering-against-circulating interactions timed by eye found, none false; 9 near misses, PET down to 0.20 s, about 0.06 s short because boxes include shadows. |
| Retail | [zone-dwell-time](projects/zone-dwell-time) | Counts the people inside named zones and measures how long each one stays: visitors, visits, average and longest dwell per zone.<br><br>**Sample:** 4 visitors at the entrance, 5.8 s on average. |
| Retail | [footfall-heatmap](projects/footfall-heatmap) | Counts people crossing a line in each direction per time bin and builds a heatmap of where they walk and stand.<br><br>**Sample:** 10 in / 6 out, up to 20 people in view. |
| Retail | [queue-monitor](projects/queue-monitor) | Queue length, people served per minute and the wait if you join now, from a side view of a single-file line (people whose feet are in a lane polygon; a serve is a tracked step from the lane into the service zone). It counts; it does not follow individuals.<br><br>**Sample:** bus-stop line with the faces blurred: about 8 waiting, 16 served in 29 s (one every 1.8 s), wait if you join now about 20 s; queue length within one person on 10 of 12 checked frames. |
| Farm | [livestock-counting](projects/livestock-counting) | Counts cows, sheep or horses: smoothed live count, peak, and an optional gate line that counts each animal once.<br><br>**Sample:** 8 cows through the gate (8 of 8 correct). |
| Farm | [fruit-counting](projects/fruit-counting) | Name a fruit and count it with open-vocabulary YOLOE segmentation, by distinct tracks (moving camera) or by line crossing (conveyor). Its model backend, `yoloe-seg`, began in the project folder and now lives in `core/models`.<br><br>**Sample:** 28 lemons (about 31 by eye). |
| Wildlife | [wildlife-monitor](projects/wildlife-monitor) | Turns trail-camera footage into a visit log: species by a vote over each visit, start, end, most animals at once and the best snapshot, with a contact sheet, a timeline and the share of footage without an animal.<br><br>**Sample:** 5 of 5 visits found with start and end within 0.1 s; the small model names the species right for only 2 of the 5. |
| Industry | [conveyor-counting](projects/conveyor-counting) | Counts items crossing a line on a conveyor and reports the line's throughput: items per minute, the gap between items, and when the line stopped.<br><br>**Sample:** 6 of 6 suitcases counted, the two belt stalls flagged. |
| Industry | [count-by-example](projects/count-by-example) | Counts things that have no class name: box one object on a frame, and YOLOE visual prompts find, track and count everything that looks like it - no training, no text.<br><br>**Sample:** 18 of 18 chocolate bars counted across the line; one badly chosen example (a bar showing its smooth back) finds none. |
| Logistics | [text-reading](projects/text-reading) | Reads the text in a video (container codes, company names, signs) and merges the readings of each physical text across frames into one log entry: voted text, first and last seen, where. Then searches the log.<br><br>**Sample:** 19 texts logged at a container berth; of 17 legible texts, 14 are read exactly and 3 with one wrong character. |
| Sport | [exercise-counter](projects/exercise-counter) | Counts repetitions per person from body pose - squats, push-ups, pull-ups, sit-ups, jumping jacks - with the tempo and range of motion of every repetition.<br><br>**Sample:** 5 of 5 squats, 1.6 s each. |
| Sport | [team-tracking](projects/team-tracking) | Tracks the players of a match and splits them into two teams by kit colour, learned from the video itself; referees become "other". Draws a position map per team.<br><br>**Sample:** 92 of 96 people on 8 checked frames get the right team. |
| Sport | [ball-trajectory](projects/ball-trajectory) | Follows the ball of a volleyball rally (prompt-free YOLOE small), removes camera motion and cuts the path into parabolic flights between contacts: duration, apex in the picture, nearest player at each contact; real time and apex height only through a configured slow-motion time scale.<br><br>**Sample:** a slow-motion rally - 8 flights, 4 contacts with a player named; the ball marked right on 61 of 81 checked frames where it is visible, no marks when it is not. |
| Privacy | [privacy-blur](projects/privacy-blur) | Blurs, pixelates or flattens every person, with fail-safe rules (dilated masks, unconfirmed detections covered too, a hold through missed frames) and a measured leak rate.<br><br>**Sample:** everyone walking in the foreground is covered; 2 to 4 of the 25-35 people per frame, far away or half hidden, stay visible. |
| Video | [background-replace](projects/background-replace) | Separates the main one or two people, and what they hold in their hands, from the room, then blurs the background or replaces it with a picture or a colour, like a video call; writes an alpha matte and measures edge quality and flicker. Uses the medium segmentation model.<br><br>**Sample:** a video call - the subject kept in 360 of 360 frames, the phone and folder she picks up too; 19 of 24 frames checked by eye clean. Against 900 keyed green-screen frames: boundary IoU 0.60 (nano 0.40). |
| City | [scene-parsing](projects/scene-parsing) | Labels every pixel of a street-level video (road, building, vegetation, sky, people, vehicles ...) and follows the share of each over time, including the green view index used in urban planning.<br><br>**Sample:** on a 20 s drive the green view index goes from 69 % under the trees to 0 % in the old town (mean 35 %). |
| City | [crowd-map](projects/crowd-map) | Puts every pedestrian's feet on a top-down map in metres from one elevated camera, calibrated on zebra-crossing stripes: density in people per m², who is within 1 m of someone, walking speeds and flow directions, with a live map panel.<br><br>**Sample:** a busy crossing - 65 people on 294 m² on average (peak 79), 56 % within 1 m of someone, median walking speed 1.19 m/s; about 90 % of the people found on frames checked by eye. |
| Aerial | [aerial-counting](projects/aerial-counting) | Counts vehicles, ships or planes in drone footage shot straight down, with rotated boxes: how many of each class, their length and width, and which way they point.<br><br>**Sample:** 44 objects over a crossroads; by eye, 43 vehicles and one sign. |
| Safety | [depth-distance](projects/depth-distance) | Estimates the distance from one ordinary camera to every vehicle and person with a monocular depth model, with near / mid / far bands and proximity alerts - and measures the model against the road markings.<br><br>**Sample:** which of two vehicles is closer is right for 99 % of pairs more than 10 % apart in depth (97 % of all pairs); after scaling, median distances read 5 % (far) to 36 % (near) too long. A demo, not a safety system. |
| Safety | [fall-detection](projects/fall-detection) | Spots falls from body pose: the fast upright-to-ground transition per person, how long they stay down, and an alarm when someone lies on the ground longer than N seconds; lying down slowly or bowing is reported separately. A demo on staged footage, not a safety device.<br><br>**Sample:** 7 of 9 staged aikido throws found within 0.3 s of the landing; the one person held down gets the alarm, about a second late. |
| Safety | [platform-safety](projects/platform-safety) | Who steps beyond the platform-edge line, for how long, and whether the train is arriving, standing or leaving at that moment; stepping across while the train stands is logged as boarding, apart from violations. Follows a hand-held camera.<br><br>**Sample:** train arrives at 6.5 s and stands from 18.3 s; 7 boarding events (24.4 person-seconds beyond the line), no violations. |
| Safety | [ppe-compliance](projects/ppe-compliance) | For every tracked worker, is a hard hat worn (prompt-free YOLOE names the head item on the person's crop) and a high-visibility vest (fluorescent colour on the torso), debounced per person; compliance over time and a violation log with a snapshot each, tracking reset at scene cuts. A demo, not a safety system.<br><br>**Sample:** two construction-site shots - 6 people and 4 violations, all right; every decided person-frame right (193 of 193 at 0.5 s steps). On a harder backlit clip, 4 of 6 violations are false "no vest". |
| Safety | [lifting-posture](projects/lifting-posture) | Workplace ergonomics from body pose: trunk flexion and knee angle per person, every bend classed as bent back, semi-squat or bent knees by the knee at its deepest point, time per trunk band and risky time (trunk over 60° with straight knees); frontal views are flagged, not measured. Uses the medium pose model. A demo, not a safety assessment.<br><br>**Sample:** 3 of 3 lifts found, all bent back; trunk within 7° on 17 hand-labelled frames, 2.7 s over 60°. On the squat clip, 5 of 5 bends are bent knees. |
| Operations | [camera-health](projects/camera-health) | Watches the camera itself, with classical OpenCV measures and no model: reports blurred, blocked, moved, too dark / washed out, frozen and scene cuts as debounced events against baselines learned in the first seconds. Cheap enough to sit in front of any other project.<br><br>**Sample:** 4 <em>simulated</em> faults (blur, cover, shift, freeze) on the motorway clip, all found as the right kind within 0.5-1.0 s; no false alarm on 4 untouched fixed cameras; the 4 real scene cuts of the wildlife clip found to the frame. |
| Search | [video-search](projects/video-search) | Indexes a video once with the prompt-free YOLOE vocabulary (4,585 names), then answers "when is there a bus / trash can / dog?" from the index in milliseconds without the model: moments with peak confidence, how many at once, where, and the best frame. Finds kinds of objects only; names that describe people by gender, age, ethnicity, religion or appearance are left out of the index.<br><br>**Sample:** bus stop - people throughout, the bus in 6 moments (the model often calls it "recreational vehicle"), the trash can from 0:21, no dog; answered in about 40 ms. |
| Engineering | [tracker-comparison](projects/tracker-comparison) | Does the choice of tracker change the count? Runs the detector once and feeds the same detections to six trackers (SORT, ByteTrack, OC-SORT, BoT-SORT, C-BIoU, McByte), then counts with each on six of the sample clips, against their counts by eye.<br><br>**Sample:** on the pedestrian clip the six count 11 to 16 crossings with matched settings (17-20 by eye) and 3 to 16 with the library defaults; on the motorway clip all six count 21 of 21 with matched settings (four of them 19 with the defaults). |
| Engineering | [model-comparison](projects/model-comparison) | Runs one clip through nano and small YOLO26-seg (medium and larger with `--models`) with the same tracker and counting rule, matches every counting event against nano's, and shows what the bigger model costs (detections, ids, time per frame, weight size).<br><br>**Sample:** crowd on a boulevard - nano 16, small 15 (medium, with `--models n s m`, 18) against 17-20 by eye; on the vehicle, cow, suitcase and junction clips the bigger models change little or nothing; on CPU small costs about 1.9x nano, medium about 4.6x. |
| Engineering | [stress-test](projects/stress-test) | How bad can the picture get before the count is wrong? Degrades a sample clip in steps (blur, low light with a sensor-noise model, noise, resolution, JPEG as a stand-in for bitrate, frame rate), re-runs the source project's counter on every version, matches the crossings it loses or adds, and reports the level where each one breaks.<br><br>**Sample:** motorway with blur - 21 vehicles clean, 21 at sigma 2 px, 20 at 4, broken at 6 (18) and 8 (8); the benchmark covers 4 clips x 6 degradations. |
| Engineering | [reid-linking](projects/reid-linking) | **Research only** (the appearance encoder was trained on MSMT17, an academic-use-only dataset; see [Pretrained weights](#pretrained-weights)). Repairs tracks the tracker broke: when a person disappears behind something and comes back with a new id, an appearance network decides whether it is the same person, compared with linking by motion alone; then shows what that does to dwell times. Within one clip only - no names, no search across cameras.<br><br>**Sample:** supermarket entrance - 18 tracker ids become 15 people with 3 appearance links, all right by eye; motion alone makes 5 links, 4 of them wrong. |

Every number above comes from running the default command. The project READMEs say how each
count compares with a count by eye, and where the small default model falls short.

</details>

## Quickstart

Requires Python 3.11 or newer.

```bash
git clone https://github.com/linhlln1104/visionforge.git
cd visionforge
python -m venv .venv
# Windows: .venv\Scripts\activate        Linux/macOS: source .venv/bin/activate
pip install -e .

python projects/vehicle-counting/run.py
```

Install with `-e` as above: the projects, sample videos and `weights/` are read from the
cloned folder, so a plain `pip install .` leaves them behind. The first run downloads the
model weights into `weights/` and the results land in
`outputs/vehicle-counting/`. The weights are 4 to 8 MB for most projects; 12 to 16 MB for the
open-vocabulary ones (`fruit-counting`, `wildlife-monitor`, `count-by-example`, `video-search`);
`depth-distance` fetches a second file of 13 MB, `model-comparison` the 23.5 MB small model
(larger ones on request), `reid-linking` a 9.9 MB appearance encoder, and
`text-reading` a 77 MB text recognizer next to its 6 MB detector. Every project works the same way:

```bash
python projects/<project>/run.py          # process the bundled sample, write video + JSON + CSV
python projects/<project>/run.py --help   # flags that override the project's config.yaml
python projects/<project>/app.py          # interactive Gradio app: upload a video, see the result
python app.py                             # every project's app in one page, one tab each
```

Every `run.py` except `reid-linking` (and `path-patterns` unless it is given saved routes) also
takes a live source instead of a file: a webcam index or a stream URL; those two need the
whole video before they can draw, and say so.
`--show` opens a preview window; press `q` there (or Ctrl+C in the terminal) to stop, and the
video, JSON and CSV for what was seen so far are written as usual.

```bash
python projects/vehicle-counting/run.py --source 0 --show                       # first webcam
python projects/zone-dwell-time/run.py --source rtsp://<camera-address>/stream --show
```

When the model is slower than the camera, frames are skipped instead of queued, and time-based
numbers (dwell seconds, time bins) keep following the wall clock.

**Your own camera.** The lines and zones in each `config.yaml` were drawn for that project's
sample video, so another camera needs its own. Draw them instead of typing coordinates:

```bash
python -m core.draw --project zone-dwell-time
```

This opens a page that shows the project's lines, zones, parking bays, calibration points or
example boxes on a frame of your video, lets you click new ones, and returns the change as a
YAML block for `config.yaml`, as a `--set` flag, or as a complete config file for
`run.py --config`. It is also the last tab of `python app.py`.

**Showing the results to someone.** Every run leaves a video, a JSON summary and CSV tables in
its output folder. One command turns such a folder into a single HTML page - the run's facts,
the annotated video, the summary and every table, with a line chart for each measure that runs
over time - which opens in any browser without this repo or a network connection:

```bash
python -m core.report --project vehicle-counting      # or: python -m core.report outputs/my-run
```

The video is embedded in the page up to 16 MB (`--video link` keeps the page small and points
to the file instead, `--video none` leaves it out). The page shows what the model counted; it
is as right as the run it was made from.

**Your own project.** `python -m core.new parcel-counter` writes a small working project into
`projects/parcel-counter/` (config, pipeline, model-free logic with its test, command line, app
and a README outline). It runs at once on a sample that is already here, watching one zone;
rewrite it from there. Nothing in `core` changes, and the all-in-one app picks it up by
itself. [`projects/README.md`](projects/README.md) has the conventions.

**GPU.** The device is picked automatically: a usable CUDA GPU (or Apple MPS) if there is one,
otherwise CPU; force one with `--device cpu` / `--device cuda:0`. On Windows `pip` installs the
CPU-only PyTorch build by default, so for GPU inference install a CUDA build first, following the
selector on [pytorch.org](https://pytorch.org/get-started/locally/), then run `pip install -e .`.
Most defaults use the smallest ("nano") model. Three use a bigger one, because their READMEs
show nano falls short there: `lifting-posture` (medium pose), `ball-trajectory` (YOLOE small) and
`background-replace` (medium segmentation). On a desktop CPU (Intel Core i5-14600K) most demos
take 15 seconds to a minute and a half; the longest are `ball-trajectory` (about 5 minutes: the
bigger model at 1280 px on every frame), `near-miss`, `lifting-posture` and `crowd-map` (about
2.4 minutes each), `text-reading` (about 2.5 minutes: a detector and a text recognizer) and
`stress-test` (about 2 minutes: five model passes per frame).
With an RTX 5070 Ti most take 7 to 30 seconds and none more than 1.7 minutes. Each project
README has its own timing table and says how it was measured.

## How it works

```mermaid
flowchart LR
    S["video file, webcam<br/>or stream"] --> M["model backend<br/>YOLO-seg, pose, YOLOE<br/>or a project's own"]
    M -- "supervision.Detections" --> T["tracker"]
    T --> P["project logic<br/>lines, zones, rules"]
    P --> V["annotated video"]
    P --> J["JSON summary<br/>CSV tables"]
    V --> R["HTML report"]
    J --> R
    P --> A["Gradio app"]
```

```
visionforge/
├── core/                 shared, project-agnostic building blocks
│   ├── models/           Segmenter interface, backend registry, YOLO-seg, YOLO-pose and YOLOE backends
│   ├── tracking.py       ByteTrack + per-track class vote
│   ├── counting.py       once-per-object line-crossing counts
│   ├── annotate.py       masks, labels, lines, zones, skeletons, stat panels
│   ├── video.py          reading files, webcams and streams; H.264 writing
│   ├── media.py          clip a sample; make a GIF, a thumbnail or a mosaic; dump frames
│   ├── config.py         typed YAML config + command-line overrides
│   ├── geometry.py       find, redraw and export the lines, zones and boxes of any config
│   ├── draw.py           the app for that: click lines and zones on a frame of your video
│   ├── report.py         one HTML page from a run's outputs: video, summary, tables, charts
│   ├── new.py            python -m core.new NAME: a small working project to start from
│   ├── runner.py         frame loop -> annotated video + JSON + CSV (+ a project's extra files)
│   ├── cli.py, app.py    shared CLI flags and Gradio helpers
│   └── projects.py, device.py, paths.py
├── projects/<name>/      one folder per demo: README, config.yaml, pipeline.py, run.py, app.py
├── assets/<name>/        sample.mp4 (short, openly licensed), demo.gif and thumb.gif
├── assets/readme/       the banner and badges of this page
├── tests/                unit tests that need no model weights
├── app.py                all the project apps in one page
└── pyproject.toml
```

Three ideas keep the projects small:

1. **One model interface.** Projects only see `core.models.Segmenter` -
   `predict(frame) -> supervision.Detections` with boxes, masks, scores and classes. The backend is
   chosen by name in the config (`model.backend: yolo-seg`; `yolo-pose`, which adds body
   keypoints for `exercise-counter`; or `yoloe-seg`, which finds objects by name). A new
   backend - say a detector whose boxes prompt SAM 2 - is one class with
   `@register_backend("name")`, and a project can add one from inside its own folder without
   touching `core/`: `aerial-counting` does that for rotated boxes, and `count-by-example` for a
   model that is shown example boxes instead of class names. `yoloe-seg` started the same way
   inside `fruit-counting` and moved into `core` once more projects needed it. The two
   projects whose model labels pixels instead of objects (`scene-parsing`: a class per pixel,
   `depth-distance`: a depth per pixel) keep a small wrapper for that model in their folder.
2. **One data type.** Everything between blocks is a `supervision.Detections`, so trackers, zones
   and annotators from the `supervision` ecosystem plug in directly.
3. **One pipeline contract.** A project implements four methods (`start`, `process`, `summary`,
   `table`); `core.runner`, `core.cli` and `core.app` turn that into the CLI, the output files and
   the Gradio app.

Adding a project means adding a folder to `projects/` - see [projects/README.md](projects/README.md).

## Development

```bash
pip install -e ".[dev]"
pytest          # logic tests on synthetic tracks and synthetic videos; no weights are downloaded
ruff check .
```

The decision logic of every project (line crossings, no double counting, zone occupancy, dwell
time, ...) is tested with simulated detections, and each pipeline has an end-to-end test that swaps
the neural network for a fake backend.

Built and tested with Python 3.12, ultralytics 8.4, supervision 0.33, trackers 2.7, gradio 6.33 and
PyTorch 2.14 / 2.15 on Windows 11. The tests, the linter and a sample run were also checked on
Python 3.11, on Windows and in a Linux container, and the tests on Python 3.13. The workflow in
[.github/workflows/tests.yml](.github/workflows/tests.yml) runs the linter and the tests on
Python 3.11 to 3.13, on Linux and Windows, for every push and pull request.

The images on this page are made from the projects' own outputs with `core.media`: each
`assets/<name>/demo.gif` with `python -m core.media gif`, its gallery tile with
`python -m core.media thumb assets/<name>/demo.gif assets/<name>/thumb.gif` (`camera-health`
from `--start 4.5`, so that its tile shows a fault), and the banner with
`python -m core.media mosaic` over the eight GIFs it shows, in that order, with
`-o assets/readme/hero.gif`.

## Licence

The code in this repository is released under the [GNU AGPL-3.0](LICENSE).

That choice follows from the main dependency: [Ultralytics YOLO](https://github.com/ultralytics/ultralytics)
(the default model backend, including its pretrained weights) is licensed under **AGPL-3.0**.
Software that builds on it must be distributed under a compatible licence, and AGPL-3.0 also asks
that users who interact with a modified version over a network be offered its source. If you need
to use these demos in a closed-source product, either obtain an
[Ultralytics Enterprise licence](https://www.ultralytics.com/license) or replace the backend behind
`core.models.Segmenter` with a permissively licensed model. The other main dependencies -
`supervision` (MIT), `trackers` (Apache-2.0), Gradio (Apache-2.0), PyTorch (BSD-style),
OpenCV (Apache-2.0) - are permissive; `imageio-ffmpeg` (BSD-2-Clause) ships an FFmpeg binary
that is itself GPL-licensed.

**`reid-linking` is research only**, and several pretrained weights were trained on data
for academic or non-commercial use only: open **Pretrained weights** below.

<a id="pretrained-weights"></a>
<details>
<summary><b>Pretrained weights</b>: some were trained on data for academic or non-commercial use only</summary>

No weights are stored in this repository: each project downloads its checkpoint from Ultralytics
on first run. Ultralytics publishes them under AGPL-3.0, but some of them were trained on datasets
whose own terms are narrower, and it is worth knowing before using them for more than a demo:

- `yolo26n-obb.pt` (`aerial-counting`) was trained on [DOTA](https://captain-whu.github.io/DOTA/dataset.html),
  whose images and annotations are for academic use only. The
  [Ultralytics documentation](https://docs.ultralytics.com/datasets/obb/dota-v2/) says Ultralytics
  reads that restriction as applying to the dataset, not to weights trained on it, and asks users
  to review the DOTA terms for their own use.
- `yolo26n-sem.pt` (`scene-parsing`) was trained on [Cityscapes](https://www.cityscapes-dataset.com/license/),
  whose licence allows non-commercial use only and counts models trained on the dataset as
  derivative works. The Ultralytics documentation for this model does not address the point.
- The YOLOE checkpoints (`fruit-counting`, `wildlife-monitor`, `count-by-example`,
  `video-search`) are, according to the
  [Ultralytics documentation](https://docs.ultralytics.com/models/yoloe/), trained on
  Objects365, GQA and Flickr30k; the page states no licence for that data. The
  [Objects365 download page](https://www.objects365.org/download.html) makes the dataset available
  for academic purposes only (its annotations are CC BY 4.0), and the
  [Flickr30k](https://shannon.cs.illinois.edu/DenotationGraph/) images are provided for
  non-commercial research and education.
- `yolo26n-text.pt` (`text-reading`) was trained on Ultralytics'
  [Scene Text](https://docs.ultralytics.com/datasets/obb/scene-text/) dataset, which combines the
  annotations of [COCO-Text](https://bgshih.github.io/cocotext/) (CC BY 4.0) and
  [HierText](https://github.com/google-research-datasets/hiertext) (CC BY-SA 4.0, share-alike). That
  page says these annotation licences permit commercial use subject to their conditions; it does
  not say what they mean for weights trained on the data. The second model of that project, the
  PP-OCRv6 recognizer, is PaddleOCR's and Apache-2.0.
- `yolo26n-reid.onnx` (`reid-linking`, the appearance encoder) says in its own metadata that it
  was trained on MSMT17, whose
  [release agreement](https://www.pkuvmc.com/agreement/RELEASE_AGREEMENT-MSMT17.pdf) allows
  academic research only, with no commercial use and no redistribution. Neither Ultralytics nor
  the agreement says whether this binds weights trained on it. **This repository treats
  `reid-linking` as research only**; the [project README](projects/reid-linking#licence-notes)
  has the details.

For anything commercial, check those terms yourself or train on data you are allowed to use; every
project takes another checkpoint with `--weights`.

</details>

<details>
<summary><b>Sample videos</b>: credits and licences of every clip in <code>assets/</code></summary>

The files in `assets/` are **not** covered by the AGPL: they are third-party works from
[Wikimedia Commons](https://commons.wikimedia.org/) under their own licences (one, for
`queue-monitor`, is from the U.S. National Park Service). Each was trimmed,
scaled to 720p, stripped of audio and re-encoded (the `wildlife-monitor` sample is five clips
joined end to end); the demo GIFs, the gallery thumbnails and the other images are derived
from them and carry the same licence as their source (share-alike for the CC BY-SA ones). The
banner at the top of this page puts eight of those GIFs side by side; each tile keeps the licence
of its project's video. Each project README gives the full credit
and the exact changes.

| Project | Source video (Wikimedia Commons unless noted) | Author | Licence |
|---|---|---|---|
| vehicle-counting | [Motorway A40 - on bridge above the traffic](https://commons.wikimedia.org/wiki/File:Motorway_A40_-_on_bridge_above_the_traffic.webm) | Kathinka Engels / Sounds of Changes | [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) |
| parking-occupancy | [BLK-HDPTZ12 Security Camera Parking Lot Surveillance Video](https://commons.wikimedia.org/wiki/File:BLK-HDPTZ12_Security_Camera_Parking_Lot_Surveillance_Video.webm) | Supercircuits | Public domain (`PD-automated`, see note) |
| zone-dwell-time | [Christmas Shopping Centre in Ljubljana; Christmas - shopping trollies part 2](https://commons.wikimedia.org/wiki/File:Christmas_Shopping_Centre_in_Ljubljana;_Christmas_-_shopping_trollies_part_2.webm) | Barbara Rezar Grilc, Dušan Oblak / Sounds of Changes | [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) |
| footfall-heatmap | [Sabana Grande Caracas. People walking on the Boulevard of Sabana Grande](https://commons.wikimedia.org/wiki/File:Sabana_Grande_Caracas._People_walking_on_the_Boulevard_of_Sabana_Grande,_famous_in_Caracas,_Venezuela.webm) | QuinteroP (Vicente Quintero) | [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) |
| livestock-counting | [Départ de la transhumance des Montbéliardes](https://commons.wikimedia.org/wiki/File:D%C3%A9part_de_la_transhumance_des_Montb%C3%A9liardes.ogv) | Gzen92 | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) |
| fruit-counting | [Lemon 1 2019-09-13](https://commons.wikimedia.org/wiki/File:Lemon_1_2019-09-13.webm) | FASTILY | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) |
| conveyor-counting | [Heathrow Airport Terminal 2 baggage carousel - 2017-08-18 - Andy Mabbett](https://commons.wikimedia.org/wiki/File:Heathrow_Airport_Terminal_2_baggage_carousel_-_2017-08-18_-_Andy_Mabbett.ogv) | Andy Mabbett | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) |
| exercise-counter | [Kettlebell racked squat](https://commons.wikimedia.org/wiki/File:Kettlebell_racked_squat.webm) | Taco Fleur | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) |
| team-tracking | [2024 World Rugby Sevens Challenger Montevideo - Men's Sunday V1](https://commons.wikimedia.org/wiki/File:2024_World_Rugby_Sevens_Challenger_Montevideo_-_Men%27s_Sunday_V1.webm) | NaBUru38 | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) |
| turning-counts | [Gau-Bischofsheim - Eine Minute an der L 415](https://commons.wikimedia.org/wiki/File:Gau-Bischofsheim_-_Eine_Minute_an_der_L_415.webm) | ManuelB701 | [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) |
| scene-parsing | [On the Road: Driving through Kranj](https://commons.wikimedia.org/wiki/File:On_the_Road-_Driving_through_Kranj.webm) | Renato Lozinšek | [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) |
| aerial-counting | [Cruce de Avenida Chapultepec y avenida Balderas](https://commons.wikimedia.org/wiki/File:Cruce_de_Avenida_Chapultepec_y_avenida_Balderas.webm) | ProtoplasmaKid | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) |
| wildlife-monitor | five trail-camera clips from the National Elk Refuge, listed in the [project README](projects/wildlife-monitor#sample-video) | USFWS Mountain-Prairie (Kari Cieszkiewicz) | Public domain ([`PD-USGov-FWS`](https://commons.wikimedia.org/wiki/Template:PD-USGov-FWS)) |
| count-by-example | [Elite Factory in Nazareth Illit MVI 2706](https://commons.wikimedia.org/wiki/File:Elite_Factory_in_Nazareth_Illit_MVI_2706.webm) | Deror avi | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) |
| text-reading | [Container reach stacker, Port of Rauma](https://commons.wikimedia.org/wiki/File:Container_reach_stacker,_Port_of_Rauma.webm) | Work With Sounds (Teemu Ahola, Leena Ahonen) | [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) |
| fall-detection | [Ueshiba Mitsuteru (Nippon Budokan, 2017)](https://commons.wikimedia.org/wiki/File:Ueshiba_Mitsuteru_(Nippon_Budokan,_2017).webm) | Guillaume Erard | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) |
| platform-safety | [Treinstel E233-0 T6 ... komt aan op spoor 12 in Shinjuku en vertrekt, 13 december 2011](https://commons.wikimedia.org/wiki/File:Treinstel_E233-0_T6_als_een_sneltrein_uit_Tokio_naar_Takao_(treinnummer_1507T)_komt_aan_op_spoor_12_in_Shinjuku_en_vertrekt,_-13_december_2011_ca_15%EF%BC%9A48.webm) | E2333333 | [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) |
| queue-monitor | [South Rim Shuttle Bus Scenes](https://www.nps.gov/media/video/view.htm?id=E81F140E-155D-451F-67B7567F9CD394BA) (U.S. National Park Service, Grand Canyon; not on Commons) | NPS Video: Kristen M. Caldon | public domain according to the park's [b-roll page](https://home.nps.gov/grca/learn/photosmultimedia/b-roll_hd28.htm); see the note below |
| speed-estimation, depth-distance, traffic-state | the `vehicle-counting` video | | |
| privacy-blur | the `footfall-heatmap` video | | |
| camera-health | the `vehicle-counting` video (faults added), and ten other projects' videos for its checks | | |
| video-search | the `queue-monitor` video (faces already blurred), and the `turning-counts` and `platform-safety` videos for its checks | | |
| model-comparison | the `footfall-heatmap` video, and the `vehicle-counting`, `livestock-counting`, `conveyor-counting` and `turning-counts` videos for its benchmark | | |
| vehicle-attributes | the `vehicle-counting` video, and the `turning-counts` video (`junction.yaml`) | | |
| path-patterns | the `turning-counts` video, and the `vehicle-counting` and `footfall-heatmap` videos for its checks | | |
| stress-test | the `vehicle-counting` video, and the `footfall-heatmap`, `livestock-counting` and `conveyor-counting` videos for its benchmark | | |
| reid-linking | the `zone-dwell-time` video, and the `footfall-heatmap` and `team-tracking` videos | | |
| tracker-comparison | the videos of `footfall-heatmap`, `vehicle-counting`, `livestock-counting`, `conveyor-counting`, `turning-counts` and `fruit-counting` | | |

Note on the queue video: the park's b-roll page, which offers the clip for download, calls its
videos "public domain" and free to use without a release, as long as no National Park Service
endorsement is implied; the same clip's media page carries the service-wide caveat that NPS
multimedia "should not be presumed to be public domain". The clip is credited as the park's own
("NPS Video"), and nothing here implies endorsement. The faces in it were blurred for this
project, with a one-off script that is not part of the repository, before the sample was
committed; `projects/queue-monitor/README.md` quotes both
statements and says how the blur was checked.

Note on the parking video: Commons marks it public domain on the grounds that footage from an
automated security camera has no author, and says itself that most jurisdictions have no clear
precedent for this. It is the weakest basis of all the samples; replace `assets/parking-occupancy/` if
that matters for your use.

</details>
