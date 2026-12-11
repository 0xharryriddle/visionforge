"""Video search: every decision, as plain functions over the index records. No model here.

The index (written once by the pipeline) holds every object the prompt-free YOLOE model saw in
the sampled frames: time, name, confidence, box and a link to the same object in the previous
sampled frame. A search reads only the index:

1. :func:`map_query` turns the words typed by the user into vocabulary names - exact name,
   singular of a plural, or the small table of synonyms and broader terms (:data:`SYNONYMS`);
   names that describe people by gender, age, ethnicity, religion or appearance
   (:data:`DENIED`) are never searched, and an unknown word gets suggestions;
2. :func:`find_moments` merges the matching detections into **moments** - time segments in
   which the thing is visible - with the peak confidence, how many at once, where, and the
   best frame;
3. :func:`search` puts the two together and says, in words, what happened ("not found" is an
   answer, not an error).

Only the standard library is imported, so a search starts fast and never loads torch.
"""

from __future__ import annotations

import difflib
import json
import math
import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

INDEX_FORMAT = "visionforge-video-search-index"
INDEX_VERSION = 1
COLUMNS = ("frame", "name", "conf_milli", "x0", "y0", "x1", "y1", "track")
VOCABULARY_FILE = Path(__file__).resolve().with_name("vocabulary.txt")

# --------------------------------------------------------------------------------------------
# Names that are never searched or listed
# --------------------------------------------------------------------------------------------

_DENIED_GROUPS: dict[str, tuple[str, ...]] = {
    "gender": (
        "man", "woman", "boy", "girl", "mr", "dude", "businessman", "business woman",
        "fashion girl", "flower girl", "mother", "father", "daughter", "grandfather",
        "grandmother", "bride", "groom", "bridesmaid", "king", "queen", "prince", "princess",
        "duchess", "maid", "geisha",
    ),
    "age": (
        "baby", "newborn", "toddler", "child", "child actor", "teenager", "youth", "adult",
        "senior", "grandparent",
    ),
    "ethnicity or nationality": ("French", "caribbean", "tribe", "afro"),
    "religion": (
        "monk", "nun", "bishop", "pope", "preacher", "prophet", "pilgrim", "disciple",
        "religion", "religious", "prayer", "worship", "headscarf", "veil", "skullcap",
    ),
    "traditional dress": ("sari", "kimono", "cheongsam", "hanfu", "kilt", "sombrero"),
    "appearance": (
        "beard", "bangs", "braid", "brunette", "freckle", "hair color", "hairstyle", "haircut",
        "long hair", "short hair", "pigtail", "ponytail", "shirtless", "tattoo", "scar",
        "wrinkle", "skin", "beautiful", "beauty", "stunning", "bodybuilder",
    ),
    "skin colour": ("black", "white", "brown", "yellow", "red", "tan"),
}
DENIED: dict[str, str] = {name.lower(): reason for reason, names in _DENIED_GROUPS.items()
                          for name in names}
"""Vocabulary names (lower case) that describe people by gender, age, ethnicity or nationality,
religion, traditional dress, appearance or skin colour, with the reason. They are left out of
the model's vocabulary when indexing, out of every search and out of ``--list``."""


def is_denied(name: str) -> bool:
    return name.strip().lower() in DENIED


def searchable(names: Iterable[str]) -> list[str]:
    """``names`` without the denied ones, in their order."""
    return [name for name in names if not is_denied(name)]


# --------------------------------------------------------------------------------------------
# Synonyms and broader terms
# --------------------------------------------------------------------------------------------

SYNONYMS: dict[str, tuple[str, ...]] = {
    # vehicles
    "vehicle": ("motor vehicle", "land vehicle", "emergency vehicle", "car", "truck", "bus",
                "van", "motorcycle", "tractor"),
    "car": ("family car", "sedan", "suv", "coupe", "convertible", "sports car", "race car",
            "muscle car", "police car", "taxi", "jeep", "limo", "concept car", "ford", "audi"),
    "automobile": ("car",),
    "cab": ("taxi",),
    "truck": ("lorry", "trailer truck", "fire truck", "garbage truck", "tow truck",
              "monster truck", "food truck"),
    "lorry": ("truck",),
    "pickup truck": ("truck",),
    "tipper truck": ("truck",),
    "fire engine": ("fire truck",),
    "van": ("minivan", "police van"),
    "bus": ("city bus", "tour bus", "decker bus", "school bus", "minibus"),
    "double decker": ("decker bus",),
    "coach bus": ("tour bus",),
    "motorcycle": ("motorbike", "moped", "scooter", "vespa", "dirt bike"),
    "motorbike": ("motorcycle",),
    "bicycle": ("mountain bike",),
    "bike": ("bicycle",),
    "train": ("passenger train", "bullet train", "steam train", "train car", "railcar",
              "subway", "steam locomotive"),
    "boat": ("sailboat", "motorboat", "speedboat", "rowboat", "canoe", "kayak", "yacht",
             "fishing boat", "ferry", "tugboat", "barge", "catamaran", "river boat", "lifeboat",
             "inflatable boat"),
    "ship": ("cargo ship", "container ship", "cruise ship", "passenger ship", "warship"),
    "airplane": ("plane",),
    "aeroplane": ("plane",),
    "aircraft": ("plane",),
    "plane": ("airliner", "jet", "fighter jet", "biplane", "seaplane", "cargo aircraft"),
    # people (kinds of people by what they do, never by who they are)
    "person": ("pedestrian", "passenger", "commuter", "tourist", "shopper", "customer",
               "spectator", "crowd", "worker", "hiker", "runner", "biker", "rider", "skier",
               "player", "athlete"),
    "human": ("person",),
    "pedestrian": ("person",),
    # things people carry
    "bag": ("handbag", "backpack", "shoulder bag", "tote bag", "shopping bag", "paper bag",
            "messenger bag", "clutch bag", "satchel", "duffel", "grocery bag", "luggage"),
    "handbag": ("clutch bag", "shoulder bag", "tote bag"),
    "purse": ("handbag",),
    "rucksack": ("backpack",),
    "knapsack": ("backpack",),
    "suitcase": ("luggage",),
    "baggage": ("luggage",),
    "parasol": ("umbrella", "sunshade"),
    "pram": ("baby carriage",),
    "stroller": ("baby carriage",),
    "pushchair": ("baby carriage",),
    # street furniture
    "trash can": ("waste container", "bin", "recycling bin", "garbage"),
    "garbage can": ("trash can",),
    "rubbish bin": ("trash can",),
    "litter bin": ("trash can",),
    "dustbin": ("trash can",),
    "wastebasket": ("trash can",),
    "waste bin": ("trash can",),
    "traffic sign": ("road sign", "street sign", "stop sign", "speed limit sign",
                     "warning sign", "parking sign"),
    "road sign": ("traffic sign",),
    "traffic light": ("stop light",),
    "traffic signal": ("traffic light",),
    "street lamp": ("street light", "lamp post"),
    "bench": ("park bench",),
    "shopping cart": ("trolley",),
    "shopping trolley": ("shopping cart",),
    # animals
    "animal": ("mammal", "bird", "dog", "cat", "horse", "cow", "sheep", "goat", "pig", "deer",
               "bear", "wolf", "fox", "livestock", "pet", "wildlife"),
    "dog": ("dog breed", "street dog", "guard dog", "police dog", "german shepherd",
            "golden retriever", "labrador", "retriever", "husky", "beagle", "bulldog",
            "French bulldog", "poodle", "pug", "corgi", "dachshund", "chihuahua", "dalmatian",
            "doberman", "rottweiler", "pitbull", "pomeranian", "samoyed", "schnauzer",
            "shiba inu", "Border collie", "sheepdog", "greyhound", "cocker", "bichon"),
    "puppy": ("dog",),
    "cat": ("tabby", "siamese", "persian cat", "American shorthair", "english shorthair"),
    "kitten": ("cat",),
    "cow": ("cattle", "calf", "bull", "horned cow"),
    "cattle": ("cow",),
    "horse": ("pony", "stallion", "mare"),
    "sheep": ("lamb", "ewe", "ram", "black sheep"),
    "bird": ("water bird", "seabird", "pigeon", "sparrow", "gull", "crow", "duck", "goose",
             "swan", "mallard", "heron", "egret"),
}
"""Query term -> vocabulary names (or other terms of this table) that it also finds.

The prompt-free vocabulary splits one kind of object over several near-synonyms ("car",
"family car", "suv", "sedan") and gives every box only its single best name, so a query for
"car" has to ask for all of them. Each entry lists the names that are the same thing, a kind
of it, or (for words such as "lorry" and "rucksack" that are not in the vocabulary) the name
it is called there. Entries expand recursively: "vehicle" finds "car", and so "suv"."""

IRREGULAR_PLURALS = {
    "people": "person", "persons": "person", "men": "man", "women": "woman",
    "children": "child", "mice": "mouse", "geese": "goose", "feet": "foot", "teeth": "tooth",
    "oxen": "ox", "cacti": "cactus", "knives": "knife", "leaves": "leaf", "wolves": "wolf",
    "calves": "calf", "shelves": "shelf", "loaves": "loaf", "lives": "life",
    "buses": "bus", "busses": "bus", "sheep": "sheep", "deer": "deer", "fish": "fish",
}
STOP_WORDS = ("a", "an", "the", "some", "any")


def normalise(text: str) -> str:
    """Lower case, single spaces, no leading article: ``"  The  Trucks "`` -> ``"trucks"``."""
    words = re.sub(r"[^\w\s'-]", " ", str(text).lower()).split()
    while len(words) > 1 and words[0] in STOP_WORDS:
        words = words[1:]
    return " ".join(words)


def singular_forms(phrase: str) -> list[str]:
    """Possible singulars of ``phrase``, most likely first (only the last word changes)."""
    *head, last = phrase.split(" ") if phrase else [""]
    candidates: list[str] = []
    if last in IRREGULAR_PLURALS:
        candidates.append(IRREGULAR_PLURALS[last])
    # Most plurals just add "-s" ("planes", "caves", "cookies"), so that is tried first; the
    # other forms only matter when it gives no name ("buses", "batteries", "shelves").
    if last.endswith("s") and not last.endswith("ss") and len(last) > 2:
        candidates.append(last[:-1])
    if last.endswith("ies") and len(last) > 4:
        candidates.append(last[:-3] + "y")
    if last.endswith("ves") and len(last) > 4:
        candidates += [last[:-3] + "f", last[:-3] + "fe"]
    if last.endswith("es") and len(last) > 3:
        candidates.append(last[:-2])
    prefix = " ".join(head)
    return list(dict.fromkeys(f"{prefix} {word}".strip() for word in candidates))


def parse_queries(text: str | Iterable[str]) -> list[str]:
    """Split ``"bus, trash can; dog"`` (or a list) into queries, keeping the order, no repeats."""
    pieces = re.split(r"[,;\n]", text) if isinstance(text, str) else list(text)
    queries: list[str] = []
    for piece in pieces:
        query = " ".join(str(piece).split())
        if query and normalise(query) not in {normalise(q) for q in queries}:
            queries.append(query)
    return queries


@dataclass(frozen=True)
class QueryMapping:
    """What a query was turned into."""

    query: str
    status: str
    """``"ok"`` (``names`` holds the vocabulary names to look for), ``"denied"`` or
    ``"unknown"``."""
    names: tuple[str, ...] = ()
    how: str = ""
    """``"exact"``, ``"singular of ..."``, ``"synonyms"`` ... (for the table)."""
    suggestions: tuple[str, ...] = ()
    reason: str = ""


class Vocabulary:
    """The model's names, case-insensitive, with the denied ones set apart."""

    def __init__(self, names: Iterable[str]) -> None:
        self.names = [str(name) for name in names]
        self.by_lower = {name.lower(): name for name in self.names}

    @classmethod
    def from_file(cls, path: str | Path = VOCABULARY_FILE) -> Vocabulary:
        lines = Path(path).read_text(encoding="utf-8").splitlines()
        return cls(line.strip() for line in lines if line.strip())

    def __contains__(self, name: object) -> bool:
        return str(name).lower() in self.by_lower

    def __len__(self) -> int:
        return len(self.names)

    def spelling(self, name: str) -> str | None:
        return self.by_lower.get(name.lower())

    def allowed(self) -> list[str]:
        return searchable(self.names)


def expand(term: str, vocabulary: Vocabulary, table: Mapping[str, Sequence[str]] = SYNONYMS
           ) -> list[str]:
    """Vocabulary names that ``term`` stands for: itself (if a name) and, recursively, the
    entries of ``table``. Denied names never come out."""
    lower_table = {key.lower(): values for key, values in table.items()}
    names: list[str] = []
    seen: set[str] = set()
    stack = [term.lower()]
    while stack:
        current = stack.pop(0)
        if current in seen:
            continue
        seen.add(current)
        spelled = vocabulary.spelling(current)
        if spelled is not None and not is_denied(spelled):
            names.append(spelled)
        stack.extend(value.lower() for value in lower_table.get(current, ()))
    return list(dict.fromkeys(names))


def suggest(query: str, vocabulary: Vocabulary, table: Mapping[str, Sequence[str]] = SYNONYMS,
            limit: int = 6) -> list[str]:
    """Searchable names close to an unknown query: names inside it ("red car" -> "car"), then
    names and table terms spelled like it ("lemmon" -> "lemon")."""
    phrase = normalise(query)
    words = phrase.split()
    candidates = {name.lower(): name for name in vocabulary.allowed()}
    candidates.update({key.lower(): key for key in table})
    found: list[str] = []
    for size in range(len(words), 0, -1):  # longest sub-phrases first
        for start in range(len(words) - size + 1):
            part = " ".join(words[start:start + size])
            for form in (part, *singular_forms(part)):
                if form in candidates and form != phrase and not is_denied(form):
                    found.append(candidates[form])
    found += [candidates[match] for match in
              difflib.get_close_matches(phrase, list(candidates), n=limit, cutoff=0.75)]
    if len(found) < 2:
        found += [candidates[match] for match in
                  difflib.get_close_matches(phrase, list(candidates), n=limit, cutoff=0.6)]
    return [name for name in dict.fromkeys(found) if not is_denied(name)][:limit]


def map_query(query: str, vocabulary: Vocabulary,
              table: Mapping[str, Sequence[str]] = SYNONYMS) -> QueryMapping:
    """Turn one query into vocabulary names (see :class:`QueryMapping`)."""
    phrase = normalise(query)
    lower_table = {key.lower() for key in table}
    for form, how in ((phrase, ""), *((form, f"singular '{form}'")
                                      for form in singular_forms(phrase))):
        if not form:
            continue
        if is_denied(form):
            return QueryMapping(query, "denied", reason=DENIED[form])
        if form in vocabulary or form in lower_table:
            names = tuple(expand(form, vocabulary, table))
            if not names:
                break
            parts = [how] if how else []
            parts.append("exact" if names == (vocabulary.spelling(form),) else
                         f"{len(names)} names (synonyms and kinds)")
            return QueryMapping(query, "ok", names, how=", ".join(parts))
    return QueryMapping(query, "unknown", suggestions=tuple(suggest(query, vocabulary, table)))


# --------------------------------------------------------------------------------------------
# The index
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Detection:
    """One object in one sampled frame."""

    frame: int
    name: str
    conf: float
    box: tuple[float, float, float, float]
    track: int = -1


@dataclass
class VideoIndex:
    """Everything the model saw, as loaded from ``<stem>_index.json``."""

    source: str
    width: int
    height: int
    fps: float
    frames: int
    sampled: list[int]
    """Indices of the frames the model looked at, increasing."""
    detections: list[Detection]
    model: dict = field(default_factory=dict)

    @property
    def duration_s(self) -> float:
        return self.frames / self.fps if self.fps else 0.0

    @property
    def step_s(self) -> float:
        """Typical time between two sampled frames."""
        if len(self.sampled) < 2:
            return 1.0 / self.fps if self.fps else 0.0
        gaps = sorted(b - a for a, b in zip(self.sampled, self.sampled[1:], strict=False))
        return gaps[len(gaps) // 2] / self.fps

    def time(self, frame: int) -> float:
        return frame / self.fps

    def to_dict(self) -> dict:
        names = sorted({d.name for d in self.detections})
        lookup = {name: i for i, name in enumerate(names)}
        rows = [[d.frame, lookup[d.name], round(d.conf * 1000), *(round(v) for v in d.box),
                 d.track] for d in self.detections]
        data = {
            "format": INDEX_FORMAT,
            "version": INDEX_VERSION,
            "source": self.source,
            "video": {"width": self.width, "height": self.height, "fps": round(self.fps, 4),
                      "frames": self.frames, "duration_s": round(self.duration_s, 3)},
            "model": self.model,
            "sampled": self.sampled,
            "names": names,
            "columns": list(COLUMNS),
            "rows": rows,
        }
        return data

    @classmethod
    def from_dict(cls, data: Mapping) -> VideoIndex:
        if data.get("format") != INDEX_FORMAT:
            raise ValueError("not a video-search index (no 'format: "
                             f"{INDEX_FORMAT}' field)")
        if int(data.get("version", 0)) > INDEX_VERSION:
            raise ValueError(f"index version {data['version']} is newer than this code "
                             f"({INDEX_VERSION})")
        names = list(data["names"])
        video = data["video"]
        detections = [Detection(int(frame), names[int(name)], conf / 1000.0,
                                (float(x0), float(y0), float(x1), float(y1)), int(track))
                      for frame, name, conf, x0, y0, x1, y1, track in data["rows"]]
        return cls(source=str(data.get("source", "")), width=int(video["width"]),
                   height=int(video["height"]), fps=float(video["fps"]),
                   frames=int(video["frames"]), sampled=[int(f) for f in data["sampled"]],
                   detections=detections, model=dict(data.get("model", {})))

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        text = json.dumps(self.to_dict(), separators=(",", ":"))
        # one row per line: still compact, but readable and diff-friendly
        text = text.replace("],[", "],\n[")
        path.write_text(text + "\n", encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: str | Path) -> VideoIndex:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def box_iou(a: Sequence[float], b: Sequence[float]) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


class TrackLinker:
    """Links each box to the most overlapping box of the previous sampled frame (any name).

    Greedy, by IoU: cheap, and enough to say "the same object, seen again 0.25 s later" - the
    same object may change its name from one frame to the next ("car", then "suv").
    """

    def __init__(self, min_iou: float = 0.3) -> None:
        self.min_iou = min_iou
        self.previous: list[tuple[tuple[float, float, float, float], int]] = []
        self.next_id = 0

    def update(self, boxes: Sequence[Sequence[float]]) -> list[int]:
        pairs = sorted(((box_iou(box, old), i, j) for i, box in enumerate(boxes)
                        for j, (old, _) in enumerate(self.previous)), reverse=True)
        ids = [-1] * len(boxes)
        used: set[int] = set()
        for iou, i, j in pairs:
            if iou < self.min_iou:
                break
            if ids[i] == -1 and j not in used:
                ids[i] = self.previous[j][1]
                used.add(j)
        for i, track in enumerate(ids):
            if track == -1:
                ids[i] = self.next_id
                self.next_id += 1
        self.previous = [(tuple(float(v) for v in box), track)
                         for box, track in zip(boxes, ids, strict=True)]
        return ids


# --------------------------------------------------------------------------------------------
# Moments
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class MomentSettings:
    confidence: float = 0.3
    """Hits below this confidence are ignored."""
    gap_s: float = 1.0
    """Two hits closer than this (after the first one's sample interval) are one moment."""
    min_hits: int = 2
    """A moment needs hits on at least this many sampled frames (one-frame flickers are
    dropped)."""
    track_share: float | None = None
    """Follow linked objects: when at least this share of a track's detections carry a
    searched name, the track's other detections count as hits too, whatever name the model
    gave them on those frames (the bus that is "bus" on some frames and "recreational vehicle"
    on the others). ``None`` matches names only."""


@dataclass
class Moment:
    """A time segment in which the thing searched for is visible."""

    query: str
    start_s: float
    end_s: float
    hits: int
    """Sampled frames with at least one hit."""
    peak_conf: float
    most_at_once: int
    names: dict[str, int]
    """Vocabulary name -> number of hits under that name."""
    tracks: int
    """Distinct linked objects among the hits."""
    best_frame: int
    best_s: float
    best_box: tuple[float, float, float, float]
    best_name: str
    best_conf: float
    where: str
    score: float
    rank: int = 0
    """1 = the best moment of its query (by peak confidence x sqrt(hits))."""
    frame_hits: dict[int, list[Detection]] = field(default_factory=dict, repr=False)
    """The hits of every sampled frame of the moment (for drawing)."""

    @property
    def duration_s(self) -> float:
        return self.end_s - self.start_s


def where(box: Sequence[float], width: int, height: int) -> str:
    """Coarse position of a box's centre: ``"top left"``, ``"middle"``, ``"bottom right"``."""
    cx = (box[0] + box[2]) / 2 / max(width, 1)
    cy = (box[1] + box[3]) / 2 / max(height, 1)
    row = "top" if cy < 1 / 3 else "bottom" if cy > 2 / 3 else "middle"
    col = "left" if cx < 1 / 3 else "right" if cx > 2 / 3 else "centre"
    if row == "middle" and col == "centre":
        return "centre"
    return f"{row} {col}" if row != "middle" else col


def frame_score(conf: float, box: Sequence[float], width: int, height: int) -> float:
    """How good a frame is to show a hit: confident, not tiny, not cut by the frame edge.

    ``conf`` x ``sqrt(area / 5 % of the frame)`` (capped at 1) x 0.7 when the box touches the
    edge of the picture.
    """
    area = max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1]) / max(width * height, 1)
    size = min(1.0, math.sqrt(area / 0.05))
    margin = 2.0
    cut = (box[0] <= margin or box[1] <= margin or box[2] >= width - margin
           or box[3] >= height - margin)
    return conf * size * (0.7 if cut else 1.0)


def find_moments(index: VideoIndex, names: Iterable[str], query: str = "",
                 settings: MomentSettings | None = None) -> list[Moment]:
    """Merge the detections of ``names`` into moments (in time order, ranked by score).

    A hit on sampled frame ``f`` stands for the interval up to the next sampled frame. Hits
    whose intervals are separated by at most ``gap_s`` belong to one moment, so a thing that
    flickers out of the model's view for a frame or two stays one moment; a moment with fewer
    than ``min_hits`` sampled frames is dropped.
    """
    settings = settings or MomentSettings()
    wanted = {name.lower() for name in names if not is_denied(name)}
    confident = [d for d in index.detections if d.conf >= settings.confidence]
    followed: set[int] = set()
    if settings.track_share is not None:
        total: Counter = Counter(d.track for d in confident if d.track >= 0)
        named: Counter = Counter(d.track for d in confident
                                 if d.track >= 0 and d.name.lower() in wanted)
        followed = {track for track, hits in named.items()
                    if hits >= settings.min_hits
                    and hits / total[track] >= settings.track_share - 1e-9}
    by_frame: dict[int, list[Detection]] = {}
    for detection in confident:
        if detection.name.lower() in wanted or detection.track in followed:
            by_frame.setdefault(detection.frame, []).append(detection)
    if not by_frame:
        return []
    step = index.step_s
    frames = sorted(by_frame)
    groups: list[list[int]] = [[frames[0]]]
    for frame in frames[1:]:
        previous_end = index.time(groups[-1][-1]) + step
        if index.time(frame) - previous_end <= settings.gap_s + 1e-9:
            groups[-1].append(frame)
        else:
            groups.append([frame])

    moments: list[Moment] = []
    for group in groups:
        if len(group) < settings.min_hits:
            continue
        hits = [d for frame in group for d in by_frame[frame]]
        best = max(hits, key=lambda d: (frame_score(d.conf, d.box, index.width, index.height),
                                        -d.frame))
        peak = max(d.conf for d in hits)
        start = index.time(group[0])
        end = min(index.time(group[-1]) + step, index.duration_s)
        moments.append(Moment(
            query=query, start_s=start, end_s=max(end, start), hits=len(group),
            peak_conf=peak,
            most_at_once=max(len(by_frame[frame]) for frame in group),
            names=dict(Counter(d.name for d in hits).most_common()),
            tracks=len({d.track for d in hits}),
            best_frame=best.frame, best_s=index.time(best.frame), best_box=best.box,
            best_name=best.name, best_conf=best.conf,
            where=where(best.box, index.width, index.height),
            score=peak * math.sqrt(len(group)),
            frame_hits={frame: by_frame[frame] for frame in group},
        ))
    for rank, moment in enumerate(sorted(moments, key=lambda m: -m.score), start=1):
        moment.rank = rank
    return moments


# --------------------------------------------------------------------------------------------
# Search
# --------------------------------------------------------------------------------------------


@dataclass
class SearchResult:
    query: str
    mapping: QueryMapping
    status: str
    """``"found"``, ``"not found"`` (known names, none in this video), ``"unknown"`` (no
    vocabulary name), ``"denied"`` or ``"empty index"``."""
    moments: list[Moment]
    seen: dict[str, int]
    """Searched names that the index contains, with their number of detections."""
    message: str


def search(index: VideoIndex, query: str, vocabulary: Vocabulary,
           settings: MomentSettings | None = None,
           table: Mapping[str, Sequence[str]] = SYNONYMS) -> SearchResult:
    """Answer one query from the index alone."""
    settings = settings or MomentSettings()
    mapping = map_query(query, vocabulary, table)
    if mapping.status == "denied":
        return SearchResult(query, mapping, "denied", [], {}, (
            f"'{query}' describes people by {mapping.reason}; this search finds kinds of "
            "objects, not people by who they are or how they look. Try 'person'."))
    if mapping.status == "unknown":
        hint = f" Closest names: {', '.join(mapping.suggestions)}." if mapping.suggestions \
            else ""
        return SearchResult(query, mapping, "unknown", [], {}, (
            f"'{query}' is not in the model's {len(vocabulary):,}-name vocabulary and maps to "
            f"none of its names.{hint}"))
    if not index.detections:
        return SearchResult(query, mapping, "empty index", [], {},
                            "The index is empty: the model saw nothing in this video.")
    counts = Counter(d.name for d in index.detections)
    lower = {name.lower(): name for name in counts}
    seen = {lower[name.lower()]: counts[lower[name.lower()]] for name in mapping.names
            if name.lower() in lower}
    moments = find_moments(index, mapping.names, query, settings)
    searched = ", ".join(mapping.names[:8]) + (" ..." if len(mapping.names) > 8 else "")
    if moments:
        total = sum(m.duration_s for m in moments)
        message = (f"'{query}': {len(moments)} moment(s), {total:.1f} s in all "
                   f"(searched: {searched}).")
        return SearchResult(query, mapping, "found", moments, seen, message)
    if seen:
        weak = ", ".join(f"{name} x{count}" for name, count in seen.items())
        message = (f"'{query}': not found at confidence {settings.confidence:.2f} "
                   f"(only weak or one-frame detections: {weak}).")
    else:
        message = f"'{query}': not found in this video (searched: {searched})."
    return SearchResult(query, mapping, "not found", [], seen, message)


def name_rows(index: VideoIndex, confidence: float = 0.3, limit: int | None = None
              ) -> list[dict]:
    """What the index contains, most frequent first (denied names left out): for ``--list``.

    ``frames`` is the number of sampled frames with the name at ``confidence`` or more,
    ``share_pct`` that number as a share of all sampled frames.
    """
    frames: dict[str, set[int]] = {}
    peak: dict[str, float] = {}
    first: dict[str, int] = {}
    last: dict[str, int] = {}
    for d in index.detections:
        if d.conf < confidence or is_denied(d.name):
            continue
        frames.setdefault(d.name, set()).add(d.frame)
        peak[d.name] = max(peak.get(d.name, 0.0), d.conf)
        first[d.name] = min(first.get(d.name, d.frame), d.frame)
        last[d.name] = max(last.get(d.name, d.frame), d.frame)
    total = max(len(index.sampled), 1)
    order = sorted(frames, key=lambda n: (-len(frames[n]), n))
    rows = [{"name": name, "frames": len(frames[name]),
             "share_pct": round(100 * len(frames[name]) / total, 1),
             "first_s": round(index.time(first[name]), 2),
             "last_s": round(index.time(last[name]), 2),
             "peak_conf": round(peak[name], 2)} for name in order]
    return rows[:limit] if limit else rows


def moment_rows(results: Sequence[SearchResult]) -> list[dict]:
    """One row per moment of every query, in query then time order (for the CSV and the
    on-screen table); a query without moments gets one row saying why."""
    rows: list[dict] = []
    for result in results:
        if not result.moments:
            rows.append({"query": result.query, "moment": "-", "status": result.status,
                         "start_s": "", "end_s": "", "duration_s": "", "peak_conf": "",
                         "most_at_once": "", "where": "", "best_s": "", "names": ""})
            continue
        for number, m in enumerate(result.moments, start=1):
            rows.append({
                "query": result.query, "moment": number, "status": result.status,
                "start_s": round(m.start_s, 2), "end_s": round(m.end_s, 2),
                "duration_s": round(m.duration_s, 2), "peak_conf": round(m.peak_conf, 2),
                "most_at_once": m.most_at_once, "where": m.where,
                "best_s": round(m.best_s, 2),
                "names": " / ".join(f"{n} {c}" for n, c in list(m.names.items())[:3]),
            })
    return rows


def count_rows(index: VideoIndex, results: Sequence[SearchResult],
               confidence: float) -> list[dict]:
    """Per sampled frame, how many of each query's things are in view: ``time_s`` + one column
    per query (what ``core.report`` charts)."""
    columns = {r.query: {name.lower() for name in r.mapping.names} for r in results}
    per_frame: dict[int, Counter] = {frame: Counter() for frame in index.sampled}
    for d in index.detections:
        if d.conf < confidence:
            continue
        for query, names in columns.items():
            if d.name.lower() in names and d.frame in per_frame:
                per_frame[d.frame][query] += 1
    return [{"time_s": round(index.time(frame), 3),
             **{query: per_frame[frame][query] for query in columns}}
            for frame in index.sampled]


def coverage(moments: Sequence[Moment], seconds: Iterable[float]) -> list[bool]:
    """For each time in ``seconds``, whether a moment covers it (used to score the gate)."""
    return [any(m.start_s - 1e-9 <= s < m.end_s + 1e-9 for m in moments) for s in seconds]
