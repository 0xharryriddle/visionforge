"""Tests for projects/video-search: query mapping, moments, the index, search, the pipeline.

Model-free: synthetic indexes, a fake segmenter and a tiny synthetic video.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
import supervision as sv
from conftest import PROJECTS_DIR, REPO_ROOT, load_project_module

from core.config import load_config
from core.runner import run_pipeline
from core.video import VideoWriter

logic = load_project_module("video-search", "logic")
report = load_project_module("video-search", "report")
results_module = load_project_module("video-search", "results")
project = load_project_module("video-search", "pipeline")

VOCABULARY = logic.Vocabulary.from_file()
FPS = 10.0


def make_index(hits: dict[int, list[tuple]], *, frames: int = 100, step: int = 2,
               fps: float = FPS) -> logic.VideoIndex:
    """An index sampled every ``step`` frames; ``hits`` maps frame -> [(name, conf, box,
    track)]."""
    detections = [logic.Detection(frame, name, conf, box, track)
                  for frame, items in hits.items() for name, conf, box, track in items]
    return logic.VideoIndex(source="clip.mp4", width=640, height=360, fps=fps, frames=frames,
                            sampled=list(range(0, frames, step)), detections=detections)


BOX = (100.0, 100.0, 300.0, 250.0)


def thing(name: str, conf: float = 0.8, box=BOX, track: int = 1):
    return (name, conf, box, track)


# --- vocabulary, deny-list, synonym table -----------------------------------------------------

def test_vocabulary_file_is_the_prompt_free_vocabulary():
    assert len(VOCABULARY) == 4585
    assert {"person", "bus", "car", "truck", "lorry", "waste container"} <= set(
        name.lower() for name in VOCABULARY.names)


def test_every_denied_name_is_a_real_vocabulary_name():
    missing = [name for name in logic.DENIED if name not in VOCABULARY]
    assert missing == []


def test_every_synonym_target_is_a_vocabulary_name_or_a_table_term_and_never_denied():
    keys = {key.lower() for key in logic.SYNONYMS}
    for key, values in logic.SYNONYMS.items():
        assert not logic.is_denied(key), key
        for value in values:
            assert value in VOCABULARY or value.lower() in keys, (key, value)
            assert not logic.is_denied(value), (key, value)


def test_expansion_never_returns_a_denied_name():
    for key in logic.SYNONYMS:
        assert not any(logic.is_denied(name) for name in logic.expand(key, VOCABULARY))


def test_denied_queries_are_refused_with_the_reason():
    for query in ("woman", "Women", "the boys", "beard", "headscarf"):
        mapping = logic.map_query(query, VOCABULARY)
        assert mapping.status == "denied", query
        assert mapping.names == ()
    assert logic.map_query("men", VOCABULARY).reason == "gender"


def test_denied_names_are_left_out_of_the_list_and_of_search():
    index = make_index({0: [thing("woman"), thing("person", box=(0, 0, 50, 50), track=2)],
                        2: [thing("woman"), thing("person", box=(0, 0, 50, 50), track=2)]})
    assert [row["name"] for row in logic.name_rows(index)] == ["person"]
    assert logic.find_moments(index, ["woman"]) == []
    result = logic.search(index, "woman", VOCABULARY)
    assert result.status == "denied" and "Try 'person'" in result.message


def test_index_vocabulary_leaves_denied_names_out():
    names = project.index_vocabulary([], VOCABULARY)
    assert len(names) == len(VOCABULARY) - len(logic.DENIED)
    assert "woman" not in names and "person" in names
    assert project.index_vocabulary(["bus", "man"], VOCABULARY) == ["bus"]


def test_index_vocabulary_cannot_be_bypassed():
    # Spaces are trimmed and collapsed before the deny check, as the model backend does.
    assert project.index_vocabulary(["woman ", " man", "bus"], VOCABULARY) == ["bus"]
    assert project.index_vocabulary(["City  Bus"], VOCABULARY) == ["city bus"]
    # Free text is refused: a text-prompt model would look for exactly that.
    with pytest.raises(ValueError, match="old man"):
        project.index_vocabulary(["bus", "old man"], VOCABULARY)


def test_pipeline_refuses_model_synonyms():
    base = load_config(PROJECTS_DIR / "video-search" / "config.yaml", project.VideoSearchConfig)
    model = base.model.model_copy(update={"classes": ["tie"],
                                          "options": {"synonyms": {"tie": ["man", "woman"]}}})
    config = base.model_copy(update={"model": model})
    with pytest.raises(ValueError, match="synonyms"):
        project.VideoSearchPipeline(config)


@pytest.mark.parametrize(("query", "name"), [("planes", "plane"), ("caves", "cave"),
                                             ("tubes", "tube"), ("kites", "kite"),
                                             ("buses", "bus"), ("knives", "knife"),
                                             ("batteries", "battery"), ("benches", "bench")])
def test_plural_takes_the_right_singular(query, name):
    assert name in logic.map_query(query, VOCABULARY).names


# --- query mapping --------------------------------------------------------------------------

def test_exact_query():
    mapping = logic.map_query("Bus", VOCABULARY)
    assert mapping.status == "ok"
    assert mapping.names[0] == "bus" and "decker bus" in mapping.names


def test_plural_queries():
    assert logic.map_query("trucks", VOCABULARY).names[0] == "truck"
    assert logic.map_query("buses", VOCABULARY).names[0] == "bus"
    assert logic.map_query("people", VOCABULARY).names[0] == "person"
    assert logic.map_query("the umbrellas", VOCABULARY).names == ("umbrella",)
    assert logic.map_query("trash cans", VOCABULARY).names[0] == "waste container"
    assert "singular" in logic.map_query("trucks", VOCABULARY).how


def test_synonym_and_broader_queries():
    truck = logic.map_query("truck", VOCABULARY).names
    assert {"truck", "lorry", "trailer truck", "fire truck"} <= set(truck)
    lorry = logic.map_query("lorry", VOCABULARY).names
    assert lorry[0] == "lorry" and "truck" in lorry
    assert logic.map_query("suitcase", VOCABULARY).names == ("luggage",)
    vehicle = logic.map_query("vehicle", VOCABULARY).names
    assert {"vehicle", "car", "suv", "truck", "lorry", "bus", "van"} <= set(vehicle)
    assert "van" not in logic.map_query("car", VOCABULARY).names  # kinds, not neighbours


def test_unknown_query_gets_suggestions():
    mapping = logic.map_query("red car", VOCABULARY)
    assert mapping.status == "unknown" and mapping.suggestions[0] == "car"
    mapping = logic.map_query("umbrela", VOCABULARY)
    assert mapping.status == "unknown" and "umbrella" in mapping.suggestions
    mapping = logic.map_query("walking slowly", VOCABULARY)
    assert mapping.status == "unknown"
    assert all(not logic.is_denied(name) for name in mapping.suggestions)


def test_unknown_query_never_suggests_a_denied_name():
    assert "woman" not in logic.map_query("womn", VOCABULARY).suggestions


def test_parse_queries():
    assert logic.parse_queries("bus, trash can;bus\n dog ") == ["bus", "trash can", "dog"]
    assert logic.parse_queries(["a", " ", "b"]) == ["a", "b"]


# --- moments --------------------------------------------------------------------------------

def test_flicker_is_bridged_into_one_moment():
    # sampled every 2 frames (0.2 s); "bus" missing on two samples (0.4 s) in the middle
    hits = {f: [thing("bus")] for f in range(10, 40, 2) if f not in (20, 22)}
    moments = logic.find_moments(make_index(hits), ["bus"], "bus")
    assert len(moments) == 1
    assert moments[0].start_s == pytest.approx(1.0) and moments[0].end_s == pytest.approx(4.0)
    assert moments[0].hits == 13


def test_two_separate_moments():
    hits = {f: [thing("bus")] for f in [*range(0, 10, 2), *range(60, 70, 2)]}
    moments = logic.find_moments(make_index(hits), ["bus"], "bus")
    assert [(m.start_s, round(m.end_s, 2)) for m in moments] == [(0.0, 1.0), (6.0, 7.0)]
    assert [m.rank for m in moments] == [1, 2]  # same score: the earlier first


def test_one_frame_flicker_is_not_a_moment_and_threshold_applies():
    index = make_index({30: [thing("bus")], 50: [thing("bus", 0.2)], 52: [thing("bus", 0.2)]})
    assert logic.find_moments(index, ["bus"]) == []
    lower = logic.MomentSettings(confidence=0.1)
    assert len(logic.find_moments(index, ["bus"], settings=lower)) == 1
    single = logic.MomentSettings(min_hits=1)
    assert len(logic.find_moments(index, ["bus"], settings=single)) == 1


def test_synonyms_merge_into_one_moment_with_name_counts():
    hits = {0: [thing("truck")], 2: [thing("lorry")], 4: [thing("fire truck")],
            6: [thing("truck")]}
    result = logic.search(make_index(hits), "truck", VOCABULARY)
    assert result.status == "found" and len(result.moments) == 1
    assert result.moments[0].names == {"truck": 2, "lorry": 1, "fire truck": 1}


def test_several_objects_at_once_and_the_best_frame():
    small = (10.0, 10.0, 30.0, 30.0)
    big = (300.0, 100.0, 500.0, 300.0)
    edge = (0.0, 100.0, 200.0, 300.0)
    hits = {0: [thing("dog", 0.9, small, 1)],
            2: [thing("dog", 0.7, small, 1), thing("dog", 0.6, big, 2),
                thing("puppy" if "puppy" in VOCABULARY else "beagle", 0.5, edge, 3)],
            4: [thing("dog", 0.65, big, 2)]}
    moment = logic.search(make_index(hits), "dog", VOCABULARY).moments[0]
    assert moment.most_at_once == 3 and moment.tracks == 3
    assert moment.peak_conf == pytest.approx(0.9)
    # the big, confident box wins over the tiny but more confident one
    assert moment.best_frame == 4 and moment.best_box == big
    assert moment.where == "centre"


def test_where():
    assert logic.where((0, 0, 50, 50), 300, 300) == "top left"
    assert logic.where((250, 130, 300, 160), 300, 300) == "right"
    assert logic.where((120, 260, 180, 300), 300, 300) == "bottom centre"


def test_following_tracks_covers_frames_with_another_name():
    # one object: "bus" on 3 of 8 samples, "recreational vehicle" on the rest
    names = ["bus", "recreational vehicle", "recreational vehicle", "bus",
             "recreational vehicle", "recreational vehicle", "bus", "recreational vehicle"]
    hits = {f: [thing(name, track=7)] for f, name in zip(range(0, 80, 10), names, strict=True)}
    index = make_index(hits)
    plain = logic.find_moments(index, ["bus"])
    followed = logic.find_moments(index, ["bus"],
                                  settings=logic.MomentSettings(track_share=0.3))
    assert sum(m.hits for m in plain) == 0  # samples 1 s apart: no two bus hits are close
    assert len(followed) == 1 and followed[0].hits == 8
    strict = logic.find_moments(index, ["bus"], settings=logic.MomentSettings(track_share=0.5))
    assert strict == []


# --- search answers -------------------------------------------------------------------------

def test_known_word_not_in_this_video_is_not_found():
    index = make_index({0: [thing("car")], 2: [thing("car")]})
    result = logic.search(index, "bus", VOCABULARY)
    assert result.status == "not found" and result.moments == []
    assert "not found in this video" in result.message


def test_weak_detections_are_reported_as_not_found():
    index = make_index({0: [thing("bus", 0.2)], 2: [thing("bus", 0.2)]})
    result = logic.search(index, "bus", VOCABULARY)
    assert result.status == "not found" and result.seen == {"bus": 2}
    assert "weak" in result.message


def test_unknown_word_is_an_answer_with_suggestions():
    result = logic.search(make_index({}), "skyscrapr", VOCABULARY)
    assert result.status == "unknown" and "skyscraper" in result.message


def test_empty_index():
    index = make_index({})
    assert logic.search(index, "bus", VOCABULARY).status == "empty index"
    assert logic.name_rows(index) == []
    assert logic.find_moments(index, ["bus"]) == []
    rows = logic.moment_rows([logic.search(index, "bus", VOCABULARY)])
    assert rows[0]["status"] == "empty index"


def test_moment_and_count_rows():
    index = make_index({f: [thing("bus")] for f in range(0, 10, 2)})
    found = [logic.search(index, "bus", VOCABULARY), logic.search(index, "dog", VOCABULARY)]
    rows = logic.moment_rows(found)
    assert [(row["query"], row["status"]) for row in rows] == [("bus", "found"),
                                                               ("dog", "not found")]
    counts = logic.count_rows(index, found, 0.3)
    assert counts[0] == {"time_s": 0.0, "bus": 1, "dog": 0}
    assert len(counts) == len(index.sampled)


# --- index file and linking -----------------------------------------------------------------

def test_index_round_trip(tmp_path: Path):
    index = make_index({0: [thing("bus"), thing("person", 0.456, (1, 2, 3, 4), 2)],
                        2: [thing("bus")]})
    path = index.save(tmp_path / "x_index.json")
    loaded = logic.VideoIndex.load(path)
    assert loaded.sampled == index.sampled and loaded.fps == index.fps
    assert [(d.frame, d.name, d.conf, d.box, d.track) for d in loaded.detections] == [
        (0, "bus", 0.8, BOX, 1), (0, "person", 0.456, (1.0, 2.0, 3.0, 4.0), 2),
        (2, "bus", 0.8, BOX, 1)]
    with pytest.raises(ValueError, match="not a video-search index"):
        logic.VideoIndex.from_dict({"rows": []})


def test_track_linker_follows_overlapping_boxes_whatever_their_name():
    linker = logic.TrackLinker(0.3)
    first = linker.update([(0, 0, 10, 10), (50, 50, 60, 60)])
    second = linker.update([(51, 50, 61, 60), (1, 0, 11, 10), (200, 200, 210, 210)])
    assert second[:2] == [first[1], first[0]] and second[2] not in first
    assert linker.update([]) == []
    assert linker.update([(0, 0, 10, 10)])[0] not in first  # the link is to the last frame only


# --- pictures -------------------------------------------------------------------------------

def test_contact_sheet_and_timeline_draw():
    index = make_index({f: [thing("bus")] for f in range(0, 10, 2)})
    found = [logic.search(index, "bus", VOCABULARY), logic.search(index, "dog", VOCABULARY)]
    strip = report.timeline(index.duration_s, found, [[0.0, 0.2], []], index.step_s)
    assert strip.shape[0] > 100 and strip.shape[1] == 1600
    frame = np.zeros((360, 640, 3), np.uint8)
    picture = report.best_frame_picture(frame, found[0].moments[0], (0, 200, 0))
    assert picture.any()
    sheet = report.contact_sheet([("a", "b", picture, (0, 200, 0))], title="t")
    assert sheet.shape[2] == 3
    assert report.clock(75.25) == "1:15.2"


# --- the pipeline end to end, with a fake model ---------------------------------------------

class FakeSegmenter:
    """Finds red squares (named "bus", or "recreational vehicle" on odd frames) and green
    squares ("woman" - a denied name the pipeline must drop)."""

    device = "cpu"

    def __init__(self) -> None:
        self.calls = 0

    @property
    def class_names(self) -> dict[int, str]:
        return {0: "bus", 1: "recreational vehicle", 2: "woman"}

    def predict(self, frame: np.ndarray) -> sv.Detections:
        self.calls += 1
        boxes, ids = [], []
        for class_id, channel in ((0, 2), (2, 1)):
            mask = frame[..., channel] > 150
            if mask.sum() > 50:
                ys, xs = np.nonzero(mask)
                boxes.append([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1])
                ids.append(class_id if class_id == 2 or self.calls % 2 else 1)
        if not boxes:
            return sv.Detections.empty()
        return sv.Detections(xyxy=np.array(boxes, dtype=np.float32),
                             confidence=np.full(len(boxes), 0.8, dtype=np.float32),
                             class_id=np.array(ids))


def write_clip(path: Path) -> None:
    """4 s at 10 fps: a red square from 0.5 s to 1.5 s and from 2.5 s to 3.5 s, a green one
    all the time."""
    with VideoWriter(path, fps=FPS, crf=18) as writer:
        for index in range(40):
            frame = np.full((180, 320, 3), 40, dtype=np.uint8)
            if 5 <= index < 15 or 25 <= index < 35:
                cv2.rectangle(frame, (40 + index, 40), (100 + index, 100), (0, 0, 230), -1)
            cv2.rectangle(frame, (220, 100), (260, 160), (0, 230, 0), -1)
            writer.write(frame)


def make_config(tmp_path: Path, **search) -> project.VideoSearchConfig:
    return project.VideoSearchConfig(
        source=tmp_path / "clip.mp4", output_dir=tmp_path / "out",
        index={"every_s": 0.2}, search={"queries": ["bus"], **search})


def test_pipeline_writes_an_index_and_search_answers_from_it(tmp_path: Path):
    write_clip(tmp_path / "clip.mp4")
    config = make_config(tmp_path)
    segmenter = FakeSegmenter()
    pipeline = project.VideoSearchPipeline(config, segmenter=segmenter)
    result = run_pipeline(pipeline, config.source, config.output_dir)

    assert result.frames == 40 and segmenter.calls == 20  # every 2nd frame
    index_path = result.extras["index"]
    data = json.loads(index_path.read_text(encoding="utf-8"))
    assert data["format"] == "visionforge-video-search-index"
    assert "woman" not in data["names"]  # denied names are never stored
    assert data["sampled"] == list(range(0, 40, 2))
    assert {row["name"] for row in result.table} == {"bus", "recreational vehicle"}

    settings = config.search.moment_settings()
    found = results_module.answer(index_path, ["bus", "dog", "woman"], settings, VOCABULARY)
    bus, dog, woman = found.results
    # "bus" only on every other sample (0.4 s apart), bridged: two moments, from the first
    # "bus" sample to the end of the last
    assert [(round(m.start_s, 1), round(m.end_s, 1)) for m in bus.moments] == [
        (0.8, 1.4), (2.8, 3.4)]
    assert dog.status == "not found" and woman.status == "denied"
    files = results_module.write_outputs(found, config.output_dir, "clip", config.source,
                                         settings, video_mode="moments", pad_s=0.0)
    assert cv2.imread(str(files["sheet"])) is not None
    assert cv2.imread(str(files["timeline"])) is not None
    assert files["video"].is_file()
    moments_csv = files["moments"].read_text(encoding="utf-8").splitlines()
    assert moments_csv[0].startswith("query,moment,status,start_s")
    assert len(moments_csv) == 1 + 2 + 2  # header, two bus moments, dog, woman
    answers = json.loads(files["answers"].read_text(encoding="utf-8"))
    assert answers["queries"][0]["moments"][0]["best_name"] == "bus"

    # following the linked square: its "recreational vehicle" samples count too
    followed = config.search.model_copy(update={"follow_tracks": 0.3, "gap_s": 0.5})
    again = results_module.answer(index_path, ["bus"], followed.moment_settings(), VOCABULARY)
    assert [(round(m.start_s, 1), round(m.end_s, 1)) for m in again.results[0].moments] == [
        (0.6, 1.6), (2.6, 3.6)]


def test_search_does_not_import_torch_or_the_model():
    code = (
        "import sys; sys.path.insert(0, sys.argv[1]);"
        "import logic, results, report, pipeline;"
        "heavy = [m for m in ('torch', 'ultralytics', 'supervision') if m in sys.modules];"
        "print(','.join(heavy))"
    )
    folder = str(PROJECTS_DIR / "video-search")
    output = subprocess.run([sys.executable, "-c", code, folder], cwd=REPO_ROOT,
                            capture_output=True, text=True, check=True).stdout.strip()
    assert output == ""
