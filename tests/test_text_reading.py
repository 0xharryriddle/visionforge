"""Text reading: model-free tests of string normalisation, voting, linking readings across
frames, settling, fragments and search, plus one end-to-end run with a fake text spotter.

The end-to-end test draws a synthetic yard: a red "sign" that moves right, a blue one that stays
put and then disappears, and a green blob on one frame only. A colour-threshold spotter stands in
for YOLO + PP-OCR: it finds the coloured rectangles and "reads" each by its colour, misreading
the red sign now and then - so voting, linking, the one-frame-garbage rule, settling and the
search all run on known input without weights.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from conftest import PROJECTS_DIR, load_project_module

from core.config import load_config
from core.runner import run_pipeline
from core.video import VideoWriter, video_info

logic = load_project_module("text-reading", "logic")


def reading(time_s: float, text: str, box=(100, 100, 200, 130), confidence=0.9, frame=None,
            read=True):
    return logic.Reading(time_s=time_s, frame=round(time_s * 10) if frame is None else frame,
                         text=text, confidence=confidence, box=tuple(float(v) for v in box),
                         read=read)


# -- strings ---------------------------------------------------------------------------------


def test_normalise_keeps_the_text_and_match_key_ignores_case_accents_and_punctuation():
    assert logic.normalise("  Hamburg \t Süd ") == "Hamburg Süd"
    assert logic.normalise("ＵＥＴＵ") == "UETU"  # full-width letters (NFKC)
    assert logic.match_key("Hamburg Süd") == "HAMBURGSUD"
    assert logic.match_key("CU.CAP") == logic.match_key("cu cap") == "CUCAP"
    assert logic.match_key("...") == ""
    assert logic.to_ascii("SÜD 東京") == "SUD ??"


def test_edit_distance_and_similarity():
    assert logic.levenshtein("504274", "5O4274") == 1
    assert logic.levenshtein("HAMBURG", "HAMB") == 3
    assert logic.levenshtein("", "ABC") == 3
    assert logic.similarity("UETU", "UETU") == 1.0
    assert logic.similarity("504274", "5O4274") == pytest.approx(5 / 6)
    assert logic.similarity("", "UETU") == 0.0
    assert logic.best_window_similarity("SUD", "HAMBURGSUD") == 1.0
    assert logic.best_window_similarity("SUO", "HAMBURGSUD") == pytest.approx(2 / 3)
    assert logic.best_window_similarity("MAERSK", "MAERS") == pytest.approx(5 / 6)


def test_vote_fixes_a_flickering_character():
    text, agreement = logic.vote(["504274", "5O4274", "504274", "504Z74"])
    assert text == "504274"
    assert agreement == pytest.approx(0.5)
    # Per position, so two readings each wrong in a different place still give the right text.
    assert logic.vote(["HAMBVRG", "HAMBURG", "HANBURG"])[0] == "HAMBURG"


def test_vote_weighs_by_confidence_and_picks_the_common_length():
    text, _ = logic.vote(["TEREX", "TEEX", "TEEX"], [0.99, 0.4, 0.4])
    assert text == "TEREX"  # 0.99 > 0.8 for length 5 vs 4
    assert logic.vote(["NET", "NET", "NETT"])[0] == "NET"
    assert logic.vote(["Süd", "SUD"], [0.9, 0.5]) == ("Süd", pytest.approx(1.0))  # same key
    assert logic.vote([]) == ("", 0.0)
    with pytest.raises(ValueError):
        logic.vote(["A"], [1, 2])


# -- linking ---------------------------------------------------------------------------------


def test_readings_of_one_text_are_linked_while_it_moves():
    log = logic.TextLog()
    for step in range(6):
        x = 100 + 20 * step  # 20 px per read: less than one text height (30 px)
        log.update([reading(step / 10, "UETU" if step != 3 else "UFTU", (x, 100, x + 100, 130))])
    assert len(log.entries) == 1
    entry = log.entries[0]
    assert entry.text == "UETU" and len(entry.reads) == 6
    assert entry.first.time_s == 0 and entry.last.time_s == pytest.approx(0.5)
    assert entry.variants() == ["UETU", "UFTU"]


def test_a_camera_pan_is_estimated_from_the_boxes_and_texts_stay_linked():
    words = {"NET": (100, 300), "TARE": (100, 270), "MAX": (100, 240), "UETU": (300, 180)}

    def frame(time_s, dx, missing=()):
        return [reading(time_s, text, (x + dx, y, x + dx + 20, y + 16))
                for text, (x, y) in words.items() if text not in missing]

    log = logic.TextLog()
    log.update(frame(0.0, 0))
    # 0.1 s later the camera has panned 50 px (3 text heights): too far for max_shift
    # alone, so without following the camera every word would start a new entry.
    moved = frame(0.1, 50)
    assert log.follow([r.box for r in moved], 0.1) == pytest.approx((50.0, 0.0))
    assert log.update(moved) == [1, 2, 3, 4]
    plain = logic.TextLog()
    plain.update(frame(0.0, 0))
    assert plain.update(frame(0.1, 50)) == [5, 6, 7, 8]
    # NET is missed while the camera pans on; the pan adds up, so it is still found.
    log.follow([r.box for r in frame(0.2, 100, missing=["NET"])], 0.2)
    log.update(frame(0.2, 100, missing=["NET"]))
    log.follow([r.box for r in frame(0.3, 150)], 0.3)
    assert log.camera == pytest.approx((150.0, 0.0))
    assert log.update(frame(0.3, 150)) == [1, 2, 3, 4]
    # One box on its own (a truck driving off) does not drag the median.
    boxes = [r.box for r in frame(0.2, 0)] + [(600, 400, 640, 420)]
    previous = [r.box for r in frame(0.1, 0)] + [(560, 400, 600, 420)]
    assert logic.estimate_shift(boxes, previous) == (0.0, 0.0)
    assert logic.estimate_shift(boxes[:1], previous) == (0.0, 0.0), "one pair is not enough"


def test_same_text_at_two_places_gives_two_entries_and_a_different_text_is_not_merged():
    log = logic.TextLog()
    ids = log.update([reading(0.0, "MAERSK", (0, 0, 100, 30)),
                      reading(0.0, "MAERSK", (500, 0, 600, 30))])
    assert ids == [1, 2]
    # Same place, but the container was swapped: a different string starts a new entry.
    assert log.update([reading(0.1, "HANJIN", (0, 0, 100, 30)),
                       reading(0.1, "MAERSK", (502, 0, 602, 30))]) == [3, 2]


def test_a_text_unseen_for_longer_than_the_gap_starts_a_new_entry():
    log = logic.TextLog(logic.LinkSettings(max_gap_s=1.0))
    log.update([reading(0.0, "TEREX")])
    log.update([reading(0.9, "TEREX")])
    log.update([reading(2.5, "TEREX")])
    assert [len(entry.reads) for entry in log.entries] == [2, 1]
    with pytest.raises(ValueError, match="one frame"):
        log.update([reading(3.0, "A"), reading(3.1, "B")])
    with pytest.raises(ValueError, match="sight"):
        log.update([reading(3.0, "TEREX", read=False)])


def test_one_frame_garbage_and_too_short_texts_are_not_confirmed():
    log = logic.TextLog()
    for step in range(4):
        found = [reading(step / 10, "HANJIN", (0, 0, 120, 30)),
                 reading(step / 10, "I", (300, 0, 310, 30))]
        if step == 2:
            found.append(reading(0.2, "xq7", (600, 300, 640, 320)))
        log.update(found)
    texts = [entry.text for entry in log.confirmed(min_readings=3, min_length=2)]
    assert texts == ["HANJIN"]
    assert len(log.confirmed(min_readings=1, min_length=1)) == 3


def test_fragments_of_a_longer_text_are_dropped():
    log = logic.TextLog()
    for step in range(3):
        log.update([reading(step / 10, "HAMBURG", (0, 0, 210, 40)),
                    reading(step / 10, "HAMB", (0, 2, 115, 38))])
    log.update([reading(0.3, "SUD", (300, 0, 360, 40))])  # outside: not a fragment
    log.update([reading(0.4, "SUD", (300, 0, 360, 40))])
    log.update([reading(0.5, "SUD", (300, 0, 360, 40))])
    entries = log.confirmed(min_readings=3)
    assert [entry.text for entry in entries] == ["HAMBURG", "SUD"]
    assert [entry.text for entry in logic.fragments(log.entries)] == ["HAMB"]
    assert len(log.confirmed(min_readings=3, drop_fragments=False)) == 3


# -- settling ----------------------------------------------------------------------------------


def test_a_settled_text_is_sighted_without_reading_until_it_is_due_again():
    settle = logic.SettleSettings(min_reads=3, min_agreement=0.75, min_iou=0.6,
                                  reread_after_s=1.0)
    log = logic.TextLog()
    box = (100, 100, 200, 130)
    for step in range(2):
        log.update([reading(step / 10, "TEREX", box)])
    assert log.settled_matches([box], 0.2, settle) == {}, "two readings are not enough"
    log.update([reading(0.2, "TEREX", box)])
    entry = log.entries[0]
    assert log.settled_matches([box], 0.3, settle) == {0: entry}
    sighting = log.sight(entry, 0.3, 3, (102, 100, 202, 130))
    assert not sighting.read and sighting.text == "TEREX"
    assert len(entry.reads) == 3 and entry.last is sighting and entry.last_read.time_s == 0.2
    # A box elsewhere is not matched; neither is the entry once a second has passed unread.
    assert log.settled_matches([(400, 100, 500, 130)], 0.4, settle) == {}
    assert log.settled_matches([box], 1.25, settle) == {}
    assert log.settled_matches([box], 0.4, logic.SettleSettings(enabled=False)) == {}


def test_texts_that_do_not_agree_never_settle():
    settle = logic.SettleSettings(min_reads=3, min_agreement=0.75)
    log = logic.TextLog()
    for step, text in enumerate(["CU.CAP", "CULCAP", "CLLCAP", "CU.CAP"]):
        log.update([reading(step / 10, text)])
    assert log.entries[0].voted()[1] < 0.75
    assert log.settled_matches([(100, 100, 200, 130)], 0.4, settle) == {}
    with pytest.raises(ValueError, match="starts with a real reading"):
        logic.TextEntry(id=9).add(reading(0, "X", read=False))


# -- search and helpers ----------------------------------------------------------------------


def make_log() -> list:
    log = logic.TextLog()
    for step in range(3):
        log.update([reading(step / 10, "UETU", (0, 0, 80, 30)),
                    reading(step / 10, "Hamburg Süd", (300, 0, 500, 40)),
                    reading(step / 10, "MAERS", (600, 0, 700, 30))])
    return log.confirmed()


def test_find_ignores_case_and_accents_and_tolerates_one_misread_letter():
    entries = make_log()
    assert [entry.text for entry, _ in logic.find(entries, "uetu")] == ["UETU"]
    assert [entry.text for entry, _ in logic.find(entries, "SUD")] == ["Hamburg Süd"]
    hits = logic.find(entries, "Maersk")  # read as MAERS: 5 of 6 letters
    assert [entry.text for entry, _ in hits] == ["MAERS"]
    assert hits[0][1] == pytest.approx(5 / 6)
    assert logic.find(entries, "Maersk", min_similarity=0.9) == []
    assert logic.find(entries, "Hanjin") == []
    with pytest.raises(ValueError):
        logic.find(entries, "--")


def test_small_helpers():
    assert logic.format_clock(75.34) == "1:15.3"
    assert logic.format_clock(2.0) == "0:02.0"
    assert logic.format_clock(59.96) == "1:00.0"  # rounded before splitting, not "0:60.0"
    assert logic.relative_box((128, 72, 640, 360), 1280, 720) == [0.1, 0.1, 0.5, 0.5]
    assert logic.describe_position((0, 0, 100, 50), 1280, 720) == "top left"
    assert logic.describe_position((600, 300, 680, 340), 1280, 720) == "centre"
    assert logic.describe_position((1100, 300, 1200, 340), 1280, 720) == "right"
    assert logic.describe_position((600, 650, 680, 700), 1280, 720) == "bottom"
    square = np.array([[0, 0], [10, 0], [10, 10], [0, 10]])
    assert logic.point_in_polygon((5, 5), square) and not logic.point_in_polygon((15, 5), square)
    assert logic.box_iou((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(1 / 3)
    assert logic.containment((2, 2, 4, 4), (0, 0, 10, 10)) == 1.0
    assert logic.centre_shift((0, 0, 10, 10), (20, 0, 30, 10)) == pytest.approx(2.0)


# -- the model wrapper, without weights ------------------------------------------------------


def test_recognizer_runs_on_cpu_unless_onnxruntime_has_cuda(monkeypatch):
    text_model = load_project_module("text-reading", "text_model")
    monkeypatch.setattr(text_model, "onnx_cuda_available", lambda: False)
    assert text_model.recognizer_device("auto", "cuda:0") == "cpu"
    assert text_model.recognizer_device("cuda", "cpu") == "cpu"
    monkeypatch.setattr(text_model, "onnx_cuda_available", lambda: True)
    assert text_model.recognizer_device("auto", "cuda:0") == "cuda:0"
    assert text_model.recognizer_device("auto", "cpu") == "cpu"
    assert text_model.recognizer_device("cuda", "cpu") == "cuda:0"


def test_ctc_decoding_and_crop_preparation():
    text_model = load_project_module("text-reading", "text_model")
    recognizer = text_model.LineRecognizer.__new__(text_model.LineRecognizer)
    recognizer.characters = ["", "A", "B", " "]
    ids = [1, 1, 0, 1, 2, 2, 0, 0]  # A A - A B B - -  ->  "AAB"
    probabilities = np.full((len(ids), 4), 0.1)
    probabilities[np.arange(len(ids)), ids] = 0.7
    text, confidence = recognizer.decode(probabilities)
    assert text == "AAB" and confidence == pytest.approx(0.7)
    assert recognizer.decode(np.eye(4)[[0, 0]]) == ("", 0.0)
    wide = text_model.LineRecognizer.prepare(np.zeros((20, 100, 3), np.uint8))
    assert wide.shape == (3, 48, 240) and wide.min() == -1
    tall = text_model.LineRecognizer.prepare(np.zeros((90, 30, 3), np.uint8))
    assert tall.shape == (3, 48, 144), "tall crops are read sideways"


# -- end to end with a fake spotter ----------------------------------------------------------

WIDTH, HEIGHT, FRAMES, FPS = 320, 240, 40, 10
RED, BLUE, GREEN = (40, 40, 220), (220, 60, 40), (40, 200, 40)  # BGR


def write_yard_video(path: Path) -> None:
    with VideoWriter(path, fps=FPS, crf=10) as writer:
        for index in range(FRAMES):
            frame = np.full((HEIGHT, WIDTH, 3), 128, np.uint8)
            x = 20 + 3 * index  # the red sign moves 3 px per frame
            frame[40:70, x:x + 80] = RED
            if index < 30:
                frame[150:180, 200:260] = BLUE
            if index == 12:
                frame[200:220, 20:50] = GREEN
            writer.write(frame)


class ColourSpotter:
    """Finds red, blue and green rectangles and 'reads' them by colour."""

    device = "cpu"
    recognizer_device = "cpu"
    names = {"red": "HAMBURG", "blue": "Süd", "green": "x7q"}

    def __init__(self) -> None:
        self.read_calls = 0
        self.red_reads = 0

    @staticmethod
    def colour_masks(frame: np.ndarray) -> dict[str, np.ndarray]:
        blue, green, red = (frame[..., i].astype(int) for i in range(3))
        return {"red": (red > 170) & (green < 100) & (blue < 100),
                "blue": (blue > 170) & (red < 100),
                "green": (green > 160) & (red < 100) & (blue < 100)}

    def detect(self, frame):
        corners, scores = [], []
        for mask in self.colour_masks(frame).values():
            ys, xs = np.nonzero(mask)
            if len(xs) < 20:
                continue
            x0, y0, x1, y1 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
            corners.append([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
            scores.append(0.9)
        return np.array(corners, np.float32).reshape(-1, 4, 2), np.array(scores, np.float32)

    def read_boxes(self, frame, corners):
        reads = []
        for box in corners:
            self.read_calls += 1
            cx, cy = (int(v) for v in box.mean(axis=0))
            colour = next(name for name, mask in self.colour_masks(frame).items()
                          if mask[cy, cx])
            text = self.names[colour]
            if colour == "red":
                self.red_reads += 1
                if self.red_reads % 3 == 0:
                    text = "HAMBVRG"  # every third reading has one wrong letter
            reads.append((text, 0.95))
        return reads


def make_config(project, tmp_path: Path, source: Path, **extra):
    fields = {"source": source, "output_dir": tmp_path / "out", "read_every": 2,
              "min_readings": 3, "find": ["sud", "maersk"]}
    return project.TextReadingConfig(**(fields | extra))


def test_pipeline_builds_the_text_log_and_writes_all_outputs(tmp_path: Path):
    project = load_project_module("text-reading", "pipeline")
    source = tmp_path / "yard.mp4"
    write_yard_video(source)
    spotter = ColourSpotter()
    config = make_config(project, tmp_path, source)
    result = run_pipeline(project.TextReadingPipeline(config, model=spotter), source,
                          config.output_dir)
    assert result.frames == FRAMES

    summary = json.loads(result.summary_path.read_text(encoding="utf-8"))
    assert summary["frames_read"] == FRAMES // 2
    log = {entry["text"]: entry for entry in summary["log"]}
    assert list(log) == ["HAMBURG", "Süd"], "the green one-frame blob is dropped"
    red, blue = log["HAMBURG"], log["Süd"]
    assert red["first_seen_s"] == 0 and red["last_seen_s"] == pytest.approx(3.8)
    assert blue["last_seen_s"] == pytest.approx(2.8)  # the blue sign is gone from frame 30
    assert "HAMBVRG" in red["variants"] and red["agreement"] < 1
    assert blue["where"] == "bottom right" and blue["box"][0] == pytest.approx(200 / WIDTH,
                                                                               abs=0.01)
    assert summary["entries_not_confirmed"]["too_few_readings_or_too_short"] == 1
    # The blue sign always reads the same, so it settles and is not read on every frame.
    words = summary["words"]
    assert words["not_read_settled"] > 0 and blue["sightings"] > 0
    skipped = words["not_read_settled"] + words["not_read_failed_before"]
    assert words["recognised"] + skipped == words["detected"]
    assert spotter.read_calls == words["recognised"]
    assert [hit["text"] for hit in summary["search"]["sud"]] == ["Süd"]
    assert summary["search"]["maersk"] == []

    with result.table_path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert [row["text"] for row in rows] == ["HAMBURG", "Süd"]
    assert list(rows[0]) == project.TABLE_COLUMNS
    assert rows[0]["first_seen"] == "0:00.0"
    with result.extras["readings"].open(encoding="utf-8", newline="") as handle:
        readings = list(csv.DictReader(handle))
    assert {row["text"] for row in readings} >= {"HAMBURG", "HAMBVRG", "Süd", "x7q", ""}
    assert list(readings[0]) == project.READING_COLUMNS
    assert cv2.imread(str(result.extras["log image"])) is not None
    annotated = video_info(result.video_path)
    assert (annotated.width, annotated.height, annotated.total_frames) == (WIDTH, HEIGHT, FRAMES)


def test_ignore_regions_are_not_read_and_settling_can_be_switched_off(tmp_path: Path):
    project = load_project_module("text-reading", "pipeline")
    source = tmp_path / "yard.mp4"
    write_yard_video(source)
    spotter = ColourSpotter()
    region = {"name": "blue sign", "points": [(0.55, 0.55), (0.9, 0.55), (0.9, 0.85),
                                              (0.55, 0.85)]}
    config = make_config(project, tmp_path, source, ignore_regions=[region],
                         settle={"enabled": False})
    result = run_pipeline(project.TextReadingPipeline(config, model=spotter), source,
                          config.output_dir, max_frames=20)
    summary = result.summary
    assert [entry["text"] for entry in summary["log"]] == ["HAMBURG"]
    assert summary["words"]["not_read_ignore_region"] == 10
    assert summary["words"]["not_read_settled"] == 0
    assert spotter.read_calls == summary["words"]["recognised"]


def test_app_builds_and_searches_a_finished_log_without_a_model():
    app = load_project_module("text-reading", "app")
    demo = app.build_demo()
    assert demo is not None
    log = [{"id": 1, "text": "Hamburg Süd", "first_seen": "0:01.0", "last_seen": "0:05.0",
            "readings": 9, "best_confidence": 0.99, "agreement": 1.0, "where": "centre"},
           {"id": 2, "text": "MAERS", "first_seen": "0:02.0", "last_seen": "0:03.0",
            "readings": 4, "best_confidence": 0.97, "agreement": 1.0, "where": "left"}]
    found = app.search_log(log, "sud, maersk, hanjin", 0.8)
    assert list(found["text"]) == ["Hamburg Süd", "MAERS"]
    assert app.search_log(log, "", 0.8).empty


def test_a_place_that_could_not_be_read_is_skipped_for_a_while_and_follows_the_camera():
    failed = logic.FailedReads()
    failed.add(1.0, (100, 100, 140, 120), camera=(0.0, 0.0))
    assert failed.covers((101, 100, 141, 120), 1.5, within_s=1.0, min_iou=0.6)
    assert not failed.covers((300, 100, 340, 120), 1.5, within_s=1.0, min_iou=0.6)
    # The camera panned 50 px: the place moved with it.
    assert failed.covers((150, 100, 190, 120), 1.6, 1.0, 0.6, camera=(50.0, 0.0))
    assert not failed.covers((100, 100, 140, 120), 1.6, 1.0, 0.6, camera=(50.0, 0.0))
    # A second later it is read again (and forgotten).
    assert not failed.covers((100, 100, 140, 120), 2.0, 1.0, 0.6)
    assert failed.places == []


def test_labels_are_placed_where_they_cover_nothing():
    place = load_project_module("text-reading", "pipeline").place_label
    frame = (720, 1280)
    word = (100, 100, 160, 116)
    assert place(word, (50, 20), [], [word], frame) == (100, 78, 150, 98), "above by default"
    # The spot above is taken by another label: below.
    assert place(word, (50, 20), [(90, 70, 200, 99)], [word], frame) == (100, 118, 150, 138)
    # Above and below both hold other words: to the right.
    others = [word, (100, 80, 160, 96), (100, 120, 160, 136)]
    assert place(word, (50, 20), [], others, frame) == (163, 98, 213, 118)
    # At the top edge the label stays inside the frame.
    assert place((0, 0, 30, 10), (50, 20), [], [], frame)[1] == 0


def test_default_config_is_valid():
    project = load_project_module("text-reading", "pipeline")
    config = load_config(PROJECTS_DIR / "text-reading" / "config.yaml",
                         project.TextReadingConfig)
    assert config.source.is_file()
    assert config.model.weights == "yolo26n-text.pt"
    assert config.recognizer.weights == "PP-OCRv6_medium_rec.onnx"
    assert config.find == [] and config.ignore_regions == []
    with pytest.raises(ValueError):
        project.TextReadingConfig(source="x.mp4", output_dir=".", find=["--"])


def test_a_video_without_text_still_gets_csv_headers(tmp_path: Path):
    project = load_project_module("text-reading", "pipeline")
    source = tmp_path / "blank.mp4"
    with VideoWriter(source, fps=FPS, crf=10) as writer:
        for _ in range(6):
            writer.write(np.full((HEIGHT, WIDTH, 3), 128, np.uint8))
    config = make_config(project, tmp_path, source)
    result = run_pipeline(project.TextReadingPipeline(config, model=ColourSpotter()), source,
                          config.output_dir)
    assert result.table == []
    assert result.table_path.read_text(encoding="utf-8").splitlines() == [
        ",".join(project.TABLE_COLUMNS)]
    assert result.extras["readings"].read_text(encoding="utf-8").splitlines() == [
        ",".join(project.READING_COLUMNS)]
