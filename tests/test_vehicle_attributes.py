"""Vehicle attributes: which mask pixels are paint, the road reference, colour names and their
numeric boundaries, confidence and "unknown", pooling of frames, the search - without a model.

The last tests run the whole pipeline on a synthetic video with a "segmenter" that finds
everything that is not road grey, once with a counting line and once with junction gates, so
counting, colour pooling, drawing, encoding and every output file are exercised without
weights.
"""

from __future__ import annotations

import csv
import json
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np
import pytest
import supervision as sv
from conftest import PROJECTS_DIR, load_project_module

from core.config import ModelConfig, load_config
from core.models import Segmenter, register_backend
from core.runner import run_pipeline
from core.video import VideoWriter, video_info

logic = load_project_module("vehicle-attributes", "logic")
pipeline = load_project_module("vehicle-attributes", "pipeline")

RULES = logic.ColourRules()
ROAD = (128, 128, 128)


# --------------------------------------------------------------------------- synthetic scenes


def lab_to_bgr8(lab: tuple[float, float, float]) -> tuple[int, int, int]:
    return logic.lab_to_bgr(lab)


def scene(body_bgr, *, size=(120, 80), window=True, road=ROAD, cast=None, shadow=False,
          canvas=(220, 180)):
    """A car-like blob on a road: ``body_bgr`` paint, a dark window band across its upper
    part, a darker bottom band (wheels/underside). Returns crop, mask, others."""
    height, width = canvas[1], canvas[0]
    image = np.zeros((height, width, 3), np.float32)
    image[:] = np.array(road, np.float32) / 255
    w, h = size
    x0, y0 = (width - w) // 2, (height - h) // 2
    mask = np.zeros((height, width), bool)
    mask[y0:y0 + h, x0:x0 + w] = True
    image[mask] = np.array(body_bgr, np.float32) / 255
    if window:  # glass: dark grey, a quarter of the height
        image[y0 + h // 6:y0 + h // 6 + h // 4, x0 + w // 8:x0 + w - w // 8] = 0.12
    image[y0 + int(0.85 * h):y0 + h, x0:x0 + w] = 0.05  # wheels / underside
    if shadow:  # the right half of the scene under a shadow (vehicle and road alike)
        image[:, width // 2:] *= 0.45
    if cast is not None:  # camera white balance: per-channel gain in linear light
        linear = logic.srgb_to_linear(image) * np.array(cast, np.float32)
        image = logic.linear_to_srgb(linear)
    crop = np.clip(image * 255 + 0.5, 0, 255).astype(np.uint8)
    return crop, mask, np.zeros_like(mask)


def name_of(crop, mask, others, rules=RULES, frames=3):
    lab, _ = logic.paint_pixels(crop, mask, others, rules)
    return logic.describe([lab] * frames, rules)


def lab_pixels(lab, n=2000):
    return np.tile(np.asarray(lab, np.float32), (n, 1))


# --------------------------------------------------------------------------- paint pixels


def test_paint_region_drops_the_edge_and_the_bottom_rows():
    mask = np.zeros((100, 100), bool)
    mask[10:90, 20:80] = True
    region = logic.paint_region(mask, RULES)
    rows, cols = np.nonzero(region)
    radius = round(RULES.erode_fraction * 60)
    assert cols.min() >= 20 + radius and cols.max() <= 79 - radius
    assert rows.min() >= 10 + radius
    assert rows.max() < 10 + 0.8 * 80  # bottom 20 % gone
    assert region.sum() < mask.sum() * 0.75


def test_paint_region_of_an_empty_mask_is_empty():
    assert not logic.paint_region(np.zeros((10, 10), bool)).any()


@pytest.mark.parametrize(("body", "expected"), [
    ((40, 40, 200), "red"),
    ((200, 90, 30), "blue"),
    ((50, 150, 40), "green"),
    ((0, 190, 250), "yellow/orange"),
    ((240, 240, 240), "white"),
    ((150, 150, 150), "silver/grey"),
    ((25, 25, 25), "black"),
])
def test_solid_blob_with_a_dark_window_band_gets_its_paint_colour(body, expected):
    result = name_of(*scene(body))
    assert result.name == expected
    assert result.confidence >= RULES.unknown_below


def test_window_band_and_wheels_alone_do_not_make_a_white_car_grey():
    # Without windows the paint is 100 %; with them the light car is still white because the
    # body lightness is read from the upper quartile of L*.
    with_glass = name_of(*scene((240, 240, 240), window=True))
    assert with_glass.name == "white"
    assert with_glass.light_l >= RULES.white_l


def test_road_reference_removes_a_blue_cast_from_a_white_car():
    cast = (1.4, 1.0, 0.5)  # BGR gains: everything (road too) turns blue, nothing clips
    crop, mask, others = scene((215, 215, 215), cast=cast, road=(100, 100, 100))
    assert crop.max() < 255
    raw = name_of(crop, mask, others, logic.ColourRules(reference="none"))
    assert raw.measured_name == "blue"  # what the camera recorded
    referenced = name_of(crop, mask, others)
    assert referenced.name == "white"
    lab, used = logic.paint_pixels(crop, mask, others, RULES)
    assert used
    assert abs(np.median(lab[:, 2])) < 3  # b* back to neutral


def test_road_reference_lifts_an_underexposed_scene():
    dark = (0.35, 0.35, 0.35)  # overcast / underexposed: road and car darker together
    crop, mask, others = scene((235, 235, 235), cast=dark)
    assert name_of(crop, mask, others, logic.ColourRules(reference="none")).name != "white"
    assert name_of(crop, mask, others).name == "white"


def test_no_road_visible_falls_back_to_raw_pixels():
    crop, mask, others = scene((40, 40, 200), canvas=(120, 80))  # the car fills the crop
    lab, used = logic.paint_pixels(crop, mask, others, RULES)
    assert not used and len(lab)
    assert logic.describe([lab] * 3).name == "red"


def test_road_reference_ignores_other_vehicles():
    crop, mask, _ = scene((235, 235, 235))
    others = ~mask & (np.arange(crop.shape[1])[None, :] > crop.shape[1] // 2)
    crop[others] = (200, 60, 20)  # a blue car next to it covers half the road
    reference = logic.road_reference(crop, mask, others, RULES)
    assert reference is not None
    assert np.ptp(reference) < 0.01  # still the neutral road grey


def test_red_blob_half_in_shadow_stays_red():
    result = name_of(*scene((40, 40, 200), shadow=True))
    assert result.name == "red"


def test_white_blob_half_in_shadow_stays_white():
    assert name_of(*scene((240, 240, 240), shadow=True)).name == "white"


def test_specular_highlights_are_dropped():
    crop, mask, others = scene((25, 25, 25))
    rows, cols = np.nonzero(logic.paint_region(mask, RULES))
    crop[rows[::3], cols[::3]] = 255  # glints on a black car
    assert name_of(crop, mask, others).name == "black"


def test_tiny_blob_is_unknown():
    crop, mask, others = scene((40, 40, 200), size=(14, 10), canvas=(60, 40))
    result = name_of(crop, mask, others)
    assert result.name == logic.UNKNOWN
    assert result.pixels_per_frame < RULES.min_pixels


def test_small_vehicle_has_lower_confidence_than_a_large_one():
    small = name_of(*scene((40, 40, 200), size=(36, 24), canvas=(90, 70)))
    large = name_of(*scene((40, 40, 200)))
    assert small.confidence < large.confidence


def test_no_pixels_is_unknown():
    result = logic.describe([])
    assert result.name == logic.UNKNOWN and result.lab is None and result.bgr is None


# --------------------------------------------------------------------------- names in numbers


def polar(lightness, chroma, hue_deg):
    hue = np.radians(hue_deg)
    return (lightness, chroma * np.cos(hue), chroma * np.sin(hue))


@pytest.mark.parametrize(("lab", "expected"), [
    (polar(50, 50, 20), "red"),
    (polar(65, 60, 78), "yellow/orange"),
    (polar(50, 50, 150), "green"),
    (polar(40, 50, 270), "blue"),
    (polar(30, 30, 75), "brown/beige"),   # warm and dark
    (polar(70, 25, 75), "brown/beige"),   # warm and dull: beige
    ((92.0, 0.0, 0.0), "white"),
    ((55.0, 0.0, 0.0), "silver/grey"),
    ((15.0, 0.0, 0.0), "black"),
])
def test_every_name_at_its_centre(lab, expected):
    assert logic.describe([lab_pixels(lab)]).name == expected


@pytest.mark.parametrize(("lab", "expected"), [
    (polar(60, 50, 49.5), "red"),
    (polar(60, 50, 50.5), "yellow/orange"),
    (polar(60, 50, 104.5), "yellow/orange"),
    (polar(60, 50, 105.5), "green"),
    (polar(60, 50, 189.5), "green"),
    (polar(60, 50, 190.5), "blue"),
    (polar(60, 50, 334.5), "blue"),
    (polar(60, 50, 335.5), "red"),
    (polar(60, 34.5, 70), "brown/beige"),
    (polar(60, 35.5, 70), "yellow/orange"),
    (polar(44.5, 50, 70), "brown/beige"),
    (polar(45.5, 50, 70), "yellow/orange"),
    (polar(60, 19.5, 270), "silver/grey"),  # under the chroma threshold: grey
    (polar(60, 20.5, 270), "blue"),
    (polar(11.5, 40, 270), "black"),        # too dark for a hue
    ((84.5, 0.0, 0.0), "white"),
    ((83.5, 0.0, 0.0), "silver/grey"),
    ((33.5, 0.0, 0.0), "silver/grey"),
    ((32.5, 0.0, 0.0), "black"),
])
def test_every_boundary_in_numbers(lab, expected):
    assert logic.describe([lab_pixels(lab)]).measured_name == expected


def test_hue_needs_a_quarter_of_the_paint_pixels():
    grey = lab_pixels((55.0, 0.0, 0.0), 3000)
    red = lab_pixels(polar(45, 50, 25), 3000)
    named = logic.describe([np.concatenate([grey[:1800], red[:1200]])])  # 40 % red
    assert named.name == "red" and named.confidence >= RULES.unknown_below
    edge = logic.describe([np.concatenate([grey[:2100], red[:900]])])   # 30 % red
    assert edge.measured_name == "red"
    under = logic.describe([np.concatenate([grey[:2400], red[:600]])])  # 20 % red
    assert under.measured_name == "silver/grey"


def test_half_coloured_vehicle_has_low_confidence():
    grey = lab_pixels((88.0, 0.0, 0.0), 1000)
    red = lab_pixels(polar(45, 60, 25), 1000)
    result = logic.describe([np.concatenate([grey[:74], red[:26]] * 10)])  # 26 % red: on the edge
    assert result.measured_name == "red"
    assert result.name == logic.UNKNOWN and result.confidence < RULES.unknown_below


def test_white_needs_the_upper_quarter_and_black_most_of_the_car():
    windows = lab_pixels((15.0, 0.0, 0.0), 300)  # 30 % dark glass
    white_body = lab_pixels((92.0, 0.0, 0.0), 700)
    assert logic.describe([np.concatenate([windows, white_body])]).name == "white"
    reflections = lab_pixels((60.0, 0.0, 0.0), 350)  # a black car reflecting the sky
    black_body = lab_pixels((15.0, 0.0, 0.0), 650)
    assert logic.describe([np.concatenate([black_body, reflections])]).name == "black"
    grey_body = lab_pixels((55.0, 0.0, 0.0), 650)
    assert logic.describe([np.concatenate([lab_pixels((15.0, 0, 0), 350),
                                           grey_body])]).name == "silver/grey"


def test_measured_colour_is_the_mean_of_the_pixels_behind_the_name():
    red = lab_pixels(polar(45, 50, 25), 600)
    glass = lab_pixels((12.0, 0.0, 0.0), 400)
    result = logic.describe([np.concatenate([red, glass])])
    assert result.name == "red"
    assert result.lab == pytest.approx(tuple(np.round(polar(45, 50, 25), 1)), abs=0.11)
    assert result.share == pytest.approx(0.6)
    assert result.hex.startswith("#") and len(result.hex) == 7


# --------------------------------------------------------------------------- pooling


def detections(boxes, masks, ids):
    return sv.Detections(xyxy=np.array(boxes, np.float32), mask=np.array(masks),
                         confidence=np.full(len(boxes), 0.9, np.float32),
                         class_id=np.full(len(boxes), 2), tracker_id=np.array(ids))


def frame_with(rects, size=(320, 240)):
    frame = np.full((size[1], size[0], 3), 128, np.uint8)
    masks, boxes = [], []
    for (x0, y0, x1, y1), colour in rects:
        frame[y0:y1, x0:x1] = colour
        mask = np.zeros((size[1], size[0]), bool)
        mask[y0:y1, x0:x1] = True
        masks.append(mask)
        boxes.append([x0, y0, x1, y1])
    return frame, boxes, masks


def test_pool_keeps_the_largest_clean_frames_and_ignores_occluded_and_border_ones():
    pool = logic.ColourPool(RULES, frames=2)
    # frames 0-2: the car grows; frame 3: largest, but at the frame border (red bleeds in);
    # frame 4: large, but half covered by another vehicle.
    for index, w in enumerate((40, 50, 60)):
        frame, boxes, masks = frame_with([((100, 100, 100 + w, 140), (240, 240, 240))])
        pool.observe(index, frame, detections(boxes, masks, [7]))
    frame, boxes, masks = frame_with([((0, 100, 120, 160), (40, 40, 200))])
    pool.observe(3, frame, detections(boxes, masks, [7]))
    frame, boxes, masks = frame_with([((100, 100, 190, 150), (40, 40, 200)),
                                      ((100, 100, 150, 150), (200, 90, 30))])
    pool.observe(4, frame, detections(boxes, masks, [7, 8]))
    kept = pool.observations([7])
    assert [o.frame for o in kept] == [2, 1]
    assert all(o.clean for o in kept)
    assert pool.result([7]).name == "white"
    assert pool.snapshot([7]).frame == 2


def test_pool_uses_unclean_frames_only_when_there_is_no_clean_one():
    pool = logic.ColourPool(RULES, frames=3)
    frame, boxes, masks = frame_with([((0, 100, 80, 150), (40, 40, 200))])  # at the border
    pool.observe(0, frame, detections(boxes, masks, [3]))
    assert pool.observations([3])[0].clean is False
    assert pool.result([3]).name == "red"
    assert pool.snapshot([3]) is not None


def test_pool_merges_linked_tracks():
    pool = logic.ColourPool(RULES, frames=4)
    for index, (track, w) in enumerate(((1, 40), (1, 50), (2, 70), (2, 60))):
        frame, boxes, masks = frame_with([((100, 60, 100 + w, 110), (40, 40, 200))])
        pool.observe(index, frame, detections(boxes, masks, [track]))
    assert len(pool.observations([1, 2])) == 4
    assert pool.observations([1, 2])[0].frame == 2
    assert pool.result([1, 2]).name == "red"


def test_pool_result_is_cached_until_a_track_changes():
    pool = logic.ColourPool(RULES, frames=2)
    frame, boxes, masks = frame_with([((100, 60, 160, 110), (40, 40, 200))])
    pool.observe(0, frame, detections(boxes, masks, [1]))
    first = pool.result([1])
    assert pool.result([1]) is first
    frame, boxes, masks = frame_with([((100, 60, 180, 120), (240, 240, 240))])
    pool.observe(1, frame, detections(boxes, masks, [1]))
    assert pool.result([1]) is not first


def test_occlusion_and_border():
    others = np.zeros((100, 100), bool)
    others[0:50, 0:100] = True
    assert logic.occlusion((0, 0, 100, 100), others) == pytest.approx(0.5)
    assert logic.occlusion((0, 60, 100, 100), others) == 0.0
    assert logic.touches_border((0, 10, 50, 50), 100, 100)
    assert not logic.touches_border((10, 10, 50, 50), 100, 100)


# --------------------------------------------------------------------------- search


def test_query_valid():
    query = logic.parse_query("colour=red|White direction=in class=car after=5 before=12.5s",
                              ["in", "out"], ["car", "truck"])
    assert query.colors == ("red", "white")
    assert query.directions == ("in",) and query.classes == ("car",)
    assert (query.after, query.before) == (5.0, 12.5)
    assert query.matches("red", "in", "car", 6.0)
    assert query.matches("white", "in", "car", 12.5)
    assert not query.matches("red", "out", "car", 6.0)
    assert not query.matches("red", "in", "truck", 6.0)
    assert not query.matches("blue", "in", "car", 6.0)
    assert not query.matches("red", "in", "car", 4.9)
    assert not query.matches("red", "in", "car", 13.0)


def test_query_empty_matches_everything():
    for text in ("", "   ", None):
        query = logic.parse_query(text)
        assert query.empty
        assert query.matches("unknown", "far->left", "bus", 0.0)


def test_query_silver_grey_and_unknown_are_valid_colours():
    assert logic.parse_query("color=silver/grey|unknown").colors == ("silver/grey", "unknown")


@pytest.mark.parametrize(("text", "message"), [
    ("speed=fast", "unknown key 'speed'"),
    ("color=purple", "unknown color 'purple'"),
    ("direction=north", "unknown direction 'north'"),
    ("class=bicycle", "unknown class 'bicycle'"),
    ("color=red color=blue", "given twice"),
    ("red", "key=value"),
    ("color=", "key=value"),
    ("after=soon", "seconds"),
    ("after=-1", "negative"),
    ("after=10 before=5", "nothing can match"),
])
def test_query_errors_are_clear(text, message):
    with pytest.raises(logic.QueryError, match=message):
        logic.parse_query(text, ["in", "out"], ["car", "truck"])


def test_labels_and_colour_counts():
    red = logic.describe([lab_pixels(polar(45, 50, 25))])
    assert logic.vehicle_label(red, "car") == "red car"
    grey = logic.describe([lab_pixels((55.0, 0, 0))])
    assert logic.vehicle_label(grey, "truck") == "grey truck"
    assert logic.vehicle_label(logic.describe([]), "car") == "car, colour ?"
    counts = logic.colour_counts([("unknown", "in"), ("red", "out"), ("white", "in"),
                                  ("red", "in")], ["in", "out"])
    assert list(counts) == ["white", "red", "unknown"]
    assert counts["red"] == {"in": 1, "out": 1, "total": 2}
    assert logic.ascii_text("far->left ü") == "far>left "


# --------------------------------------------------------------------------- end to end

WIDTH, HEIGHT, FPS, FRAMES = 320, 240, 30.0, 40


@register_backend("fake-paint")
class PaintSegmenter(Segmenter):
    """Everything that is not road grey is a car: connected components with real masks."""

    def __init__(self, config: ModelConfig) -> None:
        self.device = "cpu"

    @property
    def class_names(self) -> dict[int, str]:
        return {2: "car", 7: "truck"}

    def predict(self, frame: np.ndarray) -> sv.Detections:
        differs = (np.abs(frame.astype(int) - 128).max(axis=2) > 40).astype(np.uint8)
        count, labels = cv2.connectedComponents(differs)
        boxes, masks = [], []
        for label in range(1, count):
            mask = labels == label
            if mask.sum() < 200:
                continue
            ys, xs = np.nonzero(mask)
            boxes.append([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1])
            masks.append(mask)
        if not boxes:
            return sv.Detections.empty()
        return sv.Detections(xyxy=np.array(boxes, np.float32), mask=np.array(masks),
                             confidence=np.full(len(boxes), 0.9, np.float32),
                             class_id=np.full(len(boxes), 2))


CARS = {  # x, y at frame 0, dy per frame, BGR paint
    "red": (40, 20, 5, (40, 40, 210)),      # drives down the picture: "in"
    "white": (200, 190, -5, (245, 245, 245)),  # drives up: "out"
}


def car_rect(name: str, index: int) -> tuple[int, int, int, int]:
    x, y, dy, _ = CARS[name]
    y += dy * index
    return x, y, x + 70, y + 44


def write_video(path: Path) -> None:
    with VideoWriter(path, fps=FPS, crf=16) as writer:
        for index in range(FRAMES):
            frame = np.full((HEIGHT, WIDTH, 3), 128, np.uint8)
            for name, (*_, colour) in CARS.items():
                x0, y0, x1, y1 = car_rect(name, index)
                y0c, y1c = max(0, y0), min(HEIGHT, y1)
                if y1c - y0c < 10:
                    continue
                frame[y0c:y1c, x0:x1] = colour
                window = (max(y0c, y0 + 8), min(y1c, y0 + 18))
                if window[1] > window[0]:
                    frame[window[0]:window[1], x0 + 8:x1 - 8] = 35  # glass
            writer.write(frame)


def e2e_config(tmp_path: Path, source: Path, **extra):
    data = {"source": source, "output_dir": tmp_path / "out",
            "model": ModelConfig(backend="fake-paint"),
            "line": {"start": [1.0, 0.5], "end": [0.0, 0.5]}}
    data.update(extra)
    return pipeline.VehicleAttributesConfig(**data)


def test_pipeline_counts_names_and_writes_all_outputs(tmp_path: Path):
    source = tmp_path / "road.mp4"
    write_video(source)
    config = e2e_config(tmp_path, source)
    result = run_pipeline(pipeline.VehicleAttributesPipeline(config), config.source,
                          config.output_dir)
    vehicles = result.summary["vehicles"]
    assert result.frames == FRAMES
    assert [(v["direction"], v["colour"]) for v in vehicles] == [("in", "red"), ("out", "white")] \
        or sorted((v["direction"], v["colour"]) for v in vehicles) == [("in", "red"),
                                                                       ("out", "white")]
    assert all(v["matches"] for v in vehicles)
    assert all(v["road_reference_share"] == 1.0 for v in vehicles)
    table = {row["colour"]: row for row in result.table}
    assert table["red"]["in"] == 1 and table["white"]["out"] == 1 and table["TOTAL"]["total"] == 2

    assert set(result.extras) == {"vehicles", "sheet", "colours"}
    with result.extras["vehicles"].open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert list(rows[0]) == list(pipeline.VEHICLE_COLUMNS)
    assert {row["colour"] for row in rows} == {"red", "white"}
    sheet = cv2.imread(str(result.extras["sheet"]))
    chart = cv2.imread(str(result.extras["colours"]))
    assert sheet is not None and chart is not None
    summary = json.loads(result.summary_path.read_text(encoding="utf-8"))
    assert summary["vehicles_counted"] == 2
    assert summary["colour_rules"]["white_l"] == 84.0
    annotated = video_info(result.video_path)
    assert (annotated.width, annotated.height, annotated.total_frames) == (WIDTH, HEIGHT, FRAMES)


def test_pipeline_query_marks_only_the_matching_vehicle(tmp_path: Path):
    source = tmp_path / "road.mp4"
    write_video(source)
    config = e2e_config(tmp_path, source, query="color=red direction=in")
    result = run_pipeline(pipeline.VehicleAttributesPipeline(config), config.source,
                          config.output_dir)
    matches = {v["colour"]: v["matches"] for v in result.summary["vehicles"]}
    assert matches == {"red": True, "white": False}
    assert result.summary["query"] == {"text": "color=red direction=in", "matches": 1}
    assert {row["colour"]: row["match"] for row in result.table}["TOTAL"] == 1


class _Configured(Exception):
    """Raised by the stand-in pipeline so ``run.main`` stops once the config is built."""


@pytest.mark.parametrize("extra", [[], ["--config", "junction.yaml", "--set", "gates=null"]])
def test_cli_line_flag_sets_the_counting_line(monkeypatch, extra):
    """``--line X1 Y1 X2 Y2`` (as in vehicle-counting) replaces the counting line, also in
    place of the junction's gates."""
    run = load_project_module("vehicle-attributes", "run")
    seen = {}

    def stand_in(config):
        seen["config"] = config
        raise _Configured

    monkeypatch.setattr(run, "VehicleAttributesPipeline", stand_in)
    extra = [str(PROJECTS_DIR / "vehicle-attributes" / a) if a.endswith(".yaml") else a
             for a in extra]
    monkeypatch.setattr("sys.argv", ["run.py", "--line", "0.1", "0.5", "0.9", "0.6", *extra])
    with pytest.raises(_Configured):
        run.main()
    config = seen["config"]
    assert config.mode == "line"
    assert (config.line.start, config.line.end) == ((0.1, 0.5), (0.9, 0.6))


def test_contact_sheet_never_shows_more_than_the_detail_cap():
    chart = load_project_module("vehicle-attributes", "chart")
    rng = np.random.default_rng(0)
    crop = rng.integers(0, 256, (300, 600, 3), dtype=np.uint8)  # a large, close vehicle
    tile = chart._fit(crop, 200, 120)
    assert tile.shape[:2] == (100, 200)
    # Detail lost: the tile is as smooth as the crop reduced to 140 px on its long side.
    coarse = cv2.resize(crop, (140, 70), interpolation=cv2.INTER_AREA)
    assert np.abs(np.diff(tile.astype(int), axis=1)).mean() < \
        np.abs(np.diff(coarse.astype(int), axis=1)).mean()
    small = rng.integers(0, 256, (60, 100, 3), dtype=np.uint8)
    assert chart._fit(small, 200, 120).shape == small.shape  # never enlarged
    sheet = chart.contact_sheet([chart.Tile(crop, "#1 red car", "in 1.0 s", (0, 0, 255), True),
                                 chart.Tile(None, "#2 car, colour ?", "out 2.0 s", None)])
    assert sheet.ndim == 3 and sheet.shape[1] >= 2 * 200
    assert chart.contact_sheet([]).shape[0] > 0


def test_pipeline_rejects_a_bad_query_before_running(tmp_path: Path):
    config = e2e_config(tmp_path, tmp_path / "none.mp4", query="direction=north")
    # pipeline.py imported its own copy of logic.py, so catch the base class ValueError
    with pytest.raises(ValueError, match="unknown direction 'north'"):
        pipeline.VehicleAttributesPipeline(config)


def test_pipeline_with_junction_gates(tmp_path: Path):
    source = tmp_path / "road.mp4"
    write_video(source)
    gates = [{"name": "top", "points": [[0.0, 0.0], [1.0, 0.0], [1.0, 0.25], [0.0, 0.25]]},
             {"name": "bottom", "points": [[0.0, 0.75], [1.0, 0.75], [1.0, 1.0], [0.0, 1.0]]}]
    config = e2e_config(tmp_path, source, line=None, gates=gates,
                        turning={"anchor": "center", "min_frames": 2, "end_seconds": 0.0,
                                 "min_track_seconds": 0.1})
    result = run_pipeline(pipeline.VehicleAttributesPipeline(config), config.source,
                          config.output_dir)
    found = sorted((v["direction"], v["colour"]) for v in result.summary["vehicles"])
    assert found == [("bottom->top", "white"), ("top->bottom", "red")]
    assert result.summary["count"]["rule"].startswith("complete origin")


def test_config_needs_exactly_one_way_of_counting(tmp_path: Path):
    with pytest.raises(ValueError, match="either a counting line"):
        e2e_config(tmp_path, tmp_path / "x.mp4", line=None)
    with pytest.raises(ValueError, match="black_l must be below"):
        e2e_config(tmp_path, tmp_path / "x.mp4", colour={"black_l": 90})


@pytest.mark.parametrize("name", ["config.yaml", "junction.yaml"])
def test_shipped_configs_load(name):
    config = load_config(PROJECTS_DIR / "vehicle-attributes" / name,
                         pipeline.VehicleAttributesConfig)
    assert config.model.weights == "yolo26n-seg.pt"
    assert asdict(config.colour.rules()) == asdict(logic.ColourRules())
    assert config.source.is_file()
