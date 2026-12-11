"""Team tracking: kit-colour logic without a model, then an end-to-end run with a fake model.

The synthetic "players" are flat-coloured figures on a green pitch: red and blue shirts (the two
teams), a yellow shirt (the referee), skin-coloured heads and black shorts.
"""

from __future__ import annotations

import csv
import json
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

logic = load_project_module("team-tracking")

GRASS = (40, 140, 60)     # BGR
RED = (40, 40, 210)
BLUE = (190, 60, 30)
YELLOW = (20, 225, 240)
SKIN = (120, 160, 210)
SHORTS = (25, 25, 25)


def draw_player(frame: np.ndarray, x: int, y: int, shirt: tuple[int, int, int],
                width: int = 24, height: int = 60) -> np.ndarray:
    """Draw a figure (head, shirt, shorts, legs) whose box top-left is (x, y); return its mask."""
    mask = np.zeros(frame.shape[:2], dtype=np.uint8)
    head, waist, knees = height // 6, height // 2, int(height * 0.7)
    parts = [
        ("circle", (x + width // 2, y + head // 2), head // 2, SKIN),
        ("rect", (x, y + head), (x + width - 1, y + waist - 1), shirt),
        ("rect", (x, y + waist), (x + width - 1, y + knees - 1), SHORTS),
        ("rect", (x + 3, y + knees), (x + width - 4, y + height - 1), SKIN),
    ]
    for kind, a, b, colour in parts:
        for target, value in ((frame, colour), (mask, 1)):
            if kind == "circle":
                cv2.circle(target, a, b, value, -1)
            else:
                cv2.rectangle(target, a, b, value, -1)
    return mask.astype(bool)


def player_feature(shirt: tuple[int, int, int], noise: float = 0.0, seed: int = 0) -> np.ndarray:
    frame = np.full((120, 80, 3), GRASS, dtype=np.uint8)
    mask = draw_player(frame, 20, 20, shirt)
    if noise:
        rng = np.random.default_rng(seed)
        frame = np.clip(frame + rng.normal(0, noise, frame.shape), 0, 255).astype(np.uint8)
    feature = logic.colour_feature(logic.kit_pixels(frame, mask, (20, 20, 44, 80)))
    assert feature is not None
    return feature


# -- colour feature -------------------------------------------------------------------------


def test_kit_pixels_take_the_shirt_band_inside_the_mask():
    frame = np.full((120, 80, 3), GRASS, dtype=np.uint8)
    mask = draw_player(frame, 20, 20, RED)
    pixels = logic.kit_pixels(frame, mask, (20, 20, 44, 80))
    assert len(pixels) > 100
    # Mostly shirt; the band starts a little above the shirt, so a few head pixels may enter.
    red_share = np.mean(np.all(pixels == RED, axis=1))
    assert red_share > 0.8
    assert not np.any(np.all(pixels == SHORTS, axis=1))


def test_colour_feature_ignores_grass_and_a_shirt_number():
    pixels = np.array([RED] * 70 + [GRASS] * 40 + [(250, 250, 250)] * 15, dtype=np.uint8)
    feature = logic.colour_feature(pixels)
    pure = logic.colour_feature(np.array([RED] * 50, dtype=np.uint8))
    assert np.linalg.norm(feature - pure) < 1.0


def test_colour_feature_needs_enough_pixels():
    assert logic.colour_feature(np.array([RED] * 5, dtype=np.uint8), min_pixels=12) is None
    # all grass: nothing left once green is dropped
    assert logic.colour_feature(np.array([GRASS] * 100, dtype=np.uint8)) is None
    # unless green is kept on purpose (a team in green)
    assert logic.colour_feature(np.array([GRASS] * 100, dtype=np.uint8),
                                drop_green=False) is not None


def test_shade_moves_a_kit_less_than_the_other_kit():
    lit = logic.colour_feature(np.array([RED] * 50, dtype=np.uint8))
    shaded = logic.colour_feature(np.array([(20, 20, 120)] * 50, dtype=np.uint8))
    blue = logic.colour_feature(np.array([BLUE] * 50, dtype=np.uint8))
    assert np.linalg.norm(lit - shaded) < np.linalg.norm(lit - blue) / 2


@pytest.mark.parametrize(("bgr", "name"), [
    ((255, 255, 255), "white"), ((15, 15, 15), "black"), ((128, 128, 128), "grey"),
    ((0, 0, 255), "red"), ((255, 0, 0), "blue"), ((0, 255, 255), "yellow"),
    ((0, 128, 0), "green"), ((0, 128, 255), "orange"),
])
def test_colour_name(bgr, name):
    lab = logic.to_lab(np.array([bgr], dtype=np.uint8))[0]
    assert logic.colour_name(lab) == name


def test_display_colour_is_dark_enough_for_white_text():
    white_kit = logic.to_lab(np.array([(250, 250, 250)], dtype=np.uint8))[0]
    blue, green, red = logic.display_colour(white_kit)
    assert 0.114 * blue + 0.587 * green + 0.299 * red < 150


# -- clustering -----------------------------------------------------------------------------


def synthetic_features(seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """40 noisy frames of red players, 40 of blue, 4 of a yellow referee."""
    features, truth = [], []
    for index in range(40):
        features += [player_feature(RED, 6, seed + index), player_feature(BLUE, 6, seed + index)]
        truth += [0, 1]
    for index in range(4):
        features.append(player_feature(YELLOW, 6, seed + 100 + index))
        truth.append(2)
    return np.array(features), np.array(truth)


def test_red_and_blue_players_on_grass_are_split():
    features, truth = synthetic_features()
    model = logic.fit_teams(features)
    labels = model.assign(features)
    # Red is lighter than blue, so red is team A.
    assert np.all(labels[truth == 0] == logic.TEAM_A)
    assert np.all(labels[truth == 1] == logic.TEAM_B)


def test_yellow_referee_is_other():
    features, truth = synthetic_features()
    model = logic.fit_teams(features)
    assert np.all(model.assign(features[truth == 2]) == logic.OTHER)
    assert model.assign(player_feature((0, 0, 0))[None]).tolist() == [logic.OTHER]


def test_a_brighter_kit_than_the_centre_stays_in_its_team():
    """A red shirt in full sun lies beyond the red centre, away from blue: still team red;
    the same distance sideways (towards white, like a referee) is "other"."""
    model = logic.TeamModel(centres=np.array([[30.0, 0.0, -40.0], [25.0, 30.0, 0.0]]),
                            radii=np.array([5.0, 5.0]), outlier_factor=3.0)
    axis = (model.centres[1] - model.centres[0]) / np.linalg.norm(model.centres[1]
                                                                    - model.centres[0])
    sideways = np.cross(axis, [1.0, 0.0, 0.0])
    sideways /= np.linalg.norm(sideways)
    brighter = model.centres[1] + 30 * axis
    off_axis = model.centres[1] + 30 * sideways
    assert model.assign(np.array([brighter, off_axis])).tolist() == [logic.TEAM_B, logic.OTHER]


def test_a_rare_loud_colour_does_not_become_a_team():
    """Two close kits plus a referee far from both: k-means alone would split referee vs rest."""
    rng = np.random.default_rng(0)
    green = np.array([25.0, -30.0, 20.0])
    blue = np.array([28.0, -5.0, -30.0])
    red = np.array([26.0, 60.0, 50.0])
    features = np.vstack([green + rng.normal(0, 2, (60, 3)), blue + rng.normal(0, 2, (60, 3)),
                          red + rng.normal(0, 2, (10, 3))])
    model = logic.fit_teams(features)
    assert model.assign(np.array([green, blue, red])).tolist() == [logic.TEAM_B, logic.TEAM_A,
                                                                    logic.OTHER]


def test_team_names_do_not_depend_on_cluster_order_or_seed():
    features, _ = synthetic_features()
    reference = logic.fit_teams(features, seed=0)
    for seed in range(1, 6):
        shuffled = features[np.random.default_rng(seed).permutation(len(features))]
        model = logic.fit_teams(shuffled, seed=seed)
        assert np.allclose(model.centres, reference.centres, atol=0.5)
    flipped = logic.fit_teams(features[::-1])
    assert np.allclose(flipped.centres, reference.centres, atol=0.5)


def test_order_centres_lightest_first():
    centres = np.array([[10.0, 50, -60], [45.0, 0, 0]])
    assert logic.order_centres(centres).tolist() == [1, 0]


def test_kmeans_is_deterministic():
    points = np.random.default_rng(3).normal(size=(60, 3))
    first, _ = logic.kmeans(points, 2, seed=7)
    second, _ = logic.kmeans(points, 2, seed=7)
    assert np.array_equal(first, second)
    with pytest.raises(ValueError):
        logic.kmeans(points[:1], 2)


# -- per-track vote -------------------------------------------------------------------------


def test_track_keeps_its_majority_team_despite_wrong_frames():
    voter = logic.TeamVoter(recording=True)
    shown = []
    for label in [0, 0, 0, 1, 0, 0, 2, 0, 1, 1, 0, 0]:
        voter.add(7, label)
        shown.append(voter.show(7))
    assert set(shown) == {logic.TEAM_A}
    assert voter.changed == set()


def test_identity_switch_restarts_the_vote():
    """60 frames of team A, then the tracker moves the id onto a team B player: after one
    window of B votes the track is B, and that counts as a change."""
    voter = logic.TeamVoter(recording=True, window=10)
    for _ in range(60):
        voter.add(5, logic.TEAM_A)
        voter.show(5)
    shown = []
    for _ in range(12):
        voter.add(5, logic.TEAM_B)
        shown.append(voter.show(5))
    # The 8th B vote makes 80 % of the last 10: from then on the track is B.
    assert shown == [logic.TEAM_A] * 7 + [logic.TEAM_B] * 5
    assert voter.changed == {5}
    # Frames before the switch keep the old person's team (used for counts and the map).
    voter = logic.TeamVoter(window=10)
    for frame in range(70):
        voter.add(7, logic.TEAM_A if frame < 50 else logic.TEAM_B, frame)
    assert voter.switches == {7: [(50, logic.TEAM_A)]}
    assert [voter.team_at(7, f) for f in (0, 49, 50, 69)] == [logic.TEAM_A, logic.TEAM_A,
                                                              logic.TEAM_B, logic.TEAM_B]
    # Short bursts (here 7 of 10) are not a switch.
    voter = logic.TeamVoter(recording=True, window=10)
    for label in [0] * 30 + [1] * 7 + [0] * 3:
        voter.add(6, label)
        voter.show(6)
    assert voter.team(6) == logic.TEAM_A and voter.changed == set()


def test_tie_keeps_the_team_shown_before():
    voter = logic.TeamVoter(recording=True)
    for label in (1, 0):
        voter.add(3, label)
        voter.show(3)
    assert voter.team(3) == logic.TEAM_B  # 1-1 tie: stays on B, shown first
    assert voter.team(99) == logic.UNKNOWN


def test_assigner_warms_up_then_fixes_the_kits():
    red, blue, yellow = player_feature(RED), player_feature(BLUE), player_feature(YELLOW)
    rng = np.random.default_rng(0)

    def jitter(feature: np.ndarray) -> np.ndarray:
        return feature + rng.normal(0, 1.0, 3)

    assigner = logic.TeamAssigner(fit_frames=10, min_samples=20, min_tracks=4, refit_every=3)
    ids = [1, 2, 3, 4, 5]
    for frame in range(30):
        features = [jitter(red), jitter(red), jitter(blue), jitter(blue), jitter(yellow)]
        if 15 <= frame < 18:  # track 1 is mislabelled for three frames (an overlap, say)
            features[0] = jitter(blue)
        teams = assigner.observe(frame, ids, features)
    assert assigner.frozen and assigner.frozen_at == 9
    assert teams == [logic.TEAM_A, logic.TEAM_A, logic.TEAM_B, logic.TEAM_B, logic.OTHER]
    assert assigner.changed_tracks == 0
    assert assigner.teams() == {1: 0, 2: 0, 3: 1, 4: 1, 5: 2}


def test_assigner_counts_a_track_whose_vote_changes():
    red, blue = player_feature(RED), player_feature(BLUE)
    assigner = logic.TeamAssigner(fit_frames=4, min_samples=8, min_tracks=2)
    for frame in range(4):
        assigner.observe(frame, [1, 2, 3], [red, blue, red])
    # Track 3 now looks blue for longer than it looked red: an id switch between teams.
    for frame in range(4, 12):
        teams = assigner.observe(frame, [1, 2, 3], [red, blue, blue])
    assert teams == [logic.TEAM_A, logic.TEAM_B, logic.TEAM_B]
    assert assigner.changed_tracks == 1


def test_assigner_with_few_people_still_fixes_the_kits():
    # Two players only (fewer than min_tracks): the kits are frozen after max_fit_frames
    # instead of being refitted on an ever-growing sample.
    red, blue = player_feature(RED), player_feature(BLUE)
    assigner = logic.TeamAssigner(fit_frames=10, min_samples=20, min_tracks=4)
    assert assigner.max_fit_frames == 30
    for frame in range(40):
        teams = assigner.observe(frame, [1, 2], [red, blue])
    assert assigner.frozen and assigner.frozen_at == 29
    assert assigner.samples == 60 and teams == [logic.TEAM_A, logic.TEAM_B]


def test_assigner_refits_once_per_period_of_the_video_clock(monkeypatch):
    # A live source skips frames: the refit must not wait for an index that is a multiple
    # of refit_every (here every index is odd, so ``index % 4 == 0`` would never refit).
    red, blue = player_feature(RED), player_feature(BLUE)
    assigner = logic.TeamAssigner(fit_frames=1000, min_samples=10_000, refit_every=4)
    refits = []
    fit = assigner._refit
    monkeypatch.setattr(assigner, "_refit", lambda: (refits.append(frame), fit())[1])
    for frame in range(1, 40, 2):
        assigner.observe(frame, [1, 2], [red, blue])
    # The first frame fits the model; then one refit per period of 4 frames.
    assert refits == [1, *range(5, 40, 4)]


def test_lightness_weight_must_be_positive():
    project = load_project_module("team-tracking", "pipeline")
    with pytest.raises(ValueError, match="greater than 0"):
        project.TeamsConfig(lightness_weight=0)


def test_assigner_without_features_reports_unknown():
    assigner = logic.TeamAssigner(fit_frames=5)
    assert assigner.observe(0, [1, 2], [None, None]) == [logic.UNKNOWN, logic.UNKNOWN]
    assert assigner.model is None
    with pytest.raises(ValueError):
        assigner.observe(1, [1], [])


# -- position map ---------------------------------------------------------------------------


def test_position_map_separates_teams():
    positions = logic.PositionMap(200, 100, downscale=4)
    for _ in range(10):
        positions.add(np.array([[20.0, 50.0], [180.0, 50.0], [500.0, 50.0]]), [0, 1, 0])
    a, b = positions.density(0, sigma=5), positions.density(1, sigma=5)
    assert a.shape == (100, 200) and a.max() == pytest.approx(1.0)
    assert a[50, 20] > a[50, 180] and b[50, 180] > b[50, 20]
    image = np.zeros((100, 200, 3), dtype=np.uint8)
    logic.tint(image, a, (0, 0, 255))
    assert image[50, 20, 2] > 100 and image[50, 180].sum() == 0


# -- end to end with a fake model -----------------------------------------------------------

WIDTH, HEIGHT, FRAMES, FPS = 320, 240, 40, 25
PLAYERS = {  # starting box top-left, shirt
    "red1": ((20, 30), RED), "red2": ((20, 140), RED), "red3": ((120, 85), RED),
    "blue1": ((270, 30), BLUE), "blue2": ((270, 140), BLUE), "blue3": ((180, 160), BLUE),
    "ref": ((150, 10), YELLOW),
}


def write_match(path: Path) -> None:
    with VideoWriter(path, fps=FPS, crf=16) as writer:
        for index in range(FRAMES):
            frame = np.full((HEIGHT, WIDTH, 3), GRASS, dtype=np.uint8)
            for name, ((x, y), shirt) in PLAYERS.items():
                step = index if name.startswith("red") else -index if name.startswith(
                    "blue") else 0
                draw_player(frame, x + step, y, shirt)
            writer.write(frame)


@register_backend("fake-team")
class NotGrassSegmenter(Segmenter):
    """Every blob that is not grass is a person, with its exact mask."""

    def __init__(self, config: ModelConfig) -> None:
        self.device = "cpu"

    @property
    def class_names(self) -> dict[int, str]:
        return {0: "person"}

    def predict(self, frame: np.ndarray) -> sv.Detections:
        difference = np.abs(frame.astype(int) - np.array(GRASS)).sum(axis=2)
        foreground = (difference > 60).astype(np.uint8)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(foreground, connectivity=8)
        boxes, masks = [], []
        for label in range(1, count):
            x, y, w, h, area = stats[label]
            if area < 200:
                continue
            boxes.append([x, y, x + w, y + h])
            masks.append(labels == label)
        if not boxes:
            return sv.Detections.empty()
        return sv.Detections(
            xyxy=np.array(boxes, dtype=np.float32), mask=np.array(masks),
            confidence=np.full(len(boxes), 0.9, dtype=np.float32),
            class_id=np.zeros(len(boxes), dtype=int),
        )


def test_pipeline_splits_teams_and_writes_all_outputs(tmp_path: Path):
    project = load_project_module("team-tracking", "pipeline")
    source = tmp_path / "match.mp4"
    write_match(source)
    config = project.TeamTrackingConfig(
        source=source, output_dir=tmp_path / "out", model=ModelConfig(backend="fake-team"),
        teams={"fit_seconds": 0.8, "min_track_seconds": 0.5},
    )
    result = run_pipeline(project.TeamTrackingPipeline(config), config.source,
                          config.output_dir)

    assert result.frames == FRAMES
    rows = {row["team"]: row for row in result.table}
    assert list(rows) == ["A", "B", "other"]
    assert (rows["A"]["kit"], rows["B"]["kit"]) == ("red", "blue")
    assert rows["A"]["players_tracked"] == 3 and rows["B"]["players_tracked"] == 3
    assert rows["other"]["players_tracked"] == 1
    assert rows["A"]["peak_in_view"] == 3 and rows["other"]["peak_in_view"] == 1

    annotated = video_info(result.video_path)
    assert (annotated.width, annotated.height, annotated.total_frames) == (WIDTH, HEIGHT, FRAMES)

    summary = json.loads(result.summary_path.read_text(encoding="utf-8"))
    assert summary["colour_model"]["fitted"] is True
    assert summary["colour_model"]["fixed_at_frame"] == 19
    assert summary["tracks_changed_team"] == 0
    assert summary["teams"]["A"]["kit_colour"] == "red"
    assert len(summary["teams"]["B"]["track_ids"]) == 3
    assert all(track["team"] in {"A", "B", "other"} for track in summary["tracks"])

    with result.table_path.open(encoding="utf-8", newline="") as handle:
        csv_rows = list(csv.DictReader(handle))
    assert [row["team"] for row in csv_rows] == ["A", "B", "other"]

    image = cv2.imread(str(result.extras["positions"]))
    assert image.shape == (HEIGHT, 2 * WIDTH, 3)


def test_default_config_loads():
    project = load_project_module("team-tracking", "pipeline")
    config = load_config(PROJECTS_DIR / "team-tracking" / "config.yaml",
                         project.TeamTrackingConfig)
    assert config.model.classes == ["person"]
    assert config.source.name == "sample.mp4" and config.source.parent.name == "team-tracking"
    assert config.output_dir.name == "team-tracking"
    assert 0 < config.teams.band[0] < config.teams.band[1] <= 1
