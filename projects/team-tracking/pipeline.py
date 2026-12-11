"""Team tracking: segment players -> track -> kit colour per player -> two teams, no training.

Everything heavy lives in ``core``; every decision (colour feature, k-means, who is "other",
per-track vote) is made in the model-free ``logic.py``. This file wires the blocks together
and decides what the result looks like.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import supervision as sv
from logic import (
    OTHER,
    TEAM_A,
    TEAM_B,
    TEAM_NAMES,
    UNKNOWN,
    PositionMap,
    TeamAssigner,
    bgr_to_hex,
    colour_feature,
    colour_name,
    feature_to_lab,
    kit_pixels,
    lab_to_bgr,
    team_display_colours,
    tint,
    to_lab,
)
from pydantic import Field, field_validator

from core.annotate import BLACK, WHITE, PanelAnchor, SceneAnnotator, draw_panel, draw_tag
from core.config import AnchorName, ProjectConfig, StrictModel
from core.models import Segmenter, build_segmenter
from core.tracking import Tracker
from core.video import VideoInfo

OTHER_BGR = (150, 50, 120)     # purple: referee, goalkeepers, people off the pitch
UNKNOWN_BGR = (110, 110, 110)  # grey: no colour model yet, or no usable pixels so far
DEFAULT_A_BGR = (0, 110, 255)
DEFAULT_B_BGR = (230, 100, 20)
_BACKGROUND_SAMPLES = 40  # frames kept to build the people-free background of the map
_POSITIONS = {position.value.lower(): position for position in sv.Position}


class TeamsConfig(StrictModel):
    """How kit colours are measured and clustered (see ``logic.py``)."""

    fit_seconds: float = Field(3.0, gt=0)
    """The kit colours are learned on this first part of the video, then kept fixed."""
    band: tuple[float, float] = (0.15, 0.5)
    """Vertical band of each box, from the top, whose mask pixels describe the shirt."""
    drop_green: bool = True
    """Ignore grass-green pixels; set to false when a team wears green."""
    lightness_weight: float = Field(0.5, gt=0, le=1)
    """Weight of lightness against hue (a, b): < 1 makes sun and shade on one kit closer."""
    min_pixels: int = Field(20, ge=1)
    """A player with fewer usable shirt pixels on a frame casts no vote for that frame."""
    outlier_factor: float = Field(3.5, gt=0)
    """``other`` when farther from both kit centres than this many times the kit's spread
    (the median distance of the kit's samples to its centre)."""
    min_radius: float = Field(5.0, ge=0)
    """Floor of a kit's spread (Lab units), so a very uniform kit is not too strict."""
    min_share: float = Field(0.2, gt=0, lt=0.5)
    """A colour cluster with less than this share of the warm-up samples is not a team (a
    referee in a loud colour): it is set aside and the two kits are clustered again."""
    switch_seconds: float = Field(1.0, ge=0)
    """A track whose last this-many seconds of votes (80 % or more) say another team has been
    moved onto another person by the tracker: it restarts with the new team. 0 disables."""
    min_track_seconds: float = Field(1.0, ge=0)
    """Tracks seen for less than this are left out of "players tracked" and of the map."""

    @field_validator("band")
    @classmethod
    def _ordered(cls, band: tuple[float, float]) -> tuple[float, float]:
        if not 0 <= band[0] < band[1] <= 1:
            raise ValueError("band must be (top, bottom) with 0 <= top < bottom <= 1")
        return band


class PositionsConfig(StrictModel):
    """The per-team position map written at the end of the run."""

    anchor: AnchorName = "bottom_center"
    """Box point used as the player's position: the feet."""
    sigma: float = Field(0.025, gt=0, le=0.5)
    """Spread of each footprint, as a fraction of the frame height."""
    downscale: int = Field(4, ge=1, le=16)
    enabled: bool = True


class TeamTrackingConfig(ProjectConfig):
    """``config.yaml`` schema: the shared project fields plus the team settings."""

    teams: TeamsConfig = Field(default_factory=TeamsConfig)
    positions: PositionsConfig = Field(default_factory=PositionsConfig)
    panel: PanelAnchor = "top-left"


class TeamTrackingPipeline:
    """Implements ``core.runner.FramePipeline``; ``finish`` writes the position map."""

    def __init__(self, config: TeamTrackingConfig, segmenter: Segmenter | None = None) -> None:
        self.config = config
        self.segmenter = segmenter or build_segmenter(config.model)
        self.class_names = self.segmenter.class_names

    # -- FramePipeline -------------------------------------------------------------------

    def start(self, info: VideoInfo) -> None:
        teams = self.config.teams
        self.info = info
        self.tracker = Tracker(info.fps, self.config.tracker)
        self.assigner = TeamAssigner(
            round(teams.fit_seconds * info.fps), outlier_factor=teams.outlier_factor,
            min_radius=teams.min_radius, min_share=teams.min_share,
            switch_window=round(teams.switch_seconds * info.fps),
            refit_every=max(1, round(info.fps / 6)),
        )
        self.colours: tuple[tuple[int, int, int], tuple[int, int, int]] = (DEFAULT_A_BGR,
                                                                           DEFAULT_B_BGR)
        self._model_drawn = None
        self.annotator = self._make_annotator()
        # Time is counted in frames of VIDEO time: each processed frame stands for the frames
        # since the previous one (1 for a file; more on a live source that skips frames).
        self._last_index = -1
        self.in_view: list[tuple[int, int, int]] = []
        self.in_view_weight: list[int] = []
        self.frames_seen: dict[int, int] = {}
        self._feet: list[tuple[int, int, np.ndarray, int]] = []  # (frame, track, feet, step)
        self._processed = 0
        self._samples: list[np.ndarray] = []
        total = info.total_frames or round(info.fps * 60)
        self._sample_every = max(1, total // _BACKGROUND_SAMPLES)

    def process(self, frame: np.ndarray, index: int) -> np.ndarray:
        teams_config = self.config.teams
        detections = self.segmenter.predict(frame)
        tracked = self.tracker.update(detections)
        track_ids = [int(t) for t in tracked.tracker_id] if len(tracked) else []

        features = []
        for i in range(len(tracked)):
            mask = None if tracked.mask is None else tracked.mask[i]
            pixels = kit_pixels(frame, mask, tracked.xyxy[i], teams_config.band)
            features.append(colour_feature(pixels, drop_green=teams_config.drop_green,
                                           lightness_weight=teams_config.lightness_weight,
                                           min_pixels=teams_config.min_pixels))
        teams = self.assigner.observe(index, track_ids, features)

        feet = (tracked.get_anchors_coordinates(_POSITIONS[self.config.positions.anchor])
                if len(tracked) else np.empty((0, 2)))
        step = max(1, index - self._last_index)
        self._last_index = index
        for track_id, point in zip(track_ids, feet, strict=True):
            self.frames_seen[track_id] = self.frames_seen.get(track_id, 0) + step
            self._feet.append((index, track_id, point, step))
        self.in_view.append(tuple(sum(1 for t in teams if t == code)  # type: ignore[misc]
                                  for code in (TEAM_A, TEAM_B, OTHER)))
        self.in_view_weight.append(step)
        if self._processed % self._sample_every == 0:
            self._sample_background(frame)
        self._processed += 1

        if self.assigner.model is not self._model_drawn:  # kit colours (re)learned
            self._model_drawn = self.assigner.model
            self.colours = self._team_colours()
            self.annotator = self._make_annotator()
        labels = [f"#{t} {TEAM_NAMES[team]}" for t, team in zip(track_ids, teams, strict=True)]
        scene = self.annotator.draw(frame, tracked, labels, color_index=teams)
        self._draw_panel(scene, self.in_view[-1], index)
        return scene

    def table(self) -> list[dict]:
        """One row per team (A, B) plus the ``other`` people."""
        stats = self._team_stats()
        rows = []
        for code in (TEAM_A, TEAM_B, OTHER):
            row = stats[TEAM_NAMES[code]]
            rows.append({
                "team": TEAM_NAMES[code],
                "kit": row.get("kit_colour", "-"),
                "kit_hex": row.get("kit_hex", "-"),
                "players_tracked": row["players_tracked"],
                "mean_in_view": row["mean_in_view"],
                "peak_in_view": row["peak_in_view"],
            })
        return rows

    def summary(self) -> dict:
        assigner, fps = self.assigner, self.info.fps
        final = assigner.teams()
        switches = assigner.voter.switches
        return {
            "model": {
                "backend": self.config.model.backend,
                "weights": self.config.model.weights,
                "confidence": self.config.model.confidence,
                "imgsz": self.config.model.imgsz,
                "device": self.segmenter.device,
            },
            "colour_model": {
                "fitted": assigner.model is not None,
                "fixed_at_frame": assigner.frozen_at,
                "fixed_at_s": None if assigner.frozen_at is None
                else round((assigner.frozen_at + 1) / fps, 2),
                "samples": assigner.samples,
                "feature": "median CIE Lab of the more saturated half of the shirt pixels "
                           "inside the mask (grass removed), "
                           f"lightness x {self.config.teams.lightness_weight}",
                "outlier_factor": self.config.teams.outlier_factor,
            },
            "teams": self._team_stats(),
            "tracks_total": len(self.frames_seen),
            "tracks_changed_team": assigner.changed_tracks,
            "identity_switches": sum(len(v) for v in switches.values()),
            "tracks": [
                {
                    "tracker_id": track_id,
                    "team": TEAM_NAMES[final.get(track_id, UNKNOWN)],
                    "frames": frames,
                    "seconds": round(frames / fps, 2),
                    "votes": {TEAM_NAMES[code]: count for code, count in
                              sorted(assigner.voter.votes.get(track_id, {}).items())},
                    "switched": [{"at_s": round(at / fps, 2), "team_before": TEAM_NAMES[team]}
                                 for at, team in switches.get(track_id, [])],
                }
                for track_id, frames in sorted(self.frames_seen.items())
            ],
        }

    def finish(self, output_dir: Path, stem: str) -> dict[str, Path]:
        if not self.config.positions.enabled:
            return {}
        path = Path(output_dir) / f"{stem}_positions.png"
        if not cv2.imwrite(str(path), self.render_positions()):
            raise OSError(f"Could not write {path}")
        return {"positions": path}

    # -- results -------------------------------------------------------------------------

    def _people(self) -> dict[tuple[int, int], dict]:
        """The people followed, as ``(track id, team)`` - a track the tracker moved onto
        someone of another team counts once per team - with their time on screen
        (``frames``, recording-frame units) and summed feet position, if on screen for at
        least ``min_track_seconds``."""
        people: dict[tuple[int, int], dict] = {}
        for index, track_id, point, step in self._feet:
            key = (track_id, self.assigner.team_at(track_id, index))
            person = people.setdefault(key, {"frames": 0, "position_sum": np.zeros(2)})
            person["frames"] += step
            person["position_sum"] = person["position_sum"] + point * step
        minimum = self.config.teams.min_track_seconds * self.info.fps
        return {key: p for key, p in people.items() if p["frames"] >= minimum}

    def _team_stats(self) -> dict[str, dict]:
        people = self._people()
        counts = np.array(self.in_view, dtype=float).reshape(-1, 3)
        model = self.assigner.model
        stats: dict[str, dict] = {}
        for column, code in enumerate((TEAM_A, TEAM_B, OTHER)):
            ids = sorted(t for t, team in people if team == code)
            entry: dict = {}
            if model is not None and code in (TEAM_A, TEAM_B):
                lab = feature_to_lab(model.centres[code], self.config.teams.lightness_weight)
                entry.update({
                    "kit_colour": colour_name(lab),
                    "kit_hex": bgr_to_hex(lab_to_bgr(lab)),
                    "kit_lab": [round(float(v), 1) for v in lab],
                    "drawn_as": bgr_to_hex(self.colours[code]),
                })
            entry.update({
                "players_tracked": len(ids),
                "track_ids": ids,
                "mean_in_view": round(float(np.average(counts[:, column],
                                                       weights=self.in_view_weight)), 2)
                if len(counts) else 0,
                "peak_in_view": int(counts[:, column].max()) if len(counts) else 0,
            })
            stats[TEAM_NAMES[code]] = entry
        return stats

    def render_positions(self) -> np.ndarray:
        """Two maps side by side, one per team: where its players were over the whole clip
        (heat in the team colour) and each player's average position (dot with track id)."""
        width, height = self.info.width, self.info.height
        if self._samples:
            background = np.median(np.stack(self._samples), axis=0).astype(np.uint8)
        else:
            background = np.zeros((height, width, 3), dtype=np.uint8)
        grey = cv2.cvtColor(cv2.cvtColor(background, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
        grey = cv2.convertScaleAbs(grey, alpha=0.6, beta=40)  # flatter, so colour stands out

        people = self._people()
        positions = PositionMap(width, height, downscale=self.config.positions.downscale)
        for index, track_id, point, step in self._feet:
            team = self.assigner.team_at(track_id, index)
            if team in (TEAM_A, TEAM_B) and (track_id, team) in people:
                positions.add(point[None], [team], weight=step / self.info.fps)
        sigma = self.config.positions.sigma * height
        stats = self._team_stats()
        panels = []
        for code in (TEAM_A, TEAM_B):
            image = tint(grey.copy(), positions.density(code, sigma), self.colours[code])
            ids = stats[TEAM_NAMES[code]]["track_ids"]
            radius = max(5, round(height / 90))
            for track_id in ids:
                person = people[(track_id, code)]
                x, y = person["position_sum"] / person["frames"]
                centre = (round(float(x)), round(float(y)))
                cv2.circle(image, centre, radius + 2, BLACK, -1, cv2.LINE_AA)
                cv2.circle(image, centre, radius, WHITE, -1, cv2.LINE_AA)
                cv2.circle(image, centre, max(2, radius - 3), self.colours[code], -1,
                           cv2.LINE_AA)
                cv2.putText(image, str(track_id), (centre[0] + radius + 3, centre[1] + 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, BLACK, 3, cv2.LINE_AA)
                cv2.putText(image, str(track_id), (centre[0] + radius + 3, centre[1] + 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, WHITE, 1, cv2.LINE_AA)
            kit = stats[TEAM_NAMES[code]].get("kit_colour", "?")
            draw_panel(image, [["players", len(ids)],
                               ["mean in view", stats[TEAM_NAMES[code]]["mean_in_view"]]],
                       title=f"Team {TEAM_NAMES[code]} ({kit}) - where it played")
            draw_tag(image, "heat = time spent, dot = average position of a player",
                     (width // 2, height - 20), color=self.colours[code])
            panels.append(image)
        return np.hstack(panels)

    # -- drawing helpers -----------------------------------------------------------------

    def _team_colours(self) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
        model = self.assigner.model
        if model is None:
            return DEFAULT_A_BGR, DEFAULT_B_BGR
        weight = self.config.teams.lightness_weight
        kits = [feature_to_lab(model.centres[c], weight) for c in (TEAM_A, TEAM_B)]
        other = to_lab(np.array([OTHER_BGR], dtype=np.uint8))[0]
        other_hue = float(np.degrees(np.arctan2(other[2], other[1])) % 360)
        a, b = team_display_colours(kits, avoid=[other_hue])
        return a, b

    def _make_annotator(self) -> SceneAnnotator:
        palette = [bgr_to_hex(c) for c in (*self.colours, OTHER_BGR, UNKNOWN_BGR)]
        options = self.config.annotation.model_dump()
        options["palette"] = palette
        return SceneAnnotator(self.info.resolution_wh, **options)

    def _draw_panel(self, scene: np.ndarray, now: tuple[int, int, int], index: int) -> None:
        stats_names = self._kit_names()
        rows = [[f"{TEAM_NAMES[code]} {stats_names[code]}", now[column]]
                for column, code in enumerate((TEAM_A, TEAM_B, OTHER))]
        status = "" if self.assigner.frozen else "  (learning kits)"
        draw_panel(scene, rows, title=f"Teams  t = {index / self.info.fps:.1f} s{status}",
                   header=["team", "in view"], anchor=self.config.panel)

    def _kit_names(self) -> dict[int, str]:
        model = self.assigner.model
        names = {TEAM_A: "", TEAM_B: "", OTHER: ""}
        if model is not None:
            weight = self.config.teams.lightness_weight
            for code in (TEAM_A, TEAM_B):
                names[code] = f"({colour_name(feature_to_lab(model.centres[code], weight))})"
        return names

    def _sample_background(self, frame: np.ndarray) -> None:
        self._samples.append(frame.copy())
        if len(self._samples) > 2 * _BACKGROUND_SAMPLES:  # unknown length: thin out
            self._samples = self._samples[::2]
            self._sample_every *= 2
