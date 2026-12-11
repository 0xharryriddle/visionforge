"""Ball trajectory: detect ball and players -> camera motion -> ball path -> flights.

``process`` runs the model on every frame and keeps what the analysis needs (ball candidates,
player boxes with track ids, the frame-to-reference homography). The analysis itself - which
candidate is the ball, the contacts, the flights - needs the frames *after* a contact as well
as before, so it runs once the video is done (``table``/``summary``, all of it in the
model-free ``logic.py``). ``finish`` then draws the annotated video a second time from the
frames kept in memory as JPEG, now with the flights known, and writes the per-frame ball CSV
and the picture of all paths.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from logic import (
    CONTACT,
    BallPoint,
    Candidate,
    Flight,
    apex_height_m,
    attach_players,
    build_flights,
    choose_ball,
    in_foot_zone,
    link_tracklets,
    merge_unclaimed,
    real_seconds,
    split_runs,
    static_candidates,
)
from motion import CameraMotion, apply_h
from pydantic import Field

from core.annotate import BLACK, WHITE, draw_panel, draw_tag, text_scale
from core.config import ProjectConfig, StrictModel
from core.models import Segmenter, build_segmenter
from core.runner import write_table
from core.tracking import Tracker
from core.video import VideoInfo, VideoWriter

REFERENCE_HEIGHT = 720
"""Pixel settings are given for a 720-pixel-high frame and scaled with the frame height."""

FLIGHT_COLOURS = [  # BGR, readable on a light wooden floor
    (0, 200, 0), (230, 80, 0), (0, 0, 230), (200, 0, 200), (0, 140, 255), (160, 120, 0),
    (40, 40, 160), (0, 160, 160),
]
PERSON_BGR = (90, 90, 90)
BALL_BGR = (0, 255, 255)
FILLED_BGR = (255, 255, 0)


class BallConfig(StrictModel):
    """Which detections may be the ball."""

    class_name: str = "volleyball"
    """Name of the ball class among ``model.classes``."""
    confidence: float = Field(0.1, ge=0, le=1)
    foot_fraction: float = Field(0.3, ge=0, lt=1)
    """Drop candidates in this bottom fraction of a person box: shoes, not the ball."""
    static_radius_px: float = Field(6.0, gt=0)
    static_frames: int = Field(12, ge=2)
    """A candidate whose reference spot holds candidates on this many frames is static."""


class PlayerConfig(StrictModel):
    class_name: str = "person"
    confidence: float = Field(0.3, ge=0, le=1)
    reach: float = Field(0.35, ge=0)
    """The nearest player is named at a contact only within this x box height of the box."""


class CameraConfig(StrictModel):
    """Camera-motion compensation (``motion.py``)."""

    compensate: bool = True
    width: int = Field(640, ge=160)
    min_inliers: int = Field(30, ge=4)
    cut_residual: float = Field(12.0, gt=0)
    """Mean grey-level difference (0-255) after warping above which a frame starts a new shot."""


class LinkingConfig(StrictModel):
    """How detections are linked into a path (``logic.link_tracklets`` and after)."""

    max_gap_s: float = Field(0.2, ge=0)
    gate_px: float = Field(20.0, gt=0)
    gate_speed: float = Field(0.6, ge=0)
    start_gate_px: float = Field(45.0, gt=0)
    """Per frame, for a tracklet of one point (no velocity yet)."""
    min_points: int = Field(6, ge=2)
    """Shorter tracklets are flickers, not the ball."""
    min_extent_px: float = Field(30.0, ge=0)
    max_inside: float = Field(0.5, ge=0, le=1)
    """Drop tracklets with more than this share of points inside people's boxes."""
    bridge_s: float = Field(1.0, ge=0)
    """The path continues across this long without a detection (video seconds); frames in
    between are filled from the flight's parabola. A longer gap ends the path ("lost")."""


class FlightConfig(StrictModel):
    """Cutting the path into flights (``logic.segment_flights``)."""

    penalty_px2: float = Field(1500.0, gt=0)
    """Squared pixels a cut must save; larger = fewer contacts."""
    min_points: int = Field(6, ge=3)
    merge_unclaimed: bool = True
    """Join flights across a contact with no player in reach (``logic.merge_unclaimed``)."""


class RenderConfig(StrictModel):
    second_pass: bool = True
    """Draw the annotated video again once the flights are known (frames kept as JPEG)."""
    buffer_frames: int = Field(5400, ge=0)
    """At most this many frames are kept; a longer source keeps the first-pass video."""
    jpeg_quality: int = Field(92, ge=50, le=100)
    trail_s: float = Field(6.0, gt=0)
    """Earlier flights of the rally stay on screen this long (video seconds)."""


class BallTrajectoryConfig(ProjectConfig):
    ball: BallConfig = Field(default_factory=BallConfig)
    players: PlayerConfig = Field(default_factory=PlayerConfig)
    camera: CameraConfig = Field(default_factory=CameraConfig)
    linking: LinkingConfig = Field(default_factory=LinkingConfig)
    flights: FlightConfig = Field(default_factory=FlightConfig)
    render: RenderConfig = Field(default_factory=RenderConfig)
    time_scale: float | None = Field(None, gt=0)
    """Real seconds per video second (0.25 = 4x slow motion, 1 = real time). ``null``: times
    stay in video seconds and no apex height is estimated."""
    time_scale_note: str = ""
    """Where ``time_scale`` comes from; copied into the summary next to every estimate."""


@dataclass
class FrameRecord:
    frame: int
    shot: int
    to_ref: np.ndarray
    people: np.ndarray
    ids: list[int]
    candidates: list[Candidate]
    feet: int = 0


@dataclass
class Analysis:
    ball: dict[int, BallPoint]
    flights: list[Flight]
    flight_of: dict[int, int] = field(default_factory=dict)
    static: int = 0
    raw: int = 0


class BallTrajectoryPipeline:
    """Implements ``core.runner.FramePipeline``; the analysis runs when the video is done."""

    def __init__(self, config: BallTrajectoryConfig, segmenter: Segmenter | None = None) -> None:
        self.config = config
        self.segmenter = segmenter or build_segmenter(config.model)
        names = {name.lower(): cid for cid, name in self.segmenter.class_names.items()}
        for role, name in (("ball", config.ball.class_name),
                           ("players", config.players.class_name)):
            if name.lower() not in names:
                raise ValueError(f"{role}.class_name {name!r} is not among the model classes "
                                 f"{list(self.segmenter.class_names.values())}")
        self.ball_id = names[config.ball.class_name.lower()]
        self.person_id = names[config.players.class_name.lower()]

    # -- FramePipeline -------------------------------------------------------------------

    def start(self, info: VideoInfo) -> None:
        cam = self.config.camera
        self.info = info
        self.px = info.height / REFERENCE_HEIGHT
        self.tracker = Tracker(info.fps, self.config.tracker)
        self.motion = CameraMotion(width=cam.width, min_inliers=cam.min_inliers,
                                   cut_residual=cam.cut_residual)
        self.records: list[FrameRecord] = []
        self.jpegs: list[bytes] = []
        self.buffer_full = False
        self.shot_frames: dict[int, np.ndarray] = {}
        self._analysis: Analysis | None = None

    def process(self, frame: np.ndarray, index: int) -> np.ndarray:
        detections = self.segmenter.predict(frame)
        if len(detections):
            ball = detections[(detections.class_id == self.ball_id)
                              & (detections.confidence >= self.config.ball.confidence)]
            people = detections[(detections.class_id == self.person_id)
                                & (detections.confidence >= self.config.players.confidence)]
        else:
            ball = people = detections
        tracked = self.tracker.update(people)
        boxes = people.xyxy if len(people) else np.empty((0, 4))
        if self.config.camera.compensate:
            step = self.motion.update(frame, boxes)
            to_ref, shot = step.to_ref, step.shot
        else:
            to_ref, shot = np.eye(3), 0
        if shot not in self.shot_frames:
            self.shot_frames[shot] = frame.copy()

        candidates, feet = [], 0
        for (x1, y1, x2, y2), conf in zip(ball.xyxy if len(ball) else [],
                                          ball.confidence if len(ball) else [], strict=True):
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            if in_foot_zone(cx, cy, boxes, self.config.ball.foot_fraction):
                feet += 1
                continue
            rx, ry = apply_h(to_ref, [[cx, cy]])[0]
            inside = bool(np.any((boxes[:, 0] <= cx) & (cx <= boxes[:, 2])
                                 & (boxes[:, 1] <= cy) & (cy <= boxes[:, 3])))
            candidates.append(Candidate(index, float(cx), float(cy), float(rx), float(ry),
                                        float(conf), float(max(x2 - x1, y2 - y1)), inside))
        ids = [int(t) for t in tracked.tracker_id] if len(tracked) else []
        self.records.append(FrameRecord(
            index, shot, to_ref, tracked.xyxy.copy() if len(tracked) else np.empty((0, 4)),
            ids, candidates, feet))
        self._analysis = None
        self._keep(frame)
        return self._draw_first_pass(frame, index, tracked, candidates)

    def table(self) -> list[dict]:
        """One row per flight, times in video seconds (and estimated real seconds)."""
        rows = []
        for f in self.analysis().flights:
            row = self._flight_row(f)
            rows.append({key: row[key] for key in (
                "flight", "start_s", "video_s", "start", "end", "apex_x", "apex_y")})
            if self.config.time_scale is not None:
                rows[-1]["est_real_s"] = row["est_real_s"]
                rows[-1]["est_apex_m"] = row["est_apex_m"]
        return rows

    def summary(self) -> dict:
        analysis = self.analysis()
        fps = self.info.fps
        ball = analysis.ball
        flights = analysis.flights
        contacts = [e for f in flights for e in (f.start, f.end) if e.kind == CONTACT]
        unique_contacts = {e.frame: e for e in contacts}
        shots = sorted({r.shot for r in self.records})
        cuts = [r.frame for r, prev in zip(self.records[1:], self.records, strict=False)
                if r.shot != prev.shot]
        model = self.config.model
        return {
            "model": {"backend": model.backend, "weights": model.weights,
                      "imgsz": model.imgsz, "classes": model.classes,
                      "device": self.segmenter.device},
            "time_unit": "video seconds (frame index / fps)",
            "time_scale": {
                "value": self.config.time_scale,
                "meaning": "real seconds per video second; est_* values use it",
                "note": self.config.time_scale_note or None,
            },
            "shots": {"count": len(shots), "cuts_at_s": [round(c / fps, 2) for c in cuts]},
            "ball": {
                "frames": len(self.records),
                "detected": sum(p.detected for p in ball.values()),
                "filled": sum(not p.detected for p in ball.values()),
                "none": len(self.records) - len(ball),
                "candidates": analysis.raw,
                "dropped_feet": sum(r.feet for r in self.records),
                "dropped_static": analysis.static,
            },
            "flights_total": len(flights),
            "flights_complete": sum(f.complete for f in flights),
            "contacts": len(unique_contacts),
            "contacts_with_player": sum(e.player is not None for e in unique_contacts.values()),
            "flights": [self._flight_row(f) for f in flights],
            "render": "second pass with the flights" if self._second_pass_possible()
            else "first pass only (frames not kept)",
        }

    def finish(self, output_dir: Path, stem: str) -> dict[str, Path]:
        output_dir = Path(output_dir)
        extras = {}
        path = write_table(output_dir / f"{stem}_ball.csv", self.ball_rows())
        extras["ball"] = path
        paths = output_dir / f"{stem}_paths.png"
        if not cv2.imwrite(str(paths), self.render_paths()):
            raise OSError(f"Could not write {paths}")
        extras["paths"] = paths
        if self._second_pass_possible():
            self.render_video(output_dir / f"{stem}_annotated.mp4")
        return extras

    # -- analysis ------------------------------------------------------------------------

    def analysis(self) -> Analysis:
        if self._analysis is None:
            self._analysis = self._analyse()
        return self._analysis

    def _frames(self, seconds: float) -> int:
        return max(1, round(seconds * self.info.fps))

    def _analyse(self) -> Analysis:
        cfg, link = self.config, self.config.linking
        px = self.px
        frames = [r.frame for r in self.records]
        shot_of = {r.frame: r.shot for r in self.records}
        to_ref = {r.frame: r.to_ref for r in self.records}
        raw = sum(len(r.candidates) for r in self.records)
        static_total = 0
        ball: dict[int, BallPoint] = {}
        offset = 0
        for shot in sorted(set(shot_of.values())):
            records = [r for r in self.records if r.shot == shot]
            flat = [c for r in records for c in r.candidates]
            static = static_candidates(flat, cfg.ball.static_radius_px * px,
                                       cfg.ball.static_frames)
            static_total += int(static.sum())
            kept = {id(c) for c, s in zip(flat, static, strict=True) if not s}
            per_frame = [[c for c in r.candidates if id(c) in kept] for r in records]
            tracklets = link_tracklets(per_frame, max_gap=self._frames(link.max_gap_s),
                                       gate_px=link.gate_px * px, gate_speed=link.gate_speed,
                                       start_gate=link.start_gate_px * px)
            chosen = choose_ball(tracklets, min_points=link.min_points,
                                 min_extent=link.min_extent_px * px, max_inside=link.max_inside)
            for point in chosen.values():
                point.tracklet += offset
            offset += len(tracklets)
            ball.update(chosen)

        def to_image(frame: int, rx: float, ry: float) -> tuple[float, float]:
            x, y = apply_h(np.linalg.inv(to_ref[frame]), [[rx, ry]])[0]
            return float(x), float(y)

        bridge = self._frames(link.bridge_s)
        runs = split_runs(ball, frames, shot_of, bridge)
        flights = build_flights(runs, shot_of=shot_of, frames=frames,
                                penalty=cfg.flights.penalty_px2 * px * px,
                                min_points=cfg.flights.min_points, max_gap=bridge,
                                to_image=to_image)
        people = {r.frame: (r.people, r.ids) for r in self.records}
        attach_players(flights, people, cfg.players.reach)
        if cfg.flights.merge_unclaimed:
            flights = merge_unclaimed(flights)
        flight_of = {p.frame: f.number for f in flights for p in f.points}
        for f in flights:  # the ball on every frame: detections plus the filled frames
            for p in f.points:
                ball.setdefault(p.frame, p)
        return Analysis(dict(sorted(ball.items())), flights, flight_of, static_total, raw)

    def _flight_row(self, f: Flight) -> dict:
        fps = self.info.fps
        apex = f.apex()
        video_s = f.frames / fps
        real = real_seconds(video_s, self.config.time_scale)

        def end_text(end) -> str:
            if end.kind != CONTACT:
                return end.kind
            return f"#{end.player}" if end.player is not None else "contact, no player near"

        return {
            "flight": f.number,
            "shot": f.shot,
            "start_s": round(f.start.frame / fps, 2),
            "end_s": round(f.end.frame / fps, 2),
            "video_s": round(video_s, 2),
            "start": end_text(f.start),
            "end": end_text(f.end),
            "start_kind": f.start.kind,
            "end_kind": f.end.kind,
            "start_player": f.start.player,
            "end_player": f.end.player,
            "start_xy": [round(f.start.x), round(f.start.y)],
            "end_xy": [round(f.end.x), round(f.end.y)],
            "apex_s": round(apex.frame / fps, 2),
            "apex_x": round(apex.x),
            "apex_y": round(apex.y),
            "detected_frames": sum(p.detected for p in f.points),
            "filled_frames": sum(not p.detected for p in f.points),
            "fit_rms_px": round(f.rms_px, 1),
            "complete": f.complete,
            "est_real_s": None if real is None else round(real, 2),
            "est_apex_m": round(apex_height_m(real), 2) if real is not None and f.complete
            else None,
        }

    def ball_rows(self) -> list[dict]:
        """One row per processed frame: where the ball is (or none), and its flight."""
        analysis = self.analysis()
        rows = []
        for r in self.records:
            p = analysis.ball.get(r.frame)
            rows.append({
                "time_s": round(r.frame / self.info.fps, 3),
                "frame": r.frame,
                "shot": r.shot,
                "status": "none" if p is None else "detected" if p.detected else "filled",
                "x": None if p is None else round(p.x, 1),
                "y": None if p is None else round(p.y, 1),
                "flight": analysis.flight_of.get(r.frame),
            })
        return rows

    # -- drawing -------------------------------------------------------------------------

    def _keep(self, frame: np.ndarray) -> None:
        if not self.config.render.second_pass or self.buffer_full:
            return
        if len(self.jpegs) >= self.config.render.buffer_frames:
            self.buffer_full, self.jpegs = True, []
            return
        ok, data = cv2.imencode(".jpg", frame,
                                [cv2.IMWRITE_JPEG_QUALITY, self.config.render.jpeg_quality])
        self.jpegs.append(data.tobytes() if ok else b"")

    def _second_pass_possible(self) -> bool:
        return (self.config.render.second_pass and not self.buffer_full
                and len(self.jpegs) == len(self.records))

    def _draw_people(self, scene: np.ndarray, boxes: np.ndarray, ids: list[int],
                     highlight: int | None = None) -> None:
        scale = text_scale(scene) * 0.75
        for (x1, y1, x2, y2), pid in zip(boxes, ids, strict=True):
            colour = (0, 215, 255) if pid == highlight else PERSON_BGR
            thick = 3 if pid == highlight else 1
            cv2.rectangle(scene, (int(x1), int(y1)), (int(x2), int(y2)), colour, thick,
                          cv2.LINE_AA)
            cv2.putText(scene, f"#{pid}", (int(x1), int(y1) - 4), cv2.FONT_HERSHEY_SIMPLEX,
                        scale, BLACK, 3, cv2.LINE_AA)
            cv2.putText(scene, f"#{pid}", (int(x1), int(y1) - 4), cv2.FONT_HERSHEY_SIMPLEX,
                        scale, WHITE if pid != highlight else colour, 1, cv2.LINE_AA)

    def _draw_first_pass(self, frame: np.ndarray, index: int, tracked, candidates,
                         ) -> np.ndarray:
        """While the video is read: players and every ball candidate (not yet decided)."""
        scene = frame.copy()
        ids = [int(t) for t in tracked.tracker_id] if len(tracked) else []
        self._draw_people(scene, tracked.xyxy if len(tracked) else np.empty((0, 4)), ids)
        radius = max(8, round(14 * self.px))
        for c in candidates:
            cv2.circle(scene, (round(c.x), round(c.y)), radius, BALL_BGR, 2, cv2.LINE_AA)
        draw_panel(scene, [["ball candidates", len(candidates)]],
                   title=f"Ball  t = {index / self.info.fps:.1f} s (flights after the run)")
        return scene

    def _to_frame(self, frame: int, points: list[tuple[float, float]]) -> np.ndarray:
        record = self._record_of[frame]
        return apply_h(np.linalg.inv(record.to_ref), points)

    def render_video(self, path: Path) -> None:
        """Second pass: the kept frames with the ball, its flights and the contacts."""
        self._record_of = {r.frame: r for r in self.records}
        previous = -1
        with VideoWriter(path, fps=self.info.fps) as writer:
            for record, data in zip(self.records, self.jpegs, strict=True):
                frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                scene = self.render_frame(frame, record)
                for _ in range(record.frame - previous):  # repeat over skipped frames (live)
                    writer.write(scene)
                previous = record.frame
        self.jpegs = []

    def render_frame(self, frame: np.ndarray, record: FrameRecord) -> np.ndarray:
        analysis = self.analysis()
        fps = self.info.fps
        now = record.frame
        scene = frame.copy()
        current = None
        recent_contact = None
        for f in analysis.flights:
            if f.shot != record.shot or f.start.frame > now:
                continue
            if f.end.frame < now - self.config.render.trail_s * fps:
                continue
            colour = FLIGHT_COLOURS[(f.number - 1) % len(FLIGHT_COLOURS)]
            done = [p for p in f.points if p.frame <= now]
            ongoing = f.end.frame >= now
            if ongoing:
                current = f
            pts = self._to_frame(now, [(p.rx, p.ry) for p in done]) if done else []
            line = np.rint(pts).astype(np.int32)
            thickness = max(2, round((4 if ongoing else 2) * self.px))
            if len(line) >= 2:
                cv2.polylines(scene, [line], False, BLACK, thickness + 2, cv2.LINE_AA)
                cv2.polylines(scene, [line], False, colour, thickness, cv2.LINE_AA)
            apex = f.apex()
            if apex.frame <= now:
                (ax, ay), = self._to_frame(now, [(apex.rx, apex.ry)])
                cv2.drawMarker(scene, (round(ax), round(ay)), colour, cv2.MARKER_TRIANGLE_UP,
                               max(12, round(18 * self.px)), 2, cv2.LINE_AA)
            for end in (f.start, f.end):
                if end.kind == CONTACT and end.frame <= now:
                    point = next((p for p in f.points if p.frame == end.frame), None)
                    if point is None:
                        continue
                    (cx, cy), = self._to_frame(now, [(point.rx, point.ry)])
                    cv2.drawMarker(scene, (round(cx), round(cy)), WHITE, cv2.MARKER_TILTED_CROSS,
                                   max(14, round(20 * self.px)), 3, cv2.LINE_AA)
                    if now - end.frame <= 0.8 * fps:
                        recent_contact = end
        highlight = recent_contact.player if recent_contact is not None else None
        self._draw_people(scene, record.people, record.ids, highlight)
        if recent_contact is not None:
            label = (f"contact: #{recent_contact.player}" if recent_contact.player is not None
                     else "contact: no player near")
            draw_tag(scene, label, (round(recent_contact.x), round(recent_contact.y) - 40),
                     color=(0, 215, 255))
        point = analysis.ball.get(now)
        if point is not None:
            radius = max(10, round(16 * self.px))
            cv2.circle(scene, (round(point.x), round(point.y)), radius, BLACK, 4, cv2.LINE_AA)
            cv2.circle(scene, (round(point.x), round(point.y)), radius,
                       BALL_BGR if point.detected else FILLED_BGR, 2, cv2.LINE_AA)
        rows = [["flights so far", sum(f.start.frame <= now for f in analysis.flights)]]
        if current is not None:
            in_air = (min(now, current.end.frame) - current.start.frame) / fps
            rows.insert(0, [f"flight {current.number}, video s", f"{in_air:.2f}"])
            if self.config.time_scale is not None:
                rows.insert(1, ["  est. real s", f"{in_air * self.config.time_scale:.2f}"])
        draw_panel(scene, rows, title=f"Ball trajectory  t = {now / fps:.1f} s")
        return scene

    def render_paths(self) -> np.ndarray:
        """All flights, one panel per shot, drawn over the shot's first frame (the reference
        of its coordinates); the canvas grows where the camera later looked beyond it."""
        analysis = self.analysis()
        panels = []
        for shot, background in sorted(self.shot_frames.items()):
            flights = [f for f in analysis.flights if f.shot == shot]
            pts = np.array([(p.rx, p.ry) for f in flights for p in f.points]).reshape(-1, 2)
            h, w = background.shape[:2]
            margin = 20
            left = int(max(0, -(pts[:, 0].min() - margin))) if len(pts) else 0
            top = int(max(0, -(pts[:, 1].min() - margin))) if len(pts) else 0
            right = int(max(0, pts[:, 0].max() + margin - w)) if len(pts) else 0
            bottom = int(max(0, pts[:, 1].max() + margin - h)) if len(pts) else 0
            canvas = cv2.copyMakeBorder(background, top, bottom, left, right,
                                        cv2.BORDER_CONSTANT, value=(60, 60, 60))
            canvas = cv2.addWeighted(canvas, 0.75, np.full_like(canvas, 255), 0.25, 0)
            for f in flights:
                colour = FLIGHT_COLOURS[(f.number - 1) % len(FLIGHT_COLOURS)]
                line = np.rint([(p.rx + left, p.ry + top) for p in f.points]).astype(np.int32)
                if len(line) >= 2:
                    cv2.polylines(canvas, [line], False, BLACK, 5, cv2.LINE_AA)
                    cv2.polylines(canvas, [line], False, colour, 3, cv2.LINE_AA)
                apex = f.apex()
                cv2.drawMarker(canvas, (round(apex.rx + left), round(apex.ry + top)), colour,
                               cv2.MARKER_TRIANGLE_UP, 18, 2, cv2.LINE_AA)
                sx, sy = line[0]
                cv2.circle(canvas, (int(sx), int(sy)), 6, colour, -1, cv2.LINE_AA)
                draw_tag(canvas, str(f.number), (int(sx) - 14, int(sy) - 14), color=colour,
                         scale=0.5)
            fps = self.info.fps
            frames = [r.frame for r in self.records if r.shot == shot]
            rows = []
            for f in flights:
                row = self._flight_row(f)
                rows.append([str(f.number), f"{row['start_s']:.2f}", f"{row['video_s']:.2f}",
                             f"{row['start']} -> {row['end']}"])
            legend = table_strip(
                rows, canvas.shape[1],
                title=f"Shot {shot + 1}: {frames[0] / fps:.1f}-{frames[-1] / fps:.1f} s, "
                      f"{len(flights)} flights (times in video seconds)",
                header=["flight", "start s", "length s", "from -> to"])
            panels.append(np.vstack([canvas, legend]))
        if not panels:
            return np.zeros((self.info.height, self.info.width, 3), np.uint8)
        return grid(panels, columns=2, max_width=2560)


def table_strip(rows: list[list[str]], width: int, *, title: str, header: list[str],
                ) -> np.ndarray:
    """A strip ``width`` pixels wide holding a ``core.annotate.draw_panel`` table, to put
    under a picture instead of over it."""
    background = (60, 60, 60)
    page = np.full((720, max(width, 400), 3), background, np.uint8)
    draw_panel(page, rows, title=title, header=header, opacity=1.0)
    used = np.argwhere(np.any(page != background, axis=2))
    height = int(used[:, 0].max()) + 12 if len(used) else 12
    strip = page[:height, :width]
    if strip.shape[1] < width:
        strip = cv2.copyMakeBorder(strip, 0, 0, 0, width - strip.shape[1],
                                   cv2.BORDER_CONSTANT, value=background)
    return strip


def grid(images: list[np.ndarray], *, columns: int, max_width: int) -> np.ndarray:
    """Images side by side, ``columns`` per row, scaled to one width; white padding."""
    width = min(image.shape[1] for image in images)
    scaled = [image if image.shape[1] == width else
              cv2.resize(image, (width, round(image.shape[0] * width / image.shape[1])),
                         interpolation=cv2.INTER_AREA) for image in images]
    rows = []
    for k in range(0, len(scaled), columns):
        row = scaled[k:k + columns]
        height = max(image.shape[0] for image in row)
        cells = [cv2.copyMakeBorder(image, 0, height - image.shape[0], 0, 0,
                                    cv2.BORDER_CONSTANT, value=(255, 255, 255)) for image in row]
        line = np.hstack(cells)
        if rows and line.shape[1] < rows[0].shape[1]:
            line = cv2.copyMakeBorder(line, 0, 0, 0, rows[0].shape[1] - line.shape[1],
                                      cv2.BORDER_CONSTANT, value=(255, 255, 255))
        rows.append(line)
    image = np.vstack(rows)
    if image.shape[1] > max_width:
        factor = max_width / image.shape[1]
        image = cv2.resize(image, None, fx=factor, fy=factor, interpolation=cv2.INTER_AREA)
    return image
