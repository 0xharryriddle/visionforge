"""Background replace: segment people and objects -> pick the subject -> add what they hold ->
stable soft matte -> blur or replace the background.

The models and the video plumbing come from ``core``; the decisions (who is the subject,
which objects are held, how the matte is smoothed and feathered, how the background is
composed) are the model-free ``logic.py``. This file wires them together, keeps the
statistics and writes the extra outputs (alpha matte video, a cut-out PNG, a per-frame table).
"""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path
from typing import Literal

import backend  # noqa: F401  (registers the "yolo-seg-retina" backend)
import cv2
import numpy as np
import supervision as sv
from logic import (
    HELD_CLASSES,
    FrameStats,
    HeldObjects,
    MatteFilter,
    box_iou,
    close_gaps,
    composite,
    cover_fit,
    cutout_rgba,
    extend_to_border,
    flicker_px,
    hands_from_keypoints,
    inside_fraction,
    masked_blur,
    parse_colour,
    per_frame_rows,
    per_second,
    select_subjects,
    studio_backdrop,
)
from pydantic import Field

from core.annotate import draw_panel
from core.config import ConfigPath, ModelConfig, ProjectConfig, StrictModel
from core.models import KEYPOINTS, Segmenter, build_segmenter
from core.runner import write_table
from core.video import VideoInfo, VideoWriter

Mode = Literal["image", "blur", "colour", "matte"]


class SubjectConfig(StrictModel):
    """Who is the subject."""

    min_confidence: float = Field(0.3, ge=0, le=1)
    """People below this confidence are ignored."""
    max_subjects: int = Field(2, ge=1)
    min_relative_area: float = Field(0.25, ge=0, le=1)
    """A second person is a subject only if their mask is at least this share of the largest."""
    min_area: float = Field(0.01, ge=0, le=1)
    """Nobody smaller than this share of the frame is a subject."""
    incumbent_bonus: float = Field(1.5, ge=1)
    """Last frame's subject ranks as if this much larger (stops the choice flipping)."""
    incumbent_overlap: float = Field(0.5, ge=0, le=1)
    """A person counts as last frame's subject when this share of them lies inside it."""
    border_px: int = Field(6, ge=0)
    """Carry the mask out to the frame edge where it stops this close to it (see
    ``logic.extend_to_border``)."""


class HeldConfig(StrictModel):
    """Objects in the subject's hands."""

    enabled: bool = True
    classes: list[str] = Field(default_factory=lambda: list(HELD_CLASSES))
    """COCO classes that can be held (segmented together with ``person``)."""
    min_confidence: float = Field(0.25, ge=0, le=1)
    min_contact: float = Field(0.05, ge=0, le=1)
    """Share of the object's outline that must touch the subject's mask."""
    touch_px: int = Field(3, ge=0)
    confirm_frames: int = Field(2, ge=1)
    """A hand must be on the object in this many frames in a row before it is attached."""
    keep_frames: int = Field(15, ge=0)
    """An object stays attached this many frames after a hand was last on it (while touching)."""
    pose_weights: str = "yolo26n-pose.pt"
    """Pose model that finds the wrists (only run when an object touches the subject)."""
    pose_confidence: float = Field(0.3, ge=0, le=1)
    wrist_confidence: float = Field(0.3, ge=0, le=1)
    hand_extent: float = Field(0.4, ge=0)
    """The hand reaches this far beyond the wrist, as a fraction of the arm scale (the longest
    of forearm, upper arm and shoulder width in the picture)."""
    hand_reach: float = Field(0.08, ge=0)
    """An object counts as in the hand within this distance of the hand line (x arm scale)."""
    hand_min_px: float = Field(4.0, ge=0)
    close_px: int = Field(4, ge=0)
    """Close gaps up to about twice this wide between a held object and the hand holding it
    (two masks rarely meet exactly)."""


class MatteConfig(StrictModel):
    """Turning the hard mask into a soft, stable alpha matte."""

    temporal: float = Field(0.6, ge=0, lt=1)
    """Weight of the previous frame on static pixels (0 = no temporal smoothing)."""
    static_threshold: float = Field(6.0, ge=0)
    """A pixel is static when its brightness changed by less than this (0-255 levels)."""
    edge_band_px: int = Field(4, ge=0)
    """Smooth only within this distance of the mask's outline (0 = every static pixel)."""
    erode_px: int = Field(1, ge=0)
    feather_sigma: float = Field(1.2, ge=0)
    hold_frames: int = Field(5, ge=0)
    """Keep the last matte this many frames when the subject is not found."""


class BackgroundConfig(StrictModel):
    """What goes behind the subject."""

    mode: Mode = "image"
    """``image``, ``blur`` (the real background, blurred), ``colour`` or ``matte`` (the alpha
    matte itself, white = subject)."""
    image: ConfigPath | None = None
    """Picture for ``image`` mode, scaled to cover the frame (relative to the config file).
    ``null``: a built-in studio backdrop (``logic.studio_backdrop``)."""
    colour: str = "#1f6f5c"
    blur_sigma: float = Field(18.0, gt=0)
    """Gaussian sigma of ``blur`` mode, in pixels of the full frame."""


class OutputConfig(StrictModel):
    show_panel: bool = True
    show_matte_inset: bool = True
    """A small picture of the alpha matte in the bottom-right corner."""
    matte_video: bool = True
    """Also write ``<stem>_matte.mp4``: the alpha matte as a grey video (no panel)."""
    cutout_time: float = Field(4.5, ge=0)
    """Second of the video saved as ``<stem>_cutout.png`` (subject with transparency); the
    last frame when the video is shorter."""


class BackgroundReplaceConfig(ProjectConfig):
    subject: SubjectConfig = Field(default_factory=SubjectConfig)
    held: HeldConfig = Field(default_factory=HeldConfig)
    matte: MatteConfig = Field(default_factory=MatteConfig)
    background: BackgroundConfig = Field(default_factory=BackgroundConfig)
    output: OutputConfig = Field(default_factory=OutputConfig)


def segmentation_model_config(config: BackgroundReplaceConfig) -> ModelConfig:
    """The model settings actually used: ``person`` plus the held classes, unless
    ``model.classes`` names classes itself."""
    if config.model.classes:
        return config.model
    classes = ["person", *config.held.classes] if config.held.enabled else ["person"]
    return config.model.model_copy(update={"classes": classes})


def pose_model_config(config: BackgroundReplaceConfig) -> ModelConfig:
    return ModelConfig(backend="yolo-pose", weights=config.held.pose_weights,
                       confidence=config.held.pose_confidence, imgsz=config.model.imgsz,
                       device=config.model.device, duplicate_iou=None)


class BackgroundReplacePipeline:
    """Implements ``core.runner.FramePipeline``.

    ``segmenter`` and ``pose`` can be injected (tests, the app's model cache). After each
    :meth:`process`, :attr:`last_alpha` holds the frame's alpha matte (float32, 0-1).
    """

    def __init__(self, config: BackgroundReplaceConfig, segmenter: Segmenter | None = None,
                 pose: Segmenter | None = None) -> None:
        self.config = config
        self.segmenter = segmenter or build_segmenter(segmentation_model_config(config))
        self.class_names = self.segmenter.class_names
        self._pose = pose
        self._background_image: np.ndarray | None = None
        path = config.background.image
        if config.background.mode == "image" and path is not None:
            image = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if image is None:
                raise FileNotFoundError(f"background.image not found or not an image: {path}")
            self._background_image = image
        self._colour = parse_colour(config.background.colour)

    @property
    def pose(self) -> Segmenter:
        if self._pose is None:
            self._pose = build_segmenter(pose_model_config(self.config))
        return self._pose

    # -- FramePipeline -------------------------------------------------------------------

    def start(self, info: VideoInfo) -> None:
        matte = self.config.matte
        self.info = info
        self.filter = MatteFilter(temporal=matte.temporal, static_threshold=matte.static_threshold,
                                  edge_band_px=matte.edge_band_px, erode_px=matte.erode_px,
                                  feather_sigma=matte.feather_sigma,
                                  hold_frames=matte.hold_frames)
        held = self.config.held
        self.held = HeldObjects(min_contact=held.min_contact, touch_px=held.touch_px,
                                confirm_frames=held.confirm_frames,
                                keep_frames=held.keep_frames)
        self.stats: list[FrameStats] = []
        self.held_counts: dict[str, int] = {}
        self.pose_runs = 0
        self._previous_subject: np.ndarray | None = None
        self.last_alpha: np.ndarray | None = None
        self._backdrop: np.ndarray | None = None
        self._cutout: np.ndarray | None = None
        self._last: tuple[np.ndarray, np.ndarray] | None = None
        self._cutout_index = round(self.config.output.cutout_time * info.fps)
        self._matte_dir: Path | None = None
        self._matte_writer: VideoWriter | None = None
        if self.config.output.matte_video:
            self._matte_dir = Path(tempfile.mkdtemp(prefix="background-replace-"))
            self._matte_writer = VideoWriter(self._matte_dir / "matte.mp4", fps=info.fps)
            self._matte_writer.__enter__()

    def process(self, frame: np.ndarray, index: int) -> np.ndarray:
        hard, people, subjects, held = self.subject_mask(frame, index)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        previous_alpha = self.last_alpha
        alpha = self.filter.update(gray, hard)
        flicker = flicker_px(previous_alpha, alpha, self.filter.static)
        self.last_alpha = alpha

        alpha_u8 = np.clip(alpha * 255 + 0.5, 0, 255).astype(np.uint8)
        if self.config.background.mode == "matte":
            scene = cv2.cvtColor(alpha_u8, cv2.COLOR_GRAY2BGR)
        else:
            scene = composite(frame, alpha, self._background(frame, alpha))
        share = float(np.count_nonzero(alpha >= 0.5)) / alpha.size
        self.stats.append(FrameStats(index=index, people=people, subjects=subjects,
                                     held=tuple(held), matte_share=share, flicker=flicker,
                                     held_matte=self.filter.held))
        for name in held:
            self.held_counts[name] = self.held_counts.get(name, 0) + 1

        if self._matte_writer is not None:
            self._matte_writer.write(cv2.cvtColor(alpha_u8, cv2.COLOR_GRAY2BGR))
        if self._cutout is None and index >= self._cutout_index:
            self._cutout = cutout_rgba(frame, alpha)
        self._last = (frame, alpha)

        output = self.config.output
        if output.show_matte_inset and self.config.background.mode != "matte":
            self._draw_inset(scene, alpha_u8)
        if output.show_panel:
            self._draw_panel(scene, subjects, held, share, flicker)
        return scene

    def table(self) -> list[dict]:
        return per_second(self.stats, self.info.fps)

    def summary(self) -> dict:
        frames = len(self.stats)
        flicker = [s.flicker for s in self.stats if s.flicker is not None]
        with_subject = sum(1 for s in self.stats if s.subjects > 0)
        model = segmentation_model_config(self.config)
        return {
            "model": {
                "backend": model.backend,
                "weights": model.weights,
                "confidence": model.confidence,
                "imgsz": model.imgsz,
                "device": self.segmenter.device,
                "pose_weights": self.config.held.pose_weights if self.config.held.enabled
                else None,
            },
            "subject": self.config.subject.model_dump(mode="json"),
            "held": {k: v for k, v in self.config.held.model_dump(mode="json").items()
                     if k != "classes"},
            "matte": self.config.matte.model_dump(mode="json"),
            "background": self.config.background.model_dump(mode="json"),
            "frames_with_subject": with_subject,
            "frames_with_two_subjects": sum(1 for s in self.stats if s.subjects >= 2),
            "frames_matte_held": sum(1 for s in self.stats if s.held_matte),
            "frames_with_held_object": sum(1 for s in self.stats if s.held),
            "held_object_frames": dict(sorted(self.held_counts.items())),
            "pose_runs": self.pose_runs,
            "matte_share_mean": round(float(np.mean([s.matte_share for s in self.stats])), 4)
            if frames else 0.0,
            "flicker_px_mean": round(float(np.mean(flicker)), 4) if flicker else None,
            "flicker_px_p95": round(float(np.percentile(flicker, 95)), 4) if flicker else None,
        }

    def finish(self, output_dir: Path, stem: str) -> dict[str, Path]:
        files: dict[str, Path] = {}
        files["frames"] = write_table(output_dir / f"{stem}_frames.csv",
                                      per_frame_rows(self.stats, self.info.fps))
        if self._matte_writer is not None and self._matte_dir is not None:
            self._matte_writer.__exit__(None, None, None)
            self._matte_writer = None
            target = output_dir / f"{stem}_matte.mp4"
            shutil.move(str(self._matte_dir / "matte.mp4"), target)
            shutil.rmtree(self._matte_dir, ignore_errors=True)
            files["matte"] = target
        if self._cutout is None and self._last is not None:  # video shorter than cutout_time
            self._cutout = cutout_rgba(*self._last)
        if self._cutout is not None:
            target = output_dir / f"{stem}_cutout.png"
            cv2.imwrite(str(target), self._cutout)
            files["cutout"] = target
        return files

    # -- the subject ---------------------------------------------------------------------

    def subject_mask(self, frame: np.ndarray,
                     index: int) -> tuple[np.ndarray | None, int, int, list[str]]:
        """The hard (boolean) subject mask of one frame, before any smoothing.

        Returns ``(mask or None, people found, people kept, names of held objects)``.
        """
        detections = self.segmenter.predict(frame)
        height, width = frame.shape[:2]
        if len(detections) == 0 or detections.mask is None:
            self._previous_subject = None
            return None, 0, 0, []
        names = [self.class_names.get(int(c), str(c)) for c in detections.class_id]
        confidence = detections.confidence if detections.confidence is not None else \
            np.ones(len(detections))
        subject_cfg = self.config.subject
        people = [i for i, name in enumerate(names)
                  if name == "person" and confidence[i] >= subject_cfg.min_confidence]
        areas = [float(np.count_nonzero(detections.mask[i])) for i in people]
        incumbent = [inside_fraction(detections.mask[i], self._previous_subject)
                     >= subject_cfg.incumbent_overlap for i in people]
        chosen = select_subjects(areas, incumbent, max_subjects=subject_cfg.max_subjects,
                                 min_relative_area=subject_cfg.min_relative_area,
                                 incumbent_bonus=subject_cfg.incumbent_bonus,
                                 min_area=subject_cfg.min_area * height * width)
        if not chosen:
            self._previous_subject = None
            return None, len(people), 0, []
        subject_ids = [people[k] for k in chosen]
        subject = np.zeros((height, width), dtype=bool)
        for i in subject_ids:
            subject |= detections.mask[i]
        self._previous_subject = subject.copy()

        held_names: list[str] = []
        if self.config.held.enabled:
            held_names = self._add_held(frame, index, detections, names, confidence,
                                        subject_ids, subject)
        extend_to_border(subject, subject_cfg.border_px)
        return subject, len(people), len(subject_ids), held_names

    def _add_held(self, frame: np.ndarray, index: int, detections: sv.Detections,
                  names: list[str], confidence: np.ndarray, subject_ids: list[int],
                  subject: np.ndarray) -> list[str]:
        """OR the held objects into ``subject`` (in place); return their class names."""
        held = self.config.held
        allowed = set(held.classes)
        objects = [i for i, name in enumerate(names)
                   if name in allowed and confidence[i] >= held.min_confidence]
        masks = [detections.mask[i] for i in objects]
        touching = self.held.touching(masks, subject)
        hands = []
        if touching:  # the pose model only runs when something touches the subject
            self.pose_runs += 1
            hands = self._subject_hands(frame, detections.xyxy[subject_ids])
        attached = self.held.update(masks, [detections.xyxy[i] for i in objects],
                                    [names[i] for i in objects], subject, hands, index,
                                    touching=touching)
        for item in attached:
            subject |= masks[item.index]
            close_gaps(subject, detections.xyxy[objects[item.index]], held.close_px)
        return [item.name for item in attached]

    def _subject_hands(self, frame: np.ndarray, subject_boxes: np.ndarray):
        poses = self.pose.predict(frame)
        if len(poses) == 0 or KEYPOINTS not in poses.data:
            return []
        keep = [j for j in range(len(poses))
                if max(box_iou(poses.xyxy[j], box) for box in subject_boxes) >= 0.3]
        if not keep:
            return []
        held = self.config.held
        return hands_from_keypoints(poses.data[KEYPOINTS][keep],
                                    min_confidence=held.wrist_confidence,
                                    extent=held.hand_extent, reach=held.hand_reach,
                                    min_radius=held.hand_min_px)

    # -- drawing -------------------------------------------------------------------------

    def _background(self, frame: np.ndarray, alpha: np.ndarray) -> np.ndarray:
        background = self.config.background
        height, width = frame.shape[:2]
        if background.mode == "blur":
            return masked_blur(frame, alpha, background.blur_sigma)
        if self._backdrop is None or self._backdrop.shape[:2] != (height, width):
            if background.mode == "colour":
                self._backdrop = np.empty_like(frame)
                self._backdrop[...] = self._colour
            elif self._background_image is not None:
                self._backdrop = cover_fit(self._background_image, (width, height))
            else:
                self._backdrop = studio_backdrop((width, height))
        return self._backdrop

    def _draw_inset(self, scene: np.ndarray, alpha_u8: np.ndarray) -> None:
        height, width = scene.shape[:2]
        inset_w = max(32, width // 6)
        inset_h = max(18, round(inset_w * height / width))
        small = cv2.resize(alpha_u8, (inset_w, inset_h), interpolation=cv2.INTER_AREA)
        margin = max(4, width // 100)
        y0, x0 = height - inset_h - margin, width - inset_w - margin
        if y0 < 0 or x0 < 0:
            return
        scene[y0:y0 + inset_h, x0:x0 + inset_w] = small[..., None]
        cv2.rectangle(scene, (x0 - 1, y0 - 1), (x0 + inset_w, y0 + inset_h), (255, 255, 255), 1)
        cv2.putText(scene, "alpha", (x0 + 4, y0 + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                    (0, 200, 255), 1, cv2.LINE_AA)

    def _draw_panel(self, scene: np.ndarray, subjects: int, held: list[str], share: float,
                    flicker: float | None) -> None:
        draw_panel(
            scene,
            [["subjects", subjects],
             ["held", ", ".join(sorted(set(held))) or "-"],
             ["matte", f"{100 * share:.0f}%"],
             ["flicker", "-" if flicker is None else f"{flicker:.2f} px"]],
            title=f"background: {self.config.background.mode}",
        )

