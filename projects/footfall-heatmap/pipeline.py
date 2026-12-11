"""Footfall heatmap: segment people -> track -> count line crossings + accumulate where feet go.

Heavy lifting lives in ``core`` (model, tracker, line counter, drawing) and in the model-free
``logic.py`` (heat accumulation, colouring, time bins); this file wires them together and
decides what the result looks like.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import cv2
import numpy as np
import supervision as sv
from logic import (
    HeatAccumulator,
    blend_heat,
    colour_bar,
    format_clock,
    median_background,
    time_bins,
)
from pydantic import Field

from core.annotate import FONT, WHITE, SceneAnnotator, draw_line, draw_panel, text_scale
from core.config import AnchorName, LineConfig, ProjectConfig, StrictModel
from core.counting import LineCounter
from core.models import Segmenter, build_segmenter
from core.tracking import Tracker
from core.video import VideoInfo

COLORMAPS = {
    "turbo": cv2.COLORMAP_TURBO,
    "jet": cv2.COLORMAP_JET,
    "inferno": cv2.COLORMAP_INFERNO,
    "magma": cv2.COLORMAP_MAGMA,
    "plasma": cv2.COLORMAP_PLASMA,
    "viridis": cv2.COLORMAP_VIRIDIS,
    "hot": cv2.COLORMAP_HOT,
}
_POSITIONS = {position.value.lower(): position for position in sv.Position}
_BACKGROUND_SAMPLES = 40  # frames kept (up to twice as many) for the background of the PNG


class HeatmapConfig(StrictModel):
    """How presence is accumulated and drawn."""

    anchor: AnchorName = "bottom_center"
    """Box point that marks where a person is: the bottom centre is where the feet are."""
    sigma: float = Field(0.015, gt=0, le=0.5)
    """Spread of each footprint, as a fraction of the frame height."""
    downscale: int = Field(4, ge=1, le=16)
    """The map is kept at 1/downscale of the frame resolution (faster, visually identical)."""
    percentile: float = Field(95.0, gt=0, le=100)
    """The colour scale saturates at this percentile of the heated area (100 = maximum)."""
    gamma: float = Field(0.5, gt=0)
    """< 1 lifts faint paths, 1 is linear."""
    opacity: float = Field(0.7, ge=0, le=1)
    """Opacity of the hottest pixels on the video; it falls to 0 with the heat."""
    image_opacity: float = Field(0.8, ge=0, le=1)
    """Same, for the final heatmap image."""
    min_level: float = Field(0.03, ge=0, le=1)
    """Normalised heat below this is not drawn at all."""
    colormap: Literal["turbo", "jet", "inferno", "magma", "plasma", "viridis", "hot"] = "turbo"
    show_on_video: bool = True
    show_feet: bool = True
    """Mark the feet point of every tracked person with a dot."""


class FootfallConfig(ProjectConfig):
    """``config.yaml`` schema: the shared project fields, the counting line and the heatmap."""

    line: LineConfig
    bin_seconds: float = Field(5.0, ge=1)
    """Length of one time bin of the entries/exits series, in seconds."""
    heatmap: HeatmapConfig = Field(default_factory=HeatmapConfig)


class FootfallPipeline:
    """Implements ``core.runner.FramePipeline``; :meth:`render_heatmap` gives the final image."""

    def __init__(self, config: FootfallConfig, segmenter: Segmenter | None = None) -> None:
        self.config = config
        self.segmenter = segmenter or build_segmenter(config.model)
        self.class_names = self.segmenter.class_names

    # -- FramePipeline -------------------------------------------------------------------

    def start(self, info: VideoInfo) -> None:
        line, heat = self.config.line, self.config.heatmap
        start, end = line.to_pixels(info.width, info.height)
        self.info = info
        self.tracker = Tracker(info.fps, self.config.tracker)
        self.counter = LineCounter(start, end, anchor=line.anchor, min_frames=line.min_frames)
        self.annotator = SceneAnnotator.from_config(info.resolution_wh, self.config.annotation)
        self.heat = HeatAccumulator(info.width, info.height, sigma=heat.sigma * info.height,
                                    downscale=heat.downscale)
        self.visible: list[int] = []
        """People tracked on each processed frame."""
        self.indices: list[int] = []
        """Frame index of each processed frame (a live source skips indices)."""
        self._samples: list[np.ndarray] = []
        # Every frame at first, thinned out as the run goes on (see _sample_background): the
        # run may stop long before the container's frame count (--max-frames, the app's limit).
        self._sample_every = 1
        self._next_sample = 0

    def process(self, frame: np.ndarray, index: int) -> np.ndarray:
        heat = self.config.heatmap
        detections = self.segmenter.predict(frame)
        tracked = self.tracker.update(detections)
        self.counter.update(tracked, frame_index=index)

        feet = (tracked.get_anchors_coordinates(_POSITIONS[heat.anchor]) if len(tracked)
                else np.empty((0, 2)))
        # One footprint per person per frame, weighted by the time since the previous processed
        # frame (1/fps on a file, more where a live source skipped frames): person-seconds.
        step = index - self.indices[-1] if self.indices else 1
        self.heat.add(feet, weight=step / self.info.fps)
        self.visible.append(len(tracked))
        self.indices.append(index)
        if index >= self._next_sample:  # not "index % every": a live source skips indices
            self._sample_background(frame)
            self._next_sample = index + self._sample_every

        scene = frame.copy()
        if heat.show_on_video:
            blend_heat(scene, self._heat_values(), max_opacity=heat.opacity,
                       min_level=heat.min_level, colormap=COLORMAPS[heat.colormap])
        # Line before the people, so masks and id labels stay readable on top of it.
        draw_line(scene, self.counter.start, self.counter.end)
        labels = [f"#{int(tracker_id)}" for tracker_id in tracked.tracker_id] if len(tracked) \
            else []
        scene = self.annotator.draw(scene, tracked, labels)
        if heat.show_feet:
            radius = max(3, round(min(scene.shape[:2]) / 180))
            for x, y in np.rint(feet).astype(int):
                cv2.circle(scene, (int(x), int(y)), radius + 1, (0, 0, 0), -1, cv2.LINE_AA)
                cv2.circle(scene, (int(x), int(y)), radius, WHITE, -1, cv2.LINE_AA)
        draw_panel(scene, self._panel_rows(len(tracked)), title="Footfall")
        return scene

    def table(self) -> list[dict]:
        """One row per time bin, then a TOTAL row (the whole run)."""
        rows = [
            {
                "time": f"{format_clock(row['start_s'])}-{format_clock(row['end_s'])}",
                "in": row["in"],
                "out": row["out"],
                "total": row["total"],
                "peak_visible": row["peak_visible"],
            }
            for row in self.series()
        ]
        rows.append({"time": "TOTAL", "in": self.counter.in_count,
                     "out": self.counter.out_count, "total": self.counter.total,
                     "peak_visible": self.peak_visible})
        return rows

    def summary(self) -> dict:
        fps = self.info.fps
        peak_frame = self.indices[int(np.argmax(self.visible))] if self.visible else None
        heat = self.config.heatmap
        return {
            "model": {
                "backend": self.config.model.backend,
                "weights": self.config.model.weights,
                "confidence": self.config.model.confidence,
                "device": self.segmenter.device,
            },
            "line": {"start": list(self.counter.start), "end": list(self.counter.end),
                     "anchor": self.counter.anchor},
            "total": {"in": self.counter.in_count, "out": self.counter.out_count,
                      "all": self.counter.total},
            "peak_visible": {
                "people": self.peak_visible,
                "frame_index": peak_frame,
                "time_s": None if peak_frame is None else round(peak_frame / fps, 2),
            },
            "bin_seconds": self.config.bin_seconds,
            "series": self.series(),
            "heatmap": {
                "anchor": heat.anchor,
                "sigma_px": round(heat.sigma * self.info.height, 1),
                "peak_person_seconds": round(self.heat.peak, 2),
                "colormap": heat.colormap,
            },
            "events": [
                {
                    "tracker_id": event.tracker_id,
                    "direction": event.direction,
                    "frame_index": event.frame_index,
                    "time_s": round(event.frame_index / fps, 2),
                }
                for event in self.counter.events
            ],
        }

    # -- extras --------------------------------------------------------------------------

    @property
    def peak_visible(self) -> int:
        return max(self.visible, default=0)

    @property
    def frames_seen(self) -> int:
        """Length of the run in frames of the video clock (processed or skipped)."""
        return self.indices[-1] + 1 if self.indices else 0

    def series(self) -> list[dict]:
        """Entries, exits and peak head count per ``bin_seconds`` bin."""
        events = [(event.frame_index, event.direction) for event in self.counter.events]
        return time_bins(events, self.info.fps, self.config.bin_seconds, self.frames_seen,
                         visible=self.visible, indices=self.indices)

    def render_heatmap(self) -> np.ndarray:
        """The accumulated heatmap over a people-free background, with a legend (BGR)."""
        heat = self.config.heatmap
        if self._samples:
            background = median_background(self._samples)
        else:
            background = np.zeros((self.info.height, self.info.width, 3), dtype=np.uint8)
        # Grey background so the colours of the heat are the only colours in the picture.
        grey = cv2.cvtColor(background, cv2.COLOR_BGR2GRAY)
        image = cv2.cvtColor(grey, cv2.COLOR_GRAY2BGR)
        blend_heat(image, self._heat_values(), max_opacity=heat.image_opacity,
                   min_level=heat.min_level, colormap=COLORMAPS[heat.colormap])
        draw_line(image, self.counter.start, self.counter.end)
        seconds = self.frames_seen / self.info.fps
        draw_panel(
            image,
            [["in", self.counter.in_count], ["out", self.counter.out_count],
             ["peak", self.peak_visible], ["duration", format_clock(seconds)]],
            title="Footfall heatmap",
        )
        self._draw_legend(image)
        return image

    def save_heatmap(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(path), self.render_heatmap()):
            raise OSError(f"Could not write {path}")
        return path

    # -- helpers -------------------------------------------------------------------------

    def finish(self, output_dir: Path, stem: str) -> dict[str, Path]:
        """This project's extra output (see ``core.runner``): the final heatmap image."""
        return {"heatmap": self.save_heatmap(Path(output_dir) / f"{stem}_heatmap.png")}

    def _heat_values(self) -> np.ndarray:
        heat = self.config.heatmap
        return self.heat.normalised(percentile=heat.percentile, gamma=heat.gamma)

    def _sample_background(self, frame: np.ndarray) -> None:
        self._samples.append(frame.copy())
        if len(self._samples) > 2 * _BACKGROUND_SAMPLES:  # unknown length: thin out
            self._samples = self._samples[::2]
            self._sample_every *= 2

    def _panel_rows(self, visible_now: int) -> list[list[object]]:
        return [
            ["in", self.counter.in_count],
            ["out", self.counter.out_count],
            ["visible", visible_now],
            ["peak", self.peak_visible],
        ]

    def _draw_legend(self, image: np.ndarray) -> None:
        """Colour bar in the bottom-right corner: from little to most time spent."""
        scale = text_scale(image)
        height, width = image.shape[:2]
        bar_w, bar_h = round(width * 0.22), max(8, round(height * 0.022))
        margin, pad = round(14 * scale), round(10 * scale)
        thickness = max(1, round(scale * 1.6))
        caption = "time spent here"
        (text_w, text_h), _ = cv2.getTextSize(caption, FONT, scale, thickness)
        box_w = max(bar_w, text_w) + 2 * pad
        box_h = text_h * 2 + bar_h + 4 * pad
        x0, y0 = width - box_w - margin, height - box_h - margin
        region = image[y0:y0 + box_h, x0:x0 + box_w]
        cv2.addWeighted(np.zeros_like(region), 0.7, region, 0.3, 0, dst=region)
        cv2.putText(image, caption, (x0 + pad, y0 + pad + text_h), FONT, scale, WHITE,
                    thickness, cv2.LINE_AA)
        bar_y = y0 + 2 * pad + text_h
        image[bar_y:bar_y + bar_h, x0 + pad:x0 + pad + bar_w] = colour_bar(
            bar_w, bar_h, COLORMAPS[self.config.heatmap.colormap])
        label_y = bar_y + bar_h + pad + text_h
        cv2.putText(image, "low", (x0 + pad, label_y), FONT, scale, WHITE, thickness,
                    cv2.LINE_AA)
        (high_w, _), _ = cv2.getTextSize("high", FONT, scale, thickness)
        cv2.putText(image, "high", (x0 + pad + bar_w - high_w, label_y), FONT, scale, WHITE,
                    thickness, cv2.LINE_AA)
