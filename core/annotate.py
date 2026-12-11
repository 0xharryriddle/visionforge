"""Drawing helpers: instance masks with id labels, counting lines, zones, skeletons, stat panels.

All text is drawn with OpenCV's built-in fonts, which only cover ASCII - keep labels ASCII.
Colours are BGR tuples, like everything else in OpenCV.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import cv2
import numpy as np
import supervision as sv

from core.config import AnchorName, AnnotationConfig
from core.counting import in_direction

FONT = cv2.FONT_HERSHEY_SIMPLEX
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
YELLOW = (0, 220, 255)
GREEN = (80, 200, 80)
RED = (70, 70, 230)

PanelAnchor = Literal["top-left", "top-right", "bottom-left", "bottom-right"]
Bgr = tuple[int, int, int]

COCO_SKELETON: tuple[tuple[int, int], ...] = (
    (5, 7), (7, 9), (6, 8), (8, 10),          # arms
    (5, 6), (5, 11), (6, 12), (11, 12),       # torso
    (11, 13), (13, 15), (12, 14), (14, 16),   # legs
    (0, 1), (0, 2), (1, 3), (2, 4),           # head
)
"""Limbs of the 17-joint COCO pose, as pairs of joint indices."""


def text_scale(frame: np.ndarray) -> float:
    """A font scale that stays readable from 360p to 4K."""
    return max(0.4, min(frame.shape[:2]) / 720 * 0.6)


def track_labels(detections: sv.Detections, class_names: dict[int, str]) -> list[str]:
    """Labels such as ``"#12 car"`` for tracked detections."""
    if len(detections) == 0:
        return []
    tracker_ids = detections.tracker_id
    labels = []
    for index, class_id in enumerate(detections.class_id):
        name = class_names.get(int(class_id), str(int(class_id)))
        labels.append(name if tracker_ids is None else f"#{int(tracker_ids[index])} {name}")
    return labels


class SceneAnnotator:
    """Draws masks, optional boxes/traces and one label per detection.

    Args:
        resolution_wh: Frame size, used to scale line thickness and text.
        color_by: ``"track"`` gives each object its own colour, ``"class"`` one per class.
        show_masks / show_boxes / show_traces / show_labels: Toggle the layers.
        mask_opacity: Blend factor of the mask overlay.
        trace_anchor: Point of the box the traces follow (``"bottom_center"`` = the feet).
        palette: Hex colours used in order instead of supervision's default palette.
    """

    def __init__(
        self,
        resolution_wh: tuple[int, int],
        *,
        color_by: Literal["track", "class"] = "track",
        show_masks: bool = True,
        show_boxes: bool = False,
        show_traces: bool = False,
        show_labels: bool = True,
        mask_opacity: float = 0.45,
        trace_length: int = 30,
        trace_anchor: AnchorName = "center",
        palette: Sequence[str] | None = None,
        smart_labels: bool = False,
    ) -> None:
        lookup = sv.ColorLookup.TRACK if color_by == "track" else sv.ColorLookup.CLASS
        colors = sv.ColorPalette.from_hex(list(palette)) if palette else sv.ColorPalette.DEFAULT
        thickness = sv.calculate_optimal_line_thickness(resolution_wh=resolution_wh)
        scale = sv.calculate_optimal_text_scale(resolution_wh=resolution_wh)
        self._color_by = color_by
        self._mask = sv.MaskAnnotator(color=colors, opacity=mask_opacity, color_lookup=lookup)
        self._box = sv.BoxAnnotator(color=colors, thickness=thickness, color_lookup=lookup)
        self._trace = sv.TraceAnnotator(
            color=colors, position=sv.Position[trace_anchor.upper()], thickness=thickness,
            trace_length=trace_length, color_lookup=lookup,
        )
        self._label = sv.LabelAnnotator(
            color=colors,
            text_scale=scale,
            text_thickness=max(1, thickness // 2),
            text_padding=4,
            text_position=sv.Position.TOP_LEFT,
            color_lookup=lookup,
            smart_position=smart_labels,  # nudge labels apart instead of stacking them
        )
        self.show_masks = show_masks
        self.show_boxes = show_boxes
        self.show_traces = show_traces
        self.show_labels = show_labels

    @classmethod
    def from_config(
        cls, resolution_wh: tuple[int, int], config: AnnotationConfig
    ) -> SceneAnnotator:
        return cls(resolution_wh, **config.model_dump())

    def draw(
        self,
        frame: np.ndarray,
        detections: sv.Detections,
        labels: Sequence[str] | None = None,
        *,
        color_index: Sequence[int] | np.ndarray | None = None,
    ) -> np.ndarray:
        """Return an annotated copy of ``frame``.

        ``color_index`` gives one palette index per detection and overrides ``color_by``: use
        it to colour by something only the project knows (the zone someone stands in, a team,
        a state). Index ``i`` is the ``i``-th colour of ``palette``, wrapping around.
        """
        scene = frame.copy()
        if len(detections) == 0:
            return scene
        tracked = detections.tracker_id is not None
        lookup = None
        if color_index is not None:
            lookup = np.asarray(color_index, dtype=np.int64)
            if lookup.shape != (len(detections),):
                raise ValueError(
                    f"color_index needs one entry per detection ({len(detections)}), "
                    f"got shape {lookup.shape}"
                )
        elif self._color_by == "track" and not tracked:
            raise ValueError('color_by="track" needs tracked detections; use color_by="class"')
        if self.show_masks and detections.mask is not None:
            scene = self._mask.annotate(scene, detections, custom_color_lookup=lookup)
        if self.show_boxes:
            scene = self._box.annotate(scene, detections, custom_color_lookup=lookup)
        if self.show_traces and tracked:
            scene = self._trace.annotate(scene, detections, custom_color_lookup=lookup)
        if self.show_labels and labels is not None:
            scene = self._label.annotate(scene, detections, labels=list(labels),
                                         custom_color_lookup=lookup)
        return scene


def draw_line(
    frame: np.ndarray,
    start: tuple[int, int],
    end: tuple[int, int],
    *,
    color: tuple[int, int, int] = YELLOW,
    show_direction: bool = True,
) -> np.ndarray:
    """Draw a counting line in place, with a small arrow pointing in the "in" direction."""
    thickness = max(2, round(min(frame.shape[:2]) / 240))
    cv2.line(frame, start, end, BLACK, thickness + 2, cv2.LINE_AA)
    cv2.line(frame, start, end, color, thickness, cv2.LINE_AA)
    for point in (start, end):
        cv2.circle(frame, point, thickness * 2, BLACK, -1, cv2.LINE_AA)
        cv2.circle(frame, point, thickness * 2 - 1, color, -1, cv2.LINE_AA)
    if show_direction:
        scale = text_scale(frame) * 1.15
        normal = in_direction(start, end)
        middle = (np.asarray(start, dtype=float) + np.asarray(end, dtype=float)) / 2
        tip = middle + normal * 60 * scale
        tail_xy = (round(middle[0]), round(middle[1]))
        tip_xy = (round(tip[0]), round(tip[1]))
        cv2.arrowedLine(frame, tail_xy, tip_xy, BLACK, thickness + 2, cv2.LINE_AA, tipLength=0.35)
        cv2.arrowedLine(frame, tail_xy, tip_xy, color, thickness, cv2.LINE_AA, tipLength=0.35)
        # Centre the "IN" label just beyond the arrow head.
        (width, height), _ = cv2.getTextSize("IN", FONT, scale, max(1, round(scale * 2)))
        centre = tip + normal * (max(width, height) / 2 + 8 * scale)
        origin = (round(centre[0] - width / 2), round(centre[1] + height / 2))
        _outlined_text(frame, "IN", origin, scale, color)
    return frame


def draw_polygon(
    frame: np.ndarray,
    points: np.ndarray,
    *,
    color: tuple[int, int, int] = YELLOW,
    label: str | None = None,
    fill_opacity: float = 0.15,
) -> np.ndarray:
    """Draw a zone outline in place, lightly filled, with an optional label at its centroid.

    For several zones use :func:`draw_polygons`: one blend for all of them, and tag labels
    that stay readable on any fill.
    """
    polygon = np.asarray(points, dtype=np.int32).reshape(-1, 1, 2)
    if fill_opacity > 0:
        overlay = frame.copy()
        cv2.fillPoly(overlay, [polygon], color)
        cv2.addWeighted(overlay, fill_opacity, frame, 1 - fill_opacity, 0, dst=frame)
    thickness = max(2, round(min(frame.shape[:2]) / 360))
    cv2.polylines(frame, [polygon], isClosed=True, color=color, thickness=thickness,
                  lineType=cv2.LINE_AA)
    if label:
        scale = text_scale(frame)
        (width, height), _ = cv2.getTextSize(label, FONT, scale, max(1, round(scale * 2)))
        centre = polygon.reshape(-1, 2).mean(axis=0)
        origin = (round(centre[0] - width / 2), round(centre[1] + height / 2))
        _outlined_text(frame, label, origin, scale, color)
    return frame


def draw_polygons(
    frame: np.ndarray,
    polygons: Sequence[np.ndarray],
    *,
    colors: Bgr | Sequence[Bgr] = YELLOW,
    labels: Sequence[str | None] | None = None,
    fill_opacity: float = 0.15,
) -> np.ndarray:
    """Draw many zones in place with a single blend (cheap even for dozens of polygons).

    ``colors`` is one BGR colour for all zones or one per zone. ``labels`` are drawn as
    filled tags in the zone's colour, centred on each zone.
    """
    shapes = [np.asarray(points, dtype=np.int32).reshape(-1, 1, 2) for points in polygons]
    if not shapes:
        return frame
    per_zone = [colors] * len(shapes) if _is_bgr(colors) else [tuple(c) for c in colors]
    if len(per_zone) != len(shapes):
        raise ValueError(f"{len(shapes)} polygons but {len(per_zone)} colours")
    if labels is not None and len(labels) != len(shapes):
        raise ValueError(f"{len(shapes)} polygons but {len(labels)} labels")
    if fill_opacity > 0:
        overlay = frame.copy()
        for shape, color in zip(shapes, per_zone, strict=True):
            cv2.fillPoly(overlay, [shape], color)
        cv2.addWeighted(overlay, fill_opacity, frame, 1 - fill_opacity, 0, dst=frame)
    thickness = max(2, round(min(frame.shape[:2]) / 360))
    for shape, color in zip(shapes, per_zone, strict=True):
        cv2.polylines(frame, [shape], isClosed=True, color=color, thickness=thickness,
                      lineType=cv2.LINE_AA)
    for index, label in enumerate(labels or []):
        if label:
            centre = shapes[index].reshape(-1, 2).mean(axis=0)
            draw_tag(frame, label, (round(centre[0]), round(centre[1])), color=per_zone[index])
    return frame


def draw_tag(
    frame: np.ndarray,
    text: str,
    center: tuple[int, int],
    *,
    color: Bgr = YELLOW,
    scale: float | None = None,
) -> np.ndarray:
    """Draw ``text`` in place on a filled box of ``color``, centred on ``center``.

    The text is black or white, whichever contrasts with ``color``; the box is kept inside
    the frame.
    """
    scale = text_scale(frame) if scale is None else scale
    thickness = max(1, round(scale * 1.6))
    (width, height), baseline = cv2.getTextSize(text, FONT, scale, thickness)
    pad = round(5 * scale) + 1
    frame_h, frame_w = frame.shape[:2]
    x0 = min(max(0, center[0] - width // 2 - pad), max(0, frame_w - width - 2 * pad))
    y0 = min(max(0, center[1] - height // 2 - pad), max(0, frame_h - height - baseline - 2 * pad))
    x1, y1 = x0 + width + 2 * pad, y0 + height + baseline + 2 * pad
    cv2.rectangle(frame, (x0, y0), (x1, y1), color, -1, cv2.LINE_AA)
    blue, green, red = color
    luminance = 0.114 * blue + 0.587 * green + 0.299 * red
    cv2.putText(frame, text, (x0 + pad, y0 + pad + height), FONT, scale,
                BLACK if luminance > 140 else WHITE, thickness, cv2.LINE_AA)
    return frame


def draw_skeleton(
    frame: np.ndarray,
    keypoints: np.ndarray,
    *,
    colors: Bgr | Sequence[Bgr] = WHITE,
    min_confidence: float = 0.5,
    edges: Sequence[tuple[int, int]] = COCO_SKELETON,
) -> np.ndarray:
    """Draw pose skeletons in place.

    ``keypoints`` is ``(N, K, 3)`` - x, y and confidence per joint - as the ``yolo-pose``
    backend stores it in ``detections.data[KEYPOINTS]``. ``colors`` is one BGR colour for
    everyone or one per person. Joints below ``min_confidence``, and limbs touching them, are
    skipped.
    """
    people = np.asarray(keypoints, dtype=float).reshape(-1, *np.shape(keypoints)[-2:])
    if len(people) == 0:
        return frame
    per_person = [colors] * len(people) if _is_bgr(colors) else [tuple(c) for c in colors]
    if len(per_person) != len(people):
        raise ValueError(f"{len(people)} skeletons but {len(per_person)} colours")
    thickness = max(2, round(min(frame.shape[:2]) / 300))
    for joints, color in zip(people, per_person, strict=True):
        seen = joints[:, 2] >= min_confidence
        points = np.rint(joints[:, :2]).astype(int)
        for a, b in edges:
            if a < len(joints) and b < len(joints) and seen[a] and seen[b]:
                cv2.line(frame, tuple(points[a]), tuple(points[b]), BLACK, thickness + 2,
                         cv2.LINE_AA)
                cv2.line(frame, tuple(points[a]), tuple(points[b]), color, thickness, cv2.LINE_AA)
        for point in points[seen]:
            cv2.circle(frame, tuple(point), thickness + 1, BLACK, -1, cv2.LINE_AA)
            cv2.circle(frame, tuple(point), thickness, color, -1, cv2.LINE_AA)
    return frame


def _is_bgr(value: object) -> bool:
    return (isinstance(value, tuple) and len(value) == 3
            and all(isinstance(channel, (int, np.integer)) for channel in value))


def draw_panel(
    frame: np.ndarray,
    rows: Sequence[Sequence[object]],
    *,
    title: str | None = None,
    header: Sequence[str] | None = None,
    anchor: PanelAnchor = "top-left",
    opacity: float = 0.7,
) -> np.ndarray:
    """Draw a small table on a translucent dark panel, in place.

    The first column is left-aligned, the others right-aligned (they are usually numbers).

    >>> draw_panel(frame, [["car", 3, 1], ["bus", 0, 1]],
    ...            title="Vehicles", header=["class", "in", "out"])   # doctest: +SKIP
    """
    scale = text_scale(frame)
    thickness = max(1, round(scale * 1.6))
    table = [[str(cell) for cell in row] for row in rows]
    lines: list[tuple[list[str], tuple[int, int, int]]] = []
    if header is not None:
        lines.append(([str(cell) for cell in header], YELLOW))
    lines += [(row, WHITE) for row in table]

    def size(text: str) -> tuple[int, int]:
        (width, height), _ = cv2.getTextSize(text, FONT, scale, thickness)
        return width, height

    line_height = round(size("Ag")[1] * 1.9)
    gap = round(18 * scale)
    pad = round(12 * scale)
    columns = max((len(cells) for cells, _ in lines), default=0)
    widths = [
        max((size(cells[i])[0] for cells, _ in lines if i < len(cells)), default=0)
        for i in range(columns)
    ]
    table_width = sum(widths) + gap * max(0, columns - 1)
    title_width = size(title)[0] if title else 0
    panel_w = max(table_width, title_width) + 2 * pad
    panel_h = line_height * (len(lines) + (1 if title else 0)) + 2 * pad - round(line_height * 0.3)

    frame_h, frame_w = frame.shape[:2]
    margin = round(12 * scale)
    x0 = margin if "left" in anchor else frame_w - panel_w - margin
    y0 = margin if "top" in anchor else frame_h - panel_h - margin
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(frame_w, x0 + panel_w), min(frame_h, y0 + panel_h)

    region = frame[y0:y1, x0:x1]
    cv2.addWeighted(np.zeros_like(region), opacity, region, 1 - opacity, 0, dst=region)

    baseline = y0 + pad + size("Ag")[1]
    if title:
        cv2.putText(frame, title, (x0 + pad, baseline), FONT, scale, WHITE, thickness + 1,
                    cv2.LINE_AA)
        baseline += line_height
    for cells, color in lines:
        x = x0 + pad
        for i, cell in enumerate(cells):
            offset = 0 if i == 0 else widths[i] - size(cell)[0]
            cv2.putText(frame, cell, (x + offset, baseline), FONT, scale, color, thickness,
                        cv2.LINE_AA)
            x += widths[i] + gap
        baseline += line_height
    return frame


def _outlined_text(
    frame: np.ndarray,
    text: str,
    origin: tuple[int, int],
    scale: float,
    color: tuple[int, int, int],
) -> None:
    thickness = max(1, round(scale * 2))
    cv2.putText(frame, text, origin, FONT, scale, BLACK, thickness + 2, cv2.LINE_AA)
    cv2.putText(frame, text, origin, FONT, scale, color, thickness, cv2.LINE_AA)
