"""YAML configuration with typed schemas and command-line overrides.

A project declares a schema by subclassing :class:`ProjectConfig`, then calls
:func:`load_config`. Unknown keys are rejected so typos fail loudly instead of being ignored.

Relative paths written in a YAML file are resolved against that file's directory, so a
config behaves the same no matter where the command is run from.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Annotated, Any, Literal, TypeVar

import numpy as np
import yaml
from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    PlainSerializer,
    PlainValidator,
    ValidationInfo,
    field_validator,
    model_validator,
)

from core.video import LiveSource

Point2 = tuple[float, float]
Units = Literal["relative", "pixel"]
AnchorName = Literal[
    "center",
    "bottom_center",
    "top_center",
    "center_left",
    "center_right",
    "top_left",
    "top_right",
    "bottom_left",
    "bottom_right",
]


def _resolve_path(value: Path, info: ValidationInfo) -> Path:
    base_dir = (info.context or {}).get("base_dir")
    value = value.expanduser()
    if base_dir is not None and not value.is_absolute():
        value = Path(base_dir) / value
    return value.resolve()


ConfigPath = Annotated[Path, AfterValidator(_resolve_path)]
"""A path that, when relative, is resolved against the directory of the YAML file."""


def _parse_source(value: object, info: ValidationInfo) -> Path | LiveSource:
    live = LiveSource.parse(value)
    if live is not None:
        return live
    if not isinstance(value, (str, Path)) or not str(value).strip():
        raise ValueError("source must be a video path, a webcam index or a stream URL")
    return _resolve_path(Path(value), info)


VideoSource = Annotated[
    Path | LiveSource,
    PlainValidator(_parse_source),
    PlainSerializer(str, return_type=str, when_used="json"),
]
"""A video file (resolved like :data:`ConfigPath`), a webcam index (``0``) or a stream URL
(``rtsp://...``). Both kinds have ``.name`` and ``.stem``."""


class StrictModel(BaseModel):
    """Base for all config sections: unknown keys are errors."""

    model_config = ConfigDict(extra="forbid")


class ModelConfig(StrictModel):
    """Which segmentation backend to build and how to run it."""

    backend: str = "yolo-seg"
    weights: str = "yolo26n-seg.pt"
    """A checkpoint name (downloaded into ``weights/``) or a path; a relative path with a
    folder part is resolved against the YAML file's folder, like every other path."""
    confidence: float = Field(0.3, ge=0.0, le=1.0)
    iou: float = Field(0.5, ge=0.0, le=1.0)
    duplicate_iou: float | None = Field(0.7, ge=0.0, le=1.0)
    """Drop a detection whose box overlaps a more confident one by more than this IoU,
    whatever their classes (one truck reported as both "truck" and "bus"). ``null`` disables."""
    imgsz: int = Field(640, gt=0)
    classes: list[str] = Field(default_factory=list)
    """Class names to keep; empty keeps every class the model knows."""
    device: str = "auto"
    options: dict[str, Any] = Field(default_factory=dict)
    """Backend-specific extras (for example text prompts for an open-vocabulary backend)."""


    @field_validator("weights")
    @classmethod
    def _weights_path(cls, value: str, info: ValidationInfo) -> str:
        path = Path(value).expanduser()
        base_dir = (info.context or {}).get("base_dir")
        if base_dir is not None and path.parent != Path(".") and not path.is_absolute():
            return str((Path(base_dir) / path).resolve())
        return value


class TrackerConfig(StrictModel):
    """ByteTrack settings (see ``core.tracking.Tracker``)."""

    track_activation_threshold: float = Field(0.5, ge=0.0, le=1.0)
    """Minimum confidence for a detection to start a new track."""
    high_conf_det_threshold: float = Field(0.5, ge=0.0, le=1.0)
    """Detections above this are matched first; weaker ones only extend existing tracks."""
    lost_track_buffer: int = Field(30, ge=0)
    """How long a lost track is kept alive, in frames at 30 fps (scaled to the video fps)."""
    minimum_consecutive_frames: int = Field(2, ge=1)
    """Frames a new track must persist before it gets an id."""
    minimum_iou_threshold: float = Field(0.1, ge=0.0, le=1.0)
    stabilize_class: bool = True
    """Report each track's majority class instead of the per-frame class."""


def _check_relative(points: list[Point2] | tuple[Point2, ...], units: Units) -> None:
    if units == "relative":
        for x, y in points:
            if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
                raise ValueError(
                    f"relative coordinates must be within [0, 1], got ({x}, {y}); "
                    "set units: pixel to use pixel coordinates"
                )


def scale_points(points: list[Point2] | tuple[Point2, ...], units: Units, width: int,
                 height: int) -> np.ndarray:
    """Config points as an ``(N, 2)`` float array of pixel coordinates, not rounded.

    Use it where sub-pixel positions matter (a calibration); lines and zones use the rounded
    ``to_pixels`` of their config classes.
    """
    scale = np.array([width - 1, height - 1]) if units == "relative" else np.array([1, 1])
    return np.asarray(points, dtype=float) * scale


def _to_pixels(points: list[Point2] | tuple[Point2, ...], units: Units, width: int, height: int):
    return np.rint(scale_points(points, units, width, height)).astype(np.int32)


class LineConfig(StrictModel):
    """A counting line. Direction of travel is defined relative to ``start -> end``."""

    start: Point2
    end: Point2
    units: Units = "relative"
    anchor: AnchorName = "center"
    """Which point of a box must cross the line."""
    min_frames: int = Field(1, ge=1)
    """Frames an object must stay on the far side before the crossing counts."""

    @model_validator(mode="after")
    def _validate(self) -> LineConfig:
        _check_relative((self.start, self.end), self.units)
        if self.start == self.end:
            raise ValueError("line start and end must differ")
        return self

    def to_pixels(self, width: int, height: int) -> tuple[tuple[int, int], tuple[int, int]]:
        (x1, y1), (x2, y2) = _to_pixels((self.start, self.end), self.units, width, height)
        return (int(x1), int(y1)), (int(x2), int(y2))


class PolygonConfig(StrictModel):
    """A named polygon zone."""

    name: str
    points: list[Point2] = Field(min_length=3)
    units: Units = "relative"

    @model_validator(mode="after")
    def _validate(self) -> PolygonConfig:
        _check_relative(self.points, self.units)
        return self

    def to_pixels(self, width: int, height: int, *, exact: bool = False) -> np.ndarray:
        """Return the polygon as an ``(N, 2)`` array of pixel coordinates: int32, or float
        without rounding when ``exact`` is true."""
        if exact:
            return scale_points(self.points, self.units, width, height)
        return _to_pixels(self.points, self.units, width, height)


class AnnotationConfig(StrictModel):
    """What ``core.annotate.SceneAnnotator`` draws for each detection."""

    color_by: Literal["track", "class"] = "track"
    show_masks: bool = True
    show_boxes: bool = False
    show_traces: bool = False
    show_labels: bool = True
    mask_opacity: float = Field(0.45, ge=0.0, le=1.0)
    trace_length: int = Field(30, ge=1)
    trace_anchor: AnchorName = "center"
    """Point of the box a trace follows (``bottom_center`` follows the feet)."""
    palette: list[str] | None = None
    """Hex colours (``"#ff4040"``) used in this order instead of the default palette."""
    smart_labels: bool = False
    """Move labels that would overlap apart (useful when objects bunch up)."""


class ProjectConfig(StrictModel):
    """Fields every project shares. Subclass it and add project-specific sections."""

    source: VideoSource
    output_dir: ConfigPath
    max_frames: int | None = Field(None, ge=1)
    show: bool = False
    """Show the annotated frames in a window while processing (press ``q`` to stop)."""
    model: ModelConfig = Field(default_factory=ModelConfig)
    tracker: TrackerConfig = Field(default_factory=TrackerConfig)
    annotation: AnnotationConfig = Field(default_factory=AnnotationConfig)


ConfigT = TypeVar("ConfigT", bound=BaseModel)


class _Null:
    """Type of :data:`NULL`."""

    def __repr__(self) -> str:
        return "NULL"


#: Override value that sets a key to null. A plain ``None`` override means "flag not given".
NULL = _Null()


def set_nested(data: dict[str, Any], dotted_key: str, value: Any) -> None:
    """Set ``data["a"]["b"] = value`` for ``dotted_key="a.b"``, creating dicts as needed."""
    *parents, leaf = dotted_key.split(".")
    node = data
    for key in parents:
        child = node.get(key)
        if not isinstance(child, dict):
            child = {}
            node[key] = child
        node = child
    node[leaf] = value


def load_config(
    path: str | Path,
    schema: type[ConfigT],
    overrides: Mapping[str, Any] | None = None,
) -> ConfigT:
    """Load ``path`` into ``schema``, applying ``overrides`` on top.

    ``overrides`` maps dotted keys (``"model.confidence"``) to values; ``None`` values are
    skipped so unset command-line flags can be passed straight through. To set a key to null
    on purpose, pass :data:`NULL` (``--set line=null`` on the command line does that).

    Relative paths are resolved against the folder of the config file, in overrides as well
    as in the file itself. Pass absolute paths in ``overrides`` when they come from somewhere
    else, as ``core.cli.overrides_from_args`` does for command-line flags.
    """
    path = Path(path).expanduser().resolve()
    with path.open(encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path}: the top level of a config file must be a mapping")
    for key, value in (overrides or {}).items():
        if value is not None:
            set_nested(data, key, None if value is NULL else value)
    return schema.model_validate(data, context={"base_dir": path.parent})
