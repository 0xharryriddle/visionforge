"""Find, redraw and export the lines, zones and boxes in a project's ``config.yaml``.

Every project keeps its geometry in the config, as fractions of the frame (``units: relative``,
the default) or as pixels (``units: pixel``): a counting line (``start`` / ``end``), polygons
(``points`` - zones, parking bays, gates, ignore regions, calibration quads) and example boxes
(``boxes``). The numbers were drawn for the project's sample video; a different camera needs
its own.

This module finds those shapes in any config without knowing the project, converts clicks on
a frame into the units the config uses, writes them back into a copy of the config, and
renders the result as a YAML block, a ``--set`` flag or a complete config file. It needs no
model, video or GUI; :mod:`core.draw` is the Gradio app built on it.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import yaml

from core.config import scale_points

Point = tuple[float, float]
KeyPath = tuple[str | int, ...]
Kind = Literal["line", "polygon", "box"]
Units = Literal["relative", "pixel"]

#: Keys of a polygon mapping that say nothing about how many points it must have.
_FREE_POLYGON_KEYS = {"points", "name", "units"}


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _is_point(value: object) -> bool:
    return (isinstance(value, (list, tuple)) and len(value) == 2
            and all(_is_number(item) for item in value))


def _is_points(value: object) -> bool:
    return (isinstance(value, (list, tuple)) and len(value) >= 2
            and all(_is_point(item) for item in value))


def _is_box(value: object) -> bool:
    return (isinstance(value, (list, tuple)) and len(value) == 4
            and all(_is_number(item) for item in value))


def _units(node: Mapping[str, Any]) -> Units:
    return "pixel" if node.get("units") == "pixel" else "relative"


def format_path(path: KeyPath) -> str:
    """``("zones", 1)`` -> ``"zones[1]"``; ``("depth", "reference")`` -> ``"depth.reference"``."""
    text = ""
    for key in path:
        if isinstance(key, int):
            text += f"[{key}]"
        else:
            text += f".{key}" if text else key
    return text


@dataclass(frozen=True)
class Shape:
    """One line, polygon or box found in a config.

    ``path`` is where it lives: the mapping that holds ``start`` / ``end`` or ``points``
    (``("line",)``, ``("zones", 1)``), or the box itself (``("examples", "boxes", 0)``).
    ``points`` are as stored, in ``units``: two for a line (start, end) and for a box (two
    opposite corners), two or more for a polygon.
    """

    path: KeyPath
    kind: Kind
    points: tuple[Point, ...]
    units: Units = "relative"
    name: str | None = None
    fixed_count: bool = False
    """The number of points must stay as it is: the mapping carries other data that belongs
    to them (a calibration's real-world size, one distance per point)."""

    @property
    def label(self) -> str:
        text = format_path(self.path)
        return f"{text} - {self.name}" if self.name else text

    @property
    def is_list_item(self) -> bool:
        """True when the shape is one entry of a list, so entries can be added or removed."""
        return isinstance(self.path[-1], int)


def find_shapes(data: Mapping[str, Any]) -> list[Shape]:
    """Every line, polygon and box in a loaded config, in the order of the file."""
    shapes: list[Shape] = []

    def visit(node: object, path: KeyPath) -> None:
        if isinstance(node, Mapping):
            name = node.get("name") if isinstance(node.get("name"), str) else None
            if _is_point(node.get("start")) and _is_point(node.get("end")):
                points = (tuple(node["start"]), tuple(node["end"]))
                shapes.append(Shape(path, "line", points, _units(node), name))
            if _is_points(node.get("points")):
                points = tuple(tuple(point) for point in node["points"])
                fixed = bool(set(node) - _FREE_POLYGON_KEYS)
                shapes.append(Shape(path, "polygon", points, _units(node), name, fixed))
            boxes = node.get("boxes")
            if isinstance(boxes, list) and boxes and all(_is_box(box) for box in boxes):
                for index, (x1, y1, x2, y2) in enumerate(boxes):
                    shapes.append(Shape((*path, "boxes", index), "box", ((x1, y1), (x2, y2)),
                                        _units(node)))
            for key, value in node.items():
                if key not in ("start", "end", "points", "boxes"):
                    visit(value, (*path, key))
        elif isinstance(node, list):
            for index, value in enumerate(node):
                visit(value, (*path, index))

    visit(data, ())
    return shapes


def to_pixels(points: Sequence[Point], units: Units, width: int, height: int) -> np.ndarray:
    """Stored points as an ``(N, 2)`` integer pixel array for a ``width`` x ``height`` frame."""
    return np.rint(scale_points(list(points), units, width, height)).astype(np.int32)


def from_pixels(clicks: Sequence[Sequence[float]], units: Units, width: int,
                height: int) -> list[Point]:
    """Pixel positions on a ``width`` x ``height`` frame in the units a config stores.

    Relative coordinates are fractions of ``width - 1`` and ``height - 1`` (so 1.0 is the last
    pixel, as :func:`core.config.scale_points` reads them), rounded to four decimals; pixel
    coordinates are whole numbers. Positions outside the frame are moved to its edge.
    """
    points: list[Point] = []
    for x, y in clicks:
        x = min(max(float(x), 0.0), width - 1)
        y = min(max(float(y), 0.0), height - 1)
        if units == "pixel":
            points.append((int(round(x)), int(round(y))))
        else:
            points.append((round(x / max(width - 1, 1), 4), round(y / max(height - 1, 1), 4)))
    return points


def points_needed(shape: Shape) -> tuple[int, int | None]:
    """Smallest and largest number of points ``shape`` accepts (``None`` = no upper limit)."""
    if shape.kind in ("line", "box"):
        return 2, 2
    if shape.fixed_count:
        return len(shape.points), len(shape.points)
    return 3, None


def check_points(shape: Shape, points: Sequence[Point]) -> None:
    """Raise ``ValueError`` when ``points`` cannot replace the points of ``shape``."""
    low, high = points_needed(shape)
    count = len(points)
    if count < low or (high is not None and count > high):
        wanted = f"exactly {low}" if low == high else f"at least {low}"
        raise ValueError(f"{shape.label} needs {wanted} points, got {count}")
    if len({tuple(point) for point in points}) < count:
        raise ValueError(f"{shape.label}: two of the points are the same")


def _node(data: Any, path: KeyPath) -> Any:
    for key in path:
        data = data[key]
    return data


def corners_to_box(points: Sequence[Point]) -> list[float]:
    """Two opposite corners, in any order, as ``[x1, y1, x2, y2]`` (top-left, bottom-right)."""
    (x1, y1), (x2, y2) = points
    return [min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)]


def _write(data: dict[str, Any], shape: Shape, points: Sequence[Point]) -> None:
    if shape.kind == "box":
        _node(data, shape.path[:-1])[shape.path[-1]] = corners_to_box(points)
    elif shape.kind == "line":
        node = _node(data, shape.path)
        node["start"], node["end"] = list(points[0]), list(points[1])
    else:
        _node(data, shape.path)["points"] = [list(point) for point in points]


def replace_points(data: Mapping[str, Any], shape: Shape,
                   points: Sequence[Point]) -> dict[str, Any]:
    """A copy of ``data`` in which ``shape`` has the new ``points`` (given in its units)."""
    check_points(shape, points)
    result = copy.deepcopy(dict(data))
    _write(result, shape, points)
    return result


def add_item(data: Mapping[str, Any], shape: Shape, points: Sequence[Point],
             name: str | None = None) -> dict[str, Any]:
    """A copy of ``data`` with one more entry in the list ``shape`` belongs to.

    The new entry is a copy of ``shape`` (so it keeps its other keys) with the new ``points``
    and, when the entries are named, ``name``.
    """
    if not shape.is_list_item:
        raise ValueError(f"{shape.label} is not an entry of a list; replace it instead")
    check_points(shape, points)
    result = copy.deepcopy(dict(data))
    items = _node(result, shape.path[:-1])
    items.append(copy.deepcopy(items[shape.path[-1]]))
    added = Shape((*shape.path[:-1], len(items) - 1), shape.kind, shape.points, shape.units)
    _write(result, added, points)
    if shape.kind != "box" and isinstance(items[-1], dict) and "name" in items[-1]:
        taken = {item.get("name") for item in items[:-1] if isinstance(item, dict)}
        wanted = (name or "").strip() or f"{shape.name or 'item'} {len(items)}"
        if wanted in taken:
            raise ValueError(f"there is already an entry named {wanted!r}")
        items[-1]["name"] = wanted
    return result


def remove_item(data: Mapping[str, Any], shape: Shape) -> dict[str, Any]:
    """A copy of ``data`` without the list entry ``shape``."""
    if not shape.is_list_item:
        raise ValueError(f"{shape.label} is not an entry of a list and cannot be removed")
    result = copy.deepcopy(dict(data))
    del _node(result, shape.path[:-1])[shape.path[-1]]
    return result


def settable_path(path: KeyPath) -> tuple[str, ...]:
    """The part of ``path`` that ``--set KEY=VALUE`` can address.

    ``--set`` takes dotted keys but no list indices, so the key stops before the first index:
    ``("zones", 1)`` -> ``("zones",)`` (the whole list is set), ``("depth", "reference")``
    stays as it is.
    """
    keys: list[str] = []
    for key in path:
        if isinstance(key, int):
            break
        keys.append(key)
    return tuple(keys)


class _OneLine(list):
    """A list that the YAML block below writes on one line: ``[0.31, 0.72]``."""


class _Dumper(yaml.SafeDumper):
    pass


_Dumper.add_representer(
    _OneLine,
    lambda dumper, value: dumper.represent_sequence("tag:yaml.org,2002:seq", value,
                                                    flow_style=True),
)


def _compact(node: object) -> object:
    """Mark lists of numbers and lists of points so they are written on one line."""
    if isinstance(node, Mapping):
        return {key: _compact(value) for key, value in node.items()}
    if isinstance(node, (list, tuple)):
        if all(_is_number(item) for item in node) or all(_is_point(item) for item in node):
            return _OneLine([list(item) if _is_point(item) else item for item in node])
        return [_compact(item) for item in node]
    return node


def dump_yaml(value: object) -> str:
    """``value`` as YAML in the style of the project configs: points and boxes on one line."""
    return yaml.dump(_compact(value), Dumper=_Dumper, sort_keys=False, allow_unicode=True,
                     width=10_000)


def yaml_block(data: Mapping[str, Any], path: KeyPath) -> str:
    """The part of ``data`` that holds ``path``, as YAML to paste into ``config.yaml``.

    The block starts at the top-level key and replaces everything under the key ``--set``
    would address (see :func:`settable_path`).
    """
    keys = settable_path(path)
    if not keys:
        raise ValueError("a shape cannot live at the top level of a config")
    block: object = _node(data, keys)
    for key in reversed(keys):
        block = {key: block}
    return dump_yaml(block)


def set_flag(data: Mapping[str, Any], path: KeyPath) -> str:
    """The same change as a command-line flag: ``--set "line={start: [...], end: [...]}"``."""
    keys = settable_path(path)
    if not keys:
        raise ValueError("a shape cannot live at the top level of a config")
    value = yaml.safe_dump(_node(data, keys), default_flow_style=True, sort_keys=False,
                           allow_unicode=True, width=1_000_000).strip()
    quote = "'" if '"' in value and "'" not in value else '"'
    if quote == '"':
        value = value.replace('"', '\\"')
    return f"--set {quote}{'.'.join(keys)}={value}{quote}"


def _absolute(value: object, folder: Path, force: bool = False) -> object:
    if not isinstance(value, str) or "://" in value:
        return value
    if force or value.startswith(("./", "../", ".\\", "..\\")):
        path = Path(value).expanduser()
        return path.as_posix() if path.is_absolute() else (folder / path).resolve().as_posix()
    return value


def export_config(data: Mapping[str, Any], config_path: str | Path, note: str = "") -> str:
    """``data`` as a complete config file that works from any folder.

    Paths inside a config are relative to its own folder, so a copy saved elsewhere would
    point nowhere: ``source``, ``output_dir`` and every other value written as ``./...`` or
    ``../...`` are made absolute here. Run the result with
    ``python projects/<name>/run.py --config <file>``.
    """
    folder = Path(config_path).expanduser().resolve().parent

    def walk(node: object, key: str | None = None) -> object:
        if isinstance(node, Mapping):
            return {name: walk(value, name) for name, value in node.items()}
        if isinstance(node, list):
            return [walk(value) for value in node]
        return _absolute(node, folder, force=key in ("source", "output_dir"))

    header = "".join(f"# {line}\n" for line in note.splitlines())
    return header + dump_yaml(walk(copy.deepcopy(dict(data))))
