"""Shared command-line plumbing so every project's ``run.py`` looks and behaves the same.

Typical use in a project::

    parser = base_parser("Count vehicles crossing a line.", HERE / "config.yaml")
    parser.add_argument("--line", nargs=4, type=float)          # project-specific flag
    args = parser.parse_args()
    config = load_config(args.config, MyConfig, overrides_from_args(args))
    result = run_pipeline(MyPipeline(config), config.source, config.output_dir, show=config.show,
                          max_frames=config.max_frames, progress=print_progress)
    print_result(result)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import yaml

from core.config import NULL
from core.runner import RunResult
from core.video import LiveSource


def parse_source(text: str) -> Path | LiveSource:
    """``--source`` value: a webcam index or URL becomes a ``LiveSource``, the rest a path."""
    return LiveSource.parse(text) or Path(text)


def base_parser(description: str, default_config: str | Path) -> argparse.ArgumentParser:
    """Parser with the flags every project supports. Flags override the YAML config."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", type=Path, default=Path(default_config),
                        help="YAML config file (default: %(default)s)")
    parser.add_argument("--source", type=parse_source,
                        help="input video file, webcam index (0) or stream URL (rtsp://...)")
    parser.add_argument("--output-dir", type=Path, help="where results are written")
    parser.add_argument("--weights", "--model", dest="weights",
                        help="model checkpoint, e.g. yolo26s-seg.pt")
    parser.add_argument("--confidence", "--conf", dest="confidence", type=float,
                        help="detection confidence threshold (0-1)")
    parser.add_argument("--device", help="auto, cpu, cuda:0, mps ...")
    parser.add_argument("--max-frames", type=int, help="only process the first N frames")
    parser.add_argument("--show", action="store_true", default=None,
                        help="show the result in a window while processing (q to stop)")
    parser.add_argument("--set", dest="assignments", action="append", default=[],
                        metavar="KEY=VALUE",
                        help="override any config key, e.g. --set tracker.lost_track_buffer=60 "
                             "(relative paths here are relative to the config file)")
    return parser


def _weights_arg(weights: str | None) -> str | None:
    """``--weights runs/best.pt`` is relative to the current directory: make it absolute.
    A bare name (``yolo26s-seg.pt``) stays a name, found in or downloaded to ``weights/``."""
    if weights is None or Path(weights).parent == Path("."):
        return weights
    return str(Path(weights).expanduser().resolve())


class Overrides(dict):
    """Dotted-key overrides in which assigning ``None`` (a flag that was not given) is a no-op.

    Projects map their own flags with ``overrides["key"] = args.flag``; without this, a flag
    left out would wipe a ``--set key=value`` given for the same key.
    """

    def __setitem__(self, key: str, value: Any) -> None:
        if value is not None:
            super().__setitem__(key, value)


def overrides_from_args(args: argparse.Namespace) -> dict[str, Any]:
    """Translate parsed flags into dotted-key overrides for ``load_config``.

    Paths given on the command line are relative to the current directory (unlike paths
    inside the YAML file, which are relative to that file), so they are made absolute here.
    The result ignores later assignments of ``None``, so a project flag that was not given
    leaves a ``--set`` of the same key alone.
    """
    source = args.source
    if isinstance(source, Path):
        source = str(source.resolve())  # a file, relative to where the command is run
    overrides = Overrides()
    overrides.update({
        "source": source,
        "show": args.show,
        "output_dir": str(args.output_dir.resolve()) if args.output_dir else None,
        "model.weights": _weights_arg(args.weights),
        "model.confidence": args.confidence,
        "model.device": args.device,
        "max_frames": args.max_frames,
    })
    for assignment in args.assignments:
        key, separator, raw = assignment.partition("=")
        if not separator or not key:
            raise SystemExit(f"--set expects KEY=VALUE, got {assignment!r}")
        value = yaml.safe_load(raw)
        overrides[key.strip()] = NULL if value is None else value  # --set line=null
    return overrides


def print_progress(done: int, total: int | None) -> None:
    """Progress indicator: one updating line in a terminal, sparse lines when piped."""
    text = f"frame {done}/{total} ({done / total:5.1%})" if total else f"frame {done}"
    if sys.stdout.isatty():
        sys.stdout.write("\r" + text + ("\n" if total and done >= total else ""))
        sys.stdout.flush()
        return
    step = max(1, total // 10) if total else 100
    if done % step == 0 or done == total:
        print(text, flush=True)


def format_table(rows: list[dict]) -> str:
    """Plain-text table: first column left-aligned, the rest right-aligned."""
    if not rows:
        return "(no rows)"
    columns = list(dict.fromkeys(key for row in rows for key in row))
    cells = [[str(row.get(column, "")) for column in columns] for row in rows]
    widths = [max(len(column), *(len(line[i]) for line in cells))
              for i, column in enumerate(columns)]

    def render(values: list[str]) -> str:
        parts = [values[0].ljust(widths[0])]
        parts += [value.rjust(widths[i]) for i, value in enumerate(values) if i > 0]
        return "  ".join(parts)

    return "\n".join([render(columns), "  ".join("-" * width for width in widths),
                      *(render(line) for line in cells)])


def print_result(result: RunResult) -> None:
    """Print the result table and where the output files were written."""
    print()
    print(format_table(result.table))
    print()
    print(f"{result.frames} frames in {result.seconds:.1f}s ({result.fps:.1f} fps end to end)")
    print(f"video    {result.video_path}")
    print(f"summary  {result.summary_path}")
    print(f"table    {result.table_path}")
    for label, path in result.extras.items():
        print(f"{label:<8} {path}")
