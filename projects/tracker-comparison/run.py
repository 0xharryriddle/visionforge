"""Compare the trackers of the `trackers` package on the same detections, frame by frame.

    python projects/tracker-comparison/run.py                        # default clip, all trackers
    python projects/tracker-comparison/run.py --clip vehicle-counting
    python projects/tracker-comparison/run.py --clip all             # every clip + table + chart
    python projects/tracker-comparison/run.py --source my.mp4 --line 0.5 0.1 0.5 0.9
"""

from __future__ import annotations

from pathlib import Path

from pipeline import TrackerComparisonConfig, TrackerComparisonPipeline
from zoo import KINDS

from core.cli import base_parser, format_table, overrides_from_args, print_progress, print_result
from core.config import NULL, load_config
from core.runner import run_pipeline

HERE = Path(__file__).resolve().parent


def run_clip(config: TrackerComparisonConfig, *, quiet: bool = False):
    stem = config.clip or config.source.stem
    print(f"clip    {stem}   source {config.source}")
    pipeline = TrackerComparisonPipeline(config)
    print(f"model   {config.model.weights} on {pipeline.segmenter.device}, "
          f"imgsz {config.model.imgsz}")
    print(f"trackers {', '.join(config.trackers)}   settings {', '.join(config.settings)}")
    for note in (config.truth_note, pipeline.reference_note):
        if note:
            print(f"note    {note}")
    result = run_pipeline(pipeline, config.source, config.output_dir, stem=stem,
                          max_frames=config.max_frames, show=config.show,
                          progress=print_progress)
    if not quiet:
        print_result(result)
    return result


def main() -> None:
    parser = base_parser(__doc__.splitlines()[0], HERE / "config.yaml")
    parser.add_argument("--clip", nargs="+", metavar="NAME",
                        help="clip(s) of config.yaml to run, or 'all'; more than one also "
                             "writes the tracker x clip table and chart")
    parser.add_argument("--trackers", nargs="+", choices=KINDS, metavar="TRACKER",
                        help=f"trackers to compare (default: all of {', '.join(KINDS)})")
    parser.add_argument("--settings", nargs="+", choices=["matched", "defaults"],
                        help="matched (source project's TrackerConfig where it corresponds) "
                             "and/or defaults (library defaults)")
    parser.add_argument("--grid", choices=["matched", "defaults"],
                        help="which settings the side-by-side video shows")
    parser.add_argument("--line", nargs=4, type=float, metavar=("X1", "Y1", "X2", "Y2"),
                        help="count crossings of this line (fractions of the frame)")
    parser.add_argument("--no-line", action="store_true",
                        help="no line: count distinct ids instead")
    args = parser.parse_args()

    overrides = overrides_from_args(args)
    if args.trackers:
        overrides["trackers"] = args.trackers
    if args.settings:
        overrides["settings"] = args.settings
        if args.grid is None and len(args.settings) == 1:
            overrides["grid"] = args.settings[0]
    if args.grid:
        overrides["grid"] = args.grid
    if args.line:
        overrides["count.line"] = {"start": args.line[:2], "end": args.line[2:]}
    if args.no_line:
        overrides["count.line"] = NULL
        overrides["count.gates"] = NULL

    base = load_config(args.config, TrackerComparisonConfig, overrides)
    names = args.clip or [base.clip]
    if names == ["all"]:
        names = list(base.clips)
    unknown = [name for name in names if name not in base.clips and name is not None]
    if unknown:
        parser.error(f"unknown clip(s) {unknown}; choose from {list(base.clips)} or 'all'")

    if len(names) == 1:
        config = load_config(args.config, TrackerComparisonConfig,
                             {**overrides, "clip": names[0] if names[0] else NULL})
        run_clip(config)
        return

    from benchmark import write_benchmark

    results = {}
    for name in names:
        config = load_config(args.config, TrackerComparisonConfig, {**overrides, "clip": name})
        result = run_clip(config, quiet=True)
        print(f"{result.frames} frames in {result.seconds:.1f}s ({result.fps:.1f} fps)\n")
        results[name] = result
    files, rows = write_benchmark(results, base.output_dir)
    print(format_table(rows))
    print()
    for label, path in files.items():
        print(f"{label:<8} {path}")


if __name__ == "__main__":
    main()
