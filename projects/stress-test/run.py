"""Degrade a sample clip in controlled steps and re-run the same counter on every version.

    python projects/stress-test/run.py                              # default clip and degradation
    python projects/stress-test/run.py --degradation lowlight --levels 1/16 1/64 1/256
    python projects/stress-test/run.py --clip vehicle-counting --degradation all
    python projects/stress-test/run.py --all --seeds 0 1 2          # every clip x degradation
"""

from __future__ import annotations

from pathlib import Path

from logic import DEGRADATIONS, parse_level
from pipeline import StressTestConfig, StressTestPipeline

from core.cli import base_parser, format_table, overrides_from_args, print_progress, print_result
from core.config import load_config
from core.runner import run_pipeline

HERE = Path(__file__).resolve().parent


def run_one(config: StressTestConfig, *, quiet: bool = False):
    """One clip and one degradation: the grid video, summary, table, events, chart."""
    stem = f"{config.clip or config.source.stem}_{config.degradation}"
    pipeline = StressTestPipeline(config)
    spec = DEGRADATIONS[config.degradation]
    print(f"clip    {config.clip or '-'}   source {config.source}")
    print(f"model   {config.model.weights} on {pipeline.segmenter.device}, "
          f"imgsz {config.model.imgsz}")
    print(f"degradation {spec.name} ({spec.parameter}, {spec.unit}): "
          + ", ".join(f"{value:g}" for value in config.level_values)
          + (f"   seeds {config.seeds}" if spec.stochastic else ""))
    if config.truth_note:
        print(f"note    {config.truth_note}")
    result = run_pipeline(pipeline, config.source, config.output_dir, stem=stem,
                          max_frames=config.max_frames, show=config.show,
                          progress=print_progress)
    if not quiet:
        print_result(result)
    print()
    for line in pipeline.verdicts():
        print(f"{spec.name}: {line}")
    return result, pipeline


def main() -> None:
    parser = base_parser(__doc__.splitlines()[0], HERE / "config.yaml")
    parser.add_argument("--clip", nargs="+", metavar="NAME",
                        help="clip(s) of config.yaml, or 'all'")
    parser.add_argument("--degradation", nargs="+", metavar="NAME",
                        help=f"one or more of {', '.join(DEGRADATIONS)}, or 'all' (every "
                             "degradation at its default levels)")
    parser.add_argument("--levels", nargs="+", metavar="LEVEL",
                        help="levels of a single degradation, mild to severe (1/64 allowed)")
    parser.add_argument("--seeds", nargs="+", type=int, metavar="SEED",
                        help="seeds of the random degradations (noise, lowlight)")
    parser.add_argument("--all", action="store_true",
                        help="every clip x every degradation at its default levels (the "
                             "benchmark; ignores the levels of config.yaml)")
    args = parser.parse_args()

    overrides = overrides_from_args(args)
    if (args.all or args.degradation == ["all"]) and not args.levels:
        overrides["levels"] = {}  # the benchmark: every degradation's full default range
    if args.seeds:
        overrides["seeds"] = args.seeds
    base = load_config(args.config, StressTestConfig, overrides)
    clips = ["all"] if args.all else (args.clip or [base.clip])
    if clips == ["all"]:
        clips = list(base.clips)
    names = ["all"] if args.all else (args.degradation or [base.degradation])
    if names == ["all"]:
        names = list(DEGRADATIONS)
    unknown = [name for name in names if name not in DEGRADATIONS]
    if unknown:
        parser.error(f"unknown degradation(s) {unknown}; choose from {list(DEGRADATIONS)}")
    unknown = [name for name in clips if name is not None and name not in base.clips]
    if unknown:
        parser.error(f"unknown clip(s) {unknown}; choose from {list(base.clips)} or 'all'")
    if args.levels:
        if len(names) != 1:
            parser.error("--levels needs exactly one --degradation")
        try:
            overrides[f"levels.{names[0]}"] = [parse_level(text) for text in args.levels]
        except (ValueError, ZeroDivisionError):
            parser.error(f"--levels: numbers or fractions such as 1/64, got {args.levels}")

    if len(clips) == 1 and len(names) == 1:
        config = load_config(args.config, StressTestConfig,
                             {**overrides, "clip": clips[0], "degradation": names[0]})
        run_one(config)
        return

    from benchmark import write_benchmark

    summaries = []
    for clip in clips:
        for name in names:
            config = load_config(args.config, StressTestConfig,
                                 {**overrides, "clip": clip, "degradation": name})
            result, _ = run_one(config, quiet=True)
            print(f"{result.frames} frames in {result.seconds:.1f}s ({result.fps:.1f} fps)\n")
            summaries.append(result.summary)
    files, rows = write_benchmark(summaries, base.output_dir)
    print(format_table([{key: row[key] for key in ("clip", "degradation", "clean", "by_eye",
                                                    "breaking_level", "last_good")}
                        for row in rows]))
    print()
    for label, path in files.items():
        print(f"{label:<8} {path}")


if __name__ == "__main__":
    main()
