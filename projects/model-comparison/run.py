"""Compare model sizes on the same clip, with the same tracker and counting rule.

    python projects/model-comparison/run.py                        # default clip, nano vs small
    python projects/model-comparison/run.py --models n s m         # add the medium model
    python projects/model-comparison/run.py --clip footfall-heatmap --models n m
    python projects/model-comparison/run.py --clip all --models n s m   # every clip + chart
"""

from __future__ import annotations

from pathlib import Path

from pipeline import ModelComparisonConfig, ModelComparisonPipeline

from core.cli import base_parser, format_table, overrides_from_args, print_progress, print_result
from core.config import load_config
from core.runner import run_pipeline

HERE = Path(__file__).resolve().parent


def run_clip(config: ModelComparisonConfig, *, quiet: bool = False):
    stem = config.clip or config.source.stem
    print(f"clip    {stem}   source {config.source}")
    pipeline = ModelComparisonPipeline(config)
    print(f"models  {', '.join(config.checkpoints)} on {pipeline.device}, "
          f"imgsz {config.model.imgsz}, confidence {config.model.confidence}")
    if config.truth_note:
        print(f"note    {config.truth_note}")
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
                             "writes the model x clip table and chart")
    parser.add_argument("--models", nargs="+", metavar="SIZE",
                        help="sizes to compare, left to right, the first being the reference: "
                             "letters of the clip's model family (n s m l x) or checkpoint "
                             "files (default: n s)")
    args = parser.parse_args()

    overrides = overrides_from_args(args)
    if args.models:
        overrides["models"] = args.models

    base = load_config(args.config, ModelComparisonConfig, overrides)
    names = args.clip or [base.clip]
    if names == ["all"]:
        names = list(base.clips)
    unknown = [name for name in names if name not in base.clips]
    if unknown:
        parser.error(f"unknown clip(s) {unknown}; choose from {list(base.clips)} or 'all'")

    if len(names) == 1:
        run_clip(load_config(args.config, ModelComparisonConfig, {**overrides, "clip": names[0]}))
        return

    from benchmark import write_benchmark

    results = {}
    for name in names:
        config = load_config(args.config, ModelComparisonConfig, {**overrides, "clip": name})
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
