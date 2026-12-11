"""Count turning movements at a junction: which arm each vehicle came in by and left by.

    python projects/turning-counts/run.py                       # sample video, default config
    python projects/turning-counts/run.py --source my.mp4 \
        --gate north 0.40 0.00 0.60 0.00 0.60 0.10 0.40 0.10 \
        --gate east 0.90 0.40 1.00 0.40 1.00 0.60 0.90 0.60 \
        --gate south 0.40 0.90 0.60 0.90 0.60 1.00 0.40 1.00
"""

from __future__ import annotations

import argparse
from pathlib import Path

from logic import INCOMPLETE_REASONS
from pipeline import TurningCountsConfig, TurningCountsPipeline

from core.cli import base_parser, overrides_from_args, print_progress, print_result
from core.config import load_config
from core.runner import run_pipeline

HERE = Path(__file__).resolve().parent


def parse_gate(values: list[str]) -> dict:
    """``NAME X1 Y1 X2 Y2 X3 Y3 ...`` -> a gate (relative coordinates)."""
    name, *numbers = values
    if len(numbers) < 6 or len(numbers) % 2:
        raise argparse.ArgumentTypeError(
            f"--gate {name}: give at least 3 points as x y pairs, got {len(numbers)} numbers")
    try:
        coordinates = [float(n) for n in numbers]
    except ValueError:
        raise argparse.ArgumentTypeError(f"--gate {name}: coordinates must be numbers") from None
    return {"name": name, "points": [coordinates[i:i + 2] for i in range(0, len(coordinates), 2)]}


def main() -> None:
    parser = base_parser(__doc__.splitlines()[0], HERE / "config.yaml")
    parser.add_argument("--gate", action="append", nargs="+", metavar="NAME_THEN_XY",
                        help="a gate: its name, then at least 3 points as x y fractions of the "
                             "frame; repeat once per arm (replaces the gates of the config)")
    args = parser.parse_args()

    overrides = overrides_from_args(args)
    if args.gate:
        try:
            overrides["gates"] = [parse_gate(values) for values in args.gate]
        except argparse.ArgumentTypeError as error:
            parser.error(str(error))
    config = load_config(args.config, TurningCountsConfig, overrides)

    print(f"source  {config.source}")
    print(f"gates   {', '.join(gate.name for gate in config.gates)}")
    pipeline = TurningCountsPipeline(config)
    print(f"model   {config.model.weights} on {pipeline.segmenter.device}")
    result = run_pipeline(pipeline, config.source, config.output_dir,
                          max_frames=config.max_frames, show=config.show,
                          progress=print_progress)
    print_result(result)
    incomplete = result.summary["incomplete"]
    reasons = ", ".join(f"{incomplete[reason]} {reason}" for reason in INCOMPLETE_REASONS)
    print(f"\n{result.summary['completed_movements']} completed movements, "
          f"{incomplete['total']} incomplete tracks ({reasons})")


if __name__ == "__main__":
    main()
