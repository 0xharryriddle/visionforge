"""Count vehicles crossing a line in a video.

    python projects/vehicle-counting/run.py                       # sample video, default config
    python projects/vehicle-counting/run.py --source my.mp4 --line 0.1 0.5 0.9 0.5 --conf 0.4
"""

from __future__ import annotations

from pathlib import Path

from pipeline import VehicleCountingConfig, VehicleCountingPipeline

from core.cli import base_parser, overrides_from_args, print_progress, print_result
from core.config import load_config
from core.runner import run_pipeline

HERE = Path(__file__).resolve().parent


def main() -> None:
    parser = base_parser(__doc__.splitlines()[0], HERE / "config.yaml")
    parser.add_argument("--line", nargs=4, type=float, metavar=("X1", "Y1", "X2", "Y2"),
                        help="counting line from (X1, Y1) to (X2, Y2), as fractions of the "
                             "frame (or pixels with --set line.units=pixel)")
    args = parser.parse_args()

    overrides = overrides_from_args(args)
    if args.line:
        overrides["line.start"] = args.line[:2]
        overrides["line.end"] = args.line[2:]
    config = load_config(args.config, VehicleCountingConfig, overrides)

    print(f"source  {config.source}")
    pipeline = VehicleCountingPipeline(config)
    print(f"model   {config.model.weights} on {pipeline.segmenter.device}")
    result = run_pipeline(pipeline, config.source, config.output_dir, max_frames=config.max_frames,
                          show=config.show, progress=print_progress)
    print_result(result)


if __name__ == "__main__":
    main()
