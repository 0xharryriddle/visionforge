"""Count people crossing a line and map where they walk, in a fixed-camera video.

    python projects/footfall-heatmap/run.py                        # sample video, default config
    python projects/footfall-heatmap/run.py --source my.mp4 --line 0.1 0.6 0.9 0.6 --bin 10
"""

from __future__ import annotations

from pathlib import Path

from pipeline import FootfallConfig, FootfallPipeline

from core.cli import base_parser, overrides_from_args, print_progress, print_result
from core.config import load_config
from core.runner import run_pipeline

HERE = Path(__file__).resolve().parent


def main() -> None:
    parser = base_parser(__doc__.splitlines()[0], HERE / "config.yaml")
    parser.add_argument("--line", nargs=4, type=float, metavar=("X1", "Y1", "X2", "Y2"),
                        help="counting line from (X1, Y1) to (X2, Y2), as fractions of the "
                             "frame (or pixels with --set line.units=pixel)")
    parser.add_argument("--bin", dest="bin_seconds", type=float,
                        help="length of a time bin of the in/out series, in seconds")
    args = parser.parse_args()

    overrides = overrides_from_args(args)
    overrides["bin_seconds"] = args.bin_seconds
    if args.line:
        overrides["line.start"] = args.line[:2]
        overrides["line.end"] = args.line[2:]
    config = load_config(args.config, FootfallConfig, overrides)

    print(f"source  {config.source}")
    pipeline = FootfallPipeline(config)
    print(f"model   {config.model.weights} on {pipeline.segmenter.device}")
    result = run_pipeline(pipeline, config.source, config.output_dir, max_frames=config.max_frames,
                          show=config.show, progress=print_progress)
    print_result(result)  # video, JSON, CSV and the heatmap image written by pipeline.finish()


if __name__ == "__main__":
    main()
