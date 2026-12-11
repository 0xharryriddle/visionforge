"""Estimate the speed of every vehicle in a traffic video from a fixed camera.

    python projects/speed-estimation/run.py                       # sample video, default config
    python projects/speed-estimation/run.py --source my.mp4 --limit 100 \
        --calibration 0.40 0.90 0.55 0.90 0.60 0.70 0.52 0.70 --size 3.5 54
"""

from __future__ import annotations

from pathlib import Path

from pipeline import SpeedEstimationConfig, SpeedEstimationPipeline

from core.cli import base_parser, overrides_from_args, print_progress, print_result
from core.config import NULL, load_config
from core.runner import run_pipeline

HERE = Path(__file__).resolve().parent


def main() -> None:
    parser = base_parser(__doc__.splitlines()[0], HERE / "config.yaml")
    parser.add_argument("--calibration", nargs=8, type=float, metavar="XY",
                        help="the 4 corners of a road rectangle as x1 y1 ... x4 y4, fractions of "
                             "the frame: near end (2 corners), then far end (2 corners)")
    parser.add_argument("--size", nargs=2, type=float, metavar=("WIDTH_M", "LENGTH_M"),
                        help="real size of the calibration rectangle: width (corners 1-2) and "
                             "length (corners 2-3), in metres")
    parser.add_argument("--limit", type=float, metavar="KMH",
                        help="flag vehicles whose mean speed is above this threshold "
                             "(speed.limit_kmh); 0 turns it off")
    args = parser.parse_args()

    overrides = overrides_from_args(args)
    if args.calibration:
        values = args.calibration
        overrides["calibration.points"] = [values[i:i + 2] for i in range(0, 8, 2)]
    if args.size:
        overrides["calibration.width_m"], overrides["calibration.length_m"] = args.size
    if args.limit is not None:
        overrides["speed.limit_kmh"] = NULL if args.limit <= 0 else args.limit
    config = load_config(args.config, SpeedEstimationConfig, overrides)

    print(f"source  {config.source}")
    calibration = config.calibration
    print(f"calib.  {calibration.width_m:g} m x {calibration.length_m:g} m rectangle")
    pipeline = SpeedEstimationPipeline(config)
    print(f"model   {config.model.weights} on {pipeline.segmenter.device}")
    result = run_pipeline(pipeline, config.source, config.output_dir,
                          max_frames=config.max_frames, show=config.show,
                          progress=print_progress)
    print_result(result)


if __name__ == "__main__":
    main()
