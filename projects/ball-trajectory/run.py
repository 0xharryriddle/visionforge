"""Follow the ball of a volleyball rally and split its path into flights between contacts.

    python projects/ball-trajectory/run.py                  # sample video, default config
    python projects/ball-trajectory/run.py --source rally.mp4 --time-scale 1 --imgsz 960
"""

from __future__ import annotations

from pathlib import Path

from pipeline import BallTrajectoryConfig, BallTrajectoryPipeline

from core.cli import base_parser, overrides_from_args, print_progress, print_result
from core.config import NULL, load_config
from core.runner import run_pipeline

HERE = Path(__file__).resolve().parent


def main() -> None:
    parser = base_parser(__doc__.splitlines()[0], HERE / "config.yaml")
    parser.add_argument("--imgsz", type=int, help="inference size (default 1280)")
    parser.add_argument("--time-scale", type=float,
                        help="real seconds per video second (0.25 = 4x slow motion, 1 = real "
                             "time); 0 = unknown: no real-time estimates")
    args = parser.parse_args()

    overrides = overrides_from_args(args)
    overrides["model.imgsz"] = args.imgsz
    if args.time_scale is not None:
        overrides["time_scale"] = NULL if args.time_scale == 0 else args.time_scale
        overrides["time_scale_note"] = "given on the command line"
    config = load_config(args.config, BallTrajectoryConfig, overrides)

    print(f"source  {config.source}")
    pipeline = BallTrajectoryPipeline(config)
    print(f"model   {config.model.weights} at {config.model.imgsz} on {pipeline.segmenter.device}")
    result = run_pipeline(pipeline, config.source, config.output_dir,
                          max_frames=config.max_frames, show=config.show, progress=print_progress)
    print_result(result)  # flights table; the ball CSV and the paths PNG come from finish()
    scale = config.time_scale
    print("times are video seconds" + (f"; est_* assume time_scale {scale} (an estimate, "
                                       "see README)" if scale else ""))


if __name__ == "__main__":
    main()
