"""Map a crowd from one elevated camera: positions in metres, density, distances and speeds.

    python projects/crowd-map/run.py                       # sample video, default config
    python projects/crowd-map/run.py --source my.mp4 --calibration 0.2 0.6 0.8 0.6 0.9 0.9 0.1 0.9 \
        --size 4 6 --no-motion
"""

from __future__ import annotations

from pathlib import Path

from pipeline import CrowdMapConfig, CrowdMapPipeline

from core.cli import base_parser, overrides_from_args, print_progress, print_result
from core.config import load_config
from core.runner import run_pipeline

HERE = Path(__file__).resolve().parent


def main() -> None:
    parser = base_parser(__doc__.splitlines()[0], HERE / "config.yaml")
    parser.add_argument("--calibration", nargs=8, type=float, metavar="XY",
                        help="the 4 corners of a ground rectangle on the first frame, as x1 y1 "
                             "... x4 y4 in fractions of the frame, in order around it")
    parser.add_argument("--size", nargs=2, type=float, metavar=("WIDTH_M", "LENGTH_M"),
                        help="real size of the rectangle: corners 1-2 and corners 2-3, metres")
    parser.add_argument("--distance", type=float, metavar="M",
                        help="who counts as close: feet nearer than this (proximity_m)")
    parser.add_argument("--imgsz", type=int, help="inference size (model.imgsz)")
    parser.add_argument("--no-speed", action="store_true",
                        help="no walking speeds or flows (for time-lapse or slow-motion video)")
    parser.add_argument("--no-motion", action="store_true",
                        help="the camera is fixed: do not register frames to the first one")
    args = parser.parse_args()

    overrides = overrides_from_args(args)
    if args.calibration:
        values = args.calibration
        overrides["calibration.points"] = [values[i:i + 2] for i in range(0, 8, 2)]
    if args.size:
        overrides["calibration.width_m"], overrides["calibration.length_m"] = args.size
    if args.distance is not None:
        overrides["proximity_m"] = args.distance
    if args.imgsz is not None:
        overrides["model.imgsz"] = args.imgsz
    if args.no_speed:
        overrides["speed.enabled"] = False
    if args.no_motion:
        overrides["motion.compensate"] = False
    config = load_config(args.config, CrowdMapConfig, overrides)

    print(f"source  {config.source}")
    calibration = config.calibration
    print(f"calib.  {calibration.width_m:g} m x {calibration.length_m:g} m rectangle")
    pipeline = CrowdMapPipeline(config)
    print(f"model   {config.model.weights} at {config.model.imgsz} px on "
          f"{pipeline.segmenter.device}")
    result = run_pipeline(pipeline, config.source, config.output_dir,
                          max_frames=config.max_frames, show=config.show,
                          progress=print_progress)
    print_result(result)


if __name__ == "__main__":
    main()
