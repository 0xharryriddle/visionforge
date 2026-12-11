"""Count objects seen from above (oriented boxes) and measure their size and heading.

    python projects/aerial-counting/run.py                     # sample video, default config
    python projects/aerial-counting/run.py --source my.mp4 --classes ship --camera moving
    python projects/aerial-counting/run.py --metres-per-pixel 0.05 --line 0.3 0.2 0.3 0.95
"""

from __future__ import annotations

from pathlib import Path

from pipeline import AerialCountingConfig, AerialCountingPipeline

from core.cli import base_parser, overrides_from_args, print_progress, print_result
from core.config import load_config
from core.runner import run_pipeline

HERE = Path(__file__).resolve().parent


def main() -> None:
    parser = base_parser(__doc__.splitlines()[0], HERE / "config.yaml")
    parser.add_argument("--classes",
                        help='comma-separated DOTA classes, e.g. "ship" or '
                             '"small vehicle, large vehicle"')
    parser.add_argument("--camera", choices=["fixed", "moving"],
                        help="fixed: count unique tracked objects; moving: median in view")
    parser.add_argument("--metres-per-pixel", type=float,
                        help="ground sample distance, to report sizes in metres")
    parser.add_argument("--imgsz", type=int, help="inference size (default 1024)")
    parser.add_argument("--line", nargs=4, type=float, metavar=("X1", "Y1", "X2", "Y2"),
                        help="optional counting line from (X1, Y1) to (X2, Y2), as fractions "
                             "of the frame")
    args = parser.parse_args()

    overrides = overrides_from_args(args)
    if args.classes:
        overrides["model.classes"] = [name.strip() for name in args.classes.split(",")
                                      if name.strip()]
    overrides["counting.camera"] = args.camera
    overrides["survey.metres_per_pixel"] = args.metres_per_pixel
    overrides["model.imgsz"] = args.imgsz
    if args.line:
        overrides["line.start"] = args.line[:2]
        overrides["line.end"] = args.line[2:]
    config = load_config(args.config, AerialCountingConfig, overrides)

    print(f"source  {config.source}")
    pipeline = AerialCountingPipeline(config)
    print(f"model   {config.model.weights} at {config.model.imgsz} px on "
          f"{pipeline.segmenter.device}, classes {list(pipeline.class_names.values())}")
    result = run_pipeline(pipeline, config.source, config.output_dir, max_frames=config.max_frames,
                          show=config.show, progress=print_progress)
    print_result(result)


if __name__ == "__main__":
    main()
