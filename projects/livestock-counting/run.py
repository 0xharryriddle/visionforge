"""Count farm animals in a video: live count, peak, unique ids, optional line crossings.

    python projects/livestock-counting/run.py                     # sample video, default config
    python projects/livestock-counting/run.py --source herd.mp4 --classes sheep --no-line
    python projects/livestock-counting/run.py --source gate.mp4 --line 0.5 0.1 0.5 0.9
"""

from __future__ import annotations

from pathlib import Path

from pipeline import LivestockCountingConfig, LivestockCountingPipeline

from core.cli import base_parser, overrides_from_args, print_progress, print_result
from core.config import load_config
from core.runner import run_pipeline

HERE = Path(__file__).resolve().parent


def main() -> None:
    parser = base_parser(__doc__.splitlines()[0], HERE / "config.yaml")
    parser.add_argument("--classes", nargs="+", metavar="CLASS",
                        help="COCO classes to count, e.g. cow sheep horse")
    parser.add_argument("--imgsz", type=int, help="inference size in pixels (default 640)")
    line = parser.add_mutually_exclusive_group()
    line.add_argument("--line", nargs=4, type=float, metavar=("X1", "Y1", "X2", "Y2"),
                      help="counting line from (X1, Y1) to (X2, Y2), as fractions of the frame")
    line.add_argument("--no-line", action="store_true",
                      help="no counting line (static herd): live count, peak, unique ids only")
    args = parser.parse_args()

    overrides = overrides_from_args(args)
    overrides["model.classes"] = args.classes
    overrides["model.imgsz"] = args.imgsz
    if args.line:
        overrides["line.start"] = args.line[:2]
        overrides["line.end"] = args.line[2:]
    config = load_config(args.config, LivestockCountingConfig, overrides)
    if args.no_line:
        config = config.model_copy(update={"line": None})

    print(f"source  {config.source}")
    pipeline = LivestockCountingPipeline(config)
    print(f"model   {config.model.weights} @ {config.model.imgsz}px on {pipeline.segmenter.device}")
    result = run_pipeline(pipeline, config.source, config.output_dir, max_frames=config.max_frames,
                          show=config.show, progress=print_progress)
    print_result(result)
    headline = result.summary["headline"]
    if headline["crossed_line"] is not None:
        print(f"crossed the line  {headline['crossed_line']}")
    print(f"peak in view      {headline['peak_simultaneous']}")
    print(f"unique ids        {headline['unique_ids_estimate']} "
          "(estimate - tracker id switches inflate it)")


if __name__ == "__main__":
    main()
