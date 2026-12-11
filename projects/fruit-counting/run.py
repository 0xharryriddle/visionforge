"""Count fruit in a video with an open-vocabulary segmentation model.

    python projects/fruit-counting/run.py                     # sample video, default config
    python projects/fruit-counting/run.py --source my.mp4 --prompts "orange, lemon" --no-line
"""

from __future__ import annotations

from pathlib import Path

from pipeline import FruitCountingConfig, FruitCountingPipeline

from core.cli import base_parser, overrides_from_args, print_progress, print_result
from core.config import load_config
from core.models.yoloe_seg import parse_prompts
from core.runner import run_pipeline

HERE = Path(__file__).resolve().parent


def main() -> None:
    parser = base_parser(__doc__.splitlines()[0], HERE / "config.yaml")
    parser.add_argument("--prompts", "--classes", dest="prompts",
                        help='comma-separated fruit names, e.g. "apple" or "orange, lemon"')
    line = parser.add_mutually_exclusive_group()
    line.add_argument("--line", nargs=4, type=float, metavar=("X1", "Y1", "X2", "Y2"),
                      help="counting line from (X1, Y1) to (X2, Y2), as fractions of the frame")
    line.add_argument("--no-line", action="store_true",
                      help="no counting line: report distinct tracks and the per-frame count")
    args = parser.parse_args()

    overrides = overrides_from_args(args)
    if args.prompts:
        overrides["model.classes"] = parse_prompts(args.prompts)
    if args.line:
        overrides["line.start"] = args.line[:2]
        overrides["line.end"] = args.line[2:]
    config = load_config(args.config, FruitCountingConfig, overrides)
    if args.no_line:
        config = config.model_copy(update={"line": None})

    print(f"source  {config.source}")
    pipeline = FruitCountingPipeline(config)
    print(f"model   {config.model.weights} on {pipeline.segmenter.device}, "
          f"prompts {list(pipeline.class_names.values())}")
    result = run_pipeline(pipeline, config.source, config.output_dir, max_frames=config.max_frames,
                          show=config.show, progress=print_progress)
    print_result(result)


if __name__ == "__main__":
    main()
