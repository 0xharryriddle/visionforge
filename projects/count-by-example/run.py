"""Count anything by example: box one object on a reference frame, count everything like it.

    python projects/count-by-example/run.py                    # sample video, default examples
    python projects/count-by-example/run.py --source my.mp4 --example 0.31,0.82,0.34,0.88
    python projects/count-by-example/run.py --example 0.1,0.2,0.15,0.3 --example 0.5,0.5,0.6,0.6 \\
        --reference-frame 120 --line 0.3 0.7 0.3 0.95 --label bar
"""

from __future__ import annotations

import sys
from pathlib import Path

from logic import parse_box
from pipeline import CountByExampleConfig, CountByExamplePipeline

from core.cli import base_parser, overrides_from_args, print_progress, print_result
from core.config import NULL, load_config
from core.runner import run_pipeline
from core.video import LiveSource, video_info

HERE = Path(__file__).resolve().parent


def main() -> None:
    parser = base_parser(__doc__.splitlines()[0], HERE / "config.yaml")
    parser.add_argument("--example", action="append", type=parse_box, metavar="X1,Y1,X2,Y2",
                        help="an example box as fractions of the reference image (repeat the "
                             "flag for several examples; replaces the config's boxes)")
    parser.add_argument("--reference-frame", type=int, metavar="N",
                        help="frame of the video the example boxes were drawn on (default 0)")
    parser.add_argument("--reference-image", type=Path, metavar="PATH",
                        help="an image file the example boxes were drawn on, instead of a frame")
    parser.add_argument("--label", help="name shown for the objects (a label, not a prompt)")
    line = parser.add_mutually_exclusive_group()
    line.add_argument("--line", nargs=4, type=float, metavar=("X1", "Y1", "X2", "Y2"),
                      help="counting line from (X1, Y1) to (X2, Y2), as fractions of the frame")
    line.add_argument("--no-line", action="store_true",
                      help="count distinct tracked objects only, without a line")
    parser.add_argument("--imgsz", type=int, help="inference size (default from config.yaml)")
    args = parser.parse_args()

    overrides = overrides_from_args(args)
    if args.example:
        overrides["examples.boxes"] = [list(box) for box in args.example]
        overrides["examples.units"] = "relative"
    overrides["examples.reference_frame"] = args.reference_frame
    if args.reference_image:
        overrides["examples.reference_image"] = str(args.reference_image.resolve())
    overrides["examples.label"] = args.label
    overrides["model.imgsz"] = args.imgsz
    if args.line:
        overrides["line.start"] = args.line[:2]
        overrides["line.end"] = args.line[2:]
    if args.no_line:
        overrides["line"] = NULL
    config = load_config(args.config, CountByExampleConfig, overrides)

    print(f"source  {config.source}")
    warn_reference_past_end(config)
    pipeline = CountByExamplePipeline(config)
    examples = config.examples
    reference = (examples.reference_image if examples.reference_image is not None
                 else f"frame {examples.reference_frame}")
    print(f"model   {config.model.weights} at {config.model.imgsz} px on "
          f"{pipeline.segmenter.device}, visual prompt: {len(examples.boxes)} example box(es) "
          f"on {reference}")
    result = run_pipeline(pipeline, config.source, config.output_dir, max_frames=config.max_frames,
                          show=config.show, progress=print_progress)
    print_result(result)


def warn_reference_past_end(config: CountByExampleConfig) -> None:
    """The reference frame is read clamped to the last frame of the video: say so, since the
    example boxes were then probably drawn on another frame than the one used."""
    examples = config.examples
    if (examples.reference_image is not None or examples.reference_frame == 0
            or isinstance(config.source, LiveSource)):
        return
    total = video_info(config.source).total_frames
    if total and examples.reference_frame >= total:
        print(f"warning: reference frame {examples.reference_frame} is past the end of the "
              f"video ({total} frames); its last frame is used instead", file=sys.stderr)


if __name__ == "__main__":
    main()
