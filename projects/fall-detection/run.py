"""Detect falls from body pose: who fell, how long they stayed down, whether they got up.

    python projects/fall-detection/run.py                        # sample video, default config
    python projects/fall-detection/run.py --source my.mp4 --alert 10 --fall-max 0.8
"""

from __future__ import annotations

from pathlib import Path

from pipeline import FallDetectionConfig, FallDetectionPipeline

from core.cli import base_parser, overrides_from_args, print_progress, print_result
from core.config import load_config
from core.runner import run_pipeline

HERE = Path(__file__).resolve().parent


def main() -> None:
    parser = base_parser(__doc__.splitlines()[0], HERE / "config.yaml")
    parser.add_argument("--alert", type=float, metavar="SECONDS",
                        help="raise the alarm when someone lies on the ground longer than this "
                             "(detection.alert_seconds)")
    parser.add_argument("--fall-max", type=float, metavar="SECONDS",
                        help="longest upright-to-ground descent that counts as a fall "
                             "(detection.fall_max_seconds)")
    parser.add_argument("--use-height", action="store_true",
                        help="let the box height against the standing height vote too "
                             "(only for a fixed camera that does not zoom)")
    args = parser.parse_args()

    overrides = overrides_from_args(args)
    if args.alert is not None:
        overrides["detection.alert_seconds"] = args.alert
    if args.fall_max is not None:
        overrides["detection.fall_max_seconds"] = args.fall_max
    if args.use_height:
        overrides["detection.use_height"] = True
    config = load_config(args.config, FallDetectionConfig, overrides)

    detection = config.detection
    print(f"source    {config.source}")
    print(f"rules     fall = upright to the ground within {detection.fall_max_seconds:g} s; "
          f"alarm = lying longer than {detection.alert_seconds:g} s")
    pipeline = FallDetectionPipeline(config)
    print(f"model     {config.model.weights} on {pipeline.segmenter.device}")
    result = run_pipeline(pipeline, config.source, config.output_dir,
                          max_frames=config.max_frames, show=config.show,
                          progress=print_progress)
    summary = result.summary
    print(f"events    falls {summary['falls']}, got down {summary['got_down']}, "
          f"found down {summary['found_down']}, alarms {summary['alerts']}, "
          f"track links {summary['track_links']}")
    print_result(result)


if __name__ == "__main__":
    main()
