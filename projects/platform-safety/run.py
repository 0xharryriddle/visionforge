"""Watch a railway platform: who is beyond the platform-edge line, for how long, and what the train
is doing meanwhile.

    python projects/platform-safety/run.py                     # sample video, default config
    python projects/platform-safety/run.py --source my.mp4 --geometry my_platform.yaml --fixed
"""

from __future__ import annotations

from pathlib import Path

from pipeline import PlatformSafetyConfig, PlatformSafetyPipeline, parse_geometry

from core.cli import base_parser, overrides_from_args, print_progress, print_result
from core.config import load_config
from core.runner import run_pipeline

HERE = Path(__file__).resolve().parent


def main() -> None:
    parser = base_parser(__doc__.splitlines()[0], HERE / "config.yaml")
    parser.add_argument("--geometry", type=Path, metavar="FILE",
                        help="YAML/JSON file with the platform geometry (edge, safety_line, "
                             "track, platform ...), replacing the config's; a mapping with a "
                             "'geometry' key also works")
    parser.add_argument("--fixed", action="store_true",
                        help="the camera does not move: skip camera-motion compensation")
    parser.add_argument("--enter", type=float, metavar="SECONDS",
                        help="time beyond the line before an event starts (people.enter_seconds)")
    parser.add_argument("--leave", type=float, metavar="SECONDS",
                        help="time behind the line before it ends (people.leave_seconds)")
    args = parser.parse_args()

    overrides = overrides_from_args(args)
    overrides["people.enter_seconds"] = args.enter
    overrides["people.leave_seconds"] = args.leave
    if args.fixed:
        overrides["camera.follow"] = False
    if args.geometry:
        geometry = parse_geometry(args.geometry.read_text(encoding="utf-8"))
        # The file replaces the config's geometry first; --set geometry.<key> applies on top.
        overrides = {"geometry": geometry.model_dump(), **overrides}
    config = load_config(args.config, PlatformSafetyConfig, overrides)

    print(f"source  {config.source}")
    pipeline = PlatformSafetyPipeline(config)
    print(f"model   {config.model.weights} on {pipeline.segmenter.device}")
    result = run_pipeline(pipeline, config.source, config.output_dir, max_frames=config.max_frames,
                          show=config.show, progress=print_progress)
    print_result(result)
    summary = result.summary
    print(f"events  {summary['events_total']} ({summary['violations']} violation(s), "
          f"{summary['boarding']} boarding/alighting while the train stood)")
    print("train   " + " -> ".join(f"{t['to']}@{t['time_s']:.1f}s"
                                   for t in summary["train_transitions"]))


if __name__ == "__main__":
    main()
