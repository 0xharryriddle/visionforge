"""Turn camera-trap footage into a log of animal visits.

    python projects/wildlife-monitor/run.py                    # sample reel, default config
    python projects/wildlife-monitor/run.py --source card.mp4 --species "deer, fox, animal" \
        --gap 60 --no-cuts
"""

from __future__ import annotations

from pathlib import Path

from pipeline import WildlifeMonitorConfig, WildlifeMonitorPipeline

from core.cli import base_parser, overrides_from_args, print_progress, print_result
from core.config import load_config
from core.models.yoloe_seg import parse_prompts
from core.runner import run_pipeline

HERE = Path(__file__).resolve().parent


def main() -> None:
    parser = base_parser(__doc__.splitlines()[0], HERE / "config.yaml")
    parser.add_argument("--species", "--classes", dest="species",
                        help='comma-separated names to look for, e.g. "deer, fox, animal"')
    parser.add_argument("--gap", type=float, metavar="SECONDS",
                        help="a visit goes on while an animal reappears within this long")
    parser.add_argument("--min-visit", type=float, metavar="SECONDS",
                        help="shorter visits are false triggers")
    parser.add_argument("--no-cuts", action="store_true",
                        help="one continuous recording: do not look for cuts between clips")
    parser.add_argument("--no-ignore", action="store_true",
                        help="do not blank the status-bar region of the config")
    args = parser.parse_args()

    overrides = overrides_from_args(args)
    if args.species:
        overrides["model.classes"] = parse_prompts(args.species)
    overrides["visits.gap_seconds"] = args.gap
    overrides["visits.min_seconds"] = args.min_visit
    config = load_config(args.config, WildlifeMonitorConfig, overrides)
    if args.no_cuts:
        config.visits.cut_threshold = None
    if args.no_ignore:
        config.ignore = []

    print(f"source  {config.source}")
    pipeline = WildlifeMonitorPipeline(config)
    print(f"model   {config.model.weights} on {pipeline.segmenter.device}, "
          f"names {list(pipeline.class_names.values())}")
    result = run_pipeline(pipeline, config.source, config.output_dir, max_frames=config.max_frames,
                          show=config.show, progress=print_progress)
    print_result(result)
    footage = result.summary["footage"]
    print(f"\n{footage['visits']} visits in {footage['seconds']:.1f} s of footage "
          f"({len(footage['clips'])} clips); {footage['empty_pct']:.1f} % without an animal; "
          f"{footage['false_triggers']} false trigger(s) rejected")


if __name__ == "__main__":
    main()
