"""Measure how many people visit each zone of a scene and how long they stay.

    python projects/zone-dwell-time/run.py                     # sample video, default config
    python projects/zone-dwell-time/run.py --source my.mp4 --zones my_zones.yaml --min-dwell 2
"""

from __future__ import annotations

from pathlib import Path

from pipeline import ZoneDwellConfig, ZoneDwellPipeline, parse_zones

from core.cli import base_parser, overrides_from_args, print_progress, print_result
from core.config import load_config
from core.runner import run_pipeline

HERE = Path(__file__).resolve().parent


def main() -> None:
    parser = base_parser(__doc__.splitlines()[0], HERE / "config.yaml")
    parser.add_argument("--zones", type=Path, metavar="FILE",
                        help="YAML or JSON file with the zones (a list of {name, points}, or a "
                             "mapping with a 'zones' key); replaces the zones of the config")
    parser.add_argument("--grace", type=float, metavar="SECONDS",
                        help="gap that does not split a visit (dwell.grace_seconds)")
    parser.add_argument("--min-dwell", type=float, metavar="SECONDS",
                        help="shortest stay counted as a visit (dwell.min_dwell_seconds)")
    parser.add_argument("--anchor", help="box point tested against the zones (dwell.anchor), "
                                         "e.g. bottom_center or center")
    args = parser.parse_args()

    overrides = overrides_from_args(args)
    overrides["dwell.grace_seconds"] = args.grace
    overrides["dwell.min_dwell_seconds"] = args.min_dwell
    overrides["dwell.anchor"] = args.anchor
    if args.zones:
        zones = parse_zones(args.zones.read_text(encoding="utf-8"))
        overrides["zones"] = [zone.model_dump() for zone in zones]
    config = load_config(args.config, ZoneDwellConfig, overrides)

    print(f"source  {config.source}")
    print(f"zones   {', '.join(zone.name for zone in config.zones)}")
    pipeline = ZoneDwellPipeline(config)
    print(f"model   {config.model.weights} on {pipeline.segmenter.device}")
    result = run_pipeline(pipeline, config.source, config.output_dir, max_frames=config.max_frames,
                          show=config.show, progress=print_progress)
    print_result(result)


if __name__ == "__main__":
    main()
