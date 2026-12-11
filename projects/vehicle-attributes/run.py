"""Describe every counted vehicle (time, direction, class, colour) and search the log.

    python projects/vehicle-attributes/run.py                          # motorway sample
    python projects/vehicle-attributes/run.py --where "color=white direction=out"
    python projects/vehicle-attributes/run.py --source my.mp4 --line 0.1 0.5 0.9 0.5
    python projects/vehicle-attributes/run.py --config projects/vehicle-attributes/junction.yaml \
        --where "color=red after=10"
"""

from __future__ import annotations

from pathlib import Path

from logic import QueryError
from pipeline import VehicleAttributesConfig, VehicleAttributesPipeline

from core.cli import base_parser, overrides_from_args, print_progress, print_result
from core.config import load_config
from core.runner import run_pipeline

HERE = Path(__file__).resolve().parent


def main() -> None:
    parser = base_parser(__doc__.splitlines()[0], HERE / "config.yaml")
    parser.add_argument("--where", metavar="QUERY",
                        help='search, e.g. "color=red direction=in class=car after=5 before=12"; '
                             'only matching vehicles are marked (keys: color, direction, class, '
                             'after, before; "|" for alternatives)')
    parser.add_argument("--line", nargs=4, type=float, metavar=("X1", "Y1", "X2", "Y2"),
                        help="counting line from (X1, Y1) to (X2, Y2), as fractions of the "
                             "frame (or pixels with --set line.units=pixel); with junction.yaml "
                             "add --set gates=null to count on the line instead")
    parser.add_argument("--reference", choices=["road", "none"],
                        help="normalise colours to the road next to each vehicle, or not "
                             "(colour.reference)")
    args = parser.parse_args()

    overrides = overrides_from_args(args)
    overrides["query"] = args.where
    overrides["colour.reference"] = args.reference
    if args.line:
        overrides["line.start"] = args.line[:2]
        overrides["line.end"] = args.line[2:]
    config = load_config(args.config, VehicleAttributesConfig, overrides)

    print(f"source  {config.source}")
    try:
        pipeline = VehicleAttributesPipeline(config)
    except QueryError as error:
        parser.error(f"--where: {error}")
    print(f"model   {config.model.weights} on {pipeline.segmenter.device}")
    print(f"count   {config.mode}" + (f"; where {pipeline.query.text}" if config.query else ""))
    result = run_pipeline(pipeline, config.source, config.output_dir,
                          max_frames=config.max_frames, show=config.show,
                          progress=print_progress)
    print_result(result)
    vehicles = result.summary["vehicles"]
    shown = [v for v in vehicles if v["matches"]]
    print(f"\n{len(shown)} of {len(vehicles)} counted vehicles"
          + (f" match: {config.query}" if config.query else "") + ":")
    for v in shown:
        print(f"  {v['time_s']:6.2f} s  #{v['id']:<4} {v['direction']:<10} {v['class']:<6} "
              f"{v['colour']:<13} conf {v['colour_confidence']:.2f}  {v['rgb_hex']}")


if __name__ == "__main__":
    main()
