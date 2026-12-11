"""Track which parking slots are free or occupied in a fixed-camera video.

    python projects/parking-occupancy/run.py                        # sample video, default config
    python projects/parking-occupancy/run.py --source my.mp4 --slots my_slots.yaml --device cpu
"""

from __future__ import annotations

from pathlib import Path

from pipeline import ParkingOccupancyConfig, ParkingOccupancyPipeline, load_slots_file

from core.cli import base_parser, overrides_from_args, print_progress, print_result
from core.config import load_config
from core.runner import run_pipeline

HERE = Path(__file__).resolve().parent


def main() -> None:
    parser = base_parser(__doc__.splitlines()[0], HERE / "config.yaml")
    parser.add_argument("--slots", type=Path, metavar="FILE",
                        help="YAML/JSON file with the slot polygons, replacing the config's "
                             "(a list of {name, points}, or a mapping with a 'slots' list)")
    args = parser.parse_args()

    overrides = overrides_from_args(args)
    if args.slots:
        overrides["slots"] = [slot.model_dump() for slot in load_slots_file(args.slots)]
    config = load_config(args.config, ParkingOccupancyConfig, overrides)

    print(f"source  {config.source}")
    print(f"slots   {len(config.slots)}")
    pipeline = ParkingOccupancyPipeline(config)
    print(f"model   {config.model.weights} on {pipeline.segmenter.device}")
    result = run_pipeline(pipeline, config.source, config.output_dir, max_frames=config.max_frames,
                          show=config.show, progress=print_progress)
    print_result(result)
    final = result.summary["final"]
    print(f"final   {final['free']} free / {final['occupied']} occupied "
          f"of {result.summary['slots_total']} slots, "
          f"{len(result.summary['events'])} state change(s)")


if __name__ == "__main__":
    main()
