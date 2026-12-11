"""Measure flow, density, speed and headways per carriageway and lane, and name the traffic state.

    python projects/traffic-state/run.py                        # sample video, default config
    python projects/traffic-state/run.py --line 15 --stretch 0 36 --bin 10
"""

from __future__ import annotations

from pathlib import Path

from pipeline import TrafficStateConfig, TrafficStatePipeline

from core.cli import base_parser, overrides_from_args, print_progress, print_result
from core.config import load_config
from core.runner import run_pipeline

HERE = Path(__file__).resolve().parent


def main() -> None:
    parser = base_parser(__doc__.splitlines()[0], HERE / "config.yaml")
    parser.add_argument("--line", type=float, metavar="Y_M",
                        help="road position of the measuring line, metres (measure.line_y_m)")
    parser.add_argument("--stretch", nargs=2, type=float, metavar=("FROM_M", "TO_M"),
                        help="road positions of the stretch for density and speed "
                             "(measure.stretch_m)")
    parser.add_argument("--bin", type=float, metavar="SECONDS",
                        help="length of the flow time bins (measure.bin_seconds)")
    parser.add_argument("--tailgating", type=float, metavar="SECONDS",
                        help="headways below this are counted as short (measure.tailgating_s)")
    args = parser.parse_args()

    overrides = overrides_from_args(args)
    overrides["measure.line_y_m"] = args.line
    overrides["measure.stretch_m"] = args.stretch
    overrides["measure.bin_seconds"] = args.bin
    overrides["measure.tailgating_s"] = args.tailgating
    config = load_config(args.config, TrafficStateConfig, overrides)

    print(f"source  {config.source}")
    measure = config.measure
    print(f"line    y = {measure.line_y_m:g} m; stretch {measure.stretch_m[0]:g}-"
          f"{measure.stretch_m[1]:g} m ({measure.stretch_m[1] - measure.stretch_m[0]:g} m long)")
    pipeline = TrafficStatePipeline(config)
    print(f"model   {config.model.weights} on {pipeline.segmenter.device}")
    result = run_pipeline(pipeline, config.source, config.output_dir,
                          max_frames=config.max_frames, show=config.show,
                          progress=print_progress)
    print_result(result)
    print(f"\nRates are extrapolated from {result.frames / result.info.fps:.0f} s of video; "
          "'vehicles' is the count behind each one.")


if __name__ == "__main__":
    main()
