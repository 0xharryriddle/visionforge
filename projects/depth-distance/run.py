"""Distance to every vehicle and person from one ordinary camera, with proximity alerts.

    python projects/depth-distance/run.py                      # sample video, default config
    python projects/depth-distance/run.py --source my.mp4 --scale 6.5 --alert 10 --bands 10 25
    python projects/depth-distance/run.py --source my.mp4 --uncalibrated --bands 3 6 --alert 2 \
        --hysteresis 0.1

The sample's reference points (depth.reference) belong to its camera: on another --source they
are not used, and the run reports metres only with --scale (otherwise raw model units). In raw
units the hysteresis defaults to the same share of the near boundary as in metres (4 %).

Demo of a small monocular depth model - not for safety decisions (see README.md).
"""

from __future__ import annotations

from pathlib import Path

from pipeline import (
    DepthDistanceConfig,
    DepthDistancePipeline,
    raw_unit_hysteresis,
    without_foreign_reference,
)

from core.cli import base_parser, overrides_from_args, print_progress, print_result
from core.config import NULL, load_config
from core.runner import run_pipeline

HERE = Path(__file__).resolve().parent


def main() -> None:
    parser = base_parser(__doc__.splitlines()[0], HERE / "config.yaml")
    parser.add_argument("--every", type=int, metavar="N",
                        help="run the depth model on every N-th frame (depth.every)")
    parser.add_argument("--scale", type=float, metavar="M_PER_UNIT",
                        help="metres per model unit, instead of fitting it from "
                             "depth.reference (which belongs to the sample's camera)")
    parser.add_argument("--uncalibrated", action="store_true",
                        help="no scale at all: report raw model units, not metres")
    parser.add_argument("--bands", nargs=2, type=float, metavar=("NEAR", "FAR"),
                        help="band boundaries: near below NEAR, far from FAR on")
    parser.add_argument("--alert", type=float, metavar="DISTANCE",
                        help="alert distance (alert.distance); 0 turns alerts off")
    parser.add_argument("--hysteresis", type=float, metavar="DISTANCE",
                        help="how far past a band boundary or the alert distance an object "
                             "must go to change band or end its alert (bands.hysteresis), in "
                             "the run's unit; in raw units it defaults to the config's share "
                             "of the near boundary (2 m of 50 m: 4 %% of NEAR)")
    args = parser.parse_args()

    overrides = overrides_from_args(args)
    if args.every is not None:
        overrides["depth.every"] = args.every
    if args.scale is not None or args.uncalibrated:
        overrides["depth.reference"] = NULL
        overrides["depth.scale"] = NULL if args.uncalibrated else args.scale
    if args.bands:
        overrides["bands.near"], overrides["bands.far"] = args.bands
    if args.alert is not None:
        overrides["alert.distance"] = NULL if args.alert <= 0 else args.alert
    if args.hysteresis is not None:
        overrides["bands.hysteresis"] = args.hysteresis
    config = load_config(args.config, DepthDistanceConfig, overrides)
    file_config = load_config(args.config, DepthDistanceConfig)

    print(f"source  {config.source}")
    foreign = without_foreign_reference(config, load_config(HERE / "config.yaml",
                                                            DepthDistanceConfig))
    if foreign is not None:
        config = foreign
        print("scale   the sample's reference points (depth.reference) belong to its camera, "
              "not to this source: not used"
              + ("" if config.depth.scale is not None else
                 " - distances are raw model units (give --scale for metres)"))
    file_calibrated = (file_config.depth.reference is not None
                       or file_config.depth.scale is not None)
    calibrated = config.depth.reference is not None or config.depth.scale is not None
    if file_calibrated and not calibrated and "bands.hysteresis" not in overrides:
        # config.yaml gives the hysteresis in metres; keep its share of the near boundary.
        hysteresis = raw_unit_hysteresis(file_config.bands, config.bands.near)
        config = config.model_copy(update={
            "bands": config.bands.model_copy(update={"hysteresis": hysteresis})})
        print(f"bands   hysteresis {hysteresis:.3g} raw units "
              f"({file_config.bands.hysteresis:g} m of {file_config.bands.near:g} m, "
              "scaled to the near boundary; set --hysteresis to change it)")
    pipeline = DepthDistancePipeline(config)
    print(f"model   {config.model.weights} on {pipeline.segmenter.device}")
    print(f"depth   {config.depth.weights} on {pipeline.depth_model.device}, "
          f"imgsz {config.depth.imgsz}, every {config.depth.every} frame(s)")
    result = run_pipeline(pipeline, config.source, config.output_dir,
                          max_frames=config.max_frames, show=config.show,
                          progress=print_progress)
    print_result(result)
    depth = result.summary["depth"]
    if depth["scale_m_per_unit"] is not None:
        print(f"scale   {depth['scale_m_per_unit']} m per model unit ({depth['scale_source']})")
    else:
        print("scale   none - distances are raw model units, not metres")
    print(f"alerts  {len(result.summary['alert_events'])} event(s)")


if __name__ == "__main__":
    main()
