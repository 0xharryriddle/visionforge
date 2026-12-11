"""Measure trunk flexion and knee angles from body pose, and find bends and lifts.

    python projects/lifting-posture/run.py                       # sample video, default config
    python projects/lifting-posture/run.py --source assets/exercise-counter/sample.mp4 \
        --output-dir outputs/lifting-posture-squat              # the squats: bent knees
    python projects/lifting-posture/run.py --source my.mp4 --straight-knee 140 --no-cuts

A demonstration of pose estimation, not a medical or occupational safety assessment.
"""

from __future__ import annotations

from pathlib import Path

from pipeline import LiftingPostureConfig, LiftingPosturePipeline

from core.cli import base_parser, overrides_from_args, print_progress, print_result
from core.config import NULL, load_config
from core.runner import run_pipeline

HERE = Path(__file__).resolve().parent


def main() -> None:
    parser = base_parser(__doc__.splitlines()[0], HERE / "config.yaml")
    parser.add_argument("--straight-knee", type=float, metavar="DEG",
                        help="knee angle at the deepest point from which a bend is 'bent back' "
                             "(posture.straight_knee_deg)")
    parser.add_argument("--frontal-ratio", type=float, metavar="RATIO",
                        help="shoulder distance / torso length from which the view counts as "
                             "frontal and no angle is reported (posture.frontal_ratio)")
    parser.add_argument("--no-cuts", action="store_true",
                        help="one continuous shot: do not look for cuts (cut_threshold: null)")
    args = parser.parse_args()

    overrides = overrides_from_args(args)
    if args.straight_knee is not None:
        overrides["posture.straight_knee_deg"] = args.straight_knee
    if args.frontal_ratio is not None:
        overrides["posture.frontal_ratio"] = args.frontal_ratio
        overrides["posture.frontal_exit_ratio"] = args.frontal_ratio - 0.06
    if args.no_cuts:
        overrides["cut_threshold"] = NULL
    config = load_config(args.config, LiftingPostureConfig, overrides)

    posture = config.posture
    lower, upper = posture.band_edges
    print(f"source    {config.source}")
    print(f"rules     trunk bands 0-{lower:g} / {lower:g}-{upper:g} / >{upper:g} deg; "
          f"bend = trunk > {posture.bend_trunk_deg:g} or knee < {posture.bend_knee_deg:g}; "
          f"bent back = knee >= {posture.straight_knee_deg:g} at the deepest point")
    print("note      a demonstration of pose estimation, not a safety assessment")
    pipeline = LiftingPosturePipeline(config)
    print(f"model     {config.model.weights} on {pipeline.segmenter.device}")
    result = run_pipeline(pipeline, config.source, config.output_dir,
                          max_frames=config.max_frames, show=config.show,
                          progress=print_progress)
    summary = result.summary
    names = [key for key in summary if key.startswith("trunk_")]
    print(f"bends     {summary['total_bends']}: bent back {summary['bent_back']}, "
          f"semi-squat {summary['semi_squat']}, bent knees {summary['bent_knees']}; "
          + (f"cuts at {', '.join(f'{t:g}' for t in summary['cuts_s'])} s"
             if summary["cuts_s"] else "no cuts"))
    print("time      " + ", ".join(f"{name[6:-2]} {summary[name]:.1f} s" for name in names)
          + f"; risky {summary['risky_s']:.1f} s; frontal (no angle) {summary['frontal_s']:.1f} s")
    print_result(result)


if __name__ == "__main__":
    main()
