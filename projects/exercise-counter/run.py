"""Count exercise repetitions per person from body pose.

    python projects/exercise-counter/run.py                      # sample video, default config
    python projects/exercise-counter/run.py --source my.mp4 --exercise squat --flexed 100
"""

from __future__ import annotations

from pathlib import Path

from pipeline import ExerciseCounterConfig, ExerciseCounterPipeline

from core.cli import base_parser, overrides_from_args, print_progress, print_result
from core.config import load_config
from core.runner import run_pipeline

HERE = Path(__file__).resolve().parent


def main() -> None:
    parser = base_parser(__doc__.splitlines()[0], HERE / "config.yaml")
    parser.add_argument("--exercise", help="preset from the config's 'presets' "
                                           "(squat, push-up, pull-up, sit-up ...)")
    parser.add_argument("--extended", type=float, metavar="DEG",
                        help="angle above which the joint is extended (preset's extended_angle)")
    parser.add_argument("--flexed", type=float, metavar="DEG",
                        help="angle below which the joint is flexed (preset's flexed_angle)")
    parser.add_argument("--min-rep", type=float, metavar="SECONDS",
                        help="shortest cycle counted as a repetition (preset's min_rep_seconds)")
    args = parser.parse_args()

    overrides = overrides_from_args(args)
    overrides["exercise"] = args.exercise
    config = load_config(args.config, ExerciseCounterConfig, overrides)
    config = config.with_preset(extended_angle=args.extended, flexed_angle=args.flexed,
                                min_rep_seconds=args.min_rep)

    preset = config.preset
    print(f"source    {config.source}")
    print(f"exercise  {config.exercise}: {'-'.join(preset.joints)} angle, "
          f"{preset.extended_label} > {preset.extended_angle:g} deg, "
          f"{preset.flexed_label} < {preset.flexed_angle:g} deg")
    pipeline = ExerciseCounterPipeline(config)
    print(f"model     {config.model.weights} on {pipeline.segmenter.device}")
    result = run_pipeline(pipeline, config.source, config.output_dir,
                          max_frames=config.max_frames, show=config.show,
                          progress=print_progress)
    print_result(result)


if __name__ == "__main__":
    main()
