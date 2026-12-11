"""Separate the main subject from the background and blur or replace the background.

    python projects/background-replace/run.py                       # sample video, default config
    python projects/background-replace/run.py --source my.mp4 --background blur
    python projects/background-replace/run.py --background image --image beach.jpg
    python projects/background-replace/run.py --source 0 --show      # webcam, q to stop
"""

from __future__ import annotations

from pathlib import Path

from pipeline import BackgroundReplaceConfig, BackgroundReplacePipeline

from core.cli import base_parser, overrides_from_args, print_progress, print_result
from core.config import load_config
from core.runner import run_pipeline

HERE = Path(__file__).resolve().parent


def main() -> None:
    parser = base_parser(__doc__.splitlines()[0], HERE / "config.yaml")
    parser.add_argument("--background", choices=["image", "blur", "colour", "matte"],
                        help="what goes behind the subject")
    parser.add_argument("--image", type=Path, help="background picture for --background image")
    parser.add_argument("--colour", help="background colour #RRGGBB for --background colour")
    parser.add_argument("--subjects", type=int, help="at most this many people are the subject")
    parser.add_argument("--no-held", action="store_true",
                        help="do not add held objects to the subject (no pose model)")
    args = parser.parse_args()

    overrides = overrides_from_args(args)
    overrides["background.mode"] = args.background
    overrides["background.image"] = str(args.image.resolve()) if args.image else None
    overrides["background.colour"] = args.colour
    overrides["subject.max_subjects"] = args.subjects
    if args.no_held:
        overrides["held.enabled"] = False
    config = load_config(args.config, BackgroundReplaceConfig, overrides)

    print(f"source      {config.source}")
    pipeline = BackgroundReplacePipeline(config)
    held = f", held objects via {config.held.pose_weights}" if config.held.enabled else ""
    print(f"model       {config.model.weights} on {pipeline.segmenter.device}{held}")
    print(f"background  {config.background.mode}")
    result = run_pipeline(pipeline, config.source, config.output_dir,
                          max_frames=config.max_frames, show=config.show,
                          progress=print_progress)
    print_result(result)
    s = result.summary
    flicker = "-" if s["flicker_px_mean"] is None else f"{s['flicker_px_mean']:.3f} px"
    held_text = ", ".join(f"{name} {n}" for name, n in s["held_object_frames"].items()) or "none"
    print(f"subject in {s['frames_with_subject']}/{s['frames_processed']} frames, "
          f"matte {100 * s['matte_share_mean']:.1f}% of the frame, flicker {flicker}; "
          f"held objects (frames): {held_text}")


if __name__ == "__main__":
    main()
