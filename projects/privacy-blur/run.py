"""Anonymise the people in a video: blur, pixelate or silhouette them, failing safe.

    python projects/privacy-blur/run.py                       # sample video, default config
    python projects/privacy-blur/run.py --source my.mp4 --mode pixelate --region head --hold 15
"""

from __future__ import annotations

from pathlib import Path

from pipeline import PrivacyBlurConfig, PrivacyBlurPipeline

from core.cli import base_parser, overrides_from_args, print_progress, print_result
from core.config import load_config
from core.runner import run_pipeline

HERE = Path(__file__).resolve().parent


def main() -> None:
    parser = base_parser(__doc__.splitlines()[0], HERE / "config.yaml")
    parser.add_argument("--mode", choices=["blur", "pixelate", "silhouette"],
                        help="how people are anonymised")
    parser.add_argument("--region", choices=["body", "head"],
                        help="cover the whole person or only the head band")
    parser.add_argument("--hold", dest="hold_frames", type=int,
                        help="frames a person stays covered after the last detection")
    parser.add_argument("--margin", type=float,
                        help="mask dilation, as a fraction of the person's height")
    args = parser.parse_args()

    overrides = overrides_from_args(args)
    overrides["privacy.mode"] = args.mode
    overrides["privacy.region"] = args.region
    overrides["privacy.hold_frames"] = args.hold_frames
    overrides["privacy.margin"] = args.margin
    config = load_config(args.config, PrivacyBlurConfig, overrides)

    print(f"source  {config.source}")
    pipeline = PrivacyBlurPipeline(config)
    print(f"model   {config.model.weights} on {pipeline.segmenter.device}")
    print(f"privacy {config.privacy.mode} {config.privacy.region}, "
          f"hold {config.privacy.hold_frames} frames")
    result = run_pipeline(pipeline, config.source, config.output_dir,
                          max_frames=config.max_frames, show=config.show,
                          progress=print_progress)
    print_result(result)
    regions = result.summary["regions"]
    print(f"people tracked {result.summary['people_tracked']}, "
          f"mean {100 * result.summary['anonymised_share']['mean']:.1f}% of the frame anonymised, "
          f"{regions['held']} regions covered by the hold ({100 * regions['held_share']:.1f}%)")


if __name__ == "__main__":
    main()
