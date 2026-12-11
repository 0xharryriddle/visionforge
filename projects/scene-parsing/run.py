"""Measure how much of a street view is road, buildings, greenery, sky, people and vehicles.

    python projects/scene-parsing/run.py                        # sample video, default config
    python projects/scene-parsing/run.py --source my.mp4 --bin 5 --no-ignore
"""

from __future__ import annotations

from pathlib import Path

from pipeline import SceneParsingConfig, SceneParsingPipeline

from core.cli import base_parser, overrides_from_args, print_progress, print_result
from core.config import load_config
from core.runner import run_pipeline

HERE = Path(__file__).resolve().parent


def main() -> None:
    parser = base_parser(__doc__.splitlines()[0], HERE / "config.yaml")
    parser.add_argument("--bin", dest="bin_seconds", type=float,
                        help="length of one row of the timeline CSV, in seconds")
    parser.add_argument("--imgsz", type=int,
                        help="model input size (1024 = training size, 640 = faster)")
    parser.add_argument("--no-ignore", action="store_true",
                        help="analyse the whole frame (drop the ignore regions of the config)")
    args = parser.parse_args()

    overrides = overrides_from_args(args)
    overrides["bin_seconds"] = args.bin_seconds
    overrides["model.imgsz"] = args.imgsz
    if args.no_ignore:
        overrides["ignore_regions"] = []
    config = load_config(args.config, SceneParsingConfig, overrides)

    print(f"source  {config.source}")
    pipeline = SceneParsingPipeline(config)
    print(f"model   {config.model.weights} (imgsz {config.model.imgsz}) on "
          f"{pipeline.parser.device}")
    result = run_pipeline(pipeline, config.source, config.output_dir, max_frames=config.max_frames,
                          show=config.show, progress=print_progress)
    print_result(result)  # video, JSON, CSV, plus the timeline CSV and chart from finish()
    headline = result.summary.get("headline", {})
    if headline:
        print("headline " + ", ".join(f"{key.removesuffix('_pct')} {value}%"
                                      for key, value in headline.items()))


if __name__ == "__main__":
    main()
