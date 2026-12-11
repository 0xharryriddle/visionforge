"""Read the text in a video (signs, container codes, labels) into a searchable text log.

    python projects/text-reading/run.py                          # sample video, default config
    python projects/text-reading/run.py --find UETU --find maersk
    python projects/text-reading/run.py --source my.mp4 --every 5 --imgsz 960
"""

from __future__ import annotations

import sys
from pathlib import Path

from pipeline import TextReadingConfig, TextReadingPipeline

from core.cli import base_parser, overrides_from_args, print_progress, print_result
from core.config import load_config
from core.runner import run_pipeline

HERE = Path(__file__).resolve().parent


def main() -> None:
    # Texts may hold any character the recognizer knows; a console or pipe whose encoding lacks
    # one (cp1252 on Windows) prints "?" instead of failing.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    parser = base_parser(__doc__.splitlines()[0], HERE / "config.yaml")
    parser.add_argument("--find", action="append", metavar="WORD",
                        help="search the log for this word (repeat for several)")
    parser.add_argument("--every", dest="read_every", type=int,
                        help="run the models on every N-th frame")
    parser.add_argument("--imgsz", type=int, help="detector input size (1280, 960, 640)")
    parser.add_argument("--min-readings", type=int,
                        help="frames a text must be read on before it enters the log")
    args = parser.parse_args()

    overrides = overrides_from_args(args)
    overrides["find"] = args.find
    overrides["read_every"] = args.read_every
    overrides["model.imgsz"] = args.imgsz
    overrides["min_readings"] = args.min_readings
    config = load_config(args.config, TextReadingConfig, overrides)

    print(f"source  {config.source}")
    pipeline = TextReadingPipeline(config)
    print(f"model   {config.model.weights} (imgsz {config.model.imgsz}) on "
          f"{pipeline.model.device}, {config.recognizer.weights} on "
          f"{pipeline.model.recognizer_device}, every {config.read_every} frames")
    result = run_pipeline(pipeline, config.source, config.output_dir, max_frames=config.max_frames,
                          show=config.show, progress=print_progress)
    print_result(result)  # video, JSON, CSV, plus the readings CSV and log picture from finish()
    words = result.summary["words"]
    print(f"read    {result.summary['frames_read']} frames, {words['detected']} word boxes, "
          f"{words['recognised']} recognised, {words['not_read_settled']} settled and "
          f"{words['not_read_failed_before']} unreadable before (not re-read); "
          f"{result.summary['entries']} texts in the log")
    for word, hits in result.summary["search"].items():
        if not hits:
            print(f"find    {word!r}: not found")
        for hit in hits:
            print(f"find    {word!r}: #{hit['id']} {hit['text']!r} from {hit['first_seen']} to "
                  f"{hit['last_seen']}, {hit['where']}")


if __name__ == "__main__":
    main()
