"""Repair broken tracks: link a track that ended to the one that continues it, by appearance.

    python projects/reid-linking/run.py                          # zone-dwell-time sample
    python projects/reid-linking/run.py --clip footfall-heatmap
    python projects/reid-linking/run.py --clip team-tracking     # the hard case: same kits
    python projects/reid-linking/run.py --source my.mp4 --threshold 0.7
"""

from __future__ import annotations

import time
from pathlib import Path

from pipeline import LINKERS, LIVE_REFUSAL, ReidLinkingConfig, ReidLinkingPipeline

from core.cli import base_parser, format_table, overrides_from_args, print_progress, print_result
from core.config import load_config
from core.runner import RunResult, run_pipeline
from core.video import LiveSource

HERE = Path(__file__).resolve().parent


def run(config: ReidLinkingConfig, pipeline: ReidLinkingPipeline | None = None,
        progress=print_progress, verbose: bool = False
        ) -> tuple[ReidLinkingPipeline, RunResult, float]:
    """Pass 1 (analyse) then pass 2 (draw) on ``config.source``; returns the total seconds."""
    if isinstance(config.source, LiveSource):
        raise ValueError(LIVE_REFUSAL)
    pipeline = pipeline or ReidLinkingPipeline(config)
    stem = config.clip if config.clip and config.from_project else Path(config.source).stem
    started = time.perf_counter()
    pipeline.analyse(config.source, config.max_frames, progress=progress)
    if verbose:
        print("pass 2: draw every frame with the final identities")
    result = run_pipeline(pipeline, config.source, config.output_dir, stem=stem,
                          max_frames=config.max_frames, show=config.show, progress=progress)
    return pipeline, result, time.perf_counter() - started


def report(pipeline: ReidLinkingPipeline, result: RunResult, seconds: float) -> None:
    summary = result.summary
    print_result(result)
    print()
    links = pipeline.link_rows()
    print("links")
    print(format_table(links) if links else "(none)")
    sim = summary["similarity"]
    print()
    print(f"candidates {summary['candidates']}   in the appearance gate: linked "
          f"{sim['linked']}  rejected {sim['rejected']}")
    print("people     " + "   ".join(f"{name} {summary['people'][name]}" for name in LINKERS)
          + f"   (tracker ids {summary['tracker_ids']})")
    reid = summary["reid"]
    print(f"encoder    {reid['weights']} at {reid['imgsz']} px on {reid['device']}: "
          f"{reid['crops_embedded']} crops of {reid['tracks_embedded']} tracks, "
          f"{reid['ms_per_crop']} ms per crop")
    analysis = summary["analysis"]
    print(f"time       pass 1 (detect, track, embed, link) {analysis['seconds']:.1f} s, pass 2 "
          f"(draw, encode) {result.seconds:.1f} s; total {seconds:.1f} s for {result.frames} "
          f"frames ({result.frames / seconds:.1f} fps)")


def main() -> None:
    parser = base_parser(__doc__.splitlines()[0], HERE / "config.yaml")
    parser.add_argument("--clip", help="sample of config.yaml: zone-dwell-time (default), "
                                       "footfall-heatmap, team-tracking")
    parser.add_argument("--threshold", type=float,
                        help="appearance similarity needed for a link (default 0.60)")
    parser.add_argument("--max-gap", type=float, metavar="SECONDS",
                        help="longest break the appearance linker bridges (default 2.5)")
    parser.add_argument("--linker", choices=LINKERS,
                        help="linker drawn in the video (all three are measured)")
    args = parser.parse_args()
    overrides = overrides_from_args(args)
    overrides.update({"clip": args.clip, "link.threshold": args.threshold,
                      "link.max_gap_seconds": args.max_gap, "link.linker": args.linker})
    config = load_config(args.config, ReidLinkingConfig, overrides)
    if isinstance(config.source, LiveSource):
        raise SystemExit(LIVE_REFUSAL)      # before the models are loaded
    print(f"clip    {config.clip if config.from_project else '-'}   source {config.source}")
    pipeline = ReidLinkingPipeline(config)
    print(f"model   {config.model.weights} on {pipeline.segmenter.device}, imgsz "
          f"{config.model.imgsz}; encoder {Path(config.reid.weights).name} on "
          f"{pipeline.encoder.device}, {pipeline.encoder.imgsz} px")
    print("pass 1: detect, track, embed, link")
    pipeline, result, seconds = run(config, pipeline, verbose=True)
    report(pipeline, result, seconds)


if __name__ == "__main__":
    main()
