"""Check every tracked worker for a hard hat and a high-visibility vest; log the violations.

    python projects/ppe-compliance/run.py                         # the bundled sample
    python projects/ppe-compliance/run.py --require hard_hat      # hard hats only
    python projects/ppe-compliance/run.py --ppe-model yoloe-26s-seg-pf.pt
    python projects/ppe-compliance/run.py --source site.mp4 --show
"""

from __future__ import annotations

from pathlib import Path

from pipeline import PPECompliancePipeline, PPEConfig

from core.cli import base_parser, overrides_from_args, print_progress, print_result
from core.config import load_config
from core.runner import run_pipeline

HERE = Path(__file__).resolve().parent


def weights_arg(weights: str | None) -> str | None:
    """A bare checkpoint name stays a name (found in or downloaded to ``weights/``); a path is
    relative to the current directory, so it is made absolute."""
    if weights is None or Path(weights).parent == Path("."):
        return weights
    return str(Path(weights).expanduser().resolve())


def main() -> None:
    parser = base_parser(__doc__.splitlines()[0], HERE / "config.yaml")
    parser.add_argument("--require", nargs="+", choices=["hard_hat", "vest"],
                        help="what every worker must wear (default: both)")
    parser.add_argument("--ppe-model", metavar="WEIGHTS",
                        help="prompt-free YOLOE checkpoint for the head question, e.g. "
                             "yoloe-26s-seg-pf.pt (ppe_model.weights)")
    parser.add_argument("--vest-share", type=float, metavar="SHARE",
                        help="share of hi-vis pixels on the torso that counts as a vest "
                             "(vest.min_share, default 0.05)")
    parser.add_argument("--no-scene-cuts", action="store_true",
                        help="do not reset the tracker at scene cuts (one fixed camera)")
    args = parser.parse_args()

    overrides = overrides_from_args(args)
    overrides["require"] = args.require
    overrides["ppe_model.weights"] = weights_arg(args.ppe_model)
    overrides["vest.min_share"] = args.vest_share
    if args.no_scene_cuts:
        overrides["scene_cut.enabled"] = False
    if args.device:
        overrides["ppe_model.device"] = args.device
    config = load_config(args.config, PPEConfig, overrides)

    print(f"source   {config.source}")
    pipeline = PPECompliancePipeline(config)
    print(f"models   {config.model.weights} (people)"
          + (f", {config.ppe_model.weights} (head)" if pipeline.ppe_segmenter else "")
          + f" on {pipeline.segmenter.device}")
    print(f"require  {', '.join(config.require)}")
    result = run_pipeline(pipeline, config.source, config.output_dir,
                          max_frames=config.max_frames, show=config.show,
                          progress=print_progress)
    print_result(result)
    summary = result.summary
    share = summary["compliance_pct"]
    print(f"\nscene cuts at {summary['scene_cuts_s']} s; compliance "
          + ("-" if share is None else f"{share} %") + f" of decided person-time; "
          f"{summary['violations_logged']} violations:")
    for v in summary["violations"]:
        print(f"  #{v['violation']:<3} person {v['person']:<3} shot {v['shot']}  "
              f"{v['start_s']:6.2f}-{v['end_s']:6.2f} s  {v['missing']:<22} ({v['ended_by']})")


if __name__ == "__main__":
    main()
