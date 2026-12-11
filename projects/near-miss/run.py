"""Near misses at a roundabout: post-encroachment time between entering and circulating cars.

    python projects/near-miss/run.py                         # sample video, default config
    python projects/near-miss/run.py --threshold 1.5         # flag PET under 1.5 s
    python projects/near-miss/run.py --weights yolo26s-obb.pt --device cpu
"""

from __future__ import annotations

from pathlib import Path

from pipeline import NearMissConfig, NearMissPipeline

from core.cli import base_parser, overrides_from_args, print_progress, print_result
from core.config import load_config
from core.runner import run_pipeline

HERE = Path(__file__).resolve().parent


def main() -> None:
    parser = base_parser(__doc__.splitlines()[0], HERE / "config.yaml")
    parser.add_argument("--threshold", type=float, metavar="SECONDS",
                        help="a near miss is a PET under this (default from config: 1.0)")
    parser.add_argument("--no-snapshots", action="store_true",
                        help="do not write the frame pair of each near miss")
    args = parser.parse_args()

    overrides = overrides_from_args(args)
    overrides["pet.threshold_seconds"] = args.threshold
    if args.no_snapshots:
        overrides["snapshots"] = False
    config = load_config(args.config, NearMissConfig, overrides)

    print(f"source  {config.source}")
    print(f"areas   {', '.join(c.name for c in config.conflicts)}")
    pipeline = NearMissPipeline(config)
    print(f"model   {config.model.weights} at {config.model.imgsz} px on "
          f"{pipeline.segmenter.device}")
    result = run_pipeline(pipeline, config.source, config.output_dir,
                          max_frames=config.max_frames, show=config.show,
                          progress=print_progress)
    print_result(result)
    summary = result.summary
    threshold = config.pet.threshold_seconds
    print(f"\n{summary['interactions']} entering/circulating interactions, "
          f"{summary['near_misses']} near misses (PET < {threshold:g} s):")
    for row in summary["ranked_near_misses"]:
        print(f"  {row['rank']:>2}. {row['area']:<8} PET {row['pet_s']:.2f} s  at "
              f"{row['second_arrives_s']:6.2f} s  (#{row['first_id']} {row['first_role']} "
              f"then #{row['second_id']} {row['second_role']})")


if __name__ == "__main__":
    main()
