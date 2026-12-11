"""Learn the routes objects take from their trajectories, and flag the trajectories unlike them.

    python projects/path-patterns/run.py                                  # learn on the sample
    python projects/path-patterns/run.py --save-routes routes.json        # ... and keep them
    python projects/path-patterns/run.py --source later.mp4 --routes routes.json   # score
"""

from __future__ import annotations

import time
from pathlib import Path

from pipeline import PathPatternsConfig, PathPatternsPipeline, load_routes

from core.cli import base_parser, overrides_from_args, print_progress, print_result
from core.config import load_config
from core.runner import run_pipeline
from core.video import LiveSource

HERE = Path(__file__).resolve().parent


def main() -> None:
    parser = base_parser(__doc__.splitlines()[0], HERE / "config.yaml")
    parser.add_argument("--routes", type=Path, metavar="ROUTES_JSON",
                        help="score the video against routes learned earlier (one live pass) "
                             "instead of learning routes from it")
    parser.add_argument("--save-routes", type=Path, metavar="ROUTES_JSON",
                        help="also write the learned routes here (they are always written to "
                             "the output folder as <stem>_routes.json)")
    parser.add_argument("--threshold", type=float,
                        help="how similar tracks must be to share a route: fraction of the "
                             "frame diagonal (routes.threshold)")
    parser.add_argument("--min-objects", type=int,
                        help="objects a group of tracks needs to be a route (routes.min_objects)")
    parser.add_argument("--unusual", type=float,
                        help="off-route above this many route spreads (routes.unusual)")
    args = parser.parse_args()
    if args.routes and args.save_routes:
        parser.error("--save-routes saves routes learned from the video; with --routes nothing "
                     "is learned")

    overrides = overrides_from_args(args)
    overrides.update({"routes.threshold": args.threshold, "routes.min_objects": args.min_objects,
                      "routes.unusual": args.unusual})
    config = load_config(args.config, PathPatternsConfig, overrides)
    routes = None
    if args.routes:
        try:
            routes = load_routes(args.routes)
        except ValueError as error:
            parser.error(str(error))

    print(f"source  {config.source}")
    pipeline = PathPatternsPipeline(config, routes=routes)
    print(f"model   {config.model.weights} on {pipeline.segmenter.device}")
    started = time.perf_counter()
    if routes is None:
        if isinstance(config.source, LiveSource):
            parser.error("learning routes needs the whole video first, so it needs a file; for "
                         "a camera or stream pass --routes routes.json learned on a recording")
        print("pass 1/2: detect and track every frame, then learn the routes")
        pipeline.detect(config.source, config.max_frames, progress=print_progress)
        print(f"         {len(pipeline.model.routes)} routes from "
              f"{pipeline.model.tracks_used} usable tracks; pass 2/2: draw")
    else:
        print(f"routes  {args.routes} ({len(routes.get('routes', []))} routes, learned on "
              f"{routes.get('learned_on') or 'an unnamed video'}): one live pass")
    result = run_pipeline(pipeline, config.source, config.output_dir,
                          max_frames=config.max_frames, show=config.show,
                          progress=print_progress)
    print_result(result)
    if args.save_routes:
        print(f"routes   {pipeline.save_routes(args.save_routes.resolve())}")
    unusual = result.summary["unusual"]
    reasons = ", ".join(f"{unusual[r]} {r}" for r in ("off_route", "wrong_way", "stopped"))
    stability = result.summary["assignment_stability"]
    print(f"\n{result.summary['usable_trajectories']} trajectories, "
          f"{len(result.summary['routes'])} routes, {unusual['total']} unusual ({reasons})")
    if stability["median_fraction_of_path"] is not None:
        print(f"route known after a median {100 * stability['median_fraction_of_path']:.0f} % "
              f"of a path ({stability['median_seconds']:.1f} s)")
    total = time.perf_counter() - started
    print(f"total {total:.1f} s for both passes" if routes is None else f"total {total:.1f} s")


if __name__ == "__main__":
    main()
