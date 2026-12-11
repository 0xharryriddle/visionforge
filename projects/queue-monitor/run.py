"""Measure a single-file queue: its length, how fast it is served, and the wait if you join now.

    python projects/queue-monitor/run.py                   # sample video, default config
    python projects/queue-monitor/run.py --source my.mp4 --geometry my_queue.yaml --smooth 2
"""

from __future__ import annotations

from pathlib import Path

from pipeline import QueueMonitorConfig, QueueMonitorPipeline, parse_geometry

from core.cli import base_parser, overrides_from_args, print_progress, print_result
from core.config import load_config
from core.runner import run_pipeline

HERE = Path(__file__).resolve().parent


def main() -> None:
    parser = base_parser(__doc__.splitlines()[0], HERE / "config.yaml")
    parser.add_argument("--geometry", type=Path, metavar="FILE",
                        help="YAML or JSON file with 'lane' and 'service' polygons; replaces "
                             "those of the config")
    parser.add_argument("--smooth", type=float, metavar="SECONDS",
                        help="queue length = mean lane count over this time "
                             "(rules.smooth_seconds)")
    parser.add_argument("--serve", type=float, metavar="SECONDS",
                        help="time in the service zone that counts as served "
                             "(rules.serve_seconds)")
    parser.add_argument("--bin", type=float, metavar="SECONDS",
                        help="length of one row of the summary table (bin_seconds)")
    args = parser.parse_args()

    overrides = overrides_from_args(args)
    overrides["rules.smooth_seconds"] = args.smooth
    overrides["rules.serve_seconds"] = args.serve
    overrides["bin_seconds"] = args.bin
    if args.geometry:
        lane, service = parse_geometry(args.geometry.read_text(encoding="utf-8"))
        overrides["lane"] = lane.model_dump()
        overrides["service"] = service.model_dump()
    config = load_config(args.config, QueueMonitorConfig, overrides)

    print(f"source  {config.source}")
    pipeline = QueueMonitorPipeline(config)
    print(f"model   {config.model.weights} on {pipeline.segmenter.device}")
    result = run_pipeline(pipeline, config.source, config.output_dir, max_frames=config.max_frames,
                          show=config.show, progress=print_progress)
    print_result(result)
    stats = result.summary
    print(f"queue   now {stats['queue_now']}, mean {stats['queue_mean']}, "
          f"max {stats['queue_max']}")
    print(f"served  {stats['served']} ({stats['served_per_min']} per min), "
          f"time per serve {stats['mean_time_per_serve_s']} s")
    print(f"wait    if you join now {stats['wait_if_you_join_now_s']} s, "
          f"Little's law mean {stats['little_mean_wait_s']} s")


if __name__ == "__main__":
    main()
