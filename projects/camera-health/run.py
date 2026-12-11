"""Watch the camera itself: report when the picture is blurred, blocked, moved, too dark or
washed out, frozen, or cut to another scene.

    python projects/camera-health/run.py                         # sample + simulated faults
    python projects/camera-health/run.py --no-faults --source my_video.mp4
    python projects/camera-health/run.py --fault blur 3 6 2.5 --fault freeze 8 10
"""

from __future__ import annotations

from pathlib import Path

from logic import FAULT_KINDS
from pipeline import FAULT_COLUMNS, CameraHealthConfig, CameraHealthPipeline

from core.cli import base_parser, format_table, overrides_from_args, print_progress, print_result
from core.config import load_config
from core.runner import run_pipeline

HERE = Path(__file__).resolve().parent


def main() -> None:
    parser = base_parser(__doc__.splitlines()[0], HERE / "config.yaml")
    parser.add_argument("--no-faults", action="store_true",
                        help="analyse the video as it is (no simulated faults)")
    parser.add_argument("--fault", action="append", nargs="+", default=[],
                        metavar="KIND START END [STRENGTH]",
                        help="inject a simulated fault instead of the config's "
                             f"({', '.join(FAULT_KINDS)}); repeat for several")
    args = parser.parse_args()
    if args.weights or args.confidence is not None or args.device:
        parser.error("--weights, --confidence and --device do not apply: camera-health uses "
                     "no model (classical image measures on the CPU)")

    overrides = overrides_from_args(args)
    for key in ("model.weights", "model.confidence", "model.device"):
        overrides.pop(key, None)
    if args.fault:
        faults = []
        for values in args.fault:
            if len(values) not in (3, 4) or values[0] not in FAULT_KINDS:
                parser.error(f"--fault expects KIND START END [STRENGTH] with KIND one of "
                             f"{FAULT_KINDS}, got {' '.join(values)}")
            entry = {"kind": values[0], "start": float(values[1]), "end": float(values[2])}
            if len(values) == 4:
                entry["strength"] = float(values[3])
            if values[0] == "blur":
                entry["ramp"] = 0.5
            faults.append(entry)
        overrides["faults"] = faults
    if args.no_faults:
        overrides["faults"] = []
    config = load_config(args.config, CameraHealthConfig, overrides)

    pipeline = CameraHealthPipeline(config)
    print(f"source  {config.source}")
    print("model   none: classical image measures (OpenCV + numpy) on the CPU")
    if pipeline.faults:
        print(f"SIMULATED FAULTS ON ({len(pipeline.faults)}), injected before the detector "
              "sees the frames - use --no-faults to analyse the video as it is:")
        for fault in pipeline.faults:
            print(f"  {fault.start:g}-{fault.end:g} s  {fault.describe()}")
            if fault.start < config.detect.learn_seconds:
                print(f"  (starts within the first {config.detect.learn_seconds:g} s, while "
                      "the baseline is learned: it cannot be told apart from normal)")
    result = run_pipeline(pipeline, config.source, config.output_dir,
                          max_frames=config.max_frames, show=config.show,
                          progress=print_progress)
    print_result(result)
    if not result.table:
        print("\nno camera fault found")
    cost = result.summary["analysis_ms_per_frame"]
    print(f"\nanalysis cost: {cost['mean']:.1f} ms per frame on average (median "
          f"{cost['median']:.1f}, 95th percentile {cost['p95']:.1f}); the rest of the time is "
          "decoding, drawing and encoding")
    comparison = result.summary["simulated_faults"]["comparison"]
    if comparison:
        print("\nSimulated faults against what was detected (delay = alarm time - fault start):")
        print(format_table([{key: row[key] for key in FAULT_COLUMNS if key != "worst"}
                            for row in comparison]))
        extra = result.summary["simulated_faults"]["events_matching_no_fault"]
        print(f"events that match no simulated fault: {len(extra)}")


if __name__ == "__main__":
    main()
