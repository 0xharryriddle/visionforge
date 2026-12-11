"""Draw the configured parking slots over a frame of the video, to check or adapt them.

    python projects/parking-occupancy/preview_slots.py                  # sample + config slots
    python projects/parking-occupancy/preview_slots.py --source my.mp4 --slots my_slots.yaml
    python projects/parking-occupancy/preview_slots.py --source my.mp4 --grid --no-slots

``--grid`` overlays a labelled 0.05 grid of relative coordinates - the easiest way to read
off the corners of new slots. Write them in a YAML file (see README.md) and pass it with
``--slots`` here and to ``run.py``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
from pipeline import ParkingOccupancyConfig, draw_slots, load_slots_file

from core.annotate import WHITE, text_scale
from core.config import load_config
from core.video import read_frame

HERE = Path(__file__).resolve().parent


def draw_grid(frame: np.ndarray, step: float = 0.05) -> np.ndarray:
    """Thin grid lines every ``step`` (relative units), labelled every other line."""
    height, width = frame.shape[:2]
    overlay = frame.copy()
    scale = text_scale(frame) * 0.8
    count = round(1 / step)
    for i in range(1, count):
        value = i * step
        x, y = round(value * (width - 1)), round(value * (height - 1))
        strong = i % 2 == 0
        color = (0, 255, 255) if strong else (200, 200, 200)
        cv2.line(overlay, (x, 0), (x, height - 1), color, 1, cv2.LINE_AA)
        cv2.line(overlay, (0, y), (width - 1, y), color, 1, cv2.LINE_AA)
        if strong:
            for text, origin in ((f"{value:.1f}", (x + 3, round(40 * scale))),
                                 (f"{value:.1f}", (3, y - 3))):
                cv2.putText(overlay, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0),
                            3, cv2.LINE_AA)
                cv2.putText(overlay, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, WHITE, 1,
                            cv2.LINE_AA)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, dst=frame)
    return frame


def render_preview(frame: np.ndarray, slots, *, grid: bool = False) -> np.ndarray:
    """Return a copy of ``frame`` with the slots (yellow, named) and optionally the grid."""
    image = frame.copy()
    if grid:
        draw_grid(image)
    height, width = image.shape[:2]
    if slots:
        draw_slots(image, [slot.to_pixels(width, height) for slot in slots],
                   [slot.name for slot in slots])
    return image


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=HERE / "config.yaml")
    parser.add_argument("--source", type=Path, help="video (default: the config's source)")
    parser.add_argument("--slots", type=Path, help="YAML/JSON slot file (default: the config's)")
    parser.add_argument("--frame", type=int, default=0, help="frame index to draw on")
    parser.add_argument("--grid", action="store_true", help="overlay a relative-coordinate grid")
    parser.add_argument("--no-slots", action="store_true", help="draw only the grid")
    parser.add_argument("--output", type=Path, help="JPEG to write (default: in output_dir)")
    args = parser.parse_args()

    config = load_config(args.config, ParkingOccupancyConfig)
    source = args.source.resolve() if args.source else config.source
    if not isinstance(source, Path):
        parser.error("the preview needs a video file (save a clip from the camera first)")
    slots = [] if args.no_slots else (
        load_slots_file(args.slots) if args.slots else config.slots
    )
    image = render_preview(read_frame(source, args.frame), slots, grid=args.grid)
    output = args.output or config.output_dir / f"{source.stem}_slots.jpg"
    output.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output), image)
    print(f"{len(slots)} slots drawn on frame {args.frame} of {source.name} -> {output}")


if __name__ == "__main__":
    main()
