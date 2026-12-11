"""A heading rose drawn with OpenCV (no plotting library): how the objects are aligned."""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np

BACKGROUND = (255, 255, 255)
INK = (60, 60, 60)
GRID = (215, 215, 215)
FILL = (200, 140, 40)  # BGR: a steel blue


def heading_rose(histogram: list[dict], title: str, size: int = 520) -> np.ndarray:
    """Draw ``histogram`` (bins over 0-180 degrees, from ``logic.heading_histogram``) as a
    symmetric rose: a box gives an axis, not a direction, so each bin is drawn twice, at
    ``theta`` and ``theta + 180``. Angles are counter-clockwise from the horizontal, as on the
    video. Returns a BGR image."""
    image = np.full((size, size, 3), BACKGROUND, dtype=np.uint8)
    centre = (size // 2, size // 2 + 14)
    radius = round(size * 0.36)
    cv2.putText(image, title, (16, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, INK, 1, cv2.LINE_AA)
    for fraction in (0.25, 0.5, 0.75, 1.0):
        cv2.circle(image, centre, round(radius * fraction), GRID, 1, cv2.LINE_AA)
    for angle in range(0, 180, 45):
        for side in (angle, angle + 180):
            end = (round(centre[0] + radius * math.cos(math.radians(side))),
                   round(centre[1] - radius * math.sin(math.radians(side))))
            cv2.line(image, centre, end, GRID, 1, cv2.LINE_AA)
        label = f"{angle}"
        tip = (centre[0] + (radius + 22) * math.cos(math.radians(angle)),
               centre[1] - (radius + 22) * math.sin(math.radians(angle)))
        (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.putText(image, label, (round(tip[0] - w / 2), round(tip[1] + h / 2)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, INK, 1, cv2.LINE_AA)

    peak = max((row["count"] for row in histogram), default=0)
    if peak == 0:
        cv2.putText(image, "no object with a heading", (centre[0] - 110, centre[1]),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, INK, 1, cv2.LINE_AA)
        return image
    for row in histogram:
        if row["count"] == 0:
            continue
        r = max(2, round(radius * row["count"] / peak))
        for offset in (0, 180):
            # OpenCV measures ellipse angles clockwise (image y points down): negate.
            start, end = -(row["to_deg"] + offset), -(row["from_deg"] + offset)
            cv2.ellipse(image, centre, (r, r), 0, start, end, FILL, -1, cv2.LINE_AA)
            cv2.ellipse(image, centre, (r, r), 0, start, end, BACKGROUND, 1, cv2.LINE_AA)
    cv2.putText(image, f"outer ring = {peak} objects", (16, size - 14),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, INK, 1, cv2.LINE_AA)
    return image


def save_heading_rose(histogram: list[dict], path: Path, title: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), heading_rose(histogram, title))
    return path
