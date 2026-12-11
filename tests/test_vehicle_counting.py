"""End-to-end run of the vehicle-counting pipeline with a fake model.

A synthetic video shows one red square driving down and one green square driving up across
the counting line. A colour-threshold "segmenter" stands in for YOLO, so the whole chain -
video reading, tracking, counting, drawing, encoding, JSON/CSV export - runs without weights.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import numpy as np
import supervision as sv
from conftest import load_project_module

from core.config import ModelConfig
from core.models import Segmenter, available_backends, build_segmenter, register_backend
from core.runner import run_pipeline
from core.video import VideoWriter, video_info

WIDTH, HEIGHT, FRAMES, FPS = 320, 240, 40, 25
CAR, TRUCK = 0, 1
BGR = {CAR: (0, 0, 255), TRUCK: (0, 255, 0)}  # red "car", green "truck"


@register_backend("fake-colour")
class ColourSegmenter(Segmenter):
    """Finds the red and the green square by thresholding; returns real masks."""

    def __init__(self, config: ModelConfig) -> None:
        self.device = "cpu"

    @property
    def class_names(self) -> dict[int, str]:
        return {CAR: "car", TRUCK: "truck"}

    def predict(self, frame: np.ndarray) -> sv.Detections:
        blue, green, red = (frame[..., i].astype(int) for i in range(3))
        masks = {
            CAR: (red > 150) & (green < 100) & (blue < 100),
            TRUCK: (green > 150) & (red < 100) & (blue < 100),
        }
        boxes, kept_masks, class_ids = [], [], []
        for class_id, mask in masks.items():
            if mask.sum() < 50:
                continue
            ys, xs = np.nonzero(mask)
            boxes.append([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1])
            kept_masks.append(mask)
            class_ids.append(class_id)
        if not boxes:
            return sv.Detections.empty()
        return sv.Detections(
            xyxy=np.array(boxes, dtype=np.float32),
            mask=np.array(kept_masks),
            confidence=np.full(len(boxes), 0.9, dtype=np.float32),
            class_id=np.array(class_ids),
        )


def write_synthetic_video(path: Path) -> None:
    with VideoWriter(path, fps=FPS, crf=18) as writer:
        for index in range(FRAMES):
            frame = np.full((HEIGHT, WIDTH, 3), 20, dtype=np.uint8)
            car_y = 30 + index * 4  # moves down, crossing y = 120
            truck_y = 210 - index * 4  # moves up, crossing y = 120
            cv2.rectangle(frame, (80, car_y - 15), (120, car_y + 15), BGR[CAR], -1)
            cv2.rectangle(frame, (200, truck_y - 15), (240, truck_y + 15), BGR[TRUCK], -1)
            writer.write(frame)


def test_backend_registry():
    assert {"yolo-seg", "fake-colour"} <= set(available_backends())
    assert isinstance(build_segmenter(ModelConfig(backend="fake-colour")), ColourSegmenter)


def test_pipeline_counts_and_writes_all_outputs(tmp_path: Path):
    project = load_project_module("vehicle-counting", "pipeline")
    source = tmp_path / "synthetic.mp4"
    write_synthetic_video(source)

    config = project.VehicleCountingConfig(
        source=source,
        output_dir=tmp_path / "out",
        model=ModelConfig(backend="fake-colour"),
        line={"start": (1.0, 0.5), "end": (0.0, 0.5)},  # right to left: down is "in"
    )
    result = run_pipeline(project.VehicleCountingPipeline(config), config.source,
                          config.output_dir)

    assert result.frames == FRAMES
    assert result.table == [
        {"class": "car", "in": 1, "out": 0, "total": 1},
        {"class": "truck", "in": 0, "out": 1, "total": 1},
        {"class": "TOTAL", "in": 1, "out": 1, "total": 2},
    ]

    annotated = video_info(result.video_path)
    assert (annotated.width, annotated.height) == (WIDTH, HEIGHT)
    assert annotated.total_frames == FRAMES

    summary = json.loads(result.summary_path.read_text(encoding="utf-8"))
    assert summary["frames_processed"] == FRAMES
    assert summary["total"] == {"in": 1, "out": 1, "all": 2}
    assert summary["per_class"]["car"] == {"in": 1, "out": 0, "total": 1}
    assert [event["class"] for event in summary["events"]] == ["car", "truck"] or [
        event["class"] for event in summary["events"]
    ] == ["truck", "car"]

    with result.table_path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert rows[0] == {"class": "car", "in": "1", "out": "0", "total": "1"}
    assert rows[-1]["class"] == "TOTAL"


def test_max_frames_limits_the_run(tmp_path: Path):
    project = load_project_module("vehicle-counting", "pipeline")
    source = tmp_path / "synthetic.mp4"
    write_synthetic_video(source)
    config = project.VehicleCountingConfig(
        source=source,
        output_dir=tmp_path / "out",
        model=ModelConfig(backend="fake-colour"),
        line={"start": (0.0, 0.5), "end": (1.0, 0.5)},
    )
    seen: list[tuple[int, int | None]] = []
    result = run_pipeline(project.VehicleCountingPipeline(config), source, config.output_dir,
                          max_frames=10, progress=lambda done, total: seen.append((done, total)))
    assert result.frames == 10
    assert seen[-1] == (10, 10)
    assert result.table[-1]["total"] == 0  # nothing has reached the line yet
