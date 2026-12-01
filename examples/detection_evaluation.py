"""Evaluate detections against a separate, simulator-only reference render."""

import json
import math
import statistics
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import cv2
import numpy as np
import pybullet as bullet
from numpy.typing import NDArray

from perception import CameraConfig, RGBDCamera
from perception.detector import COLORS, Box, Detection, ObjectDetector, Pixel
from simulation import SimulationEnvironment


BENCHMARK_OUTPUT = Path(__file__).resolve().parents[1] / "benchmarks" / "phase4b.json"
TUNING_SEEDS = (1, 7, 42)
BENCHMARK_SEEDS = tuple(range(100, 124))
RESOLUTIONS = ((320, 240), (480, 360), (640, 480))
BRIGHTNESS = (0.50, 0.70, 1.00, 1.20)
MIN_IOU = 0.50


@dataclass(frozen=True)
class Reference:
    """Ground-truth geometry of a visible rendered component."""

    color: str
    bbox: Box
    centroid: Pixel
    area: int


@dataclass(frozen=True)
class Match:
    """Indices and errors for one same-color detection/reference pair."""

    detection: int
    reference: int
    iou: float
    centroid_error_px: float


@dataclass(frozen=True)
class Metrics:
    """Object counts and statistics for valid matches."""

    tp: int
    fp: int
    fn: int
    precision: float
    recall: float
    f1: float
    mean_iou: float | None
    mean_centroid_error_px: float | None


def box_iou(first: Box, second: Box) -> float:
    """Compute intersection over union for half-open pixel boxes."""
    x0, y0 = max(first[0], second[0]), max(first[1], second[1])
    x1, y1 = min(first[2], second[2]), min(first[3], second[3])
    overlap = max(0, x1 - x0) * max(0, y1 - y0)
    a = (first[2] - first[0]) * (first[3] - first[1])
    b = (second[2] - second[0]) * (second[3] - second[1])
    union = a + b - overlap
    return overlap / union if union else 0.0


def match_detections(
    detections: Sequence[Detection], references: Sequence[Reference], *, minimum_iou: float = MIN_IOU,
) -> tuple[Match, ...]:
    """Pair detections greedily by descending same-color IoU with stable tie breaks."""
    if not 0 < minimum_iou <= 1:
        raise ValueError("minimum_iou must be in (0, 1]")
    candidates = []
    for index, prediction in enumerate(detections):
        for target, reference in enumerate(references):
            if prediction.color == reference.color:
                iou = box_iou(prediction.bbox, reference.bbox)
                if iou >= minimum_iou:
                    candidates.append((-iou, index, target))

    used_predictions: set[int] = set()
    used_references: set[int] = set()
    matches = []
    for negative_iou, index, target in sorted(candidates):
        if index in used_predictions or target in used_references:
            continue
        error = math.dist(detections[index].centroid, references[target].centroid)
        matches.append(Match(index, target, -negative_iou, error))
        used_predictions.add(index)
        used_references.add(target)
    return tuple(matches)


def detection_metrics(predictions: int, references: int, matches: Sequence[Match]) -> Metrics:
    """Compute detection metrics; matching errors are means over true positives."""
    tp = len(matches)
    fp, fn = predictions - tp, references - tp
    if min(fp, fn) < 0:
        raise ValueError("Match counts exceed available detections or references")
    return Metrics(
        tp, fp, fn, tp / predictions if predictions else 0.0,
        tp / references if references else 0.0,
        2 * tp / (predictions + references) if predictions + references else 0.0,
        statistics.mean(match.iou for match in matches) if matches else None,
        statistics.mean(match.centroid_error_px for match in matches) if matches else None,
    )


def reference_render(
    scene: SimulationEnvironment, camera: RGBDCamera, *, visible_region: NDArray[np.bool_] | None = None,
) -> tuple[tuple[Reference, ...], dict[str, str]]:
    """Read visible block masks from a separate render of the unchanged scene."""
    view, projection = camera.render_matrices
    config = camera.config
    width, height, _, _, labels = bullet.getCameraImage(
        config.width, config.height, view, projection, renderer=bullet.ER_TINY_RENDERER,
        flags=bullet.ER_SEGMENTATION_MASK_OBJECT_AND_LINKINDEX, physicsClientId=scene.client_id,
    )
    segmentation = np.asarray(labels, dtype=np.int32).reshape(height, width)
    if visible_region is not None:
        if visible_region.dtype != np.bool_ or visible_region.shape != segmentation.shape:
            raise ValueError("Visibility mask must be Boolean and match the rendered image")
        segmentation = np.where(visible_region, segmentation, -1)
    references = []
    excluded = {}
    for color, body in scene.block_ids.items():
        y, x = np.nonzero(segmentation == body)  # These blocks have no links.
        if not x.size:
            position, _ = bullet.getBasePositionAndOrientation(body, physicsClientId=scene.client_id)
            try:
                camera.calibration.project_world(position)
            except ValueError:
                excluded[color] = "out_of_view"
            else:
                excluded[color] = "fully_occluded"
            continue
        references.append(Reference(
            color, (int(x.min()), int(y.min()), int(x.max()) + 1, int(y.max()) + 1),
            (float(x.mean()), float(y.mean())), int(x.size),
        ))
    return tuple(references), excluded


def run_benchmark(detector: ObjectDetector, output: Path = BENCHMARK_OUTPUT) -> dict:
    """Run and record all held-out scenes without changing the detector thresholds."""
    trials = []
    all_matches = []
    predicted_by_color = dict.fromkeys(COLORS, 0)
    reference_by_color = dict.fromkeys(COLORS, 0)
    matches_by_color: dict[str, list[Match]] = {color: [] for color in COLORS}
    excluded_counts = {"fully_occluded": 0, "out_of_view": 0}
    for index, seed in enumerate(BENCHMARK_SEEDS):
        width, height = RESOLUTIONS[index % len(RESOLUTIONS)]
        gain = BRIGHTNESS[(index // len(RESOLUTIONS)) % len(BRIGHTNESS)]
        with SimulationEnvironment(seed=seed) as scene:
            scene.step(180)
            config = replace(CameraConfig(**scene.config["rgbd_camera"]), width=width, height=height)
            with RGBDCamera(scene, config) as camera:
                frame = camera.capture()
                rgb = np.rint(np.clip(frame.rgb.astype(np.float32) * gain, 0, 255)).astype(np.uint8)
                start = time.perf_counter_ns()
                predictions = detector.detect(rgb, frame_id=frame.frame_id)
                elapsed_ms = (time.perf_counter_ns() - start) / 1_000_000
                references, excluded = reference_render(scene, camera)

        matches = match_detections(predictions, references)
        metrics = detection_metrics(len(predictions), len(references), matches)
        unmatched_predictions = sorted(set(range(len(predictions))) - {pair.detection for pair in matches})
        unmatched_references = sorted(set(range(len(references))) - {pair.reference for pair in matches})
        trials.append({
            "seed": seed, "resolution": (width, height), "brightness_gain": gain,
            "detection_ms": elapsed_ms, "metrics": asdict(metrics), "excluded": excluded,
            "predictions": [value.record() for value in predictions],
            "references": [asdict(value) for value in references],
            "matches": [asdict(value) for value in matches],
            "unmatched_predictions": unmatched_predictions, "unmatched_references": unmatched_references,
        })
        all_matches.extend(matches)
        for prediction in predictions:
            predicted_by_color[prediction.color] += 1
        for reference in references:
            reference_by_color[reference.color] += 1
        for match in matches:
            matches_by_color[predictions[match.detection].color].append(match)
        for status in excluded.values():
            excluded_counts[status] += 1
        print(f"Seed {seed}, {width}x{height}, gain {gain:.2f}, TP {metrics.tp}, FP {metrics.fp}, FN {metrics.fn}")

    report = {
        "protocol": {
            "tuning_seeds": TUNING_SEEDS, "held_out_seeds": BENCHMARK_SEEDS,
            "resolutions": RESOLUTIONS, "brightness_gains": BRIGHTNESS, "settling_steps": 180,
            "mode": "DIRECT", "opencv": cv2.__version__, "minimum_iou": MIN_IOU,
            "matching": "Same color, descending IoU, one-to-one; ties use prediction and reference indices.",
            "visibility": "Any visible mask pixel. A zero-pixel object is fully occluded if its center projects in view, otherwise out of view.",
            "timing": "Wall time of detector.detect alone. Rendering, brightness adjustment and evaluation excluded.",
        },
        "summary": {
            "scenes": len(trials),
            **asdict(detection_metrics(sum(predicted_by_color.values()), sum(reference_by_color.values()), all_matches)),
            "mean_detection_ms": statistics.mean(trial["detection_ms"] for trial in trials),
            "excluded": excluded_counts,
            "per_color": {
                color: asdict(detection_metrics(predicted_by_color[color], reference_by_color[color], matches_by_color[color]))
                for color in COLORS
            },
        },
        "trials": trials,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(report["summary"], indent=2))
    print(f"Saved benchmark to {output.resolve()}")
    return report
