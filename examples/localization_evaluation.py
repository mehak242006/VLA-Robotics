"""Score RGB-D localization against simulator references kept outside perception."""

import json
import math
import statistics
import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import pybullet as bullet

from perception import CameraConfig, RGBDCamera
from perception.detector import COLORS, Detection, ObjectDetector
from perception.geometry import RGBDFrame
from perception.localizer import LocalizationResult, Point, RGBDLocalizer
from simulation import SimulationEnvironment

from .detection_evaluation import MIN_IOU, RESOLUTIONS, Reference, match_detections, reference_render


OUTPUT = Path(__file__).resolve().parents[1] / "benchmarks" / "phase4c.json"
TUNING_SEEDS = (7, 17, 42)
HELD_OUT_SEEDS = tuple(range(200, 236))
VIEWS = (None, (0.58, -0.42, 1.65), (0.16, 0.75, 1.85))
LAYOUT_JITTER_M = 0.045


@dataclass(frozen=True)
class ObjectScore:
    """Score of one visible reference, including unsuccessful outcomes."""

    color: str
    status: str
    reason: str | None = None
    center_error_m: float | None = None
    horizontal_error_m: float | None = None
    vertical_error_m: float | None = None
    dimension_abs_errors_m: Point | None = None


def score_objects(
    detections: Sequence[Detection], results: Sequence[LocalizationResult],
    references: Sequence[Reference], truth: dict[str, tuple[Point, Point]],
) -> tuple[tuple[ObjectScore, ...], tuple[int, ...]]:
    """Associate by Phase 4B visible-box IoU, then score 3D estimates."""
    if len(detections) != len(results):
        raise ValueError("Each detection must have one localization result")
    matches = match_detections(detections, references)
    by_reference = {match.reference: match.detection for match in matches}
    scores = []
    for index, reference in enumerate(references):
        color = reference.color
        if index not in by_reference:
            scores.append(ObjectScore(color, "missed_detection"))
            continue
        result = results[by_reference[index]]
        if not result.success:
            scores.append(ObjectScore(color, "localization_failure", result.failure_reason))
            continue
        assert result.center_world_m is not None and result.dimensions_m is not None
        center, dimensions = truth[color]
        dx, dy, dz = (a - b for a, b in zip(result.center_world_m, center))
        sizes = tuple(abs(a - b) for a, b in zip(result.dimensions_m, dimensions))
        scores.append(ObjectScore(color, "localized", None, math.hypot(dx, dy, dz), math.hypot(dx, dy), abs(dz), sizes))
    unmatched = tuple(sorted(set(range(len(detections))) - set(by_reference.values())))
    return tuple(scores), unmatched


def summarize_scores(scores: Sequence[ObjectScore]) -> dict:
    """Aggregate errors over localized matches and coverage over all visible objects."""
    status = Counter(score.status for score in scores)
    failures = Counter(score.reason for score in scores if score.status == "localization_failure")
    errors = [score.center_error_m for score in scores if score.center_error_m is not None]
    horizontal = [score.horizontal_error_m for score in scores if score.horizontal_error_m is not None]
    vertical = [score.vertical_error_m for score in scores if score.vertical_error_m is not None]
    dimensions = [score.dimension_abs_errors_m for score in scores if score.dimension_abs_errors_m is not None]
    measured = None
    if errors:
        measured = {
            "center_mean_m": statistics.mean(errors),
            "center_median_m": statistics.median(errors),
            "center_rmse_m": math.sqrt(statistics.mean(v**2 for v in errors)),
            "center_max_m": max(errors),
            "horizontal_mean_m": statistics.mean(horizontal),
            "horizontal_max_m": max(horizontal),
            "vertical_abs_mean_m": statistics.mean(vertical),
            "vertical_abs_max_m": max(vertical),
            "dimension_mae_xyz_m": tuple(statistics.mean(axis) for axis in zip(*dimensions)),
        }
    total = len(scores)
    return {
        "visible_references": total, "localized": status["localized"],
        "missed_detections": status["missed_detection"], "localization_failures": status["localization_failure"],
        "success_rate": status["localized"] / total if total else 0.0,
        "coverage_within_mm": {
            str(mm): sum(error <= mm / 1000 for error in errors) / total if total else 0.0
            for mm in (5, 10, 20)
        },
        "failure_reasons": dict(failures), "matched_errors": measured,
    }


def _evaluate(
    frame: RGBDFrame, detector: ObjectDetector, localizer: RGBDLocalizer,
    references: Sequence[Reference], truth: dict[str, tuple[Point, Point]], excluded: dict[str, str],
) -> tuple[dict, tuple[ObjectScore, ...]]:
    detections = detector.detect(frame.rgb, frame_id=frame.frame_id)
    begin = time.perf_counter_ns()
    results = localizer.localize(frame, detections)
    wall_ms = (time.perf_counter_ns() - begin) / 1_000_000
    scores, unmatched = score_objects(detections, results, references, truth)
    return {
        "localization_ms": wall_ms, "excluded": excluded,
        "objects": [asdict(score) for score in scores],
        "references_2d": [asdict(reference) for reference in references],
        "truth_for_scoring": truth,
        "predictions": [result.record() for result in results],
        "unmatched_detections": unmatched,
    }, scores


def run_benchmark(detector: ObjectDetector, localizer: RGBDLocalizer, output: Path = OUTPUT) -> dict:
    """Evaluate clean observations and separately score controlled stress conditions."""
    names = ("clean", "noise_and_dropout", "heavy_dropout", "partial_visibility")
    trials: dict[str, list[dict]] = {name: [] for name in names}
    aggregate: dict[str, list[ObjectScore]] = {name: [] for name in names}

    for index, seed in enumerate(HELD_OUT_SEEDS):
        width, height = RESOLUTIONS[index % len(RESOLUTIONS)]
        viewpoint = (index // len(RESOLUTIONS)) % len(VIEWS)
        with SimulationEnvironment(seed=seed) as scene:
            scene.config["blocks"]["position_jitter"] = LAYOUT_JITTER_M
            scene.reset()
            scene.step(180)
            defaults = CameraConfig(**scene.config["rgbd_camera"])
            config = replace(defaults, width=width, height=height, position=VIEWS[viewpoint] or defaults.position)
            with RGBDCamera(scene, config) as camera:
                frame = camera.capture()
                references, excluded = reference_render(scene, camera)
                size = scene.config["blocks"]["size"]
                truth = {
                    color: (bullet.getBasePositionAndOrientation(body, physicsClientId=scene.client_id)[0], (size,) * 3)
                    for color, body in scene.block_ids.items()
                }

                def add_case(
                    name: str, observation: RGBDFrame, refs: Sequence[Reference],
                    omissions: dict[str, str], partial: int = 0,
                ) -> None:
                    trial, scores = _evaluate(observation, detector, localizer, refs, truth, omissions)
                    trials[name].append({
                        "seed": seed, "resolution": (width, height), "camera_position_m": config.position,
                        "partly_occluded_references": partial, **trial,
                    })
                    aggregate[name].extend(scores)

                add_case("clean", frame, references, excluded)
                if index < 9:
                    rng = np.random.default_rng(seed)
                    noise = rng.normal(0.0, 0.0015, frame.depth_m.shape)
                    invalid = rng.random(frame.depth_m.shape)
                    noisy = (frame.depth_m + noise).astype(np.float32)
                    noisy[invalid < 0.25] = np.nan
                    add_case("noise_and_dropout", replace(frame, depth_m=noisy), references, excluded)
                    sparse = np.where(invalid < 0.70, np.nan, frame.depth_m)
                    add_case("heavy_dropout", replace(frame, depth_m=sparse), references, excluded)
                if viewpoint == 0:
                    # A deterministic image-space obstruction; independent of block poses and masks.
                    visible = np.ones((height, width), dtype=bool)
                    visible[:, round(0.472 * width):round(0.489 * width)] = False
                    rgb = frame.rgb.copy()
                    rgb[~visible] = 96
                    depth = np.where(visible, frame.depth_m, np.nan)
                    obscured, omitted = reference_render(scene, camera, visible_region=visible)
                    original_areas = {reference.color: reference.area for reference in references}
                    partial = sum(ref.area < original_areas[ref.color] for ref in obscured)
                    add_case("partial_visibility", replace(frame, rgb=rgb, depth_m=depth), obscured, omitted, partial)
        print(f"Completed held-out seed {seed} at {width}x{height}, view {viewpoint}")

    summaries = {}
    for name in names:
        cases = trials[name]
        scores = aggregate[name]
        exclusions = Counter(reason for case in cases for reason in case["excluded"].values())
        summaries[name] = {
            "scenes": len(cases), "total_reference_objects": sum(len(case["truth_for_scoring"]) for case in cases),
            "excluded": {"fully_occluded": exclusions["fully_occluded"], "out_of_view": exclusions["out_of_view"]},
            "partly_occluded_references": sum(case["partly_occluded_references"] for case in cases),
            "unmatched_detections": sum(len(case["unmatched_detections"]) for case in cases),
            "mean_localization_ms": statistics.mean(case["localization_ms"] for case in cases),
            **summarize_scores(scores),
            "per_color": {color: summarize_scores([score for score in scores if score.color == color]) for color in COLORS},
        }

    report = {
        "protocol": {
            "mode": "DIRECT", "configuration": asdict(localizer.config), "settle_steps": 180,
            "tuning_seeds": TUNING_SEEDS, "held_out_seeds": HELD_OUT_SEEDS, "xy_layout_jitter_m": LAYOUT_JITTER_M,
            "resolutions": RESOLUTIONS, "camera_positions_m": VIEWS,
            "matching": f"One-to-one same-color greedy visible-box IoU >= {MIN_IOU}; excludes references with zero visible pixels.",
            "coverage": "Within-threshold counts divided by all visible references. Error statistics use successful matches.",
            "noise_and_dropout": "First nine scenes, 1.5 mm Gaussian optical-depth noise and 25% independent pixel dropout.",
            "heavy_dropout": "First nine scenes, 70% independent depth dropout.",
            "partial_visibility": "Default-view scenes with fixed normalized image column band [0.472, 0.489] obscured in RGB and depth.",
            "timing": "Wall time for localize() only; capture, detection and scoring excluded.",
        },
        "summary": summaries, "trials": trials,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({name: {k: v for k, v in data.items() if k != "per_color"} for name, data in summaries.items()}, indent=2))
    print(f"Saved benchmark to {output.resolve()}")
    return report
