"""Benchmark frozen classical, neural and hybrid modes on identical frames."""

import json
import math
import platform
import statistics
import time
from collections import Counter
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import pybullet as bullet

from perception import CameraConfig, RGBDCamera
from perception.detector import Detection, HSVBlockDetector
from perception.localizer import RGBDLocalizer
from perception.neural_detector import NeuralDetector, NeuralRegionAdapter
from simulation import SimulationEnvironment

from .detection_evaluation import box_iou
from .neural_scenes import SceneObject, build_scene


ROOT = Path(__file__).resolve().parents[1]
COHORTS = ("default", "layouts", "brightness", "partial", "novel", "novel_colors")
TUNING_SEEDS = (7, 17, 42)
IOU_THRESHOLD = 0.50


@dataclass(frozen=True)
class Reference:
    """Visible reference geometry and evaluation-only labels."""

    category: str
    color: str
    box: tuple[int, int, int, int]
    center: tuple[float, float, float]


def references(scene, camera, objects: tuple[SceneObject, ...], visible: np.ndarray) -> tuple[list[Reference], list[dict]]:
    """Render masks separately and compare only visible image regions."""
    view, projection = camera.render_matrices
    w, h, _, _, labels = bullet.getCameraImage(
        camera.config.width, camera.config.height, view, projection,
        renderer=bullet.ER_TINY_RENDERER, flags=bullet.ER_SEGMENTATION_MASK_OBJECT_AND_LINKINDEX,
        physicsClientId=scene.client_id,
    )
    segmentation = np.asarray(labels).reshape(h, w)
    found, excluded = [], []
    for obj in objects:
        rows, cols = np.nonzero((segmentation == obj.body) & visible)
        if len(cols) == 0:
            excluded.append({"category": obj.category, "color": obj.color, "reason": "no_visible_pixels"})
            continue
        center, _ = bullet.getBasePositionAndOrientation(obj.body, physicsClientId=scene.client_id)
        found.append(Reference(obj.category, obj.color,
                               (int(cols.min()), int(rows.min()), int(cols.max())+1, int(rows.max())+1), center))
    return found, excluded


def score(predictions: tuple[Detection, ...], refs: list[Reference], mode: str, spatial: tuple) -> dict:
    """Pair boxes without labels, then score class, color, and supported localization."""
    pairs = sorted(
        (-overlap, i, j) for i, pred in enumerate(predictions) for j, ref in enumerate(refs)
        if (overlap := box_iou(pred.bbox, ref.box)) >= IOU_THRESHOLD
    )
    used, matched = set(), set()
    out = []
    for neg, i, j in pairs:
        if i in used or j in matched:
            continue
        used.add(i)
        matched.add(j)
        prediction, ref = predictions[i], refs[j]
        semantic = None if mode == "classical" else (prediction.object_class == ref.category
                    or prediction.object_class == "block" and ref.category == "cube")
        localized = spatial[i] if spatial else None
        error = None
        failure = None
        if ref.category == "cube" and mode != "neural":
            if localized is not None and localized.success:
                error = math.dist(localized.center_world_m, ref.center)
            else:
                failure = localized.failure_reason if localized is not None else "unsupported_or_no_foreground"
        out.append({
            "prediction": i, "reference": j, "iou": -neg, "category": ref.category,
            "semantic_correct": semantic, "color_correct": None if mode == "neural" else prediction.color == ref.color,
            "center_error_m": error, "localization_failure": failure,
        })
    return {
        "tp": len(out), "fp": len(predictions)-len(used), "fn": len(refs)-len(matched),
        "matches": out, "unmatched_predictions": sorted(set(range(len(predictions)))-used),
        "unmatched_references": sorted(set(range(len(refs)))-matched),
        "reference_categories": [r.category for r in refs],
    }


def summarize(rows: list[dict]) -> dict:
    """Aggregate box metrics and matched attribute/geometry measurements."""
    tp, fp, fn = (sum(row[key] for row in rows) for key in ("tp", "fp", "fn"))
    matches = [match for row in rows for match in row["matches"]]
    semantic = [m["semantic_correct"] for m in matches if m["semantic_correct"] is not None]
    colors = [m["color_correct"] for m in matches if m["color_correct"] is not None]
    errors = [m["center_error_m"] for m in matches if m["center_error_m"] is not None]
    category_refs = Counter(category for row in rows for category in row["reference_categories"])
    category_hits = Counter(m["category"] for m in matches)
    category_correct = Counter(m["category"] for m in matches if m["semantic_correct"])
    return {
        "tp": tp, "fp": fp, "fn": fn, "precision": tp/(tp+fp) if tp+fp else 0,
        "recall": tp/(tp+fn) if tp+fn else 0, "f1": 2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0,
        "mean_iou": statistics.mean(m["iou"] for m in matches) if matches else None,
        "semantic_accuracy_on_matches": statistics.mean(semantic) if semantic else None,
        "color_accuracy_on_matches": statistics.mean(colors) if colors else None,
        "localized_cubes": len(errors), "visible_cubes": category_refs["cube"],
        "mean_center_error_m": statistics.mean(errors) if errors else None,
        "max_center_error_m": max(errors) if errors else None,
        "failure_categories": {
            "unmatched_reference": fn, "unmatched_prediction": fp,
            "wrong_semantics": sum(not value for value in semantic),
            "wrong_or_unknown_color": sum(not value for value in colors),
            **Counter(m["localization_failure"] for m in matches if m["localization_failure"]),
        },
        "categories": {
            cat: {"visible": n, "matched": category_hits[cat],
                  "semantic_correct": category_correct[cat] if semantic else None}
            for cat, n in sorted(category_refs.items())
        },
        "mean_inference_ms": statistics.mean(row["inference_ms"] for row in rows),
        "mean_end_to_end_ms": statistics.mean(row["end_to_end_ms"] for row in rows),
    }


def benchmark(neural: NeuralDetector, initialization_ms: float, output: Path = ROOT / "benchmarks" / "phase4d.json") -> dict:
    """Evaluate 36 held-out renderings separately from development seeds."""
    classical, localizer = HSVBlockDetector(), RGBDLocalizer()
    adapter = NeuralRegionAdapter(neural.config, localizer)
    trials = []
    for group, cohort in enumerate(COHORTS):
        for index in range(6):
            seed = 400 + 6*group + index
            with SimulationEnvironment(seed=seed) as scene:
                objects = build_scene(scene, cohort, seed)
                scene.step(180)
                width, height = ((640, 480), (480, 360), (800, 600))[index % 3]
                config = replace(CameraConfig(**scene.config["rgbd_camera"]), width=width, height=height)
                with RGBDCamera(scene, config) as camera:
                    frame = camera.capture()
                    visible = np.ones(frame.depth_m.shape, dtype=bool)
                    if cohort == "partial":
                        visible[:, round(width*.472):round(width*.489)] = False
                        rgb = frame.rgb.copy()
                        rgb[~visible] = 96
                        frame = replace(frame, rgb=rgb, depth_m=np.where(visible, frame.depth_m, np.nan))
                    if cohort == "brightness":
                        gain = (0.55, 0.75, 1.25)[index % 3]
                        frame = replace(frame, rgb=np.rint(np.clip(frame.rgb.astype(np.float32)*gain, 0, 255)).astype(np.uint8))
                    refs, excluded = references(scene, camera, objects, visible)

            start = time.perf_counter_ns()
            base = classical.detect(frame.rgb, frame_id=frame.frame_id)
            base_mid = time.perf_counter_ns()
            base_spatial = localizer.localize(frame, base)
            base_end = time.perf_counter_ns()
            start_nn = time.perf_counter_ns()
            raw = neural.detect(frame.rgb, frame_id=frame.frame_id)
            nn_mid = time.perf_counter_ns()
            refined = adapter.refine(frame, raw)
            hybrid_end = time.perf_counter_ns()
            modes = {}
            for name, detections, estimates, inference, total in (
                ("classical", base, base_spatial, base_mid-start, base_end-start),
                ("neural", raw, (), nn_mid-start_nn, nn_mid-start_nn),
                ("hybrid", tuple(r.detection for r in refined), tuple(r.localization for r in refined),
                 nn_mid-start_nn, hybrid_end-start_nn),
            ):
                modes[name] = {
                    **score(detections, refs, name, estimates),
                    "inference_ms": inference/1e6, "end_to_end_ms": total/1e6,
                    "predictions": [d.record() for d in detections],
                }
            modes["hybrid"]["spatial"] = [r.record() for r in refined]
            trials.append({"seed": seed, "cohort": cohort, "width": width, "height": height,
                           "references": [asdict(r) for r in refs], "excluded": excluded, "modes": modes})
            print(seed, cohort, {name: (m["tp"], m["fp"], m["fn"]) for name, m in modes.items()}, flush=True)
    report = {
        "protocol": {
            "development_seeds": TUNING_SEEDS, "cohorts": COHORTS, "matching_iou": IOU_THRESHOLD,
            "matching": "Greedy highest IoU one-to-one across labels. Semantic correctness scored after matching.",
            "visibility": "Any visible segmentation pixel after deterministic partial mask.",
            "timing": "Perception from captured frame; neural-only excludes optional attributes and localization.",
            "config": asdict(neural.config), "device": neural.device, "torch": neural._torch.__version__,
            "hardware": {"platform": platform.platform(), "processor": platform.processor(),
                         "logical_processors": __import__("os").cpu_count(), "cuda": neural._torch.cuda.is_available()},
            "model_initialization_ms": initialization_ms, "detector_weight_bytes": neural.weights.stat().st_size,
        },
        "summary": {
            name: {
                "overall": summarize([t["modes"][name] for t in trials]),
                "cohorts": {group: summarize([t["modes"][name] for t in trials if t["cohort"] == group])
                            for group in COHORTS},
            } for name in ("classical", "neural", "hybrid")
        },
        "trials": trials,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    return report
