"""Run classical, neural or hybrid tabletop perception without controlling the robot."""

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

from perception import RGBDCamera
from perception.detector import HSVBlockDetector
from perception.localizer import RGBDLocalizer
from perception.neural_detector import NeuralConfig, NeuralDetector, NeuralDetectorError, NeuralRegionAdapter
from perception.visualization import annotate, save_png
from simulation import SimulationEnvironment

from .neural_scenes import build_scene


def main() -> None:
    """Capture RGB-D and report native boxes, attributes and supported spatial estimates."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--direct", action="store_true")
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--vocabulary", nargs="+", help="Text prompts, with multiword prompts quoted")
    parser.add_argument("--model", help="Path to a trusted local YOLO-World checkpoint")
    parser.add_argument("--confidence", type=float)
    parser.add_argument("--mode", choices=("classical", "neural", "hybrid"), default="hybrid")
    parser.add_argument("--novel", action="store_true", help="Use the mixed primitive scene")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/neural-detection"))
    parser.add_argument("--benchmark", action="store_true", help="Run the fixed 36-scene comparison")
    args = parser.parse_args()
    try:
        config = NeuralConfig.load()
        overrides = dict(device=args.device, prompts=args.vocabulary, weights=args.model, confidence=args.confidence)
        if args.benchmark and any(overrides[key] is not None for key in ("prompts", "weights", "confidence")):
            parser.error("The benchmark uses the frozen model, vocabulary and threshold")
        config = replace(config, **{key: value for key, value in overrides.items() if value is not None})
        start = time.perf_counter_ns()
        detector = NeuralDetector(config) if args.benchmark or args.mode != "classical" else HSVBlockDetector()
        initialization_ms = (time.perf_counter_ns()-start)/1e6
        if args.benchmark:
            from .neural_evaluation import benchmark

            benchmark(detector, initialization_ms)
            return
        with SimulationEnvironment(gui=not args.direct, seed=args.seed) as scene:
            if args.novel:
                build_scene(scene, "novel_colors", args.seed)
            scene.step(180)
            with RGBDCamera(scene) as camera:
                frame = camera.capture()

        raw = detector.detect(frame.rgb, frame_id=frame.frame_id)
        displayed = raw
        if args.mode == "hybrid":
            spatial = NeuralRegionAdapter(config).refine(frame, raw)
            displayed = tuple(entry.detection for entry in spatial)
            results = [entry.record() for entry in spatial]
        elif args.mode == "classical":
            if args.novel:
                results = [{**entry.record(), "localization_failure": "unknown_geometry"} for entry in raw]
            else:
                results = [entry.record() for entry in RGBDLocalizer().localize(frame, raw)]
        else:
            results = [entry.record() for entry in raw]
        labels = [
            f"{d.object_class} {d.confidence:.2f} {d.color}" if d.confidence is not None else f"{d.color} block"
            for d in displayed
        ]
        payload = {
            "mode": args.mode, "seed": args.seed, "frame_id": frame.frame_id, "device": getattr(detector, "device", "cpu"),
            "initialization_ms": initialization_ms, "native_observations": [d.record() for d in raw], "results": results,
        }
        args.output_dir.mkdir(parents=True, exist_ok=True)
        save_png(args.output_dir/"rgb.png", frame.rgb)
        save_png(args.output_dir/"annotated.png", annotate(frame.rgb, displayed, labels=labels))
        report = json.dumps(payload, indent=2, allow_nan=False)
        (args.output_dir/"detections.json").write_text(report+"\n", encoding="utf-8")
        print(report)
    except (ValueError, OSError, NeuralDetectorError) as error:
        parser.exit(1, f"{error}\n")
    except KeyboardInterrupt:
        parser.exit(130)


if __name__ == "__main__":
    main()
