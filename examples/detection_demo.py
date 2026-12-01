"""Detect colored tabletop blocks in one simulated RGB frame."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from perception import CameraConfig, RGBDCamera
from perception.detector import Detection, HSVBlockDetector
from perception.visualization import annotate, detection_masks, save_png
from simulation import SimulationEnvironment


def export_detection(detection: Detection) -> dict:
    """Encode the cropped foreground mask as half-open runs in row-major order."""
    flattened = detection.mask.ravel()
    edges = np.flatnonzero(np.diff(flattened, prepend=False, append=False))
    runs = edges.reshape(-1, 2).tolist()
    return {
        **detection.record(),
        "mask": {"encoding": "row_major_foreground_runs", "shape": detection.mask.shape, "runs": runs},
    }


def main() -> None:
    """Capture RGB, write detection outputs, or run the held-out benchmark."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--direct", action="store_true", help="Run without a window")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--width", type=int)
    parser.add_argument("--height", type=int)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs") / "detection")
    parser.add_argument("--masks", action="store_true", help="Export accepted per-color masks")
    parser.add_argument("--benchmark", action="store_true", help="Run the 24-scene DIRECT evaluation")
    args = parser.parse_args()
    try:
        detector = HSVBlockDetector()
        if args.benchmark:
            from .detection_evaluation import run_benchmark

            run_benchmark(detector)
            return

        with SimulationEnvironment(gui=not args.direct, seed=args.seed) as scene:
            defaults = CameraConfig(**scene.config["rgbd_camera"])
            config = replace(
                defaults, width=defaults.width if args.width is None else args.width,
                height=defaults.height if args.height is None else args.height,
            )
            scene.step(180)
            with RGBDCamera(scene, config) as camera:
                frame = camera.capture()
            seed = scene.seed

        detections = detector.detect(frame.rgb, frame_id=frame.frame_id)
        output = args.output_dir
        output.mkdir(parents=True, exist_ok=True)
        save_png(output / "rgb.png", frame.rgb)
        save_png(output / "annotated.png", annotate(frame.rgb, detections))
        if args.masks:
            for color, mask in detection_masks(frame.rgb.shape[:2], detections).items():
                save_png(output / f"mask_{color}.png", mask)
        report = {
            "seed": seed, "frame_id": frame.frame_id, "simulation_time_s": frame.simulation_time,
            "width": frame.width, "height": frame.height, "bbox_format": "xyxy_half_open",
            "detections": [export_detection(item) for item in detections],
        }
        (output / "detections.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps([item.record() for item in detections], indent=2))
        print(f"Saved detection outputs to {output.resolve()}")
    except (ValueError, OSError) as error:
        parser.exit(1, f"{error}\n")
    except KeyboardInterrupt:
        parser.exit(130)


if __name__ == "__main__":
    main()
