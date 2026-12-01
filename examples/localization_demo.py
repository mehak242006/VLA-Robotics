"""Localize tabletop blocks from a synchronized RGB-D frame."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

from perception import CameraConfig, RGBDCamera
from perception.detector import HSVBlockDetector
from perception.localizer import RGBDLocalizer
from perception.visualization import annotate, annotate_localizations, save_png, save_point_cloud
from simulation import SimulationEnvironment


def main() -> None:
    """Run localization, export observations, or score the held-out benchmark."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--direct", action="store_true", help="Run without a window")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--width", type=int)
    parser.add_argument("--height", type=int)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs") / "localization")
    parser.add_argument("--point-clouds", action="store_true", help="Export per-object PLY samples")
    parser.add_argument("--benchmark", action="store_true", help="Run the held-out DIRECT evaluation")
    args = parser.parse_args()
    try:
        detector, localizer = HSVBlockDetector(), RGBDLocalizer()
        if args.benchmark:
            from .localization_evaluation import run_benchmark

            run_benchmark(detector, localizer)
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
        estimates = localizer.localize(frame, detections)
        output = args.output_dir
        output.mkdir(parents=True, exist_ok=True)
        save_png(output / "rgb.png", frame.rgb)
        save_png(output / "detections.png", annotate(frame.rgb, detections))
        save_png(output / "annotated.png", annotate_localizations(frame, estimates))
        records = []
        for index, estimate in enumerate(estimates):
            record = estimate.record()
            if args.point_clouds and estimate.points_world_m is not None:
                filename = f"object_{index:02}_{estimate.color}.ply"
                save_point_cloud(output / filename, estimate.points_world_m)
                record["point_cloud_file"] = filename
            records.append(record)
        payload = {
            "seed": seed, "frame_id": frame.frame_id, "simulation_time_s": frame.simulation_time,
            "resolution": (frame.width, frame.height), "localizations": records,
        }
        report = json.dumps(payload, indent=2, allow_nan=False)
        (output / "localizations.json").write_text(report + "\n", encoding="utf-8")
        print(report)
        print(f"Saved localization outputs to {output.resolve()}")
    except (ValueError, OSError) as error:
        parser.exit(1, f"{error}\n")
    except KeyboardInterrupt:
        parser.exit(130)


if __name__ == "__main__":
    main()
