"""Capture, save and optionally validate a calibrated tabletop RGB-D frame."""

import argparse
import json
import math
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pybullet as bullet
from PIL import Image

from perception import CameraConfig, RGBDCamera, RGBDFrame
from simulation import SimulationEnvironment
from simulation.objects import BLOCK_COLORS


def verify_calibration(
    scene: SimulationEnvironment, frame: RGBDFrame, config: CameraConfig,
) -> dict[str, float | int]:
    """Compare camera measurements with independent pinhole rays and collision geometry."""
    calibration = frame.calibration
    eye = np.asarray(config.position)
    forward = np.asarray(config.target) - eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, config.up)
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    focal = frame.height / (2 * math.tan(math.radians(config.vertical_fov) / 2))
    center = np.array((frame.width / 2, frame.height / 2 - 1))

    references = [
        (scene.table_id, np.array((x, y, scene.table_height)), None)
        for x, y in ((0.15, 0.0), (0.42, -0.30), (0.42, 0.30))
    ]
    half_size = scene.config["blocks"]["size"] / 2
    for name, body in scene.block_ids.items():
        position, orientation = bullet.getBasePositionAndOrientation(body, physicsClientId=scene.client_id)
        top_normal = np.asarray(bullet.getMatrixFromQuaternion(orientation)).reshape(3, 3)[:, 2]
        references.append((body, np.asarray(position) + half_size * top_normal, BLOCK_COLORS[name][:3]))

    projection_errors = []
    round_trip_errors = []
    depth_errors = []
    tabletop_errors = []
    block_errors = []
    surface_errors = []
    color_errors = []
    for body, point, expected_rgb in references:
        world_delta = point - eye
        z = float(forward @ world_delta)
        expected_uv = center + focal / z * np.array((right @ world_delta, down @ world_delta))
        uv = calibration.project_world(point)
        projection_errors.append(math.dist(uv, expected_uv))
        restored = calibration.camera_to_world(calibration.back_project(uv, z))
        round_trip_errors.append(math.dist(restored, point))

        u, v = np.rint(expected_uv).astype(int)
        offset_x, offset_y = (np.array((u, v)) - center) / focal
        ray = forward + offset_x * right + offset_y * down
        hit = bullet.rayTest(
            eye + config.near * ray, eye + config.far * ray, physicsClientId=scene.client_id,
        )[0]
        if hit[0] != body or hit[4][2] < 0.98:
            raise ValueError(f"Calibration reference at pixel {(int(u), int(v))} is occluded")
        observed = float(frame.depth_m[v, u])
        reference_depth = float(forward @ (np.asarray(hit[3]) - eye))
        error = abs(observed - reference_depth)
        depth_errors.append(error)
        reconstructed = calibration.camera_to_world(calibration.back_project((u, v), observed))
        surface_errors.append(math.dist(reconstructed, hit[3]))
        if expected_rgb is None:
            tabletop_errors.append(error)
        else:
            block_errors.append(error)
            # Compare only the known reference pixel; no mask or detector is used.
            sample = frame.rgb[v, u].astype(float)
            if not sample.max():
                raise ValueError("Expected a visible block color at the reference pixel")
            color_errors.append(float(np.max(abs(sample / sample.max() - expected_rgb / np.max(expected_rgb)))))

    extrinsics = calibration.extrinsics
    inverse_error = np.max(abs(extrinsics.camera_to_world @ extrinsics.world_to_camera - np.eye(4)))
    return {
        "surface_samples": len(references),
        "rgb_depth_alignment_samples": len(color_errors),
        "max_projection_error_px": max(projection_errors),
        "max_round_trip_error_m": max(round_trip_errors),
        "max_transform_inverse_residual": float(inverse_error),
        "max_optical_depth_error_m": max(depth_errors),
        "max_tabletop_depth_error_m": max(tabletop_errors),
        "max_block_depth_error_m": max(block_errors),
        "max_reconstructed_surface_error_m": max(surface_errors),
        "max_normalized_rgb_channel_error": max(color_errors),
    }


def save_frame(
    frame: RGBDFrame, config: CameraConfig, output: Path, *, seed: int,
    verification: dict[str, float | int] | None = None,
) -> None:
    """Export lossless RGB and depth plus a preview and calibration metadata."""
    output.mkdir(parents=True, exist_ok=True)
    Image.fromarray(frame.rgb).save(output / "rgb.png")
    np.save(output / "depth_m.npy", frame.depth_m, allow_pickle=False)
    valid = np.isfinite(frame.depth_m)
    preview = np.zeros(frame.depth_m.shape, dtype=np.uint8)
    statistics = None
    if valid.any():
        values = frame.depth_m[valid]
        low, high = float(values.min()), float(values.max())
        span = high - low
        preview[valid] = np.rint(255 - 254 * (values - low) / span).astype(np.uint8) if span else 255
        statistics = {"min_m": low, "max_m": high, "mean_m": float(values.mean(dtype=np.float64))}
    Image.fromarray(preview).save(output / "depth_preview.png")
    intrinsics = frame.calibration.intrinsics
    extrinsics = frame.calibration.extrinsics
    metadata = {
        "frame_id": frame.frame_id,
        "simulation_time_s": frame.simulation_time,
        "seed": seed,
        "camera": asdict(config),
        "intrinsics": {**asdict(intrinsics), "matrix": intrinsics.matrix.tolist()},
        "extrinsics": {
            "world_to_camera": extrinsics.world_to_camera.tolist(),
            "camera_to_world": extrinsics.camera_to_world.tolist(),
            "world_to_camera_rotation": extrinsics.rotation.tolist(),
            "world_to_camera_translation_m": extrinsics.translation.tolist(),
        },
        "coordinate_convention": "CV +X right, +Y down, +Z forward; pixel (u, v) means (column, row)",
        "depth": {
            "units": "m", "definition": "optical-axis Z", "invalid": "NaN",
            "valid_pixels": int(valid.sum()), "statistics": statistics,
        },
        "verification": verification,
    }
    (output / "calibration.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"RGB {frame.rgb.shape} {frame.rgb.dtype}")
    print(f"Raw depth {frame.depth_buffer.shape} {frame.depth_buffer.dtype}")
    print(f"Metric depth {frame.depth_m.shape} {frame.depth_m.dtype}")
    print(f"Valid depth pixels {int(valid.sum())}/{valid.size}, statistics {statistics}")
    print(f"Intrinsics\n{intrinsics.matrix}")
    print(f"World to camera\n{extrinsics.world_to_camera}")
    print(f"Camera to world\n{extrinsics.camera_to_world}")
    if verification is not None:
        print(json.dumps(verification, indent=2))
    print(f"Saved RGB-D outputs to {output.resolve()}")


def main() -> None:
    """Capture and save one frame from the default simulation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--direct", action="store_true", help="Run without a window")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--width", type=int)
    parser.add_argument("--height", type=int)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs") / "camera")
    parser.add_argument("--verify", action="store_true", help="Check visible default-scene reference surfaces")
    args = parser.parse_args()
    try:
        with SimulationEnvironment(gui=not args.direct, seed=args.seed) as scene:
            typed_config = CameraConfig(**scene.config["rgbd_camera"])
            config = replace(
                typed_config,
                width=typed_config.width if args.width is None else args.width,
                height=typed_config.height if args.height is None else args.height,
            )
            scene.step(180)
            with RGBDCamera(scene, config) as camera:
                frame = camera.capture()
                checks = verify_calibration(scene, frame, config) if args.verify else None
                save_frame(frame, config, args.output_dir, seed=scene.seed, verification=checks)
    except (ValueError, OSError) as error:
        parser.exit(1, f"{error}\n")
    except KeyboardInterrupt:
        parser.exit(130)


if __name__ == "__main__":
    main()
