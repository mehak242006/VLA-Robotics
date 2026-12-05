"""Offline calibrated simulation rendering and labels."""
from collections import Counter
from dataclasses import replace
from pathlib import Path
import shutil

import cv2
import numpy as np
import pybullet as p

from perception.camera import CameraConfig, RGBDCamera, depth_buffer_to_meters
from simulation.environments import assets, create_environment, list_environments
from .common import BUDGET, dump, fingerprint, protected, split, write_records


GEOMETRY = {"cube": "cube", "package": "cuboid", "notebook": "thin_cuboid",
            "bottle": "tapered_cylinder", "container": "cylinder",
            "apple": "irregular_round", "mug": "irregular_mesh"}
COLORS = {"bottle_blue": "blue", "bottle_yellow": "yellow", "bottle_green": "green",
          "apple_red": "red", "mug_red": "red", "mug_ycb": "white", "container_red": "red",
          "container_yellow": "yellow", "package_blue": "blue", "package_cardboard": "brown",
          "notebook_blue": "blue", "notebook_green": "green"}


def image(path, value):
    if not cv2.imwrite(str(path), value):
        raise OSError(f"Unable to write {path}")


def capture(scene, folder, view, *, camera_shift=None, light_scale=1.0):
    rng = np.random.default_rng(scene.seed * 11 + view)
    config = CameraConfig(**scene.config["rgbd_camera"])
    shift = rng.uniform(-.08, .08, 3) if camera_shift is None else camera_shift
    config = replace(config, width=320, height=240,
                     position=tuple(np.array(config.position) + shift))
    with RGBDCamera(scene, config) as camera:
        view_matrix, projection = camera.render_matrices
        _, _, rgba, depth, segmentation = p.getCameraImage(
            config.width, config.height, view_matrix, projection, renderer=p.ER_TINY_RENDERER,
            lightDirection=rng.uniform(.25, 1., 3).tolist(), shadow=view % 2,
            flags=p.ER_SEGMENTATION_MASK_OBJECT_AND_LINKINDEX, physicsClientId=scene.client_id)
        calibration = camera.calibration
    shape = (config.height, config.width)
    rgb = np.asarray(rgba, np.uint8).reshape((*shape, 4))[:, :, :3]
    if light_scale != 1.0:
        rgb = np.clip(rgb.astype(np.float32)*light_scale,0,255).astype(np.uint8)
    metric = depth_buffer_to_meters(np.asarray(depth).reshape(shape), config.near, config.far)
    segmentation = np.asarray(segmentation).reshape(shape)
    regime = ("clean", "noisy", "dropout")[view % 3]
    if regime == "noisy":
        metric += rng.normal(0, .002, metric.shape).astype(np.float32)
    elif regime == "dropout":
        metric[rng.random(metric.shape) < .15] = np.nan
    good = np.isfinite(metric) & (metric >= config.near) & (metric < config.far)
    depth_mm = np.where(good, np.rint(np.nan_to_num(metric) * 1000), 0).astype(np.uint16)
    instance = np.zeros(metric.shape, np.uint16)
    objects = []
    env = scene.spec.identifier
    known = assets()
    for number, (asset, body) in enumerate(sorted((scene.block_ids | scene.asset_ids).items()), 1):
        label = known.get(asset)
        category = label.category if label else "cube"
        pixels = (segmentation >= 0) & ((segmentation & 0xffffff) == body)
        instance[pixels] = number
        y, x = np.nonzero(pixels)
        center, rotation = p.getBasePositionAndOrientation(body, physicsClientId=scene.client_id)
        objects.append({"instance": number, "asset": f"{env}/{asset}", "category": category,
                        "geometry": GEOMETRY.get(category, "unmodeled"),
                        "color": COLORS.get(asset, asset if asset in {"red","blue","yellow","green"} else None),
                        "bbox_xyxy": [int(x.min()), int(y.min()), int(x.max()+1), int(y.max()+1)] if len(x) else None,
                        "visible_pixels": len(x), "center_world_m": center,
                        "dimensions_m": label.dimensions_m if label else (.05,) * 3,
                        "quaternion_xyzw": rotation, "asset_license": label.license if label else "repository terms"})
    paths = {"rgb": folder / "rgb.png", "depth": folder / "depth.png", "mask": folder / "instances.png"}
    folder.mkdir(parents=True, exist_ok=True)
    image(paths["rgb"], cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    image(paths["depth"], depth_mm)
    image(paths["mask"], instance)
    i = calibration.intrinsics
    return {"shape_hw": list(metric.shape), "intrinsics": [i.fx, i.fy, i.cx, i.cy],
            "camera_to_world": calibration.extrinsics.camera_to_world.tolist(),
            "camera_position": config.position, "camera_target": config.target,
            "depth_valid_fraction": float(good.mean()), "depth_regime": regime,
            "depth_encoding": "uint16 optical Z millimetres; 0 invalid",
            "objects": objects, "provenance": "PyBullet TinyRenderer segmentation and simulator physical poses",
            "sha256": {key: fingerprint(path) for key, path in paths.items()}}


def generate(root, layouts, views):
    if not 1 <= layouts <= 1000 or not 1 <= views <= 6:
        raise ValueError("Expected 1–1000 layouts per environment and 1–6 views")
    historical = set(protected()["seeds"])
    predicted = layouts * len(list_environments()) * views * 450_000
    used = sum(path.stat().st_size for path in root.rglob("*") if path.is_file())
    if used + predicted > BUDGET or shutil.disk_usage(root.parent).free < predicted:
        raise OSError("Generation exceeds the provisional storage budget")
    def rows():
        for index, env in enumerate(list_environments()):
            for layout in range(layouts):
                seed = 100_000 + 10_000 * index + layout
                if seed in historical:
                    raise ValueError(f"Protected layout seed {seed}")
                group = f"{env}-{seed}"
                pending = []
                for view in range(views):
                    identifier = f"{group}-{view}"
                    folder = root / "vision" / identifier
                    metadata = folder / "record.json"
                    if metadata.is_file():
                        import json
                        yield json.loads(metadata.read_text(encoding="utf-8"))
                    else:
                        pending.append((view,identifier,folder,metadata))
                if pending:
                    with create_environment(env, seed=seed) as scene:
                        scene.step(90)
                        for view, identifier, folder, metadata in pending:
                            row = capture(scene, folder, view)
                            row.update(id=identifier, group=group, split=split(group), seed=seed,
                                       environment=env, frame="world", path=folder.relative_to(root).as_posix())
                            dump(metadata, row)
                            yield row
    write_records(root / "vision.jsonl", rows())
