"""Isolated tabletop fixtures for pretrained detector evaluation."""

import random
from dataclasses import dataclass

import pybullet as bullet

from simulation import SimulationEnvironment


@dataclass(frozen=True)
class SceneObject:
    """Fixture metadata available to evaluation code only."""

    body: int
    category: str
    color: str


def build_scene(scene: SimulationEnvironment, cohort: str, seed: int) -> tuple[SceneObject, ...]:
    """Keep default blocks or replace them with reproducible novel fixtures."""
    if cohort == "layouts":
        scene.config["blocks"]["position_jitter"] = 0.055
        scene.reset()
    if cohort not in {"novel", "novel_colors"}:
        return tuple(SceneObject(body, "cube", color) for color, body in scene.block_ids.items())

    client = scene.client_id
    for body in scene.block_ids.values():
        bullet.removeBody(body, physicsClientId=client)
    scene.block_ids.clear()
    rng = random.Random(seed)
    locations = [(0.02, -0.23), (0.26, -0.23), (0.02, 0.22), (0.26, 0.22)]
    rng.shuffle(locations)
    colors = (
        ("red", (0.90, 0.08, 0.08, 1)), ("green", (0.10, 0.72, 0.20, 1)),
        ("blue", (0.10, 0.32, 0.95, 1)), ("yellow", (0.98, 0.80, 0.06, 1)),
    )
    if cohort == "novel_colors":
        colors = (("orange", (0.96, 0.40, 0.04, 1)), ("purple", (0.56, 0.12, 0.70, 1)), *colors[2:])
    objects = []
    for index, (category, (x, y), (color, rgba)) in enumerate(zip(
        ("cube", "cuboid", "cylinder", "sphere"), locations, colors,
    )):
        side = rng.uniform(0.045, 0.075) if cohort == "novel_colors" else 0.065
        height = side
        if category in {"cube", "cuboid"}:
            scale = (1, 1, 1) if category == "cube" else (1.45, 0.75, 0.70)
            shape = bullet.GEOM_BOX
            parameters = {"halfExtents": [side * value / 2 for value in scale]}
            height = side * scale[2]
        else:
            shape = bullet.GEOM_CYLINDER if category == "cylinder" else bullet.GEOM_SPHERE
            parameters = {"radius": side / 2}
        visual_parameters = dict(parameters)
        if category == "cylinder":
            parameters["height"] = height
            visual_parameters["length"] = height
        visual = bullet.createVisualShape(shape, rgbaColor=rgba, physicsClientId=client, **visual_parameters)
        collision = bullet.createCollisionShape(shape, physicsClientId=client, **parameters)
        body = bullet.createMultiBody(
            baseMass=0.05, baseCollisionShapeIndex=collision, baseVisualShapeIndex=visual,
            basePosition=(x+rng.uniform(-0.025, 0.025), y+rng.uniform(-0.025, 0.025), scene.table_height+height/2),
            physicsClientId=client,
        )
        objects.append(SceneObject(body, category, color))
    return tuple(objects)
