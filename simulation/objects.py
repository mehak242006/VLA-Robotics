"""Create rigid bodies for the manipulation scene."""

import pybullet as bullet


BLOCK_COLORS = {
    "red": (0.90, 0.08, 0.08, 1.0),
    "green": (0.10, 0.72, 0.20, 1.0),
    "blue": (0.10, 0.32, 0.95, 1.0),
    "yellow": (0.98, 0.80, 0.06, 1.0),
}


def create_box(
    client_id: int,
    size: tuple[float, float, float],
    position: tuple[float, float, float],
    color: tuple[float, float, float, float],
    mass: float,
) -> int:
    """Create a box with matching collision and visual geometry."""
    half_extents = [length / 2 for length in size]
    collision = bullet.createCollisionShape(
        bullet.GEOM_BOX, halfExtents=half_extents, physicsClientId=client_id
    )
    visual = bullet.createVisualShape(
        bullet.GEOM_BOX, halfExtents=half_extents, rgbaColor=color,
        physicsClientId=client_id,
    )
    return bullet.createMultiBody(
        baseMass=mass,
        baseCollisionShapeIndex=collision,
        baseVisualShapeIndex=visual,
        basePosition=position,
        physicsClientId=client_id,
    )
