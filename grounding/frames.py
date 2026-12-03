"""Rigid transforms and robot-relative axes."""
from dataclasses import dataclass
import numpy as np

Point3 = tuple[float, float, float]

AXES = {"forward": (1,0,0), "backward": (-1,0,0), "left": (0,1,0),
        "right": (0,-1,0), "up": (0,0,1), "down": (0,0,-1)}

@dataclass(frozen=True)
class RobotFrame:
    """Pose of the robot base in world coordinates."""
    origin: Point3
    rotation: tuple[Point3, Point3, Point3] = ((1,0,0),(0,1,0),(0,0,1))

    def __post_init__(self):
        r = np.asarray(self.rotation)
        if r.shape != (3,3) or not np.allclose(r.T @ r, np.eye(3)) or not np.isclose(np.linalg.det(r),1):
            raise ValueError("Expected a proper rotation")
        if np.shape(self.origin) != (3,) or not np.isfinite(self.origin).all():
            raise ValueError("Expected a finite base origin")

    def from_world(self, point: Point3) -> Point3:
        """Express a world point in the robot base frame."""
        x, y, z = (np.asarray(point) - self.origin) @ np.asarray(self.rotation)
        return float(x), float(y), float(z)

    def to_world(self, point: Point3) -> Point3:
        """Express a base point in world coordinates."""
        x, y, z = np.asarray(self.rotation) @ point + self.origin
        return float(x), float(y), float(z)
