"""Reusable, execution-independent contracts for calibrated robotics data."""
from dataclasses import dataclass
from hashlib import sha256
from typing import Literal, Protocol

import numpy as np

from grounding.frames import Point3, RobotFrame
from perception.geometry import RGBDFrame

Frame = Literal["world", "robot_base", "camera_optical", "robot_hand", "grasp_target",
                "object_center", "destination_object", "tcp"]
Quaternion = tuple[float, float, float, float]


@dataclass(frozen=True)
class Observation:
    """Synchronized RGB8 and optical-Z depth (metres, invalid samples NaN/clip)."""
    episode_id: str
    rgbd: RGBDFrame
    base: RobotFrame
    clock: str = "simulation"
    time_unit: str = "s"
    fresh: bool = True

    @property
    def calibration_id(self) -> str:
        c = self.rgbd.calibration
        data = (c.intrinsics, c.near, c.far, c.extrinsics.world_to_camera.tolist(), self.base)
        return sha256(repr(data).encode()).hexdigest()[:16]

    def metadata(self) -> dict:
        """Serialize calibration and synchronization metadata without pixel buffers."""
        c = self.rgbd.calibration
        return {
            "episode_id": self.episode_id, "frame_id": self.rgbd.frame_id,
            "timestamp": self.rgbd.simulation_time, "time_unit": self.time_unit, "clock": self.clock,
            "fresh": self.fresh, "calibration_id": self.calibration_id,
            "rgb_encoding": "RGB uint8 HWC", "depth_encoding": "float optical Z metres",
            "invalid_depth": "NaN or outside [near, far)", "optical_axes": ["right", "down", "forward"],
            "image_size_px": [c.intrinsics.width, c.intrinsics.height],
            "intrinsic_matrix": c.intrinsics.matrix.tolist(),
            "T_world_camera_optical": c.extrinsics.camera_to_world.tolist(),
            "T_camera_optical_world": c.extrinsics.world_to_camera.tolist(),
            "T_world_robot_base": [list(row) + [origin] for row, origin in zip(self.base.rotation, self.base.origin)]
                                  + [[0, 0, 0, 1]],
            "depth_range_m": [c.near, c.far],
        }

    def error(self) -> str | None:
        f = self.rgbd
        if not self.fresh:
            return "stale_observation"
        if not self.episode_id or f.frame_id < 0 or not np.isfinite(f.simulation_time) or f.simulation_time < 0:
            return "invalid_observation"
        c = f.calibration
        i = c.intrinsics
        a, b = c.extrinsics.world_to_camera, c.extrinsics.camera_to_world
        if (f.rgb.shape != (i.height, i.width, 3) or f.rgb.dtype != np.uint8
                or f.depth_m.shape != (i.height, i.width) or not np.issubdtype(f.depth_m.dtype, np.floating)
                or i.width <= 0 or i.height <= 0
                or not np.isfinite((i.fx, i.fy, i.cx, i.cy, c.near, c.far)).all()
                or min(i.fx, i.fy, c.near) <= 0 or c.far <= c.near
                or a.shape != (4, 4) or b.shape != (4, 4)
                or not np.isfinite(a).all() or not np.isfinite(b).all()
                or not np.allclose(a @ b, np.eye(4), atol=1e-6)
                or not np.allclose(a[3], (0, 0, 0, 1))
                or not np.allclose(a[:3, :3].T @ a[:3, :3], np.eye(3), atol=1e-6)
                or not np.isclose(np.linalg.det(a[:3, :3]), 1)):
            return "invalid_calibration"
        return None


@dataclass(frozen=True)
class Pose:
    """T_reference_subject, mapping subject coordinates into the reference frame."""
    subject: Frame
    reference: Frame
    position_m: Point3
    orientation_xyzw: Quaternion | None = None
    orientation_source: Literal["observed", "preserved", "assumed", "unspecified"] = "unspecified"
    timestamp_s: float | None = None
    uncertainty_m: float | None = None

    def __post_init__(self) -> None:
        if len(self.position_m) != 3 or not np.isfinite(self.position_m).all():
            raise ValueError("Expected finite XYZ metres")
        if self.timestamp_s is not None and not np.isfinite(self.timestamp_s):
            raise ValueError("Invalid pose timestamp")
        if self.uncertainty_m is not None and (not np.isfinite(self.uncertainty_m) or self.uncertainty_m < 0):
            raise ValueError("Invalid pose uncertainty")
        if self.orientation_xyzw is not None:
            q = np.asarray(self.orientation_xyzw, dtype=float)
            norm = np.linalg.norm(q)
            if q.shape != (4,) or not np.isfinite(norm) or norm == 0:
                raise ValueError("Expected a nonzero finite XYZW quaternion")
            object.__setattr__(self, "orientation_xyzw", tuple(map(float, q / norm)))


@dataclass(frozen=True)
class AbsoluteCartesian:
    """An absolute end-effector, grasp-target or TCP pose for a named embodiment."""
    embodiment: str
    target: Pose


@dataclass(frozen=True)
class RelativeCartesian:
    """XYZ delta metres and rotation-vector delta radians in the declared frame."""
    embodiment: str
    reference: Frame
    subject: Literal["robot_hand", "grasp_target", "tcp"]
    translation_m: Point3
    rotation_vector_rad: Point3


@dataclass(frozen=True)
class JointAction:
    embodiment: str
    joints: tuple[str, ...]
    semantics: Literal["absolute", "delta", "velocity"]
    values_rad_or_rad_s: tuple[float, ...]


@dataclass(frozen=True)
class GripperAction:
    embodiment: str
    semantics: Literal["width_m", "open", "close", "suction_on", "suction_off"]
    width_m: float | None = None


class DatasetAdapter(Protocol):
    """Convert verified source fields. Unsupported semantics may raise ValueError."""
    def observation(self, source: object) -> Observation: ...
    def actions(self, source: object) -> tuple[AbsoluteCartesian | RelativeCartesian | JointAction | GripperAction, ...]: ...
