"""Synchronized RGB-D capture and calibrated TinyRenderer geometry."""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Self

import numpy as np
import pybullet as bullet
from numpy.typing import ArrayLike, NDArray

from .geometry import CameraCalibration, CameraExtrinsics, CameraIntrinsics, RGBDFrame, _number, _vector

if TYPE_CHECKING:
    from simulation.environment import SimulationEnvironment


def _validate_clipping(near: float, far: float) -> tuple[float, float]:
    near, far = _number(near, "Near plane"), _number(far, "Far plane")
    if not 0 < near < far:
        raise ValueError("Clipping planes must satisfy 0 < near < far")
    if far > np.finfo(np.float32).max or not 0 < np.float32(near) < np.float32(far):
        raise ValueError("Clipping planes must be distinct positive float32 values")
    return near, far


@dataclass(frozen=True)
class CameraConfig:
    """Perspective camera settings. World vectors are in the simulator frame."""

    width: int
    height: int
    vertical_fov: float
    near: float
    far: float
    position: Sequence[float]
    target: Sequence[float]
    up: Sequence[float]
    renderer: str = "tiny"

    def __post_init__(self) -> None:
        for name, pixels in (("Width", self.width), ("Height", self.height)):
            if type(pixels) is not int or not 1 <= pixels <= 4096:
                raise ValueError(f"{name} must be an integer between 1 and 4096 pixels")
        if not 0 < _number(self.vertical_fov, "Vertical FOV") < 180:
            raise ValueError("Vertical FOV must be between 0 and 180 degrees")
        _validate_clipping(self.near, self.far)
        for name in ("position", "target", "up"):
            object.__setattr__(self, name, _vector(getattr(self, name), 3, name))
        forward = np.subtract(self.target, self.position)
        distance, up_length = math.hypot(*forward), math.hypot(*self.up)
        if not math.isfinite(distance) or not math.isfinite(up_length) or distance == 0 or up_length == 0:
            raise ValueError("Camera position and target must differ and up must be nonzero")
        if math.hypot(*np.cross(forward / distance, np.divide(self.up, up_length))) <= 1e-6:
            raise ValueError("Camera up vector must not be parallel to the viewing direction")
        if self.renderer != "tiny":
            raise ValueError("The RGB-D camera renderer must be 'tiny'")


def depth_buffer_to_meters(buffer: ArrayLike, near: float, far: float) -> NDArray[np.float32]:
    """Convert normalized perspective depth to optical-axis meters.

    Near-plane depth (0) is valid. Far/background (1), out-of-range and
    non-finite samples become NaN.
    """
    near, far = _validate_clipping(near, far)
    raw = np.asarray(buffer, dtype=np.float64)
    valid = np.isfinite(raw) & (raw >= 0.0) & (raw < 1.0)
    metric = np.full(raw.shape, np.nan, dtype=np.float32)
    # Algebraically n*f / (f - (f-n)*d), with less cancellation near d=1.
    normalized = raw[valid]
    metric[valid] = near / ((1 - normalized) + (near / far) * normalized)
    return metric


class RGBDCamera:
    """Observe an existing scene with a fixed, CPU-rendered camera."""

    def __init__(self, environment: "SimulationEnvironment", config: CameraConfig | None = None) -> None:
        if not environment.is_connected:
            raise RuntimeError("Cannot attach a camera to a closed simulation")
        self._environment = environment
        self.config = config if config is not None else CameraConfig(**environment.config["rgbd_camera"])
        settings = self.config
        self._view = bullet.computeViewMatrix(settings.position, settings.target, settings.up)
        self._projection = bullet.computeProjectionMatrixFOV(
            settings.vertical_fov, settings.width / settings.height, settings.near, settings.far,
        )
        view = np.asarray(self._view, dtype=np.float64).reshape((4, 4), order="F")
        projection = np.asarray(self._projection, dtype=np.float64).reshape((4, 4), order="F")
        if not np.isfinite(view).all() or not np.isfinite(projection).all() or min(projection[0, 0], projection[1, 1]) <= 0:
            raise ValueError("Camera settings cannot be represented by PyBullet")
        world_to_camera = np.diag((1.0, -1.0, -1.0, 1.0)) @ view
        try:
            camera_to_world = np.linalg.inv(world_to_camera)
        except np.linalg.LinAlgError as error:
            raise ValueError("Camera view matrix is singular") from error
        world_to_camera.setflags(write=False)
        camera_to_world.setflags(write=False)
        # TinyRenderer samples at integer viewport coordinates, then flips image rows.
        intrinsics = CameraIntrinsics(
            settings.width, settings.height,
            float(projection[0, 0] * settings.width / 2),
            float(projection[1, 1] * settings.height / 2),
            settings.width / 2, settings.height / 2 - 1,
        )
        self.calibration = CameraCalibration(
            intrinsics, CameraExtrinsics(world_to_camera, camera_to_world), settings.near, settings.far,
        )
        self._next_frame_id = 0
        self._closed = False

    def capture(self) -> RGBDFrame:
        """Render RGB and depth together without advancing the simulation."""
        if self._closed or not self._environment.is_connected:
            raise RuntimeError("RGB-D camera or simulation is closed")
        timestamp = self._environment.simulation_time
        width, height, rgba, depth_buffer, _ = bullet.getCameraImage(
            self.config.width, self.config.height, self._view, self._projection,
            renderer=bullet.ER_TINY_RENDERER, flags=bullet.ER_NO_SEGMENTATION_MASK,
            physicsClientId=self._environment.client_id,
        )
        if (width, height) != (self.config.width, self.config.height):
            raise RuntimeError("PyBullet returned unexpected camera dimensions")
        rgb = np.asarray(rgba, dtype=np.uint8).reshape(height, width, 4)[..., :3].copy(order="C")
        raw = np.asarray(depth_buffer, dtype=np.float32).reshape(height, width)
        metric = depth_buffer_to_meters(raw, self.config.near, self.config.far)
        frame = RGBDFrame(rgb, raw, metric, self.calibration, self._next_frame_id, timestamp)
        self._next_frame_id += 1
        return frame

    @property
    def render_matrices(self) -> tuple[tuple[float, ...], tuple[float, ...]]:
        """Return the column-major PyBullet view and projection matrices."""
        return self._view, self._projection

    def close(self) -> None:
        """Disable this camera. The simulation retains ownership of its client."""
        self._closed = True

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
