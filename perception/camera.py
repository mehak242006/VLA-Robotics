"""Synchronized RGB-D capture and calibrated TinyRenderer geometry."""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from numbers import Real
from typing import TYPE_CHECKING, Self

import numpy as np
import pybullet as bullet
from numpy.typing import ArrayLike, NDArray

if TYPE_CHECKING:
    from simulation.environment import SimulationEnvironment


def _number(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite number")
    try:
        real = float(value)
    except OverflowError as error:
        raise ValueError(f"{name} must be a finite number") from error
    if not math.isfinite(real):
        raise ValueError(f"{name} must be a finite number")
    return real


def _vector(values: Sequence[float], count: int, name: str) -> tuple[float, ...]:
    try:
        values = tuple(values)
    except TypeError as error:
        raise ValueError(f"{name} requires {count} finite coordinates") from error
    if len(values) != count:
        raise ValueError(f"{name} requires {count} finite coordinates")
    return tuple(_number(value, name) for value in values)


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


@dataclass(frozen=True)
class CameraIntrinsics:
    """Pinhole calibration in TinyRenderer pixel-center coordinates."""

    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float

    @property
    def matrix(self) -> NDArray[np.float64]:
        """Return the 3 × 3 intrinsic matrix."""
        return np.array(((self.fx, 0, self.cx), (0, self.fy, self.cy), (0, 0, 1)))


@dataclass(frozen=True)
class CameraExtrinsics:
    """Homogeneous transforms between world and CV camera coordinates."""

    world_to_camera: NDArray[np.float64]
    camera_to_world: NDArray[np.float64]

    @property
    def rotation(self) -> NDArray[np.float64]:
        """Return the world-to-camera rotation."""
        return self.world_to_camera[:3, :3]

    @property
    def translation(self) -> NDArray[np.float64]:
        """Return the world-to-camera translation in meters."""
        return self.world_to_camera[:3, 3]


@dataclass(frozen=True)
class CameraCalibration:
    """Project and back-project in the +X right, +Y down, +Z forward frame."""

    intrinsics: CameraIntrinsics
    extrinsics: CameraExtrinsics
    near: float
    far: float

    def project_world(self, point: Sequence[float]) -> tuple[float, float]:
        """Project a visible-frustum world point to a subpixel (u, v)."""
        x, y, z = self.world_to_camera(point)
        self._check_depth(z)
        k = self.intrinsics
        return self._check_pixel(k.fx * x / z + k.cx, k.fy * y / z + k.cy)

    def back_project(self, pixel: Sequence[float], depth: float) -> NDArray[np.float64]:
        """Convert a pixel and optical-axis depth to a CV camera point."""
        u, v = self._check_pixel(*_vector(pixel, 2, "Pixel"))
        self._check_depth(depth)
        k = self.intrinsics
        return np.array(((u - k.cx) * depth / k.fx, (v - k.cy) * depth / k.fy, depth))

    def camera_to_world(self, point: Sequence[float]) -> NDArray[np.float64]:
        """Transform a finite CV camera point into the simulator world frame."""
        return (self.extrinsics.camera_to_world @ (*_vector(point, 3, "Camera point"), 1.0))[:3]

    def world_to_camera(self, point: Sequence[float]) -> NDArray[np.float64]:
        """Transform a finite simulator world point into the CV camera frame."""
        return (self.extrinsics.world_to_camera @ (*_vector(point, 3, "World point"), 1.0))[:3]

    def _check_pixel(self, u: float, v: float) -> tuple[float, float]:
        if not (0 <= u <= self.intrinsics.width - 1 and 0 <= v <= self.intrinsics.height - 1):
            raise ValueError("Pixel is outside the captured image")
        return float(u), float(v)

    def _check_depth(self, depth: float) -> None:
        value = _number(depth, "Depth")
        if value < min(self.near, float(np.float32(self.near))) or value >= self.far:
            raise ValueError("Depth must be inside the camera clipping range [near, far)")


@dataclass(frozen=True)
class RGBDFrame:
    """One synchronized render and its capture metadata."""

    rgb: NDArray[np.uint8]
    depth_buffer: NDArray[np.float32]
    depth_m: NDArray[np.float32]
    calibration: CameraCalibration
    frame_id: int
    simulation_time: float

    @property
    def width(self) -> int:
        """Return the captured image width in pixels."""
        return self.calibration.intrinsics.width

    @property
    def height(self) -> int:
        """Return the captured image height in pixels."""
        return self.calibration.intrinsics.height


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
