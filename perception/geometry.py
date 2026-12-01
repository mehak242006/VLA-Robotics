"""Camera frame data and NumPy geometry independent of any renderer."""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from numbers import Real

import numpy as np
from numpy.typing import NDArray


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
        return self._back_project(np.array((u, v)), np.asarray(depth, dtype=np.float64))

    def back_project_pixels(
        self, pixels: NDArray[np.float64], depths: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """Back-project an N × 2 array of (u, v) pixels with N optical depths."""
        coordinates = np.asarray(pixels, dtype=np.float64)
        distances = np.asarray(depths, dtype=np.float64)
        if coordinates.ndim != 2 or coordinates.shape[1] != 2 or distances.shape != (len(coordinates),):
            raise ValueError("Expected N × 2 pixels and N depths")
        maximum = (self.intrinsics.width - 1, self.intrinsics.height - 1)
        if not (np.isfinite(coordinates).all() and (coordinates >= 0).all() and (coordinates <= maximum).all()):
            raise ValueError("Pixel is outside the captured image")
        if not self.valid_depth(distances).all():
            raise ValueError("Depth must be inside the camera clipping range [near, far)")
        return self._back_project(coordinates, distances)

    def _back_project(
        self, pixels: NDArray[np.float64], depths: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        k = self.intrinsics
        xy = (pixels - (k.cx, k.cy)) * depths[..., None] / (k.fx, k.fy)
        return np.concatenate((xy, depths[..., None]), axis=-1)

    def camera_to_world(self, point: Sequence[float]) -> NDArray[np.float64]:
        """Transform a finite CV camera point into the simulator world frame."""
        return self._camera_to_world(np.array(_vector(point, 3, "Camera point")))

    def camera_to_world_points(self, points: NDArray[np.float64]) -> NDArray[np.float64]:
        """Transform an N × 3 array of camera points into world meters."""
        coordinates = np.asarray(points, dtype=np.float64)
        if coordinates.ndim != 2 or coordinates.shape[1] != 3 or not np.isfinite(coordinates).all():
            raise ValueError("Expected N × 3 finite camera points")
        return self._camera_to_world(coordinates)

    def _camera_to_world(self, points: NDArray[np.float64]) -> NDArray[np.float64]:
        transform = self.extrinsics.camera_to_world
        return points @ transform[:3, :3].T + transform[:3, 3]

    def world_to_camera(self, point: Sequence[float]) -> NDArray[np.float64]:
        """Transform a finite simulator world point into the CV camera frame."""
        return (self.extrinsics.world_to_camera @ (*_vector(point, 3, "World point"), 1.0))[:3]

    def _check_pixel(self, u: float, v: float) -> tuple[float, float]:
        if not (0 <= u <= self.intrinsics.width - 1 and 0 <= v <= self.intrinsics.height - 1):
            raise ValueError("Pixel is outside the captured image")
        return float(u), float(v)

    def _check_depth(self, depth: float) -> None:
        value = _number(depth, "Depth")
        if not self.valid_depth(np.asarray(value)):
            raise ValueError("Depth must be inside the camera clipping range [near, far)")

    def valid_depth(self, depth: NDArray[np.floating]) -> NDArray[np.bool_]:
        """Select finite depths inside the camera clipping range."""
        near = min(self.near, float(np.float32(self.near)))
        return np.isfinite(depth) & (depth >= near) & (depth < self.far)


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


