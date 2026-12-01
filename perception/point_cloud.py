"""Vectorized reconstruction of optical-axis depth samples in world meters."""

import numpy as np
from numpy.typing import NDArray

from .geometry import CameraCalibration, RGBDFrame


def reconstruct_world(
    calibration: CameraCalibration, pixels: NDArray[np.float64], depths: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Back-project paired (column, row) and depth samples into world coordinates."""
    return calibration.camera_to_world_points(calibration.back_project_pixels(pixels, depths))


def scene_point_cloud(frame: RGBDFrame, *, stride: int = 4) -> NDArray[np.float64]:
    """Sample the scene depth on a pixel grid, filtering invalid depths."""
    if type(stride) is not int or stride < 1:
        raise ValueError("Point-cloud stride must be a positive integer")
    if frame.depth_m.shape != (frame.height, frame.width):
        raise ValueError("Depth image dimensions do not match calibration")
    sampled = frame.depth_m[::stride, ::stride]
    v, u = np.nonzero(frame.calibration.valid_depth(sampled))
    return reconstruct_world(frame.calibration, np.column_stack((u, v)) * stride, sampled[v, u])
