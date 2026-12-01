"""Estimate upright tabletop block centers from RGB-D detections alone."""

import math
import tomllib
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

from .detector import Detection
from .geometry import RGBDFrame, _number
from .point_cloud import reconstruct_world


DEFAULT_LOCALIZATION_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "localization.toml"
Point = tuple[float, float, float]


@dataclass(frozen=True)
class LocalizerConfig:
    """Calibration, robust point filters and supported geometry assumptions."""

    tabletop_z_m: float
    geometry: str
    min_valid_samples: int
    min_valid_fraction: float
    mask_erosion_px: int
    depth_mad_scale: float
    min_depth_gate_m: float
    top_quantile: float
    top_band_m: float
    min_top_samples: int
    min_top_fraction: float
    extent_trim_fraction: float
    min_height_m: float
    max_height_m: float
    min_extent_to_height: float
    max_extent_to_height: float
    point_stride: int
    size_prior_m: float | None = None

    def __post_init__(self) -> None:
        _number(self.tabletop_z_m, "tabletop_z_m")
        if self.geometry != "upright_axis_aligned_cube":
            raise ValueError("geometry must be 'upright_axis_aligned_cube'")
        for name in ("min_valid_samples", "min_top_samples", "point_stride", "mask_erosion_px"):
            minimum = 0 if name == "mask_erosion_px" else 1
            if type(getattr(self, name)) is not int or getattr(self, name) < minimum:
                raise ValueError(f"{name} must be an integer greater than or equal to {minimum}")
        for name in ("min_valid_fraction", "min_top_fraction", "top_quantile"):
            if not 0 < _number(getattr(self, name), name) <= 1:
                raise ValueError(f"{name} must be in (0, 1]")
        if not 0 <= _number(self.extent_trim_fraction, "extent_trim_fraction") < 0.5:
            raise ValueError("extent_trim_fraction must be in [0, 0.5)")
        for name in (
            "min_depth_gate_m", "depth_mad_scale", "top_band_m", "min_height_m",
            "max_height_m", "min_extent_to_height", "max_extent_to_height",
        ):
            if _number(getattr(self, name), name) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.min_height_m >= self.max_height_m:
            raise ValueError("Height limits must be increasing")
        if not self.min_extent_to_height <= 1 <= self.max_extent_to_height:
            raise ValueError("Cube extent ratio limits must include 1")
        if self.size_prior_m is not None and not (
            self.min_height_m <= _number(self.size_prior_m, "size_prior_m") <= self.max_height_m
        ):
            raise ValueError("size_prior_m must be inside the configured height limits")

    @classmethod
    def from_toml(cls, path: str | Path = DEFAULT_LOCALIZATION_CONFIG) -> "LocalizerConfig":
        """Load the independent RGB-D localization configuration."""
        with Path(path).open("rb") as config:
            return cls(**tomllib.load(config))


@dataclass(frozen=True)
class DepthStatistics:
    """In-range mask samples and optical-depth statistics from interior pixels."""

    mask_samples: int
    valid_samples: int
    valid_fraction: float
    used_samples: int = 0
    median_m: float | None = None
    mad_m: float | None = None
    min_m: float | None = None
    max_m: float | None = None


@dataclass(frozen=True)
class LocalizationQuality:
    """Geometry diagnostics and a heuristic XY uncertainty scale in meters."""

    top_samples: int
    top_fraction: float
    top_z_mad_m: float
    horizontal_uncertainty_m: float


@dataclass(frozen=True)
class LocalizationResult:
    """One 3D estimate or a structured failure tied to its 2D detection."""

    detection: Detection
    frame_id: int
    method: str
    success: bool = False
    failure_reason: str | None = None
    failure_detail: str | None = None
    center_world_m: Point | None = None
    dimensions_m: Point | None = None
    observed_extents_m: Point | None = None
    surface_centroid_world_m: Point | None = None
    bbox_world_m: tuple[Point, Point] | None = None
    yaw_rad: float | None = None
    depth: DepthStatistics | None = None
    quality: LocalizationQuality | None = None
    points_world_m: NDArray[np.float64] | None = field(default=None, repr=False, compare=False)

    @property
    def object_class(self) -> str:
        return self.detection.object_class

    @property
    def color(self) -> str:
        return self.detection.color

    def record(self) -> dict:
        """Export the estimate and diagnostics without the point array."""
        return {
            "detection": self.detection.record(), "frame_id": self.frame_id,
            "success": self.success, "method": self.method,
            "failure_reason": self.failure_reason, "failure_detail": self.failure_detail,
            "center_world_m": self.center_world_m, "dimensions_m": self.dimensions_m,
            "observed_extents_m": self.observed_extents_m,
            "surface_centroid_world_m": self.surface_centroid_world_m, "bbox_world_m": self.bbox_world_m,
            "yaw_rad": self.yaw_rad, "depth": asdict(self.depth) if self.depth else None,
            "quality": asdict(self.quality) if self.quality else None,
        }


def _point(values: NDArray[np.float64]) -> Point:
    return float(values[0]), float(values[1]), float(values[2])


class RGBDLocalizer:
    """Back-project observed mask pixels and fit a supported upright cube model."""

    def __init__(self, config: LocalizerConfig | None = None) -> None:
        self.config = config if config is not None else LocalizerConfig.from_toml()
        size = 2 * self.config.mask_erosion_px + 1
        self._kernel = np.ones((size, size), dtype=np.uint8)

    def localize(self, frame: RGBDFrame, detections: Sequence[Detection]) -> tuple[LocalizationResult, ...]:
        """Return one result per detection in input order, without simulator metadata."""
        if frame.depth_m.shape != (frame.height, frame.width) or frame.depth_m.dtype.kind != "f":
            raise ValueError("Metric depth must be a floating-point image matching calibration")
        return tuple(self._localize_one(frame, detection) for detection in detections)

    def _localize_one(self, frame: RGBDFrame, detection: Detection) -> LocalizationResult:
        config = self.config
        method = "top_surface_and_support" if config.size_prior_m is None else "top_surface_with_size_prior"
        result = LocalizationResult(detection, frame.frame_id, method)

        def fail(reason: str, detail: str) -> LocalizationResult:
            return replace(result, failure_reason=reason, failure_detail=detail)

        if detection.frame_id is not None and detection.frame_id != frame.frame_id:
            return fail("frame_mismatch", "Detection and RGB-D frame IDs differ")
        if detection.object_class != "block":
            return fail("unsupported_class", "The configured model supports tabletop blocks")
        if len(detection.bbox) != 4:
            return fail("invalid_detection", "Expected a four-coordinate XYXY box")
        x0, y0, x1, y1 = detection.bbox
        mask = detection.mask
        if not (
            all(isinstance(value, (int, np.integer)) and not isinstance(value, bool) for value in detection.bbox)
            and 0 <= x0 < x1 <= frame.width and 0 <= y0 < y1 <= frame.height
            and isinstance(mask, np.ndarray) and mask.dtype == np.bool_
            and mask.shape == (y1 - y0, x1 - x0)
        ):
            return fail("invalid_detection", "Expected a Boolean crop matching an in-frame XYXY box")
        if not mask.any():
            return fail("invalid_detection", "Detection mask is empty")

        rows, columns = np.nonzero(mask)
        pixels = np.column_stack((x0 + columns, y0 + rows))
        depths = np.asarray(frame.depth_m[y0 + rows, x0 + columns], dtype=np.float64)
        valid = frame.calibration.valid_depth(depths)
        count = int(valid.sum())
        stats = DepthStatistics(len(depths), count, count / len(depths))
        result = replace(result, depth=stats)
        if count < config.min_valid_samples or stats.valid_fraction < config.min_valid_fraction:
            return fail("insufficient_depth", "Too few valid metric samples in the object mask")
        if x0 == 0 or y0 == 0 or x1 == frame.width or y1 == frame.height:
            return fail("truncated_detection", "Detection touches the image border")

        core = cv2.erode(mask.astype(np.uint8), self._kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0)
        interior = core[rows, columns].astype(bool)
        anchor = depths[valid & interior]
        if len(anchor) < config.min_top_samples:
            return fail("insufficient_interior_depth", "Too few valid samples remain after mask erosion")
        median = float(np.median(anchor))
        mad = float(np.median(abs(anchor - median)))
        gate = max(config.min_depth_gate_m, config.depth_mad_scale * 1.4826 * mad)
        keep = valid & (abs(depths - median) <= gate)
        if np.count_nonzero(keep) < config.min_valid_samples:
            return fail("insufficient_filtered_depth", "Robust depth filtering left too few samples")
        retained = depths[keep]
        stats = replace(
            stats, used_samples=len(retained), median_m=median, mad_m=mad,
            min_m=float(retained.min()), max_m=float(retained.max()),
        )
        points = reconstruct_world(frame.calibration, pixels[keep], retained)
        # Sample only the exported cloud; preserve all retained pixels for estimation.
        cloud = points[::config.point_stride].copy()
        cloud.setflags(write=False)
        result = replace(result, depth=stats, points_world_m=cloud)

        z = points[:, 2]
        interior_z = z[interior[keep]]
        above_table = interior_z >= config.tabletop_z_m + config.min_height_m
        if np.count_nonzero(above_table) < config.min_top_samples:
            return fail("insufficient_top_surface", "No supported elevated top surface")
        peak = float(np.quantile(interior_z[above_table], config.top_quantile))
        candidate = interior_z[abs(interior_z - peak) <= config.top_band_m]
        if len(candidate) < config.min_top_samples:
            return fail("insufficient_top_surface", "Too few interior pixels agree on a top plane")
        top_z = float(np.median(candidate))
        top = points[abs(z - top_z) <= config.top_band_m]
        top_fraction = len(top) / len(points)
        if top_fraction < config.min_top_fraction:
            return fail("insufficient_top_surface", "The top plane explains too little of the visible cloud")

        trim = config.extent_trim_fraction
        lower, upper = np.quantile(top[:, :2], (trim, 1 - trim), axis=0)
        width, length = upper - lower
        height = top_z - config.tabletop_z_m
        result = replace(
            result, observed_extents_m=_point(np.ptp(points, axis=0)),
            surface_centroid_world_m=_point(points.mean(axis=0)),
        )
        if not config.min_height_m <= height <= config.max_height_m:
            return fail("inconsistent_geometry", "Observed height is outside the supported range")
        if not all(config.min_extent_to_height <= extent / height <= config.max_extent_to_height for extent in (width, length)):
            return fail("incomplete_top_footprint", "Visible top spans are inconsistent with a complete upright cube")
        prior = config.size_prior_m
        if prior is not None and not config.min_extent_to_height <= height / prior <= config.max_extent_to_height:
            return fail("size_prior_mismatch", "Observed height disagrees with the configured size prior")

        x, y = (lower + upper) / 2
        w, length_out, h = (width, length, height) if prior is None else (prior, prior, prior)
        center = (float(x), float(y), config.tabletop_z_m + h / 2)
        bounds = (
            (float(x - w / 2), float(y - length_out / 2), config.tabletop_z_m),
            (float(x + w / 2), float(y + length_out / 2), config.tabletop_z_m + h),
        )
        intrinsics = frame.calibration.intrinsics
        uncertainty = max(median / min(intrinsics.fx, intrinsics.fy), abs(width - height) / 2, abs(length - height) / 2)
        quality = LocalizationQuality(
            len(top), top_fraction, float(np.median(abs(top[:, 2] - top_z))), float(uncertainty),
        )
        object_points = points[(z > config.tabletop_z_m + config.top_band_m) & (z <= top_z + config.top_band_m)]
        cloud = object_points[::config.point_stride].copy()
        cloud.setflags(write=False)
        return replace(
            result, success=True, center_world_m=center, dimensions_m=(float(w), float(length_out), h),
            bbox_world_m=bounds, quality=quality, points_world_m=cloud,
        )
