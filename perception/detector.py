"""RGB-only block detection using HSV thresholds and connected components."""

import math
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from numbers import Real
from pathlib import Path
from types import MappingProxyType
from typing import Protocol

import cv2
import numpy as np
from numpy.typing import NDArray


Box = tuple[int, int, int, int]
Pixel = tuple[float, float]
HSV = tuple[int, int, int]
HSVRange = tuple[HSV, HSV]
COLORS = ("red", "blue", "green", "yellow")
DEFAULT_DETECTION_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "detection.toml"


@dataclass(frozen=True)
class Detection:
    """One visible component with half-open XYXY bounds and a cropped mask."""

    object_class: str
    color: str
    bbox: Box
    centroid: Pixel
    mask: NDArray[np.bool_] | None
    area: int | None
    frame_id: int | None = None
    confidence: float | None = None
    mask_source: str | None = None
    color_fraction: float | None = None
    text_prompt: str | None = None
    model_version: str | None = None
    inference_ms: float | None = None

    def record(self) -> dict:
        """Return the scalar and geometry fields for JSON export."""
        record = {
            "object_class": self.object_class, "color": self.color, "bbox": self.bbox,
            "centroid": self.centroid, "area": self.area, "frame_id": self.frame_id,
        }
        if self.confidence is not None:
            record.update(
                confidence=self.confidence, mask_source=self.mask_source,
                color_fraction=self.color_fraction, text_prompt=self.text_prompt,
            )
        if self.model_version is not None:
            record.update(model_version=self.model_version, inference_ms=self.inference_ms)
        return record


class ObjectDetector(Protocol):
    """Image-only interface shared by current and future detectors."""

    def detect(self, rgb: NDArray[np.uint8], *, frame_id: int | None = None) -> tuple[Detection, ...]:
        """Return detections for one top-left-origin RGB image."""
        ...


@dataclass(frozen=True)
class DetectorConfig:
    """HSV ranges and component filters for the classical detector."""

    hsv: Mapping[str, tuple[HSVRange, ...]]
    reference_width: int
    reference_height: int
    min_area: int
    max_area_fraction: float
    min_fill: float
    min_aspect: float
    kernel_size: int
    open_iterations: int
    close_iterations: int

    def __post_init__(self) -> None:
        for name in ("reference_width", "reference_height", "min_area", "kernel_size"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.kernel_size % 2 == 0:
            raise ValueError("kernel_size must be odd")
        for name in ("open_iterations", "close_iterations"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        for name in ("max_area_fraction", "min_fill", "min_aspect"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Real) or not 0 < value <= 1:
                raise ValueError(f"{name} must be in (0, 1]")
        if set(self.hsv) != set(COLORS):
            raise ValueError("HSV configuration requires red, blue, green and yellow")
        ranges = {}
        for color in COLORS:
            bands = []
            for band in self.hsv[color]:
                if len(band) != 2 or any(len(bound) != 3 for bound in band):
                    raise ValueError(f"{color} HSV ranges require two HSV triplets")
                lower, upper = band
                for lo, hi, maximum in zip(lower, upper, (179, 255, 255)):
                    if type(lo) is not int or type(hi) is not int or not 0 <= lo <= hi <= maximum:
                        raise ValueError(f"{color} HSV bounds must be ordered OpenCV uint8 HSV values")
                bands.append((tuple(lower), tuple(upper)))
            if not bands:
                raise ValueError(f"{color} requires at least one HSV range")
            ranges[color] = tuple(bands)
        object.__setattr__(self, "hsv", MappingProxyType(ranges))

    @classmethod
    def from_toml(cls, path: str | Path = DEFAULT_DETECTION_CONFIG) -> "DetectorConfig":
        """Load detection settings independently of the simulator."""
        with Path(path).open("rb") as config:
            return cls(**tomllib.load(config))


def validate_rgb(rgb: NDArray[np.uint8]) -> None:
    """Require a NumPy H × W × 3 RGB image with uint8 channels."""
    if not isinstance(rgb, np.ndarray) or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("Expected an H × W × 3 RGB NumPy array")
    if rgb.dtype != np.uint8:
        raise ValueError("RGB image must have uint8 data type")


class HSVBlockDetector:
    """Detect separated visible color regions without simulator or depth inputs."""

    def __init__(self, config: DetectorConfig | None = None) -> None:
        self.config = config if config is not None else DetectorConfig.from_toml()
        size = self.config.kernel_size
        self._kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (size, size))

    def detect(self, rgb: NDArray[np.uint8], *, frame_id: int | None = None) -> tuple[Detection, ...]:
        """Threshold RGB colors and report visible regions including edge fragments."""
        validate_rgb(rgb)
        if rgb.size == 0:
            return ()
        height, width = rgb.shape[:2]
        config = self.config
        area = width * height
        min_area = math.ceil(config.min_area * area / (config.reference_width * config.reference_height))
        max_area = config.max_area_fraction * area
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        detections = []
        for color in COLORS:
            mask = np.zeros((height, width), dtype=np.uint8)
            for lower, upper in config.hsv[color]:
                mask = cv2.bitwise_or(mask, cv2.inRange(hsv, lower, upper))
            for operation, iterations in (
                (cv2.MORPH_OPEN, config.open_iterations), (cv2.MORPH_CLOSE, config.close_iterations),
            ):
                if iterations:
                    mask = cv2.morphologyEx(mask, operation, self._kernel, iterations=iterations)
            count, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
            for component in range(1, count):
                x, y, w, h, pixels = map(int, stats[component])
                if not min_area <= pixels <= max_area:
                    continue
                if pixels / (w * h) < config.min_fill or min(w, h) / max(w, h) < config.min_aspect:
                    continue
                crop = labels[y:y+h, x:x+w] == component
                crop.setflags(write=False)
                u, v = map(float, centroids[component])
                detections.append(Detection("block", color, (x, y, x+w, y+h), (u, v), crop, pixels, frame_id))
        return tuple(sorted(detections, key=lambda result: (result.color, result.bbox[1], result.bbox[0])))
