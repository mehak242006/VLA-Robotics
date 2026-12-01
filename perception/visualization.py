"""Render annotations and per-color masks in the RGB pixel frame."""

from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

from .detector import COLORS, Detection, validate_rgb


_LABEL_RGB = {
    "red": (255, 70, 70), "blue": (65, 160, 255),
    "green": (75, 240, 100), "yellow": (255, 220, 35),
}


def annotate(rgb: NDArray[np.uint8], detections: Sequence[Detection]) -> NDArray[np.uint8]:
    """Draw bounding boxes, color labels and centroids on an RGB copy."""
    validate_rgb(rgb)
    canvas = rgb.copy(order="C")
    height, width = canvas.shape[:2]
    for detection in detections:
        x0, y0, x1, y1 = detection.bbox
        color = _LABEL_RGB.get(detection.color, (255, 255, 255))
        cv2.rectangle(canvas, (x0, y0), (x1 - 1, y1 - 1), color, 2)
        u, v = (round(value) for value in detection.centroid)
        cv2.drawMarker(canvas, (u, v), color, cv2.MARKER_CROSS, 8, 1)
        label = f"{detection.color} {detection.object_class}"
        font, scale = cv2.FONT_HERSHEY_SIMPLEX, 0.45
        (text_width, text_height), baseline = cv2.getTextSize(label, font, scale, 1)
        left = min(x0, max(0, width - text_width - 4))
        text_y = min(height - 1, max(text_height + 2, y0 - 4))
        cv2.rectangle(
            canvas, (left, text_y - text_height - 2),
            (left + text_width + 3, text_y + baseline), (0, 0, 0), cv2.FILLED,
        )
        cv2.putText(canvas, label, (left + 1, text_y), font, scale, color, 1, cv2.LINE_AA)
    return canvas


def detection_masks(shape: tuple[int, int], detections: Sequence[Detection]) -> dict[str, NDArray[np.uint8]]:
    """Reconstruct full-image binary masks of accepted components by color."""
    masks = {color: np.zeros(shape, dtype=np.uint8) for color in COLORS}
    for detection in detections:
        x0, y0, x1, y1 = detection.bbox
        masks[detection.color][y0:y1, x0:x1][detection.mask] = 255
    return masks


def save_png(path: Path, image: NDArray[np.uint8]) -> None:
    """Save RGB or grayscale pixels with OpenCV's PNG encoder."""
    pixels = cv2.cvtColor(image, cv2.COLOR_RGB2BGR) if image.ndim == 3 else image
    ok, encoded = cv2.imencode(".png", pixels)
    if not ok:
        raise OSError(f"Could not encode PNG image for {path}")
    path.write_bytes(encoded.tobytes())
