"""Render annotations and per-color masks in the RGB pixel frame."""

from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

from .detector import COLORS, Detection, validate_rgb
from .geometry import RGBDFrame
from .localizer import LocalizationResult


_LABEL_RGB = {
    "red": (255, 70, 70), "blue": (65, 160, 255),
    "green": (75, 240, 100), "yellow": (255, 220, 35),
}


def annotate(
    rgb: NDArray[np.uint8], detections: Sequence[Detection], *, labels: Sequence[str] | None = None,
    outlines: Sequence[tuple[int, int, int] | None] | None = None,
) -> NDArray[np.uint8]:
    """Draw bounding boxes, color labels and centroids on an RGB copy."""
    validate_rgb(rgb)
    canvas = rgb.copy(order="C")
    height, width = canvas.shape[:2]
    if labels is not None and len(labels) != len(detections):
        raise ValueError("Expected one label per detection")
    if outlines is not None and len(outlines) != len(detections):
        raise ValueError("Expected one outline per detection")
    occupied = [item.bbox for item in detections] if labels is not None else []
    for index, detection in enumerate(detections):
        x0, y0, x1, y1 = detection.bbox
        color = _LABEL_RGB.get(detection.color, (255, 255, 255))
        if outlines is not None and outlines[index] is not None:
            color = outlines[index]
        cv2.rectangle(canvas, (x0, y0), (x1 - 1, y1 - 1), color, 2)
        u, v = (round(value) for value in detection.centroid)
        cv2.drawMarker(canvas, (u, v), color, cv2.MARKER_CROSS, 8, 1)
        label = f"{detection.color} {detection.object_class}" if labels is None else labels[index]
        font, scale = cv2.FONT_HERSHEY_SIMPLEX, 0.45
        (text_width, text_height), baseline = cv2.getTextSize(label, font, scale, 1)
        if text_width + 4 > width:
            scale *= max(1, width - 4) / text_width
            (text_width, text_height), baseline = cv2.getTextSize(label, font, scale, 1)
        left = min(x0, max(0, width - text_width - 4))
        text_y = min(height - 1, max(text_height + 2, y0 - 4))
        if labels is not None:
            line = text_height + baseline + 4
            candidates = (y0 - 4, y1 + text_height + 4, y0 - 4 - line, y1 + text_height + 4 + line)
            for candidate in candidates:
                box = (left, candidate - text_height - 2, left + text_width + 4, candidate + baseline + 1)
                if box[1] < 0 or box[3] > height:
                    continue
                if any(box[0] < r[2] and box[2] > r[0] and box[1] < r[3] and box[3] > r[1] for r in occupied):
                    continue
                text_y = candidate
                break
            occupied.append((left, text_y - text_height - 2, left + text_width + 4, text_y + baseline + 1))
        cv2.rectangle(
            canvas, (left, text_y - text_height - 2),
            (left + text_width + 3, text_y + baseline), (0, 0, 0), cv2.FILLED,
        )
        cv2.putText(canvas, label, (left + 1, text_y), font, scale, color, 1, cv2.LINE_AA)
    return canvas


def annotate_localizations(
    frame: RGBDFrame, results: Sequence[LocalizationResult],
) -> NDArray[np.uint8]:
    """Draw estimated world coordinates, reprojected centers and 3D box edges."""
    labels = []
    for result in results:
        if result.center_world_m is None:
            labels.append(f"{result.color} ({result.failure_reason})")
        else:
            x, y, z = result.center_world_m
            labels.append(f"{result.color} ({x:+.3f}, {y:+.3f}, {z:.3f}) m")
    canvas = annotate(frame.rgb, [item.detection for item in results], labels=labels)

    def project(point: tuple[float, float, float]) -> tuple[int, int] | None:
        try:
            u, v = frame.calibration.project_world(point)
        except ValueError:
            return None
        return round(u), round(v)

    for result in results:
        if result.bbox_world_m is None or result.center_world_m is None:
            continue
        lo, hi = result.bbox_world_m
        vertices = [
            project(tuple(hi[axis] if index & (1 << axis) else lo[axis] for axis in range(3)))
            for index in range(8)
        ]
        color = _LABEL_RGB.get(result.color, (255, 255, 255))
        for index, point in enumerate(vertices):
            for axis in range(3):
                other = index ^ (1 << axis)
                target = vertices[other]
                if target is not None and point is not None and index < other:
                    cv2.line(canvas, point, target, color, 1, cv2.LINE_AA)
        center = project(result.center_world_m)
        if center is not None:
            cv2.circle(canvas, center, 4, (255, 255, 255), 1, cv2.LINE_AA)
    return canvas


def save_point_cloud(path: Path, points: NDArray[np.float64]) -> None:
    """Save finite XYZ world-meter samples to an ASCII PLY file."""
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError("Point cloud must have finite N × 3 coordinates")
    with path.open("w", encoding="ascii", newline="\n") as stream:
        stream.write(
            f"ply\nformat ascii 1.0\ncomment coordinates in world meters\nelement vertex {len(points)}\n"
            "property double x\nproperty double y\nproperty double z\nend_header\n"
        )
        np.savetxt(stream, points, fmt="%.9f")


def detection_masks(shape: tuple[int, int], detections: Sequence[Detection]) -> dict[str, NDArray[np.uint8]]:
    """Reconstruct full-image binary masks of accepted components by color."""
    masks = {color: np.zeros(shape, dtype=np.uint8) for color in COLORS}
    for detection in detections:
        if detection.mask is None or detection.color not in masks:
            continue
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
