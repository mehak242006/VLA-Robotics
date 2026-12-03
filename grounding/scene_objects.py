"""Observation-scoped objects from detector and localizer outputs."""
from dataclasses import dataclass, field
import numpy as np
from perception.detector import Detection
from perception.geometry import RGBDFrame
from perception.localizer import LocalizationResult
from .frames import RobotFrame

@dataclass(frozen=True)
class SceneObject:
    observation_id: str
    frame_id: int
    detection: Detection
    category: str | None
    color: str | None
    crop: np.ndarray = field(repr=False, compare=False)
    world: tuple | None = None
    base: tuple | None = None
    dimensions: tuple | None = None
    surface_world: tuple | None = None
    uncertainty_m: float | None = None
    geometry: str | None = None
    source: str = "classical"

def observe(frame: RGBDFrame, detections: tuple[Detection, ...], estimates: tuple[LocalizationResult | None, ...],
            base: RobotFrame, source: str, surfaces: tuple = ()) -> tuple[SceneObject, ...]:
    """Adapt observed regions without accepting simulator object metadata."""
    if len(detections) != len(estimates) or (surfaces and len(surfaces) != len(detections)):
        raise ValueError("Detection and estimate counts differ")
    objects = []
    for index, (d, estimate) in enumerate(zip(detections, estimates)):
        if d.frame_id not in (None, frame.frame_id) or (estimate and (
            estimate.frame_id != frame.frame_id or estimate.detection.bbox != d.bbox
        )):
            raise ValueError("stale_frame")
        x0,y0,x1,y1 = d.bbox
        if not (0 <= x0 < x1 <= frame.width and 0 <= y0 < y1 <= frame.height):
            raise ValueError("Invalid observation box")
        world = estimate.center_world_m if estimate and estimate.success else None
        crop = frame.rgb[y0:y1,x0:x1].copy()
        crop.setflags(write=False)
        objects.append(SceneObject(
            f"frame-{frame.frame_id}-object-{index+1}", frame.frame_id, d,
            None if source == "classical" else d.object_class,
            None if d.color == "unknown" else d.color, crop, world,
            base.from_world(world) if world else None, estimate.dimensions_m if world else None,
            surfaces[index] if surfaces else (estimate.surface_centroid_world_m if estimate else None),
            estimate.quality.horizontal_uncertainty_m if world and estimate.quality else None,
            "upright_cube_fit" if world else None, source,
        ))
    return tuple(objects)
