"""Observation-scoped objects from detector and localizer outputs."""
from dataclasses import dataclass, field
import numpy as np
from perception.detector import Detection
from perception.geometry import RGBDFrame
from perception.localizer import LocalizationResult
from perception.shape_localizer import ShapeEstimate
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
    visible_bounds_world: tuple | None = None
    localization_reason: str | None = None
    upright_axis_world: tuple | None = None

def observe(frame: RGBDFrame, detections: tuple[Detection, ...], estimates: tuple[LocalizationResult | None, ...],
            base: RobotFrame, source: str, surfaces: tuple = (),
            shapes: tuple[ShapeEstimate | None,...] = ()) -> tuple[SceneObject, ...]:
    """Adapt observed regions without accepting simulator object metadata."""
    if len(detections) != len(estimates) or any(v and len(v)!=len(detections) for v in (surfaces,shapes)):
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
        shape = shapes[index] if shapes else None
        if estimate and estimate.success:
            world, dims, geom = estimate.center_world_m, estimate.dimensions_m, "upright_cube_fit"
            uncertainty = estimate.quality.horizontal_uncertainty_m if estimate.quality else None
        elif shape:
            world, dims, geom, uncertainty = shape.center_world_m, shape.dimensions_m, shape.geometry, shape.uncertainty_m
        else:
            world, dims, geom, uncertainty = None, None, None, None
        crop = frame.rgb[y0:y1,x0:x1].copy()
        crop.setflags(write=False)
        objects.append(SceneObject(
            f"frame-{frame.frame_id}-object-{index+1}", frame.frame_id, d,
            None if source == "classical" or d.object_class in {"unknown","object"} else d.object_class,
            None if d.color == "unknown" else d.color, crop, world,
            base.from_world(world) if world else None, dims,
            shape.surface_world_m if shape else surfaces[index] if surfaces else (
                estimate.surface_centroid_world_m if estimate else None),
            uncertainty, geom, source,
            shape.visible_bounds_m if shape else None,
            shape.reason if shape else estimate.failure_reason if estimate else None,
            shape.upright_axis_world if shape else (0.,0.,1.) if geom=="upright_cube_fit" else None,
        ))
    return tuple(objects)
