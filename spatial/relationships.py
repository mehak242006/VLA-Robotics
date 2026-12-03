"""Measured relationships between localized observations."""
from dataclasses import dataclass
import math

from grounding.frames import Point3
from grounding.scene_objects import SceneObject
from .geometry import Rect

DIRECTION = {"left of": (1, 1), "right of": (1, -1), "in front of": (0, 1),
             "behind": (0, -1), "above": (2, 1), "below": (2, -1)}
BINARY = (*DIRECTION, "near", "far", "next to", "aligned with", "footprint overlap")


@dataclass(frozen=True)
class Relationship:
    subject: str
    references: tuple[str, ...]
    kind: str
    frame: str
    status: str
    displacement_m: Point3 | None = None
    measurement_m: float | None = None
    tolerance_m: float | None = None
    uncertainty_m: float | None = None
    explanation: str = ""


def measure(subject: SceneObject, refs: tuple[SceneObject, ...], kind: str,
            frame: str, cfg: dict) -> Relationship:
    """Report true/false only when the measurement clears its uncertainty band."""
    ids = tuple(ref.observation_id for ref in refs)
    args = (subject.observation_id, ids, kind, frame)
    objs = (subject, *refs)
    count = 2 if kind == "between" else 1
    if len(refs) != count or len(set(ids)) != count or subject.observation_id in ids:
        return Relationship(*args, "unknown", explanation="Distinct subject and reference objects required")
    points = [obj.world if frame == "world" else obj.base for obj in objs]
    if any(p is None for p in points) or any(obj.uncertainty_m is None for obj in objs):
        return Relationship(*args, "unknown", explanation="Missing position or uncertainty")
    p, q, *_ = points
    delta = tuple(a-b for a, b in zip(p, q))
    uncertainty = sum(obj.uncertainty_m for obj in objs)
    def answer(value, limit, description):
        # Positive values above the threshold assert the predicate.
        state = "true" if value-uncertainty > limit else "false" if value+uncertainty < limit else "unknown"
        return Relationship(*args, state, delta, value, limit, uncertainty, description)

    if kind in DIRECTION:
        axis, sign = DIRECTION[kind]
        if axis == 2 and any(obj.dimensions is None for obj in objs):
            return Relationship(*args, "unknown", delta, explanation="Vertical extents unavailable")
        return answer(sign*delta[axis], cfg["ordering_m"], "Signed centre displacement")
    if kind == "aligned with":
        return answer(-min(abs(delta[0]), abs(delta[1])), -cfg["alignment_m"], "Either tabletop axis aligned")
    if any(obj.dimensions is None for obj in objs):
        return Relationship(*args, "unknown", delta, explanation="Missing footprint geometry")
    boxes = [Rect.centered(obj.world, obj.dimensions) for obj in objs]
    a, b, *_ = boxes
    gap = a.gap(b)
    if kind == "near":
        return answer(-gap, -cfg["near_m"], "Planar boundary gap at most near radius")
    if kind == "far":
        return answer(gap, cfg["far_m"], "Planar boundary gap exceeds far radius")
    if kind in {"next to", "footprint overlap"}:
        penetration = min(a.xmax-b.xmin, b.xmax-a.xmin, a.ymax-b.ymin, b.ymax-a.ymin)
        if kind == "footprint overlap":
            return answer(penetration, 0, "Minimum signed overlap of projected extents")
        return answer(min(-penetration, cfg["next_to_m"]-gap), 0, "Disjoint footprints within next-to radius")
    if kind == "between":
        p, q, r = [obj.world for obj in objs]
        ux, uy = r[0]-q[0], r[1]-q[1]
        length = math.hypot(ux, uy)
        if length <= uncertainty:
            return Relationship(*args, "unknown", delta, explanation="Reference segment too short")
        along = ((p[0]-q[0])*ux + (p[1]-q[1])*uy)/length
        perp = abs((p[0]-q[0])*uy - (p[1]-q[1])*ux)/length
        radius = (abs(ux)*objs[0].dimensions[0]+abs(uy)*objs[0].dimensions[1])/(2*length)
        return answer(min(along-radius, length-along-radius, cfg["between_perpendicular_m"]-perp,
                          -min(a.xmax-b.xmin, b.xmax-a.xmin, a.ymax-b.ymin, b.ymax-a.ymin),
                          -min(a.xmax-boxes[2].xmin, boxes[2].xmax-a.xmin,
                               a.ymax-boxes[2].ymin, boxes[2].ymax-a.ymin)), 0,
                      "Footprint between references within the segment corridor")
    return Relationship(*args, "unknown", explanation="Unsupported relationship")
