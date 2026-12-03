"""Scene graph built from Phase 6A observations and calibrated static geometry."""
from dataclasses import dataclass
from itertools import permutations

from grounding.grounder import GroundedTask
from grounding.scene_objects import SceneObject
from perception.shape_localizer import PLACEMENT_GEOMETRIES
from .contracts import Observation, Pose
from .geometry import Rect, Tabletop
from .relationships import BINARY, Relationship, measure


@dataclass(frozen=True)
class Node:
    observation_id: str
    color: str | None
    category: str | None
    geometry: str | None
    world_pose: Pose | None
    base_pose: Pose | None
    dimensions_m: tuple | None
    footprint: Rect | None
    detection_source: str
    detection_quality: dict
    geometry_status: str
    timestamp_s: float
    visible_surface_m: tuple | None = None
    visible_bounds_world_m: tuple | None = None
    localization_reason: str | None = None
    upright_axis_world: tuple | None = None


@dataclass(frozen=True)
class Role:
    step_id: str | None
    observation_id: str
    kind: str
    symbolic_binding: str | None = None


@dataclass(frozen=True)
class SceneGraph:
    scene_id: str
    frame_id: int
    timestamp_s: float
    calibration_id: str
    tabletop: Tabletop
    nodes: tuple[Node, ...]
    roles: tuple[Role, ...]
    edges: tuple[Relationship, ...]


def build(obs: Observation, objects: tuple[SceneObject, ...], tabletop: Tabletop,
          grounding: GroundedTask, cfg: dict) -> SceneGraph:
    """Use only detections, localized geometry and the static tabletop calibration."""
    frame = obs.rgbd
    time = frame.simulation_time
    nodes = tuple(Node(o.observation_id, o.color, o.category, o.geometry,
                       Pose("object_center", "world", o.world, timestamp_s=time, uncertainty_m=o.uncertainty_m) if o.world else None,
                       Pose("object_center", "robot_base", o.base, timestamp_s=time, uncertainty_m=o.uncertainty_m) if o.base else None,
                       o.dimensions, Rect.centered(o.world, o.dimensions) if o.world and o.dimensions else None,
                       o.source, o.detection.record(),
                       "upright_fit" if o.geometry in PLACEMENT_GEOMETRIES else "unsupported_or_unknown", time,
                       o.surface_world,o.visible_bounds_world,o.localization_reason,o.upright_axis_world)
                  for o in objects)
    roles = []
    for step, grounded in zip(grounding.task.steps, grounding.steps):
        for kind, bindings, matches in (("target", step.targets.members, grounded.targets),
                                         ("reference", step.references, grounded.references)):
            for binding, match in zip(bindings, matches):
                roles.extend(Role(step.step_id, oid, kind, binding.binding_id) for oid in match.ids)
        roles.extend(Role(step.step_id, oid, "protected") for m in grounded.constraints for oid in m.ids)
    roles.extend(Role(None, oid, "protected") for m in grounding.global_constraints for oid in m.ids)
    relations = [measure(a, (b,), kind, grounding.spatial_frame, cfg["relations"])
                 for a, b in permutations(objects, 2) for kind in BINARY]
    lookup = {obj.observation_id: obj for obj in objects}
    for step, resolved in zip(grounding.task.steps, grounding.steps):
        if step.command.relationship != "between":
            continue
        refs = tuple(lookup[oid] for match in resolved.references for oid in match.ids if oid in lookup)
        for match in resolved.targets:
            for oid in match.ids:
                if oid in lookup:
                    relations.append(measure(lookup[oid], refs, "between", grounding.spatial_frame, cfg["relations"]))
    for node in nodes:
        status = "unknown"
        if node.world_pose and node.footprint and node.world_pose.uncertainty_m is not None:
            bottom = node.world_pose.position_m[2] - node.dimensions_m[2]/2
            error = abs(bottom-tabletop.height_m)
            tolerance = cfg["cell"]["table_tolerance_m"]
            # Vertical fit uses the calibration tolerance, with horizontal uncertainty
            # separately reflected by conservative footprint containment.
            status = "true" if error <= tolerance and tabletop.bounds.contains(
                node.footprint.inflate(node.world_pose.uncertainty_m)) else "false"
        relations.append(Relationship(node.observation_id, ("tabletop",), "supported by", "world",
                                      status, explanation="Bottom height and tabletop containment"))
    return SceneGraph(f"{obs.episode_id}:{frame.frame_id}", frame.frame_id, time, obs.calibration_id,
                      tabletop, nodes, tuple(roles), tuple(relations))
