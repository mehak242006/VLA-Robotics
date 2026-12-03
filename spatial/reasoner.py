"""Typed placement goals, candidate validation and symbolic task integration."""
from dataclasses import dataclass, replace
from itertools import product
from time import perf_counter_ns
import math

import numpy as np

from grounding.grounder import GroundedTask
from grounding.scene_objects import SceneObject
from language.task_schema import Constraint, Dependency, Task
from perception.shape_localizer import PLACEMENT_GEOMETRIES
from .contracts import Observation, Pose
from .geometry import Rect, Tabletop, settings
from .occupancy import Occupancy, from_depth
from .relationships import DIRECTION, Relationship, measure
from .scene_graph import SceneGraph, build

DISPLACEMENT = {"right": (1, -1), "left": (1, 1), "forward": (0, 1), "backward": (0, -1)}
UNIT = {"mm": .001, "cm": .01, "m": 1., "in": .0254, "ft": .3048}
GOALS = {"left of", "right of", "in front of", "behind", "near", "next to", "between", "displacement","region"}


@dataclass(frozen=True)
class Goal:
    action: str | None
    relation: str | None
    targets: tuple[str, ...]
    references: tuple[str, ...]
    protected: tuple[str, ...]
    frame: str
    quantifier: str
    quantity: int | None
    clearance_m: float
    direction: str | None
    displacement_m: float | None
    global_constraints: tuple[Constraint, ...]
    step_constraints: tuple[Constraint, ...]
    support: str = "tabletop"
    orientation_policy: str = "upright_yaw_unspecified"
    destination_region: str | None = None
    region_bounds_world: Rect | None = None


@dataclass(frozen=True)
class Candidate:
    world_pose: Pose
    base_pose: Pose
    footprint: Rect
    status: str
    reasons: tuple[str, ...]
    occupancy: str
    supported: bool
    workspace_ok: bool
    protected_ok: bool
    relation: Relationship | None
    clearance_m: float | None
    displacement_m: float
    score: float
    requires_motion_planning: bool = True


@dataclass(frozen=True)
class StepResult:
    step_id: str
    goal: Goal
    status: str
    explanation: str
    satisfaction: str
    capability: str
    dependencies: tuple[Dependency, ...]
    fresh_observation_required: bool
    candidates: tuple[Candidate, ...] = ()
    selected: Candidate | None = None
    requires_future_planning: bool = True


@dataclass(frozen=True)
class Report:
    instruction: str
    task_id: str
    graph_id: str | None
    frame_id: int
    timestamp_s: float | None
    spatial_frame: str
    status: str
    steps: tuple[StepResult, ...]
    latency_ms: float
    symbolic_task: Task


def _position(obj: SceneObject, frame: str):
    return obj.world if frame == "world" else obj.base


def _extent(obj: SceneObject, obs: Observation, frame: str, axis: int) -> float:
    if frame == "world":
        return obj.dimensions[axis]/2
    return sum(abs(obs.base.rotation[i][axis])*obj.dimensions[i] for i in range(3))/2


def _trusted(obj: SceneObject, cfg: dict) -> bool:
    return (obj.world is not None and obj.base is not None and obj.geometry in PLACEMENT_GEOMETRIES
            and obj.dimensions is not None and len(obj.dimensions) == 3
            and all(math.isfinite(d) and d > 0 for d in obj.dimensions)
            and obj.uncertainty_m is not None
            and 0 <= obj.uncertainty_m <= cfg["cell"]["max_uncertainty_m"])


def _points(goal: Goal, target: SceneObject, refs: tuple[SceneObject, ...], obs: Observation, cfg: dict):
    """Enumerate stable, deterministic samples in the declared language frame."""
    start = _position(target, goal.frame)
    kind = goal.relation
    if kind == "region":
        r = goal.region_bounds_world
        for u,v in product((.5,.3,.7,.2,.8),repeat=2):
            world = (r.xmin+u*(r.xmax-r.xmin),r.ymin+v*(r.ymax-r.ymin),target.world[2])
            yield world if goal.frame=="world" else obs.base.from_world(world)
        return
    if kind == "displacement":
        axis, sign = DISPLACEMENT[goal.direction]
        yield tuple(value + (sign*goal.displacement_m if i == axis else 0) for i, value in enumerate(start))
        return
    ref = refs[0]
    anchor = _position(ref, goal.frame)
    margin = goal.clearance_m + target.uncertainty_m + ref.uncertainty_m + .001
    g = cfg["goals"]
    if kind in DIRECTION:
        axis, sign = DIRECTION[kind]
        gap = _extent(target, obs, goal.frame, axis) + _extent(ref, obs, goal.frame, axis) + margin
        for extra, shift in product(g["extra_clearances_m"], g["directional_lateral_offsets_m"]):
            p = list(anchor)
            p[axis] += sign*(gap+extra)
            p[1-axis] += shift
            yield tuple(p)
    elif kind == "between":
        other = _position(refs[1], goal.frame)
        for t in (.5, .4, .6, .3, .7, .2, .8):
            yield tuple(a + t*(b-a) for a, b in zip(anchor, other))
    else:
        for axis, sign, extra, shift in product(range(2), (-1, 1), (0, .025), (0, -.04, .04)):
            p = list(anchor)
            p[axis] += sign*(_extent(target, obs, goal.frame, axis) +
                             _extent(ref, obs, goal.frame, axis) + margin + extra)
            p[1-axis] += shift
            yield tuple(p)


def _validate(p, goal: Goal, target: SceneObject, refs, objects, obs: Observation,
              occupancy: Occupancy, cfg: dict, *, current: bool = False) -> Candidate:
    table = occupancy.tabletop
    world = p if goal.frame == "world" else obs.base.to_world(p)
    world = target.world if current else (world[0], world[1], table.height_m + target.dimensions[2]/2)
    base = obs.base.from_world(world)
    uncertainty = target.uncertainty_m
    candidate = replace(target, world=world, base=base)
    box = Rect.centered(world, target.dimensions).inflate(uncertainty)
    supported = table.bounds.contains(box) and (
        not current or abs(world[2]-target.dimensions[2]/2-table.height_m) <= cfg["cell"]["table_tolerance_m"])
    workspace = table.workspace_xy.contains(box)
    protected_ok = True
    clearance = None
    reasons = []
    if not supported:
        reasons.append("outside_tabletop" if not table.bounds.contains(box) else "unsupported_surface")
    if not workspace:
        reasons.append("outside_workspace")
    for obj in objects:
        if obj.observation_id == target.observation_id or not obj.world or not obj.dimensions:
            continue
        other = Rect.centered(obj.world, obj.dimensions).inflate(
            obj.uncertainty_m if obj.uncertainty_m is not None else cfg["cell"]["max_uncertainty_m"])
        gap = box.gap(other)
        clearance = gap if clearance is None else min(clearance, gap)
        protected = obj.observation_id in goal.protected
        if protected and gap < cfg["cell"]["protected_margin_m"]:
            protected_ok = False
            reasons.append("protected_object_conflict")
        if box.overlaps(other):
            reasons.append("occupied")
        elif gap < cfg["cell"]["obstacle_margin_m"]:
            reasons.append("insufficient_clearance")
        if obj in refs and gap < goal.clearance_m:
            reasons.append("insufficient_clearance")
    occ = occupancy.classify(box, target.observation_id)
    if occ in {"occupied", "unknown_occupancy"}:
        reasons.append(occ)
    if occ != "occupied" and occupancy.has_foreground(
        box.inflate(cfg["cell"]["obstacle_margin_m"]), target.observation_id
    ):
        reasons.append("insufficient_depth_clearance")
    relation = None
    if goal.relation == "region":
        if not goal.region_bounds_world.contains(box):
            reasons.append("outside_destination_region")
    elif goal.relation == "displacement":
        axis, sign = DISPLACEMENT[goal.direction]
        end, start = _position(candidate, goal.frame), _position(target, goal.frame)
        delta = tuple(b-a for a, b in zip(start, end))
        expected = tuple(sign*goal.displacement_m if i == axis else 0 for i in range(3))
        if math.dist(delta, expected) > cfg["goals"]["distance_tolerance_m"]:
            reasons.append("violates_requested_displacement")
    else:
        relation = measure(candidate, refs, goal.relation, goal.frame, cfg["relations"])
        if relation.status != "true":
            reasons.append("indeterminate_relationship" if relation.status == "unknown" else "violates_relationship")
        if goal.relation in DIRECTION:
            axis, sign = DIRECTION[goal.relation]
            min_offset = (_extent(target, obs, goal.frame, axis) + _extent(refs[0], obs, goal.frame, axis)
                          + goal.clearance_m + uncertainty + refs[0].uncertainty_m)
            if sign*relation.displacement_m[axis] < min_offset:
                reasons.append("insufficient_directional_clearance")
    reasons = tuple(dict.fromkeys(reasons))
    displacement = math.dist(world, target.world)
    values = {"uncertainty_m": uncertainty}
    return Candidate(Pose("destination_object", "world", world, **values),
                     Pose("destination_object", "robot_base", base, **values), box,
                     reasons[0] if reasons else "geometrically_valid", reasons, occ, supported, workspace,
                     protected_ok, relation, clearance, displacement,
                     displacement + uncertainty - min(clearance or 0, .10)*.2)


def solve(obs: Observation, objects: tuple[SceneObject, ...], table: Tabletop,
          grounded: GroundedTask, *, cfg: dict | None = None,
          occupancy: Occupancy | None = None) -> tuple[SceneGraph | None, Occupancy | None, Report]:
    """Produce observed geometry and prospective destinations without controller access."""
    start = perf_counter_ns()
    cfg = settings() if cfg is None else cfg
    frame = obs.rgbd
    task = grounded.task
    def finish(graph, occ, status, steps=()):
        timestamp = frame.simulation_time if math.isfinite(frame.simulation_time) else None
        return graph, occ, Report(task.original_instruction, task.task_id, graph.scene_id if graph else None,
                                  frame.frame_id, timestamp, grounded.spatial_frame, status, tuple(steps),
                                  (perf_counter_ns()-start)/1e6, task)
    failure = obs.error()
    if failure:
        return finish(None, None, failure)
    ids = {o.observation_id: o for o in objects}
    if (frame.frame_id != grounded.frame_id or len(ids) != len(objects)
            or any(o.frame_id != frame.frame_id or (
                o.world is not None and o.base is not None
                and not np.allclose(obs.base.from_world(o.world), o.base, atol=1e-6)
            ) for o in objects)):
        return finish(None, None, "inconsistent_frame")
    graph = build(obs, objects, table, grounded, cfg)
    occ = occupancy if occupancy is not None else from_depth(obs, table, objects, cfg["cell"])
    if grounded.spatial_frame not in {"world", "robot_base"}:
        return finish(graph, occ, "unsupported_reference_frame")
    if grounded.status == "stale_frame":
        return finish(graph, occ, grounded.status)
    if not grounded.steps:
        invalid_distance = any("invalid_distance" in error for error in task.validation_errors)
        failure = "invalid_numerical_distance" if invalid_distance else grounded.status
        return finish(graph, occ, failure)
    def bindings(matches):
        return tuple(dict.fromkeys(oid for m in matches for oid in m.ids))
    output = []
    for step, resolved in zip(task.steps, grounded.steps):
        cmd = step.command
        t, r = bindings(resolved.targets), bindings(resolved.references)
        protected = bindings((*grounded.global_constraints, *resolved.constraints))
        constraints = (*task.global_constraints, *step.constraints)
        distance = cmd.distance.value*UNIT.get(cmd.distance.unit, math.nan) if cmd.distance else None
        relation = cmd.relationship or ("displacement" if cmd.direction else None)
        destination = cmd.destination.removeprefix("the ") if cmd.destination else None
        region = dict(table.regions).get(destination)
        if relation is None and region is not None:
            relation = "region"
        goal = Goal(cmd.action, relation, t, r, protected, grounded.spatial_frame,
                    step.targets.quantifier, step.targets.quantity, cfg["goals"]["edge_clearance_m"],
                    cmd.direction, distance if distance is None or math.isfinite(distance) else None,
                    task.global_constraints, step.constraints,
                    orientation_policy=("preserve_existing_orientation"
                                        if any(c.kind == "preserve_orientation" for c in constraints)
                                        else "upright_yaw_unspecified"),
                    destination_region=destination if region else None,region_bounds_world=region)
        def result(status, explanation, satisfaction="unknown", candidates=(), selected=None):
            return StepResult(step.step_id, goal, status, explanation, satisfaction, resolved.capability,
                              step.dependencies, resolved.fresh_observation_required, candidates, selected)
        required = 2 if relation == "between" else 0 if relation in {"displacement","region"} else 1
        if resolved.fresh_observation_required:
            answer = result("requires_fresh_observation", "Re-ground after the earlier step updates the scene")
        elif relation in {"on top of", "above", "below"} or cmd.direction in {"up", "down"}:
            answer = result("unsupported_elevated_placement", "Only tabletop-supported destination objects are available")
        elif any(not c.supported for c in constraints):
            answer = result("unsupported_constraint", "The requested restriction has no geometric validation")
        elif any(m.status != "success" for m in (*grounded.global_constraints, *resolved.constraints)):
            answer = result("unresolved_protected_object", "Resolve all protected-object descriptions first")
        elif any(m.status == "multiple_matching_objects" for m in (*resolved.targets, *resolved.references)):
            answer = result("ambiguous_grounding", "Clarify the ambiguous target or reference")
        elif not t or any(i not in ids for i in (*t, *r, *protected)):
            answer = result("missing_target", "A grounded target is required")
        elif relation is None:
            answer = result("missing_destination" if cmd.destination is None else "unsupported_destination",
                            "A supported spatial relationship or explicit planar displacement is required")
        elif relation not in GOALS:
            answer = result("unsupported_relationship", "There is no tabletop placement predicate for this relationship")
        elif len(r) != required:
            answer = result("missing_reference", "The goal needs the specified distinct grounded references")
        elif set(t) & (set(r) | set(protected)):
            answer = result("contradictory_goal", "The target is also a reference or protected object")
        elif step.targets.quantifier != "single" or len(t) > 1:
            answer = result("requires_group_planning", "A common destination would conflict; allocate distinct footprints")
        elif relation == "displacement" and (distance is None or not math.isfinite(distance) or distance <= 0
                                             or cmd.direction not in DISPLACEMENT):
            answer = result("invalid_numerical_distance", "Supply a positive distance and planar direction")
        elif any(not _trusted(ids[i], cfg) for i in (*t, *r, *protected)):
            code = "insufficient_localization" if any(ids[i].world is None for i in (*t, *r, *protected)) else "unsupported_geometry"
            answer = result(code, "Reliable upright footprint and localization are required for these objects")
        else:
            target = ids[t[0]]
            refs = tuple(ids[i] for i in r)
            current = _validate(_position(target, goal.frame), goal, target, refs, objects, obs, occ, cfg, current=True)
            candidates = tuple(sorted((_validate(p, goal, target, refs, objects, obs, occ, cfg)
                                      for p in _points(goal, target, refs, obs, cfg)),
                                      key=lambda c: (bool(c.reasons), c.score, c.world_pose.position_m)))
            selected = next((c for c in candidates if not c.reasons), None)
            uncertain = {"unknown_occupancy", "indeterminate_relationship"}
            state = "unknown" if set(current.reasons) <= uncertain else "not_satisfied"
            if not current.reasons:
                answer = result("already_satisfied", "Current observed geometry meets the requested conditions",
                                "satisfied", candidates)
            elif selected:
                answer = result("candidate_available", "Geometric placement requires future motion validation",
                                state, candidates, selected)
            else:
                status = "unknown_occupancy" if any(c.reasons == ("unknown_occupancy",) for c in candidates) else "no_feasible_candidate"
                answer = result(status, "No sampled pose passed the geometric checks", state, candidates)
        output.append(answer)
    return finish(graph, occ, output[0].status if len(output) == 1 else "multi_step", output)
