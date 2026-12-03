"""Resolve language descriptors against frame-local observations."""
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter_ns
import math
import tomllib
from .scene_objects import SceneObject
from language.schema import Command, ObjectDescription, SpatialFrame, explicit_spatial_frame
from language.task_schema import Task

ALIASES = {"block": "cube", "toy block": "cube", "ball": "sphere", "box": "cuboid",
           "cardboard box": "package", "cardboard package": "package", "cup": "mug",
           "coffee mug": "mug", "stationery container": "container", "cylindrical container": "container"}

@dataclass(frozen=True)
class Candidate:
    observation_id: str
    score: float
    similarity: float | None
    compatibility: float
    quality: float
    explanation: tuple[str, ...]

@dataclass(frozen=True)
class Match:
    status: str
    ids: tuple[str, ...] = ()
    rankings: tuple[Candidate, ...] = ()
    clarification: str | None = None

@dataclass(frozen=True)
class GroundedStep:
    step_id: str
    targets: tuple[Match, ...]
    references: tuple[Match, ...]
    constraints: tuple[Match, ...]
    capability: str
    fresh_observation_required: bool

@dataclass(frozen=True)
class GroundedTask:
    task: Task
    mode: str
    frame_id: int
    spatial_frame: SpatialFrame
    status: str
    steps: tuple[GroundedStep, ...]
    global_constraints: tuple[Match, ...]
    latency_ms: float

class Grounder:
    """Pure observation-to-language association. Never invokes motion control."""

    def __init__(self, mode="deterministic", semantic=None, config=None):
        if mode not in {"deterministic", "semantic", "hybrid"} or (mode != "deterministic" and semantic is None):
            raise ValueError("Select a grounding mode with the required scorer")
        self.mode, self.semantic = mode, semantic
        path = Path(__file__).resolve().parents[1]/"configs/grounding.toml"
        self.settings = config if config is not None else tomllib.loads(path.read_text())

    def match(self, desc: ObjectDescription | None, objects: tuple[SceneObject, ...], *,
              all_matches: bool = False, excluded: tuple[str, ...] = (),
              frame: SpatialFrame = "robot_base") -> Match:
        """Filter contradictions and rank candidates, preserving unresolved ties."""
        if not desc:
            return Match("unresolved_symbolic_reference")
        settings = self.settings
        try:
            similarities = self.semantic.scores(desc.description, objects) if self.semantic else {}
        except Exception as error:
            return Match("neural_inference_failure", clarification=str(error))
        ranked, unknown = [], False
        by_id = {obj.observation_id: obj for obj in objects}
        category = ALIASES.get(desc.category, desc.category)
        for obj in objects:
            if obj.observation_id in excluded:
                continue
            seen = ALIASES.get(obj.category, obj.category)
            if seen is None and obj.geometry == "upright_cube_fit":
                seen = "cube"
            checks = [(desc.color, obj.color, "color")]
            if category not in (None, "object"):
                checks.append((category, seen, "category"))
            evidence = tuple(f"{name}:{'unknown' if got is None else 'compatible' if want == got else 'contradictory'}"
                             for want,got,name in checks if want)
            if self.mode != "semantic":
                if any(item.endswith(":contradictory") for item in evidence):
                    continue
                if any(item.endswith(":unknown") for item in evidence):
                    unknown = True
                    if self.mode == "deterministic":
                        continue
            compatibility = sum(item.endswith(":compatible") for item in evidence) / max(len(evidence),1)
            similarity = similarities.get(obj.observation_id)
            quality = 0 if obj.uncertainty_m is None else 1/(1+obj.uncertainty_m/0.01)
            score = compatibility if self.mode == "deterministic" else similarity
            if self.mode == "hybrid":
                score = settings["semantic_weight"]*similarity + settings["attribute_weight"]*compatibility + settings["quality_weight"]*quality
            ranked.append(Candidate(obj.observation_id, score, similarity, compatibility, quality, evidence))
        ranked.sort(key=lambda row: (-row.score, row.observation_id))
        rankings = tuple(ranked)
        ranked = [row for row in ranked if row.similarity is None or row.similarity >= settings["min_similarity"]]
        if not ranked:
            return Match("unsupported_attribute" if unknown else "object_not_found", rankings=rankings)
        if desc.position or desc.size:
            if desc.position:
                if desc.position not in {"leftmost","rightmost","frontmost","backmost"}:
                    return Match("unsupported_attribute", rankings=rankings)
                axis = 1 if desc.position in {"leftmost","rightmost"} else 0
                sign = 1 if desc.position in {"leftmost","frontmost"} else -1
                values = [getattr(by_id[r.observation_id], "world" if frame == "world" else "base") for r in ranked]
                scores = [None if v is None else sign*v[axis] for v in values]
                tolerance = settings["position_tie_m"]
            else:
                smaller = {"small","smaller","smallest","tiny","shortest","short"}
                larger = {"large","larger","largest","big","bigger","biggest","tall","tallest"}
                if desc.size not in smaller | larger:
                    return Match("unsupported_attribute", rankings=rankings)
                comparative = {"small","smaller","tiny","short","large","larger","big","bigger","tall"}
                if desc.size in comparative and len(ranked)<2:
                    return Match("requires_scene_information", rankings=rankings)
                dims = [by_id[r.observation_id].dimensions for r in ranked]
                sign = -1 if desc.size in smaller else 1
                scores = [None if not v else sign*(v[2] if desc.size in {"short","shortest","tall","tallest"} else math.prod(v)) for v in dims]
                tolerance = max((abs(x) for x in scores if x is not None), default=0)*settings["volume_tie_fraction"]
            if any(x is None for x in scores):
                return Match("insufficient_localization", rankings=rankings)
            best = max(scores)
            ranked = [row for row,value in zip(ranked,scores) if best-value <= tolerance]
        elif self.mode != "deterministic" and not all_matches:
            # An explicit description satisfied by several observations still needs clarification.
            if sum(r.compatibility == 1 for r in ranked) < 2:
                ranked = [r for r in ranked if ranked[0].score-r.score <= settings["score_margin"]]
        ids = tuple(r.observation_id for r in ranked)
        if len(ids) != 1 and not all_matches:
            return Match("multiple_matching_objects", rankings=rankings,
                         clarification="Specify a distinct attribute, such as the leftmost or smallest object.")
        return Match("success", ids, rankings)

    def ground(self, task: Task, objects: tuple[SceneObject, ...], frame_id: int) -> GroundedTask:
        """Preserve language dependencies and record scene/capability readiness separately."""
        start = perf_counter_ns()
        frame = task.spatial_frame
        def result(status, steps=(), restrictions=()):
            return GroundedTask(task,self.mode,frame_id,frame,status,tuple(steps),tuple(restrictions),
                                (perf_counter_ns()-start)/1e6)
        if any(obj.frame_id != frame_id for obj in objects) or len({o.observation_id for o in objects}) != len(objects):
            return result("stale_frame")
        if frame == "camera_optical" or explicit_spatial_frame(task.original_instruction) == "camera_optical":
            frame = "camera_optical"
            return result("unsupported_spatial_frame")
        if task.status != "success":
            return result({"ambiguous":"ambiguous_language","contradictory":"contradictory_constraints"}.get(task.status,"language_failure"))
        bindings, steps, failures, updated, by_id = {}, [], [], set(), {o.observation_id:o for o in objects}
        def bind(mention, many=False):
            if mention.state in {"unresolved","ambiguous"}:
                return Match("unresolved_symbolic_reference")
            if mention.binding_id in bindings:
                return bindings[mention.binding_id]
            if mention.state == "bound":
                return Match("unresolved_symbolic_reference")
            excluded = tuple(oid for key in mention.excluded_ids for oid in getattr(bindings.get(key),"ids",()))
            match = self.match(mention.descriptor,objects,all_matches=many,excluded=excluded,frame=frame)
            if mention.binding_id and match.status == "success":
                bindings[mention.binding_id] = match
            return match
        def protect(constraints):
            return tuple(self.match(c.object,objects,frame=frame) for c in constraints if c.object)
        global_matches = protect(task.global_constraints)
        failures.extend(m.status for m in global_matches if m.status != "success")
        for step in task.steps:
            group = step.targets
            many = group.quantifier in {"all","exact","unspecified"}
            targets = tuple(bind(m,many) for m in group.members)
            references = tuple(bind(m) for m in step.references)
            restrictions = protect(step.constraints)
            for role, matches in (("target",targets),("reference",references),("constraint",restrictions)):
                failures.extend("ambiguous_"+role if m.status == "multiple_matching_objects" else m.status
                                for m in matches if m.status != "success")
            tids = {oid for m in targets for oid in m.ids}
            rids = {oid for m in references for oid in m.ids}
            protected = {oid for m in (*global_matches,*restrictions) for oid in m.ids}
            if tids & rids or (step.command.action != "release" and tids & protected):
                failures.append("contradictory_constraints")
            fresh = bool(updated & (tids | rids)) or any(d.kind == "updated_spatial_reference" for d in step.dependencies)
            if step.command.action in {"pick","move","place","lift","release"}:
                updated.update(tids)
            capability = assess(step.command, tuple(by_id[i] for i in tids), many, fresh)
            if many and (group.quantifier != "exact" or len(tids) != group.quantity):
                failures.append("requires_scene_information")
            steps.append(GroundedStep(step.step_id,targets,references,restrictions,capability,fresh))
        return result(failures[0] if failures else "success",steps,global_matches)

def assess(command: Command, targets: tuple[SceneObject, ...],
           quantified: bool = False, fresh: bool = False) -> str:
    """Current hardware capability, independent of linguistic/grounding success."""
    if command.relationship in {"on top of","above"}:
        return "unsupported_physical_capability"
    if not targets or quantified or fresh:
        return "requires_scene_information"
    if any(o.category not in (None,"cube","block") for o in targets):
        return "unsupported_physical_capability"
    if any(o.world is None or o.geometry != "upright_cube_fit" for o in targets):
        return "insufficient_localization"
    if command.relationship or command.direction or command.destination or command.constraints:
        return "requires_future_planning"
    return "supported_physical_primitive"
