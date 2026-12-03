"""Observation-scoped, serializable planning outputs."""
from dataclasses import dataclass

from grounding.frames import Point3
from grounding.grounder import GroundedTask
from language.task_schema import Constraint, Dependency, TargetGroup
from spatial.contracts import AbsoluteCartesian, GripperAction, Pose
from .transforms import Transform


@dataclass(frozen=True)
class Waypoint:
    name: str
    pose: Pose
    jaw_width_m: float
    object_state: str
    carried_pose: Transform | None = None


@dataclass(frozen=True)
class Endpoint:
    name: str
    joints_rad: tuple[float,...] = ()
    position_error_m: float | None = None
    orientation_error_rad: float | None = None
    raw_limit_exceedances: int = 0
    joint_margin_rad: float | None = None
    ik_status: str = "not_checked"
    collision_status: str = "not_checked"
    failures: tuple[str,...] = ()
    minimum_obstacle_gap_m: float | None = None
    unknown_depth: bool = False


@dataclass(frozen=True)
class GraspCandidate:
    candidate_id: str
    frame_id: int
    timestamp_s: float
    target_id: str
    binding_id: str | None
    geometry: str
    dimensions_m: Point3
    uncertainty_m: float
    strategy: str
    approach_world: Point3
    orientation_xyzw: tuple[float,float,float,float]
    estimated_contacts_world: tuple[Point3,Point3]
    closing_width_m: float
    opening_width_m: float
    source_object_frame: Transform
    object_to_tcp: Transform
    desired_object_pose: Pose | None
    waypoints: tuple[Waypoint,...]
    limitations: tuple[str,...]
    endpoints: tuple[Endpoint,...] = ()
    rejections: tuple[str,...] = ()
    scores: tuple[tuple[str,float],...] = ()
    score: float | None = None


@dataclass(frozen=True)
class Action:
    name: str
    command: AbsoluteCartesian | GripperAction | None = None
    checkpoint_requirement: str | None = None
    verification_status: str | None = None
    joints_rad: tuple[float,...] | None = None
    force_limit_n_per_finger: float | None = None
    speed_limit_m_s_per_finger: float | None = None


@dataclass(frozen=True)
class StepPlan:
    step_id: str
    status: str
    target_ids: tuple[str,...]
    target_group: TargetGroup
    protected_ids: tuple[str,...]
    protected_clearance_m: float
    dependencies: tuple[Dependency,...]
    constraints: tuple[Constraint,...]
    candidates: tuple[GraspCandidate,...] = ()
    selected_id: str | None = None
    actions: tuple[Action,...] = ()
    reasons: tuple[str,...] = ()
    fresh_observation_required: bool = False
    pending_checks: tuple[str,...] = ()


@dataclass(frozen=True)
class Plan:
    instruction: str
    grounding: GroundedTask
    environment: str
    scene_id: str
    frame_id: int
    timestamp_s: float | None
    status: str
    steps: tuple[StepPlan,...]
    generation_ms: float
    ik_ms: float
    collision_ms: float
    total_ms: float
