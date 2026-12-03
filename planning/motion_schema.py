"""Motion planning contracts. All angular quantities are radians."""
from dataclasses import dataclass

from .schema import Action, GraspCandidate
from .transforms import Transform
from language.task_schema import Constraint, Dependency

JointVector = tuple[float, ...]


@dataclass(frozen=True)
class RobotState:
    positions_rad: JointVector
    velocities_rad_s: JointVector
    jaw_width_m: float
    scene_id: str
    frame_id: int
    timestamp_s: float


@dataclass(frozen=True)
class Contact:
    kind: str
    link: str
    obstacle: str
    separation_m: float


@dataclass(frozen=True)
class StateCheck:
    valid: bool
    reasons: tuple[str, ...] = ()
    clearance_m: float | None = None
    protected_m: float | None = None
    carried_m: float | None = None
    unknown_depth: bool = False
    contacts: tuple[Contact, ...] = ()
    tcp: Transform | None = None
    object_pose: Transform | None = None


@dataclass(frozen=True)
class EdgeCheck:
    valid: bool
    reasons: tuple[str, ...] = ()
    clearance_m: float | None = None
    contacts: tuple[Contact, ...] = ()
    sampled: int = 0
    first_rejected: JointVector | None = None


@dataclass(frozen=True)
class Search:
    status: str
    algorithm: str
    direct: EdgeCheck
    raw: tuple[JointVector, ...] = ()
    smooth: tuple[JointVector, ...] = ()
    iterations: int = 0
    tree_nodes: int = 0
    latency_ms: float = 0.
    clearance_before_m: float | None = None
    clearance_after_m: float | None = None


@dataclass(frozen=True)
class Sample:
    time_s: float
    positions_rad: JointVector
    velocities_rad_s: JointVector
    accelerations_rad_s2: JointVector
    jaw_width_m: float
    segment: str
    tcp: Transform | None = None
    object_pose: Transform | None = None


@dataclass(frozen=True)
class Segment:
    name: str
    phase: str
    start_rad: JointVector
    goal_rad: JointVector
    search: Search
    samples: tuple[Sample, ...] = ()
    audit: str = "pending"
    reasons: tuple[str, ...] = ()
    clearance_m: float | None = None
    protected_m: float | None = None
    carried_m: float | None = None
    audit_checks: int = 0
    unknown_depth: bool = False


@dataclass(frozen=True)
class MotionPlan:
    instruction: str
    environment: str
    initial_state: RobotState
    status: str
    reasons: tuple[str, ...]
    seed: int
    candidate: GraspCandidate | None = None
    segments: tuple[Segment, ...] = ()
    actions: tuple[Action, ...] = ()
    protected_ids: tuple[str, ...] = ()
    constraints: tuple[Constraint, ...] = ()
    deferred: tuple[tuple[str, tuple[Dependency,...]], ...] = ()
    collision_checks: int = 0
    collision_ms: float = 0.
    latency_ms: float = 0.
    duration_s: float = 0.
