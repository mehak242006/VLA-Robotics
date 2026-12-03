"""Execution records, with no simulator fixture identities."""
from dataclasses import dataclass, field
from typing import Callable

from planning.motion_schema import MotionPlan, RobotState


@dataclass(frozen=True)
class Event:
    time_s: float
    wall_offset_ms: float
    name: str
    state: str
    severity: str
    reason: str
    observation_id: str | None = None
    plan_id: str | None = None
    data: dict = field(default_factory=dict)


@dataclass(frozen=True)
class ExecutionSample:
    time_s: float
    segment: str
    commanded_rad: tuple
    measured_rad: tuple
    commanded_tcp_m: tuple | None
    tcp_m: tuple
    jaw_m: float
    finger_force_n: tuple
    joint_error_rad: float
    tcp_error_m: float | None


@dataclass(frozen=True)
class Condition:
    name: str
    value: str
    reason: str
    measured: float | None = None
    uncertainty: float | None = None


@dataclass(frozen=True)
class Recovery:
    reason: str
    policy: str
    attempt: int
    time_s: float
    elapsed_ms: float = 0.


@dataclass
class Result:
    task_id: str
    instruction: str
    environment: str
    seed: int
    backends: dict
    status: str = "idle"
    reason: str = ""
    attempts: int = 0
    motors_started: bool = False
    initial: dict | None = None
    final: dict | None = None
    symbolic_task: object = None
    grounding: object = None
    goal: object = None
    motion: MotionPlan | None = None
    events: list[Event] = field(default_factory=list)
    trace: list[ExecutionSample] = field(default_factory=list)
    recovery: list[Recovery] = field(default_factory=list)
    verification: list[Condition] = field(default_factory=list)
    monitoring: dict = field(default_factory=dict)
    durations_ms: dict = field(default_factory=dict)
    elapsed_sim_s: float = 0.
    elapsed_wall_ms: float = 0.
    final_robot: RobotState | None = None


EventCallback = Callable[[Event], None]
