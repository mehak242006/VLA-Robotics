"""Typed task graph for language decomposition without scene access."""

from dataclasses import asdict, dataclass
from typing import Literal, Protocol

from .schema import Command, ObjectDescription, SpatialFrame


TaskStatus = Literal[
    "success", "ambiguous", "incomplete", "unsupported", "contradictory",
    "invalid_model_output", "inference_failure",
]


@dataclass(frozen=True)
class ObjectBinding:
    """Symbolic object mention, identity and resolution state."""

    mention: str
    descriptor: ObjectDescription | None = None
    binding_id: str | None = None
    state: Literal["introduced", "bound", "scene", "ambiguous", "unresolved"] = "introduced"
    excluded_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class TargetGroup:
    """One or more descriptors or a symbolic collection requiring grounding."""

    members: tuple[ObjectBinding, ...]
    quantifier: Literal["single", "explicit", "all", "exact", "unspecified"] = "single"
    quantity: int | None = None


@dataclass(frozen=True)
class Constraint:
    """A linguistic restriction retained for future planning."""

    kind: str
    text: str
    object: ObjectDescription | None = None
    supported: bool = True


@dataclass(frozen=True)
class Dependency:
    """Ordering edge or need for a prior step's updated object state."""

    step_id: str
    kind: Literal["sequence", "updated_spatial_reference"]
    binding_id: str | None = None


@dataclass(frozen=True)
class TaskStep:
    """A Phase 5A action with symbolic arguments and dependency metadata."""

    step_id: str
    command: Command
    targets: TargetGroup
    references: tuple[ObjectBinding, ...] = ()
    dependencies: tuple[Dependency, ...] = ()
    constraints: tuple[Constraint, ...] = ()
    evaluate_relation_at_execution: bool = False


@dataclass(frozen=True)
class Task:
    """Validated symbolic task. Scene grounding and physical planning are separate."""

    original_instruction: str
    task_id: str
    steps: tuple[TaskStep, ...] = ()
    global_constraints: tuple[Constraint, ...] = ()
    status: TaskStatus = "success"
    validation_errors: tuple[str, ...] = ()
    unsupported_operations: tuple[str, ...] = ()
    requires_scene_grounding: bool = True
    spatial_frame: SpatialFrame = "robot_base"


@dataclass(frozen=True)
class Decomposition:
    """A task with backend provenance and the measured interpretation latency."""

    task: Task
    mode: str
    raw_output: dict | None
    inference_ms: float

    def record(self) -> dict:
        """Serialize the task and provenance for JSON."""
        return asdict(self)


class TaskDecomposer(Protocol):
    """Common interface for separately selectable decomposition engines."""

    def decompose(self, instruction: str) -> Decomposition:
        """Produce a symbolic task from one English instruction."""
        ...
