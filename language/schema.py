"""Typed single-step command and interpreter contracts."""

from dataclasses import asdict, dataclass
import re
from typing import Literal, Protocol


Status = Literal["success", "ambiguous", "incomplete", "unsupported", "invalid_model_output", "inference_failure"]
SpatialFrame = Literal["robot_base", "world", "camera_optical"]


def explicit_spatial_frame(instruction: str) -> SpatialFrame:
    """Detect an explicit view/world qualifier without interpreting directions."""
    if re.search(
        r"\b(?:camera|image|screen|viewer)[ -](?:relative|left|right|view|frame)"
        r"|\b(?:from|in) (?:the )?(?:camera|image|viewer)(?:'s)? (?:view|perspective|frame)\b",
        instruction, re.I,
    ):
        return "camera_optical"
    if re.search(r"\b(?:world frame|world-relative|world coordinates)\b", instruction, re.I):
        return "world"
    return "robot_base"


@dataclass(frozen=True)
class ObjectDescription:
    """Normalized referring phrase with explicitly stated attributes."""

    description: str
    color: str | None
    category: str | None
    size: str | None
    position: str | None


@dataclass(frozen=True)
class Distance:
    """An explicit magnitude and its source unit."""

    value: float
    unit: str


@dataclass(frozen=True)
class Command:
    """One interpreted action. No scene grounding or execution is implied."""

    original_instruction: str
    action: str | None = None
    target: ObjectDescription | None = None
    references: tuple[ObjectDescription, ...] = ()
    relationship: str | None = None
    direction: str | None = None
    distance: Distance | None = None
    destination: str | None = None
    constraints: tuple[str, ...] = ()
    status: Status = "success"
    ambiguity: tuple[str, ...] = ()
    validation_errors: tuple[str, ...] = ()
    requires_scene_resolution: bool = False
    spatial_frame: SpatialFrame = "robot_base"


@dataclass(frozen=True)
class Interpretation:
    """Validated command plus model or baseline provenance."""

    command: Command
    mode: str
    raw_output: dict[str, str] | None
    inference_ms: float

    def record(self) -> dict:
        """Return JSON-compatible result fields."""
        return asdict(self)


class CommandInterpreter(Protocol):
    """Common language interpretation interface."""

    def interpret(self, instruction: str) -> Interpretation:
        """Interpret one instruction without accessing a robot or a scene."""
        ...
