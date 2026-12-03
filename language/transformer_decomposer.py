"""Hierarchical pretrained decomposition with no deterministic fallback."""

import math
import re
import tomllib
from dataclasses import dataclass, replace
from pathlib import Path
from time import perf_counter_ns

from .decomposer import AtomicStep, build_task, task_id
from .task_schema import Decomposition, Task
from .transformer_parser import TransformerInterpreter
from .validation import ACTIONS, NUMBER, UNITS, clean


CONFIG = Path(__file__).resolve().parents[1] / "configs" / "decomposition.toml"


@dataclass(frozen=True)
class DecompositionConfig:
    """Bounds and prompt for pretrained plan generation."""

    prompt: str
    max_plan_tokens: int
    max_steps: int

    def __post_init__(self) -> None:
        if not isinstance(self.prompt, str) or not self.prompt.strip():
            raise ValueError("A decomposition prompt is required")
        for name in ("max_steps", "max_plan_tokens"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")

    @classmethod
    def load(cls) -> "DecompositionConfig":
        """Load the frozen decomposition configuration."""
        with CONFIG.open("rb") as stream:
            return cls(**tomllib.load(stream)["transformer"])


def parse_plan(text: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Split generated serialization markers without interpreting original input."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("empty_generated_plan")
    text = re.sub(r"^\s*(?:steps|actions|command)\s*:\s*", "", text, flags=re.I)
    pieces = re.split(
        r"\s*(?:\n|;|(?<!\d)[.!?](?=\s+[A-Z])|,?\s+\b(?:and\s+)?(?:then|next(?!\s+to\b)|finally|followed by)\b|\s+(?=\d+[.)]\s))\s*",
        text, flags=re.I,
    )
    clauses, global_constraints = [], []
    for part in pieces:
        part = re.sub(r"^\s*(?:\d+[.)]|[-*]|first\b[,:]?)\s*", "", part, flags=re.I).strip()
        if not part:
            continue
        if part.lower().startswith("global:"):
            global_constraints.append(part.split(":", 1)[1].strip())
        else:
            clauses.append(part)
    if not clauses:
        raise ValueError("no_generated_actions")
    return tuple(clauses), tuple(global_constraints)


def _missing_sequence(instruction: str, clauses: tuple[str, ...]) -> bool:
    """Reject evident omissions without generating replacement actions."""
    original = instruction.lower()
    markers = re.findall(r"\b(?:then|next(?!\s+to\b)|finally|followed by)\b", original)
    verbs = "|".join(re.escape(verb) for verb in ACTIONS)
    markers += re.findall(rf"\band\s+(?:{verbs})\b", original)
    explicit_temporal = re.search(r"\b(?:before|after)\s+\w+ing\b", original)
    return len(clauses) < max(len(markers) + 1, 2 if explicit_temporal else 1)


class TransformerDecomposer:
    """Generate action clauses, then interpret them with the same loaded checkpoint."""

    def __init__(
        self, interpreter: TransformerInterpreter | None = None, config: DecompositionConfig | None = None,
    ) -> None:
        self.interpreter = interpreter if interpreter is not None else TransformerInterpreter()
        self.config = config if config is not None else DecompositionConfig.load()

    def decompose(self, instruction: str) -> Decomposition:
        """Return raw plan generation, atomic model answers and task validation."""
        start = perf_counter_ns()
        raw: dict = {}

        def finish(task: Task) -> Decomposition:
            return Decomposition(task, "transformer", raw, (perf_counter_ns() - start) / 1e6)

        try:
            plan, = self.interpreter._generate(
                [f"{self.config.prompt} {instruction}"], max_new_tokens=self.config.max_plan_tokens,
            )
        except Exception as error:
            return finish(Task(instruction, task_id(instruction), status="inference_failure",
                               validation_errors=(str(error),), requires_scene_grounding=False))
        raw["generated_plan"] = plan
        try:
            clauses, constraints = parse_plan(plan)
            if len(clauses) > self.config.max_steps:
                raise ValueError("too_many_generated_steps")
        except ValueError as error:
            return finish(Task(instruction, task_id(instruction), status="invalid_model_output",
                               validation_errors=(str(error),), requires_scene_grounding=False))
        raw["generated_clauses"] = clauses
        raw["generated_global_constraints"] = constraints
        errors = []
        if _missing_sequence(instruction, clauses):
            errors.append("missing_generated_steps")
        if (
            any(re.search(r"\b(?:before|after)\s+\w+ing\b", clause.lower()) for clause in clauses)
            or re.search(
                r"\bwhile\s+(?:moving|lifting|grasping|releasing|placing|shifting|picking)\b",
                instruction.lower(),
            )
        ):
            errors.append("ambiguous_generated_execution_order")
        atoms, raw_steps = [], []
        for clause in clauses:
            prediction = self.interpreter.interpret(clause)
            raw_steps.append(prediction.record())
            command = prediction.command
            generated_target = (prediction.raw_output or {}).get("target")
            atoms.append(AtomicStep(command, clean(generated_target) if generated_target else None))
        raw["atomic_predictions"] = raw_steps
        task = build_task(
            instruction, tuple(atoms), global_constraints=constraints, errors=tuple(errors),
            ordered="ambiguous_generated_execution_order" not in errors,
        )
        words = set(re.findall(r"[a-z0-9]+", instruction.lower()))
        words.update(word[:-1] for word in tuple(words) if word.endswith("s"))
        distances = {
            (float(magnitude), UNITS[unit])
            for magnitude, unit in re.findall(rf"(?<![\w.])({NUMBER})\s*([a-z]+)\b", instruction.lower())
            if unit in UNITS and math.isfinite(float(magnitude))
        }
        for step in task.steps:
            objects = (*step.targets.members, *step.references)
            if any(
                mention.descriptor and set(re.findall(r"[a-z0-9]+", mention.descriptor.description)) - words
                for mention in objects
            ):
                errors.append(f"{step.step_id}:generated_object_without_source_evidence")
            if step.command.destination and set(re.findall(r"[a-z0-9]+", step.command.destination)) - words:
                errors.append(f"{step.step_id}:generated_destination_without_source_evidence")
            distance = step.command.distance
            if distance and (distance.value, distance.unit) not in distances:
                errors.append(f"{step.step_id}:generated_distance_without_source_evidence")
        restrictions = (*task.global_constraints, *(item for step in task.steps for item in step.constraints))
        if any(set(re.findall(r"[a-z0-9]+", restriction.text)) - words for restriction in restrictions):
            errors.append("generated_constraint_without_source_evidence")
        if any("missing_generated_steps" == error or "without_source_evidence" in error for error in errors):
            task = replace(task, status="invalid_model_output",
                           validation_errors=tuple(dict.fromkeys((*task.validation_errors, *errors))))
        return finish(task)
