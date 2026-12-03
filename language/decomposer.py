"""Assemble typed Phase 5A steps with language-level identities and dependencies."""

import hashlib
import re
from dataclasses import dataclass, replace

from .reference_resolution import Discourse
from .schema import Command, explicit_spatial_frame
from .task_schema import Constraint, Dependency, Task, TaskStep
from .task_validation import validate_task
from .validation import clean, descriptor


@dataclass(frozen=True)
class AtomicStep:
    """One backend-supplied atomic command and its generated or parsed mentions."""

    command: Command
    target_phrase: str | None = None
    reference_phrases: tuple[str, ...] = ()
    constraint_phrases: tuple[str, ...] = ()


def constraint(phrase: str) -> Constraint:
    """Classify a supported linguistic restriction and retain its source text."""
    text = clean(phrase)
    if text in {"slowly", "move slowly", "go slowly"}:
        return Constraint("slow", text)
    if text in {"maintain object orientation", "maintain orientation", "keep its orientation",
                "without rotating it", "without turning it", "without tilting it", "while keeping it upright"}:
        return Constraint("preserve_orientation", text)
    if text in {"do not stack objects", "never stack objects", "without stacking objects"}:
        return Constraint("no_stack", text)
    match = re.fullmatch(r"(?:do not move|without (?:moving|disturbing)|avoid(?: disturbing)?) (.+)", text)
    if match:
        obj, conflicts = descriptor(match[1])
        if obj and not conflicts:
            return Constraint("avoid" if text.startswith("avoid") else "no_move", text, obj)
    match = re.fullmatch(r"keep (.+) (?:in (?:its|their) original position|where (?:it is|they are))", text)
    if match:
        obj, conflicts = descriptor(match[1])
        if obj and not conflicts:
            return Constraint("no_move", text, obj)
    return Constraint("unsupported", text, supported=False)


def task_id(instruction: str) -> str:
    """Provide a stable, task-local identifier for an input string."""
    return "task-" + hashlib.sha256(instruction.encode()).hexdigest()[:16]


def build_task(
    instruction: str, atoms: tuple[AtomicStep, ...], *,
    global_constraints: tuple[str, ...] = (), errors: tuple[str, ...] = (),
    ordered: bool = True,
) -> Task:
    """Bind mentions and compose dependency metadata without physical coordinates."""
    context = Discourse()
    steps = []
    for atom in atoms:
        command = atom.command
        phrase = atom.target_phrase or (command.target.description if command.target else "")
        group = context.targets(phrase)
        ref_phrases = atom.reference_phrases or tuple(ref.description for ref in command.references)
        references = tuple(context.mention(text) for text in ref_phrases)
        only_pronoun = command.status == "ambiguous" and command.ambiguity == ("unresolved_pronoun",)
        resolved_mentions = all(m.state not in {"unresolved", "ambiguous"} for m in (*group.members, *references))
        if resolved_mentions and only_pronoun and not command.validation_errors:
            command = replace(command, status="success", ambiguity=())
        if phrase and group.members[0].descriptor is not None:
            command = replace(command, target=group.members[0].descriptor)
        if references and all(ref.descriptor for ref in references):
            command = replace(command, references=tuple(ref.descriptor for ref in references))
        step_id = f"step-{len(steps) + 1}"
        dependencies = [Dependency(steps[-1].step_id, "sequence")] if steps and ordered else []
        for reference in references:
            if reference.binding_id in context.updated:
                edge = Dependency(context.updated[reference.binding_id], "updated_spatial_reference", reference.binding_id)
                if edge not in dependencies:
                    dependencies.append(edge)
        steps.append(TaskStep(
            step_id, command, group, references, tuple(dependencies),
            tuple(constraint(text) for text in (*command.constraints, *atom.constraint_phrases)),
            bool(command.relationship),
        ))
        context.remember(group, step_id, changes_position=ordered and command.action in {"pick", "lift", "move", "place"})
    task = Task(
        instruction, task_id(instruction), tuple(steps), tuple(constraint(text) for text in global_constraints),
        validation_errors=errors, spatial_frame=explicit_spatial_frame(instruction),
    )
    return validate_task(task)
