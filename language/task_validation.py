"""Validate ordered symbolic tasks and preserve actionable diagnostics."""

from dataclasses import replace
from graphlib import CycleError, TopologicalSorter

from .task_schema import Task
from .validation import ACTIONS


def validate_task(task: Task) -> Task:
    """Check structure, dependencies, ambiguity, and language-only contradictions."""
    errors = list(task.validation_errors)
    unsupported = list(task.unsupported_operations)
    ids = [step.step_id for step in task.steps]
    if not ids:
        errors.append("empty_task")
    if len(set(ids)) != len(ids) or any(not step_id for step_id in ids):
        errors.append("duplicate_or_empty_step_id")
    order = {step_id: index for index, step_id in enumerate(ids)}
    graph = TopologicalSorter()
    known_bindings = {}
    for index, step in enumerate(task.steps):
        graph.add(step.step_id)
        for dep in step.dependencies:
            if dep.step_id not in order or dep.step_id == step.step_id:
                errors.append(f"{step.step_id}:invalid_dependency")
                if dep.step_id == step.step_id:
                    graph.add(step.step_id, dep.step_id)
                continue
            graph.add(step.step_id, dep.step_id)
            if order[dep.step_id] >= index:
                errors.append(f"{step.step_id}:dependency_out_of_order")
            if dep.kind == "updated_spatial_reference":
                producer = task.steps[order[dep.step_id]]
                if not dep.binding_id or not (
                    producer.command.action in {"pick", "lift", "move", "place"}
                    and step.evaluate_relation_at_execution
                    and any(item.binding_id == dep.binding_id for item in producer.targets.members)
                    and any(item.binding_id == dep.binding_id for item in step.references)
                ):
                    errors.append(f"{step.step_id}:invalid_spatial_binding")
            elif dep.kind != "sequence":
                errors.append(f"{step.step_id}:invalid_dependency_kind")
        if step.command.status != "success":
            errors.extend(f"{step.step_id}:{reason}" for reason in step.command.validation_errors)
            if step.command.status == "unsupported":
                unsupported.append(step.command.original_instruction)
            elif step.command.status == "ambiguous":
                errors.append(f"{step.step_id}:ambiguous_argument")
            elif step.command.status in {"invalid_model_output", "inference_failure"}:
                errors.append(f"{step.step_id}:{step.command.status}")
            elif step.command.status == "incomplete":
                errors.append(f"{step.step_id}:incomplete_step")
        if step.command.action not in set(ACTIONS.values()):
            errors.append(f"{step.step_id}:missing_or_invalid_action")
        if not step.targets.members:
            errors.append(f"{step.step_id}:missing_targets")
        if step.targets.quantifier == "exact" and (step.targets.quantity is None or step.targets.quantity < 1):
            errors.append(f"{step.step_id}:invalid_quantity")
        if step.command.action in {"move", "place"} and not (
            step.command.relationship or step.command.destination
            or step.command.action == "move" and step.command.direction
        ):
            errors.append(f"{step.step_id}:missing_destination")
        expected_refs = 2 if step.command.relationship == "between" else int(bool(step.command.relationship))
        if len(step.references) != expected_refs:
            errors.append(f"{step.step_id}:invalid_reference_count")
        target_ids = {member.binding_id for member in step.targets.members if member.binding_id}
        if any(reference.binding_id in target_ids for reference in step.references):
            errors.append(f"{step.step_id}:contradictory_self_reference")
        for mention in (*step.targets.members, *step.references):
            if mention.state in {"ambiguous", "unresolved"}:
                errors.append(f"{step.step_id}:{mention.state}_linguistic_reference")
            if mention.state == "bound" and (
                mention.binding_id not in known_bindings or known_bindings[mention.binding_id] != mention.descriptor
            ):
                errors.append(f"{step.step_id}:invalid_reference_binding")
            if mention.state in {"introduced", "bound"} and (not mention.binding_id or mention.descriptor is None):
                errors.append(f"{step.step_id}:invalid_reference_binding")
            if mention.binding_id:
                known_bindings.setdefault(mention.binding_id, mention.descriptor)

        for restriction in (*task.global_constraints, *step.constraints):
            if not restriction.supported:
                unsupported.append(restriction.text)
            if restriction.kind == "no_stack" and step.command.relationship == "on top of":
                errors.append(f"{step.step_id}:contradictory_stack_constraint")
            if restriction.kind in {"no_move", "avoid"} and restriction.object and step.command.action != "release":
                if any(member.descriptor == restriction.object for member in step.targets.members):
                    errors.append(f"{step.step_id}:contradictory_object_constraint")
    try:
        tuple(graph.static_order())
    except CycleError:
        errors.append("cyclic_dependencies")

    if task.status in {"inference_failure", "invalid_model_output"}:
        status = task.status
    elif any("contradictory_" in code for code in errors):
        status = "contradictory"
    elif any("inference_failure" in code for code in errors):
        status = "inference_failure"
    elif any(
        part in code for code in errors
        for part in ("invalid_model_output", "dependency", "cyclic_", "duplicate_", "invalid_reference_binding", "invalid_spatial_binding")
    ):
        status = "invalid_model_output"
    elif any("ambiguous" in code or "unresolved_linguistic_reference" in code for code in errors):
        status = "ambiguous"
    elif unsupported:
        status = "unsupported"
    elif errors:
        status = "incomplete"
    else:
        status = "success"
    return replace(
        task, status=status, validation_errors=tuple(dict.fromkeys(errors)),
        unsupported_operations=tuple(dict.fromkeys(unsupported)), requires_scene_grounding=bool(task.steps),
    )
