"""Exercise symbolic task graphs and opt-in real pretrained decomposition."""

import os
from dataclasses import replace

import pytest

from examples.decomposition_evaluation import evaluate, read_dataset, summarize
from language.baseline_decomposer import BaselineDecomposer
from language.schema import Command, Interpretation
from language.task_schema import Dependency
from language.task_validation import validate_task
from language.transformer_decomposer import DecompositionConfig, TransformerDecomposer, parse_plan


def baseline(instruction: str):
    return BaselineDecomposer().decompose(instruction).task


@pytest.mark.parametrize("instruction", [
    "Before lifting the red cube, grab the white ring.",
    "Lift the red cube after grabbing the white ring.",
    "After grasping the white ring, lift the red cube.",
    "Grab the white ring before lifting the red cube.",
    "First grab the white ring, then lift the red cube.",
    "Grab the white ring, followed by lifting the red cube.",
    "Grab the white ring and lift the red cube.",
])
def test_temporal_order_and_unique_step_ids(instruction: str) -> None:
    task = baseline(instruction)
    assert task.status == "success"
    assert [step.command.action for step in task.steps] == ["grasp", "lift"]
    assert [step.step_id for step in task.steps] == ["step-1", "step-2"]
    assert task.steps[1].dependencies == (Dependency("step-1", "sequence"),)


def test_groups_quantifiers_and_plural_reference() -> None:
    task = baseline("Move the red and yellow blocks next to the green cube, then lift them.")
    assert task.status == "success"
    first, second = task.steps
    assert first.targets.quantifier == "explicit" and first.targets.quantity is None
    assert [member.descriptor.description for member in first.targets.members] == ["red block", "yellow block"]
    assert [item.binding_id for item in first.targets.members] == [item.binding_id for item in second.targets.members]
    assert all(item.state == "bound" for item in second.targets.members)
    task = baseline("Place both orange cubes behind the blue block.")
    assert task.status == "success"
    group = task.steps[0].targets
    assert group.quantifier == "exact" and group.quantity == 2 and len(group.members) == 1
    assert group.members[0].state == "scene"
    group = baseline("Move every cylinder away from the green object.").steps[0].targets
    assert group.quantifier == "all" and group.quantity is None
    group = baseline("Lift the red blocks and the yellow cubes.").steps[0].targets
    assert group.quantifier == "unspecified" and group.quantity is None
    assert all(member.state == "scene" for member in group.members)


def test_singular_coreference_and_repeated_identity() -> None:
    task = baseline("Pick up the blue block, then lift it, then release the same blue block.")
    assert task.status == "success"
    members = [step.targets.members[0] for step in task.steps]
    assert {member.binding_id for member in members} == {"object-1"}
    assert [member.state for member in members] == ["introduced", "bound", "bound"]
    other = baseline("Lift the blue block, then release the other block.")
    assert other.status == "success" and other.requires_scene_grounding
    assert other.steps[1].targets.members[0].excluded_ids == ("object-1",)


def test_ambiguous_pronoun_and_concurrent_order() -> None:
    task = baseline("Move the blue block beside the green cube, then lift it.")
    assert task.status == "ambiguous"
    assert task.steps[1].targets.members[0].binding_id is None
    task = baseline("Lift the yellow cube while grasping the red ring.")
    assert task.status == "ambiguous" and len(task.steps) == 2
    assert not any(step.dependencies for step in task.steps)


def test_dynamic_dependency_uses_last_writer() -> None:
    task = baseline(
        "Move the blue block right, then move the blue block up, "
        "then place the red block behind the blue block."
    )
    assert task.status == "success"
    step = task.steps[-1]
    assert step.evaluate_relation_at_execution
    assert Dependency("step-2", "updated_spatial_reference", "object-1") in step.dependencies
    assert step.references[0].binding_id == "object-1"
    assert step.command.destination is None


def test_constraint_scope_and_contradiction() -> None:
    task = baseline("Move the red block forward slowly, then lift the yellow cube; avoid the blue peg.")
    assert task.status == "success"
    assert [c.kind for c in task.steps[0].constraints] == ["slow"]
    assert not task.steps[1].constraints
    assert task.global_constraints[0].object.description == "blue peg"
    assert baseline("Move the red block without moving the red block.").status == "contradictory"
    assert baseline("Place the green block on top of the cube; do not stack objects.").status == "contradictory"
    task = baseline("Lift the red block without touching the table.")
    assert task.status == "unsupported" and task.unsupported_operations


def test_invalid_dependency_and_cycles() -> None:
    task = baseline("Lift the red cube, then release the blue disk.")
    first, second = task.steps
    cyclic = validate_task(replace(task, steps=(
        replace(first, dependencies=(Dependency(second.step_id, "sequence"),)), second,
    )))
    assert cyclic.status == "invalid_model_output" and "cyclic_dependencies" in cyclic.validation_errors
    invalid = validate_task(replace(task, steps=(
        first, replace(second, dependencies=(Dependency("step-99", "sequence"),)),
    )))
    assert invalid.status == "invalid_model_output"
    duplicate = validate_task(replace(task, steps=(first, replace(second, step_id=first.step_id))))
    assert "duplicate_or_empty_step_id" in duplicate.validation_errors


def test_unsupported_and_incomplete_actions() -> None:
    assert baseline("Raise the amber hinge, then count the objects.").status == "unsupported"
    task = baseline("Before moving the red block, place the blue block behind the green cube.")
    assert task.status == "incomplete"
    assert task.steps[0].command.action == "place" and task.steps[1].command.action == "move"


class MockModel:
    """Supply controlled generated text while preserving independent atom calls."""

    def __init__(self, plan: str) -> None:
        self.plan = plan

    def _generate(self, prompts, *, max_new_tokens):
        assert len(prompts) == 1 and max_new_tokens >= 1
        return [self.plan]

    def interpret(self, instruction):
        from language.validation import validate

        action, target = instruction.lower().split(" ", 1)
        fields = {"action": action, "target": target}
        return Interpretation(validate(instruction, fields), "transformer", fields, 0)


def test_mocked_plan_keeps_predictions_without_reordering() -> None:
    backend = TransformerDecomposer(MockModel("1. Lift the red cube; 2. Release the blue disk"))
    result = backend.decompose("Release the blue disk, then lift the red cube.")
    assert result.mode == "transformer"
    assert result.task.steps[0].command.action == "lift"
    assert result.raw_output["generated_plan"].startswith("1. Lift")
    assert len(result.raw_output["atomic_predictions"]) == 2
    assert parse_plan("Put the disk next to the cube; GLOBAL: Avoid the green tab")[0] == (
        "Put the disk next to the cube",
    )


def test_malformed_missing_and_overlong_transformer_plans() -> None:
    config = DecompositionConfig("Split:", 32, 1)
    empty = TransformerDecomposer(MockModel(""), config).decompose("Lift the red cube.")
    assert empty.task.status == "invalid_model_output"
    missing = TransformerDecomposer(MockModel("Lift the red cube"), config).decompose(
        "Lift the red cube, then release it."
    )
    assert "missing_generated_steps" in missing.task.validation_errors
    long = TransformerDecomposer(MockModel("Lift the red cube; Release it"), config).decompose("Lift the red cube.")
    assert "too_many_generated_steps" in long.task.validation_errors


def test_metrics_use_expected_denominators_and_all_failures() -> None:
    dev, held = (read_dataset(split) for split in ("development", "held_out"))
    assert len(dev) == 40 and len(held) >= 100
    assert {item.instruction for item in dev}.isdisjoint(item.instruction for item in held)
    rows = evaluate(BaselineDecomposer(), dev)
    summary = summarize(rows)
    assert summary["exact"]["total"] == len(dev)
    assert summary["fields"]["dynamic"]["total"] > 0
    assert all(row["exact"] or row["error_categories"] for row in rows)


@pytest.mark.skipif(os.environ.get("VLA_REAL_DECOMPOSITION_TEST") != "1", reason="Optional local FLAN-T5 checkpoint")
def test_real_pretrained_decomposition_prepares_two_steps() -> None:
    backend = TransformerDecomposer()
    result = backend.decompose("Move the blue block beside the green cube, then lift the red block.")
    assert result.mode == "transformer" and result.raw_output["generated_plan"]
    assert [step.command.action for step in result.task.steps] == ["move", "lift"]
    assert result.task.status == "success"
