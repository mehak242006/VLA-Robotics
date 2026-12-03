"""Offline interpreter contracts and opt-in real FLAN-T5 integration."""

import os
from dataclasses import replace
from pathlib import Path

import pytest

from examples.language_evaluation import evaluate, metrics, read_dataset
from language.baseline_parser import BaselineInterpreter
from language.schema import Distance
from language.transformer_parser import ModelLoadError, TransformerConfig, TransformerInterpreter
from language.validation import validate


def test_typed_target_references_and_synonyms() -> None:
    command = validate("original", {
        "action": "Put", "target": "the smallest violet prism", "relationship": "beside",
        "references": "the gray tray", "constraints": "without tilting it",
    })
    assert command.original_instruction == "original"
    assert (command.status, command.action, command.relationship) == ("success", "place", "next to")
    assert (command.target.color, command.target.category, command.target.size) == ("violet", "prism", "smallest")
    assert command.references[0].color == "gray"
    assert command.requires_scene_resolution and command.constraints == ("without tilting it",)


def test_numeric_arguments_and_invalid_units() -> None:
    raw = {"action": "shift", "target": "orange cap", "direction": "backwards", "distance": "1.5 inches"}
    command = validate("move", raw)
    assert command.distance == Distance(1.5, "in") and command.direction == "backward"
    assert validate("move", raw | {"distance": "-1 inches"}).status == "invalid_model_output"
    assert validate("move", raw | {"distance": "2 apples"}).status == "invalid_model_output"


@pytest.mark.parametrize(("fields", "status", "reason"), [
    ({"action": "place", "target": "cube"}, "incomplete", "missing_destination"),
    ({"action": "pick", "target": ""}, "incomplete", "missing_target"),
    ({"action": "place", "target": "cube", "relationship": "between", "references": "cup"}, "incomplete", "missing_or_extra_references"),
    ({"kind": "multi-step"}, "unsupported", "multi_step_requires_phase_5b"),
    ({"kind": "unsupported"}, "unsupported", "unsupported_action"),
    ({"kind": "hallucinated"}, "invalid_model_output", "invalid_instruction_kind"),
    ({"target": 3}, "invalid_model_output", "invalid_field_type"),
])
def test_validation_failures(fields: dict, status: str, reason: str) -> None:
    command = validate("example", fields)
    assert command.status == status and reason in command.validation_errors


def test_ambiguity_distinct_from_scene_grounding() -> None:
    conflicting = validate("example", {"action": "pick", "target": "red or blue cube"})
    assert conflicting.status == "ambiguous" and "multiple_color_attributes" in conflicting.ambiguity
    assert validate("example", {"action": "pick", "target": "it"}).status == "ambiguous"
    distinct = validate("example", {"action": "pick", "target": "leftmost cube"})
    assert distinct.status == "success" and distinct.requires_scene_resolution


@pytest.mark.parametrize(("instruction", "status"), [
    ("Place the sphere between the red and green blocks.", "success"),
    ("Move the orange cylinder 10 centimeters to the left.", "success"),
    ("Put the gray disk into the tray.", "success"),
    ("Pick up the cube or the cup.", "ambiguous"),
    ("Reposition the cylinder.", "incomplete"),
    ("Photograph the cone.", "unsupported"),
    ("Grab the ring, then lift it.", "unsupported"),
])
def test_baseline_grammar(instruction: str, status: str) -> None:
    result = BaselineInterpreter().interpret(instruction)
    assert result.mode == "baseline" and result.command.status == status


def test_transformer_uses_only_mocked_model_fields(monkeypatch: pytest.MonkeyPatch) -> None:
    backend = TransformerInterpreter.__new__(TransformerInterpreter)

    def fake_generate(prompts):
        assert all("Pick up the red cube" in prompt for prompt in prompts)
        return ["pick", "blue cylinder", "pick"]

    monkeypatch.setattr(backend, "_generate", fake_generate)
    result = backend.interpret("Pick up the red cube")
    assert result.mode == "transformer"
    assert result.raw_output["target"] == "blue cylinder"
    assert result.command.target.color == "blue" and result.command.target.category == "cylinder"


def test_inference_and_load_failure(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    backend = TransformerInterpreter.__new__(TransformerInterpreter)

    def fail(prompts):
        raise RuntimeError("backend failed")

    monkeypatch.setattr(backend, "_generate", fail)
    assert backend.interpret("Pick the lid").command.status == "inference_failure"
    with pytest.raises(ModelLoadError, match="Missing local"):
        TransformerInterpreter(replace(TransformerConfig.load(), model_dir=str(tmp_path)))


def test_authored_splits_and_evaluation_denominators() -> None:
    dev, held_out = read_dataset("development"), read_dataset("held_out")
    assert len(dev) == 40 and len(held_out) == 120
    assert not ({item.instruction for item in dev} & {item.instruction for item in held_out})
    result = metrics(evaluate(BaselineInterpreter(), held_out))
    assert result["exact"]["total"] == 120 and result["supported"]["total"] == 96
    assert result["fields"]["distance"]["total"] == 16
    assert result["error_analysis_coverage"] == 1


@pytest.mark.skipif(os.environ.get("VLA_REAL_LANGUAGE_TEST") != "1", reason="Optional local pretrained checkpoint")
def test_real_flan_t5_cpu_inference() -> None:
    backend = TransformerInterpreter(replace(TransformerConfig.load(), device="cpu"))
    result = backend.interpret("Grasp the red cube.")
    assert result.mode == "transformer" and result.raw_output
    assert result.command.status != "inference_failure"
    assert result.command.action == "grasp"
