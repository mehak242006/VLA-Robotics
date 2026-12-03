"""Read independently authored annotations and compare interpreter predictions."""

import json
import statistics
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from language.baseline_parser import BaselineInterpreter
from language.schema import Command, CommandInterpreter


ROOT = Path(__file__).resolve().parents[1]
FIELDS = ("action", "target", "relationship", "references", "direction", "distance", "destination", "constraints")
ACCURACY_FIELDS = (*FIELDS, "color", "semantic_category")


@dataclass(frozen=True)
class Example:
    """One authored command with an independent canonical annotation."""

    instruction: str
    cohort: str
    status: str
    expected: dict


def read_dataset(split: str) -> tuple[Example, ...]:
    """Load human-readable fixture annotations, independently of either parser."""
    if split not in {"development", "held_out"}:
        raise ValueError("Unknown dataset split")
    dataset = []
    cohort = status = ""
    path = ROOT / "benchmarks" / "language" / f"{split}.txt"
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("["):
            cohort, status = line.strip("[]").split()
            continue
        text, *parts = line.split("|")
        expected = {name: value for name, value in zip(FIELDS, parts) if value}
        for field in ("target", "references"):
            if field in expected:
                values = [
                    dict(zip(("category", "color", "size", "position"), (phrase.split("/") + [""] * 4)[:4]))
                    for phrase in expected[field].split(";")
                ]
                expected[field] = values[0] if field == "target" else values
        if "distance" in expected:
            magnitude, unit = expected["distance"].split()
            expected["distance"] = {"value": float(magnitude), "unit": unit}
        if "constraints" in expected:
            expected["constraints"] = expected["constraints"].split(";")
        dataset.append(Example(text, cohort, status, expected))
    if len({item.instruction.casefold() for item in dataset}) != len(dataset):
        raise ValueError(f"Duplicate instructions in {split}")
    return tuple(dataset)


def project(command: Command) -> dict:
    """Project an interpreted command onto the benchmark's canonical field schema."""
    def obj(value):
        return {field: getattr(value, field) or "" for field in ("category", "color", "size", "position")}

    result = {}
    for key in ("action", "relationship", "direction", "destination"):
        if (value := getattr(command, key)) is not None:
            result[key] = value
    if command.target:
        result["target"] = obj(command.target)
    if command.references:
        result["references"] = [obj(ref) for ref in command.references]
    if command.constraints:
        result["constraints"] = list(command.constraints)
    if command.distance:
        result["distance"] = {"value": command.distance.value, "unit": command.distance.unit}
    return result


def evaluate(interpreter: CommandInterpreter, examples: tuple[Example, ...]) -> list[dict]:
    """Retain raw predictions and categorize every failed interpretation."""
    trials = []
    for item in examples:
        prediction = interpreter.interpret(item.instruction)
        actual = project(prediction.command)
        errors = []
        if prediction.command.status != item.status:
            errors.append(f"status:{prediction.command.status}")
        if item.status == "success":
            errors.extend(key for key in FIELDS if actual.get(key) != item.expected.get(key))
        field_scores = {
            key: actual.get(key) == expected for key, expected in item.expected.items()
        }
        if item.expected.get("target"):
            for key, source in (("color", "color"), ("semantic_category", "category")):
                field_scores[key] = actual.get("target", {}).get(source, "") == item.expected["target"][source]
        trials.append({
            "cohort": item.cohort, "expected_status": item.status,
            "expected": item.expected, "result": prediction.record(), "exact": not errors,
            "error_categories": errors, "field_scores": field_scores,
        })
    return trials


def metrics(trials: list[dict]) -> dict:
    """Measure coverage, exactness, field accuracy, and status classification."""
    def exact(rows):
        return {
            "correct": sum(row["exact"] for row in rows), "total": len(rows),
            "accuracy": statistics.mean(row["exact"] for row in rows) if rows else None,
        }

    def binary(status):
        pairs = [(row["expected_status"] == status, row["result"]["command"]["status"] == status) for row in trials]
        tp = sum(expected and actual for expected, actual in pairs)
        fp = sum(not expected and actual for expected, actual in pairs)
        fn = sum(expected and not actual for expected, actual in pairs)
        return {"tp": tp, "fp": fp, "fn": fn, "precision": tp/(tp+fp) if tp+fp else 0.0,
                "recall": tp/(tp+fn) if tp+fn else 0.0}

    fields = {}
    for key in ACCURACY_FIELDS:
        scored = [row["field_scores"][key] for row in trials if key in row["field_scores"]]
        fields[key] = {"correct": sum(scored), "total": len(scored), "accuracy": statistics.mean(scored) if scored else None}
    times = [row["result"]["inference_ms"] for row in trials]
    failures = [row for row in trials if not row["exact"]]
    valid_count = sum(
        row["result"]["command"]["status"] not in {"invalid_model_output", "inference_failure"}
        for row in trials
    )
    return {
        "exact": exact(trials),
        "valid_structured_output": {"count": valid_count, "total": len(trials), "rate": valid_count/len(trials)},
        "supported": exact([row for row in trials if row["expected_status"] == "success"]),
        "fields": fields, "ambiguity": binary("ambiguous"), "unsupported": binary("unsupported"),
        "cohorts": {name: exact([row for row in trials if row["cohort"] == name])
                    for name in sorted({row["cohort"] for row in trials})},
        "mean_inference_ms": statistics.mean(times), "median_inference_ms": statistics.median(times),
        "failures": len(failures),
        "error_analysis_coverage": sum(bool(row["error_categories"]) for row in failures)/len(failures) if failures else 1.0,
        "error_categories": dict(Counter(category for row in failures for category in row["error_categories"])),
    }


def benchmark(transformer: CommandInterpreter, initialization_ms: float, metadata: dict) -> dict:
    """Execute the fixed held-out suite on both independently selected interpreters."""
    development, held_out = read_dataset("development"), read_dataset("held_out")
    if {row.instruction.casefold() for row in development} & {row.instruction.casefold() for row in held_out}:
        raise ValueError("Development and held-out instructions must be disjoint")
    results = {}
    for backend, interpreter in (("baseline", BaselineInterpreter()), ("transformer", transformer)):
        print(f"Evaluating {backend} on {len(held_out)} held-out commands", flush=True)
        trials = evaluate(interpreter, held_out)
        results[backend] = {"metrics": metrics(trials), "trials": trials}
    report = {
        "protocol": {
            "development": len(development), "held_out": len(held_out),
            "exact_match": "Exact status; for expected success also exact canonical action, typed target and references, relationship, direction, distance and unit, explicit destination, and constraints. Original wording and diagnostics excluded.",
            "field_denominator": "Expected annotated values on successful reference commands; target color/category use annotated target records, including absence of color.",
            "structured_output": "Statuses other than invalid_model_output or inference_failure.",
            "model_initialization_ms": initialization_ms, **metadata,
        },
        "results": results,
    }
    path = ROOT / "benchmarks" / "phase5a.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({name: row["metrics"] for name, row in results.items()}, indent=2))
    return report
