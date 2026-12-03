"""Compare decomposition engines against independently annotated task graphs."""

import json
import statistics
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from language.baseline_decomposer import BaselineDecomposer
from language.task_schema import Constraint, ObjectBinding, Task, TaskDecomposer


ROOT = Path(__file__).resolve().parents[1]
STEP_FIELDS = ("action", "targets", "relationship", "references", "direction",
               "constraints", "dynamic", "distance", "destination")
ANNOTATED_FIELDS = ("atomic", "order", "group", "binding", "dependency", "dynamic", "constraint")


@dataclass(frozen=True)
class Example:
    """One manually labeled instruction, including graph expectations."""

    instruction: str
    cohort: str
    status: str
    count: int
    steps: tuple[dict, ...]
    global_constraints: tuple[str, ...]


def read_dataset(split: str) -> tuple[Example, ...]:
    """Load the compact annotations without consulting either interpreter."""
    if split not in ("development", "held_out"):
        raise ValueError("Unknown decomposition dataset split")
    examples = []
    cohort = ""
    path = ROOT / "benchmarks" / "language" / f"decomposition_{split}.txt"
    for raw in path.read_text(encoding="utf-8-sig").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("["):
            cohort = line.strip("[]")
            continue
        instruction, annotation, *extra = line.split("|")
        restrictions, status = (extra + ["", ""])[:2]
        status = status or "success"
        if annotation.startswith("@"):
            count, steps = int(annotation[1:]), ()
            if status == "success":
                raise ValueError("Successful examples require complete step annotations")
        else:
            steps = tuple(dict(zip(STEP_FIELDS, (step.split("~") + [""] * len(STEP_FIELDS))[:len(STEP_FIELDS)]))
                          for step in annotation.split(";"))
            count = len(steps)
        examples.append(Example(instruction, cohort, status, count, steps,
                                tuple(filter(None, restrictions.split("+")))))
    if len({item.instruction.casefold() for item in examples}) != len(examples):
        raise ValueError("Duplicate annotated instructions")
    return tuple(examples)


def _mention(value: ObjectBinding) -> str:
    prefix = {"bound": "=", "scene": "?", "ambiguous": "!", "unresolved": "!"}.get(value.state, "")
    return prefix + (value.descriptor.description if value.descriptor else value.mention)


def _restriction(value: Constraint) -> str:
    return value.kind if value.object is None else f"{value.kind}={value.object.description}"


def project(task: Task) -> tuple[tuple[dict, ...], tuple[str, ...]]:
    """Project a predicted graph into the canonical comparison fields."""
    steps = []
    for step in task.steps:
        group = step.targets
        targets = "+".join(map(_mention, group.members))
        if group.quantifier == "exact":
            targets = f"{group.quantity}*{targets}"
        elif group.quantifier in {"all", "unspecified"}:
            targets = f"{group.quantifier}*{targets}"
        command = step.command
        steps.append({
            "action": command.action or "", "targets": targets,
            "relationship": command.relationship or "",
            "references": "+".join(map(_mention, step.references)),
            "direction": command.direction or "", "constraints": "+".join(map(_restriction, step.constraints)),
            "dynamic": "+".join(edge.step_id.removeprefix("step-") for edge in step.dependencies
                                if edge.kind == "updated_spatial_reference"),
            "distance": f"{command.distance.value:g} {command.distance.unit}" if command.distance else "",
            "destination": command.destination or "",
            "sequence": tuple(edge.step_id for edge in step.dependencies if edge.kind == "sequence"),
            "deferred_relation": step.evaluate_relation_at_execution,
        })
    return tuple(steps), tuple(map(_restriction, task.global_constraints))


def score(example: Example, task: Task) -> tuple[list[str], dict[str, list[bool]]]:
    """Compare complete semantic fields for success and statuses for negative cases."""
    fields: dict[str, list[bool]] = {name: [] for name in ANNOTATED_FIELDS}
    errors = []
    if task.status != example.status:
        errors.append(f"status:{task.status}")
    if len(task.steps) != example.count:
        errors.append("action_count")
    if example.status != "success":
        return errors, fields

    found, restrictions = project(task)
    if len(found) != len(example.steps) and "action_count" not in errors:
        errors.append("action_count")
    expected_order = [(step["action"], step["targets"]) for step in example.steps]
    actual_order = [(step["action"], step["targets"]) for step in found]
    if example.count > 1:
        fields["order"].append(actual_order == expected_order)
    if restrictions != example.global_constraints:
        errors.append("global_constraints")
    if example.global_constraints:
        fields["constraint"].append(restrictions == example.global_constraints)
    for index, expected in enumerate(example.steps):
        actual = found[index] if index < len(found) else {}
        semantics = ("action", "targets", "relationship", "references", "direction", "distance", "destination")
        fields["atomic"].append(all(actual.get(key) == expected[key] for key in semantics))
        for key in STEP_FIELDS:
            if actual.get(key) != expected[key]:
                errors.append(f"step_{key}")
        if any(symbol in expected["targets"] for symbol in ("*", "+")):
            fields["group"].append(actual.get("targets") == expected["targets"])
        for key in ("targets", "references"):
            if any(symbol in expected[key] for symbol in ("=", "?")):
                fields["binding"].append(actual.get(key) == expected[key])
        expected_sequence = (f"step-{index}",) if index else ()
        dependency = actual.get("sequence") == expected_sequence and actual.get("dynamic") == expected["dynamic"]
        if index or expected["dynamic"]:
            fields["dependency"].append(dependency)
        if not dependency:
            errors.append("dependencies")
        if expected["dynamic"]:
            fields["dynamic"].append(actual.get("dynamic") == expected["dynamic"] and actual.get("deferred_relation") is True)
        if expected["constraints"]:
            fields["constraint"].append(actual.get("constraints") == expected["constraints"])
        if actual.get("deferred_relation") != bool(expected["relationship"]):
            errors.append("deferred_relation")
    return list(dict.fromkeys(errors)), fields


def evaluate(backend: TaskDecomposer, examples: tuple[Example, ...], *, progress: bool = False) -> list[dict]:
    """Save predictions and diagnostics for every attempted instruction."""
    rows = []
    for index, example in enumerate(examples, start=1):
        result = backend.decompose(example.instruction)
        errors, fields = score(example, result.task)
        rows.append({
            "cohort": example.cohort, "expected_status": example.status,
            "expected_count": example.count, "expected_steps": example.steps,
            "expected_global_constraints": example.global_constraints, "result": result.record(),
            "exact": not errors, "error_categories": errors, "field_scores": fields,
        })
        if progress and index % 10 == 0:
            print(f"Evaluated {index}/{len(examples)} {result.mode} instructions", flush=True)
    return rows


def summarize(rows: list[dict]) -> dict:
    """Aggregate scored denominators and latency independently of syntactic validity."""
    def ratio(values):
        return {"correct": sum(values), "total": len(values),
                "rate": statistics.mean(values) if values else None}

    def status_scores(status):
        pairs = [(r["expected_status"] == status, r["result"]["task"]["status"] == status) for r in rows]
        tp = sum(wanted and actual for wanted, actual in pairs)
        fp = sum(not wanted and actual for wanted, actual in pairs)
        fn = sum(wanted and not actual for wanted, actual in pairs)
        return {"tp": tp, "fp": fp, "fn": fn,
                "precision": tp/(tp+fp) if tp+fp else 0, "recall": tp/(tp+fn) if tp+fn else 0}

    times = [r["result"]["inference_ms"] for r in rows]
    failures = [r for r in rows if not r["exact"]]
    return {
        "exact": ratio([r["exact"] for r in rows]),
        "exact_supported": ratio([r["exact"] for r in rows if r["expected_status"] == "success"]),
        "correct_action_count": ratio([len(r["result"]["task"]["steps"]) == r["expected_count"] for r in rows]),
        "valid_structured_task": ratio([
            r["result"]["task"]["status"] not in ("invalid_model_output", "inference_failure") for r in rows
        ]),
        "fields": {field: ratio([value for r in rows for value in r["field_scores"][field]])
                   for field in ANNOTATED_FIELDS},
        "ambiguity": status_scores("ambiguous"),
        "contradiction": status_scores("contradictory"),
        "by_task_length": {str(n): ratio([r["exact"] for r in rows if r["expected_count"] == n])
                           for n in sorted({r["expected_count"] for r in rows})},
        "by_cohort": {name: ratio([r["exact"] for r in rows if r["cohort"] == name])
                      for name in sorted({r["cohort"] for r in rows})},
        "mean_inference_ms": statistics.mean(times),
        "median_inference_ms": statistics.median(times),
        "error_analysis_coverage": ratio([bool(r["error_categories"]) for r in failures]),
        "error_categories": dict(Counter(error for row in failures for error in row["error_categories"])),
    }


def benchmark(backend: TaskDecomposer, metadata: dict) -> dict:
    """Run both frozen engines on the same held-out complex instructions."""
    development, held_out = read_dataset("development"), read_dataset("held_out")
    if {r.instruction.casefold() for r in development} & {r.instruction.casefold() for r in held_out}:
        raise ValueError("Development and held-out instructions overlap")
    outputs = {}
    for name, interpreter in (("baseline", BaselineDecomposer()), ("transformer", backend)):
        attempts = evaluate(interpreter, held_out, progress=True)
        outputs[name] = {"metrics": summarize(attempts), "trials": attempts}
    report = {
        "protocol": {
            "development_count": len(development), "held_out_count": len(held_out),
            "exact": "Status and count for all commands. For success also canonical ordered slots, bindings, edges, relation timing and constraints.",
            "fields": "Supported examples only. Atomic per expected step, order per multi-step task, groups per annotated plural target, bindings per marked target/reference slot, dependencies per noninitial or dynamic step, dynamic per annotated consumer, constraints per annotated step or global set.",
            "structured_task": "Statuses other than invalid_model_output and inference_failure.",
            **metadata,
        },
        "results": outputs,
    }
    path = ROOT / "benchmarks" / "phase5b.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({name: item["metrics"] for name, item in outputs.items()}, indent=2))
    return report
