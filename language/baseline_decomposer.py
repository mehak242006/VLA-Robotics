"""Deterministic temporal and group grammar built around the Phase 5A parser."""

import re
from dataclasses import replace
from time import perf_counter_ns

from .baseline_parser import VERB, BaselineInterpreter
from .decomposer import AtomicStep, build_task
from .task_schema import Decomposition
from .validation import clean, validate


_GERUNDS = {
    "picking up": "pick up", "picking": "pick", "taking": "take",
    "grasping": "grasp", "grabbing": "grab", "lifting": "lift", "raising": "raise",
    "moving": "move", "shifting": "shift", "sliding": "slide",
    "repositioning": "reposition", "placing": "place", "putting": "put", "releasing": "release",
}
_GERUND = "|".join(sorted(_GERUNDS, key=len, reverse=True))
_POLITE = r"^(?:(?:please|could you|can you|would you|i need you to|i'd like you to)\s+)+"
_STANDALONE_CONSTRAINT = r"(?:do not\b|never\b|avoid\b|keep\b|maintain\b|move slowly\b|go slowly\b)"
_SEQUENCE = re.compile(
    rf"\s*(?:;|[.!?](?=\s)|,?\s+\b(?:and\s+)?(?:then|next(?!\s+to\b)|finally|followed by)\b"
    rf"|,?\s+and\s+(?={VERB}\b|{_STANDALONE_CONSTRAINT}))\s*"
)


def _imperative(text: str) -> str:
    """Normalize recognized temporal gerunds and polite wrappers."""
    text = re.sub(_POLITE, "", clean(text))
    text = re.sub(r"^(?:first|next|finally)[, ]+\s*", "", text)
    return re.sub(rf"^({_GERUND})\b", lambda match: _GERUNDS[match[1]], text)


def _ordered(text: str) -> tuple[tuple[str, ...], bool]:
    """Interpret explicit before/after order, recursively over subclauses."""
    text = re.sub(_POLITE, "", clean(text))
    temporal = re.fullmatch(r"(before|after)\s+(.+?),\s*(.+)", text)
    if temporal:
        cue, first, second = temporal.groups()
        leading, trailing = (second, first) if cue == "before" else (first, second)
        left, left_ok = _ordered(leading)
        right, right_ok = _ordered(trailing)
        return left + right, left_ok and right_ok
    temporal = re.fullmatch(rf"(.+?)\s+(before|after)\s+((?:{_GERUND}|{VERB})\b.+)", text)
    if temporal:
        first, cue, second = temporal.groups()
        leading, trailing = (first, second) if cue == "before" else (second, first)
        left, left_ok = _ordered(leading)
        right, right_ok = _ordered(trailing)
        return left + right, left_ok and right_ok
    simultaneous = re.split(rf"\bwhile\s+(?=(?:{_GERUND})\b)", text)
    clauses = tuple(_imperative(part) for branch in simultaneous for part in _SEQUENCE.split(branch) if clean(part))
    ordered = len(simultaneous) == 1
    return clauses, ordered


class BaselineDecomposer:
    """Split supported English markers and delegate atomic semantics to Phase 5A."""

    def __init__(self) -> None:
        self.interpreter = BaselineInterpreter()

    def _parse_step(self, text: str) -> AtomicStep:
        constraints = []
        body = text
        if (speed := re.search(r"\bslowly\b", body)):
            constraints.append("slowly")
            body = " ".join((body[:speed.start()] + body[speed.end():]).split())
        away = re.search(r"\s+away from\s+(.+)$", body)
        local_constraints = ""
        if away:
            ref, _, suffix = away[1].partition(" without ")
            local_constraints = f"without {suffix}" if suffix else ""
            body = body[:away.start()] + " near " + ref
        parsed = self.interpreter.interpret(body)
        fields = dict(parsed.raw_output or {})
        raw_target = fields.get("target", "")
        refs = tuple(part.strip() for part in fields.get("references", "").split(";") if part.strip())
        # The parent parser only knows singular targets. Validate group slots here,
        # while preserving its action, relation, destination, and unit interpretation.
        if raw_target and fields.get("kind") != "ambiguous":
            fields["target"] = "object"
        command = validate(text, fields)
        if away and command.relationship == "near":
            command = replace(command, relationship="away from")
        if local_constraints:
            constraints.append(local_constraints)
        return AtomicStep(command, raw_target or None, refs, tuple(constraints))

    def decompose(self, instruction: str) -> Decomposition:
        """Validate one deterministic decomposition and keep clause provenance."""
        start = perf_counter_ns()
        clauses, ordered = _ordered(instruction)
        operations, restrictions = [], []
        for clause in clauses:
            global_text = re.sub(r"^(?:throughout(?: the task)?|globally)[,: ]+\s*", "", clause)
            if re.match(_STANDALONE_CONSTRAINT, global_text):
                restrictions.append(global_text)
            else:
                operations.append(clause)
        errors = () if ordered else ("ambiguous_execution_order",)
        atoms = tuple(self._parse_step(clause) for clause in operations)
        task = build_task(instruction, atoms, global_constraints=tuple(restrictions), errors=errors, ordered=ordered)
        raw = {"ordered_clauses": operations, "global_constraint_clauses": restrictions}
        return Decomposition(task, "baseline", raw, (perf_counter_ns() - start) / 1e6)
