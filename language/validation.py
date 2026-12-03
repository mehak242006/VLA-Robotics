"""Normalize extraction fields and validate command semantics."""

import math
import re
from dataclasses import replace

from .schema import Command, Distance, ObjectDescription, explicit_spatial_frame


ACTIONS = {
    "pick": "pick", "pick up": "pick", "pickup": "pick", "take": "pick",
    "grasp": "grasp", "grab": "grasp", "grip": "grasp", "lift": "lift", "raise": "lift",
    "move": "move", "shift": "move", "slide": "move", "reposition": "move",
    "place": "place", "put": "place", "set": "place", "position": "place",
    "release": "release", "let go of": "release", "let go": "release",
}
RELATIONSHIPS = {
    "left of": "left of", "right of": "right of", "behind": "behind",
    "in front of": "in front of", "next to": "next to", "beside": "next to",
    "near": "near", "close to": "near", "between": "between",
    "above": "above", "over": "above", "on top of": "on top of", "on": "on top of",
}
DIRECTIONS = {
    "left": "left", "right": "right", "forward": "forward", "forwards": "forward",
    "backward": "backward", "backwards": "backward", "up": "up", "upward": "up",
    "down": "down", "downward": "down",
}
UNITS = {
    "mm": "mm", "millimeter": "mm", "millimeters": "mm", "millimetre": "mm", "millimetres": "mm",
    "cm": "cm", "centimeter": "cm", "centimeters": "cm", "centimetre": "cm", "centimetres": "cm",
    "m": "m", "meter": "m", "meters": "m", "metre": "m", "metres": "m",
    "in": "in", "inch": "in", "inches": "in", "ft": "ft", "foot": "ft", "feet": "ft",
}
COLORS = set("red yellow blue green orange purple pink brown white black gray grey teal cyan magenta lime navy violet silver gold beige turquoise maroon ivory lavender indigo amber olive coral crimson".split())
SIZES = set("small smaller smallest large larger largest tiny big biggest tall tallest short shortest".split())
POSITIONS = set("leftmost rightmost nearest farthest frontmost backmost middle".split())
EMPTY = {"", "none", "null", "n/a", "not specified", "no", "unknown"}
NUMBER = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)"
DETERMINER = r"^(?:(?:the|a|an|that|this|some)\s+)+"


def clean(value: str) -> str:
    """Normalize whitespace, case and terminal syntax."""
    value = " ".join(value.lower().strip().split()).strip(" \"'\x60.,?!")
    return "" if value in EMPTY else value


def descriptor(value: str) -> tuple[ObjectDescription | None, tuple[str, ...]]:
    """Type a supplied object phrase without guessing unstated attributes."""
    text = re.sub(DETERMINER, "", clean(value))
    if not text:
        return None, ()
    words = text.split()
    attributes = [[word for word in words if word in options] for options in (COLORS, SIZES, POSITIONS)]
    conflicts = tuple(
        f"multiple_{name}_attributes" for name, items in zip(("color", "size", "position"), attributes)
        if len(set(items)) > 1
    )
    color, size, position = (items[0] if len(set(items)) == 1 else None for items in attributes)
    if color == "grey":
        color = "gray"
    category = " ".join(word for word in words if word not in COLORS | SIZES | POSITIONS | {"and", "or"})
    if category in {"it", "them", "one", "thing", "something", "object"}:
        category = "object" if category in {"object", "thing", "something"} else ""
    if text in {"it", "them", "one", "this", "that"}:
        conflicts += ("unresolved_pronoun",)
    return ObjectDescription(text, color, category or None, size, position), conflicts


def validate(instruction: str, fields: dict[str, str], *, require_grounding: bool = False) -> Command:
    """Validate typed slots from a parser. Never inspect the instruction for repairs."""
    command = Command(instruction, spatial_frame=explicit_spatial_frame(instruction))
    if not isinstance(fields, dict) or any(not isinstance(value, str) for value in fields.values()):
        return replace(command, status="invalid_model_output", validation_errors=("invalid_field_type",))
    kind = clean(fields.get("kind", "single"))
    if kind in {"unsupported", "multi-step", "multi step", "multiple"}:
        reason = "multi_step_requires_phase_5b" if kind != "unsupported" else "unsupported_action"
        return replace(command, status="unsupported", validation_errors=(reason,))
    if kind not in {"single", "ambiguous", "incomplete"}:
        return replace(command, status="invalid_model_output", validation_errors=("invalid_instruction_kind",))
    action_word = clean(fields.get("action", ""))
    action = ACTIONS.get(action_word)
    target, ambiguity = descriptor(fields.get("target", ""))
    refs = []
    for raw in fields.get("references", "").split(";"):
        ref, conflicts = descriptor(raw)
        if ref:
            refs.append(ref)
        ambiguity += conflicts
    if kind == "ambiguous":
        ambiguity += ("linguistic_ambiguity",)
    relation_word = clean(fields.get("relationship", ""))
    relation = RELATIONSHIPS.get(relation_word)
    direction_word = clean(fields.get("direction", ""))
    direction = DIRECTIONS.get(direction_word)
    destination = clean(fields.get("destination", "")) or None
    constraints = tuple(value for item in fields.get("constraints", "").split(";") if (value := clean(item)))
    distance_text = clean(fields.get("distance", ""))
    errors = []
    distance = None
    if distance_text:
        match = re.fullmatch(rf"({NUMBER})\s*([a-z]+)", distance_text)
        if match and (unit := UNITS.get(match[2])) and math.isfinite(value := float(match[1])) and value > 0:
            distance = Distance(value, unit)
        else:
            errors.append("invalid_distance_or_unit")
    if relation_word and not relation:
        errors.append("unknown_relationship")
    if direction_word and not direction:
        errors.append("unknown_direction")
    if action_word and not action:
        return replace(command, status="unsupported", validation_errors=("unsupported_action",))
    if not action:
        errors.append("missing_action")
    if not target:
        errors.append("missing_target")
    if relation and (len(refs) != (2 if relation == "between" else 1)):
        errors.append("missing_or_extra_references")
    if refs and not relation:
        errors.append("references_without_relationship")
    if action in {"move", "place"} and not (relation or destination or (direction and action == "move")):
        errors.append("missing_destination")
    if distance is not None and not direction:
        errors.append("distance_without_direction")
    if require_grounding:
        # Check generated field evidence without replacing or completing any slot.
        source_words = set(re.findall(r"[a-z0-9]+", instruction.lower()))
        source_words.update(word[:-1] for word in tuple(source_words) if word.endswith("s"))
        for label, values in (
            ("target", (target.description,) if target else ()),
            ("reference", tuple(item.description for item in refs)),
            ("destination", (destination,) if destination else ()),
            ("constraint", constraints),
        ):
            if any(set(re.findall(r"[a-z0-9]+", value)) - source_words for value in values):
                errors.append(f"invalid_{label}_evidence")
        if distance is not None:
            evidence = {
                (float(amount), UNITS.get(unit))
                for amount, unit in re.findall(rf"(?<![\w.])({NUMBER})\s*([a-z]+)\b", instruction.lower())
            }
            if (distance.value, distance.unit) not in evidence:
                errors.append("invalid_distance_evidence")
    if kind == "incomplete" and not errors:
        errors.append("model_marked_incomplete")
    status = "success"
    if ambiguity:
        status = "ambiguous"
    elif any(error.startswith(("unknown_", "invalid_")) for error in errors):
        status = "invalid_model_output"
    elif errors:
        status = "incomplete"
    return Command(
        instruction, action, target, tuple(refs), relation, direction, distance, destination,
        constraints, status, ambiguity, tuple(errors), bool(target or refs), command.spatial_frame,
    )
