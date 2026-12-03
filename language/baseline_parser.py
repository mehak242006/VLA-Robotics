"""Independent deterministic baseline for the supported single-step grammar."""

import re
from time import perf_counter_ns

from .schema import Interpretation
from .validation import ACTIONS, DIRECTIONS, NUMBER, RELATIONSHIPS, clean, validate


def _alternatives(words: dict[str, str]) -> str:
    return "|".join(re.escape(word) for word in sorted(words, key=len, reverse=True))


VERB = rf"(?:{_alternatives(ACTIONS)})"
RELATION = rf"(?:{_alternatives(RELATIONSHIPS)})"
DIRECTION = rf"(?:{_alternatives(DIRECTIONS)})"


class BaselineInterpreter:
    """Parse an explicit, narrow grammar without calling a language model."""

    def interpret(self, instruction: str) -> Interpretation:
        """Return baseline output with independent timing and provenance."""
        start = perf_counter_ns()
        text = clean(instruction)
        fields: dict[str, str] = {}
        multi = re.search(rf"(?:\bthen\b|;|\band\s+(?={VERB}\b))", text)
        match = re.match(rf"^({VERB})\b\s*(.*)$", text)
        if multi:
            fields["kind"] = "multi-step"
        elif not match:
            fields["kind"] = "unsupported" if text else "incomplete"
        else:
            fields["action"], remaining = match.groups()
            if (constraint := re.search(r"\s+(without\b.+|while\b.+)$", remaining)):
                fields["constraints"] = constraint[1]
                remaining = remaining[:constraint.start()]
            if " or " in remaining:
                fields["kind"] = "ambiguous"
                remaining = remaining.split(" or ", 1)[0]
            if (location := re.search(rf"\b(?:(?:to|on) the )?({RELATION})\b\s*(.*)$", remaining)):
                fields["relationship"] = location[1]
                remaining, reference = remaining[:location.start()].strip(), location[2]
                if fields["relationship"] == "between":
                    refs = reference.split(" and ", 1)
                    if (len(refs) == 2 and re.fullmatch(r"(?:the )?\w+", refs[0])
                            and (shared := re.search(r"\b(block|cube|object)s$", refs[1]))):
                        refs[0] += " " + shared[1]
                        refs[1] = refs[1][:-1]
                    fields["references"] = ";".join(refs)
                else:
                    fields["references"] = reference
            elif (motion := re.search(rf"\s+(?:(?:by\s+)?({NUMBER}\s*[a-z]+)\s+)?(?:to the )?({DIRECTION})$", remaining)):
                fields["direction"] = motion[2]
                if motion[1]:
                    fields["distance"] = motion[1]
                remaining = remaining[:motion.start()]
            elif (destination := re.search(r"\s+(?:into|onto|inside|to|in(?= the sorting region$))\s+(.+)$", remaining)):
                fields["destination"] = destination[1]
                remaining = remaining[:destination.start()]
            fields["target"] = remaining
        command = validate(instruction, fields)
        return Interpretation(command, "baseline", fields, (perf_counter_ns() - start) / 1e6)
