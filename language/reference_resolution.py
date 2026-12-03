"""Resolve discourse mentions conservatively using symbolic identities."""

import re
from dataclasses import replace

from .task_schema import ObjectBinding, TargetGroup
from .validation import clean, descriptor


_DETERMINERS = r"^(?:the |a |an |this |that )"
PRONOUNS = {"it", "them", "this", "that", "those", "these"}
QUANTITIES = dict(zip(("two", "three", "four", "five", "six"), range(2, 7)))


def key(text: str) -> str:
    """Normalize a mention for conservative descriptor equality."""
    return re.sub(_DETERMINERS, "", clean(text))


def singular(phrase: str) -> str:
    """Normalize simple English plurals in explicitly quantified noun phrases."""
    if phrase.endswith("boxes"):
        return phrase[:-2]
    if phrase.endswith("ies") and len(phrase) > 3:
        return phrase[:-3] + "y"
    if phrase.endswith("s") and not phrase.endswith("ss"):
        return phrase[:-1]
    return phrase


class Discourse:
    """Maintain task-local descriptors, target groups and earlier mutations."""

    def __init__(self) -> None:
        self.objects: dict[str, ObjectBinding] = {}
        self.groups: dict[tuple[str, ...], TargetGroup] = {}
        self.first_target: str | None = None
        self.updated: dict[str, str] = {}

    def _bound(self, mention: str, candidates: tuple[str, ...]) -> ObjectBinding:
        if len(candidates) != 1:
            return ObjectBinding(mention, state="ambiguous" if candidates else "unresolved")
        found = self.objects[candidates[0]]
        return replace(found, mention=mention, state="bound")

    def mention(self, phrase: str, *, fresh: bool = False) -> ObjectBinding:
        """Resolve a mention by explicit linguistic evidence or defer it."""
        text = key(phrase)
        if text in PRONOUNS or re.fullmatch(r"(?:same|first|other|previously moved)\b.*", text):
            if text in {"it", "this", "that"}:
                if len(self.objects) == 1 and tuple(self.objects) in self.groups:
                    return ObjectBinding(text, state="ambiguous")
                return self._bound(text, tuple(self.objects))
            if text in {"them", "those", "these"}:
                return ObjectBinding(text, state="unresolved" if not self.groups else "ambiguous")
            modifier, _, category = text.partition(" ")
            if text.startswith("previously moved "):
                modifier, category = "previously", text.removeprefix("previously moved ")
            candidates = tuple(
                identity for identity, entity in self.objects.items()
                if category in {"", "object", "thing"} or entity.descriptor.category == category
                or entity.descriptor.description == category
                or (entity.descriptor.category or "").rsplit(" ", 1)[-1] == category
            )
            if modifier == "first":
                candidates = (self.first_target,) if self.first_target in candidates else ()
            if modifier == "previously":
                candidates = tuple(identity for identity in candidates if identity in self.updated)
            if modifier == "other":
                desc, _ = descriptor(category)
                return ObjectBinding(text, desc, state="scene", excluded_ids=candidates)
            return self._bound(text, candidates)
        if phrase.lower().strip().startswith(("that ", "this ")):
            candidates = tuple(
                identity for identity, item in self.objects.items()
                if text in {"object", "thing"} or item.descriptor.category == text or item.descriptor.description == text
                or (item.descriptor.category or "").rsplit(" ", 1)[-1] == text
            )
            return self._bound(phrase, candidates)

        if phrase.lower().strip().startswith(("a ", "an ")):
            fresh = True
        if text.startswith("another "):
            fresh = True
            text = text.removeprefix("another ")
        desc, conflicts = descriptor(text)
        if not desc or conflicts or " or " in text:
            return ObjectBinding(text, desc, state="ambiguous" if conflicts or " or " in text else "unresolved")
        matches = tuple(identity for identity, item in self.objects.items() if item.descriptor == desc)
        if not matches and phrase.lower().strip().startswith("the ") and desc.category == desc.description:
            matches = tuple(
                identity for identity, item in self.objects.items() if item.descriptor.category == desc.category
            )
        if matches and not fresh:
            return self._bound(text, matches)
        identity = f"object-{len(self.objects) + 1}"
        result = ObjectBinding(text, desc, identity)
        self.objects[identity] = result
        return result

    def targets(self, phrase: str) -> TargetGroup:
        """Represent explicit groups, quantifiers and plural pronouns symbolically."""
        text = key(phrase)
        if not text:
            return TargetGroup(())
        if text in {"them", "these", "those"}:
            if len(self.groups) == 1:
                prior = next(iter(self.groups.values()))
                return replace(prior, members=tuple(
                    replace(member, mention=text, state="bound") for member in prior.members
                ))
            return TargetGroup((self.mention(text),), "unspecified")
        first, _, rest = text.partition(" ")
        if first in {"all", "every", "each", "both", *QUANTITIES} or first.isdecimal():
            count = 2 if first == "both" else QUANTITIES.get(first, int(first) if first.isdecimal() else None)
            member = self.mention(singular(rest), fresh=True)
            if member.binding_id:
                member = replace(member, state="scene")
            return TargetGroup((member,), "exact" if count is not None else "all", count)
        if " and " in text:
            parts = text.split(" and ")
            last = singular(key(parts[-1]))
            head = last.rsplit(" ", 1)[-1]
            preceding = tuple(key(part) for part in parts[:-1])
            if any(len(part.split()) > 1 and singular(part) != part for part in preceding):
                selectors = tuple(
                    replace(self.mention(singular(part), fresh=True), state="scene")
                    for part in (*preceding, key(parts[-1]))
                )
                return TargetGroup(selectors, "unspecified")
            members = tuple(self.mention(f"{part} {head}" if len(part.split()) == 1 else part)
                            for part in preceding) + (self.mention(last),)
            return TargetGroup(members, "explicit")
        if text.endswith("s") and not text.endswith("ss"):
            return TargetGroup((replace(self.mention(singular(text), fresh=True), state="scene"),), "unspecified")
        return TargetGroup((self.mention(phrase),))

    def remember(self, group: TargetGroup, step_id: str, *, changes_position: bool) -> None:
        """Publish target mentions only after a step has been assembled."""
        identities = tuple(member.binding_id for member in group.members if member.binding_id)
        if identities and self.first_target is None and group.quantifier == "single":
            self.first_target = identities[0]
        if identities and group.quantifier != "single":
            self.groups[identities] = group
        if changes_position and group.quantifier in {"single", "explicit"}:
            self.updated.update(dict.fromkeys(identities, step_id))
