"""Synthetic language candidates, review export, and observation grounding pairs."""
from dataclasses import asdict
from itertools import product
from pathlib import Path

from language.baseline_decomposer import BaselineDecomposer
from language.task_schema import Task, TaskStep
from .common import normalized, protected, records, split, write_records


TEMPLATES = (
    ("pickup", "Please pick up the {a}."),
    ("pickup", "Could you lift the {a} for me?"),
    ("grasp", "Can you grasp the {a}?"),
    ("relative-left", "Could you move the {a} to the left of the {b}?"),
    ("relative-left", "Put the {a} left of the {b}, please."),
    ("relative-front", "Position the {a} in front of the {b}."),
    ("relative-near", "Set the {a} beside the {b}, please."),
    ("relative-far", "Please move the {a} farther from the {b}."),
    ("distance", "Shift the {a} forward by 5 cm."),
    ("distance", "Move the {a} 12 cm to the right."),
    ("region", "Could you put the {a} in the sorting region?"),
    ("relative-size", "Lift the smaller {a}."),
    ("position", "Please grasp the leftmost {a}."),
    ("sequence-reference", "Move the {a} first, then place the {b} behind it."),
    ("sequence-reference", "Pick up the {a}, then set it next to the {b}."),
    ("sequence-two", "Lift the {a}, then grasp the {b}."),
    ("quantifier", "Move all the {plural} without disturbing the {b}."),
    ("quantifier", "Please grasp both {plural}."),
    ("protection", "Move the {a} behind the {b} without disturbing the green cube."),
    ("contradiction", "Lift the {a} without moving the {a}."),
    ("unsupported", "Stack the {a} on top of the {b}."),
    ("unsupported", "Paint the {a} purple."),
    ("ambiguous", "Put it beside the other one."),
    ("ambiguous", "Put the {a} next to that one."),
)
SUBJECTS = tuple(f"{color} {noun}" for color, noun in product(
    ("blue", "yellow", "white", "brown", "purple", "orange", "gray", "black"),
    ("bottle", "cube", "package", "notebook", "mug", "container", "apple")))
ANCHORS = ("red cube", "green bottle", "gray package", "white mug", "orange container")
TOPICS = {"bottle": "bottles", "cube": "cubes", "package": "packages", "notebook": "notebooks",
          "mug": "mugs", "container": "containers", "apple": "apples"}


def prepare(root, limit=1800):
    if limit < 1:
        raise ValueError("Language limit must be positive")
    old = set(protected()["commands"])
    decomposer = BaselineDecomposer()
    def candidates():
        authored = Path("datasets/language/seed_examples.jsonl")
        for row in records(authored):
            yield row | {"partition": "legacy_candidates", "annotation_provenance": "original Phase 6A",
                         "review_notes": "", "revisions": []}
        observed = set(old)
        for row in records(authored):
            observed.add(normalized(row["instruction"]))
        count = 0
        # Interleave families before expanding reference combinations.
        for index, (anchor, subject) in enumerate(product(ANCHORS, SUBJECTS)):
            for family, template in TEMPLATES:
                text = template.format(a=subject, b=anchor, plural=TOPICS[subject.split()[-1]])
                key = normalized(text)
                if key in observed or subject == anchor:
                    continue
                observed.add(key)
                task = asdict(decomposer.decompose(text).task)
                if family == "ambiguous" and task["status"] not in {"ambiguous", "incomplete"}:
                    continue
                yield {"id": f"generated-{count:05d}", "instruction": text, "family": family,
                       "partition": split(f"language/{family}"), "source": "Phase 10A compositional templates",
                       "generation_method": "deterministic phrase templates",
                       "annotation_provenance": "BaselineDecomposer machine prelabel pending independent review",
                       "review_status": "unreviewed", "review_notes": "", "revisions": [],
                       "task": task, "template_index": index}
                count += 1
                if count >= limit:
                    return
    from collections import Counter
    materialized = list(candidates())
    sizes = Counter(row["family"] for row in materialized if row["partition"] != "legacy_candidates")
    generated = sum(sizes.values())
    remaining = {"train":.70*generated, "validation":.15*generated, "test":.15*generated}
    partitions = {}
    for family,size in sorted(sizes.items(),key=lambda item:(-item[1],item[0])):
        partition = max(remaining,key=remaining.get)
        partitions[family] = partition
        remaining[partition] -= size
    for row in materialized:
        if row["partition"] != "legacy_candidates":
            row["partition"] = partitions[row["family"]]
    write_records(root / "language.jsonl", materialized)


def review_batch(root, count=100):
    from collections import defaultdict, deque
    by_family = defaultdict(deque)
    for row in records(root / "language.jsonl"):
        by_family[row["family"]].append(row)
    rows = []
    while len(rows) < count and any(by_family.values()):
        for group in by_family.values():
            if group and len(rows) < count:
                rows.append(group.popleft() | {"decision": "", "correction": None, "reviewer": ""})
    write_records(root / "review_batch.jsonl", rows)


def grounding(root, limit=5000):
    from collections import Counter
    from simulation.environments import list_environments

    if limit < len(list_environments()):
        raise ValueError("Grounding limit must cover each environment")
    quota = limit // len(list_environments())
    def pairs():
        index = 0
        totals = Counter()
        for frame in records(root / "vision.jsonl"):
            env = frame["environment"]
            if totals[env] >= quota:
                continue
            visible = [obj for obj in frame["objects"] if obj["visible_pixels"] >= 24 and obj["color"]]
            if len(visible) < 2:
                continue
            start = frame["seed"] % len(visible)
            for obj in (visible[start:] + visible[:start])[:2]:
                matches = [item for item in visible if (item["color"], item["category"]) ==
                           (obj["color"], obj["category"])]
                if len(matches) != 1:
                    continue
                ordered = sorted((item for item in visible if item != obj),
                                 key=lambda item: (item["color"] != obj["color"],
                                                   item["category"] != obj["category"], item["instance"]))
                name = f"the {obj['color']} {obj['category']}"
                labels = [("color_and_semantic_category",name,None,ordered[0])]
                if len(visible) >= 3:
                    for anchor in ordered:
                        anchor_name = f"the {anchor['color']} {anchor['category']}"
                        if sum((item["color"],item["category"]) == (anchor["color"],anchor["category"]) for item in visible) != 1:
                            continue
                        delta = obj["center_world_m"][1] - anchor["center_world_m"][1]
                        wrong_side = [item for item in visible if item not in (obj,anchor)
                                      and (item["center_world_m"][1]-anchor["center_world_m"][1])*delta < 0]
                        if abs(delta)>.09 and wrong_side:
                            direction = "left" if delta>0 else "right"
                            labels.append(("combined_spatial_attributes",
                                           f"{name} {direction} of {anchor_name}",anchor["asset"],wrong_side[0]))
                            break
                for family, description, anchor, negative in labels:
                    if totals[env]+2 > quota:
                        break
                    for candidate in (obj,negative):
                        yield {"id": f"pair-{index:06d}", "scene": frame["group"], "sample": frame["id"],
                               "split": frame["split"], "path": frame["path"] + "/rgb.png",
                               "bbox_xyxy": candidate["bbox_xyxy"], "text": description,
                               "match": candidate == obj, "asset": candidate["asset"],"anchor_asset":anchor,
                               "family": family, "provenance": frame["provenance"]}
                        index += 1
                        totals[env] += 1
    write_records(root / "grounding.jsonl", pairs())


def valid_task(task, instruction):
    if not isinstance(task,dict) or set(task) != set(Task.__dataclass_fields__):
        return False
    return (task["original_instruction"] == instruction
            and task["status"] in {"success","ambiguous","incomplete","contradictory","unsupported"}
            and task["spatial_frame"] in {"robot_base","world","camera_optical"}
            and isinstance(task["steps"],list)
            and all(isinstance(step,dict) and set(step)==set(TaskStep.__dataclass_fields__)
                    and isinstance(step["command"],dict) and isinstance(step["targets"],dict)
                    and isinstance(step["dependencies"],list) for step in task["steps"]))


def apply_review(root, input_path):
    """Apply explicit reviewer decisions to a separate audited language export."""
    decisions = {}
    for row in records(input_path):
        if not row.get("decision"):
            continue
        if row["id"] in decisions or not row.get("reviewer", "").strip() or row["decision"] not in {"accept","correct","reject","flag_ambiguity"}:
            raise ValueError("Each review decision needs one attributable reviewer")
        decisions[row["id"]] = row
    from datetime import datetime, timezone
    source = list(records(root/"language.jsonl"))
    if decisions.keys() - {row["id"] for row in source}:
        raise ValueError("Review contains unknown IDs")
    status = {"accept":"reviewed","correct":"reviewed","reject":"rejected","flag_ambiguity":"flagged_ambiguity"}
    for row in source:
        decision = decisions.get(row["id"])
        if not decision:
            continue
        if row["instruction"] != decision.get("instruction"):
            raise ValueError("Review instruction does not match original")
        notes = decision.get("review_notes","")
        action = decision["decision"]
        previous = row.get("task")
        if action == "correct":
            correction = decision.get("correction")
            if not valid_task(correction,row["instruction"]):
                raise ValueError("Correction must carry the typed task fields")
            row["task"] = correction
        row["review_status"] = status[action]
        row["review_notes"] = notes
        row.setdefault("revisions",[]).append({"decision":action,"reviewer":decision["reviewer"],"notes":notes,
                                                "timestamp":datetime.now(timezone.utc).isoformat(),
                                                **({"previous_task":previous} if action=="correct" else {})})
    write_records(root/"language-reviewed.jsonl",source)
