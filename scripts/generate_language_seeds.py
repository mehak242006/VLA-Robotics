"""Author synthetic seed candidates from explicitly labeled prompt families."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CASES = (
 ("basic", "Lift the {o}.", [{"action":"lift","target":"{o}"}], "success", ["lift"]),
 ("spatial", "Set the {o} beside the red cup.", [{"action":"place","target":"{o}","relationship":"next to","reference":"red cup"}], "success", ["relative_placement"]),
 ("conversational", "Could you free up a hand by letting go of the {o}?", [{"action":"release","target":"{o}"}], "success", ["release"]),
 ("multi_object", "Raise both {o}s.", [{"action":"lift","target":"{o}","quantity":2}], "success", ["sequential_group"]),
 ("multi_step", "Pick the {o}, then release it.", [{"action":"pick","target":"{o}"},{"action":"release","target_binding":1}], "success", ["pick","release"]),
 ("temporal", "Before lifting the {o}, release the cup.", [{"action":"release","target":"cup"},{"action":"lift","target":"{o}"}], "success", ["release","lift"]),
 ("numeric", "Shift the {o} 3 cm forward.", [{"action":"move","target":"{o}","direction":"forward","distance":{"value":3,"unit":"cm"}}], "success", ["relative_motion"]),
 ("constraints", "Lift the {o} without disturbing the black disk.", [{"action":"lift","target":"{o}","constraints":[{"kind":"no_move","object":"black disk"}]}], "success", ["lift","constraint_planning"]),
 ("ambiguous", "Take the {o} or the red pin.", [], "ambiguous", []),
 ("contradictory", "Lift the {o}; do not move the {o}.", [], "contradictory", []),
 ("unsupported", "Paint the {o} ivory.", [], "unsupported", ["painting"]),
 ("novel", "Move the smallest {o} upward.", [{"action":"move","target":"smallest {o}","direction":"up"}], "success", ["size_ranking","relative_motion"]),
)

def main():
    out = ROOT/"datasets/language/seed_examples.jsonl"
    records = []
    for primary, instruction, steps, status, caps in CASES:
        for noun in ("brass collet","rose pulley","jade washer","silver flange","wood hoop",
                     "tan spacer","olive rotor","cream ferrule","navy casing","purple socket"):
            records.append({"id":f"seed-{len(records)+1:03}","instruction":instruction.format(o=noun),
                            "expected":{"status":status,"steps":json.loads(json.dumps(steps).replace("{o}",noun))},
                            "category":primary,"source":"Phase 6A authored synthetic templates","authorship":"synthetic",
                            "review_status":"unreviewed","ambiguity":status=="ambiguous","spatial_frame":"robot_base",
                            "required_capabilities":caps,"split":"candidate","family":primary+"-v1",
                            "tags":["pronoun"] if primary=="multi_step" else []})
    out.write_text("".join(json.dumps(row)+"\n" for row in records),encoding="utf-8")

if __name__ == "__main__":
    main()
