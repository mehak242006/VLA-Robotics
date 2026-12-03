"""Validate annotation records, review gate, and conservative split leakage."""
import argparse
import json
from pathlib import Path
import re
from difflib import SequenceMatcher

ROOT = Path(__file__).resolve().parents[1]
REQUIRED = {"id","instruction","expected","category","source","authorship","review_status","ambiguity",
            "spatial_frame","required_capabilities","split","family","tags"}

def canonical(text):
    return " ".join(re.findall(r"\w+",text.casefold()))

def validate(rows, reserved=()):
    """Return all schema, provenance, duplicate and cross-split problems."""
    errors, ids, texts, families = [], set(), {}, {}
    reserved = tuple(map(canonical,reserved))
    for row in rows:
        if not REQUIRED <= row.keys():
            errors.append("missing fields")
            continue
        identity, family, split = row["id"],row["family"],row["split"]
        if any(not isinstance(row[k],str) or not row[k].strip() for k in
               ("id","instruction","category","source","family")):
            errors.append("invalid string field")
            continue
        if (not isinstance(row["expected"],dict) or row["expected"].get("status") not in
            {"success","ambiguous","incomplete","unsupported","contradictory"} or
            not isinstance(row["expected"].get("steps"),list) or
            not isinstance(row["ambiguity"],bool) or
            any(not isinstance(row[k],list) or any(not isinstance(x,str) for x in row[k])
                for k in ("required_capabilities","tags"))):
            errors.append(f"{identity}: invalid structured annotation")
        if (split not in {"candidate","train","development","evaluation"} or
            row["spatial_frame"] not in {"robot_base","world","camera_optical"} or
            row["authorship"] not in {"synthetic","human"} or row["review_status"] not in {"unreviewed","reviewed"}):
            errors.append(f"{identity}: invalid provenance enum")
        if split != "candidate" and (row["review_status"]!="reviewed" or not row.get("reviewer")):
            errors.append(f"{identity}: missing review")
        if split=="evaluation" and row["authorship"]!="human":
            errors.append(f"{identity}: evaluation requires independent human authorship")
        text = canonical(row["instruction"])
        if identity in ids or text in texts:
            errors.append(f"{identity}: duplicate")
        if family in families and families[family]!=split:
            errors.append(f"{identity}: family crosses splits")
        if split in {"train","development"} and any(SequenceMatcher(None,text,r).ratio()>=.92 for r in reserved):
            errors.append(f"{identity}: held-out overlap")
        if any(other_split!=split and SequenceMatcher(None,text,other).ratio()>=.92 for other,other_split in texts.items()):
            errors.append(f"{identity}: possible near-duplicate across splits")
        ids.add(identity)
        texts[text]=split
        families[family]=split
    return errors

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path",type=Path,nargs="?",default=ROOT/"datasets/language/seed_examples.jsonl")
    args=parser.parse_args()
    rows=[json.loads(line) for line in args.path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    reserved=[line.split("|")[0] for path in (ROOT/"benchmarks/language").glob("*held_out.txt")
              for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip() and not line.startswith("[")]
    errors=validate(rows,reserved)
    if errors: parser.exit(1,"\n".join(errors)+"\n")
    print(f"Validated {len(rows)} records; {sum(r['review_status']=='reviewed' for r in rows)} reviewed")

if __name__=="__main__":
    main()
