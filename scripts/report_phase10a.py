"""Write the Phase 10A measured report from validated local artifacts."""
from collections import Counter
import json
from pathlib import Path
import shutil
import numpy as np

from datasets.common import ROOT, dump, fingerprint, protected, records
from datasets.quality import validate, verify_bundle
from examples.environment_evaluation import resident_mib


def main():
    audit = protected()
    planned = json.loads((ROOT/"protected.json").read_text(encoding="utf-8"))
    if planned != audit:
        raise ValueError("Historical benchmark inventory or bytes changed since the dataset audit")
    scope = ROOT/"public/detection.json"
    public = json.loads(scope.read_text(encoding="utf-8"))
    mapping = {c["id"]:c["name"] for c in public["categories"]}
    push = list(records(ROOT/"public-episodes.jsonl"))
    panda = list(records(ROOT/"episodes.jsonl"))
    language = list(records(ROOT/"language.jsonl"))
    matches = list(records(ROOT/"grounding.jsonl"))
    generated = [r for r in language if "task" in r]
    vision = list(records(ROOT/"vision.jsonl"))
    visible = [o for r in vision for o in r["objects"] if o["visible_pixels"]]
    length_distribution = Counter(len(r["instruction"].split()) for r in language)
    archive = Path("outputs/phase10a/synthetic.zip")
    pilot = Path("data/phase10a-pilot")
    evaluation = [{"episode":r["id"],"instruction":r["instruction"],"seed":r["seed"],
                   "environment":r["environment"],
                   "completed_physical_witness":r["success"],
                   "runtime_status":r["runtime_result"],"reason":r["reason"],"trace_folder":r["path"]}
                  for r in panda if r["split"]=="test"]
    result = {
        "phase":"10A", "validation":validate(ROOT), "historical_evaluation_protection":audit,
        "actual_public":{"source":public["source"],"official_split":public["official_split"],
                         "classes":Counter(mapping[x["category_id"]] for x in public["annotations"]),
                         "skipped":public["skipped"],"annotation_sha256":fingerprint(scope)},
        "synthetic_pilot":{"observations":sum(1 for _ in records(pilot/"vision.jsonl")),"separate_root":True,
                           "bytes":sum(p.stat().st_size for p in pilot.rglob("*") if p.is_file())},
        "vision_distributions":{"visible_pixels_p05_p50_p95":np.percentile([o["visible_pixels"] for o in visible],[5,50,95]).tolist(),
                                "depth_valid_fraction_p05_p50_p95":np.percentile([r["depth_valid_fraction"] for r in vision],[5,50,95]).tolist(),
                                "visible_instance_count":len(visible),
                                "fully_hidden_instance_count":sum(not o["visible_pixels"] for r in vision for o in r["objects"]),
                                "distinct_scene_asset_ids":len({o["asset"] for r in vision for o in r["objects"]})},
        "language":{"review_status":Counter(r["review_status"] for r in language),
                    "families":Counter(r["family"] for r in language),
                    "generated_multistep":sum(len(r.get("task",{}).get("steps",[]))>1 for r in language),
                    "words_per_instruction":length_distribution,
                    "generated_relations":Counter(step["command"]["relationship"] or "none" for r in generated
                                                  for step in r["task"]["steps"]),
                    "review_batch":sum(1 for _ in records(ROOT/"review_batch.jsonl"))},
        "grounding":{"families":Counter(r["family"] for r in matches),
                     "scenes":len({r["scene"] for r in matches}),
                     "positive":sum(r["match"] for r in matches),"negative":sum(not r["match"] for r in matches)},
        "pusht":{"episodes":len(push),"frames":sum(r["length"] for r in push),"source_success":sum(r["success"] for r in push),
                 "representation":push[0]["representation"],"retargeting":"not validated"},
        "panda":{"attempts":len(panda),"outcomes":Counter(r["disposition"] for r in panda),
                 "by_environment":Counter(f"{r['environment']}/{r['disposition']}" for r in panda),
                 "by_split":Counter(f"{r['split']}/{r['disposition']}" for r in panda),
                 "pilot_attempts":sum(1 for _ in records(ROOT/"episode-pilot.jsonl"))},
        "panda_evaluation_index":{"semantics":"Separate held-out command family. Positive feasibility witness subset is descriptive.",
                                  "held_out_family_cases":evaluation},
        "baseline_models":json.loads((ROOT/"baseline-models.json").read_text(encoding="utf-8")),
        "loader_smoke":json.loads((ROOT/"loader-smoke.json").read_text(encoding="utf-8")),
        "resources":{"free_bytes_now":shutil.disk_usage(ROOT).free,"validation_process_resident_mib":resident_mib(),
                     "portable_bundle_bytes":archive.stat().st_size,"portable_bundle_sha256":fingerprint(archive),
                     "portable_bundle_verified_members":verify_bundle(archive)},
        "artifacts":{name:(Path("outputs/phase10a")/name).as_posix() for name in
                     ("synthetic-grid.png","public-grid.png","rgb-depth-cloud.png","episode-grid.png","pusht-grid.png","synthetic.zip")},
    }
    dump(ROOT/"evaluation-index.json", result["panda_evaluation_index"])
    dump(Path("benchmarks/phase10a.json"),result)
    dump(ROOT/"validation.json",result["validation"])
    print(result["panda"],result["resources"])


if __name__ == "__main__":
    main()
