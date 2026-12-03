"""Command line entry points for Phase 10A data preparation."""
import argparse
import json
from pathlib import Path
import shutil

from datasets.common import ROOT, BUDGET, dump, protected, records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("sources","audit","public","coco","pusht","vision","language","review","apply-review",
                                         "grounding","episodes","validate","export","visualize","package","verify-package","smoke"))
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--count", type=int)
    parser.add_argument("--views", type=int, default=3)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--images", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    root, mode = args.root, args.mode
    root.mkdir(parents=True, exist_ok=True)
    if mode == "sources":
        print(Path("docs/dataset_manifest.json").read_text(encoding="utf-8-sig"))
    elif mode == "audit":
        audit = protected()
        dump(root/"protected.json", audit)
        print({"disk_free_bytes":shutil.disk_usage(root).free, "phase_budget_bytes":BUDGET,
               "protected_files":len(audit["files"]), "historical_seeds":len(audit["seeds"])})
    elif mode in {"public","coco"}:
        from datasets.public import open_images, coco_local
        if mode == "public":
            print(open_images(root,args.count or 500))
        elif args.input and args.images:
            print(coco_local(args.input,args.images,args.output or root/"coco-local.json",args.count or 500))
        else:
            parser.error("coco requires --input and --images")
    elif mode == "vision":
        from datasets.vision import generate
        generate(root,args.count or 2,args.views)
    elif mode in {"language","review","apply-review","grounding"}:
        from datasets.annotations import prepare, review_batch, apply_review, grounding
        if mode == "language":
            prepare(root,args.count or 1800)
        elif mode == "review":
            review_batch(root,args.count or 100)
        elif mode == "apply-review":
            if not args.input:
                parser.error("apply-review requires --input with explicit reviewer decisions")
            apply_review(root,args.input)
        else:
            grounding(root,args.count or 5000)
    elif mode == "episodes":
        from datasets.episodes import collect
        collect(root,args.count or 12)
    elif mode == "pusht":
        from datasets.pusht import prepare_pusht
        prepare_pusht(root,args.count or 50)
    elif mode in {"validate","export","package","verify-package","smoke"}:
        from datasets.quality import validate, exports, bundle, verify_bundle, RGBD, GroundingCrops
        if mode == "validate":
            summary = validate(root)
            dump(args.output or root/"validation.json",summary)
            print(json.dumps(summary))
        elif mode == "export":
            exports(root)
        elif mode == "package":
            print(bundle(root,args.output or Path("outputs/phase10a/synthetic.zip")))
        elif mode == "verify-package":
            print(verify_bundle(args.input or Path("outputs/phase10a/synthetic.zip")))
        else:
            from torch.utils.data import DataLoader
            from transformers import AutoTokenizer
            rgbd = next(iter(DataLoader(RGBD(root,"train"),batch_size=2,num_workers=0)))
            grounding = next(iter(DataLoader(GroundingCrops(root,"train"),batch_size=2,num_workers=0)))
            language = next(row for row in records(root/"export/flan-candidates.jsonl") if row["split"]=="train")
            tokenizer = AutoTokenizer.from_pretrained("weights/flan-t5-small",local_files_only=True)
            sample = tokenizer(language["input"],text_target=language["output"],truncation=False)
            result = {"rgbd":{key:list(value.shape) for key,value in rgbd.items()},
                      "clip_image_batch":list(grounding["rgb"].shape),
                      "flan_input_tokens":len(sample["input_ids"]), "flan_target_tokens":len(sample["labels"])}
            dump(args.output or root/"loader-smoke.json",result)
            print(result)
    elif mode == "visualize":
        from datasets.visuals import visualize
        visualize(root,args.output or Path("outputs/phase10a"))


if __name__ == "__main__":
    main()
