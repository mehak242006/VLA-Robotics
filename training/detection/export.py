"""Build and validate the RGB-only Phase 10B.1 training package."""
import argparse
from collections import Counter
import json
from pathlib import Path, PurePosixPath
import shutil
import zipfile

from .config import digest, settings


def json_file(path, data):
    path.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n",encoding="utf-8")


def normalized_box(box, width, height):
    a,b,c,d = box
    if not (0 <= a < c <= width and 0 <= b < d <= height):
        raise ValueError(f"Invalid source box {box}")
    return ((a+c)/(2*width),(b+d)/(2*height),(c-a)/width,(d-b)/height)


def manifest_check(root):
    index = json.loads((root/"SHA256.json").read_text(encoding="utf-8"))
    for key, expected in index.items():
        rel = PurePosixPath(key)
        if rel.is_absolute() or ".." in rel.parts or ":" in key or chr(92) in key:
            raise ValueError("Unsafe manifest path")
        file = root.joinpath(*rel.parts)
        if not file.is_file() or digest(file) != expected:
            raise ValueError(f"Missing or corrupt file {key}")
    return len(index)


def validate(root):
    import cv2
    manifest_check(root)
    index = json.loads((root/"split.json").read_text(encoding="utf-8"))
    cfg = settings()
    if index["taxonomy"] != cfg["names"] or index["version"] != cfg["dataset_version"]:
        raise ValueError("Taxonomy or dataset version mismatch")
    groups, seeds, hashes, identities = {}, {}, {}, set()
    counts = Counter()
    for row in index["samples"]:
        split, name = row["split"], row["id"]
        if (split not in {"train","val","test"} or name in identities
                or groups.setdefault(row["group"],split) != split
                or seeds.setdefault(row["seed"],split) != split
                or row["seed"] in index["protected_seeds"]):
            raise ValueError("Split leakage or duplicate sample ID")
        identities.add(name)
        path = root/"images"/split/(name+".png")
        pixels = cv2.imread(str(path))
        if pixels is None or list(pixels.shape[:2]) != row["shape"]:
            raise ValueError(f"Unreadable image {name}")
        if hashes.setdefault(digest(path),split) != split:
            raise ValueError("Image content leaks across splits")
        labels = (root/"labels"/split/(name+".txt")).read_text().splitlines()
        if len(labels) != len(row["boxes"]):
            raise ValueError("YOLO annotation count mismatch")
        for label, source in zip(labels,row["boxes"],strict=True):
            category,*coords = label.split()
            expected = normalized_box(source["bbox"],row["shape"][1],row["shape"][0])
            if cfg["names"][int(category)] != source["category"] or any(
                abs(float(v)-e)>1e-8 for v,e in zip(coords,expected,strict=True)
            ) or not 0 <= int(category) < len(cfg["names"]):
                raise ValueError("YOLO box or class index mismatch")
            counts[f"{split}/{source['category']}"] += 1
        counts[split] += 1
    return dict(counts)


def build(source, root, archive):
    from datasets.common import protected, records
    from datasets.quality import validate as audit_synthetic
    audit = audit_synthetic(source)
    cfg = settings()
    root.mkdir(parents=True,exist_ok=True)
    partitions, samples, counts = {"train":"train","validation":"val","test":"test"},[],Counter()
    historical = protected()
    for frame in records(source/"vision.jsonl"):
        part = partitions[frame["split"]]
        img = root/"images"/part
        txt = root/"labels"/part
        img.mkdir(parents=True,exist_ok=True)
        txt.mkdir(parents=True,exist_ok=True)
        height,width = frame["shape_hw"]
        name = frame["id"]
        shutil.copyfile(source/frame["path"]/"rgb.png",img/(name+".png"))
        boxes, rows = [],[]
        for obj in frame["objects"]:
            if obj["bbox_xyxy"] is None:
                continue
            label = cfg["names"].index(obj["category"])
            coords = normalized_box(obj["bbox_xyxy"],width,height)
            rows.append(f"{label} "+" ".join(f"{x:.10f}" for x in coords))
            boxes.append({k:obj[k] for k in ("category","asset","visible_pixels","geometry","color")} |
                         {"bbox":obj["bbox_xyxy"]})
            counts[f"{part}/{obj['category']}"] += 1
        (txt/(name+".txt")).write_text("\n".join(rows)+("\n" if rows else ""),encoding="ascii")
        samples.append({"id":name,"group":frame["group"],"seed":frame["seed"],"environment":frame["environment"],
                        "shape":[height,width],"boxes":boxes,"split":part,"provenance":frame["provenance"],
                        "depth_regime":frame["depth_regime"],"rgb_sha256":frame["sha256"]["rgb"]})
        counts[part] += 1
    (root/"dataset.yaml").write_text("train: images/train\nval: images/val\ntest: images/test\nnames:\n"+
                                   "".join(f"  {i}: {n}\n" for i,n in enumerate(cfg["names"])),encoding="ascii")
    json_file(root/"split.json",{"version":cfg["dataset_version"],"taxonomy":cfg["names"],
              "taxonomy_version":cfg["taxonomy_version"],"protected_seeds":historical["seeds"],"samples":samples,
              "public_training_count":0})
    json_file(root/"audit.json",{"source_validation":audit,"yolo_counts":counts,"protected_benchmarks":historical["files"],
                                 "public_training_count":0,"public_validation_unchanged":True})
    support = ("training/__init__.py","training/detection/__init__.py","training/detection/config.py",
                     "training/detection/train.py","training/detection/evaluate.py","training/detection/export.py",
                     "training/detection/preview.py","training/detection/smoke.py",
                     "configs/training_detection.toml","requirements-detection.txt",
                     "docs/detection_training.md","assets/README.md",
                     "notebooks/phase10b1_detection_colab.ipynb","notebooks/phase10b1_detection_kaggle.ipynb")
    for filename in support:
        target=root/filename
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(filename,target)
    files=sorted([root/name for name in (*support,"dataset.yaml","split.json","audit.json")] + [
        root/kind/row["split"]/(row["id"]+suffix)
        for row in samples for kind,suffix in (("images",".png"),("labels",".txt"))
    ])
    json_file(root/"SHA256.json",{p.relative_to(root).as_posix():digest(p) for p in files})
    validate(root)
    archive.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(archive,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=3) as out:
        for p in [*files,root/"SHA256.json"]:
            name=p.relative_to(root).as_posix()
            item=zipfile.ZipInfo(name,date_time=(2026,1,1,0,0,0))
            item.compress_type=zipfile.ZIP_DEFLATED
            out.writestr(item,p.read_bytes(),compress_type=zipfile.ZIP_DEFLATED,compresslevel=3)
    archive.with_suffix(".zip.sha256").write_text(f"{digest(archive)}  {archive.name}\n",encoding="ascii")
    return {"counts":counts,"archive_bytes":archive.stat().st_size,"extracted_bytes":sum(
            p.stat().st_size for p in [*files,root/"SHA256.json"]),"sha256":digest(archive)}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("build","verify","validate"))
    parser.add_argument("--source",type=Path,default=Path("data/phase10a"))
    parser.add_argument("--root",type=Path,default=Path("data/phase10b1"))
    parser.add_argument("--archive",type=Path,default=Path("outputs/phase10b1/detection-training.zip"))
    args=parser.parse_args()
    if args.mode=="build":
        result=build(args.source,args.root,args.archive)
        json_file(args.archive.parent/"package-report.json",result)
    elif args.mode=="verify":
        result=manifest_check(args.root)
    else:
        result=validate(args.root)
    print(result)


if __name__=="__main__":
    main()
