"""Load a real YOLO minibatch without updating model parameters."""
import argparse
import json
from pathlib import Path
import shutil

from .config import settings
from .export import json_file


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path("data/phase10b1"))
    p.add_argument("--output",type=Path,default=Path("outputs/phase10b1/loader.json"))
    args=p.parse_args()
    import torch
    from ultralytics.data.dataset import YOLODataset
    from ultralytics.utils import DEFAULT_CFG
    cfg=settings()
    index=json.loads((args.root/"split.json").read_text(encoding="utf-8"))
    output=args.output.parent/"loader-fixture"
    for kind in ("images","labels"):
        (output/kind).mkdir(parents=True,exist_ok=True)
    rows={}
    for row in index["samples"]:
        if row["split"]=="train":
            rows.setdefault(row["environment"],row)
    for row in rows.values():
        for kind,suffix in (("images",".png"),("labels",".txt")):
            name=row["id"]+suffix
            shutil.copyfile(args.root/kind/"train"/name,output/kind/name)
    dataset=YOLODataset(img_path=str(output/"images"),imgsz=320,batch_size=4,augment=False,
                        hyp=DEFAULT_CFG,cache=False,data={"names":dict(enumerate(cfg["names"])),"nc":len(cfg["names"])})
    batch=next(iter(torch.utils.data.DataLoader(dataset,batch_size=4,num_workers=0,collate_fn=dataset.collate_fn)))
    report={"shape":list(batch["img"].shape),"label_count":int(batch["cls"].numel()),
            "classes":sorted(set(int(v) for v in batch["cls"].flatten())),"trained_steps":0,
            "train_case_ids":[r["id"] for r in rows.values()]}
    json_file(args.output,report)
    print(report)


if __name__=="__main__":
    main()
