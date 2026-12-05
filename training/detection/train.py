"""Manual GPU entry point. Importing or showing configuration never trains."""
import argparse
from importlib.metadata import version
import json
from pathlib import Path
import shutil

from .config import digest, settings
from .export import json_file, manifest_check


def options(args):
    cfg=settings()
    if args.batch < 1 or args.workers < 0:
        raise ValueError("Batch must be positive and worker count nonnegative")
    return dict(data=str((args.root/"dataset.yaml").resolve()),epochs=cfg["profiles"][args.profile],
                imgsz=cfg["imgsz"],batch=args.batch,workers=args.workers,seed=args.seed,
                device=args.device,patience=cfg["patience"],optimizer=cfg["optimizer"],
                amp=cfg["amp"],save=True,save_period=cfg["save_period"],pretrained=True,
                deterministic=True,plots=True,project=str(args.output.resolve()),name=args.profile,
                **cfg["augmentation"])


def main():
    cfg=settings()
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path("."))
    parser.add_argument("--weights",type=Path)
    parser.add_argument("--resume",type=Path)
    parser.add_argument("--trust-checkpoint",action="store_true")
    parser.add_argument("--profile",choices=tuple(cfg["profiles"]),default="pilot")
    parser.add_argument("--batch",type=int,default=cfg["batch"])
    parser.add_argument("--workers",type=int,default=cfg["workers"])
    parser.add_argument("--device",default="0")
    parser.add_argument("--seed",type=int,default=cfg["seed"])
    parser.add_argument("--output",type=Path,default=Path("runs/detection"))
    parser.add_argument("--execute",action="store_true")
    args=parser.parse_args()
    kwargs=options(args)
    if not args.execute:
        print(json.dumps(kwargs,indent=2))
        return
    import torch
    if not torch.cuda.is_available() or args.device.casefold()=="cpu":
        parser.error("Select a CUDA GPU to execute training")
    from ultralytics import YOLO
    manifest_check(args.root)
    weights=args.resume or args.weights
    if weights is None or not weights.is_file() or weights.suffix!=".pt":
        parser.error("Provide a local trusted initialization or a retained last.pt")
    if args.resume and not args.trust_checkpoint:
        parser.error("Review the resume checkpoint before explicitly trusting it")
    manifest = args.root/"SHA256.json"
    if args.resume:
        recorded = args.resume.parent.parent/"dataset-SHA256.json"
        if not recorded.is_file() or digest(recorded)!=digest(manifest):
            parser.error("Resume requires the retained run manifest and identical prepared data")
    if not args.resume and digest(weights)!=cfg["checkpoint_sha256"] and not args.trust_checkpoint:
        parser.error("Initialization SHA-256 does not match the verified upstream model")
    model=YOLO(str(weights),task="detect")
    def retain_manifest(trainer):
        shutil.copyfile(manifest,Path(trainer.save_dir)/"dataset-SHA256.json")
    model.add_callback("on_train_start",retain_manifest)
    if args.resume:
        model.train(resume=str(weights),device=args.device,batch=args.batch,workers=args.workers,data=kwargs["data"])
    else:
        model.train(**kwargs)
    directory=Path(model.trainer.save_dir)
    checkpoint=directory/"weights/best.pt"
    if not checkpoint.is_file():
        raise RuntimeError("Training did not produce a best checkpoint")
    best=YOLO(str(checkpoint),task="detect")
    if [best.names[i] for i in range(len(best.names))] != cfg["names"]:
        raise RuntimeError("Best checkpoint taxonomy mismatch")
    metrics=best.val(data=kwargs["data"],split="val",device=args.device,imgsz=cfg["imgsz"],
                     batch=args.batch,workers=args.workers,plots=True,
                     project=str(directory),name="validation")
    binding={k:cfg[k] for k in ("architecture","taxonomy_version","dataset_version","names")}
    metadata=binding | {"phase":"supervised_finetuned","sha256":digest(checkpoint),
                        "training":json.loads(json.dumps(vars(model.trainer.args),default=str)),
                        "initialization_sha256":digest(weights),
                        "dataset_manifest_sha256":digest(manifest),
                        "training_source":"Phase 10B.1 synthetic-only verified RGB",
                        "validation":{"precision":float(metrics.box.mp),"recall":float(metrics.box.mr),
                                      "map50":float(metrics.box.map50),"map50_95":float(metrics.box.map)},
                        "dependencies":{key:version(key) for key in ("ultralytics","torch","torchvision")}}
    json_file(checkpoint.with_suffix(".json"),metadata)
    shutil.copyfile(args.root/"SHA256.json",directory/"dataset-SHA256.json")
    print(checkpoint)


if __name__=="__main__":
    main()
