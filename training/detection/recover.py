"""Verify and recover the two manually trained detector runs."""
import csv
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import shutil
import stat
from zipfile import ZipFile

from .config import checkpoint_metadata, digest, settings
from .export import json_file

ROOT = Path("outputs/phase10b1")


def inspect(archive, expected, manifest, destination):
    cfg = settings()
    with ZipFile(archive) as bundle:
        seen = set()
        for member in bundle.infolist():
            name = member.filename
            path = PurePosixPath(name)
            if (path.is_absolute() or not path.parts or ".." in path.parts or ":" in name or chr(92) in name
                    or any(part.endswith((".", " ")) or Path(part).is_reserved() for part in path.parts)
                    or name.rstrip("/").casefold() in seen
                    or stat.S_ISLNK(member.external_attr >> 16)):
                raise ValueError(f"Unsafe or duplicate member {name}")
            seen.add(name.rstrip("/").casefold())
        if sum(m.file_size for m in bundle.infolist()) > 500_000_000 or bundle.testzip() is not None:
            raise ValueError("Archive exceeds recovery budget or has corrupted files")
        metadata = json.loads(bundle.read("weights/best.json"))
        log = list(csv.DictReader(io.StringIO(bundle.read("results.csv").decode())))
        if [int(r["epoch"]) for r in log] != list(range(1,len(log)+1)) or len(log) > expected:
            raise ValueError("Nonconsecutive or unexpected epochs")
        args = dict(line.split(": ",1) for line in bundle.read("args.yaml").decode().splitlines() if ": " in line)
        if int(args["epochs"]) != expected or metadata["training"]["epochs"] != expected:
            raise ValueError("Run profile mismatch")
        if not log or (expected==5 and len(log)!=5) or (expected==50 and len(log)<=5):
            raise ValueError("Incorrect or duplicate pilot run")
        digests = {}
        for label in ("best","last"):
            with bundle.open(f"weights/{label}.pt") as stream:
                digests[label] = hashlib.file_digest(stream,"sha256").hexdigest()
        if metadata["sha256"] != digests["best"]:
            raise ValueError("Checkpoint integrity mismatch")
        manifest_bytes = bundle.read("dataset-SHA256.json")
        if json.loads(manifest_bytes) != manifest or hashlib.sha256(manifest_bytes).hexdigest() != metadata["dataset_manifest_sha256"]:
            raise ValueError("Training dataset manifest mismatch")
        if metadata["initialization_sha256"] != cfg["checkpoint_sha256"] or metadata["names"] != cfg["names"]:
            raise ValueError("Initialization or taxonomy mismatch")
        # Extract only verified entries into an isolated run folder.
        for member in bundle.infolist():
            if member.is_dir():
                continue
            target = destination.joinpath(*PurePosixPath(member.filename).parts)
            target.parent.mkdir(parents=True,exist_ok=True)
            with bundle.open(member) as src, target.open("wb") as dst:
                shutil.copyfileobj(src,dst)
        checkpoint_metadata(destination/"weights/best.pt")
        return dict(archive=archive.as_posix(),archive_sha256=digest(archive),checkpoints=digests,
                    completed_epochs=len(log),planned_epochs=expected,
                    best_logged_map_epoch=int(max(log,key=lambda r:float(r["metrics/mAP50-95(B)"]))["epoch"]),
                    first_epoch=log[0],last_epoch=log[-1],metadata=metadata,
                    checkpoint_bytes={label:(destination/f"weights/{label}.pt").stat().st_size for label in digests})


def main():
    manifest=json.loads(Path("data/phase10b1/SHA256.json").read_text())
    runs={}
    for name,epochs in (("pilot",5),("full",50)):
        paths=list((ROOT/name).glob("*.zip"))
        if len(paths)!=1:
            raise ValueError(f"Expected exactly one result archive in {name}")
        runs[name]=inspect(paths[0],epochs,manifest,ROOT/"recovered"/name)
    if runs["pilot"]["checkpoints"]["best"] == runs["full"]["checkpoints"]["best"]:
        raise ValueError("Full checkpoint is a duplicate of the pilot")
    compare=("data","imgsz","batch","seed","optimizer","patience","pretrained","amp",
             "hsv_h","hsv_s","hsv_v","degrees","translate","scale","mosaic","mixup")
    approved=runs["pilot"]["metadata"]["training"]
    if any(approved[key]!=runs["full"]["metadata"]["training"][key] for key in compare):
        raise ValueError("Pilot and full training settings differ outside the run schedule")
    json_file(ROOT/"recovered/runs.json",runs)


if __name__=="__main__":
    main()
