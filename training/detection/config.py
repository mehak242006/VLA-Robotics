"""Configuration and checkpoint contract shared between cloud and Windows."""
import hashlib
import json
from pathlib import Path
import tomllib

CONFIG = Path(__file__).resolve().parents[2] / "configs/training_detection.toml"
PUBLIC = {"Apple":"apple", "Bottle":"bottle", "Mug":"mug"}
COCO = {"apple":"apple", "bottle":"bottle"}


def settings():
    data = tomllib.loads(CONFIG.read_text(encoding="utf-8"))
    if len(set(data["names"])) != len(data["names"]) or data["profiles"]["pilot"] >= data["profiles"]["full"]:
        raise ValueError("Invalid taxonomy or experiment profiles")
    return data


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def checkpoint_metadata(weights):
    weights = Path(weights)
    if not weights.is_file():
        raise FileNotFoundError(weights)
    if weights.suffix != ".pt":
        raise ValueError("Expected a trusted Ultralytics .pt checkpoint")
    metadata = json.loads(weights.with_suffix(".json").read_text(encoding="utf-8"))
    cfg = settings()
    for field in ("architecture","taxonomy_version","dataset_version","names"):
        if metadata.get(field) != cfg[field]:
            raise ValueError(f"Incompatible checkpoint {field}")
    if metadata.get("sha256") != digest(weights):
        raise ValueError("Checkpoint SHA-256 differs from sidecar")
    if metadata.get("phase") != "supervised_finetuned" or not all(metadata.get(k) for k in (
            "training","dependencies","validation","dataset_manifest_sha256")):
        raise ValueError("Checkpoint lacks required training and validation provenance")
    return metadata
