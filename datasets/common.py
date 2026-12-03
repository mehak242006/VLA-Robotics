"""Group-safe metadata and artifact integrity helpers."""
import hashlib
import json
import re
from pathlib import Path

BUDGET = 5_000_000_000
ROOT = Path("data/phase10a")


def normalized(text):
    return " ".join(re.findall(r"\w+", text.casefold()))


def protected():
    seeds, commands, files = set(), set(), {}
    for path in sorted(Path("benchmarks").rglob("*")):
        if path.suffix not in {".json", ".jsonl"} or path.name.startswith("phase10"):
            continue
        raw = path.read_bytes()
        files[path.as_posix()] = hashlib.sha256(raw).hexdigest()
        def visit(node, key=""):
            if isinstance(node, dict):
                for k, value in node.items():
                    visit(value, k)
            elif isinstance(node, list):
                for value in node:
                    visit(value, key)
            elif type(node) is int and key in {"seed", "seeds", "scene_seed", "layout_seed"}:
                seeds.add(node)
            elif isinstance(node, str) and key in {"command", "instruction", "original_instruction", "text", "paraphrase"}:
                commands.add(normalized(node))
        if path.suffix == ".json":
            visit(json.loads(raw))
        else:
            for line in raw.splitlines():
                if line.strip():
                    visit(json.loads(line))
    return {"seeds": sorted(seeds), "commands": sorted(commands - {""}), "files": files}


def split(group):
    bucket = int.from_bytes(hashlib.sha256(f"phase10a:2026:{group}".encode()).digest()[:4], "big") % 100
    return "train" if bucket < 70 else "validation" if bucket < 85 else "test"


def dump(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".part")
    temp.write_text(json.dumps(content, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def records(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def write_records(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".part")
    with temp.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    temp.replace(path)


def fingerprint(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()
