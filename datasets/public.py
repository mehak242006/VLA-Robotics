"""Bounded public detection import with original rights and label metadata."""
import csv
import json
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from urllib.request import urlopen

import cv2

from .common import BUDGET, dump, fingerprint

MAPPING = {"Bottle": "bottle", "Cup": "cup", "Coffee cup": "cup", "Mug": "mug", "Apple": "apple", "Book": "book",
           "Measuring cup": "measuring_cup", "Pitcher (Container)": "pitcher"}
CAP = 3_000_000


def fetch(url, path, cap=CAP):
    if path.exists():
        return
    with urlopen(url, timeout=18) as response:
        data = response.read(cap + 1)
    if len(data) > cap:
        raise ValueError(f"Download cap exceeded for {url}")
    temp = path.with_suffix(".part")
    temp.write_bytes(data)
    temp.replace(path)


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def open_images(root, count):
    if not 1 <= count <= 1000:
        raise ValueError("Expected 1–1000 validation images")
    folder = root / "public"
    images = folder / "images"
    images.mkdir(parents=True, exist_ok=True)
    with (folder / "classes.csv").open(encoding="utf-8-sig", newline="") as stream:
        names = {key: name for key, name in csv.reader(stream) if name in MAPPING}
    candidates = defaultdict(list)
    queues = defaultdict(deque)
    for row in rows(folder / "boxes.csv"):
        mid = row["LabelName"]
        if mid in names and row["IsGroupOf"] == "0" and row["IsDepiction"] == "0":
            if not all(0 <= float(row["X"+end]) <= 1 and 0 <= float(row["Y"+end]) <= 1 for end in ("Min","Max")):
                raise ValueError("Source box outside the normalized frame")
            if float(row["XMin"]) >= float(row["XMax"]) or float(row["YMin"]) >= float(row["YMax"]):
                continue
            identifier = row["ImageID"]
            candidates[identifier].append(row)
            queues[mid].append(identifier)
    metadata = {row["ImageID"]: row for row in rows(folder / "images.csv") if row["ImageID"] in candidates}
    ordered = []
    seen = set()
    while any(queues.values()):
        for queue in queues.values():
            if queue:
                identifier = queue.popleft()
                if identifier in metadata and identifier not in seen:
                    seen.add(identifier)
                    ordered.append(identifier)
    categories = {mid: i for i, mid in enumerate(sorted(names), 1)}

    def one(identifier):
        meta = metadata[identifier]
        if not (meta.get("License") and meta.get("Author")):
            return None, "missing source rights or author"
        if len(identifier) != 16 or any(c not in "0123456789abcdef" for c in identifier):
            return None, "invalid image identifier"
        url = f"https://s3.amazonaws.com/open-images-dataset/validation/{identifier}.jpg"
        path = images / (identifier + ".jpg")
        try:
            fetch(url, path)
            decoded = cv2.imread(str(path))
            if decoded is None:
                return None, "decode failed"
            h, w = decoded.shape[:2]
            return (identifier, path, url, w, h, meta), None
        except (OSError, ValueError) as error:
            return None, str(error)

    output = {"images": [], "annotations": [], "categories": [
        {"id": idx, "name": names[mid], "source_id": mid, "semantic_category": MAPPING[names[mid]],
         "geometry": None, "manipulation_capability": "unknown from RGB"} for mid, idx in categories.items()],
        "official_split": "validation", "annotation_license": "CC BY 4.0",
        "source": "Open Images v5 validation box annotations and image mirror"}
    failures = {}
    hashes = set()
    current = sum(p.stat().st_size for p in root.rglob("*") if p.is_file())
    pending_cap = (BUDGET-current)//CAP
    bounded = []
    for identifier in ordered:
        if not (images/(identifier+".jpg")).exists():
            if pending_cap <= 0:
                continue
            pending_cap -= 1
        bounded.append(identifier)
    with ThreadPoolExecutor(max_workers=8) as pool:
        for offset in range(0, min(len(bounded), 2 * count), 16):
            for result, error in pool.map(one, bounded[offset:offset+16]):
                if error:
                    failures[error] = failures.get(error, 0) + 1
                    continue
                identifier, path, url, w, h, meta = result
                digest = fingerprint(path)
                if digest in hashes:
                    continue
                hashes.add(digest)
                number = len(output["images"]) + 1
                output["images"].append({"id": number, "source_id": identifier, "file_name": path.relative_to(folder).as_posix(),
                                         "width": w, "height": h, "source_url": url, "attribution": meta, "sha256": digest})
                for box in candidates[identifier]:
                    x, y, xmax, ymax = (float(box[name]) for name in ("XMin","YMin","XMax","YMax"))
                    bbox = [x*w, y*h, (xmax-x)*w, (ymax-y)*h]
                    output["annotations"].append({"id": len(output["annotations"])+1, "image_id": number,
                                                  "category_id": categories[box["LabelName"]], "bbox": bbox,
                                                  "area": bbox[2]*bbox[3], "iscrowd": 0, "source_annotation": box})
                if number == count:
                    break
            if len(output["images"]) == count:
                break
    output["skipped"] = failures
    dump(folder / "detection.json", output)
    if not output["images"]:
        raise OSError(f"No Open Images samples decoded: {failures}")
    return len(output["images"])


def coco_local(annotation_path, image_dir, output, count):
    """Filter an existing official split using original image and annotation IDs."""
    source = json.loads(annotation_path.read_text(encoding="utf-8"))
    categories = {row["id"]: row for row in source["categories"] if row["name"] in {"book","cup","bottle","apple"}}
    matching = defaultdict(list)
    for item in source["annotations"]:
        if item["category_id"] in categories and not item.get("iscrowd"):
            matching[item["image_id"]].append(item)
    images, boxes = [], []
    for row in source["images"]:
        name = row["file_name"]
        if row["id"] not in matching or "/" in name or chr(92) in name:
            continue
        path = image_dir / name
        if not path.is_file():
            continue
        decoded = cv2.imread(str(path))
        if decoded is None or decoded.shape[:2] != (row["height"],row["width"]):
            raise ValueError(f"Image shape mismatch: {name}")
        images.append(row | {"sha256": fingerprint(path)})
        boxes.extend(matching[row["id"]])
        if len(images) == count:
            break
    dump(output, {"info": source.get("info", {}), "licenses": source["licenses"], "categories": list(categories.values()),
                  "annotations": boxes, "images": images, "source": "official COCO local copy",
                  "official_split": annotation_path.stem, "annotation_license": "CC BY 4.0"})
    return len(images)
