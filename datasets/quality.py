"""Validate prepared data and materialize small training indexes."""
from collections import Counter
import json
from pathlib import Path
import zipfile

import cv2
import numpy as np

from .common import BUDGET, dump, fingerprint, normalized, protected, records, write_records
from .annotations import valid_task


def read_image(path):
    value = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if value is None:
        raise ValueError(f"Missing or corrupt image: {path}")
    return value


def validate_frame(root, frame):
    folder = root / frame["path"]
    rgb, depth, mask = (read_image(folder / name) for name in ("rgb.png","depth.png","instances.png"))
    h, w = frame["shape_hw"]
    if rgb.shape != (h,w,3) or depth.shape != (h,w) or mask.shape != (h,w):
        raise ValueError(f"Shape mismatch: {frame['id']}")
    if depth.dtype != np.uint16 or mask.dtype != np.uint16 or not np.isclose(np.count_nonzero(depth)/depth.size, frame["depth_valid_fraction"]):
        raise ValueError("Depth encoding or validity disagreement")
    matrix = np.asarray(frame["camera_to_world"])
    intrinsics = np.asarray(frame["intrinsics"])
    if (matrix.shape != (4,4) or not np.isfinite(matrix).all()
            or not np.allclose(matrix[3], (0,0,0,1))
            or not np.allclose(matrix[:3,:3].T@matrix[:3,:3], np.eye(3), atol=1e-5)
            or np.linalg.det(matrix[:3,:3]) < 0.99999 or not np.isfinite(intrinsics).all()
            or min(intrinsics[:2]) <= 0 or frame["frame"] != "world"):
        raise ValueError("Invalid calibration")
    ids = set()
    for obj in frame["objects"]:
        identity = obj["instance"]
        if identity in ids or not(obj["asset_license"] and obj["category"] and obj["geometry"]):
            raise ValueError("Invalid instance provenance")
        ids.add(identity)
        y, x = np.nonzero(mask == identity)
        actual = [int(x.min()),int(y.min()),int(x.max()+1),int(y.max()+1)] if len(x) else None
        if actual != obj["bbox_xyxy"] or len(x) != obj["visible_pixels"]:
            raise ValueError("Mask and visible box disagree")
        if min(obj["dimensions_m"]) <= 0 or not np.isfinite((*obj["center_world_m"], *obj["dimensions_m"])).all():
            raise ValueError("Invalid physical geometry")
    if not set(np.unique(mask)) <= ids | {0}:
        raise ValueError("Unknown mask instance")
    for key, file in (("rgb", "rgb.png"), ("depth", "depth.png"), ("mask", "instances.png")):
        if fingerprint(folder / file) != frame["sha256"][key]:
            raise ValueError(f"Checksum mismatch: {folder / file}")
    return rgb, depth, mask


def validate(root):
    historical = protected()
    old_commands, old_seeds = set(historical["commands"]), set(historical["seeds"])
    counts = Counter()
    groups, hashes, scenes, instructions = {}, {}, set(), set()
    visual_neighbors = {}
    dimensions, categories, geometry, distributions, statuses = Counter(), Counter(), Counter(), Counter(), Counter()
    frame_index = {}
    for frame in records(root / "vision.jsonl"):
        identifier, group, partition = frame["id"], frame["group"], frame["split"]
        if identifier in frame_index or frame["seed"] in old_seeds:
            raise ValueError("Duplicate sample or historical seed")
        if groups.setdefault(group, partition) != partition:
            raise ValueError("Scene leaked into a different split")
        if hashes.setdefault(frame["sha256"]["rgb"], partition) != partition:
            raise ValueError("Duplicate RGB across splits")
        if not frame["provenance"]:
            raise ValueError("Missing source provenance")
        rgb, _, _ = validate_frame(root, frame)
        thumbnail = cv2.resize(rgb,(16,12),interpolation=cv2.INTER_AREA)
        luminance = cv2.cvtColor(thumbnail,cv2.COLOR_BGR2GRAY)
        visual_key = (frame["environment"],np.packbits(luminance[:,1:] > luminance[:,:-1]).tobytes())
        previous = visual_neighbors.setdefault(visual_key,[])
        for source_partition, source_thumb in previous:
            if source_partition != partition and np.abs(source_thumb.astype(float)-thumbnail).mean() <= .75:
                raise ValueError(f"Near-identical image in another split: {identifier}")
        previous.append((partition,thumbnail))
        frame_index[identifier] = (group, partition)
        scenes.add(group)
        distributions[f"{frame['environment']}/{partition}/{frame['depth_regime']}"] += 1
        counts["synthetic_rgbd"] += 1
        for obj in frame["objects"]:
            if obj["bbox_xyxy"]:
                categories[obj["category"]] += 1
                geometry[obj["geometry"]] += 1
                x0,y0,x1,y1 = obj["bbox_xyxy"]
                dimensions[str(((x1-x0)*(y1-y0))//500*500)] += 1
    for path in ("language.jsonl","grounding.jsonl","episodes.jsonl","public-episodes.jsonl"):
        if not (root/path).exists():
            continue
        unique = set()
        for row in records(root/path):
            if row["id"] in unique:
                raise ValueError("Duplicate record")
            unique.add(row["id"])
            counts[path] += 1
            if path == "language.jsonl":
                key = normalized(row["instruction"])
                if row["partition"] != "legacy_candidates":
                    task = row["task"]
                    if (key in old_commands or key in instructions or not row["annotation_provenance"]
                            or not valid_task(task,row["instruction"])):
                        raise ValueError("Language overlap or invalid label")
                    if groups.setdefault("language/" + row["family"], row["partition"]) != row["partition"]:
                        raise ValueError("Language family split leakage")
                    if row["review_status"] != "unreviewed" and not row.get("revisions"):
                        raise ValueError("Review lacks an audit trail")
                    statuses[row["task"]["status"]] += 1
                    for step in row["task"]["steps"]:
                        distributions["action/" + (step["command"]["action"] or "unresolved")] += 1
                instructions.add(key)
                distributions["language/" + row["partition"]] += 1
            elif path == "grounding.jsonl":
                if frame_index[row["sample"]] != (row["scene"], row["split"]):
                    raise ValueError("Grounding split mismatch")
                distributions["grounding/" + row["split"]] += 1
            elif path == "episodes.jsonl":
                if (row["seed"] in old_seeds or normalized(row["instruction"]) in old_commands
                        or row["representation"] != "joint_position_targets"
                        or row["success"] != (row["runtime_result"] == "completed" and row["independent_success"])):
                    raise ValueError("Invalid, leaked or mislabeled Panda episode")
                family = "episode/" + row["instruction"]
                if groups.setdefault(family,row["split"]) != row["split"]:
                    raise ValueError("Panda command family split leakage")
                path_base = root / row["path"]
                trace = json.loads((path_base / row["trace"]).read_text(encoding="utf-8"))
                if row["success"] and (not trace or not row["observations"]):
                    raise ValueError("Successful episode has no measured evidence")
                if any(len(s["commanded_rad"]) != 7 or len(s["measured_rad"]) != 7 for s in trace):
                    raise ValueError("Invalid Panda sample action dimensions")
                for observation in row["observations"]:
                    for key in ("rgb","depth_mm"):
                        if not (path_base/observation[key]).is_file():
                            raise ValueError("Missing episode observation")
                distributions["panda/" + row["disposition"]] += 1
            elif path == "public-episodes.jsonl":
                trace_path = root/row["trace"]
                video_path = root/row["video"]
                steps = json.loads(trace_path.read_text(encoding="utf-8"))
                if (row["representation"] != "source_planar_position_action"
                        or row["retargeting"] != "unsupported" or row["length"] != len(steps)
                        or fingerprint(trace_path) != row["trace_sha256"] or fingerprint(video_path) != row["video_sha256"]
                        or not all(len(step["action"]) == 2 for step in steps)
                        or steps[-1]["next.success"] != row["success"]):
                    raise ValueError("Public episode mismatch or incompatible action conversion")
                distributions["pusht/" + row["split"]] += 1
    public = root / "public/detection.json"
    if public.exists():
        data = json.loads(public.read_text(encoding="utf-8"))
        refs = {r["id"]: r for r in data["images"]}
        classes = {r["id"] for r in data["categories"]}
        for r in refs.values():
            path = public.parent / r["file_name"]
            if (read_image(path).shape[:2] != (r["height"],r["width"])
                    or fingerprint(path) != r["sha256"] or not r.get("attribution")):
                raise ValueError("Public image validation failed")
        if not data["annotation_license"] or data["official_split"] != "validation":
            raise ValueError("Missing public license or official split")
        for box in data["annotations"]:
            img = refs[box["image_id"]]
            x,y,w,h = box["bbox"]
            if box["category_id"] not in classes or not (x>=0 and y>=0 and w>0 and h>0 and x+w<=img["width"]+1e-6 and y+h<=img["height"]+1e-6):
                raise ValueError("Invalid public box")
        counts["public_images"] = len(refs)
        counts["public_boxes"] = len(data["annotations"])
    size = sum(path.stat().st_size for path in root.rglob("*") if path.is_file())
    if size > BUDGET:
        raise ValueError("Dataset storage exceeds 5 GB")
    return {"status":"passed", "counts":counts, "scenes":len(scenes), "semantic":categories,
            "geometry":geometry, "bbox_area_bins_px2":dimensions, "partitions":distributions,
            "language_status":statuses, "bytes":size, "historical_files_checked":len(historical["files"]),
            "historical_seed_count":len(old_seeds), "historical_command_count":len(old_commands),
            "near_duplicate_check":"environment-scoped 16x12 luminance hash and RGB mean absolute difference <= 0.75"}


def exports(root):
    categories = sorted({obj["category"] for frame in records(root/"vision.jsonl") for obj in frame["objects"]})
    mapping = {name:index for index,name in enumerate(categories,1)}
    output = root / "export"
    output.mkdir(exist_ok=True)
    dump(output / "classes.json", mapping)
    for part in ("train", "validation", "test"):
        images, annotations = [], []
        for frame in records(root/"vision.jsonl"):
            if frame["split"] != part:
                continue
            height, width = frame["shape_hw"]
            image_id = len(images)+1
            images.append({"id":image_id,"width":width,"height":height,"file_name":frame["path"]+"/rgb.png"})
            for obj in frame["objects"]:
                if obj["bbox_xyxy"]:
                    x0,y0,x1,y1 = obj["bbox_xyxy"]
                    bbox = [x0,y0,x1-x0,y1-y0]
                    annotations.append({"id":len(annotations)+1,"image_id":image_id,"category_id":mapping[obj["category"]],
                                        "bbox":bbox,"iscrowd":0,"area":obj["visible_pixels"]})
        dump(output / f"synthetic-coco-{part}.json", {"images":images,"annotations":annotations,
                                                      "categories":[{"id":i,"name":name} for name,i in mapping.items()]})
    if (root / "language.jsonl").exists():
        write_records(output/"flan-candidates.jsonl", (
            {"id":r["id"], "input":r["instruction"], "output":json.dumps(r["task"],ensure_ascii=False),
             "split":r["partition"], "review_status":r["review_status"], "supervision":r["annotation_provenance"]}
            for r in records(root/"language.jsonl") if "task" in r and r["review_status"] != "rejected"))
    cohorts = {}
    for frame in records(root/"vision.jsonl"):
        if frame["split"] != "test":
            continue
        names = {frame["depth_regime"], "familiar_assets_new_layout"}
        for obj in frame["objects"]:
            names.add(obj["geometry"])
            if .060 <= min(obj["dimensions_m"][:2]) <= .085:
                names.add("near_maximum_aperture_dimension")
        for name in names:
            cohorts.setdefault(name, []).append(frame["id"])
    dump(output/"synthetic-test-cohorts.json",cohorts)


def optical_points(depth_mm, mask, intrinsics):
    """Back-project valid observed mask pixels into the optical metric frame."""
    fx,fy,cx,cy = intrinsics
    y,x = np.nonzero(mask & (depth_mm > 0))
    z = depth_mm[y,x].astype(np.float32)*.001
    return np.column_stack(((x-cx)*z/fx,(y-cy)*z/fy,z))


class RGBD:
    """Map-style Dataset protocol usable with a PyTorch DataLoader."""
    def __init__(self, root, partition):
        self.root = Path(root)
        self.frames = [row for row in records(self.root/"vision.jsonl") if row["split"] == partition]

    def __len__(self):
        return len(self.frames)

    def __getitem__(self, index):
        folder = self.root / self.frames[index]["path"]
        rgb = cv2.cvtColor(read_image(folder/"rgb.png"), cv2.COLOR_BGR2RGB)
        depth = read_image(folder/"depth.png")
        mask = read_image(folder/"instances.png")
        return {"rgb":rgb, "depth_m":depth.astype(np.float32)*.001, "valid":depth>0,
                "instances":mask.astype(np.int32), "index":index}

    def geometry(self, index, instance):
        frame = self.frames[index]
        subject = next(obj for obj in frame["objects"] if obj["instance"] == instance)
        if subject["bbox_xyxy"] is None:
            raise ValueError("Invisible instance has no observed crop")
        folder = self.root / frame["path"]
        depth = read_image(folder/"depth.png")
        mask = read_image(folder/"instances.png")==instance
        a,b,c,d = subject["bbox_xyxy"]
        return {"depth_crop_mm":depth[b:d,a:c],"visible_mask":mask[b:d,a:c],
                "points_optical_m":optical_points(depth,mask,frame["intrinsics"]),
                "camera_to_world":frame["camera_to_world"], "physical_annotation":subject}


class GroundingCrops:
    def __init__(self, root, partition):
        self.root = Path(root)
        self.pairs = [row for row in records(self.root/"grounding.jsonl") if row["split"] == partition]

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        record = self.pairs[index]
        bgr = read_image(self.root / record["path"])
        a,b,c,d = record["bbox_xyxy"]
        crop = cv2.cvtColor(bgr[b:d,a:c],cv2.COLOR_BGR2RGB)
        return {"rgb":cv2.resize(crop,(224,224)), "text":record["text"], "match":record["match"]}


def bundle(root, output):
    """Archive synthetic training products only, with an integrity manifest."""
    selected = [p for p in root.rglob("*") if p.is_file()
                and p.relative_to(root).parts[0] in {"vision", "export", "vision.jsonl", "grounding.jsonl", "language.jsonl"}]
    total = sum(p.stat().st_size for p in root.rglob("*") if p.is_file())
    if total + sum(p.stat().st_size for p in selected) > BUDGET:
        raise OSError("Prepared data and archive would exceed the provisional storage budget")
    output.parent.mkdir(parents=True, exist_ok=True)
    manifest = {p.relative_to(root).as_posix():fingerprint(p) for p in selected}
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_STORED) as archive:
        for path in selected:
            archive.write(path, path.relative_to(root).as_posix())
        archive.writestr("SHA256.json", json.dumps(manifest))
    return output.stat().st_size


def verify_bundle(path):
    import hashlib
    with zipfile.ZipFile(path) as archive:
        manifest = json.loads(archive.read("SHA256.json"))
        if set(archive.namelist()) != {*manifest, "SHA256.json"} or len(archive.namelist()) != len(manifest)+1:
            raise ValueError("Missing or duplicate bundle members")
        for name, expected in manifest.items():
            with archive.open(name) as stream:
                if hashlib.file_digest(stream,"sha256").hexdigest() != expected:
                    raise ValueError(f"Bundle checksum mismatch: {name}")
    return len(manifest)
