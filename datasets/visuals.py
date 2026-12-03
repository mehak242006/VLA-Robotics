"""Generate lightweight data inspection images directly from dataset artifacts."""
from collections import defaultdict
import json

import cv2
import numpy as np

from .common import records
from .quality import read_image
from .vision import image


def visualize(root, output):
    output.mkdir(parents=True, exist_ok=True)
    grids = {}
    for row in records(root/"vision.jsonl"):
        if row["environment"] in grids:
            continue
        folder = root/row["path"]
        rgb = read_image(folder/"rgb.png")
        mask = read_image(folder/"instances.png")
        overlay = rgb.copy()
        for obj in row["objects"]:
            if obj["bbox_xyxy"] is None:
                continue
            a,b,c,d = obj["bbox_xyxy"]
            rgb[mask==obj["instance"]] = (85,210,150)
            cv2.rectangle(overlay,(a,b),(c-1,d-1),(85,210,150),1)
            cv2.putText(overlay,obj["category"],(a,max(b-3,12)),cv2.FONT_HERSHEY_SIMPLEX,.36,(240,240,240),1)
        combined = cv2.addWeighted(overlay,.75,rgb,.25,0)
        cv2.putText(combined,row["environment"],(8,18),cv2.FONT_HERSHEY_SIMPLEX,.52,(250,250,250),1)
        grids[row["environment"]] = combined
        if not (output/"rgb-depth-cloud.png").is_file():
            depth = read_image(folder/"depth.png").astype(np.float32)*.001
            valid = depth>0
            y,x = np.nonzero(valid)
            z = depth[y,x]
            fx,fy,cx,cy = row["intrinsics"]
            optical = np.column_stack(((x-cx)*z/fx,(y-cy)*z/fy,z))
            tf = np.array(row["camera_to_world"])
            world = optical@tf[:3,:3].T+tf[:3,3]
            cloud = np.zeros_like(rgb)
            limit = (world[:,2]>.58)&(world[:,2]<.8)
            pts = world[limit]
            if len(pts):
                px = np.clip(((pts[:,0]+.5)*210).astype(int),0,319)
                py = np.clip(((pts[:,1]+.6)*175).astype(int),0,239)
                cloud[py,px] = overlay[y[limit],x[limit]]
            visual_depth = cv2.applyColorMap(np.clip(depth*105,0,255).astype(np.uint8),cv2.COLORMAP_VIRIDIS)
            visual_depth[~valid] = 0
            image(output/"rgb-depth-cloud.png",np.hstack((overlay,visual_depth,cloud)))
    image(output/"synthetic-grid.png", np.vstack([np.hstack(list(grids.values())[i:i+2]) for i in range(0,len(grids),2)]))
    episode_file = root/"episodes.jsonl"
    if episode_file.exists():
        episode = next((item for item in records(episode_file) if item["success"]),None)
        if episode:
            path = root/episode["path"]
            shots = episode["observations"]
            image(output/"episode-grid.png",np.hstack([cv2.resize(read_image(path/shots[i]["rgb"]),(320,240))
                                                     for i in (0,len(shots)//2,len(shots)-1)]))
    public_episodes = root/"public-episodes.jsonl"
    if public_episodes.exists():
        record = next(records(public_episodes))
        video = cv2.VideoCapture(str(root/record["video"]))
        frames = []
        try:
            for i in (0,record["length"]//2,record["length"]-1):
                video.set(cv2.CAP_PROP_POS_FRAMES,i)
                ok, frame = video.read()
                if not ok:
                    raise ValueError(f"Unable to decode public episode frame {i}")
                frames.append(cv2.resize(frame,(240,240),interpolation=cv2.INTER_NEAREST))
        finally:
            video.release()
        image(output/"pusht-grid.png",np.hstack(frames))
    public = root/"public/detection.json"
    if public.exists():
        data = json.loads(public.read_text(encoding="utf-8"))
        labels = {r["id"]:r["name"] for r in data["categories"]}
        boxes = defaultdict(list)
        for box in data["annotations"]:
            boxes[box["image_id"]].append(box)
        tiles = []
        for row in data["images"][:6]:
            canvas = read_image(public.parent/row["file_name"])
            for box in boxes[row["id"]]:
                x,y,w,h = map(round,box["bbox"])
                cv2.rectangle(canvas,(x,y),(x+w,y+h),(80,230,70),2)
                cv2.putText(canvas,labels[box["category_id"]],(x,max(15,y)),cv2.FONT_HERSHEY_SIMPLEX,.65,(80,230,70),2)
            tiles.append(cv2.resize(canvas,(240,180)))
        if tiles:
            image(output/"public-grid.png",np.hstack(tiles))
