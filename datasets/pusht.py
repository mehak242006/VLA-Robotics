"""Bounded official LeRobot PushT video and transition import."""
from concurrent.futures import ThreadPoolExecutor
from itertools import accumulate
import json

import cv2

from .common import dump, fingerprint, records, write_records
from .public import fetch

API = "https://datasets-server.huggingface.co/rows?dataset=lerobot%2Fpusht&config=default&split=train&length=100&offset="
V2 = "https://huggingface.co/datasets/lerobot/pusht/resolve/v2.0/"


def prepare_pusht(root, count):
    if not 1 <= count <= 100:
        raise ValueError("Expected 1–100 episodes")
    folder = root/"pusht"
    folder.mkdir(parents=True,exist_ok=True)
    for file in ("info.json","episodes.jsonl","tasks.jsonl"):
        fetch(V2+"meta/"+file,folder/file)
    metadata = json.loads((folder/"info.json").read_text(encoding="utf-8"))
    episodes = list(records(folder/"episodes.jsonl"))[:count]
    tasks = {r["task_index"]:r["task"] for r in records(folder/"tasks.jsonl")}
    end_indices = list(accumulate(r["length"] for r in episodes))
    offsets = list(range(0,end_indices[-1],100))
    def page(offset):
        path = folder/f"page-{offset:06d}.json"
        fetch(API+str(offset),path)
        obj = json.loads(path.read_text(encoding="utf-8"))
        if obj["num_rows_total"] != metadata["total_frames"] or obj.get("partial"):
            raise ValueError("Rows do not match the versioned source index")
        return [r["row"] for r in obj["rows"] if r["row_idx"] < end_indices[-1] and not r["truncated_cells"]]
    with ThreadPoolExecutor(max_workers=8) as pool:
        transitions = [row for batch in pool.map(page,offsets) for row in batch]
    if [r["index"] for r in transitions] != list(range(end_indices[-1])):
        raise ValueError("Discontinuous source transition sequence")

    def episode(arguments):
        start,end,reference = arguments
        series = transitions[start:end]
        identity = reference["episode_index"]
        if (any(r["episode_index"] != identity or r["frame_index"] != i or len(r["action"])!=2 for i,r in enumerate(series))
                or len(series) != reference["length"] or not series[-1]["next.done"]):
            raise ValueError(f"Episode {identity} does not match official full boundaries")
        identifier = f"pusht-{identity:06d}"
        location = folder/f"{identifier}.mp4"
        video_source = V2 + metadata["video_path"].format(episode_chunk=0, video_key="observation.image", episode_index=identity)
        fetch(video_source,location)
        video = cv2.VideoCapture(str(location))
        try:
            ok, frame = video.read()
            frames = round(video.get(cv2.CAP_PROP_FRAME_COUNT))
            if not ok or frame.shape != (96,96,3) or frames != len(series):
                raise ValueError(f"Video shape or length mismatch on {identifier}: {frames}/{len(series)}")
        finally:
            video.release()
        action_path = folder/f"{identifier}-steps.json"
        dump(action_path,series)
        return {"id":identifier,"group":identifier,"split":"train","source":"lerobot/pusht","version":"v2.0 video/index + viewer rows",
                "environment":"PushT","embodiment":"simulated planar pusher","sampling_hz":metadata["fps"],
                "representation":"source_planar_position_action","retargeting":"unsupported",
                "frame":"source planar workspace","action_units":"native image-like coordinates; no metric conversion",
                "video":location.relative_to(root).as_posix(),"video_source":video_source,
                "video_sha256":fingerprint(location),"shape_hwc":[96,96,3],
                "trace":action_path.relative_to(root).as_posix(),"trace_sha256":fingerprint(action_path),
                "length":len(series),"success":series[-1]["next.success"],"terminated":series[-1]["next.done"],
                "instruction":tasks[series[0]["task_index"]],"instruction_provenance":"source task label",
                "missing_fields":["depth","metric_extrinsics","gripper","Panda joint state"],
                "license":"MIT declared by LeRobot dataset publisher","rows_source":API}
    from itertools import chain
    with ThreadPoolExecutor(max_workers=6) as pool:
        summaries = pool.map(episode,zip(chain((0,),end_indices[:-1]),end_indices,episodes))
        write_records(root/"public-episodes.jsonl",summaries)
