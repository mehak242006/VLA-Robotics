"""Frozen, small offline smoke evaluation for the genuine pretrained backends."""
from collections import Counter
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import cv2
import torch

from datasets.common import ROOT, dump, normalized, protected, records
from datasets.quality import read_image
from examples.execution_demo import load_backends
from perception.detector import HSVBlockDetector
from perception.shape_localizer import classify_label

LANGUAGE = (
    ("Raise the orange vial.",("lift",),"orange vial"),
    ("Grab the blue bottle.",("grasp",),"blue bottle"),
    ("Move the cream mug behind the white notebook.",("move",),"cream mug"),
    ("Set the orange book onto the tabletop.",("place",),"orange book"),
    ("Lift the brown cup, then grasp the purple package.",("lift","grasp"),"brown cup"),
    ("Pick it up and put it there.",(),None),
)


def iou(a,b):
    overlap = max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    total = (a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-overlap
    return overlap/total if total>0 else 0


def score_detections(predicted, annotated):
    remaining=set(range(len(annotated)))
    tp=0
    for detection in predicted:
        matches = [(iou(detection.bbox,annotated[i]["bbox_xyxy"]),i) for i in remaining]
        overlap,index = max(matches,default=(0,None))
        if overlap>=.5:
            remaining.remove(index)
            tp+=1
    return tp,len(predicted),len(annotated)


def main():
    torch.set_num_threads(2)
    detector,clip,language = load_backends("hybrid","hybrid","transformer","cpu")
    classical = HSVBlockDetector()
    selected, per_env = [], Counter()
    for row in records(ROOT/"vision.jsonl"):
        if row["split"]=="validation" and per_env[row["environment"]]<2:
            selected.append(row)
            per_env[row["environment"]] += 1
    values = {name:{"tp":0,"predicted":0,"truth":0,"seconds":0.,"semantic_tp":0} for name in ("classical","yolo_world")}
    clip_correct, clip_count, clip_time = 0,0,0.
    for row in selected:
        rgb = cv2.cvtColor(read_image(ROOT/row["path"]/"rgb.png"),cv2.COLOR_BGR2RGB)
        objects = [obj for obj in row["objects"] if obj["visible_pixels"]>=24]
        for name, backend in (("classical",classical),("yolo_world",detector)):
            start = perf_counter()
            predicted = backend.detect(rgb)
            bucket = values[name]
            bucket["seconds"] += perf_counter()-start
            tp,total,truth=score_detections(predicted,objects)
            bucket["tp"] += tp
            bucket["predicted"] += total
            bucket["truth"] += truth
            if name=="yolo_world":
                normalized_predictions = [classify_label(p) for p in predicted]
                for category in {o["category"] for o in objects}:
                    category_tp,_,_ = score_detections([p for p in normalized_predictions if p.object_class==category],
                                                       [o for o in objects if o["category"]==category])
                    bucket["semantic_tp"] += category_tp
        crops=[]
        for obj in objects:
            x0,y0,x1,y1 = obj["bbox_xyxy"]
            crops.append(SimpleNamespace(crop=rgb[y0:y1,x0:x1],observation_id=obj["asset"],
                                         detection=SimpleNamespace(mask=None)))
        cropped=tuple(crops)
        for obj in objects:
            if not obj["color"] or sum((o["color"],o["category"])==(obj["color"],obj["category"]) for o in objects)!=1:
                continue
            start=perf_counter()
            scores=clip.scores(f"{obj['color']} {obj['category']}",cropped)
            clip_time += perf_counter()-start
            clip_count += 1
            clip_correct += max(scores,key=scores.get)==obj["asset"]
    for value in values.values():
        precision = value["tp"]/value["predicted"] if value["predicted"] else 0.
        recall = value["tp"]/value["truth"]
        value.update(precision=precision,recall=recall,f1=2*precision*recall/(precision+recall) if precision+recall else 0.,
                     mean_ms=value["seconds"]*1000/len(selected))
    generated={normalized(r["instruction"]) for r in records(ROOT/"language.jsonl")}
    historic=set(protected()["commands"])
    language_rows=[]
    for instruction, actions, target in LANGUAGE:
        if normalized(instruction) in generated|historic:
            continue
        start=perf_counter()
        task=language.decompose(instruction).task
        elapsed = (perf_counter()-start)*1000
        actual_actions=tuple(s.command.action for s in task.steps)
        description = task.steps[0].command.target.description if task.steps and task.steps[0].command.target else None
        exact = actual_actions==actions and (description==target if target else task.status in {"ambiguous","incomplete"})
        language_rows.append({"instruction":instruction,"expected_actions":actions,"expected_first_target":target,
                              "predicted_actions":actual_actions,"predicted_first_target":description,
                              "status":task.status,"compact_exact":exact,
                              "action_sequence_correct":actual_actions==actions,"first_target_correct":description==target,"ms":elapsed})
    result={"vision_ids":[r["id"] for r in selected],"detectors_category_agnostic_iou_50":values,
            "clip_oracle_crop_top1":[clip_correct,clip_count],"clip_phrase_ms":clip_time*1000/clip_count,
            "language_compact_label_examples":language_rows,
            "language_compact_exact":[sum(r["compact_exact"] for r in language_rows),len(language_rows)],
            "language_action_sequence":[sum(r["action_sequence_correct"] for r in language_rows),len(language_rows)],
            "language_first_target":[sum(r["first_target_correct"] for r in language_rows),len(language_rows)]}
    dump(ROOT/"baseline-models.json",result)
    print(result)


if __name__ == "__main__":
    main()
