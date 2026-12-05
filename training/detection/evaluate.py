"""Offline detector evaluation with explicit compatible vocabularies."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from .config import COCO, PUBLIC, checkpoint_metadata, digest, settings
from .export import json_file


def iou(a,b):
    overlap=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    union=(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-overlap
    return overlap/union if union>0 else 0.


def match(predictions, truths, threshold):
    remaining={key:list(boxes) for key,boxes in truths.items()}
    correct=[]
    for sample, score, box in sorted(predictions,key=lambda pair:-pair[1]):
        options=remaining.get(sample,[])
        best,index=max(((iou(box,item),i) for i,item in enumerate(options)),default=(0,-1))
        if best>=threshold:
            target=options.pop(index)
            distance=math.hypot(*((box[i]+box[i+2]-target[i]-target[i+2])/2 for i in (0,1)))
            correct.append((score,1,best,distance))
        else:
            correct.append((score,0,0.,None))
    return correct


def average_precision(matches,n):
    if not n or not matches:
        return 0.
    tp=np.cumsum([r[1] for r in matches])
    precision=tp/np.arange(1,len(tp)+1)
    recall=tp/n
    return float(np.mean([max(precision[recall>=r],default=0.) for r in np.linspace(0,1,101)]))


def public_box(record,width,height):
    x,y,w,h=record["bbox"]
    if not (0<=x<x+w<=width+1e-6 and 0<=y<y+h<=height+1e-6):
        raise ValueError("Invalid public source bounding box")
    return (x,y,min(width,x+w),min(height,y+h))


def score(rows,names,confidence,*,positive_images_only=False):
    classes, confidence_pairs, overlaps, distances = {},[],[],[]
    for name in names:
        truth={row["id"]:[b for cat,b in row["truth"] if cat==name] for row in rows}
        detections=[(row["id"],s,b) for row in rows if not positive_images_only or truth[row["id"]]
                    for cat,s,b in row["predictions"] if cat==name]
        n=sum(map(len,truth.values()))
        if not n:
            continue
        trace=match(detections,truth,.50)
        scored=[m for m in trace if m[0]>=confidence]
        tp=sum(m[1] for m in scored)
        confidence_pairs.extend((s,c) for s,c,_,_ in trace)
        overlaps.extend(gap for _,c,gap,_ in scored if c)
        distances.extend(distance for _,c,_,distance in scored if c)
        aps=[average_precision(match(detections,truth,float(t)),n) for t in np.arange(.50,.951,.05)]
        classes[name]={"ground_truth":n,"tp":tp,"fp":len(scored)-tp,"fn":n-tp,
                       "recall":tp/n,"ap50":aps[0],"ap50_95":float(np.mean(aps))}
    tp,fp,fn=(sum(row[k] for row in classes.values()) for k in ("tp","fp","fn"))
    precision=tp/(tp+fp) if tp+fp else 0.
    recall=tp/(tp+fn) if tp+fn else 0.
    confusion=Counter()
    if not positive_images_only:
        for row in rows:
            truth=[(cat,box) for cat,box in row["truth"] if cat in classes]
            predicted=sorted((p for p in row["predictions"] if p[0] in classes and p[1]>=confidence),key=lambda p:-p[1])
            for cat,_,box in predicted:
                value,index=max(((iou(box,t[1]),i) for i,t in enumerate(truth)),default=(0,-1))
                label=truth.pop(index)[0] if value>=.5 else "background"
                confusion[f"{label}/{cat}"]+=1
            for cat,_ in truth:
                confusion[f"{cat}/background"]+=1
    bins=[]
    for index in range(10):
        selected=[(s,c) for s,c in confidence_pairs if min(9,int(s*10))==index]
        if selected:
            bins.append({"bin":index,"count":len(selected),"confidence":float(np.mean([s for s,_ in selected])),
                         "empirical_match_fraction":float(np.mean([c for _,c in selected]))})
    error=sum(b["count"]*abs(b["confidence"]-b["empirical_match_fraction"]) for b in bins)
    return {"images":len(rows),"precision":precision,"recall":recall,
            "f1":2*precision*recall/(precision+recall) if precision+recall else 0.,
            "map50":float(np.mean([r["ap50"] for r in classes.values()])) if classes else None,
            "map50_95":float(np.mean([r["ap50_95"] for r in classes.values()])) if classes else None,
            "tp":tp,"fp":fp,"fn":fn,"per_class":classes,"confusion":dict(confusion),
            "mean_matched_iou":float(np.mean(overlaps)) if overlaps else None,"calibration_bins":bins,
            "mean_centroid_error_px":float(np.mean(distances)) if distances else None,
            "ece":error/len(confidence_pairs) if confidence_pairs else None}


def samples(root, split, public, coverage):
    if public:
        data=json.loads(public.read_text(encoding="utf-8"))
        if data["official_split"]!="validation":
            raise ValueError("Expected official public validation")
        categories={r["id"]:PUBLIC.get(r["name"]) for r in data["categories"]}
        images={r["id"]:r for r in data["images"]}
        truth={r["id"]:[] for r in data["images"]}
        for record in data["annotations"]:
            name=categories[record["category_id"]]
            if name in coverage:
                r=images[record["image_id"]]
                truth[record["image_id"]].append((name,public_box(record,r["width"],r["height"])))
        return [{"id":r["source_id"],"path":public.parent/r["file_name"],"truth":truth[r["id"]],
                 "environment":"public","small":[]}
                for r in data["images"] if truth[r["id"]]]
    data=json.loads((root/"split.json").read_text(encoding="utf-8"))
    return [{"id":r["id"],"path":root/"images"/split/(r["id"]+".png"),
             "truth":[(b["category"],b["bbox"]) for b in r["boxes"] if b["category"] in coverage],
             "environment":r["environment"],
             "novel":[b["bbox"] for b in r["boxes"] if b.get("novel") and b["category"]=="cube"],
             "small":[(b["category"],b["bbox"]) for b in r["boxes"] if b["category"] in coverage
                      and (b["bbox"][2]-b["bbox"][0])*(b["bbox"][3]-b["bbox"][1])<32**2]}
            for r in data["samples"] if r["split"]==split]


def main():
    cfg=settings()
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path("."))
    p.add_argument("--weights",type=Path)
    p.add_argument("--backend",choices=("pretrained","supervised","classical","world"),default="supervised")
    p.add_argument("--trust-checkpoint",action="store_true")
    p.add_argument("--split",choices=("val","test"),default="val")
    p.add_argument("--confirm-test",action="store_true")
    p.add_argument("--public",type=Path)
    p.add_argument("--device",default="cpu")
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--limit",type=int)
    p.add_argument("--confidence",type=float,default=.25)
    p.add_argument("--classes",nargs="+",choices=cfg["names"])
    args=p.parse_args()
    if args.split=="test" and not args.confirm_test:
        p.error("Select the model on validation before explicitly requesting the test split")
    if not 0<args.confidence<1:
        p.error("Invalid scoring confidence")
    coverage=cfg["names"]
    model=None
    started=perf_counter()
    if args.backend in {"pretrained","supervised"}:
        if args.weights is None or not args.weights.is_file():
            p.error("Provide a local checkpoint")
        if args.backend=="pretrained":
            if digest(args.weights)!=cfg["checkpoint_sha256"]:
                p.error("Expected verified official YOLO11n initialization")
            mapping=COCO
            coverage=list(mapping.values())
        else:
            if not args.trust_checkpoint:
                p.error("Explicit checkpoint trust required")
            checkpoint_metadata(args.weights)
            mapping={name:name for name in coverage}
        import torch
        torch.set_num_threads(2)
        from ultralytics import YOLO
        model=YOLO(str(args.weights),task="detect")
        if args.backend=="supervised" and [model.names[i] for i in range(len(model.names))]!=coverage:
            p.error("Checkpoint model class indices differ from the sidecar")
        def detect(image):
            answer,=model.predict(image,conf=.001,imgsz=cfg["imgsz"],device=args.device,verbose=False)
            return [(mapping[model.names[int(c)]],float(s),b.tolist()) for b,s,c in
                    zip(answer.boxes.xyxy.cpu(),answer.boxes.conf.cpu(),answer.boxes.cls.cpu())
                    if model.names[int(c)] in mapping]
    elif args.backend=="classical":
        from perception.detector import HSVBlockDetector
        detector=HSVBlockDetector()
        def detect(image):
            return [("foreground",1.,item.bbox) for item in detector.detect(cv2.cvtColor(image,cv2.COLOR_BGR2RGB))]
    else:
        from examples.environment_demo import neural_config, NeuralDetector
        from perception.shape_localizer import classify_label
        detector=NeuralDetector(neural_config(args.device))
        def detect(image):
            return [(item.object_class,item.confidence,item.bbox) for item in
                    (classify_label(b) for b in detector.detect(cv2.cvtColor(image,cv2.COLOR_BGR2RGB)))]
    initialization_ms=(perf_counter()-started)*1000
    if args.public:
        coverage=[name for name in coverage if name in PUBLIC.values()]
    if args.classes:
        coverage=[name for name in coverage if name in args.classes]
    rows=samples(args.root,args.split,args.public,coverage)
    if args.limit:
        groups={}
        for r in rows:
            groups.setdefault(r["environment"],[]).append(r)
        rows=[group[i] for i in range(max(map(len,groups.values()),default=0))
              for group in groups.values() if i<len(group)][:args.limit]
    if not rows:
        p.error("No compatible evaluation cases")
    for r in rows:
        image=cv2.imread(str(r["path"]))
        if image is None:
            raise OSError(r["path"])
        start=perf_counter()
        r["predictions"]=detect(image)
        r["ms"]=(perf_counter()-start)*1000
    if args.backend=="classical":
        coverage=["foreground"]
        for r in rows:
            r["truth"]=[("foreground",b) for _,b in r["truth"]]
            r["small"]=[("foreground",b) for _,b in r["small"]]
    cohorts={key:score([r for r in rows if r["environment"]==key],coverage,args.confidence,
                       positive_images_only=bool(args.public)) for key in sorted({r["environment"] for r in rows})}
    if not args.public:
        small=[r | {"truth":r["small"],"predictions":[q for q in r["predictions"]
               if (q[2][2]-q[2][0])*(q[2][3]-q[2][1])<32**2]} for r in rows]
        cohorts["small_native_pixels"]=score(small,coverage,args.confidence)
        novel_total = novel_matched = 0
        for row in rows:
            if not row["novel"]:
                continue
            novel_total += len(row["novel"])
            candidates=[(s,box) for category,s,box in row["predictions"] if category=="cube" and s>=args.confidence]
            pending=list(row["truth"])
            for _,box in sorted(candidates,key=lambda item:-item[0]):
                value,index=max(((iou(box,target),i) for i,(category,target) in enumerate(pending)
                                 if category=="cube"), default=(0,-1))
                if value>=.5:
                    _,target=pending.pop(index)
                    novel_matched += target in row["novel"]
        if novel_total:
            cohorts["novel_cube_instances_recall"]={"matched":novel_matched,"annotated":novel_total}
    try:
        import psutil
        memory=psutil.Process().memory_info()
        peak=getattr(memory,"peak_wset",None)
        rss=memory.rss
    except ImportError:
        peak=rss=None
        if __import__("os").name=="nt":
            import ctypes
            from ctypes import wintypes
            class Counters(ctypes.Structure):
                _fields_=[("size",wintypes.DWORD),("faults",wintypes.DWORD),
                          *((name,ctypes.c_size_t) for name in ("peak","rss","qp","q","np","n","page","peakpage"))]
            counters=Counters()
            counters.size=ctypes.sizeof(counters)
            process=ctypes.windll.kernel32.GetCurrentProcess
            process.restype=wintypes.HANDLE
            function=ctypes.windll.psapi.GetProcessMemoryInfo
            function.argtypes=(wintypes.HANDLE,ctypes.POINTER(Counters),wintypes.DWORD)
            if function(process(),ctypes.byref(counters),counters.size):
                peak,rss=counters.peak,counters.rss
    result=score(rows,coverage,args.confidence,positive_images_only=bool(args.public))
    result.update(backend=args.backend,class_coverage=coverage,split="public-validation" if args.public else args.split,
                  public_positive_class_cohort_only=bool(args.public),cohorts=cohorts,
                  sample_ids=[r["id"] for r in rows],summary_latency_ms={"mean":float(np.mean([r["ms"] for r in rows])),
                  "p95":float(np.percentile([r["ms"] for r in rows],95))},rss_bytes=rss,peak_rss_bytes=peak,
                  initialization_ms=initialization_ms, confidence_threshold=args.confidence)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    json_file(args.output,result)
    print({k:result[k] for k in ("images","precision","recall","map50","map50_95")})


if __name__=="__main__":
    main()
