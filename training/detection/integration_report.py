"""Assemble measured Phase 10B.1 evidence from independent run artifacts."""
from collections import Counter
from pathlib import Path
import csv
from importlib.metadata import PackageNotFoundError, version
import json
from statistics import mean

from examples.execution_evaluation import summarize
from examples.execution_stabilization import funnel
from training.detection.export import json_file

ROOT=Path("outputs/phase10b1")
PHASES=("benchmark","household","warehouse","office")


def read(name,default=None):
    path=ROOT/name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def aggregate(rows):
    measures=[r["initial_evaluation"] for r in rows if r.get("initial_evaluation",{}).get("scored")]
    pairs=[pair for m in measures for pair in m["matches"]]
    localized=[p for p in pairs if p["center_error_m"] is not None]
    return dict(frames_scored=len(measures),visible=sum(m["visible"] for m in measures),
                predictions=sum(m["predicted"] for m in measures),box_matches=len(pairs),
                category_correct=sum(p["category"]==p["predicted"] for p in pairs),
                localized=len(localized),mean_center_error_m=mean(p["center_error_m"] for p in localized) if localized else None,
                mean_dimension_vector_error_m=mean(p["dimension_error_m"] for p in localized
                                                   if p["dimension_error_m"] is not None) if localized else None,
                target_grounding=[sum(m["target_correct"] is True for m in measures),
                                  sum(m["target_correct"] is not None for m in measures)],
                reference_grounding=[sum(m["reference_correct"] is True for m in measures),
                                     sum(m["reference_correct"] is not None for m in measures)],
                semantic_goals_constructed=sum(m["goal_constructed"] for m in measures),
                grasp_candidate_available=sum(m["grasp_candidate_available"] for m in measures),
                trajectory_available=sum(r["trajectory_status"]=="trajectory_available" for r in rows))


def plot(report):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    graph=ROOT/"integration-figures"
    graph.mkdir(exist_ok=True)
    fig,axes=plt.subplots(2,3,figsize=(12,6))
    columns=("metrics/mAP50-95(B)","metrics/precision(B)","metrics/recall(B)",
             "train/box_loss","val/box_loss","val/cls_loss")
    for name in ("pilot","full"):
        with (ROOT/"recovered"/name/"results.csv").open() as f:
            log=list(csv.DictReader(f))
        for ax,col in zip(axes.flat,columns):
            ax.plot([int(r["epoch"]) for r in log],[float(r[col]) for r in log],label=name)
            ax.set(title=col,xlabel="Epoch")
    axes[0,0].legend()
    fig.tight_layout()
    fig.savefig(graph/"training-comparison.png")
    plt.close(fig)

    selected=report["test"].get("supervised")
    if selected:
        names=list(selected["per_class"])
        fig,ax=plt.subplots(figsize=(9,4))
        ax.bar(names,[selected["per_class"][c]["ap50_95"] for c in names])
        ax.set(ylabel="AP at IoU 0.50–0.95",ylim=(0,1.05),title="Frozen synthetic test by category")
        fig.tight_layout()
        fig.savefig(graph/"per-class.png")
        plt.close(fig)
        categories=[*names,"background"]
        confusion=selected["confusion"]
        matrix=[[confusion.get(f"{i}/{j}",0) for j in categories] for i in categories]
        fig,ax=plt.subplots(figsize=(8,7))
        ax.imshow(matrix,cmap="Blues")
        ax.set_xticks(range(len(names)+1),categories,rotation=45,ha="right")
        ax.set_yticks(range(len(names)+1),categories)
        ax.set(xlabel="Prediction",ylabel="Observed label",title="Synthetic test confusion")
        for i,row in enumerate(matrix):
            for j,n in enumerate(row):
                if n:
                    ax.text(j,i,str(n),ha="center",va="center",color="white" if n>80 else "black")
        fig.tight_layout()
        fig.savefig(graph/"test-confusion.png")
        plt.close(fig)

    comparisons=[(label,result) for label,result in report["test"].items() if result]
    comparisons += [(label,result) for label,result in report["robustness"].items() if result]
    if comparisons:
        fig,ax=plt.subplots(figsize=(9,4))
        ax.barh([label for label,_ in comparisons],[result["recall"] for _,result in comparisons])
        ax.set(xlabel="Recall at configured threshold (vocabularies differ)",xlim=(0,1))
        fig.tight_layout()
        fig.savefig(graph/"baseline-robustness.png")
        plt.close(fig)
    stages=report["downstream"]
    if stages:
        rows=stages["summary"]
        data=stages["perception"]
        labels=["Cases","Correct target","Goal constructed","Grasp candidate","Trajectory","Motion started","Completion"]
        values=[stages["coverage"][0],data["target_grounding"][0],data["semantic_goals_constructed"],
                data["grasp_candidate_available"],data["trajectory_available"],rows["grasp_coverage"][0],
                rows["completion"][0]]
        labels[-2]="Grasp attempted"
        fig,ax=plt.subplots(figsize=(9,4))
        ax.barh(labels,values)
        ax.invert_yaxis()
        ax.set(xlabel="Cases (stage measures have different eligibility)",title="Supervised execution funnel")
        fig.tight_layout()
        fig.savefig(graph/"downstream-funnel.png")
        plt.close(fig)
        fig,ax=plt.subplots(figsize=(6,4))
        ax.bar(["Stabilized classical","Supervised"],[stages["matched_classical_completion"][0],rows["completion"][0]])
        ax.set(ylabel="Verified completions",title=f"Matched cases scored: {stages['coverage'][0]}")
        fig.tight_layout()
        fig.savefig(graph/"downstream-comparison.png")
        plt.close(fig)

    import cv2
    import numpy as np
    tiles=[]
    for env in PHASES:
        demo=ROOT/"demos"/f"{env}-42"
        if not (demo/"execution.json").exists():
            continue
        record=json.loads((demo/"execution.json").read_text(encoding="utf-8"))
        if record["initial"] is None:
            continue
        image=cv2.imread(str(demo/"initial/rgb.png"))
        for item in record["initial"]["objects"]:
            reg=item["detection"]
            x,y,r,b=reg["bbox"]
            confidence=reg.get("confidence",0)
            cv2.rectangle(image,(x,y),(r-1,b-1),(40,220,120),2)
            cv2.putText(image,f"{item['category']} {confidence:.2f}",(x,max(15,y-4)),
                        cv2.FONT_HERSHEY_SIMPLEX,.44,(40,220,120),1)
        cv2.rectangle(image,(0,0),(image.shape[1],27),(32,33,36),-1)
        cv2.putText(image,f"{env} | {record['reason']}",(8,19),cv2.FONT_HERSHEY_SIMPLEX,.52,(240,240,240),1)
        tiles.append(cv2.resize(image,(480,360)))
    if len(tiles)==4:
        cv2.imwrite(str(graph/"four-environment-predictions.png"),np.vstack((np.hstack(tiles[:2]),np.hstack(tiles[2:]))))


def main():
    rows=[]
    for env in PHASES:
        result=read(f"integrated-{env}.json")
        if result:
            rows.extend(result["trials"])
    baseline=json.loads(Path("benchmarks/phase8_stabilization.json").read_text(encoding="utf-8"))
    classical={(r["environment"],r["seed"],r["command"]):r for r in baseline["trials"] if r["setting"]=="C_classical"}
    paired=[classical[(r["environment"],r["seed"],r["command"])] for r in rows]
    report={"phase":"10B.1 trained detector integration","runs":read("recovered/runs.json"),"freeze":read("frozen-selection.json"),
            "validation":{k:read(f"{k}-validation.json") for k in ("pilot","full")},
            "test":{k:read(f"integrated-test-{k}.json") for k in ("classical","world","pretrained","supervised")},
            "public":read("integrated-public.json"),
            "robustness":{k:read(f"robustness-{k}.json") for k in ("familiar-assets","novel-cube-instances")},
            "demos":read("integrated-demos.json"),"verified_warehouse_demo":read("verified-demo/warehouse.json"),
            "timeout_retries":[json.loads(path.read_text(encoding="utf-8")) for path in
                               sorted((ROOT/"timeout-retry").glob("*/result.json"))],
            "optional_duplicate_merge":read("dedup/benchmark.json"),
            "tests":read("integration-tests.json"),"downstream":None}
    report["local_dependency_versions"]={}
    for package in ("ultralytics","torch","torchvision","numpy","opencv-python","pybullet"):
        try:
            report["local_dependency_versions"][package]=version(package)
        except PackageNotFoundError:
            continue
    if rows:
        report["downstream"]=dict(coverage=[len(rows),120],summary=summarize(rows),
                                  matched_classical_completion=[sum(r["completed"] for r in paired),len(paired)],
                                  matched_classical_summary=summarize(paired),
                                  perception=aggregate(rows),counts_by_environment={
                                      env:aggregate([r for r in rows if r["environment"]==env]) for env in PHASES},
                                  failure_reasons=Counter(r["reason"] for r in rows if not r["completed"]),
                                  funnel=funnel(rows),matched_classical_funnel=funnel(paired),trials=rows)
    json_file(Path("benchmarks/phase10b1_results.json"),report)
    plot(report)


if __name__=="__main__":
    main()
