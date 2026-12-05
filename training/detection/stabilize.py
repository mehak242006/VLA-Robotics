"""Paired, evaluation-only RGB-D mask and execution stability audit."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
from statistics import mean
from time import perf_counter

import cv2
import numpy as np
import pybullet as p

from examples.environment_demo import scene_observation, observed_objects
from examples.execution_evaluation import summarize
from examples.execution_stabilization import funnel
from perception.camera import RGBDCamera
from planning.robot_mask import mask_robot
from perception.supervised_detector import SupervisedDetector
from simulation.environments import create_environment, list_environments, assets
from spatial.geometry import Tabletop
from training.detection.evaluate import iou
from training.detection.export import json_file

OUT=Path("outputs/phase10b1-stabilization")
WEIGHTS=Path("weights/detection/phase10b1-best.pt")


def paired_masks():
    import torch
    torch.set_num_threads(2)
    detector=SupervisedDetector(WEIGHTS,trusted=True)
    rows=[]
    panels=[]
    for env in list_environments():
        for seed in (24000,24001,24002):
            with create_environment(env,seed=seed) as scene:
                scene.step(180)
                shot=scene_observation(scene)
                frame=mask_robot(shot,scene.robot.get_joint_positions(),scene.robot.get_gripper_width())
                table=Tabletop.from_config(scene.config)
                predictions=detector.detect(frame.rgbd.rgb,frame_id=frame.rgbd.frame_id)
                with RGBDCamera(scene) as camera:
                    view,projection=camera.render_matrices
                    w,h,_,_,mask=p.getCameraImage(camera.config.width,camera.config.height,view,projection,
                                                renderer=p.ER_TINY_RENDERER,flags=p.ER_SEGMENTATION_MASK_OBJECT_AND_LINKINDEX,
                                                physicsClientId=scene.client_id)
                label=np.asarray(mask).reshape(h,w)
                by_fixture={}
                for name,body in (scene.block_ids|scene.asset_ids).items():
                    truth=label==body
                    y,x=np.nonzero(truth)
                    if len(x):
                        position,_=p.getBasePositionAndOrientation(body,physicsClientId=scene.client_id)
                        by_fixture[name]=(truth,(int(x.min()),int(y.min()),int(x.max()+1),int(y.max()+1)),position)
                panels_here=[shot.rgbd.rgb.copy()]
                variants=("original","foreground","duplicate","stabilized","classical")
                for variant in variants:
                    detector.depth_edges=variant in {"foreground","stabilized"}
                    detector.merge_identical_depth=variant in {"duplicate","stabilized"}
                    start=perf_counter()
                    objects=observed_objects(frame,table,env,"classical" if variant=="classical" else "supervised_yolo",
                                             detector if variant!="classical" else None,
                                             predictions=predictions if variant!="classical" else None)
                    ms=(perf_counter()-start)*1000
                    matches=[]
                    observed=set()
                    used=set()
                    overlay=shot.rgbd.rgb.copy()
                    for overlap,index,name in sorted(((iou(o.detection.bbox,t[1]),i,n) for i,o in enumerate(objects)
                                                      for n,t in by_fixture.items()),reverse=True):
                        if overlap<.5:
                            break
                        if name in used or index in observed:
                            continue
                        used.add(name)
                        observed.add(index)
                        obj=objects[index]
                        d=obj.detection
                        region=np.zeros((h,w),bool)
                        if d.mask is not None:
                            a,b,c,e=d.bbox
                            region[b:e,a:c]=d.mask
                            overlay[region]=np.rint(.55*overlay[region]+.45*np.array((40,230,120))).astype(np.uint8)
                        truth,_,center=by_fixture[name]
                        shared=int((region&truth).sum())
                        size=assets()[name].dimensions_m if name in assets() else (.05,)*3
                        matches.append(dict(fixture=name,category=assets()[name].category if name in assets() else "cube",
                                            predicted=obj.category,mask_iou=shared/int((region|truth).sum()),
                                            mask_precision=shared/int(region.sum()) if region.any() else None,
                                            mask_recall=shared/int(truth.sum()),
                                            center_error_m=math.dist(obj.world,center) if obj.world else None,
                                            dimension_error_m=math.dist(obj.dimensions,size) if obj.dimensions else None))
                    rows.append(dict(environment=env,seed=seed,variant=variant,truth=len(by_fixture),
                                     proposals=len(predictions) if variant!="classical" else None,
                                     observations=len(objects),matches=matches,processing_ms=ms))
                    if variant in {"original","foreground"}:
                        panels_here.append(overlay)
                gt=shot.rgbd.rgb.copy()
                for i,(region,_,_) in enumerate(by_fixture.values()):
                    gt[region]=np.rint(.5*gt[region]+.5*np.array((215,70+30*i,160))).astype(np.uint8)
                panels_here.append(gt)
                if seed==24001:
                    panels.append(np.hstack([cv2.resize(s,(320,240)) for s in panels_here]))
    OUT.mkdir(parents=True,exist_ok=True)
    cv2.imwrite(str(OUT/"foreground-comparison.png"),cv2.cvtColor(np.vstack(panels),cv2.COLOR_RGB2BGR))
    json_file(OUT/"mask-audit.json",rows)


def read(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def cpu_profile():
    """Time post-detection processing on the same captured inputs."""
    import torch
    from statistics import median
    from examples.environment_evaluation import resident_mib
    from perception.supervised_detector import stabilization_options
    torch.set_num_threads(2)
    detector=SupervisedDetector(WEIGHTS,trusted=True)
    inputs=[]
    for env in list_environments():
        with create_environment(env,seed=24001) as scene:
            scene.step(180)
            camera=scene_observation(scene)
            shot=mask_robot(camera,scene.robot.get_joint_positions(),scene.robot.get_gripper_width())
            predictions=detector.detect(shot.rgbd.rgb,frame_id=shot.rgbd.frame_id)
            inputs.append((shot,Tabletop.from_config(scene.config),env,predictions))
    timings={}
    for profile in ("original","stabilized","identity-verification"):
        for key,value in stabilization_options(profile).items():
            setattr(detector,key,value)
        current=[]
        before=resident_mib()
        for _ in range(4):
            for shot,table,env,predictions in inputs:
                start=perf_counter()
                observed_objects(shot,table,env,"supervised_yolo",detector,predictions=predictions)
                current.append((perf_counter()-start)*1000)
        timings[profile]=dict(samples=len(current),median_ms=median(current),p95_ms=float(np.percentile(current,95)),
                              resident_before_mib=before,resident_after_mib=resident_mib())
    json_file(OUT/"cpu-profile.json",timings)


def collision_witness(profile="original"):
    """Observe what the unchanged depth guard rejected in the seed 1260 lift."""
    from unittest.mock import patch
    import torch
    from examples.execution_evaluation import CASES, row
    from planning.validation import DepthGuard

    torch.set_num_threads(2)
    detector=SupervisedDetector(WEIGHTS,trusted=True,recover_boundary=profile=="boundary")
    samples={}
    with (create_environment("benchmark",seed=1260) as scene,
          create_environment("benchmark",seed=1260) as fixture_scene):
        fixture_scene.step(180)
        with RGBDCamera(fixture_scene) as camera:
            v,q=camera.render_matrices
            w,h,_,_,mask=p.getCameraImage(camera.config.width,camera.config.height,v,q,
                                         renderer=p.ER_TINY_RENDERER,
                                         flags=p.ER_SEGMENTATION_MASK_OBJECT_AND_LINKINDEX,
                                         physicsClientId=fixture_scene.client_id)
            calibration=camera.calibration
        labels=np.asarray(mask).reshape(h,w)
        names={body:name for name,body in (fixture_scene.block_ids|fixture_scene.asset_ids).items()}
        names[fixture_scene.robot_id]="robot"

        class AuditGuard(DepthGuard):
            def checks(self,lo,hi,excluded):
                result=super().checks(lo,hi,excluded)
                if result[0]:
                    picked=np.all((self.points>lo)&(self.points<hi),axis=1)
                    if excluded in self.claims:
                        picked &= ~self.claims[excluded]
                    for xyz in self.points[picked]:
                        u,v=map(round,calibration.project_world(xyz))
                        if 0<=u<w and 0<=v<h:
                            label=int(labels[v,u])
                            fixture=names.get(label & 0xffffff,"scene_other")
                            samples.setdefault((u,v,excluded),dict(pixel=[u,v],fixture=fixture,
                                               excluded_observation=excluded,world_m=xyz.tolist()))
                return result

        with patch("planning.validation.DepthGuard",AuditGuard):
            result=row(scene,CASES["benchmark"][0],"C_supervised",
                       ("supervised_yolo","deterministic",detector,None,None),False,diagnostics=True,
                       artifact_path=OUT/("collision-witness" if profile=="original" else "collision-boundary"))
    name="collision-witness" if profile=="original" else "collision-boundary"
    json_file(OUT/(name+".json"),dict(reason=result["reason"],samples=list(samples.values()),
              counts=Counter(p["fixture"] for p in samples.values()),
              labels_are_evaluation_only=True))


def assemble():
    previous=read(Path("benchmarks/phase10b1_results.json"))
    classical=read(Path("benchmarks/phase8_stabilization.json"))
    key=lambda r:(r["environment"],r["seed"],r["command"])
    original=previous["downstream"]["trials"]
    paired={key(r):r for r in classical["trials"] if r["setting"]=="C_classical"}
    def divergence(a,b):
        names={"state_changed","trajectory_generated","plan_invalidated","runtime_guard","task_ended","grasp_failed"}
        def milestones(row):
            return [(e["state"],e["event"],e["reason"]) for e in row.get("stages",[]) if e["event"] in names]
        from itertools import zip_longest
        return next((dict(supervised=x,classical=y) for x,y in zip_longest(milestones(a),milestones(b)) if x!=y),None)

    regressions=[dict(id=key(r),supervised_reason=r["reason"],
                      supervised_stages=r["stages"],classical_stages=paired[key(r)].get("stages",[]),
                      earliest_recorded_divergence=divergence(r,paired[key(r)]),
                      supervised_initial=r.get("initial_evaluation"))
                 for r in original if not r["completed"] and paired[key(r)]["completed"]]
    def earliest_gate(row):
        events=row["stages"]
        failed=next((e for e in events if e["event"] in {"plan_invalidated","runtime_guard","grasp_failed"}
                     or e["event"]=="trajectory_generated" and e["reason"]!="trajectory_available"),None)
        if failed:
            return dict(stage=failed["state"],reason=failed["reason"],source=failed["event"])
        states=[e["state"] for e in events if e["event"]=="state_changed"]
        return dict(stage=states[-2] if len(states)>1 else None,
                    reason=row.get("first_failure") or row["reason"],source="last recorded active stage")

    historic=[dict(id=key(r),completed=r["completed"],terminal_reason=r["reason"],
                   first_failure=r["first_failure"],earliest_recorded_gate=earliest_gate(r) if not r["completed"] else None,
                   recorded_states=list(dict.fromkeys(e["state"] for e in r["stages"])),
                   geometry=r["geometry"],initial=r.get("initial_evaluation")) for r in original]
    masks=read(OUT/"mask-audit.json") or []
    mask_summary={}
    for variant in sorted({r["variant"] for r in masks}):
        rows=[r for r in masks if r["variant"]==variant]
        matched=[m for r in rows for m in r["matches"]]
        precision=[m["mask_precision"] for m in matched if m["mask_precision"] is not None]
        centers=[m["center_error_m"] for m in matched if m["center_error_m"] is not None]
        dims=[m["dimension_error_m"] for m in matched if m["dimension_error_m"] is not None]
        mask_summary[variant]=dict(frames=len(rows),matched=len(matched),observations=sum(r["observations"] for r in rows),
                                   mask_iou=mean(m["mask_iou"] for m in matched) if matched else None,
                                   mask_recall=mean(m["mask_recall"] for m in matched) if matched else None,
                                   mask_precision=mean(precision) if precision else None,
                                   localized=len(centers),mean_center_error_m=mean(centers) if centers else None,
                                   mean_dimension_error_m=mean(dims) if dims else None,
                                   processing_ms=mean(r["processing_ms"] for r in rows))
    report=dict(baseline=previous["downstream"]["summary"],baseline_perception=previous["downstream"]["perception"],
                historical_failure_audit=historic,paired_regressions=regressions,
                baseline_physical_successes=[r for r in original if r["motor_started"] and r["independent_success"]],
                baseline_missing_centers=Counter(m["category"] for r in original for m in
                   r.get("initial_evaluation",{}).get("matches",[]) if m["center_error_m"] is None),
                mask_summary=mask_summary,mask_trials=masks,collision_regression=read(OUT/"collision.json"),
                raw_depth_collision_witness=read(OUT/"collision-witness.json"),
                support_boundary_experiment=read(OUT/"collision-boundary.json"))
    for cohort in ("historical","fresh"):
        rows=[]
        for env in list_environments():
            payload=read(OUT/f"{cohort}-{env}.json")
            if payload:
                rows.extend(payload["trials"])
        if cohort=="fresh":
            from datasets.common import protected
            if {r["seed"] for r in rows} & (set(protected()["seeds"]) | {42,24000,24001,24002}):
                raise ValueError("Fresh execution layouts overlap protected or development seeds")
        categories=Counter(f"{r['environment']}/{r['geometry']}/{r['reason']}" for r in rows if not r["completed"])
        commands=Counter(f"{r['command']}/{r['reason']}" for r in rows if not r["completed"])
        identity=[r["initial_evaluation"] for r in rows if r.get("initial_evaluation",{}).get("scored")]
        matched=[m for r in identity for m in r["matches"]]
        baseline_keys={key(r) for r in original if r["feasibility"]=="positive_execution_witness" or r["motor_started"] and r["independent_success"]}
        baseline_keys.update(k for k,v in paired.items() if v["motor_started"] and v["independent_success"])
        witnessed=[r for r in rows if key(r) in baseline_keys or r["motor_started"] and r["independent_success"]]
        report[cohort]=dict(coverage=[len(rows),120],trials=rows,summary=summarize(rows) if rows else None,
                            funnel=funnel(rows) if rows else None,failures_by_environment_geometry=categories,
                            failures_by_instruction=commands,
                            independently_witnessed_cases=len(witnessed),
                            witness_completion=[sum(r["completed"] for r in witnessed),len(witnessed)],
                            initial_observation=dict(scored_frames=len(identity),matched=len(matched),
                                recognized=sum(m["category"]==m["predicted"] for m in matched),
                                localized=sum(m["center_error_m"] is not None for m in matched),
                                correct_targets=[sum(m["target_correct"] is True for m in identity),
                                                 sum(m["target_correct"] is not None for m in identity)],
                                correct_references=[sum(m["reference_correct"] is True for m in identity),
                                                    sum(m["reference_correct"] is not None for m in identity)],
                                goals=sum(m["goal_constructed"] for m in identity),
                                grasp_candidates=sum(m["grasp_candidate_available"] for m in identity),
                                trajectories=sum(r["trajectory_status"]=="trajectory_available" for r in rows)))
    report["ablations"]={path.stem:read(path) for path in sorted(OUT.glob("**/ablation-*.json"))}
    report["relational_demo"]=read(OUT/"relational/result.json")
    report["household_demo"]=read(OUT/"verified-household/result.json")
    report["cpu_profile"]=read(OUT/"cpu-profile.json")
    report["tests"]=read(OUT/"tests.json")
    json_file(Path("benchmarks/phase10b1_stabilization.json"),report)
    figures(report)


def figures(report):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    OUT.mkdir(parents=True,exist_ok=True)
    fig,axes=plt.subplots(2,2,figsize=(12,8))
    masks=report["mask_summary"]
    if masks:
        axes[0,0].bar(list(masks),[v["mask_iou"] for v in masks.values()])
        axes[0,0].set(title="Paired mask IoU",ylim=(0,1.05))
        for variant in ("original","foreground","stabilized"):
            errors=[m["center_error_m"]*1000 for r in report["mask_trials"] if r["variant"]==variant
                    for m in r["matches"] if m["center_error_m"] is not None]
            axes[0,1].hist(errors,bins=16,alpha=.45,label=variant)
        axes[0,1].set(title="Center error (mm)")
        axes[0,1].legend()
    envs=list(list_environments())
    for offset,cohort in enumerate(("historical","fresh")):
        result=report[cohort]
        if not result["trials"]:
            continue
        values=result["summary"]["by_environment"]
        axes[1,0].bar(np.arange(4)+offset*.3,[values.get(e,[0,0])[0] for e in envs],width=.28,label=cohort)
        reasons=Counter(r["reason"] for r in result["trials"] if not r["completed"])
        if offset==0 and reasons:
            names,counts=zip(*reasons.most_common(7))
            axes[1,1].barh(names,counts)
            axes[1,1].set(title="Historical stabilized terminal causes")
    axes[1,0].set_xticks(np.arange(4)+.15,envs)
    axes[1,0].set(title="Verified completion by environment")
    if report["historical"]["trials"] or report["fresh"]["trials"]:
        axes[1,0].legend()
    fig.tight_layout()
    fig.savefig(OUT/"stabilization-summary.png")
    plt.close(fig)
    profiles=report["ablations"]
    selected=[(name.removeprefix("ablation-"),next((r for r in run["trials"] if r["environment"]=="benchmark"),None))
              for name,run in profiles.items() if run]
    pairs=[(name,row) for name,row in selected if row is not None]
    if pairs:
        fig,ax=plt.subplots(figsize=(10,4))
        ax.bar([n for n,_ in pairs],[r["wall_ms"]/1000 for _,r in pairs])
        for i,(_,row) in enumerate(pairs):
            ax.text(i, row["wall_ms"]/1000, row["reason"].replace("_"," "),rotation=24,ha="center")
        ax.set(ylabel="Wall time (s)",title="Matched Benchmark Lab seed 42 ablations")
        fig.tight_layout()
        fig.savefig(OUT/"ablations.png")
        plt.close(fig)

    if report["historical"]["trials"]:
        baseline=report["baseline"]
        latest=report["historical"]
        first=report["baseline_perception"]
        old=[first["grasp_candidate_available"],first["trajectory_available"],
             baseline["independently_succeeded_after_motion"][0],baseline["completion"][0]]
        current=latest["initial_observation"]
        new=[current["grasp_candidates"],current["trajectories"],
             latest["summary"]["independently_succeeded_after_motion"][0],latest["summary"]["completion"][0]]
        fig,ax=plt.subplots(figsize=(9,4))
        x=np.arange(4)
        ax.bar(x-.17,old,.34,label="Original supervised")
        ax.bar(x+.17,new,.34,label="Combined experiment")
        ax.set_xticks(x,["Grasp candidates","Available trajectories","Independent after motion","Verified completion"])
        ax.set(ylabel="Cases out of 120")
        ax.legend()
        fig.tight_layout()
        fig.savefig(OUT/"historical-funnel.png")
        plt.close(fig)
    panels=[]
    paths=(OUT/"original/demos/benchmark-42/final/semantic_bounds.png",
           OUT/"identity-verification/demos/benchmark-42/final/semantic_bounds.png")
    for source,title in zip(paths,("Original: ambiguous identity", "Exact merge + lift verification"),strict=True):
        if not source.exists():
            continue
        frame=cv2.imread(str(source))
        cv2.rectangle(frame,(0,0),(frame.shape[1],26),(32,32,36),-1)
        cv2.putText(frame,title,(8,19),cv2.FONT_HERSHEY_SIMPLEX,.52,(255,255,255),1)
        panels.append(frame)
    if len(panels)==2:
        cv2.imwrite(str(OUT/"duplicate-and-verification.png"),np.hstack(panels))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("mode",choices=("masks","report","collision-witness","boundary-witness","cpu"))
    args=cli.parse_args()
    {"masks":paired_masks,"report":assemble,"collision-witness":collision_witness,"cpu":cpu_profile,
     "boundary-witness":lambda:collision_witness("boundary")}[args.mode]()

