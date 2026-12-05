"""Phase 8 closed-loop benchmark and independent verifier."""
from collections import Counter
from dataclasses import replace
import json
import math
from pathlib import Path
from statistics import mean,median
from time import perf_counter_ns

import numpy as np
import pybullet as p

from execution.interventions import INJECTIONS,Injection
from execution.task_executor import TaskExecutor
from examples.action_planning_evaluation import Case,FAMILIES,authored
from examples.environment_demo import observed_objects,scene_observation
from examples.environment_evaluation import candidate_error,match,resident_mib
from examples.execution_demo import load_backends
from examples.neural_evaluation import references
from examples.neural_scenes import SceneObject as Fixture
from perception import CameraConfig,RGBDCamera
from simulation.environments import assets,create_environment,list_environments
from spatial.geometry import Tabletop

SEEDS=tuple(range(1260,1265))
GOOD={"completed","already_satisfied"}
CASES={
 "benchmark":(
  Case("Raise the blue cube","lift",("blue",),"blue cube"),
  Case("Take the green cube","pick",("green",),"green cube"),
  Case("Position the yellow block between the red and green blocks","place",("yellow",),"yellow block","between",("red","green"),"red block;green block"),
  Case("Move the red cube in front of the blue cube without disturbing the yellow cube","move",("red",),"red cube","in front of",("blue",),"blue cube",("yellow",),"yellow cube"),
  Case("Pick up the cube","pick",("blue",),"cube",kind="ambiguous"),
  Case("Set the red cube on top of the blue cube","place",("red",),"red cube","on top of",("blue",),"blue cube",kind="unsupported")),
 "warehouse":(
  Case("Put the red object into the sorting region","place",("container_red",),"red object","region"),
  Case("Raise the blue object","lift",("package_blue",),"blue object"),
  Case("Take the green object","pick",("bottle_green",),"green object"),
  Case("Move the red object behind the blue object without moving the green object","move",("container_red",),"red object","behind",("package_blue",),"blue object",("bottle_green",),"green object"),
  Case("Grasp the larger package","grasp",("package_cardboard",),"larger package"),
  Case("Lift all packages","lift",("package_blue","package_cardboard"),"all packages",kind="group")),
 "household":(
  Case("Raise the blue bottle","lift",("bottle_blue",),"blue bottle"),
  Case("Take the apple","pick",("apple_red",),"apple",kind="incompatible"),
  Case("Grip the cup","grasp",("mug_red",),"cup",kind="unsupported"),
  Case("Move the yellow bottle left of the red mug","move",("bottle_yellow",),"yellow bottle","left of",("mug_red",),"red mug"),
  Case("Grasp the bottle","grasp",("bottle_blue",),"bottle",kind="ambiguous"),
  Case("Pick up the yellow object","pick",("bottle_yellow",),"yellow object")),
 "office":(
  Case("Raise the green notebook","lift",("notebook_green",),"green notebook",kind="incompatible"),
  Case("Take the mug","pick",("mug_ycb",),"mug",kind="unsupported"),
  Case("Grip the yellow object","grasp",("container_yellow",),"yellow object"),
  Case("Place the yellow object behind the blue object","place",("container_yellow",),"yellow object","behind",("notebook_blue",),"blue object"),
  Case("Lift the notebook","lift",("notebook_blue",),"notebook",kind="ambiguous"),
  Case("Set the blue notebook on top of the green notebook","place",("notebook_blue",),"blue notebook","on top of",("notebook_green",),"green notebook",kind="unsupported")),
}


def system_truth(scene):
    """Evaluation only: measured fixture pose, size and motion are never runtime inputs."""
    ids=scene.block_ids|scene.asset_ids
    result={}
    for key,body in ids.items():
        pos,q=p.getBasePositionAndOrientation(body,physicsClientId=scene.client_id)
        velocity,angular=p.getBaseVelocity(body,physicsClientId=scene.client_id)
        result[key]=dict(position=pos,orientation=q,velocity=velocity,angular_velocity=angular,
                         bounds=p.getAABB(body,physicsClientId=scene.client_id))
    return result


def independent(scene,case,before,after,table,selected):
    if case.kind in {"unsupported","ambiguous","group","incompatible"} or len(case.targets)!=1:
        return False,None,False,False
    key=case.targets[0]
    body=(scene.block_ids|scene.asset_ids)[key]
    fingers={j.index for j in scene.robot.finger_joints}
    held={c[3] for c in p.getContactPoints(scene.robot_id,body,physicsClientId=scene.client_id)
          if c[3] in fingers and c[9]>.13}==fingers
    protected=max((math.dist(before[name]["position"],after[name]["position"]) for name in case.protection),default=0.)
    if case.action in {"pick","lift","grasp"}:
        raised=after[key]["position"][2]-before[key]["position"][2]>.065
        return bool(held and (raised or case.action=="grasp") and protected<=.010),None,held,False
    if not case.relation or case.relation in {"on top of","above","below"}:
        return False,None,held,False
    location=after[key]["position"]
    error=candidate_error(location,case,after,table)
    release=not held and math.hypot(*after[key]["velocity"])<.025
    commanded=math.dist(location,selected.position_m) if selected else None
    return error is None and release and protected<=.010,commanded,held,release


def controlled_observer(scene):
    """Supply explicitly labeled controlled geometry to setting A only."""
    ids=scene.block_ids|scene.asset_ids
    labels={key:assets()[key].category if key in assets() else "cube" for key in ids}
    fixtures=tuple(Fixture(body,labels[key],key) for key,body in ids.items())
    def capture(shot):
        cfg=CameraConfig(**scene.config["rgbd_camera"])
        if shot.camera_kind=="oblique":
            cfg=replace(cfg,position=(.52,-.41,1.67),width=480,height=360)
        with RGBDCamera(scene,cfg) as camera:
            visible=np.ones(shot.obs.rgbd.depth_m.shape,bool)
            boxes,_=references(scene,camera,fixtures,visible)
        association=match([item.detection for item in shot.objects],boxes)
        colors=dict(blue="blue",green="green",red="red",yellow="yellow",
                    apple_red="red",mug_red="red",mug_ycb="white",
                    package_blue="blue",package_cardboard="brown",container_red="red",container_yellow="yellow",
                    bottle_blue="blue",bottle_yellow="yellow",bottle_green="green",
                    notebook_blue="blue",notebook_green="green")
        result=[]
        for index,obj in enumerate(shot.objects):
            if index not in association:
                result.append(obj)
                continue
            name=association[index][0]
            world=p.getBasePositionAndOrientation(ids[name],physicsClientId=scene.client_id)[0]
            dims=assets()[name].dimensions_m if name in assets() else (.05,)*3
            result.append(replace(obj,color=colors[name],category=labels[name],world=world,
                                  base=shot.obs.base.from_world(world),geometry=FAMILIES[labels[name]],
                                  dimensions=dims,uncertainty_m=.001,source="explicit_controlled_annotation"))
        return result
    return capture


def row(scene,case,setting,models,recovery,inject=None,*,diagnostics=False,artifact_path=None):
    perception,grounding,detector,clip,language=models
    scene.step(180)
    table=Tabletop.from_config(scene.config)
    before=system_truth(scene)
    reference_boxes = fixture_boxes(scene) if diagnostics and perception=="supervised_yolo" else None
    intervention=Injection(inject,scene,case.targets[0],case.protection[0] if case.protection else "red") if inject else None
    executor=TaskExecutor(scene,language=language,perception=perception,grounding=grounding,
                          detector=detector,clip=clip,recovery=recovery,intervention=intervention)
    descriptive=setting.startswith(("A","B"))
    result=executor.run(case.text,authored_task=authored(case) if descriptive else None,
                        controlled_observer=controlled_observer(scene) if setting.startswith("A") else None)
    after=system_truth(scene)
    pose=result.motion.candidate.desired_object_pose if result.motion and result.motion.candidate else None
    truth,error,held,released=independent(scene,case,before,after,table,pose)
    reported=result.status in GOOD
    selected_grasp=any(e.name=="motion_segment_started" and e.reason=="close_gripper" for e in result.events)
    grasp_ok=any(e.name=="grasp_verified" for e in result.events)
    disclosure=any(e.name=="recovery_plan_validated" for e in result.events)
    first_fail=result.monitoring.get("first_failure")
    reasons=sorted({r for r in (result.reason,*(e.reason for e in result.events
                                                if e.severity in {"error","warning"})) if r})
    expected=INJECTIONS[inject][1] if inject else None
    compatible=expected in reasons if expected else None
    if expected=="grasp_lost":
        compatible=any(x in reasons for x in ("grasp_lost","aperture_slip","tactile_slip","visual_payload_slip"))
    if expected=="empty_grasp":
        compatible=any(x in reasons for x in ("empty_grasp","unintended_contact","tracking_error"))
    category=assets()[case.targets[0]].category if case.targets[0] in assets() else "cube"
    record=dict(setting=setting,environment=scene.spec.identifier,seed=scene.seed,command=case.text,
                geometry=FAMILIES[category],kind=case.kind,cohort=assets()[case.targets[0]].cohort if case.targets[0] in assets() else "benchmark",
                status=result.status,reason=result.reason,failures=[] if reported and truth else reasons,
                feasibility="unknown",runtime_success=reported,independent_success=truth,
                first_success=truth and reported and result.attempts==1,completed=truth and reported and result.status=="completed",
                false_success=reported and not truth,false_failure=truth and not reported,
                grasp_attempted=selected_grasp,grasp_verified=grasp_ok,held=held,
                retained=grasp_ok and bool(result.monitoring.get("held_samples")) and "grasp_lost" not in reasons
                         and not any("slip" in x for x in reasons),
                release_observed=any(e.name=="release_verified" and e.data.get("value")=="true" for e in result.events),
                independent_release=released,placement_error_m=error,
                max_joint_error_rad=result.monitoring.get("max_joint_error_rad"),
                max_tcp_error_m=result.monitoring.get("max_tcp_error_m"),
                protected_displacement_m=max((math.dist(before[name]["position"],after[name]["position"]) for name in case.protection),default=None),
                unintended_contact_count=result.monitoring.get("unintended_contacts",0),
                recovery_attempts=len(result.recovery),replan_validated=disclosure,
                recovery_success=truth and reported and bool(result.recovery),sim_s=result.elapsed_sim_s,wall_ms=result.elapsed_wall_ms,
                intervention=inject,injected=bool(intervention and intervention.applied),detected=compatible,
                motor_started=result.motors_started,first_failure=first_fail,
                invalidations=sum(e.name=="plan_invalidated" for e in result.events),
                invalidated_motion=sum(e.name=="execution_started" and any(
                    earlier.name=="plan_invalidated" and earlier.plan_id==e.plan_id
                    for earlier in result.events[:i]) for i,e in enumerate(result.events)),
                unknown_depth_rejections=sum(e.name=="unknown_depth_rejected" for e in result.events),
                timing=result.durations_ms|{"recovery":sum(v.elapsed_ms for v in result.recovery),
                                          "monitoring":result.monitoring.get("monitor_ms",0.)})
    if diagnostics:
        from dataclasses import asdict
        record.update(
            stages=[dict(state=e.state,event=e.name,reason=e.reason,
                         **({"details": e.data} if e.name in {"preflight_association", "payload_hold_assessed"} else {}))
                    for e in result.events],
            conditions=[asdict(condition) for condition in result.verification],
            final_verification_views=result.monitoring.get("final_verification_views", []),
            final_observation=result.final,
            planned_candidate=result.motion.candidate.candidate_id if result.motion and result.motion.candidate else None,
            trajectory_status=result.motion.status if result.motion else None,
            evaluation_only={name:after[name] for name in (*case.targets,*case.refs,*case.protection)},
        )
        if reference_boxes is not None:
            record["initial_evaluation"] = observed_fixture_metrics(case, result, executor, before, reference_boxes)
    if artifact_path is not None:
        from execution.artifacts import export
        export(artifact_path, result, executor.snapshots)
    return record


def fixture_boxes(scene):
    """Independent visible box labels for the original configured camera."""
    with RGBDCamera(scene) as camera:
        view, projection = camera.render_matrices
        w,h,_,_,mask = p.getCameraImage(camera.config.width,camera.config.height,view,projection,
                                      renderer=p.ER_TINY_RENDERER,flags=p.ER_SEGMENTATION_MASK_OBJECT_AND_LINKINDEX,
                                      physicsClientId=scene.client_id)
    labels=np.asarray(mask).reshape(h,w)
    boxes={}
    for name,body in (scene.block_ids|scene.asset_ids).items():
        y,x=np.nonzero(labels==body)
        if len(x):
            boxes[name]=(int(x.min()),int(y.min()),int(x.max()+1),int(y.max()+1))
    return boxes


def observed_fixture_metrics(case, result, executor, before, boxes):
    """Compare observed detections and bindings to evaluation-only fixture identities."""
    from training.detection.evaluate import iou

    objects = executor.snapshots[0].objects if executor.snapshots else ()
    predictions = sorted((iou(item.detection.bbox,box),i,name)
                         for i,item in enumerate(objects) for name,box in boxes.items())
    matched, used = {}, set()
    measurements=[]
    for overlap,index,name in reversed(predictions):
        if overlap<.50:
            break
        if index in used or name in matched.values():
            continue
        used.add(index)
        obj=objects[index]
        matched[obj.observation_id]=name
        size=assets()[name].dimensions_m if name in assets() else (.05,.05,.05)
        category=assets()[name].category if name in assets() else "cube"
        measurements.append(dict(id=name,category=category,predicted=obj.category, iou=overlap,
                                 center_error_m=math.dist(obj.world,before[name]["position"]) if obj.world else None,
                                 dimension_error_m=math.dist(obj.dimensions,size) if obj.dimensions else None))
    # A withheld ambiguous target has no uniquely correct fixture binding.
    step=result.grounding.steps[0] if result.grounding and result.grounding.steps else None
    targets = tuple(matched.get(key) for m in step.targets for key in m.ids) if step else ()
    refs = tuple(matched.get(key) for m in step.references for key in m.ids) if step else ()
    return dict(scored=bool(executor.snapshots),visible=len(boxes),predicted=len(objects),matches=measurements,
                target_correct=None if case.kind in {"ambiguous","group"} else set(targets)==set(case.targets),
                reference_correct=set(refs)==set(case.refs) if case.refs else None,
                goal_constructed=result.goal is not None,
                grasp_candidate_available=any(e.state=="planning_motion" for e in result.events))


def summarize(rows):
    def count(key,items=rows):
        return sum(bool(r[key]) for r in items)
    def rates(key,items=rows):
        return [count(key,items),len(items)]
    def distribution(vals):
        vals=[x for x in vals if x is not None]
        return dict(mean=mean(vals),median=median(vals),p95=float(np.percentile(vals,95))) if vals else None
    checked=[r for r in rows if r["grasp_attempted"]]
    grasped=[r for r in rows if r["grasp_verified"]]
    placement_grasps=[r for r in grasped if r["placement_error_m"] is not None]
    recovered=[r for r in rows if r["recovery_attempts"]]
    failed=[r for r in rows if not r["independent_success"] or not r["runtime_success"]]
    witnessed=[r for r in rows if r["feasibility"]=="positive_execution_witness"]
    injected=[r for r in rows if r["injected"]]
    intended=[r for r in rows if r["kind"]=="plan"]
    return dict(first_attempt=rates("first_success"),runtime=rates("runtime_success"),independent=rates("independent_success"),
                completion=rates("completed"),false_success=rates("false_success"),false_failure=rates("false_failure"),
                independently_satisfied_without_motion=[sum(r["independent_success"] and not r["motor_started"] for r in rows),len(rows)],
                independently_succeeded_after_motion=[sum(r["independent_success"] and r["motor_started"] for r in rows),len(rows)],
                independently_succeeded_on_witnessed=rates("independent_success",witnessed),
                supported_and_witnessed=rates("completed",witnessed),supported_screened=rates("completed",intended),
                attempted_grasp=rates("grasp_verified",checked),grasp_coverage=rates("grasp_attempted"),
                retention=rates("retained",grasped),release_after_placement_grasp=rates("release_observed",placement_grasps),
                recovery=rates("recovery_success",recovered),replans=rates("replan_validated",recovered),
                mean_recovery_attempts=mean(r["recovery_attempts"] for r in rows),
                retry_budget_exhausted=sum(r["status"]=="retry_budget_exhausted" for r in rows),
                injected_detection=[count("detected",injected),len(injected)],
                invalidations=sum(r["invalidations"] for r in rows),unknown_depth_rejections=sum(r["unknown_depth_rejections"] for r in rows),
                invalidated_motion=sum(r.get("invalidated_motion",0) for r in rows),
                contact_events=sum(r["unintended_contact_count"] for r in rows),
                safely_stopped=[sum(r["status"]=="safely_stopped" for r in rows),len(rows)],
                error_coverage=[sum(bool(r["failures"]) for r in failed),len(failed)],
                failures=dict(Counter(s for r in failed for s in r["failures"])),
                by_environment={env:rates("completed",[r for r in rows if r["environment"]==env])
                                for env in sorted({r["environment"] for r in rows})},
                by_geometry={kind:rates("completed",[r for r in rows if r["geometry"]==kind])
                             for kind in sorted({r["geometry"] for r in rows})},
                by_cohort={kind:rates("completed",[r for r in rows if r["cohort"]==kind])
                             for kind in sorted({r["cohort"] for r in rows})},
                distributions={key:distribution([r[key] for r in rows]) for key in (
                    "sim_s","wall_ms","placement_error_m","max_joint_error_rad","max_tcp_error_m","protected_displacement_m")},
                stage_ms={key:distribution([r["timing"].get(key) for r in rows]) for key in (
                    "perception","language","grounding","planning","recovery","monitoring")})


def injected_cases():
    primary=Case("Move the blue block to the right of the green cube","move",("blue",),"blue block","right of",("green",),"green cube")
    protected=replace(primary,text=primary.text+" without disturbing the red block",protection=("red",),protection_text="red block")
    package=Case("Place the blue object in the sorting region","place",("package_blue",),"blue object","region")
    ambiguous=Case("Pick up the cube","pick",("blue",),"cube",kind="ambiguous")
    pickup=Case("Pick up the red cube","pick",("red",),"red cube")
    return [(name,"warehouse" if name=="persistent_unknown" else "benchmark",
             package if name=="persistent_unknown" else ambiguous if name=="ambiguity" else
             pickup if name in {"stale_observation","temporary_dropout"} else
             protected if name=="protected_disturbance" else primary) for name in INJECTIONS]


def faults(output=Path("outputs/execution/faults.json")):
    rows=[]
    for kind,env,case in injected_cases():
        for enabled in (False,True):
            with create_environment(env,seed=42) as scene:
                r=row(scene,case,"recovery_enabled" if enabled else "no_recovery",
                      ("classical","deterministic",None,None,None),enabled,kind)
            rows.append(r)
            print(kind,enabled,r["status"],r["reason"],flush=True)
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(rows,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    return rows


def benchmark(*,with_neural=False,device="cpu",environments=None,seeds=SEEDS,
              output=Path("benchmarks/phase8.json"),neural_layouts=2):
    envs=tuple(environments or list_environments())
    start=perf_counter_ns()
    memory=resident_mib()
    if with_neural:
        import torch
        torch.set_num_threads(min(2,torch.get_num_threads()))
        neural,clip,transformer=load_backends("hybrid","hybrid","transformer",device)
    else:
        neural=clip=transformer=None
    rows=[]
    for env in envs:
        for index,seed in enumerate(seeds):
            for setting in ("A_controlled","B_classical","C_classical"):
                for case in CASES[env]:
                    with create_environment(env,seed=seed) as scene:
                        rows.append(row(scene,case,setting,("classical","deterministic",None,None,None),False))
            if with_neural and index<neural_layouts:
                for case in CASES[env]:
                    for setting,models in (("C_depth_clip",("depth-clip","hybrid",None,clip,None)),
                                           ("C_yolo",("hybrid","deterministic",neural,None,None))):
                        with create_environment(env,seed=seed) as scene:
                            rows.append(row(scene,case,setting,models,False))
                if index==0:
                    for case in CASES[env][:2]:
                        with create_environment(env,seed=seed) as scene:
                            rows.append(row(scene,case,"C_transformer",("classical","deterministic",None,None,transformer),False))
            print(env,seed,flush=True)
    write_report(output,rows,[],{"device":device,"rss_initial_mib":memory,"rss_final_mib":resident_mib(),
                                "wall_ms":(perf_counter_ns()-start)/1e6},envs,seeds)


def write_report(output,rows,fault_rows,resources,environments,seeds,investigations=None):
    positive={(r["environment"],r["seed"],r["command"]) for r in rows if r["independent_success"]
              and r["grasp_verified"] and (r["held"] or r["release_observed"])}
    def clean(r):
        chain=tuple(x for x in r["failures"] if x)
        mismatch=("runtime_false_success",) if r["false_success"] else ("runtime_false_failure",) if r["false_failure"] else ()
        return {**r,"failures":tuple(dict.fromkeys((*chain,*mismatch)))}
    rows=[{**clean(r),"feasibility":"positive_execution_witness"
           if (r["environment"],r["seed"],r["command"]) in positive else "unknown"} for r in rows]
    fault_rows=[clean(r) for r in fault_rows]
    summary={key:summarize([r for r in rows if r["setting"]==key]) for key in sorted({r["setting"] for r in rows})}
    failures={key:summarize([r for r in fault_rows if r["setting"]==key]) for key in sorted({r["setting"] for r in fault_rows})}
    out=dict(protocol=dict(environments=environments,seeds=seeds,layouts=len(environments)*len(seeds),
                           principal_cases=len(environments)*len(seeds)*6,
                           feasible="Positive physical witness in any paired principal/diagnostic pipeline on the same case, not an infeasibility certificate",
                           completion="Original goals verified independently and by runtime after physical execution"),
             resources=resources,summary=summary,trials=rows,recovery_comparison=failures,fault_trials=fault_rows,
             investigations=investigations or {})
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print({k:s["completion"] for k,s in summary.items()},flush=True)


def merge(directory=Path("outputs/execution"),output=Path("benchmarks/phase8.json"),seeds=SEEDS):
    all_trials=[]
    resources={}
    for env in list_environments():
        record=json.loads((directory/f"benchmark-{env}.json").read_text())
        protocol=record["protocol"]
        if protocol["environments"]!=[env] or protocol["seeds"]!=list(seeds):
            raise ValueError(f"Unexpected execution benchmark partition {env}")
        for key in ("A_controlled","B_classical","C_classical"):
            if len([r for r in record["trials"] if r["setting"]==key])!=len(seeds)*6:
                raise ValueError(f"Incomplete execution benchmark {env} {key}")
        all_trials.extend(record["trials"])
        resources[env]=record["resources"]
    faults_path=directory/"faults.json"
    inv=directory/"investigations.json"
    write_report(output,all_trials,json.loads(faults_path.read_text()) if faults_path.exists() else [],resources,
                 list_environments(),seeds,json.loads(inv.read_text()) if inv.exists() else {})


def refresh_directional(env,directory=Path("outputs/execution")):
    """Rerun scored families affected by the directional verification reserve."""
    path=directory/f"benchmark-{env}.json"
    report=json.loads(path.read_text())
    affected={c.text:c for c in CASES[env] if c.relation in {"right of","left of","behind","in front of"}}
    prior=report["trials"]
    early={"unsupported_attribute","object_not_found","insufficient_geometry","insufficient_localization",
           "ambiguous_language","ambiguous_target","missing_reference","ambiguous_reference",
           "incomplete","unsupported","phase9_orchestration_pending","unbound_target"}
    rows=[]
    for old in prior:
        if old["command"] not in affected or old["reason"] in early:
            rows.append(old)
            continue
        setting=old["setting"]
        if setting=="C_yolo" and not old["motor_started"]:
            rows.append(old)
            continue
        with create_environment(env,seed=old["seed"]) as scene:
            if setting=="C_depth_clip":
                if not hasattr(refresh_directional,"clip"):
                    _,refresh_directional.clip,_=load_backends("depth-clip","hybrid","baseline","cpu")
                models=("depth-clip","hybrid",None,refresh_directional.clip,None)
            elif setting=="C_transformer":
                if not hasattr(refresh_directional,"language"):
                    _,_,refresh_directional.language=load_backends("classical","deterministic","transformer","cpu")
                models=("classical","deterministic",None,None,refresh_directional.language)
            else:
                models=("classical","deterministic",None,None,None)
            rows.append(row(scene,affected[old["command"]],setting,models,False))
    write_report(path,rows,[],report["resources"],[env],report["protocol"]["seeds"])
