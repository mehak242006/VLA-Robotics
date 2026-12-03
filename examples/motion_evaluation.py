"""Reproducible controlled and camera-derived motion-planning benchmark."""
from collections import Counter
from dataclasses import replace
import json
import math
from pathlib import Path
from statistics import mean, median
from time import perf_counter_ns

import numpy as np
import pybullet as p

from grounding.grounder import Grounder
from grounding.semantic_matcher import ClipMatcher
from language.baseline_decomposer import BaselineDecomposer
from perception import RGBDCamera
from planning.action_planner import plan_actions
from planning.collision_world import CollisionWorld, Policy
from planning.motion_planner import AuditingCheck, build_segment, motion_from_actions
from planning.robot_mask import mask_robot
from planning.rrt_connect import settings
from planning.time_parameterization import audit, parameterize
from simulation.environments import assets, create_environment, list_environments
from simulation.objects import create_box
from spatial.geometry import Tabletop
from spatial.reasoner import solve
from .action_planning_evaluation import authored, CASES, Case
from .environment_demo import NeuralDetector, neural_config, observed_objects, scene_observation
from .environment_evaluation import candidate_error, match, resident_mib
from .motion_fixtures import FIXTURE_TYPES, TrueReplay, clear_inventory, fixture, rack_bodies
from .motion_planning_demo import snapshot
from .neural_evaluation import references
from .neural_scenes import SceneObject as NativeFixture

SEEDS=tuple(range(1100,1105))
PHYSICAL=Path("outputs/motion-planning/physical.json")


def length(path):
    return sum(math.dist(x,y) for x,y in zip(path,path[1:]))


def float_path(samples):
    points=[s.tcp.position_m for s in samples if s.tcp is not None]
    return length(points)


def controlled(env,seed,options):
    rows=[]
    with create_environment(env,seed=seed) as captured:
        clear_inventory(captured)
        obs=scene_observation(captured)
        table=Tabletop.from_config(captured.config)
        measured=captured.robot.get_joint_positions()
        configuration=captured.config
    with CollisionWorld(obs,table,(),configuration,options,None,measured,observed=False) as geometry:
        prepared=[fixture(geometry,key,env,seed%5) for key in FIXTURE_TYPES]
    for i,c in enumerate(prepared):
        payload=max((math.hypot(*a.dimensions)/2 for a in c.objects if a.observation_id=="payload"),default=0.)
        with (CollisionWorld(obs,table,c.objects,configuration,options,None,c.start,
                             static=c.rack,observed=False) as world,
              create_environment(env,seed=seed) as oracle_scene):
            clear_inventory(oracle_scene)
            bodies=rack_bodies(oracle_scene,c.rack)
            for a in c.objects:
                if a.geometry=="upright_cylinder_fit":
                    shape=p.createCollisionShape(p.GEOM_CYLINDER,radius=max(a.dimensions[:2])/2,
                                                  height=a.dimensions[2],physicsClientId=oracle_scene.client_id)
                    bodies[a.observation_id]=p.createMultiBody(0,shape,basePosition=a.world,physicsClientId=oracle_scene.client_id)
                else:
                    bodies[a.observation_id]=create_box(oracle_scene.client_id,a.dimensions,a.world,(.6,.3,.1,1),0)
            oracle=TrueReplay(oracle_scene,bodies)
            witness_errors=oracle.path(c.witness,c.jaw,c.policy) if c.witness else ()
            feasible=bool(c.witness and not witness_errors)
            label="feasible" if feasible else "infeasible_endpoint" if c.kind in {"invalid_start","invalid_goal"} else "unknown"
            t=perf_counter_ns()
            segment=build_segment(world,c.kind,c.start,c.goal,c.jaw,c.jaw,c.policy,0.,options,seed+i,payload_m=payload)
            primary_ms=(perf_counter_ns()-t)/1e6
            primary_checks,primary_collision_ms=world.checks,world.collision_ms
            candidate_ok=segment.audit in {"passed","conditional_unknown"}
            independent=oracle.segment(segment,c.policy) if candidate_ok else ()
            valid=candidate_ok and not independent
            direct_valid=valid and segment.search.algorithm=="direct"
            raw_valid=False
            if segment.search.raw:
                timed=parameterize(segment.search.raw,world.space,c.jaw,c.jaw,world.tool.speed_m_s*2,
                                   options["time"],c.kind)
                replay=AuditingCheck(world,c.policy)
                raw_samples,raw_errors,*_=audit(timed,c.start,c.goal,world.space,replay,options["edges"],payload_m=payload)
                raw_valid=not raw_errors and not oracle.segment(replace(segment,samples=raw_samples),c.policy)
            correct=(valid if label=="feasible" else segment.search.status in {"invalid_start","invalid_goal"}
                     if label=="infeasible_endpoint" else None)
            failure=(() if valid else independent or segment.reasons or (segment.search.status,))
            rows.append(dict(setting="A_controlled",environment=env,seed=seed,case=c.kind,geometry=c.geometry,
                feasibility=label,witness=witness_errors==() and bool(c.witness),witness_rejection=witness_errors,
                expected_valid=feasible if label!="unknown" else None,outcome_correct=correct,
                status="independent_rejection" if independent else "trajectory_available" if valid else segment.search.status
                if segment.audit!="failed" else "trajectory_validation_failed",
                algorithm=segment.search.algorithm,direct_available=direct_valid,
                direct_blocked=segment.search.direct.first_rejected is not None and segment.search.status not in {"invalid_start","invalid_goal"},
                direct_reasons=segment.search.direct.reasons,raw_available=raw_valid,smoothed_available=valid,
                proposed=candidate_ok,independent_invalid=bool(independent),errors=failure,
                raw_length_rad=length(segment.search.raw),smoothed_length_rad=length(segment.search.smooth),
                raw_waypoints=len(segment.search.raw),smoothed_waypoints=len(segment.search.smooth),
                tcp_length_m=float_path(segment.samples),duration_s=segment.samples[-1].time_s if segment.samples else None,
                clearance_m=segment.clearance_m,protected_m=segment.protected_m,carried_m=segment.carried_m,
                latency_ms=primary_ms,collision_checks=primary_checks,collision_ms=primary_collision_ms,
                independent_checks=oracle.calls,tree_nodes=segment.search.tree_nodes,iterations=segment.search.iterations,
                start=c.start,goal=c.goal,search_seed=seed+i))
    return rows


def map_truth(result,oracle,association):
    """Translate observation identities solely inside evaluation."""
    candidate=result.candidate
    target=association.get(candidate.target_id) if candidate else None
    protected=tuple(association[x] for x in result.protected_ids if x in association)
    if not candidate or target is None:
        return ("independent_target_missing",)
    if len(protected)!=len(result.protected_ids):
        return ("independent_protection_missing",)
    waypoints={w.name:w for w in candidate.waypoints}
    for segment in result.segments:
        fixed=None
        if segment.phase=="release_open":
            fixed=waypoints["release"].carried_pose
        if segment.phase=="released":
            fixed=waypoints["release_open"].carried_pose
        policy=Policy(segment.phase,target,protected,object_to_tcp=candidate.object_to_tcp,
                      static_object=fixed,allow_target_fingers=segment.name in {"pre_grasp_to_grasp","close_gripper"})
        errors=oracle.segment(segment,policy)
        if errors:
            return errors
    return ()


def camera_rows(env,seed,options,detector,clip):
    output=[]
    with create_environment(env,seed=seed) as live:
        live.step(180)
        raw=scene_observation(live)
        start=snapshot(live,raw)
        obs=mask_robot(raw,start.positions_rad,start.jaw_width_m)
        table=Tabletop.from_config(live.config)
        configuration=live.config
        native=live.block_ids|live.asset_ids
        names={k:assets()[k].category if k in assets() else "cube" for k in native}
        with RGBDCamera(live) as camera:
            boxes,_=references(live,camera,tuple(NativeFixture(b,names[k],k) for k,b in native.items()),
                               np.ones(raw.rgbd.depth_m.shape,dtype=bool))
    inputs={"classical":observed_objects(obs,table,env,"classical")}
    if detector is not None:
        detections=detector.detect(obs.rgbd.rgb,frame_id=obs.rgbd.frame_id)
        inputs["yolo"]=observed_objects(obs,table,env,"hybrid",detector,predictions=detections)
    if clip is not None:
        inputs["depth_clip"]=observed_objects(obs,table,env,"depth-clip",classifier=clip)
    parser=BaselineDecomposer()
    cases=(*CASES[env],{
        "benchmark":Case("Grasp the green cube","grasp",("green",),"green cube"),
        "warehouse":Case("Grasp the blue object","grasp",("package_blue",),"blue object"),
        "household":Case("Grasp the yellow object","grasp",("bottle_yellow",),"yellow object"),
        "office":Case("Grasp the yellow object","grasp",("container_yellow",),"yellow object"),
    }[env])
    with create_environment(env,seed=seed) as independent:
        independent.step(180)
        oracle=TrueReplay(independent,independent.block_ids|independent.asset_ids)
        truth={key:{"position":oracle.source[key][0],"bounds":p.getAABB(body,physicsClientId=independent.client_id)}
               for key,body in oracle.body_map.items()}
        for mode,objects in inputs.items():
            paired=match([o.detection for o in objects],boxes)
            association={objects[i].observation_id:key for i,(key,_) in paired.items()}
            engine=Grounder("hybrid",clip) if mode=="depth_clip" else Grounder()
            for case in cases:
                for name,task in (("B",authored(case)),("C",parser.decompose(case.text).task)):
                    t=perf_counter_ns()
                    grounded=engine.ground(task,objects,obs.rgbd.frame_id)
                    _,occupancy,spatial=solve(obs,objects,table,grounded)
                    action=plan_actions(obs,objects,table,grounded,spatial,configuration,environment=env,
                                        occupancy=occupancy,initial_joints=start.positions_rad)
                    result=motion_from_actions(obs,objects,table,configuration,occupancy,action,start,seed=seed,options=options)
                    latency=(perf_counter_ns()-t)/1e6
                    proposed=result.status in {"trajectory_available","trajectory_conditional_unknown"}
                    before=oracle.calls
                    failures=map_truth(result,oracle,association) if proposed else ()
                    expected_bound=(len(case.targets)==1 and result.candidate is not None
                                    and association.get(result.candidate.target_id)==case.targets[0])
                    if proposed and not expected_bound:
                        failures=(*failures,"independent_wrong_target")
                    if proposed and expected_bound and result.candidate.desired_object_pose is not None:
                        goal_error=candidate_error(result.candidate.desired_object_pose.position_m,case,truth,table)
                        if goal_error:
                            failures=(*failures,"independent_goal:"+goal_error)
                    if proposed and tuple(association.get(v) for v in result.protected_ids)!=case.protection:
                        failures=(*failures,"independent_wrong_protected_objects")
                    if proposed and case.kind=="dynamic" and not result.deferred:
                        failures=(*failures,"missing_dynamic_dependency")
                    clear=proposed and not failures and result.status=="trajectory_available"
                    expected_rejection=(case.kind=="group" and result.status=="requires_group_planning"
                        or case.kind=="unsupported" and result.status=="unsupported_action"
                        or case.kind=="unsupported_geometry" and result.status in {"unsupported_geometry","insufficient_geometry"})
                    reason=() if clear or expected_rejection else (failures or result.reasons or (result.status,))
                    output.append(dict(setting=f"{name}_{mode}",environment=env,seed=seed,case=case.text,
                        geometry=names[case.targets[0]],cohort=assets()[case.targets[0]].cohort if case.targets[0] in assets() else "benchmark",
                        status="independent_rejection" if failures else result.status,upstream=action.status,
                        feasibility="unknown",outcome_correct=bool(clear or expected_rejection),
                        direct_available=bool(clear and all(s.search.algorithm!="rrt_connect" for s in result.segments)),
                        direct_blocked=any(s.search.algorithm=="rrt_connect" for s in result.segments),
                        raw_available=None,smoothed_available=bool(clear),proposed=proposed,
                        independent_invalid=bool(failures),errors=reason,
                        raw_length_rad=sum(length(s.search.raw) for s in result.segments),
                        smoothed_length_rad=sum(length(s.search.smooth) for s in result.segments),
                        raw_waypoints=sum(len(s.search.raw) for s in result.segments),
                        smoothed_waypoints=sum(len(s.search.smooth) for s in result.segments),
                        tcp_length_m=sum(float_path(s.samples) for s in result.segments),
                        duration_s=result.duration_s,collision_checks=result.collision_checks,
                        collision_ms=result.collision_ms,latency_ms=latency,independent_checks=oracle.calls-before,
                        clearance_m=min((s.clearance_m for s in result.segments if s.clearance_m is not None),default=None),
                        protected_m=min((s.protected_m for s in result.segments if s.protected_m is not None),default=None),
                        carried_m=min((s.carried_m for s in result.segments if s.carried_m is not None),default=None),
                        tree_nodes=sum(s.search.tree_nodes for s in result.segments),
                        iterations=sum(s.search.iterations for s in result.segments),
                        dynamic_deferred=bool(result.deferred) if case.kind=="dynamic" else None))
    return output


def summarize(rows):
    feasible=[r for r in rows if r["feasibility"]=="feasible"]
    blocked=[r for r in feasible if r["direct_blocked"]]
    accepted=[r for r in rows if r["smoothed_available"]]
    lengths=[r for r in accepted if r["raw_length_rad"]>0]
    measured=[r for r in rows if r["outcome_correct"] is not None]
    def ratios(items):
        return [sum(r["smoothed_available"] for r in items),len(items)]
    def average(items,key):
        values=[r[key] for r in items if r.get(key) is not None]
        return mean(values) if values else None
    return dict(exact=[sum(r["outcome_correct"] is True for r in measured),len(measured)],
                availability=ratios(rows),feasible_solved=ratios(feasible),blocked_feasible_solved=ratios(blocked),
                false_rejections=[sum(not r["smoothed_available"] for r in feasible),len(feasible)],
                direct=[sum(r["direct_available"] for r in rows),len(rows)],
                raw=[sum(r["raw_available"] is True for r in rows),sum(r["raw_available"] is not None for r in rows)],
                independent_discrepancies=[sum(r["independent_invalid"] for r in rows),sum(r["proposed"] for r in rows)],
                accepted_invalid=[sum(r["independent_invalid"] for r in accepted),len(accepted)],
                unknown_feasibility=sum(r["feasibility"]=="unknown" for r in rows),
                conditional_unknown_depth=sum(r["status"]=="trajectory_conditional_unknown" for r in rows),
                timeout=[sum(r["status"]=="planning_timeout" for r in rows),len(rows)],
                iteration_budget=[sum(r["status"]=="iteration_budget_exceeded" for r in rows),len(rows)],
                categorized=[sum(bool(r["errors"]) for r in rows if not r["smoothed_available"] and r["outcome_correct"] is not True),
                             sum(not r["smoothed_available"] and r["outcome_correct"] is not True for r in rows)],
                failures=dict(Counter(e for r in rows for e in r["errors"])),
                accepted_velocity_or_acceleration_violations=sum(any(
                    "velocity_limit" in e or "acceleration_limit" in e for e in r["errors"]) for r in accepted),
                mean_latency_ms=mean(r["latency_ms"] for r in rows),median_latency_ms=median(r["latency_ms"] for r in rows),
                p95_latency_ms=float(np.percentile([r["latency_ms"] for r in rows],95)),
                mean_collision_ms=average(rows,"collision_ms"),mean_collision_checks=average(rows,"collision_checks"),
                mean_tree_nodes=average([r for r in rows if r["tree_nodes"]],"tree_nodes"),
                mean_raw_path_rad=average(lengths,"raw_length_rad"),mean_smoothed_path_rad=average(lengths,"smoothed_length_rad"),
                mean_raw_waypoints=average(accepted,"raw_waypoints"),mean_smoothed_waypoints=average(accepted,"smoothed_waypoints"),
                mean_tcp_path_m=average(accepted,"tcp_length_m"),mean_duration_s=average(accepted,"duration_s"),
                min_clearance_m=min((r["clearance_m"] for r in accepted if r["clearance_m"] is not None),default=None),
                min_protected_m=min((r["protected_m"] for r in accepted if r["protected_m"] is not None),default=None),
                min_carried_m=min((r["carried_m"] for r in accepted if r["carried_m"] is not None),default=None),
                dynamic_deferred=[sum(r.get("dynamic_deferred") is True for r in rows),
                                  sum(r.get("dynamic_deferred") is not None for r in rows)],
                by_environment={env:ratios([r for r in rows if r["environment"]==env]) for env in sorted({r["environment"] for r in rows})},
                by_geometry={g:ratios([r for r in rows if r["geometry"]==g]) for g in sorted({r["geometry"] for r in rows})},
                by_cohort={g:ratios([r for r in rows if r.get("cohort")==g]) for g in sorted({r["cohort"] for r in rows if "cohort" in r})})


def _save(file,rows,resources,environments,seeds):
    summary={k:summarize([r for r in rows if r["setting"]==k]) for k in sorted({r["setting"] for r in rows})}
    result=dict(protocol=dict(environments=environments,seeds=seeds,layouts=len(environments)*len(seeds),
                              cases_per_setting=len(environments)*len(seeds)*8,settings=list(summary),
                              oracle="Separate true geometry and fixed, finer joint replay; witnesses positively establish feasibility"),
                resources=resources,summary=summary,trials=rows,
                controlled_physical=json.loads(PHYSICAL.read_text()) if PHYSICAL.is_file() else None)
    file.parent.mkdir(parents=True,exist_ok=True)
    file.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print({k:s["availability"] for k,s in summary.items()},flush=True)


def benchmark(device="cpu",*,with_neural=False,environments=None,seeds=SEEDS,output=Path("benchmarks/phase7b.json")):
    environments=tuple(environments or list_environments())
    resources={"device":device,"rss_before_mib":resident_mib()}
    options=settings()
    rows=[]
    model=clip=None
    if with_neural:
        import torch
        torch.set_num_threads(min(2,torch.get_num_threads()))
        t=perf_counter_ns()
        model=NeuralDetector(neural_config(device))
        clip=ClipMatcher(device)
        resources["neural_setup_ms"]=(perf_counter_ns()-t)/1e6
    for env in environments:
        for seed in seeds:
            rows.extend(controlled(env,seed,options))
            rows.extend(camera_rows(env,seed,options,model,clip))
            print(env,seed,flush=True)
    resources["rss_end_mib"]=resident_mib()
    _save(output,rows,resources,environments,seeds)


def merge(directory=Path("outputs/motion-planning"),output=Path("benchmarks/phase7b.json")):
    rows=[]
    resources={}
    expected=None
    for env in list_environments():
        p=directory/f"benchmark-{env}.json"
        record=json.loads(p.read_text())
        protocol=record["protocol"]
        if protocol["environments"]!=[env] or protocol["seeds"]!=list(SEEDS) or (
            expected is not None and protocol["settings"]!=expected):
            raise ValueError(f"Wrong benchmark partition: {p}")
        expected=protocol["settings"]
        if len(record["trials"])!=len(expected)*len(SEEDS)*8:
            raise ValueError(f"Incomplete benchmark partition: {p}")
        rows.extend(record["trials"])
        resources[env]=record["resources"]
    _save(output,rows,resources,list_environments(),SEEDS)
