"""Targeted Phase 7B regression audits; no motor execution."""
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pybullet as p

from examples.environment_evaluation import match
from examples.environment_demo import observed_objects,scene_observation
from examples.motion_evaluation import map_truth
from examples.motion_fixtures import TrueReplay,clear_inventory,fixture,rack_bodies
from examples.motion_planning_demo import snapshot
from examples.neural_evaluation import references
from examples.neural_scenes import SceneObject as Native
from execution.task_executor import settings as execution_settings
from grounding.grounder import Grounder
from language.baseline_decomposer import BaselineDecomposer
from perception import RGBDCamera
from planning.action_planner import plan_actions
from planning.collision_world import CollisionWorld
from planning.motion_planner import AuditingCheck,build_segment,motion_from_actions
from planning.robot_mask import mask_robot
from planning.rrt_connect import settings
from planning.time_parameterization import audit,parameterize
from simulation.environments import create_environment,list_environments
from spatial.geometry import Tabletop
from spatial.reasoner import solve


class ContactWitness(TrueReplay):
    def __init__(self,*args):
        super().__init__(*args)
        self.details=[]

    def state(self,q,jaw,policy,**kwargs):
        result=super().state(q,jaw,policy,**kwargs)
        if result:
            for name,body in self.body_map.items():
                for c in p.getClosestPoints(self.robot,body,0.,physicsClientId=self.client):
                    if c[8]<-.002:
                        self.details.append(dict(phase=policy.phase,object=name,target=policy.target,link=c[3],
                            depth_m=-c[8],target_pad_allowed=policy.allow_target_fingers and c[3] in self.fingers))
        return result


def contact_case(seed,text):
    rows=[]
    with create_environment("benchmark",seed=seed) as scene:
        scene.step(180)
        raw=scene_observation(scene)
        state=snapshot(scene,raw)
        obs=mask_robot(raw,state.positions_rad,state.jaw_width_m)
        table=Tabletop.from_config(scene.config)
        objects=observed_objects(obs,table,"benchmark","classical")
        with RGBDCamera(scene) as camera:
            truth,_=references(scene,camera,tuple(Native(i,"cube",k) for k,i in scene.block_ids.items()),
                               np.ones(raw.rgbd.depth_m.shape,bool))
        paired=match([o.detection for o in objects],truth)
        association={objects[i].observation_id:key for i,(key,_) in paired.items()}
        ground=Grounder().ground(BaselineDecomposer().decompose(text).task,objects,obs.rgbd.frame_id)
        _,occupancy,spatial=solve(obs,objects,table,ground)
        action=plan_actions(obs,objects,table,ground,spatial,scene.config,occupancy=occupancy,
                            initial_joints=state.positions_rad)
        with create_environment("benchmark",seed=seed) as independent:
            independent.step(180)
            for policy,options in (("phase7b",settings()),("padded",settings()|execution_settings()["planning"])):
                result=motion_from_actions(obs,objects,table,scene.config,occupancy,action,state,seed=seed,options=options)
                witness=ContactWitness(independent,independent.block_ids)
                proposed=result.status in {"trajectory_available","trajectory_conditional_unknown"}
                errors=map_truth(result,witness,association) if proposed else ()
                rows.append(dict(policy=policy,status=result.status,proposed=proposed,independent_errors=errors,
                                 focal_contacts=witness.details,valid=proposed and not errors))
    return dict(seed=seed,command=text,observation_matches=len(association),results=rows)


def comparison():
    records=[]
    for env in list_environments():
        opt=settings()
        with create_environment(env,seed=1103) as scene:
            clear_inventory(scene)
            obs=scene_observation(scene)
            table=Tabletop.from_config(scene.config)
            with CollisionWorld(obs,table,(),scene.config,opt,None,scene.robot.get_joint_positions(),observed=False) as w:
                case=fixture(w,"narrow",env,3)
            witness=TrueReplay(scene,rack_bodies(scene,case.rack))
            with CollisionWorld(obs,table,case.objects,scene.config,opt,None,case.start,static=case.rack,observed=False) as w:
                segment=build_segment(w,"narrow",case.start,case.goal,case.jaw,case.jaw,case.policy,0.,opt,1106)
                raw=parameterize(segment.search.raw,w.space,case.jaw,case.jaw,w.tool.speed_m_s*2,opt["time"],"raw")
                validated,reasons,*_=audit(raw,case.start,case.goal,w.space,AuditingCheck(w,case.policy),opt["edges"])
                records.append(dict(environment=env,scene_seed=1103,search_seed=1106,tree_nodes=segment.search.tree_nodes,
                                    raw_waypoints=len(segment.search.raw),smoothed_waypoints=len(segment.search.smooth),
                                    iterations=segment.search.iterations,raw_fine_replay_failures=reasons,
                                    raw_full_independent_replay=(witness.segment(replace(segment,samples=validated),case.policy)
                                                                  if not reasons else None),smoothed_audit=segment.audit,
                                    smoothed_independent_replay=witness.segment(segment,case.policy)))
    return records


def unknown_depth(viewpoints=(False, True), *, lift_height=None):
    results=[]
    with create_environment("warehouse",seed=42) as scene:
        scene.step(180)
        table=Tabletop.from_config(scene.config)
        configuration = scene.config
        if lift_height is not None:
            configuration = configuration | {"grasp": configuration["grasp"] | {"lift_height": lift_height}}
        for alternate in viewpoints:
            raw=scene_observation(scene,viewpoint=alternate)
            state=snapshot(scene,raw)
            obs=mask_robot(raw,state.positions_rad,state.jaw_width_m)
            objects=observed_objects(obs,table,"warehouse","classical")
            task=BaselineDecomposer().decompose("Move the blue object behind the red object").task
            g=Grounder().ground(task,objects,state.frame_id)
            _,occ,s=solve(obs,objects,table,g)
            a=plan_actions(obs,objects,table,g,s,configuration,occupancy=occ,initial_joints=state.positions_rad)
            result=motion_from_actions(obs,objects,table,configuration,occ,a,state,
                                       options=settings()|execution_settings()["planning"])
            view = "opposite" if alternate == "opposite" else "oblique" if alternate else "configured"
            results.append(dict(view=view,calibration=obs.calibration_id,
                                motion=result.status,unknown_segments=[s.name for s in result.segments if s.unknown_depth],
                                upstream=a.status,reasons=result.reasons))
    return results


def investigate(output=Path("outputs/execution/investigations.json")):
    report=json.loads(Path("benchmarks/phase7b.json").read_text())
    originals=[(row["seed"],row["case"]) for row in report["trials"]
               if row["setting"]=="C_classical" and row["independent_invalid"]]
    commands=sorted({t for _,t in originals})
    contact=[contact_case(seed,text)|{"cohort":"original"} for seed,text in originals]
    contact+=[contact_case(seed,text)|{"cohort":"fresh_holdout"} for seed in range(1270,1274) for text in commands]
    payload=dict(proxy_regression=contact,raw_vs_smoothed=comparison(),package_unknown_depth=unknown_depth())
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(payload,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print("audits",len(contact),len(payload["raw_vs_smoothed"]),payload["package_unknown_depth"],flush=True)
    return payload


def varied_starts(path=Path("outputs/execution/investigations.json")):
    """Start supplemental tasks at explicitly planned, physically reached joint states."""
    from examples.execution_evaluation import row
    from examples.action_planning_evaluation import Case
    from examples.motion_experiments import TrialMonitor,stream
    from planning.collision_world import Policy
    from spatial.occupancy import from_depth
    from spatial.geometry import settings as spatial_settings
    opt=settings()
    fixtures=(
        ("benchmark",1278,.11,.12,Case("Lift the red cube","lift",("red",),"red cube")),
        ("benchmark",1279,-.10,-.08,Case("Lift the yellow cube","lift",("yellow",),"yellow cube")),
        ("warehouse",1280,.08,-.13,Case("Place the red object in the sorting region","place",("container_red",),"red object","region")),
    )
    rows=[]
    for env,seed,shoulder,wrist,case in fixtures:
        with create_environment(env,seed=seed) as scene:
            scene.step(180)
            raw=scene_observation(scene)
            state=snapshot(scene,raw)
            obs=mask_robot(raw,state.positions_rad,state.jaw_width_m)
            table=Tabletop.from_config(scene.config)
            objects=observed_objects(obs,table,env,"classical")
            occupancy=from_depth(obs,table,objects,spatial_settings()["cell"])
            q=state.positions_rad
            goal=(q[0]+shoulder,*q[1:-1],q[-1]+wrist)
            width=state.jaw_width_m
            with CollisionWorld(obs,table,objects,scene.config,opt,occupancy,q) as world:
                segment=build_segment(world,"controlled_start_setup",q,goal,width,width,Policy(),0.,opt,seed)
            reason=stream(scene,segment,TrialMonitor(scene))
            if reason:
                output=dict(setup=reason,environment=env,seed=seed)
            else:
                reached=scene.robot.get_joint_positions()
                output=row(scene,case,"varied_measured_start",("classical","deterministic",None,None,None),False)
                output.update(initial_reference=q,reached_start_rad=reached,setup=segment.audit)
            rows.append(output)
            print(env,seed,output.get("status",reason),flush=True)
    report=json.loads(path.read_text())
    report["varied_starts"]=rows
    path.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    return rows
