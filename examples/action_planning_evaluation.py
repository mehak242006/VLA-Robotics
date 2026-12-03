"""Phase 7A controlled, camera-descriptor and end-to-end benchmark."""
from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
from statistics import mean, median
from time import perf_counter_ns

import numpy as np
import pybullet as p

from grounding.grounder import GroundedStep, GroundedTask, Grounder, Match
from grounding.semantic_matcher import ClipMatcher
from language.baseline_decomposer import BaselineDecomposer
from language.decomposer import AtomicStep, build_task
from language.validation import validate
from perception import CameraConfig, RGBDCamera
from planning.action_planner import plan_actions
from planning.robot_mask import mask_robot
from simulation.environments import assets, create_environment, list_environments
from spatial.contracts import Observation, Pose
from spatial.geometry import Tabletop
from spatial.occupancy import from_depth
from spatial.geometry import settings as spatial_settings
from spatial.reasoner import solve
from .environment_demo import neural_config, observed_objects, scene_observation, NeuralDetector
from .environment_evaluation import candidate_error, match, resident_mib
from .grasp_experiments import PHYSICAL_PATH, controlled_object
from .grounding_demo import base_frame
from .neural_evaluation import references
from .neural_scenes import SceneObject as Fixture
from .planning_oracle import EndpointOracle

SEEDS=tuple(range(970,976))
ORDER=("open_gripper","move_pre_grasp","approach_grasp","close_gripper","verify_grasp","lift","verify_retention",
       "move_transport_endpoint","approach_release","open_gripper","verify_release","retreat","verify_goal")
FAMILIES={"cube":"upright_cube_fit","package":"upright_cuboid_fit","notebook":"thin_cuboid_fit",
          "bottle":"upright_cylinder_fit","container":"upright_cylinder_fit","apple":"sphere_fit","mug":"irregular_mesh"}


@dataclass(frozen=True)
class Case:
    text: str
    action: str
    targets: tuple[str,...]
    descriptor: str
    relation: str = ""
    refs: tuple[str,...] = ()
    ref_text: str = ""
    protection: tuple[str,...] = ()
    protection_text: str = ""
    kind: str = "plan"


CASES={
 "benchmark":(
    Case("Lift the blue block","lift",("blue",),"blue block"),
    Case("Pick up the red cube","pick",("red",),"red cube"),
    Case("Move the blue block right of the green cube without disturbing the red cube","move",("blue",),"blue block",
         "right of",("green",),"green cube",("red",),"red cube"),
    Case("Place the yellow cube between the red and green cubes","place",("yellow",),"yellow cube","between",("red","green"),"red cube;green cube"),
    Case("Move the blue cube right of the green cube, then move the red cube behind the blue cube","move",("blue",),"blue cube",
         "right of",("green",),"green cube",kind="dynamic"),
    Case("Lift both the red and yellow cubes","lift",("red","yellow"),"red and yellow cubes",kind="group"),
    Case("Place the blue cube on top of the green cube","place",("blue",),"blue cube","on top of",("green",),"green cube",kind="unsupported")),
 "warehouse":(
    Case("Lift the red object","lift",("container_red",),"red object"),
    Case("Pick up the blue object","pick",("package_blue",),"blue object"),
    Case("Place the red object in the sorting region","place",("container_red",),"red object","region"),
    Case("Lift the larger package","lift",("package_cardboard",),"larger package"),
    Case("Move the red object behind the blue object without moving the green object","move",("container_red",),"red object",
         "behind",("package_blue",),"blue object",("bottle_green",),"green object"),
    Case("Grasp the green bottle","grasp",("bottle_green",),"green bottle"),
    Case("Lift all the packages","lift",("package_blue","package_cardboard"),"all packages",kind="group")),
 "household":(
    Case("Lift the blue object","lift",("bottle_blue",),"blue object"),
    Case("Pick up the yellow bottle","pick",("bottle_yellow",),"yellow bottle"),
    Case("Pick up the apple","pick",("apple_red",),"apple"),
    Case("Lift the mug","lift",("mug_red",),"mug",kind="unsupported_geometry"),
    Case("Move the blue bottle to the right of the apple","move",("bottle_blue",),"blue bottle","right of",("apple_red",),"apple"),
    Case("Could you lift the smaller bottle for me?","lift",("bottle_blue",),"smaller bottle"),
    Case("Lift all the bottles","lift",("bottle_blue","bottle_yellow"),"all bottles",kind="group")),
 "office":(
    Case("Lift the green notebook","lift",("notebook_green",),"green notebook"),
    Case("Lift the blue object","lift",("notebook_blue",),"blue object"),
    Case("Pick up the mug","pick",("mug_ycb",),"mug",kind="unsupported_geometry"),
    Case("Lift the yellow object","lift",("container_yellow",),"yellow object"),
    Case("Move the yellow object in front of the green object","move",("container_yellow",),"yellow object",
         "in front of",("notebook_green",),"green object"),
    Case("Grasp the stationery container","grasp",("container_yellow",),"stationery container"),
    Case("Place the blue notebook on top of the green notebook","place",("notebook_blue",),"blue notebook",
         "on top of",("notebook_green",),"green notebook",kind="unsupported")),
}


def authored(case):
    data=dict(action=case.action,target="object")
    if case.relation=="region":
        data["destination"]="sorting region"
    elif case.relation:
        data.update(relationship=case.relation,references=case.ref_text)
    first=AtomicStep(validate(case.text,data),case.descriptor)
    atoms=(first,)
    if case.kind=="dynamic":
        atoms+=(AtomicStep(validate(case.text,dict(action="move",target="object",relationship="behind",references="blue cube")),"red cube"),)
    restrictions=(f"without moving the {case.protection_text}",) if case.protection else ()
    return build_task(case.text,atoms,global_constraints=restrictions)


def control(case,task,frame):
    matches=tuple(Match("success",(i,)) for i in case.targets)
    refs=tuple(Match("success",(i,)) for i in case.refs)
    steps=[GroundedStep(task.steps[0].step_id,matches,refs,(),"controlled",False)]
    if case.kind=="dynamic":
        steps.append(GroundedStep(task.steps[1].step_id,(Match("success",("red",)),),matches,(),"controlled",True))
    protected=tuple(Match("success",(i,)) for i in case.protection)
    return GroundedTask(task,"controlled",frame,"robot_base","success",tuple(steps),protected,0.)


def choose_destination(case,truth,table):
    if case.action not in {"move","place"} or case.kind=="unsupported":
        return None
    z=table.height_m+truth[case.targets[0]]["dimensions"][2]/2
    ws=table.workspace_xy
    source=truth[case.targets[0]]["position"]
    xy=[(x,y) for x in np.arange(ws.xmin+.038,ws.xmax-.034,.022)
        for y in np.arange(ws.ymin+.039,ws.ymax-.029,.022)]
    xy.sort(key=lambda v:(abs(v[0]-source[0])+abs(v[1]-source[1]),v))
    for x,y in xy:
        point=(float(x),float(y),z)
        if candidate_error(point,case,truth,table) is None:
            return Pose("destination_object","world",point)
    return None


def evaluate(report,case,oracle,association,destination,truth,table,feasible,setting,seed,env):
    s=report.steps[0] if report.steps else None
    selected=next((c for c in s.candidates if c.candidate_id==s.selected_id),None) if s else None
    errors=[]
    if selected:
        bound=association.get(selected.target_id)
        if bound not in case.targets or len(case.targets)!=1:
            errors.append("incorrect_target_binding")
        if tuple(association.get(i) for i in s.protected_ids)!=case.protection:
            errors.append("incorrect_protection_binding")
        if bound in case.targets and len(case.targets)==1:
            errors.extend(oracle.check(selected,bound,case.protection,case.action,
                                       destination.position_m if destination and setting=="A_controlled" else None))
        if selected.desired_object_pose is not None and bound in case.targets:
            error=candidate_error(selected.desired_object_pose.position_m,case,truth,table)
            if error:
                errors.append("independent_goal:"+error)
        order=tuple(a.name for a in s.actions)
        expected=ORDER if case.action in {"move","place"} else ORDER[:5 if case.action=="grasp" else 7]
        if order!=expected or any(a.verification_status!="pending" for a in s.actions if a.checkpoint_requirement):
            errors.append("action_order_or_checkpoint")
    categorized=list(errors)
    status=s.status if s else report.status
    exact=bool(selected and not errors)
    if case.kind=="dynamic":
        exact &= bool(len(report.steps)>1 and report.steps[1].fresh_observation_required and not report.steps[1].actions)
        if not exact and selected:
            categorized.append("dynamic_dependency")
    if case.kind=="group":
        exact=status=="requires_group_planning" and not selected
    elif case.kind=="unsupported":
        exact=status=="unsupported_action" and not selected
    elif case.kind=="unsupported_geometry":
        exact=status in {"unsupported_geometry","insufficient_geometry"} and not selected
    if not exact and not categorized:
        categorized=[f"planning:{status}"]
        if report.grounding.status!="success":
            categorized.append(f"grounding:{report.grounding.status}")
        if s:
            categorized.extend(s.reasons)
    cs=s.candidates if s else ()
    ep=[e for c in cs for e in c.endpoints]
    cohorts=sorted({assets()[key].cohort if key in assets() else "benchmark" for key in case.targets})
    return dict(environment=env,setting=setting,seed=seed,instruction=case.text,
                geometry=FAMILIES[truth[case.targets[0]]["category"]],cohorts=cohorts,kind=case.kind,
                protected_required=bool(case.protection),
                dynamic_preserved=(bool(len(report.steps)>1 and report.steps[1].fresh_observation_required
                                        and not report.steps[1].actions) if case.kind=="dynamic" else None),
                status=status,feasible=feasible,exact=bool(exact),selected=bool(selected),
                invalid_accepted=bool(selected and errors),candidates=len(cs),viable=sum(not c.rejections for c in cs),
                endpoint_ik_attempts=len(ep),endpoint_ik_passed=sum(e.ik_status=="feasible" for e in ep),
                raw_joint_limit_exceedances=sum(e.raw_limit_exceedances for e in ep),
                position_errors_m=[e.position_error_m for e in ep if e.position_error_m is not None],
                orientation_errors_rad=[e.orientation_error_rad for e in ep if e.orientation_error_rad is not None],
                endpoint_collision_rejections=sum(e.collision_status=="rejected" for e in ep),
                gripper_rejected=sum("incompatible_gripper" in c.rejections for c in cs),
                failures=sorted(set(categorized)),independent_failures=sorted(set(errors)),
                generation_ms=report.generation_ms,ik_ms=report.ik_ms,collision_ms=report.collision_ms,total_ms=report.total_ms)


def summarize(rows):
    feasible=[r for r in rows if r["feasible"] and r["kind"] in {"plan","dynamic"}]
    pos=[x for r in rows for x in r["position_errors_m"]]
    rot=[x for r in rows for x in r["orientation_errors_rad"]]
    accepted=[r for r in rows if r["selected"]]
    correct_binding=[r for r in accepted if "incorrect_target_binding" not in r["independent_failures"]]
    protected=[r for r in accepted if r["protected_required"]]
    dynamic=[r for r in rows if r["dynamic_preserved"] is not None]
    def ratios(values):
        return dict(exact=[sum(r["exact"] for r in values),len(values)],
                    selected=[sum(r["selected"] for r in values),len(values)])
    return dict(**ratios(rows),independently_feasible_solved=[sum(r["exact"] for r in feasible),len(feasible)],
                invalid_accepted=[sum(r["invalid_accepted"] for r in rows),sum(r["selected"] for r in rows)],
                candidate_generation=[sum(r["candidates"]>0 for r in rows),len(rows)],
                mean_candidates=mean(r["candidates"] for r in rows),
                viable_candidate_cases=[sum(r["viable"]>0 for r in rows),len(rows)],
                gripper_incompatible_candidates=[sum(r["gripper_rejected"] for r in rows),sum(r["candidates"] for r in rows)],
                unsupported_geometry=[sum(r["status"]=="unsupported_geometry" for r in rows),len(rows)],
                ik=[sum(r["endpoint_ik_passed"] for r in rows),sum(r["endpoint_ik_attempts"] for r in rows)],
                mean_position_error_m=mean(pos) if pos else None,mean_orientation_error_rad=mean(rot) if rot else None,
                raw_joint_limit_exceedances=sum(r["raw_joint_limit_exceedances"] for r in rows),
                accepted_hard_joint_violations=sum("hard_joint_limit" in r["independent_failures"] for r in accepted),
                endpoint_collision_rejections=sum(r["endpoint_collision_rejections"] for r in rows),
                ordering=[sum("action_order_or_checkpoint" not in r["independent_failures"] for r in accepted),len(accepted)],
                transform_consistency=[sum(not {"grasp_transform","release_transform"} & set(r["independent_failures"])
                                           for r in correct_binding),len(correct_binding)],
                protection=[sum(not any("protect" in f for f in r["independent_failures"]) for r in protected),len(protected)],
                dynamic_preservation=[sum(r["dynamic_preserved"] for r in dynamic),len(dynamic)],
                failure_categories=dict(Counter(f for r in rows for f in r["failures"])),
                categorized=[sum(bool(r["failures"]) for r in rows if not r["exact"]),sum(not r["exact"] for r in rows)],
                by_geometry={key:ratios([r for r in rows if r["geometry"]==key]) for key in sorted({r["geometry"] for r in rows})},
                by_environment={key:ratios([r for r in rows if r["environment"]==key]) for key in sorted({r["environment"] for r in rows})},
                by_cohort={key:ratios([r for r in rows if key in r["cohorts"]]) for key in ("benchmark","familiar","held_out")},
                timings={key:{"mean":mean(r[key] for r in rows),"median":median(r[key] for r in rows)}
                         for key in ("generation_ms","ik_ms","collision_ms","total_ms")})


def benchmark(device="cpu",*,with_neural=False,seeds=SEEDS,output=None,physical_path=PHYSICAL_PATH,environments=None):
    environments=tuple(environments or list_environments())
    runtime={"rss_before_mib":resident_mib(),"device":device}
    detector=clip=None
    if with_neural:
        import torch
        torch.set_num_threads(min(3,torch.get_num_threads()))
        start=perf_counter_ns()
        clip=ClipMatcher(device)
        runtime["clip_init_ms"]=(perf_counter_ns()-start)/1e6
        start=perf_counter_ns()
        detector=NeuralDetector(neural_config(device))
        runtime["yolo_init_ms"]=(perf_counter_ns()-start)/1e6
        runtime["rss_models_mib"]=resident_mib()
    parser=BaselineDecomposer()
    run=[]
    for env in environments:
        for seed in seeds:
            # This simulation supplies the camera capture and the independent evaluation fixture.
            # Production planners receive only the observation, observation-derived objects and calibration.
            with create_environment(env,seed=seed) as scene:
                scene.step(180)
                table=Tabletop.from_config(scene.config)
                camera_cfg=CameraConfig(**scene.config["rgbd_camera"])
                if seed%2:
                    from dataclasses import replace
                    camera_cfg=replace(camera_cfg,position=(.50,-.39,1.66),width=480,height=360)
                ids=scene.block_ids|scene.asset_ids
                category={key:assets()[key].category if key in assets() else "cube" for key in ids}
                dims={key:assets()[key].dimensions_m if key in assets() else (.05,)*3 for key in ids}
                truth={}
                fixtures={}
                for key,body in ids.items():
                    pos,orientation=p.getBasePositionAndOrientation(body,physicsClientId=scene.client_id)
                    bounds=p.getAABB(body,physicsClientId=scene.client_id)
                    truth[key]=dict(position=pos,bounds=bounds,category=category[key],dimensions=dims[key])
                    fixtures[key]=(body,pos,orientation,dims[key])
                with RGBDCamera(scene,camera_cfg) as camera:
                    frame=camera.capture()
                    oracle_boxes,_=references(scene,camera,tuple(Fixture(body,category[key],key) for key,body in ids.items()),
                                              np.ones(frame.depth_m.shape,dtype=bool))
                raw=Observation(f"{env}-{seed}",frame,base_frame(scene))
                joints=scene.robot.get_joint_positions()
                obs=mask_robot(raw,joints,scene.robot.get_gripper_width())
                control_objects=tuple(controlled_object(key,body,scene,obs,FAMILIES[category[key]],dims[key])
                                      for key,body in ids.items())
                pipelines={"classical":observed_objects(obs,table,env,"classical")}
                if with_neural:
                    predictions=detector.detect(obs.rgbd.rgb,frame_id=obs.rgbd.frame_id)
                    pipelines["yolo"]=observed_objects(obs,table,env,"hybrid",detector,predictions=predictions)
                    pipelines["depth_clip"]=observed_objects(obs,table,env,"depth-clip",classifier=clip)
                associations={}
                occupancies={}
                for name,objects in pipelines.items():
                    paired=match([o.detection for o in objects],oracle_boxes)
                    associations[name]={objects[i].observation_id:key for i,(key,_) in paired.items()}
                    occupancies[name]=from_depth(obs,table,objects,spatial_settings()["cell"])
                # Endpoint auditing mutates a separate evaluation-only instance, never the capture scene.
                with create_environment(env,seed=seed) as audit:
                    audit.step(180)
                    audit_ids=audit.block_ids|audit.asset_ids
                    oracle=EndpointOracle(audit,{key:(audit_ids[key],*record[1:]) for key,record in fixtures.items()})
                    for case in CASES[env]:
                        expected=authored(case)
                        raw_task=parser.decompose(case.text).task
                        desired=choose_destination(case,truth,table)
                        viable=case.kind in {"plan","dynamic"} and oracle.feasible(
                            case.targets[0],FAMILIES[category[case.targets[0]]],
                            desired.position_m if desired else None,case.protection,case.action)
                        gt=control(case,expected,frame.frame_id)
                        report=plan_actions(obs,control_objects,table,gt,None,scene.config,environment=env,
                                            initial_joints=joints,controlled_destinations={expected.steps[0].step_id:desired})
                        run.append(evaluate(report,case,oracle,{k:k for k in ids},desired,truth,table,viable,
                                            "A_controlled",seed,env))
                        for name,objects in pipelines.items():
                            engine=Grounder("hybrid",clip) if name=="depth_clip" else Grounder()
                            for prefix,task in (("B",expected),("C",raw_task)):
                                grounded=engine.ground(task,objects,frame.frame_id)
                                _,_,spatial=solve(obs,objects,table,grounded,occupancy=occupancies[name])
                                report=plan_actions(obs,objects,table,grounded,spatial,scene.config,environment=env,
                                                    initial_joints=joints,occupancy=occupancies[name])
                                run.append(evaluate(report,case,oracle,associations[name],desired,truth,table,viable,
                                                    f"{prefix}_{name}",seed,env))
            print(env,seed,flush=True)
    runtime["rss_end_mib"]=resident_mib()
    stats={mode:summarize([r for r in run if r["setting"]==mode]) for mode in sorted({r["setting"] for r in run})}
    physical=json.loads(physical_path.read_text()) if physical_path.is_file() else None
    families=sum(len(CASES[key]) for key in environments)
    report=dict(protocol=dict(seeds=seeds,environments=environments,layouts=len(seeds)*len(environments),
                              pairs_per_setting=len(seeds)*families,command_families=families,settings=list(stats),
                              independent_oracle="Alternate seed IK and true fixture endpoint checks; verifies a subset, not infeasibility"),
                resources=runtime,summary=stats,trials=run,controlled_physical=physical)
    output=output or Path("benchmarks/phase7a.json")
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print({key:value["exact"] for key,value in stats.items()})


def merge_environment_runs(directory: Path, output: Path) -> None:
    """Combine complete, disjoint benchmark environment runs without changing trial data."""
    environments=list_environments()
    sections=[json.loads((directory/f"benchmark-{key}.json").read_text()) for key in environments]
    seeds=sections[0]["protocol"]["seeds"]
    modes=sections[0]["protocol"]["settings"]
    for name,report in zip(environments,sections):
        protocol=report["protocol"]
        if protocol["environments"]!=[name] or protocol["seeds"]!=seeds or protocol["settings"]!=modes:
            raise ValueError(f"Invalid benchmark environment partition: {name}")
        expected=len(modes)*len(seeds)*len(CASES[name])
        if len(report["trials"])!=expected:
            raise ValueError(f"Incomplete benchmark environment partition: {name}")
    rows=[row for report in sections for row in report["trials"]]
    protocol=sections[0]["protocol"] | {
        "environments":environments, "layouts":sum(r["protocol"]["layouts"] for r in sections),
        "pairs_per_setting":sum(r["protocol"]["pairs_per_setting"] for r in sections),
        "command_families":sum(r["protocol"]["command_families"] for r in sections),
    }
    summary={key:summarize([r for r in rows if r["setting"]==key]) for key in modes}
    payload=dict(protocol=protocol,resources={k:r["resources"] for k,r in zip(environments,sections)},
                 summary=summary,trials=rows,controlled_physical=sections[0]["controlled_physical"])
    output.write_text(json.dumps(payload,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print({key:value["exact"] for key,value in summary.items()})
