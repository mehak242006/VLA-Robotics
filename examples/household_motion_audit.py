"""Reproduce household Phase 7A failures while preserving the original report."""
from collections import Counter
import json
from pathlib import Path
from unittest.mock import patch

import pybullet as p

from planning.action_planner import plan_actions
from planning.validation import Sandbox
from simulation.environments import assets, create_environment
from spatial.geometry import Tabletop
from .action_planning_evaluation import CASES, FAMILIES, authored, choose_destination, control
from .environment_demo import scene_observation
from .grasp_experiments import controlled_object


def obstacle_contacts(sandbox, waypoint, target, protected):
    limits = sandbox.cfg["validation"]
    link_names = {index: name for name, index in sandbox.links.items()}
    for label, (proxy, body) in sandbox.proxies.items():
        if label == target:
            body = sandbox._nominal_target(label, proxy)
        clearance = limits["protected_clearance_m"] if label in protected else limits["obstacle_clearance_m"]
        for contact in p.getClosestPoints(sandbox.body, body, clearance, physicsClientId=sandbox.client):
            link, gap = contact[3], contact[8]
            if label == target and link in sandbox.fingers and waypoint.name == "grasp":
                continue
            if gap < clearance:
                yield {"link": link_names.get(link, str(link)), "object": label, "gap_m": gap}


def investigate(output=Path("outputs/motion-planning/household-audit.json"),*,raised_cylinder_fallback=False):
    historical=json.loads(Path("benchmarks/phase7a.json").read_text())
    cases={c.text:c for c in CASES["household"]}
    misses=[r for r in historical["trials"] if r["environment"]=="household" and r["setting"]=="A_controlled"
            and r["feasible"] and not r["exact"]]
    detail=[]
    for row in misses:
        case=cases[row["instruction"]]
        with create_environment("household",seed=row["seed"]) as scene:
            scene.step(180)
            obs=scene_observation(scene)
            table=Tabletop.from_config(scene.config)
            truth={}
            objects=[]
            for key,body in scene.asset_ids.items():
                a=assets()[key]
                o=controlled_object(key,body,scene,obs,FAMILIES[a.category],a.dimensions_m)
                objects.append(o)
                truth[key]={"position":o.world,"bounds":p.getAABB(body,physicsClientId=scene.client_id),
                            "dimensions":a.dimensions_m}
            task=authored(case)
            ground=control(case,task,obs.rgbd.frame_id)
            destination=choose_destination(case,truth,table)
            contacts = []
            original = Sandbox.collision

            def audited_collision(sandbox, waypoint, endpoint, target, protected):
                result = original(sandbox, waypoint, endpoint, target, protected)
                if waypoint.name == "grasp" and "robot_obstacle_collision" in result.failures:
                    contacts.extend(obstacle_contacts(sandbox, waypoint, target, protected))
                return result

            with patch.object(Sandbox, "collision", audited_collision):
                result=plan_actions(obs,tuple(objects),table,ground,None,scene.config,environment="household",
                                    initial_joints=scene.robot.get_joint_positions(),
                                    controlled_destinations={task.steps[0].step_id:destination},
                                    raised_cylinder_fallback=raised_cylinder_fallback)
        detail.append({"seed":row["seed"],"instruction":case.text,"original_failures":row["failures"],
                       "replay_status":result.status, "contacts":contacts,
                       "candidates":[{"id":c.candidate_id,"orientation_xyzw":c.orientation_xyzw,"failures":c.rejections,
                                      "first_failed_sample":next((e.name for e in c.endpoints if e.failures),None)}
                                     for c in result.steps[0].candidates]})
    candidates = [candidate for trial in detail for candidate in trial["candidates"]]
    stages = Counter(c["first_failed_sample"] or "candidate_screen" for c in candidates if c["failures"])
    result={"cases":len(detail),"candidate_failure_stages":dict(stages),
            "passed_candidates":sum(not c["failures"] for c in candidates),"trials":detail}
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(result["cases"],result["candidate_failure_stages"])
    return result
