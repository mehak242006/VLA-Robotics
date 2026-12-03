"""Explicit Phase 7A physical grasp/retention experiments in isolated simulation."""
from dataclasses import asdict, replace
import json
from pathlib import Path

import numpy as np
import pybullet as bullet

from grounding.scene_objects import SceneObject
from perception.detector import Detection
from planning.action_planner import _validate
from planning.grasp import generate, geometry_status, settings
from planning.validation import Sandbox
from simulation.assets import spawn
from simulation.environments import assets, create_environment
from simulation.grasp import GraspPlan
from spatial.geometry import Tabletop
from .environment_demo import scene_observation

PHYSICAL_PATH=Path("outputs/action-planning/physical.json")
TRIALS=(
    ("benchmark","blue","upright_cube_fit"),("benchmark","red","upright_cube_fit"),
    ("benchmark","green","upright_cube_fit"),("warehouse","package_blue","upright_cuboid_fit"),
    ("warehouse","package_cardboard","upright_cuboid_fit"),("warehouse","container_red","upright_cylinder_fit"),
    ("office","container_yellow","upright_cylinder_fit"),("household","apple_red","sphere_fit"),
    ("benchmark","controlled_sphere","sphere_fit"),("office","notebook_green","thin_cuboid_fit"),
    ("office","mug_ycb","irregular_mesh"),
)


def controlled_object(identifier,body,scene,obs,geometry,dims):
    """Controlled geometry input, explicitly separate from sensor-derived estimates."""
    center=tuple(bullet.getBasePositionAndOrientation(body,physicsClientId=scene.client_id)[0])
    d=Detection("object","unknown",(0,0,1,1),(0,0),None,1,obs.rgbd.frame_id)
    return SceneObject(identifier,obs.rgbd.frame_id,d,None,None,np.zeros((1,1,3),np.uint8),
                       center,obs.base.from_world(center),dims,uncertainty_m=.001,geometry=geometry,
                       source="controlled_fixture")


def experiment(output=PHYSICAL_PATH):
    cfg=settings()
    rows=[]
    for env,key,geometry in TRIALS:
        with create_environment(env,seed=42) as scene:
            if key=="controlled_sphere":
                fixture=replace(assets()["apple_red"],identifier=key,shape="sphere",visual_mesh=None,
                                dimensions_m=(.050,)*3,kilograms=.075,rgba=(.85,.22,.10,1))
                scene.asset_ids[key]=spawn(scene.client_id,fixture,(.125,.105),scene.table_height)
            ids=scene.block_ids|scene.asset_ids
            # Isolate the experiment before initial settling; the remaining object is never teleported.
            for name,body in ids.items():
                if name!=key:
                    bullet.removeBody(body,physicsClientId=scene.client_id)
            scene.block_ids={name:b for name,b in scene.block_ids.items() if name==key}
            scene.asset_ids={name:b for name,b in scene.asset_ids.items() if name==key}
            scene.step(180)
            obs=scene_observation(scene)
            table=Tabletop.from_config(scene.config)
            body=ids[key]
            geometry_dims=(.050,)*3 if env=="benchmark" else assets()[key].dimensions_m
            obj=controlled_object(key,body,scene,obs,geometry,geometry_dims)
            rejected=geometry_status(obj,cfg)
            candidates=[]
            if not rejected:
                with Sandbox(obs,table,(obj,),scene.config,cfg,None,
                             initial_joints=scene.robot.get_joint_positions(),raw_depth=False) as sandbox:
                    candidates=[_validate(c,sandbox,(),cfg) for c in generate(
                        obj,None,None,table,sandbox.tool,scene.config,cfg,obs.rgbd.frame_id,obs.rgbd.simulation_time)]
            valid=sorted((c for c in candidates if not c.rejections),key=lambda c:(-c.score,c.candidate_id))
            unexpected=set()
            result=None
            if valid:
                candidate=valid[0]
                w={v.name:v.pose.position_m for v in candidate.waypoints}
                plan=GraspPlan(w["pre_grasp"],w["grasp"],w["lift"],candidate.orientation_xyzw,
                               candidate.opening_width_m,candidate.closing_width_m,
                               scene.grasp.lift_height*scene.config["grasp"]["minimum_lift_fraction"])
                advance=scene.step
                def audited_step(steps=1):
                    advance(steps)
                    contacts=bullet.getContactPoints(bodyA=scene.robot_id,physicsClientId=scene.client_id)
                    fingers={j.index for j in scene.robot.finger_joints}
                    for c in contacts:
                        if c[2]==body and c[3] in fingers or c[2]==scene.table_id and c[3]==-1:
                            continue
                        if c[2]!=scene.robot_id and c[9]>.3:
                            unexpected.add("robot_table" if c[2]==scene.table_id else "robot_nonfinger_contact")
                scene.step=audited_step
                result=scene.grasp.execute_grasp_plan(body,plan)
            reasons=sorted({r for c in candidates for r in c.rejections}) if not valid else []
            drift=result.relative_drift if result else None
            row=dict(environment=env,object=key,geometry=geometry,executed=result is not None,
                     result=asdict(result) if result else None,reasons=[rejected] if rejected else reasons,
                     retained=bool(result and result.success),slipped=bool(result and (
                         result.failure=="retention_failure" or drift is not None and drift>scene.config["grasp"]["max_relative_drift"])),
                     unintended_contacts=sorted(unexpected),
                     successful=bool(result and result.success and not unexpected))
            rows.append(row)
            print(env,key,"executed" if result else "rejected",row["successful"],
                  result.failure if result else row["reasons"],flush=True)
    executed=[r for r in rows if r["executed"]]
    by_family={g:{"success":[sum(r["successful"] for r in executed if r["geometry"]==g),
                             sum(r["geometry"]==g for r in executed)],
                  "screened":sum(r["geometry"]==g for r in rows)}
               for g in sorted({r["geometry"] for r in rows})}
    payload=dict(protocol="Isolated seeded fixtures, one motor-driven grasp and lift per valid plan; no attachment or transport",
                 screened=len(rows),attempted=len(executed),successful=sum(r["successful"] for r in executed),
                 retained=sum(r["retained"] for r in executed),slipped=sum(r["slipped"] for r in executed),
                 unintended_contacts=sum(bool(r["unintended_contacts"]) for r in executed),
                 by_geometry=by_family,trials=rows)
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(payload,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(str(output.resolve()))
    return payload
