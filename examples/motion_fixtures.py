"""Controlled Phase 7B fixtures and independently replayed physical geometry."""
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter_ns
import math

import cv2
import numpy as np
import pybullet as p

from grounding.scene_objects import SceneObject
from perception.detector import Detection
from perception.visualization import save_png
from planning.collision_world import CollisionWorld, Policy
from planning.motion_planner import build_segment
from planning.motion_schema import MotionPlan, RobotState
from planning.rrt_connect import interpolate, settings
from planning.schema import Waypoint
from simulation.environments import assets, create_environment
from simulation.grasp import DOWNWARD
from simulation.objects import create_box
from spatial.contracts import Pose
from spatial.geometry import Tabletop
from .environment_demo import scene_observation

FIXTURE_TYPES=("open","divider","protected","narrow","carried","invalid_start","invalid_goal","unknown")


@dataclass(frozen=True)
class Fixture:
    kind: str
    rack: tuple
    start: tuple
    goal: tuple
    witness: tuple
    policy: Policy
    objects: tuple
    jaw: float
    geometry: str


def rack_specs(kind,table,variant=0):
    """Storage divider and neighboring inventory in metric tabletop coordinates."""
    z=table.height_m
    if kind=="open" or kind in {"invalid_start","invalid_goal"}:
        return ()
    x=.15+.007*(variant%5-2)
    if kind=="carried":
        return (("low_bin",(x,0.,z+.080),(.12,.105,.160)),)
    if kind=="protected":
        return (("protected_package",(x,0.,z+.141),(.12,.10,.282)),)
    primary=("divider",(x,0.,z+.141),(.12,.10,.282))
    if kind in {"narrow","unknown"}:
        secondary=("neighbor_bin",(x+.18,.015,z+.108),(.105,.10,.216 if kind=="narrow" else .27))
        return primary,secondary
    return (primary,)


def box_observation(key,center,dims,obs,family="upright_cuboid_fit"):
    d=Detection("object","unknown",(0,0,1,1),(0,0),None,1,obs.rgbd.frame_id)
    return SceneObject(key,obs.rgbd.frame_id,d,None,None,np.zeros((1,1,3),np.uint8),
                       center,obs.base.from_world(center),dims,uncertainty_m=.001,geometry=family,source="controlled")


def clear_inventory(scene):
    for body in (scene.block_ids|scene.asset_ids).values():
        p.removeBody(body,physicsClientId=scene.client_id)
    scene.block_ids.clear()
    scene.asset_ids.clear()


def rack_bodies(scene,racks):
    return {key:create_box(scene.client_id,dims,center,(.54,.36,.16,1.),0.)
            for key,center,dims in racks}


def fixture(world,kind,env,variant,jaw=.075):
    """Independently specified task positions and an over-divider witness."""
    obs=world.obs
    table=world.table
    rack=rack_specs(kind,table,variant)
    dims,geometry=(.05,)*3,"cube"
    annotations=()
    policy=Policy()
    from planning.transforms import Transform
    if kind=="carried":
        asset_key={"benchmark":None,"household":"bottle_blue","warehouse":"package_blue","office":"container_yellow"}[env]
        if asset_key:
            a=assets()[asset_key]
            dims,geometry=a.dimensions_m,a.category
        family="upright_cylinder_fit" if geometry in {"bottle","container"} else "upright_cuboid_fit"
        annotations=(box_observation("payload",(.12,-.22,table.height_m+dims[2]/2),dims,obs,family),)
        policy=Policy("carrying","payload",object_to_tcp=Transform((0.,0.,.005),DOWNWARD),
                      orientation=(0.,0.,0.,1.),max_orientation_rad=.35)
        jaw=max(dims[:2]) if family=="upright_cylinder_fit" else dims[1]
    elif kind=="protected":
        annotations=tuple(box_observation(k,pos,size,obs) for k,pos,size in rack)
        policy=Policy(protected=("protected_package",),protected_clearance_m=.024)
        rack=()
    width=.22+.006*(variant%3-1)
    x=.11+.010*(variant%5)
    low=.79 if kind!="open" else .90
    if kind=="carried":
        low=.785
    poses=((x,-width,low),(x,width,low),(x,-width,1.03),(x,width,1.03))
    points=[]
    for i,pos in enumerate(poses):
        record=world.ik(Waypoint(str(i),Pose("tcp","world",pos,DOWNWARD),jaw,"at_source"))
        if record.ik_status!="feasible":
            raise RuntimeError(f"Could not establish control fixture {kind} endpoint {i}")
        points.append(record.joints_rad)
    start,goal,high_a,high_b=points
    witness=(start,high_a,high_b,goal)
    if kind=="open":
        witness=(start,goal)
    if kind=="invalid_start":
        start=(world.space.upper[0]+.03,*start[1:])
        witness=()
    elif kind=="invalid_goal":
        goal=(*goal[:-1],world.space.upper[-1]+.02)
        witness=()
    elif kind=="unknown":
        witness=()
    return Fixture(kind,rack,start,goal,witness,policy,annotations,jaw,geometry)


class TrueReplay:
    """Independent evaluation geometry and collision query implementation."""

    def __init__(self,scene,body_map):
        self.scene=scene
        self.client=scene.client_id
        self.body_map=body_map
        self.robot=scene.robot_id
        self.fingers={j.index for j in scene.robot.finger_joints}
        self.source={key:p.getBasePositionAndOrientation(body,physicsClientId=self.client)
                     for key,body in body_map.items()}
        self.calls=0

    def restore(self):
        for name,(position,q) in self.source.items():
            p.resetBasePositionAndOrientation(self.body_map[name],position,q,physicsClientId=self.client)

    def state(self,q,jaw,policy,*,object_pose=None):
        self.calls+=1
        links=self.scene.robot.arm_joints
        if len(q)!=7 or any(not math.isfinite(v) or not j.lower_limit<=v<=j.upper_limit for j,v in zip(links,q)):
            return ("independent_joint_limit",)
        for joint,value in zip(links,q):
            p.resetJointState(self.robot,joint.index,value,physicsClientId=self.client)
        for i in self.fingers:
            p.resetJointState(self.robot,i,jaw/2,physicsClientId=self.client)
        target=policy.target
        if target in self.source:
            if object_pose is None:
                if policy.phase=="carrying":
                    from planning.transforms import Transform
                    st=p.getLinkState(self.robot,self.scene.cartesian.link_index,computeForwardKinematics=1,physicsClientId=self.client)
                    object_pose=Transform(st[4],st[5]).compose(policy.object_to_tcp.inverse())
                elif policy.phase in {"release_open","released"}:
                    object_pose=policy.static_object
            pos,quat=(object_pose.position_m,object_pose.orientation_xyzw) if object_pose else self.source[target]
            p.resetBasePositionAndOrientation(self.body_map[target],pos,quat,physicsClientId=self.client)
        result=set()
        for c in p.getClosestPoints(self.robot,self.robot,0.,physicsClientId=self.client):
            a,b=sorted((c[3],c[4]))
            if b-a>1 and (a,b) not in {(6,8),(8,10)} and c[8]<-.0015:
                result.add("independent_self")
        if any(c[3]>=0 and c[8]<-.002 for c in p.getClosestPoints(
            self.robot,self.scene.table_id,0.,physicsClientId=self.client)):
            result.add("independent_table")
        for name,body in self.body_map.items():
            limits=policy.protected_clearance_m if name in policy.protected else 0.
            for c in p.getClosestPoints(self.robot,body,limits,physicsClientId=self.client):
                allowed=name==target and c[3] in self.fingers and (policy.allow_target_fingers or policy.phase in {"carrying","release_open"})
                if c[8]<(limits if limits else -.003 if allowed else -.002):
                    result.add("independent_protected" if limits else "independent_robot_obstacle")
        if object_pose is not None and target in self.body_map:
            carried=self.body_map[target]
            for name,body in {"table":self.scene.table_id,**self.body_map}.items():
                if body==carried:
                    continue
                limits=policy.protected_clearance_m if name in policy.protected else 0.
                if any(c[8]<(limits if limits else -.002) for c in p.getClosestPoints(carried,body,limits,physicsClientId=self.client)):
                    result.add("independent_carried")
        return tuple(sorted(result))

    def path(self,path,jaw,policy):
        """Replay independent physical shapes at a fixed 0.018-rad sample interval."""
        try:
            for a,b in zip(path,path[1:]):
                n=max(1,math.ceil(max(abs(x-y) for x,y in zip(a,b))/.018))
                for i in range(n+1):
                    errors=self.state(interpolate(a,b,i/n),jaw,policy)
                    if errors:
                        return errors
            return ()
        finally:
            self.restore()

    def segment(self,segment,policy):
        try:
            for a,b in zip(segment.samples,segment.samples[1:]):
                n=max(1,math.ceil(max(abs(x-y) for x,y in zip(a.positions_rad,b.positions_rad))/.021),
                      math.ceil(abs(a.jaw_width_m-b.jaw_width_m)/.004))
                for i in range(n+1):
                    t=i/n
                    q=interpolate(a.positions_rad,b.positions_rad,t)
                    jaw=a.jaw_width_m+(b.jaw_width_m-a.jaw_width_m)*t
                    reasons=self.state(q,jaw,policy)
                    if reasons:
                        return reasons
            return ()
        finally:
            self.restore()


def obstacle_demo(seed,direct=False):
    """Use a known storage divider; the free-space algorithm is not given the witness."""
    options=settings()
    with create_environment("benchmark",seed=seed,gui=not direct) as scene:
        clear_inventory(scene)
        obs=scene_observation(scene)
        table=Tabletop.from_config(scene.config)
        with CollisionWorld(obs,table,(),scene.config,options,None,scene.robot.get_joint_positions(),observed=False) as base:
            case=fixture(base,"divider","benchmark",0)
        rack_bodies(scene,case.rack)
        camera=scene_observation(scene)
        with CollisionWorld(obs,table,case.objects,scene.config,options,None,case.start,static=case.rack,observed=False) as world:
            segment=build_segment(world,"divider_crossing",case.start,case.goal,case.jaw,case.jaw,case.policy,0.,options,seed)
            state=RobotState(case.start,(0.,)*7,case.jaw,f"{obs.episode_id}:{obs.rgbd.frame_id}",obs.rgbd.frame_id,obs.rgbd.simulation_time)
            duration=segment.samples[-1].time_s if segment.samples else 0.
            status="trajectory_available" if segment.audit=="passed" else segment.search.status
            report=MotionPlan("Controlled storage divider crossing","benchmark",state,status,segment.reasons,seed,
                              segments=(segment,),collision_checks=world.checks,collision_ms=world.collision_ms,duration_s=duration)
            from .motion_planning_demo import save_plan,visualize
            path=Path("outputs/motion-planning/obstacle")
            save_plan(path,report)
            visualize(path,camera.rgbd,report)
            # Project the rejected direct interpolation in a distinct red overlay.
            image=cv2.imread(str(path/"tcp_trajectory.png"))[:,:,::-1].copy()
            prev=None
            for i in range(40):
                q=interpolate(case.start,case.goal,i/39)
                tool=world.check(q,case.jaw).tcp
                if tool is None:
                    continue
                try:
                    nxt=tuple(round(v) for v in camera.rgbd.calibration.project_world(tool.position_m))
                except ValueError:
                    continue
                if prev:
                    cv2.line(image,prev,nxt,(250,72,72),1,cv2.LINE_AA)
                prev=nxt
            cv2.putText(image,"Red: rejected direct TCP projection",(8,62),cv2.FONT_HERSHEY_SIMPLEX,.42,(240,110,110),1)
            save_png(path/"tcp_trajectory.png",image)
    print(status,segment.search.algorithm,segment.search.direct.reasons,segment.search.tree_nodes,duration)
