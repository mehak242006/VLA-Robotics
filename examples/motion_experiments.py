"""Explicit isolated motor experiments. No use by the general planning demo."""
from collections import Counter
from pathlib import Path
from statistics import mean
import json
import math

import pybullet as p

from grounding.grounder import Grounder
from language.baseline_decomposer import BaselineDecomposer
from planning.action_planner import plan_actions
from planning.collision_world import CollisionWorld, Policy
from planning.motion_planner import build_segment, motion_from_actions
from planning.robot_mask import mask_robot
from planning.rrt_connect import interpolate, settings
from planning.transforms import Transform
from simulation.environments import create_environment
from spatial.geometry import Tabletop
from spatial.reasoner import solve
from .environment_demo import observed_objects, scene_observation
from .motion_fixtures import clear_inventory, fixture, rack_bodies
from .motion_planning_demo import snapshot

OUTPUT=Path("outputs/motion-planning/physical.json")


class TrialMonitor:
    """Verify real contact, tracking and drift without writing object state."""

    def __init__(self,scene,target=None,protected=(),obstacles=()):
        self.scene=scene
        self.client=scene.client_id
        self.target=target
        self.protected=tuple(protected)
        self.obstacles=tuple(obstacles)
        self.original={b:self.position(b) for b in protected}
        self.joints=[]
        self.tcp=[]
        self.contacts=set()
        self.clearance=None
        self.grip=None
        self.max_slip=0.
        self.max_displacement=0.
        self.held_samples=0
        self.begin=scene.simulation_time

    def position(self,b):
        return p.getBasePositionAndOrientation(b,physicsClientId=self.client)[0]

    def relative(self):
        observed=self.scene.cartesian.get_pose()
        tf=Transform(observed.position,observed.orientation)
        return tf.inverse().point(self.position(self.target))

    def forces(self):
        fingers={j.index:0. for j in self.scene.robot.finger_joints}
        for c in p.getContactPoints(self.scene.robot_id,self.target,physicsClientId=self.client):
            if c[3] in fingers:
                fingers[c[3]]+=c[9]
        return tuple(fingers.values())

    def sample(self,reference,tcp,phase,contact_allowed):
        q=self.scene.robot.get_joint_positions()
        err=max(abs(x-y) for x,y in zip(q,reference))
        self.joints.append(err)
        if tcp is not None:
            self.tcp.append(math.dist(self.scene.cartesian.get_position(),tcp))
        if err>.105:
            return "joint_tracking_guard"
        fingers={j.index for j in self.scene.robot.finger_joints}
        for c in p.getContactPoints(bodyA=self.scene.robot_id,physicsClientId=self.client):
            permitted=(c[2]==self.scene.table_id and c[3]==-1 or c[2]==self.scene.robot_id
                       or contact_allowed and c[2]==self.target and c[3] in fingers)
            if not permitted and c[9]>.55:
                self.contacts.add((c[3],c[2]))
        if self.contacts:
            return "unintended_contact"
        for b,origin in self.original.items():
            self.max_displacement=max(self.max_displacement,math.dist(origin,self.position(b)))
        if self.max_displacement>.006:
            return "protected_displacement"
        for b in self.protected+self.obstacles:
            checks=p.getClosestPoints(self.scene.robot_id,b,.05,physicsClientId=self.client)
            if self.target is not None and phase=="carrying":
                checks+=p.getClosestPoints(self.target,b,.05,physicsClientId=self.client)
            if checks:
                best=min(c[8] for c in checks)
                self.clearance=best if self.clearance is None else min(self.clearance,best)
                if best < (.023 if b in self.protected else .003):
                    return "measured_clearance_guard"
        if phase=="carrying":
            if self.grip is None:
                return "unverified_grasp"
            slip=math.dist(self.relative(),self.grip)
            self.max_slip=max(self.max_slip,slip)
            self.held_samples+=1
            if slip>.017 or min(self.forces())<.10:
                return "retention_lost"
        return None

    def result(self,label,reason,goal=None):
        final_error=math.dist(self.position(self.target),goal) if goal is not None and self.target is not None else None
        return dict(case=label,successful=reason is None,failure=reason,
                    mean_joint_tracking_error_rad=mean(self.joints) if self.joints else None,
                    max_joint_tracking_error_rad=max(self.joints,default=None),
                    mean_tcp_tracking_error_m=mean(self.tcp) if self.tcp else None,
                    max_tcp_tracking_error_m=max(self.tcp,default=None),
                    verified_grasp=self.grip is not None,retention_samples=self.held_samples,
                    max_slip_m=self.max_slip if self.grip is not None else None,unintended_contacts=len(self.contacts),
                    min_measured_clearance_m=self.clearance,final_placement_error_m=final_error,
                    protected_displacement_m=self.max_displacement,execution_sim_seconds=self.scene.simulation_time-self.begin)


def stream(scene,segment,monitor):
    """Replay only audited samples using motor commands and a measured tracking guard."""
    if segment.audit!="passed":
        return "trajectory_not_validated_for_execution"
    samples=segment.samples
    dt=scene.time_step
    if max(abs(a-b) for a,b in zip(scene.robot.get_joint_positions(),samples[0].positions_rad))>.014:
        return "measured_start_changed"
    close=segment.name=="close_gripper"
    arm_only=samples[0].jaw_width_m==samples[-1].jaw_width_m
    if close:
        scene.robot.command_gripper_width(scene.robot.min_gripper_width)
    last_failure=None
    for a,b in zip(samples,samples[1:]):
        ticks=max(1,math.ceil((b.time_s-a.time_s)/dt))
        for i in range(1,ticks+1):
            t=i/ticks
            q=interpolate(a.positions_rad,b.positions_rad,t)
            scene.robot.command_arm_positions(q)
            if not close and not arm_only:
                jaw=a.jaw_width_m+(b.jaw_width_m-a.jaw_width_m)*t
                scene.robot.command_gripper_width(jaw)
            position=interpolate(a.tcp.position_m,b.tcp.position_m,t) if a.tcp and b.tcp else None
            scene.step()
            last_failure=monitor.sample(q,position,segment.phase,close or segment.phase in {"approach","carrying","release_open"})
            if last_failure:
                return last_failure
    dwell=.50 if close else .12
    for _ in range(math.ceil(dwell/dt)):
        scene.step()
        last_failure=monitor.sample(samples[-1].positions_rad,
                                    samples[-1].tcp.position_m if samples[-1].tcp else None,
                                    segment.phase,close or segment.phase in {"approach","carrying","release_open"})
        if last_failure:
            return last_failure
    if close:
        if min(monitor.forces())<scene.config["grasp"]["minimum_finger_force"]:
            return "bilateral_contact_failed"
        if abs(scene.robot.get_gripper_width()-samples[-1].jaw_width_m)>.014:
            return "closing_width_mismatch"
        monitor.grip=monitor.relative()
    return None


def movement(kind,options):
    with create_environment("benchmark",seed=42) as scene:
        clear_inventory(scene)
        scene.step(180)
        obs=scene_observation(scene)
        table=Tabletop.from_config(scene.config)
        start=scene.robot.get_joint_positions()
        jaw=scene.robot.get_gripper_width()
        with CollisionWorld(obs,table,(),scene.config,options,None,start,observed=False) as world:
            case=fixture(world,kind,"benchmark",0,jaw)
        rack=rack_bodies(scene,case.rack)
        monitor=TrialMonitor(scene,obstacles=tuple(rack.values()))
        policy=Policy()
        if kind=="divider":
            with CollisionWorld(obs,table,(),scene.config,options,None,start,static=case.rack,observed=False) as world:
                ready=build_segment(world,"setup",start,case.start,jaw,jaw,policy,0.,options,49)
            reason=stream(scene,ready,monitor)
            if reason:
                return monitor.result("arm_around_divider",reason)
        # Always plan the measured current state, including after controlled setup.
        start=scene.robot.get_joint_positions()
        jaw=scene.robot.get_gripper_width()
        with CollisionWorld(obs,table,(),scene.config,options,None,start,static=case.rack,observed=False) as world:
            segment=build_segment(world,kind,start,case.goal,jaw,jaw,policy,0.,options,42)
        reason=stream(scene,segment,monitor)
        if not reason and max(abs(a-b) for a,b in zip(scene.robot.get_joint_positions(),case.goal))>.014:
            reason="goal_joint_error"
        return {**monitor.result("arm_around_divider" if kind=="divider" else "arm_open_space",reason),
                "algorithm":segment.search.algorithm,"direct_rejection":segment.search.direct.reasons}


def manipulation(label,env,command,target_id,protected_ids,options):
    with create_environment(env,seed=42) as scene:
        scene.step(180)
        start_obs=scene_observation(scene)
        state=snapshot(scene,start_obs)
        obs=mask_robot(start_obs,state.positions_rad,state.jaw_width_m)
        table=Tabletop.from_config(scene.config)
        objects=observed_objects(obs,table,env,"classical")
        grounded=Grounder().ground(BaselineDecomposer().decompose(command).task,objects,obs.rgbd.frame_id)
        _,occupancy,spatial=solve(obs,objects,table,grounded)
        actions=plan_actions(obs,objects,table,grounded,spatial,scene.config,environment=env,occupancy=occupancy,
                             initial_joints=state.positions_rad)
        motion=motion_from_actions(obs,objects,table,scene.config,occupancy,actions,state,options=options)
        ids=scene.block_ids|scene.asset_ids
        monitor=TrialMonitor(scene,ids[target_id],tuple(ids[k] for k in protected_ids))
        if motion.status!="trajectory_available" or motion.candidate is None:
            return {**monitor.result(label,"planning:"+motion.status),"planning_reasons":motion.reasons}
        goal=motion.candidate.desired_object_pose.position_m
        reason=None
        for segment in motion.segments:
            reason=stream(scene,segment,monitor)
            if reason:
                break
        if not reason:
            scene.step(120)
            if math.dist(monitor.position(ids[target_id]),goal)>.026:
                reason="final_placement_error"
            elif max((math.dist(monitor.position(b),v) for b,v in monitor.original.items()),default=0.)>.006:
                reason="protected_displacement_after_release"
        return {**monitor.result(label,reason,goal),"segments":len(motion.segments),
                "retreat_reached":not reason and motion.segments[-1].name=="release_open_to_retreat"}


def experiment(output=OUTPUT):
    options=settings()
    cases=[lambda:movement("open",options),lambda:movement("divider",options),
        lambda:manipulation("cube_transport_with_protection","benchmark",
                 "Move the blue block right of the green cube without disturbing the red cube","blue",("red",),options),
        lambda:manipulation("package_transport","warehouse","Move the blue object behind the red object","package_blue",(),options),
        lambda:manipulation("cylinder_sorting","warehouse","Place the red object in the sorting region","container_red",(),options)]
    rows=[]
    for run in cases:
        row=run()
        rows.append(row)
        print(row["case"],row["successful"],row["failure"],flush=True)
    results=dict(protocol="Isolated fixed simulator experiments; validated motor references and abort guards; no object attachments",
                 attempts=len(rows),successful=sum(r["successful"] for r in rows),
                 failures=dict(Counter(r["failure"] for r in rows if r["failure"])),trials=rows)
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(results,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    return results
