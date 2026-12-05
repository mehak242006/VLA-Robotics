"""Measured motor tracking and tactile verification for one selected object."""
import math
from time import perf_counter_ns

import numpy as np
import pybullet as p

from perception.point_cloud import reconstruct_world
from planning.rrt_connect import interpolate
from planning.transforms import Transform
from .schema import Condition, ExecutionSample


def held_observation(snapshot,target,predicted,minimum_elevation,*,require_mask=False):
    """Use observed payload pixels, even when a tabletop center fit is invalid."""
    frame=snapshot.obs.rgbd
    choices=[]
    for obj in snapshot.objects:
        if target.color and obj.color!=target.color or target.category and obj.category and obj.category!=target.category:
            continue
        d=obj.detection
        if require_mask and (d.mask is None or (target.category and obj.category != target.category)):
            continue
        x0,y0,x1,y1=d.bbox
        z=frame.depth_m[y0:y1,x0:x1]
        valid=frame.calibration.valid_depth(z)
        if d.mask is not None:
            valid&=d.mask
        y,x=np.nonzero(valid)
        if len(x)<12:
            continue
        world=reconstruct_world(frame.calibration,np.column_stack((x+x0,y+y0)),z[y,x])
        center=tuple(map(float,np.median(world,axis=0)))
        distance=math.dist(center,predicted)
        if distance<.072:
            lower=float(np.quantile(world[:,2],.90))-target.dimensions[2]-.008
            choices.append((distance,center,lower,obj.observation_id))
    choices.sort()
    if not choices:
        return Condition("held_visual_elevation","unknown","payload_occluded_or_unlocalized"),None
    if len(choices)>1 and choices[1][0]-choices[0][0]<.015:
        return Condition("held_visual_elevation","unknown","ambiguous_payload"),None
    _,center,lower,_=choices[0]
    return Condition("held_visual_elevation","true" if lower>=minimum_elevation else "unknown",
                     "conservative_visible_surface_lower_bound",lower,.008),center


class Monitor:
    """The only simulator object-contact interface used by production execution."""

    def __init__(self,scene,cfg,limits,result,cancel):
        self.scene=scene
        self.robot=scene.robot
        self.cfg=cfg
        self.limits=limits
        self.result=result
        self.cancel=cancel
        self.start_ns=perf_counter_ns()
        self.start_time=scene.simulation_time
        self.fingers=tuple(j.index for j in self.robot.finger_joints)
        self.max_joint=0.
        self.max_tcp=0.
        self.tick=0
        self.contact_errors=0
        self.held_width=None
        self.contact_centroid=None
        self.relative_visual=None
        self.max_slip=0.
        self.held_samples=0
        self.monitor_ms=0.

    def budget(self):
        if self.cancel():
            return "cancelled"
        if (self.scene.simulation_time-self.start_time>self.limits["max_simulation_s"]
                or (perf_counter_ns()-self.start_ns)/1e9>self.limits["max_wall_s"]):
            return "execution_timeout"
        return None

    def contact(self,center,allow,pose=None):
        """Report forces and measured contact centroids, with no fixture ID matching."""
        pose=pose or self.scene.cartesian.get_pose()
        inverse=Transform(pose.position,pose.orientation).inverse()
        forces={f:0. for f in self.fingers}
        points={f:[] for f in self.fingers}
        illegal=False
        for row in p.getContactPoints(bodyA=self.scene.robot_id,physicsClientId=self.scene.client_id):
            other,link,force=row[2],row[3],row[9]
            if other==self.scene.robot_id or other==self.scene.table_id and link==-1:
                continue
            finger_allowed=(allow and center is not None and other!=self.scene.table_id and link in forces
                            and math.dist(row[6],center)<=self.cfg["contact_center_tolerance_m"])
            if finger_allowed:
                forces[link]+=force
                if force>=.04:
                    points[link].append(inverse.point(row[6]))
            elif force>self.cfg["unintended_force_n"]:
                illegal=True
        centroids=[tuple(map(float,np.mean(points[f],axis=0))) for f in self.fingers if points[f]]
        opposing=len(centroids)==2 and centroids[0][1]*centroids[1][1]<0
        mid=tuple(map(float,np.mean(centroids,axis=0))) if opposing else None
        return tuple(forces.values()),mid,illegal

    def sample(self,segment,command,tcp,center,holding=False):
        t0=perf_counter_ns()
        try:
            reason=self.budget()
            if reason:
                return reason
            q=self.robot.get_joint_positions()
            dq=self.robot.get_joint_velocities()
            pose=self.scene.cartesian.get_pose()
            jaw=self.robot.get_gripper_width()
            if not all(math.isfinite(v) for v in (*q,*dq,*pose.position,*pose.orientation,jaw)):
                return "invalid_controller_state"
            j=max(abs(a-b) for a,b in zip(command,q))
            t=math.dist(tcp,pose.position) if tcp else None
            self.max_joint=max(self.max_joint,j)
            self.max_tcp=max(self.max_tcp,t or 0.)
            if j>self.cfg["max_joint_error_rad"] or t is not None and t>self.cfg["max_tcp_error_m"]:
                return "tracking_error"
            allow=segment in {"pre_grasp_to_grasp","close_gripper","release_open"} or holding
            forces,mid,illegal=self.contact(center,allow,pose)
            self.tick+=1
            if self.tick%self.cfg["control_trace_stride"]==0:
                self.result.trace.append(ExecutionSample(self.scene.simulation_time,segment,command,q,tcp,
                    pose.position,jaw,forces,j,t))
            if illegal:
                self.contact_errors+=1
                return "unintended_contact"
            if holding and segment!="release_open":
                self.held_samples+=1
                if min(forces)<self.cfg["min_retention_force_n"] or mid is None:
                    return "grasp_lost"
                if self.held_width is not None and abs(jaw-self.held_width)>self.cfg["max_aperture_change_m"]:
                    return "aperture_slip"
                if self.contact_centroid is not None:
                    slip=math.dist(mid,self.contact_centroid)
                    self.max_slip=max(self.max_slip,slip)
                    if slip>self.cfg["max_relative_drift_m"]:
                        return "tactile_slip"
            return None
        finally:
            self.monitor_ms+=(perf_counter_ns()-t0)/1e6

    def confirm_grasp(self,target,expected_width,center):
        forces,mid,illegal=self.contact(center,True)
        width=self.robot.get_gripper_width()
        if illegal:
            return Condition("grasp","false","unintended_contact",width)
        if max(forces)<self.cfg["min_retention_force_n"]:
            return Condition("grasp","false","empty_grasp",width)
        if mid is None or min(forces)<self.cfg["min_grip_force_n"]:
            return Condition("grasp","unknown","partial_or_unstable_grasp",width)
        if abs(width-expected_width)>self.cfg["max_aperture_error_m"]:
            return Condition("grasp","unknown","unexpected_aperture",width)
        self.held_width=width
        self.contact_centroid=mid
        return Condition("grasp","true","opposing_tactile_contacts_and_aperture",width)

    def verify_release(self,center,width):
        forces,_,illegal=self.contact(center,True)
        observed=self.robot.get_gripper_width()
        if illegal or max(forces)>.14 or abs(observed-width)>.009:
            return Condition("release","false","contact_or_aperture_guard",observed)
        return Condition("release","true","open_jaw_and_tactile_contact_loss",observed)

    def summary(self):
        return dict(max_joint_error_rad=self.max_joint,max_tcp_error_m=self.max_tcp,unintended_contacts=self.contact_errors,
                    held_samples=self.held_samples,max_tactile_relative_drift_m=self.max_slip,
                    monitor_ms=self.monitor_ms,control_samples=self.tick)


def stream(scene,segment,monitor,center_at,holding,*,interval_hook=None):
    """Send bounded motor references at the simulator rate; hold on any guard."""
    if segment.audit!="passed" or not segment.samples:
        return "trajectory_not_validated"
    joint=scene.robot.get_joint_positions()
    first=segment.samples[0]
    if max(abs(x-y) for x,y in zip(joint,first.positions_rad))>monitor.limits["max_joint_start_error_rad"]:
        return "changed_segment_start"
    if not holding and abs(scene.robot.get_gripper_width()-first.jaw_width_m)>monitor.limits["max_jaw_start_error_m"]:
        return "changed_gripper_start"
    delta=scene.time_step
    next_visual=scene.simulation_time+monitor.cfg["visual_period_s"]
    close=segment.name=="close_gripper"
    release=segment.name=="release_open"
    moving_jaw=abs(first.jaw_width_m-segment.samples[-1].jaw_width_m)>1e-8
    sensed=False
    for a,b in zip(segment.samples,segment.samples[1:]):
        ticks=max(1,math.ceil((b.time_s-a.time_s)/delta))
        for n in range(1,ticks+1):
            reason=monitor.budget()
            if reason:
                return reason
            u=n/ticks
            q=interpolate(a.positions_rad,b.positions_rad,u)
            tcp=interpolate(a.tcp.position_m,b.tcp.position_m,u) if a.tcp and b.tcp else None
            center=center_at(a,b,u)
            scene.robot.command_arm_positions(q)
            if moving_jaw and not sensed:
                width=a.jaw_width_m+(b.jaw_width_m-a.jaw_width_m)*u
                if close:
                    f,_,_=monitor.contact(center,True)
                    sensed=min(f)>=monitor.cfg["min_grip_force_n"]
                if not sensed:
                    scene.robot.command_gripper_width(width)
            scene.step()
            reason=monitor.sample(segment.name,q,tcp,center,holding)
            if reason:
                return reason
            if interval_hook and scene.simulation_time>=next_visual:
                reason=interval_hook(center)
                next_visual=scene.simulation_time+monitor.cfg["visual_period_s"]
                if reason:
                    return reason
    if close and not sensed:
        # A slow, force-limited search below the measured preload width. Stop at
        # bilateral contact, unsafe contact, or the small tactile search bound.
        starting=scene.robot.get_gripper_width()
        for i in range(math.ceil(monitor.cfg["close_wait_s"]/delta)):
            reason=monitor.budget()
            if reason:
                return reason
            center=center_at(segment.samples[-1],segment.samples[-1],1.)
            f,_,_=monitor.contact(center,True)
            if min(f)>=monitor.cfg["min_grip_force_n"]:
                break
            width=max(scene.robot.min_gripper_width,starting-min(.007,.022*(i+1)*delta))
            scene.robot.command_gripper_width(width)
            scene.step()
            reason=monitor.sample(segment.name,segment.goal_rad,segment.samples[-1].tcp.position_m,center,False)
            if reason:
                return reason
    elif not close:
        # Bounded settling brings the measured joints close to the next start.
        for _ in range(math.ceil(monitor.cfg["convergence_s"]/delta)):
            if max(abs(x-y) for x,y in zip(scene.robot.get_joint_positions(),segment.goal_rad))<=.006:
                break
            scene.step()
            last=segment.samples[-1]
            reason=monitor.sample(segment.name,segment.goal_rad,last.tcp.position_m if last.tcp else None,
                                   center_at(last,last,1.),holding and not release)
            if reason:
                return reason
        else:
            return "controller_convergence_timeout"
    return None
