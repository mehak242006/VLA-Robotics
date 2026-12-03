"""Isolated Panda IK, collision meshes and conservative depth-derived obstacle checks."""
from dataclasses import dataclass, replace
import math
from pathlib import Path
from time import perf_counter_ns
import xml.etree.ElementTree as ET

import numpy as np
import pybullet as bullet
import pybullet_data

from perception.point_cloud import reconstruct_world
from simulation.cartesian import InverseKinematicsError, _read_pose, solve_loaded_ik
from simulation.robot import PANDA_URDF
from spatial.geometry import Rect
from .schema import Endpoint, Waypoint
from .transforms import Transform


@dataclass(frozen=True)
class Tool:
    hand_to_tcp: Transform
    finger_extent_m: tuple[float,float,float]
    fingertip_overhang_m: float
    min_width_m: float
    max_width_m: float
    force_n: float
    speed_m_s: float


@dataclass(frozen=True)
class BodyProxy:
    identifier: str
    position: tuple
    dimensions: tuple
    uncertainty: float


def proxy(obj) -> BodyProxy | None:
    if obj.world is not None and obj.dimensions is not None:
        if all(math.isfinite(v) and v>0 for v in obj.dimensions):
            return BodyProxy(obj.observation_id,obj.world,obj.dimensions,obj.uncertainty_m or .010)
    if obj.visible_bounds_world:
        lo,hi=obj.visible_bounds_world
        return BodyProxy(obj.observation_id,tuple((a+b)/2 for a,b in zip(lo,hi)),
                         tuple(max(.008,b-a) for a,b in zip(lo,hi)),.012)
    return None


class DepthGuard:
    """Raw optical returns above the tabletop, with target masks as the only exclusions."""

    def __init__(self, obs, objects, table, occupancy, *, enabled=True):
        self.occupancy=occupancy
        self.points=np.empty((0,3))
        self.claims={}
        if not enabled:
            return
        frame=obs.rgbd
        depths=frame.depth_m[::2,::2]
        row,col=np.nonzero(frame.calibration.valid_depth(depths))
        points=reconstruct_world(frame.calibration,np.column_stack((col*2,row*2)),depths[row,col])
        valid=(points[:,2]>table.height_m+.007) & (points[:,2]<table.height_m+.35)
        self.points=points[valid]
        row,col=row[valid]*2,col[valid]*2
        for obj in objects:
            detection=obj.detection
            if detection.mask is None or not obj.world or not obj.dimensions:
                continue
            x0,y0,x1,y1=detection.bbox
            chosen=np.flatnonzero((col>=x0)&(col<x1)&(row>=y0)&(row<y1))
            chosen=chosen[detection.mask[row[chosen]-y0,col[chosen]-x0]]
            near=np.all(np.abs(self.points[chosen]-obj.world)<=np.asarray(obj.dimensions)/2+.009,axis=1)
            owner=np.zeros(len(self.points),dtype=bool)
            owner[chosen[near]]=True
            self.claims[obj.observation_id]=owner

    def checks(self, lo, hi, excluded: str | None) -> tuple[bool,bool]:
        hits=np.all((self.points>lo)&(self.points<hi),axis=1)
        if excluded is not None and excluded in self.claims:
            hits &= ~self.claims[excluded]
        unknown=False
        if self.occupancy is not None:
            bounds=Rect(lo[0],lo[1],hi[0],hi[1])
            unknown=self.occupancy.classify(bounds,excluded) in {"unknown_occupancy","outside_tabletop"}
        return bool(hits.any()),unknown


class Sandbox:
    """Reuse one DIRECT robot model per observation. No live bodies are edited."""

    def __init__(self, obs, table, objects, configuration: dict, cfg: dict, occupancy,
                 *, initial_joints=None, raw_depth=True):
        self.cfg=cfg
        self.settings=configuration
        self.cart=configuration["cartesian"]
        self.obs=obs
        self.table=table
        self.guard=DepthGuard(obs,objects,table,occupancy,enabled=raw_depth)
        self.ik_ms=0.
        self.collision_ms=0.
        self.initial=tuple(initial_joints if initial_joints is not None else configuration["robot"]["joint_positions"])
        self.client=bullet.connect(bullet.DIRECT)
        if self.client<0:
            raise RuntimeError("Unable to create scratch Panda")
        try:
            bullet.setAdditionalSearchPath(pybullet_data.getDataPath(),physicsClientId=self.client)
            self.body=bullet.loadURDF(PANDA_URDF,basePosition=obs.base.origin,
                                     baseOrientation=self._base_quaternion(),useFixedBase=True,
                                     flags=(bullet.URDF_IGNORE_VISUAL_SHAPES | bullet.URDF_USE_SELF_COLLISION
                                            | bullet.URDF_USE_SELF_COLLISION_EXCLUDE_PARENT),
                                     physicsClientId=self.client)
            info=[bullet.getJointInfo(self.body,j,physicsClientId=self.client)
                  for j in range(bullet.getNumJoints(self.body,physicsClientId=self.client))]
            self.links={i[12].decode():i[0] for i in info}
            self.tcp=self.links["panda_grasptarget"]
            if self.cart["end_effector_link"]!="panda_grasptarget":
                raise ValueError("Planner requires the Panda grasp-target link")
            self.fingers=tuple(i[0] for i in info if i[2]==bullet.JOINT_PRISMATIC)
            moving=sorted((i for i in info if i[3]>=0),key=lambda i:i[3])
            self.dofs=tuple(i[0] for i in moving)
            self.slots=tuple(s for s,i in enumerate(moving) if i[2]==bullet.JOINT_REVOLUTE)
            self.lower,self.upper=(tuple(i[k] for i in moving) for k in (8,9))
            self.tool=self._calibrate(info)
            self.set_state(self.initial,self.tool.max_width_m)
            self.surface=self._box((table.bounds.xmax-table.bounds.xmin,table.bounds.ymax-table.bounds.ymin,.040),
                                   ((table.bounds.xmin+table.bounds.xmax)/2,(table.bounds.ymin+table.bounds.ymax)/2,
                                    table.height_m-.020))
            self.proxies={p.identifier:(p,self._box(
                tuple(v+2*p.uncertainty if i<2 else v+.002 for i,v in enumerate(p.dimensions)),p.position))
                          for obj in objects if (p:=proxy(obj)) is not None}
            self.geometry_by_id={o.observation_id:o.geometry for o in objects}
            self.contact_models={}
            self.cart_body=None
            self.cart_key=None
        except BaseException:
            bullet.disconnect(self.client)
            raise

    def _base_quaternion(self):
        r=np.asarray(self.obs.base.rotation)
        if not np.allclose(r[2],(0.,0.,1.)) or not np.allclose(r[:,2],(0.,0.,1.)):
            raise ValueError("Planning requires an upright Panda mount")
        return bullet.getQuaternionFromEuler((0,0,float(np.arctan2(r[1,0],r[0,0]))))

    def _calibrate(self, info) -> Tool:
        get=lambda link:_read_pose(self.body,link,self.client)
        hand=get(self.links["panda_hand"])
        grasp=get(self.tcp)
        hand_to_tcp=Transform(hand.position,hand.orientation).inverse().compose(
            Transform(grasp.position,grasp.orientation))
        root=Path(pybullet_data.getDataPath())/PANDA_URDF
        urdf=ET.parse(root)
        origin=urdf.find("./joint[@name='panda_grasptarget_hand']/origin")
        expected=tuple(map(float,origin.attrib["xyz"].split()))
        expected_q=bullet.getQuaternionFromEuler(tuple(map(float,origin.attrib["rpy"].split())))
        if not np.allclose(hand_to_tcp.position_m,expected,atol=2e-6) or abs(np.dot(hand_to_tcp.orientation_xyzw,expected_q))<.999999:
            raise RuntimeError("Panda hand/TCP model mismatch")
        finger_origin=urdf.find("./joint[@name='panda_finger_joint1']/origin")
        finger_z=float(finger_origin.attrib["xyz"].split()[2])
        mesh=root.parent/"meshes/collision/finger.obj"
        vertices=np.array([list(map(float,l.split()[1:4])) for l in mesh.read_text().splitlines() if l.startswith("v ")])
        limits=[info[i] for i in self.fingers]
        robot=self.settings["robot"]
        return Tool(Transform(expected,expected_q),tuple(map(float,np.ptp(vertices,axis=0))),
                    float(finger_z+vertices[:,2].max()-expected[2]),2*max(i[8] for i in limits),
                    2*min(*(i[9] for i in limits),robot["gripper_opening_width"]/2),
                    min(robot["gripper_force"],*(i[10] for i in limits)),
                    min(robot["gripper_speed"],*(i[11] for i in limits)))

    def _box(self,dims,p):
        shape=bullet.createCollisionShape(bullet.GEOM_BOX,halfExtents=[v/2 for v in dims],physicsClientId=self.client)
        return bullet.createMultiBody(baseMass=0,baseCollisionShapeIndex=shape,basePosition=p,
                                      physicsClientId=self.client)

    def _nominal_target(self, identifier, proxy_object):
        """Distinguish nominal contact geometry from inflated obstacle envelopes."""
        cached=self.contact_models.get(identifier)
        if cached is not None:
            return cached
        dx,dy,dz=proxy_object.dimensions
        family=self.geometry_by_id[identifier]
        if family in {"sphere_fit","upright_cylinder_fit"}:
            kind=bullet.GEOM_SPHERE if family=="sphere_fit" else bullet.GEOM_CYLINDER
            shape=bullet.createCollisionShape(kind,radius=max(dx,dy)/2,height=dz,physicsClientId=self.client)
            body=bullet.createMultiBody(baseMass=0,baseCollisionShapeIndex=shape,basePosition=proxy_object.position,
                                        physicsClientId=self.client)
        else:
            body=self._box(proxy_object.dimensions,proxy_object.position)
        self.contact_models[identifier]=body
        return body

    def set_state(self,joints,width):
        for slot,val in zip(self.slots,joints):
            bullet.resetJointState(self.body,self.dofs[slot],val,physicsClientId=self.client)
        for index in self.fingers:
            bullet.resetJointState(self.body,index,width/2,physicsClientId=self.client)

    def ik(self, wp: Waypoint, preceding=None) -> Endpoint:
        start=perf_counter_ns()
        p,q=wp.pose.position_m,wp.pose.orientation_xyzw
        try:
            if any(not a<=x<=b for x,a,b in zip(p,self.cart["workspace_min"],self.cart["workspace_max"])):
                return Endpoint(wp.name,ik_status="outside_workspace",failures=("outside_workspace",))
            best=None
            for seed in dict.fromkeys((tuple(preceding or self.initial),self.initial)):
                self.set_state(seed,wp.jaw_width_m)
                rest=tuple(seed)+(wp.jaw_width_m/2,)*2
                try:
                    joints,m,limits=solve_loaded_ik(
                        self.body,self.tcp,self.client,self.dofs,self.slots,self.lower,self.upper,
                        rest,p,q,self.cart["ik_max_iterations"],self.cart["ik_residual_threshold"],
                    )
                except InverseKinematicsError:
                    continue
                margin=min(min(v-self.lower[s],self.upper[s]-v) for v,s in zip(joints,self.slots))
                numeric=m.position_error<=self.cart["position_tolerance"] and (
                    m.orientation_error is not None and m.orientation_error<=self.cart["orientation_tolerance"])
                result=Endpoint(wp.name,joints,m.position_error,m.orientation_error,limits,margin,
                                "feasible" if numeric else "residual_exceeded",
                                failures=() if numeric else ("ik_residual",))
                if numeric:
                    return result
                if best is None or m.position_error+m.orientation_error*.05 < best.position_error_m+best.orientation_error_rad*.05:
                    best=result
            return best or Endpoint(wp.name,ik_status="no_ik_solution",failures=("no_ik_solution",))
        finally:
            self.ik_ms+=(perf_counter_ns()-start)/1e6

    def collision(self, wp: Waypoint, record: Endpoint, target: str, protected: tuple[str,...]) -> Endpoint:
        if record.ik_status!="feasible":
            return record
        start=perf_counter_ns()
        try:
            return self._collision(wp,record,target,protected)
        finally:
            self.collision_ms+=(perf_counter_ns()-start)/1e6

    def _collision(self,wp,record,target,protected):
        opt=self.cfg["validation"]
        client=self.client
        self.set_state(record.joints_rad,wp.jaw_width_m)
        bullet.performCollisionDetection(physicsClientId=client)
        failures=[]
        gap=None
        flange_pair={self.links["panda_link7"],self.links["panda_hand"]}
        if any(c[8] < -opt["self_penetration_m"] and {c[3],c[4]}!=flange_pair
               for c in bullet.getContactPoints(self.body,self.body,physicsClientId=client)):
            failures.append("self_collision")
        contacts=bullet.getClosestPoints(self.body,self.surface,opt["obstacle_clearance_m"],physicsClientId=client)
        if any(c[3]>=0 and c[8]<-opt["table_penetration_m"] for c in contacts):
            failures.append("finger_table_collision" if any(c[3] in self.fingers and c[8]<0 for c in contacts)
                            else "robot_table_collision")
        carried=None
        if wp.carried_pose is not None and target in self.proxies:
            p,_=self.proxies[target]
            if self.cart_key!=target:
                if self.cart_body is not None:
                    bullet.removeBody(self.cart_body,physicsClientId=client)
                dims=tuple(v+2*p.uncertainty if i<2 else v for i,v in enumerate(p.dimensions))
                self.cart_body=self._box(dims,wp.carried_pose.position_m)
                self.cart_key=target
            carried=self.cart_body
            bullet.resetBasePositionAndOrientation(carried,wp.carried_pose.position_m,
                                                    wp.carried_pose.orientation_xyzw,physicsClientId=client)
            if any(c[8]<-opt["table_penetration_m"] for c in bullet.getClosestPoints(
                    carried,self.surface,0.,physicsClientId=client)):
                failures.append("carried_object_table_collision")
        for key,(obstacle,body) in self.proxies.items():
            if key==target and wp.object_state!="at_source":
                continue
            if key==target:
                body=self._nominal_target(key,obstacle)
            limit=opt["protected_clearance_m"] if key in protected else opt["obstacle_clearance_m"]
            for item in (self.body,carried):
                if item is None:
                    continue
                near=bullet.getClosestPoints(item,body,limit,physicsClientId=client)
                for c in near:
                    if key==target and c[3] in self.fingers and wp.name in {"grasp","close_contact"}:
                        if c[8] < -opt["contact_penetration_m"]:
                            failures.append("excess_target_interference")
                        continue
                    if c[8]<limit:
                        failures.append("protected_object_clearance" if key in protected else
                                        "carried_object_collision" if item==carried else "robot_obstacle_collision")
                    gap=c[8] if gap is None else min(gap,c[8])
        if wp.object_state=="released" and wp.carried_pose is not None and self.cart_body is not None:
            # Release-open/retreat waypoints check against the newly supported object proxy.
            contact=bullet.getClosestPoints(self.body,self.cart_body,0.,physicsClientId=client)
            if any(c[3] not in self.fingers or c[8]<-opt["contact_penetration_m"] for c in contact):
                failures.append("release_object_interference")
        unknown=False
        segments=[bullet.getAABB(self.body,link,physicsClientId=client) for link in self.fingers]
        if carried is not None:
            segments.append(bullet.getAABB(carried,physicsClientId=client))
        for lo,hi in segments:
            if lo[2]>self.table.height_m+opt["depth_guard_height_m"]:
                continue
            occupied,unobserved=self.guard.checks(lo,hi,target)
            unknown |= unobserved
            if occupied:
                failures.append("raw_depth_obstacle")
        reasons=tuple(dict.fromkeys(failures))
        return replace(record,failures=reasons,collision_status=("rejected" if reasons else
                       "conditional_unknown_depth" if unknown else "passed"),minimum_obstacle_gap_m=gap,
                       unknown_depth=unknown)

    def __enter__(self):
        return self

    def __exit__(self,*args):
        bullet.disconnect(self.client)
