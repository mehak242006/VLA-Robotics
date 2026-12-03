"""Collision states backed by an isolated Panda, observed proxies and FK."""
from dataclasses import dataclass
from time import perf_counter_ns
import math

import numpy as np
import pybullet as p

from simulation.cartesian import _read_pose
from .grasp import settings as grasp_settings
from .motion_schema import Contact, StateCheck
from .rrt_connect import Space, minimum
from .transforms import Transform
from .validation import Sandbox


def angle(a,b):
    return 2*math.acos(min(1.,abs(float(np.dot(a,b)))))


@dataclass(frozen=True)
class Policy:
    phase: str = "transit"
    target: str | None = None
    protected: tuple[str,...] = ()
    protected_clearance_m: float = .024
    object_to_tcp: Transform | None = None
    static_object: Transform | None = None
    orientation: tuple | None = None
    max_orientation_rad: float | None = None
    tube: tuple[tuple,tuple] | None = None
    allow_target_fingers: bool = False
    path_orientation: tuple | None = None


class CollisionWorld(Sandbox):
    """Phase 7A model reused for arbitrary configurations in a scratch client."""

    def __init__(self,obs,table,objects,configuration,options,occupancy,start,*,static=(),observed=True):
        super().__init__(obs,table,objects,configuration,grasp_settings(),occupancy,
                         initial_joints=start if len(start)==7 and all(math.isfinite(v) for v in start) else None,
                         raw_depth=observed)
        info=[p.getJointInfo(self.body,self.dofs[i],physicsClientId=self.client) for i in self.slots]
        joint=options["joints"]
        self.space=Space(tuple(v[8] for v in info),tuple(v[9] for v in info),tuple(joint["weights"]),
                         tuple(min(v[11],configuration["robot"]["joint_speed"])*joint["velocity_scale"] for v in info),
                         tuple(joint["acceleration_rad_s2"]),joint["margin_rad"])
        self.efforts=tuple(v[10] for v in info)
        self.names={i:name for name,i in self.links.items()}
        self.names[-1]="mount"
        self.floor=self._box((8.,8.,.04),(0.,0.,-.020))
        self.static={name:self._box(dims,center) for name,center,dims in static}
        self.options=options
        self.probe=.045
        self.checks=0
        self._payloads={}
        self._cache={}
        self.observed=observed

    def _payload(self,target):
        if target not in self._payloads:
            obj,_=self.proxies[target]
            dims=tuple(v+2*obj.uncertainty if i<2 else v for i,v in enumerate(obj.dimensions))
            self._payloads[target]=self._box(dims,obj.position)
        return self._payloads[target]

    def check(self,q,jaw,policy=Policy(),*,fresh=False):
        """Report violations and censored minimum distances within the query radius."""
        key=(q,round(jaw,9),policy)
        if not fresh and key in self._cache:
            return self._cache[key]
        start=perf_counter_ns()
        result=self._check(q,jaw,policy)
        self.collision_ms+=(perf_counter_ns()-start)/1e6
        self.checks+=1
        if not fresh:
            if len(self._cache)>16000:
                self._cache.clear()
            self._cache[key]=result
        return result

    def _check(self,q,jaw,policy):
        if not self.space.valid(q):
            return StateCheck(False,("joint_limit_or_nonfinite",))
        if not math.isfinite(jaw) or not self.tool.min_width_m-1e-8<=jaw<=self.tool.max_width_m+1e-8:
            return StateCheck(False,("invalid_jaw_width",))
        client=self.client
        self.set_state(q,jaw)
        state=_read_pose(self.body,self.tcp,client)
        tcp=Transform(state.position,state.orientation)
        contacts=[]
        all_gaps=[]
        protected=[]
        carried_gaps=[]
        name=self.names.get
        cfg=self.cfg["validation"]
        def fail(kind,link,obstacle,gap):
            contacts.append(Contact(kind,link,obstacle,float(gap)))

        if policy.tube is not None:
            a,b=map(np.asarray,policy.tube)
            c=np.asarray(tcp.position_m)
            line=b-a
            t=np.clip(np.dot(c-a,line)/max(np.dot(line,line),1e-11),0.,1.)
            error=np.linalg.norm(c-(a+line*t))
            if error>self.options["edges"]["local_tube_m"]:
                fail("local_cartesian_corridor","tcp","mandatory_approach",-error)
        if policy.path_orientation is not None and angle(tcp.orientation_xyzw,policy.path_orientation)>self.options["edges"]["local_angle_rad"]:
            fail("local_orientation","tcp","mandatory_approach",0.)

        # Attached for collision modeling only. A released pose is a prediction.
        payload,nominal,object_pose=None,None,None
        if policy.phase=="carrying":
            if not policy.object_to_tcp or policy.target not in self.proxies:
                return StateCheck(False,("missing_carried_geometry",),tcp=tcp)
            object_pose=tcp.compose(policy.object_to_tcp.inverse())
        elif policy.phase in {"release_open","released"}:
            if policy.static_object is None or policy.target not in self.proxies:
                return StateCheck(False,("missing_released_geometry",),tcp=tcp)
            object_pose=policy.static_object
        if object_pose:
            obj,_=self.proxies[policy.target]
            nominal=self._nominal_target(policy.target,obj)
            payload=self._payload(policy.target)
            for item in (nominal,payload):
                p.resetBasePositionAndOrientation(item,object_pose.position_m,object_pose.orientation_xyzw,physicsClientId=client)
            if policy.orientation is not None and angle(object_pose.orientation_xyzw,policy.orientation)>policy.max_orientation_rad:
                fail("carried_orientation","payload",policy.target,0.)

        p.performCollisionDetection(physicsClientId=client)
        flange={self.links["panda_link7"],self.links["panda_hand"]}
        for c in p.getContactPoints(self.body,self.body,physicsClientId=client):
            if c[8]<-cfg["self_penetration_m"] and {c[3],c[4]}!=flange:
                fail("self_collision",name(c[3]),name(c[4]),c[8])

        bodies={"table":self.surface,"floor":self.floor,**self.static,
                **{key:pair[1] for key,pair in self.proxies.items()}}
        target=policy.target
        if target in self.proxies:
            if object_pose is not None:
                del bodies[target]
            else:
                model=self._nominal_target(target,self.proxies[target][0])
                pos=self.proxies[target][0].position
                p.resetBasePositionAndOrientation(model,pos,(0.,0.,0.,1.),physicsClientId=client)
                bodies[target]=model

        for label,body in bodies.items():
            is_protected=label in policy.protected
            minimum_gap=policy.protected_clearance_m if is_protected else (
                -cfg["table_penetration_m"] if label in {"table","floor"} else cfg["obstacle_clearance_m"])
            for c in p.getClosestPoints(self.body,body,self.probe,physicsClientId=client):
                link,distance=c[3],c[8]
                if label=="table" and link==-1:
                    continue
                if label==target and policy.allow_target_fingers and link in self.fingers:
                    if distance < -cfg["contact_penetration_m"]:
                        fail("target_finger_interference",name(link),label,distance)
                    continue
                all_gaps.append(distance)
                if is_protected:
                    protected.append(distance)
                if distance<minimum_gap:
                    kind=("protected_clearance" if is_protected else "finger_table_collision"
                          if label=="table" and link in self.fingers else "table_collision" if label=="table"
                          else "finger_obstacle_collision" if link in self.fingers else "robot_obstacle_collision")
                    fail(kind,name(link),label,distance)
            if payload is not None:
                for c in p.getClosestPoints(payload,body,self.probe,physicsClientId=client):
                    d=c[8]
                    all_gaps.append(d)
                    carried_gaps.append(d)
                    if is_protected:
                        protected.append(d)
                    if d<minimum_gap:
                        fail("carried_protected_clearance" if is_protected else
                             "carried_table_collision" if label=="table" else "carried_obstacle_collision","payload",label,d)

        if nominal is not None:
            for c in p.getClosestPoints(self.body,nominal,0.,physicsClientId=client):
                pad_allowed=policy.phase in {"carrying","release_open"} and c[3] in self.fingers
                if c[8]<(-cfg["contact_penetration_m"] if pad_allowed else -cfg["table_penetration_m"]):
                    fail("carried_robot_collision" if policy.phase=="carrying" else "placed_robot_collision",
                         name(c[3]),target,c[8])

        unknown=False
        if self.observed:
            links=[*self.fingers,self.links["panda_hand"],self.links["panda_link7"]]
            shapes=[(self.body,index,name(index)) for index in links]
            if payload is not None:
                shapes.append((payload,-1,"payload"))
            for body,index,label in shapes:
                lo,hi=p.getAABB(body,index,physicsClientId=client)
                if lo[2]>self.table.height_m+.20:
                    continue
                exclude=target if object_pose is not None or policy.allow_target_fingers else None
                hit,unseen=self.guard.checks(lo,hi,exclude)
                unknown|=unseen
                if hit:
                    fail("raw_depth_collision",label,"depth_returns",0.)
        reasons=tuple(sorted({c.kind for c in contacts}))
        return StateCheck(not reasons,reasons,min(all_gaps,default=self.probe),
                          min(protected,default=self.probe) if policy.protected else None,
                          min(carried_gaps,default=self.probe) if payload is not None else None,
                          unknown,tuple(dict.fromkeys(contacts)),tcp,object_pose)
