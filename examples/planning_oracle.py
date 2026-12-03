"""Independent FK and contact checks using an evaluation copy of the true scene."""
import math

import numpy as np
import pybullet as p


class EndpointOracle:
    """Never used by production planning or for physical execution."""

    def __init__(self,scene,fixtures):
        self.scene=scene
        self.client=scene.client_id
        self.robot=scene.robot_id
        self.tool=scene.cartesian.link_index
        self.fixtures=fixtures
        self.joints=scene.robot.arm_joints
        self.fingers=tuple(j.index for j in scene.robot.finger_joints)
        self.seed=scene.robot.get_joint_positions()

    def set(self,angles,width):
        for joint,value in zip(self.joints,angles):
            p.resetJointState(self.robot,joint.index,value,physicsClientId=self.client)
        for index in self.fingers:
            p.resetJointState(self.robot,index,width/2,physicsClientId=self.client)

    def fk_error(self,point,q):
        _,_,_,_,actual,orientation=p.getLinkState(
            self.robot,self.tool,computeForwardKinematics=True,physicsClientId=self.client)
        distance=math.dist(actual,point)
        cosine=min(1.,abs(float(np.dot(q,orientation))))
        return distance,2*math.acos(cosine)

    def contacts(self,target,protected,state,*,allow_fingers=False):
        errors=[]
        # Inspect actual arm meshes except the mounted base and rigid/adjacent joints.
        threshold=.002
        table=self.scene.table_id
        ids={name:item[0] for name,item in self.fixtures.items()}
        for c in p.getClosestPoints(self.robot,self.robot,0.,physicsClientId=self.client):
            a,b=sorted((c[3],c[4]))
            if b-a>1 and (a,b) not in {(6,8),(8,10)} and c[8]<-.0015:
                errors.append("true_self_collision")
        if any(c[3]>=0 and c[8]<-threshold for c in p.getClosestPoints(
                self.robot,table,0.,physicsClientId=self.client)):
            errors.append("true_table_collision")
        for name,body in ids.items():
            distance=.022 if name in protected else 0.
            for c in p.getClosestPoints(self.robot,body,distance,physicsClientId=self.client):
                if name==target and c[3] in self.fingers and (allow_fingers or state!="at_source"):
                    continue
                if c[8] < (distance if name in protected else -threshold):
                    errors.append("true_protected_collision" if name in protected else "true_obstacle_collision:"+name)
        if state=="carrying":
            carried=ids[target]
            for name,body in {"table":table,**ids}.items():
                if name==target:
                    continue
                distance=.022 if name in protected else 0.
                if any(c[8] < (distance if name in protected else -threshold) for c in p.getClosestPoints(
                        carried,body,distance,physicsClientId=self.client)):
                    errors.append("true_carried_collision:"+name)
        return errors

    def check(self,candidate,expected_target,protected,command,destination_expected=None):
        """Audit selected endpoint plans using fixture meshes, actual FK and independent math."""
        body,source,q_source,_=self.fixtures[expected_target]
        records={e.name:e for e in candidate.endpoints}
        errors=[]
        try:
            for waypoint in candidate.waypoints:
                measured=records.get(waypoint.name)
                if measured is None or len(measured.joints_rad)!=7:
                    errors.append("missing_joint_solution")
                    continue
                if any(not j.lower_limit-1e-6<=val<=j.upper_limit+1e-6
                       for j,val in zip(self.joints,measured.joints_rad)):
                    errors.append("hard_joint_limit")
                self.set(measured.joints_rad,waypoint.jaw_width_m)
                position,orientation=self.fk_error(waypoint.pose.position_m,waypoint.pose.orientation_xyzw)
                if position>self.scene.cartesian.position_tolerance+.0002 or orientation>self.scene.cartesian.orientation_tolerance+.002:
                    errors.append("independent_fk_residual")
                if waypoint.carried_pose is None:
                    position,orientation=source,q_source
                else:
                    # Transform actual fixture relative to its estimated grasp frame.
                    planned=waypoint.carried_pose
                    delta=tuple(a-b for a,b in zip(source,candidate.source_object_frame.position_m))
                    position,orientation=p.multiplyTransforms(planned.position_m,planned.orientation_xyzw,delta,q_source)
                p.resetBasePositionAndOrientation(body,position,orientation,physicsClientId=self.client)
                errors.extend(self.contacts(expected_target,protected,waypoint.object_state,
                                           allow_fingers=waypoint.name in {"grasp","close_contact"}))
            initial=candidate.source_object_frame
            rel=candidate.object_to_tcp
            expected,_=p.multiplyTransforms(initial.position_m,initial.orientation_xyzw,rel.position_m,rel.orientation_xyzw)
            grasp=next(w for w in candidate.waypoints if w.name=="grasp")
            if math.dist(expected,grasp.pose.position_m)>2e-5:
                errors.append("grasp_transform")
            if candidate.desired_object_pose is not None:
                goal=candidate.desired_object_pose
                clearance=self.scene.config["grasp"]["release_clearance"]
                pos=(*goal.position_m[:2],goal.position_m[2]+clearance)
                expected,q=p.multiplyTransforms(pos,goal.orientation_xyzw or (0,0,0,1),rel.position_m,rel.orientation_xyzw)
                release=next(w for w in candidate.waypoints if w.name=="release")
                if math.dist(expected,release.pose.position_m)>2e-5 or abs(np.dot(q,release.pose.orientation_xyzw))<.999999:
                    errors.append("release_transform")
                if destination_expected is not None and math.dist(goal.position_m,destination_expected)>.002:
                    errors.append("wrong_controlled_destination")
            elif command in {"move","place"}:
                errors.append("missing_intended_destination")
        finally:
            p.resetBasePositionAndOrientation(body,source,q_source,physicsClientId=self.client)
        return sorted(set(errors))

    def feasible(self,key,geometry,destination,protected,command):
        """Test a separate reference grasp family with unconstrained-seed IK and actual contacts.

        This establishes a demonstrably feasible subset and does not certify infeasibility elsewhere.
        """
        if geometry not in {"upright_cube_fit","upright_cuboid_fit","upright_cylinder_fit","sphere_fit"}:
            return False
        body,point,q_obj,dims=self.fixtures[key]
        if command in {"move","place"} and destination is None:
            return False
        cfg=self.scene.config["grasp"]
        try:
            for axis,width in enumerate((dims[1],dims[0])):
                if geometry in {"sphere_fit","upright_cylinder_fit"}:
                    width=max(dims[:2])
                opening=width+(.017 if geometry=="upright_cube_fit" else .010)
                if opening>.080:
                    continue
                angle=(math.pi,0.,axis*math.pi/2)
                rot=p.getQuaternionFromEuler(angle)
                z=point[2]+(.011 if geometry=="upright_cylinder_fit" else .005)
                pose=(*point[:2],z)
                prefix=[((*point[:2],point[2]+dims[2]/2+.12),opening,"at_source"),(pose,opening,"at_source"),
                        (pose,width,"at_source"),((*point[:2],z+.13),width,"carrying")]
                stages=prefix[:3] if command=="grasp" else prefix
                if destination is not None:
                    delta=z-point[2]+cfg["release_clearance"]
                    high=(*destination[:2],destination[2]+delta+.13)
                    release=(*destination[:2],destination[2]+delta)
                    stages.extend(((high,width,"carrying"),(release,width,"carrying"),(release,opening,"released")))
                self.set(self.seed,opening)
                ok=True
                for step,(tcp,jaw,state) in enumerate(stages):
                    if any(not a<=v<=b for a,v,b in zip(self.scene.cartesian.workspace_min,tcp,self.scene.cartesian.workspace_max)):
                        ok=False
                        break
                    q=p.calculateInverseKinematics(self.robot,self.tool,tcp,rot,maxNumIterations=420,
                                                   residualThreshold=1e-8,physicsClientId=self.client)[:7]
                    if any(not j.lower_limit<=v<=j.upper_limit for v,j in zip(q,self.joints)):
                        ok=False
                        break
                    self.set(q,jaw)
                    error,orient=self.fk_error(tcp,rot)
                    if error>.007 or orient>.022:
                        ok=False
                        break
                    obj=point if state=="at_source" else (tcp[0],tcp[1],tcp[2]-(z-point[2]))
                    p.resetBasePositionAndOrientation(body,obj,q_obj,physicsClientId=self.client)
                    if self.contacts(key,protected,state,allow_fingers=step in {1,2}):
                        ok=False
                        break
                p.resetBasePositionAndOrientation(body,point,q_obj,physicsClientId=self.client)
                if ok:
                    return True
        finally:
            p.resetBasePositionAndOrientation(body,point,q_obj,physicsClientId=self.client)
        return False
