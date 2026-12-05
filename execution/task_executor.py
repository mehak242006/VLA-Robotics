"""Closed-loop, single-object simulation execution."""
from dataclasses import asdict,replace
from hashlib import sha256
from pathlib import Path
from time import perf_counter_ns
import math
import tomllib

from grounding.grounder import Grounder
from language.baseline_decomposer import BaselineDecomposer
from planning.action_planner import plan_actions
from planning.motion_planner import motion_from_actions,validate_sequence
from planning.motion_schema import RobotState
from planning.rrt_connect import interpolate,settings as motion_settings
from planning.transforms import Transform
from spatial.geometry import Tabletop
from spatial.geometry import settings as spatial_settings
from spatial.relationships import DIRECTION
from spatial.reasoner import solve
from .observation import ObservationManager,associate,depth_change
from .runtime import Monitor,held_observation,stream
from .schema import Condition,Recovery,Result
from .state_machine import StateMachine
from .verification import check_protected,placement,verified

RECOVERABLE={"scene_changed","empty_grasp","target_temporarily_lost","stale_observation",
             "invalidated_robot_state","unknown_depth","object_not_found","placement_not_verified","tracking_error"}
APPROACH={"open_gripper","current_to_pre_grasp","pre_grasp_to_grasp"}
LIFT={"close_contact_to_lift"}
TRANSPORT={"lift_to_transport_endpoint","transport_endpoint_to_pre_release","pre_release_to_release"}


def settings():
    path=Path(__file__).resolve().parents[1]/"configs/execution.toml"
    return tomllib.loads(path.read_text())


def indexes(objects):
    return {o.observation_id:o for o in objects}


class TaskExecutor:
    """Execute one task in an already connected simulation scene."""

    def __init__(self,scene,*,language=None,perception="classical",grounding="deterministic",
                 detector=None,clip=None,config=None,recovery=True,cancel=None,callback=None,intervention=None,
                 backends=None):
        self.scene=scene
        self.table=Tabletop.from_config(scene.config)
        self.language=language or BaselineDecomposer()
        self.grounder=Grounder(grounding,clip if grounding!="deterministic" else None)
        self.config=config or settings()
        self.motion_opts=motion_settings()|self.config["planning"]
        self.observer=ObservationManager(scene,self.table,perception,detector,clip)
        self.recovery_enabled=recovery
        self.cancel=cancel or (lambda:False)
        self.callback=callback
        self.intervention=intervention
        self.backends=backends or {"language":"baseline" if language is None else type(language).__name__,
                                   "perception":perception,"grounding":grounding}
        self.holding=False
        self.released=False
        self.first_failure=None
        self.snapshots=[]
        self.bound_signature=None
        self.protected_baseline=None
        self.rejected_orientation=None
        self.current_target=None

    def run(self,instruction,*,plan_only=False,authored_task=None,controlled_observer=None):
        """A controlled observation adapter is explicit and only used by evaluation."""
        self.controlled_observer=controlled_observer
        stamp=perf_counter_ns()
        original_time=self.scene.simulation_time
        digest=sha256(f"{self.scene.spec.identifier}|{self.scene.seed}|{instruction}".encode()).hexdigest()[:16]
        result=Result(digest,instruction,self.scene.spec.identifier,self.scene.seed,self.backends.copy())
        self.result=result
        self.sm=StateMachine(lambda:self.scene.simulation_time,result.events,self.callback)
        self.monitor=Monitor(self.scene,self.config["monitor"],self.config["limits"],result,self.cancel)
        self.sm.transition("interpreting_instruction")
        t=perf_counter_ns()
        task=authored_task if authored_task is not None else self.language.decompose(instruction).task
        result.durations_ms["language"]=(perf_counter_ns()-t)/1e6
        result.symbolic_task=task
        self.sm.emit("instruction_interpreted",task.status)
        if len(task.steps)>1 or any(s.targets.quantifier!="single" for s in task.steps):
            status,reason="unsupported_task","phase9_orchestration_pending"
        elif task.status=="ambiguous":
            status,reason="requires_clarification","ambiguous_language"
        elif task.status!="success" or not task.steps:
            status,reason="unsupported_task",task.status
        elif task.steps[0].command.action not in {"pick","lift","grasp","move","place"}:
            status,reason="unsupported_task","unsupported_action"
        else:
            limits=self.config["limits"]
            grasp_retries=replans=0
            alternate=False
            status,reason="failed","not_started"
            for number in range(limits["max_attempts"]):
                result.attempts=number+1
                attempt_start=perf_counter_ns()
                try:
                    status,reason=self._attempt(task,alternate,plan_only)
                except Exception as exc:
                    status,reason="safely_stopped" if result.motors_started else "failed","backend_or_controller_error"
                    self.sm.emit(reason,type(exc).__name__,"error",detail=str(exc))
                if result.recovery and result.recovery[-1].elapsed_ms==0.:
                    result.recovery[-1]=replace(result.recovery[-1],elapsed_ms=(perf_counter_ns()-attempt_start)/1e6)
                if status in {"completed","already_satisfied","plan_only","cancelled"}:
                    break
                if self.first_failure is None:
                    self.first_failure=reason
                if (not self.recovery_enabled or reason not in RECOVERABLE or self.holding
                    or reason=="placement_not_verified" and task.steps[0].command.direction is not None
                    or self.sm.state in {"closing_gripper","executing_lift","executing_transport","executing_release","executing_retreat"}
                    or self.monitor.budget()):
                    break
                is_grasp=reason=="empty_grasp"
                grasp_retries+=int(is_grasp)
                replans+=int(not is_grasp)
                recovery_seconds=sum(r.elapsed_ms for r in result.recovery)/1000
                if (number+1>=limits["max_attempts"] or grasp_retries>limits["max_grasp_retries"]
                    or replans>limits["max_replans"] or recovery_seconds>=limits["max_recovery_s"]):
                    status,reason="retry_budget_exhausted",reason
                    break
                self._hold()
                self.released=False
                alternate=reason in {"unknown_depth","target_temporarily_lost","object_not_found","empty_grasp"} and not alternate
                policy="alternate_calibrated_view" if alternate else "fresh_observation_and_changed_plan"
                result.recovery.append(Recovery(reason,policy,number+2,self.scene.simulation_time))
                self.sm.transition("recovering",reason)
                self.sm.emit("recovery_started",reason,policy=policy)
                self.sm.transition("replanning",policy)
        if self.sm.state!=status:
            self.sm.transition(status,reason)
        if status not in {"completed","already_satisfied","plan_only"}:
            if result.motors_started:
                self._hold()
                self.sm.emit("safety_stop",reason,"warning",holding=self.holding)
                if self.holding and self.recovery_enabled and not self.monitor.budget():
                    try:
                        self._diagnose_payload_hold()
                    except Exception as exc:
                        self.sm.emit("payload_hold_observation_failed", type(exc).__name__, "warning")
            else:
                self.sm.emit("task_rejected",reason,"warning")
        result.status,result.reason=status,reason
        result.elapsed_sim_s=self.scene.simulation_time-original_time
        result.elapsed_wall_ms=(perf_counter_ns()-stamp)/1e6
        last=self.snapshots[-1] if self.snapshots else None
        result.final_robot=RobotState(self.scene.robot.get_joint_positions(),self.scene.robot.get_joint_velocities(),
                                      self.scene.robot.get_gripper_width(),last.robot.scene_id if last else "",
                                      last.robot.frame_id if last else -1,self.scene.simulation_time)
        if result.final is None and last:
            result.final=last.summary()
        result.monitoring.update(self.monitor.summary()|{"first_failure":self.first_failure,"observations":self.observer.count})
        result.durations_ms["perception"]=self.observer.elapsed_ms
        self.sm.emit("task_completed" if status in {"completed","already_satisfied"} else "task_ended",reason)
        return result

    def _hold(self):
        if self.result.motors_started:
            q=self.scene.robot.get_joint_positions()
            if all(math.isfinite(x) for x in q):
                self.scene.robot.command_arm_positions(q)

    def _diagnose_payload_hold(self):
        """Check the stopped payload before considering any future recovery motion."""
        candidate = self.result.motion.candidate
        tool_pose = self.scene.cartesian.get_pose()
        predicted = Transform(tool_pose.position, tool_pose.orientation).compose(candidate.object_to_tcp.inverse())
        forces, centroid, illegal = self.monitor.contact(predicted.position_m, True)
        verification = "unknown"
        reason = "retention_unconfirmed"
        if illegal:
            reason = "hold_unintended_contact"
        elif min(forces) < self.config["monitor"]["min_retention_force_n"]:
            reason = "hold_contact_lost"
        elif centroid is not None:
            shot = self._capture()
            if not shot.obs.error() and not self.monitor.budget():
                minimum = self.table.height_m + self.config["verification"]["minimum_lift_m"]
                observed, _ = held_observation(shot, self.current_target, predicted.position_m, minimum)
                verification, reason = observed.value, observed.reason
        self.sm.emit("payload_hold_assessed", reason, "info", verification=verification,
                     pad_force_n=forces, motion_authorized=False)

    def _capture(self,alternate=False,*,controlled=False):
        self._invoke("before_observation")
        shot=self.observer.capture(alternate)
        if controlled and self.controlled_observer:
            shot=replace(shot,objects=tuple(self.controlled_observer(shot)))
        self.snapshots.append(shot)
        self.sm.observation_id=shot.robot.scene_id
        self.sm.emit("observation_captured",viewpoint=shot.camera_kind,objects=len(shot.objects))
        return shot

    def _invoke(self,stage):
        if self.intervention:
            self.intervention(stage,self)

    def _attempt(self,task,alternate,plan_only):
        result=self.result
        ver=self.config["verification"]
        caps=self.config["limits"]
        budget=self.monitor.budget()
        if budget:
            return ("cancelled" if budget=="cancelled" else "failed",budget)
        begin=perf_counter_ns()
        self.sm.transition("observing_scene")
        shot=self._capture(alternate,controlled=True)
        if result.initial is None:
            result.initial=shot.summary()
        error=shot.obs.error()
        if error:
            return "insufficient_scene_information",error
        self.sm.transition("grounding_instruction")
        start=perf_counter_ns()
        grounded=self.grounder.ground(task,shot.objects,shot.robot.frame_id)
        result.durations_ms["grounding"]=result.durations_ms.get("grounding",0.)+(perf_counter_ns()-start)/1e6
        result.grounding=grounded
        if grounded.status.startswith("ambiguous"):
            return "requires_clarification",grounded.status
        if grounded.status!="success" or not grounded.steps or not grounded.steps[0].targets:
            return "failed",grounded.status
        lookup=indexes(shot.objects)
        g=grounded.steps[0]
        target_ids=tuple(i for m in g.targets for i in m.ids)
        if len(target_ids)!=1 or target_ids[0] not in lookup:
            return "requires_clarification","unbound_target"
        target=lookup[target_ids[0]]
        self.current_target=target
        if self.bound_signature is None:
            self.bound_signature=target
        elif (target.color and self.bound_signature.color and target.color!=self.bound_signature.color
                or target.category and self.bound_signature.category and target.category!=self.bound_signature.category):
            return "requires_clarification","recovery_target_identity_changed"
        else:
            original=associate(self.bound_signature,shot.objects,ver,gate=.15)
            if original.matched is None or original.matched.observation_id!=target.observation_id:
                return "requires_clarification","recovery_target_identity_unconfirmed"
        references=tuple(lookup[i] for m in g.references for i in m.ids)
        protected=tuple(lookup[i] for m in (*grounded.global_constraints,*g.constraints) for i in m.ids)
        if any(obj.world is None or obj.dimensions is None for obj in (target,*protected)):
            return "insufficient_scene_information","insufficient_geometry"
        if self.protected_baseline is None:
            self.protected_baseline=protected
        else:
            checks=check_protected(self.protected_baseline,shot.objects,ver)
            if any(c.value!="true" for c in checks):
                return "safely_stopped","protected_object_changed_or_unconfirmed"
            protected=self.protected_baseline
        self.sm.emit("target_grounded",target=target.observation_id,protected=[o.observation_id for o in protected])
        self.sm.transition("reasoning_about_goal")
        spatial_options=spatial_settings()
        extra=spatial_options["goals"]["extra_clearances_m"]
        spatial_options["goals"]["extra_clearances_m"]=sorted({*extra,.008,.017})
        graph,occupancy,spatial=solve(shot.obs,shot.objects,self.table,grounded,cfg=spatial_options)
        result.initial.setdefault("scene_graph",None)
        if graph is not None and result.initial["scene_graph"] is None:
            result.initial["scene_graph"]=asdict(graph)
        goal=spatial.steps[0].goal if spatial.steps else None
        result.goal=goal
        if goal and goal.references and spatial.status=="candidate_available":
            step=spatial.steps[0]
            def reserve(candidate):
                if goal.relation not in DIRECTION:
                    return candidate.clearance_m
                axis,sign=DIRECTION[goal.relation]
                if not references or references[0].dimensions is None:
                    return None
                ref=references[0]
                pose=candidate.world_pose.position_m if goal.frame=="world" else candidate.base_pose.position_m
                anchor=ref.world if goal.frame=="world" else ref.base
                return (sign*(pose[axis]-anchor[axis])-(target.dimensions[axis]+ref.dimensions[axis])/2
                        -(target.uncertainty_m or .007)-(ref.uncertainty_m or .007))
            options=tuple(c for c in step.candidates if not c.reasons and c.clearance_m is not None
                          and (gap:=reserve(c)) is not None and gap>=goal.clearance_m+.006)
            if options:
                spatial=replace(spatial,steps=(replace(step,selected=options[0],candidates=options),))
        if spatial.status=="already_satisfied" and goal and task.steps[0].command.action in {"move","place"}:
            fresh=self._capture(alternate)
            conditions,_=placement(goal,target,references,protected,fresh.objects,target.world,self.table,ver)
            result.verification=conditions
            result.final=fresh.summary()
            return ("already_satisfied","fresh_observed_goal") if verified(conditions) else ("verification_unknown","initial_goal_unconfirmed")
        if self.monitor.budget():
            reason=self.monitor.budget()
            return ("cancelled" if reason=="cancelled" else "failed",reason)
        self.sm.transition("planning_grasp")
        grasp=plan_actions(shot.obs,shot.objects,self.table,grounded,spatial,self.scene.config,
                           environment=self.scene.spec.identifier,occupancy=occupancy,initial_joints=shot.robot.positions_rad,
                           raised_cylinder_fallback=True)
        if not grasp.steps or not grasp.steps[0].selected_id:
            return "failed",grasp.status
        if self.rejected_orientation is not None:
            step=grasp.steps[0]
            alternatives=tuple(c for c in step.candidates if not c.rejections
                               and abs(sum(a*b for a,b in zip(c.orientation_xyzw,self.rejected_orientation)))<.98)
            if not alternatives:
                return "failed","no_alternative_grasp_orientation"
            grasp=replace(grasp,steps=(replace(step,candidates=alternatives,selected_id=alternatives[0].candidate_id),))
        self.sm.transition("planning_motion")
        motion=motion_from_actions(shot.obs,shot.objects,self.table,self.scene.config,occupancy,grasp,shot.robot,
                                   seed=self.scene.seed+result.attempts-1,options=self.motion_opts)
        result.motion=motion
        result.durations_ms["planning"]=result.durations_ms.get("planning",0.)+(perf_counter_ns()-start)/1e6
        self.sm.plan_id=f"{result.task_id}-{result.attempts}"
        self.sm.emit("trajectory_generated",motion.status,segments=len(motion.segments))
        if result.recovery:
            old=result.recovery[-1]
            result.recovery[-1]=replace(old,elapsed_ms=(perf_counter_ns()-begin)/1e6)
        if motion.status!="trajectory_available":
            if motion.status=="trajectory_conditional_unknown":
                self.sm.emit("unknown_depth_rejected",severity="warning")
                return "insufficient_scene_information","unknown_depth"
            return "failed",motion.status
        self.sm.transition("validating_plan")
        self._invoke("before_preflight")
        fresh=self._capture(alternate)
        reason=self._preflight(shot,fresh,motion,target,references,protected)
        if reason:
            self.sm.emit("plan_invalidated",reason,"warning")
            return ("cancelled" if reason=="cancelled" else "safely_stopped"),reason
        self.sm.emit("trajectory_validated")
        if plan_only:
            return "plan_only","validated_without_execution"
        if result.recovery:
            self.sm.emit("recovery_plan_validated")
        result.motors_started=True
        self.sm.transition("executing_approach")
        self.sm.emit("execution_started")
        return self._execute(motion,target,references,protected,goal,fresh,alternate)

    def _preflight(self,before,after,motion,target,references,protected):
        limits=self.config["limits"]
        if (after.obs.error() or after.obs.calibration_id!=before.obs.calibration_id
                or after.robot.timestamp_s-before.robot.timestamp_s>limits["max_observation_age_s"]):
            return "stale_observation"
        if max(abs(a-b) for a,b in zip(after.robot.positions_rad,before.robot.positions_rad))>limits["max_joint_start_error_rad"]:
            return "invalidated_robot_state"
        if abs(after.robot.jaw_width_m-before.robot.jaw_width_m)>limits["max_jaw_start_error_m"]:
            return "invalidated_robot_state"
        if (not motion.segments or any(s.audit!="passed" for s in motion.segments)
                or validate_sequence(motion.segments)):
            return "invalidated_trajectory"
        ver=self.config["verification"]
        bindings = [("target", target), *(("reference", obj) for obj in references),
                    *(("protected", obj) for obj in protected)]
        for role, base in bindings:
            found=associate(base,after.objects,ver,gate=.12)
            self.sm.emit("preflight_association", found.status, role=role,
                         previous_id=base.observation_id, candidate_ids=found.candidate_ids,
                         displacement_m=found.distance_m)
            if found.status=="ambiguous":
                return "ambiguous_identity"
            if found.matched is None:
                return "protected_object_unconfirmed" if role=="protected" else "target_temporarily_lost"
            if found.distance_m>max(.013,(base.uncertainty_m or .005)+(found.matched.uncertainty_m or .005)):
                return "protected_object_changed" if role=="protected" else "scene_changed"
        mc=self.config["monitor"]
        if depth_change(before,after,mc["intrusion_depth_m"])>mc["intrusion_pixels"]:
            return "scene_changed"
        return self.monitor.budget()

    def _execute(self,motion,target,references,protected,goal,baseline,alternate):
        result=self.result
        candidate=motion.candidate
        final_goal=candidate.desired_object_pose.position_m if candidate.desired_object_pose else None
        ver=self.config["verification"]
        mc=self.config["monitor"]
        expected_top=self.table.height_m+ver["minimum_lift_m"]
        def live_prediction():
            pose=self.scene.cartesian.get_pose()
            return Transform(pose.position,pose.orientation).compose(candidate.object_to_tcp.inverse())
        def observation_guard(center,remaining,measure_payload):
            shot=self._capture(alternate)
            if shot.obs.error():
                return "stale_observation"
            conditions=check_protected(protected,shot.objects,ver)
            if any(c.value=="false" for c in conditions):
                return "protected_object_changed"
            ignored=[(target.world,math.hypot(*target.dimensions)/2+.018)]
            if center:
                ignored.append((center,math.hypot(*target.dimensions)/2+.022))
            if depth_change(baseline,shot,mc["intrusion_depth_m"],ignore_world=ignored,corridor=remaining)>mc["intrusion_pixels"]:
                self.sm.emit("obstacle_detected","new_nearer_depth_return","warning")
                return "scene_changed"
            if measure_payload and center:
                condition,observed=held_observation(shot,target,center,expected_top)
                self.sm.emit("payload_observation",condition.reason,verification=condition.value)
                if condition.reason=="ambiguous_payload":
                    return "ambiguous_identity"
                if observed is not None:
                    pose=self.scene.cartesian.get_pose()
                    local=Transform(pose.position,pose.orientation).inverse().point(observed)
                    if self.monitor.relative_visual is None:
                        self.monitor.relative_visual=local
                    elif math.dist(local,self.monitor.relative_visual)>.042:
                        return "visual_payload_slip"
            return None
        for segment in motion.segments:
            name=segment.name
            self._invoke("before_"+name)
            if name=="pre_grasp_to_grasp":
                latest=self._capture(alternate)
                associated=associate(target,latest.objects,ver,gate=.065)
                if associated.status=="ambiguous":
                    return "requires_clarification","ambiguous_identity"
                if associated.matched is None:
                    return "safely_stopped","target_temporarily_lost"
                if associated.distance_m>.014:
                    return "safely_stopped","scene_changed"
                p=tuple(sample.tcp.position_m for sample in segment.samples[::5] if sample.tcp)
                if depth_change(baseline,latest,mc["intrusion_depth_m"],
                                ignore_world=((target.world,math.hypot(*target.dimensions)/2+.015),),
                                corridor=p)>mc["intrusion_pixels"]:
                    return "safely_stopped","scene_changed"
            if name=="close_gripper":
                self.sm.transition("closing_gripper")
            elif name in LIFT:
                self.sm.transition("executing_lift")
            elif name in TRANSPORT and self.sm.state!="executing_transport":
                self.sm.transition("executing_transport")
            elif name=="release_open":
                self.sm.transition("executing_release")
            elif name=="release_open_to_retreat":
                self.sm.transition("executing_retreat")
            self.sm.emit("motion_segment_started",name)
            def center_at(a,b,u):
                if segment.phase=="carrying":
                    return live_prediction().position_m
                if segment.phase in {"release_open","released"} and a.object_pose:
                    return a.object_pose.position_m
                return target.world
            points=tuple(s.tcp.position_m for s in segment.samples[::max(1,len(segment.samples)//12)] if s.tcp)
            hook=(lambda center:observation_guard(center,points,self.holding)) if segment.phase=="carrying" else None
            failure=stream(self.scene,segment,self.monitor,center_at,self.holding,interval_hook=hook)
            if failure:
                self.sm.emit("runtime_guard",failure,"warning",segment=name)
                return ("cancelled" if failure=="cancelled" else "requires_clarification" if failure=="ambiguous_identity"
                        else "safely_stopped",failure)
            self.sm.emit("motion_segment_completed",name)
            if name=="close_gripper":
                self.sm.transition("verifying_grasp")
                self._invoke("before_grasp_verify")
                grip=self.monitor.confirm_grasp(target,candidate.closing_width_m,target.world)
                self.sm.emit("grasp_verified" if grip.value=="true" else "grasp_failed",grip.reason,value=grip.value)
                result.verification=[grip]
                if grip.value!="true":
                    if grip.reason=="empty_grasp":
                        self.rejected_orientation=candidate.orientation_xyzw
                    return "safely_stopped",grip.reason
                self.holding=True
            if name in LIFT:
                self.sm.transition("verifying_retention")
                current=live_prediction()
                forces,_,illegal=self.monitor.contact(current.position_m,True)
                if illegal or min(forces)<mc["min_retention_force_n"]:
                    return "safely_stopped","grasp_lost"
                extended=getattr(self.observer.detector,"extra_lift_view",False)
                viewpoints=(alternate,not alternate,"opposite") if extended else (alternate,not alternate)
                for viewpoint in viewpoints:
                    seen=self._capture(viewpoint)
                    elevation,_=held_observation(seen,target,current.position_m,expected_top,require_mask=extended)
                    budget=self.monitor.budget() if extended else None
                    if budget:
                        return ("cancelled" if budget=="cancelled" else "safely_stopped"),budget
                    if elevation.value=="true" or extended and elevation.reason=="ambiguous_payload":
                        break
                self.sm.emit("retention_verified","tactile_and_lift_check",visual=elevation.value)
                if elevation.value!="true":
                    result.verification.append(elevation)
                    return "verification_unknown",elevation.reason
                result.verification.append(elevation)
            if name=="release_open":
                self.sm.transition("verifying_release")
                release=self.monitor.verify_release(final_goal,candidate.opening_width_m)
                self.sm.emit("release_verified",release.reason,value=release.value)
                if release.value!="true":
                    result.verification.append(release)
                    return "safely_stopped",release.reason
                self.holding=False
                self.released=True
                result.verification.append(release)
        self.sm.transition("verifying_final_goal")
        self._invoke("before_final")
        if final_goal is None:
            final=self._capture(alternate)
            current=live_prediction()
            forces,_,illegal=self.monitor.contact(current.position_m,True)
            if illegal or min(forces)<mc["min_retention_force_n"]:
                return "safely_stopped","grasp_lost"
            conditions=list(result.verification)
            conditions.extend(check_protected(protected,final.objects,ver))
            result.final=final.summary()
            result.verification=conditions
        else:
            ticks=math.ceil(mc["settle_s"]/self.scene.time_step)
            for _ in range(ticks):
                reason=self.monitor.budget()
                if reason:
                    return ("cancelled" if reason=="cancelled" else "safely_stopped",reason)
                self.scene.step()
            final=self._capture(alternate)
            conditions,matched=placement(goal,target,references,protected,final.objects,final_goal,self.table,ver)
            views = [dict(observation=final.robot.scene_id, conditions=[asdict(c) for c in conditions])]
            consistent = True
            observed_targets = [matched] if matched else []
            for viewpoint in (not alternate, "opposite"):
                if (verified(conditions) or any(c.value=="false" or c.reason=="ambiguous" for c in conditions)
                        or self.monitor.budget()):
                    break
                other=self._capture(viewpoint)
                additional,observed=placement(goal,target,references,protected,other.objects,final_goal,self.table,ver)
                views.append(dict(observation=other.robot.scene_id, conditions=[asdict(c) for c in additional]))
                if observed is not None:
                    consistent = all(math.dist(previous.world, observed.world) <= .025 for previous in observed_targets)
                    if not consistent:
                        break
                    observed_targets.append(observed)
                if (verified(additional) or any(c.value=="false" or c.reason=="ambiguous" for c in additional)
                        or sum(c.value=="true" for c in additional)>sum(c.value=="true" for c in conditions)):
                    final,conditions,matched=other,additional,observed
            if not consistent:
                conditions.append(Condition("cross_view_consistency","unknown","observed_identity_disagreement"))
            result.monitoring["final_verification_views"] = views
            if matched:
                result.monitoring["placement_error_m"]=math.dist(matched.world,final_goal)
            result.final=final.summary()
            result.verification.extend(conditions)
        self.sm.emit("goal_verified",value="true" if verified(result.verification) else
                     "false" if any(c.value=="false" for c in result.verification) else "unknown")
        if verified(result.verification):
            self.sm.transition("completed","mandatory_conditions_verified")
            return "completed","mandatory_conditions_verified"
        if any(c.value=="false" and c.name.startswith("protected") for c in result.verification):
            return "safely_stopped","protected_object_changed"
        if any(c.value=="false" for c in result.verification):
            return "failed","placement_not_verified"
        return "verification_unknown","final_goal_unconfirmed"
