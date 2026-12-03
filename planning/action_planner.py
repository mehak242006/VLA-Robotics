"""Grounded goal to validated grasp candidates and ordered action requirements."""
from dataclasses import replace
from time import perf_counter_ns
import math

from spatial.contracts import AbsoluteCartesian, GripperAction, Pose
from .grasp import generate, geometry_status, score, settings
from .schema import Action, GraspCandidate, Plan, StepPlan, Waypoint
from .transforms import Transform
from .validation import Sandbox

LOCAL = {("pre_grasp","grasp"),("close_contact","lift"),("pre_release","release"),
         ("release_open","retreat")}
PENDING = ("Connect the live joint state to pre-grasp with a collision-aware trajectory",
           "Check swept arm, tool and carried-object volumes between transport endpoints",
           "Enforce protected-object clearance along the full trajectory",
           "Verify contact, retention and goal against new observations")


def _samples(previous, current, candidate, count):
    for i in range(1,count+1):
        t=i/(count+1)
        p=tuple(a+(b-a)*t for a,b in zip(previous.pose.position_m,current.pose.position_m))
        pose=replace(current.pose,position_m=p)
        body=current.carried_pose
        if current.object_state=="carrying":
            body=Transform(p,pose.orientation_xyzw).compose(candidate.object_to_tcp.inverse())
        yield Waypoint(f"{previous.name}_to_{current.name}_{i}",pose,current.jaw_width_m,current.object_state,body)


def _validate(candidate: GraspCandidate, sandbox: Sandbox, protected: tuple[str,...], cfg: dict) -> GraspCandidate:
    if candidate.rejections:
        return candidate
    checks=[]
    prev=None
    seed=None
    last_record=None
    failures=[]
    for wp in candidate.waypoints:
        local=prev is not None and (prev.name,wp.name) in LOCAL
        path=(*_samples(prev,wp,candidate,cfg["validation"]["local_samples"]),wp) if local else (wp,)
        for point in path:
            same=(last_record is not None and prev is not None and point.pose==prev.pose
                  and last_record.ik_status=="feasible")
            result=replace(last_record,name=point.name) if same else sandbox.ik(point,seed)
            if result.ik_status!="feasible":
                code="unreachable_release" if wp.name in {"transport_endpoint","pre_release","release","release_open","retreat"} else "unreachable_grasp"
                failures.extend((code,*result.failures))
            elif local and seed and max(abs(a-b) for a,b in zip(seed,result.joints_rad)) > cfg["validation"]["max_local_joint_step_rad"]:
                result=replace(result,failures=("local_joint_discontinuity",),collision_status="not_checked")
                failures.append("local_joint_discontinuity")
            else:
                result=sandbox.collision(point,result,candidate.target_id,protected)
                if result.failures:
                    failures.extend(("endpoint_or_local_collision",*result.failures))
            checks.append(result)
            if failures:
                break
            seed=result.joints_rad
            last_record=result
        if failures:
            break
        prev=wp
    evaluated=replace(candidate,endpoints=tuple(checks),rejections=tuple(dict.fromkeys(failures)))
    scores,total=score(evaluated,sandbox.tool,sandbox.table,cfg)
    return replace(evaluated,scores=scores,score=total)


def _actions(candidate: GraspCandidate, command: str, tool) -> tuple[Action,...]:
    endpoints={e.name:e for e in candidate.endpoints}
    waypoints={wp.name:wp for wp in candidate.waypoints}
    def move(name,stage):
        wp=waypoints[stage]
        return Action(name,AbsoluteCartesian("franka_panda",wp.pose),joints_rad=endpoints[stage].joints_rad)
    def gripper(name,width,semantics):
        return Action(name,GripperAction("franka_panda",semantics,width),
                      force_limit_n_per_finger=tool.force_n,speed_limit_m_s_per_finger=tool.speed_m_s)
    def verify(name,requirement):
        return Action(name,checkpoint_requirement=requirement,verification_status="pending")
    actions=[gripper("open_gripper",candidate.opening_width_m,"width_m"),
             move("move_pre_grasp","pre_grasp"),move("approach_grasp","grasp"),
             gripper("close_gripper",tool.min_width_m,"close"),
             verify("verify_grasp","Bilateral contact and measured aperture consistent with target width")]
    if command!="grasp":
        actions.extend((move("lift","lift"),verify("verify_retention","Check elevation, bilateral contact and slip")))
    if candidate.desired_object_pose is not None:
        actions.extend((move("move_transport_endpoint","transport_endpoint"),move("approach_release","release"),
                        gripper("open_gripper",candidate.opening_width_m,"width_m"),
                        verify("verify_release","Check release contact loss and support"),
                        move("retreat","retreat"),
                        verify("verify_goal","Re-observe the object and test the geometric goal and protected constraints")))
    return tuple(actions)


def plan_actions(obs,objects,table,grounded,spatial_report,configuration,*,environment="benchmark",
                 occupancy=None,initial_joints=None,cfg=None,controlled_destinations=None,raised_cylinder_fallback=False) -> Plan:
    """Plan against a fresh observation and its matching grounded and spatial results.

    Controlled destinations are an explicit evaluation opt-in, never supplied by the demo.
    """
    cfg=cfg or settings()
    start=perf_counter_ns()
    frame=obs.rgbd
    scene_id=f"{obs.episode_id}:{frame.frame_id}"
    geometry_by_id={o.observation_id:o for o in objects}
    generation_ms=0.
    def output(status,steps=(),ik=0.,collision=0.):
        timestamp=frame.simulation_time if math.isfinite(frame.simulation_time) else None
        return Plan(grounded.task.original_instruction,grounded,environment,scene_id,frame.frame_id,timestamp,
                    status,tuple(steps),generation_ms,ik,collision,(perf_counter_ns()-start)/1e6)
    error=obs.error()
    if error:
        return output(error)
    if (grounded.frame_id!=frame.frame_id or len(geometry_by_id)!=len(objects)
            or any(o.frame_id!=frame.frame_id for o in objects)):
        return output("stale_observation")
    if controlled_destinations is None and (
        spatial_report is None or spatial_report.graph_id!=scene_id or spatial_report.frame_id!=frame.frame_id
        or spatial_report.task_id!=grounded.task.task_id or spatial_report.timestamp_s!=frame.simulation_time
    ):
        return output("inconsistent_spatial_result")
    if grounded.spatial_frame=="camera_optical":
        return output("unsupported_reference_frame")
    if not grounded.steps:
        return output(grounded.status)
    spatial_steps={s.step_id:s for s in spatial_report.steps} if spatial_report else {}
    steps=[]
    with Sandbox(obs,table,objects,configuration,cfg,occupancy,initial_joints=initial_joints,
                 raw_depth=controlled_destinations is None) as sandbox:
        for idx,(spec,observed) in enumerate(zip(grounded.task.steps,grounded.steps)):
            t=tuple(dict.fromkeys(i for m in observed.targets for i in m.ids))
            p=tuple(dict.fromkeys(i for m in (*grounded.global_constraints,*observed.constraints) for i in m.ids))
            constraints=(*grounded.task.global_constraints,*spec.constraints)
            s=spatial_steps.get(spec.step_id)
            action=spec.command.action
            def step(status,*,candidates=(),selected=None,reasons=(),fresh=False,pending=()):
                return StepPlan(spec.step_id,status,t,spec.targets,p,cfg["validation"]["protected_clearance_m"],
                                spec.dependencies,constraints,candidates,selected.candidate_id if selected else None,
                                _actions(selected,action,sandbox.tool) if selected else (),reasons,fresh,pending)
            if observed.fresh_observation_required or idx>0 and spec.dependencies:
                steps.append(step("requires_fresh_observation",fresh=True,
                                  reasons=("Re-ground this step after the preceding action changes the scene",)))
                continue
            if spec.targets.quantifier!="single" or len(t)>1:
                steps.append(step("requires_group_planning",reasons=("Multi-object scheduling and allocation deferred",)))
                continue
            if any(m.status=="multiple_matching_objects" for m in observed.targets):
                steps.append(step("ambiguous_target"))
                continue
            if not t or t[0] not in geometry_by_id:
                steps.append(step("missing_target",reasons=tuple(m.status for m in observed.targets)))
                continue
            if any(not c.supported for c in constraints) or any(m.status!="success" for m in (
                    *grounded.global_constraints,*observed.constraints)):
                steps.append(step("unresolved_constraint"))
                continue
            if set(t)&set(p) or grounded.status=="contradictory_constraints":
                steps.append(step("contradictory_constraints"))
                continue
            if any(i not in geometry_by_id or i not in sandbox.proxies for i in p):
                steps.append(step("insufficient_protected_geometry"))
                continue
            if action not in {"pick","lift","grasp","move","place"} or spec.command.relationship in {"above","below","on top of"}:
                steps.append(step("unsupported_action"))
                continue
            if action in {"move","place"}:
                if controlled_destinations is not None:
                    destination=controlled_destinations.get(spec.step_id)
                    dests=(destination,) if destination is not None else ()
                else:
                    if s and s.status=="already_satisfied":
                        steps.append(step("already_satisfied"))
                        continue
                    if not s or s.status!="candidate_available" or s.goal.targets!=t:
                        steps.append(step("missing_destination",reasons=(s.status if s else "no_spatial_step",)))
                        continue
                    if s.selected is None or s.selected.reasons:
                        steps.append(step("invalid_destination"))
                        continue
                    usable=(s.selected,*(c for c in s.candidates if not c.reasons and c!=s.selected))
                    dests=tuple(c.world_pose for c in usable[:cfg["validation"]["max_destination_options"]])
                if not dests:
                    steps.append(step("missing_destination"))
                    continue
            else:
                dests=(None,)
            obj=geometry_by_id[t[0]]
            issue=geometry_status(obj,cfg)
            if issue:
                steps.append(step(issue,reasons=(obj.localization_reason or "Observed geometry cannot support contact estimation",)))
                continue
            begin=perf_counter_ns()
            binding=spec.targets.members[0].binding_id if spec.targets.members else None
            hypotheses=tuple(c for index,destination in enumerate(dests) for c in generate(
                obj,binding,destination,table,sandbox.tool,configuration,cfg,frame.frame_id,frame.simulation_time,index))
            if action=="grasp":
                hypotheses=tuple(replace(c,waypoints=c.waypoints[:-1]) for c in hypotheses)
            generation_ms+=(perf_counter_ns()-begin)/1e6
            candidates=tuple(_validate(c,sandbox,p,cfg) for c in hypotheses)
            if (raised_cylinder_fallback and obj.geometry=="upright_cylinder_fit"
                    and not any(not c.rejections for c in candidates)
                    and any(e.name=="grasp" and "robot_obstacle_collision" in e.failures
                            for c in candidates for e in c.endpoints)):
                raised = (c for index,destination in enumerate(dests) for c in generate(
                    obj,binding,destination,table,sandbox.tool,configuration,cfg,frame.frame_id,frame.simulation_time,
                    index,raised_cylinder=True))
                if action=="grasp":
                    raised = (replace(c,waypoints=c.waypoints[:-1]) for c in raised)
                candidates += tuple(_validate(c,sandbox,p,cfg) for c in raised)
            valid=sorted((c for c in candidates if not c.rejections),
                         key=lambda c:(sum(e.unknown_depth for e in c.endpoints),-c.score,c.candidate_id))
            if valid:
                best=valid[0]
                pending=PENDING
                if any(e.unknown_depth for e in best.endpoints):
                    pending+=("Resolve unknown or occluded depth near the tool or carried object",)
                status="requires_trajectory_validation" if any(e.unknown_depth for e in best.endpoints) else "plan_available"
                steps.append(step(status,candidates=candidates,selected=best,pending=pending))
            else:
                reasons=tuple(sorted({reason for c in candidates for reason in c.rejections}))
                hard={c.rejections[0] for c in candidates if c.rejections}
                status=next(iter(hard)) if len(hard)==1 else "no_valid_grasp"
                steps.append(step(status,candidates=candidates,reasons=reasons))
        return output("multi_step" if len(steps)>1 else steps[0].status if steps else grounded.status,
                      steps,sandbox.ik_ms,sandbox.collision_ms)
