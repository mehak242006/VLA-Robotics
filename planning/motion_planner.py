"""Assemble phase-aware trajectories from an observation and a Phase 7A action plan."""
from dataclasses import replace
from time import perf_counter_ns
import math

from .collision_world import CollisionWorld
from .collision_world import Policy
from .motion_schema import EdgeCheck, MotionPlan, Search, Segment, StateCheck
from .rrt_connect import edge, minimum, settings, solve_path
from .time_parameterization import audit, parameterize
from .transforms import Transform


def current_matches(expected,observed,options):
    """Check the frame/time and measured state before reusing a plan."""
    return (expected.scene_id==observed.scene_id and expected.frame_id==observed.frame_id
            and math.isfinite(observed.timestamp_s)
            and abs(expected.timestamp_s-observed.timestamp_s)<=options["snapshot_tolerance_s"]
            and len(expected.positions_rad)==len(observed.positions_rad)==7
            and all(math.isfinite(y) and abs(x-y)<=options["start_match_rad"]
                    for x,y in zip(expected.positions_rad,observed.positions_rad))
            and abs(expected.jaw_width_m-observed.jaw_width_m)<=.002)


class AuditingCheck:
    """An independent replay cache; unknown regions and extrema include sub-samples."""

    def __init__(self,world,policy):
        self.world=world
        self.policy=policy
        self.cache={}
        self.unknown=False
        self.clearance=None
        self.protected=None
        self.carried=None

    def __call__(self,q,jaw):
        key=q,round(jaw,9)
        if key not in self.cache:
            s=self.world.check(q,jaw,self.policy,fresh=True)
            self.cache[key]=s
            self.unknown|=s.unknown_depth
            self.clearance=minimum((self.clearance,s.clearance_m))
            self.protected=minimum((self.protected,s.protected_m))
            self.carried=minimum((self.carried,s.carried_m))
        return self.cache[key]


def build_segment(world,name,start,goal,jaw_a,jaw_b,policy,clock,options,seed,*,
                  mandatory=(),allow_search=True,smooth=True,payload_m=0.):
    """Validate direct motion, search for detours only on free-space segments, and audit timing."""
    edge_options=options["edges"]
    def state(q):
        return world.check(q,jaw_b,policy)
    def connect(a,b):
        return edge(a,b,lambda q,j: world.check(q,j,policy),edge_options,
                    jaw_a=jaw_a,jaw_b=jaw_b,payload_m=payload_m)
    if mandatory or jaw_a!=jaw_b:
        first,last=world.check(start,jaw_a,policy),world.check(goal,jaw_b,policy)
        path=(start,*mandatory,goal)
        outcomes=[]
        if first.valid and last.valid:
            for a,b in zip(path,path[1:]):
                e=connect(a,b)
                outcomes.append(e)
                if not e.valid:
                    break
        bad=next((e for e in outcomes if not e.valid),None)
        if not first.valid or not last.valid:
            rejected=first if not first.valid else last
            bad=EdgeCheck(False,rejected.reasons,contacts=rejected.contacts,
                          first_rejected=start if not first.valid else goal)
        summary=bad or EdgeCheck(True,clearance_m=minimum(e.clearance_m for e in outcomes),
                                 sampled=sum(e.sampled for e in outcomes))
        strategy="jaw_transition" if jaw_a!=jaw_b else "constrained_local"
        status="found" if summary.valid else "invalid_start" if not first.valid else "invalid_goal" if not last.valid else "local_path_blocked"
        search=Search(status,strategy,summary,path if summary.valid else (),path if summary.valid else (),
                      clearance_before_m=summary.clearance_m,clearance_after_m=summary.clearance_m)
    else:
        search=solve_path(start,goal,world.space,state,connect,options["search"],seed,
                          allow_search=allow_search,smooth=smooth)
    if search.status!="found":
        return Segment(name,policy.phase,start,goal,search,audit="not_run",reasons=search.direct.reasons)
    samples=parameterize(search.smooth,world.space,jaw_a,jaw_b,world.tool.speed_m_s*2,options["time"],name,clock)
    replay=AuditingCheck(world,policy)
    verified,reasons,_,_,_,_,_=audit(
        samples,start,goal,world.space,replay,edge_options,payload_m=payload_m,
        expected_jaw=(jaw_a,jaw_b),jaw_speed=world.tool.speed_m_s*2,
    )
    if policy.tube is not None and policy.tube[0]!=policy.tube[1]:
        a,b=policy.tube
        axis=tuple(y-x for x,y in zip(a,b))
        length=math.hypot(*axis)
        progress=[sum((x-y)*d/length for x,y,d in zip(s.tcp.position_m,a,axis))
                  for s in verified if s.tcp is not None]
        if any(y<x-.002 for x,y in zip(progress,progress[1:])):
            reasons=tuple(sorted({*reasons,"local_progress_reversal"}))
    return Segment(name,policy.phase,start,goal,search,verified,
                   "failed" if reasons else "conditional_unknown" if replay.unknown else "passed",
                   reasons,replay.clearance,replay.protected,replay.carried,len(replay.cache),replay.unknown)


def timed_samples(segments):
    """Flatten segment sample views while keeping the global clock strictly increasing."""
    last=-math.inf
    for segment in segments:
        for sample in segment.samples:
            if sample.time_s>last:
                yield sample
                last=sample.time_s


def validate_sequence(segments):
    reasons=[]
    for a,b in zip(segments,segments[1:]):
        if (a.goal_rad!=b.start_rad or not a.samples or not b.samples
                or abs(a.samples[-1].time_s-b.samples[0].time_s)>1e-8
                or abs(a.samples[-1].jaw_width_m-b.samples[0].jaw_width_m)>1e-8):
            reasons.append("segment_discontinuity")
    return tuple(sorted(set(reasons)))


def motion_from_actions(obs,objects,table,configuration,occupancy,plan,start,*,seed=42,options=None):
    """Validate the current step only; any later symbolic dependency stays deferred."""
    options=options or settings()
    begin=perf_counter_ns()
    scene_id=f"{obs.episode_id}:{obs.rgbd.frame_id}"
    if (obs.error() or scene_id!=start.scene_id or plan.scene_id!=scene_id or start.frame_id!=plan.frame_id
            or not math.isfinite(start.timestamp_s) or plan.timestamp_s is None
            or abs(start.timestamp_s-plan.timestamp_s)>options["joints"]["snapshot_tolerance_s"]
            or abs(obs.rgbd.simulation_time-plan.timestamp_s)>options["joints"]["snapshot_tolerance_s"]):
        return MotionPlan(plan.instruction,plan.environment,start,"requires_fresh_observation",("stale_plan_or_state",),seed)
    if (len(start.velocities_rad_s)!=7 or not all(math.isfinite(v) for v in start.velocities_rad_s)
            or any(abs(v)>options["joints"]["start_max_speed_rad_s"] for v in start.velocities_rad_s)):
        return MotionPlan(plan.instruction,plan.environment,start,"invalid_start",("moving_or_invalid_measured_state",),seed)
    deferred=tuple((s.step_id,s.dependencies) for s in plan.steps[1:])
    first=plan.steps[0] if plan.steps else None
    if first is None or first.selected_id is None:
        message=first.status if first else plan.status
        return MotionPlan(plan.instruction,plan.environment,start,message or "no_action_plan",("upstream_action_plan",),seed,
                          deferred=deferred)
    available=sorted((c for c in first.candidates if not c.rejections),
                     key=lambda c:(c.candidate_id!=first.selected_id,-(c.score or 0.),c.candidate_id))
    if not available:
        return MotionPlan(plan.instruction,plan.environment,start,"invalid_goal",("unvalidated_grasp_candidate",),seed)
    with CollisionWorld(obs,table,objects,configuration,options,occupancy,start.positions_rad) as world:
        attempts=[]
        # Alternatives are eligible only if their action requirements can be regenerated from the already validated candidate.
        from .action_planner import _actions
        spec=plan.grounding.task.steps[0]
        for candidate in available[:3]:
            if candidate.frame_id!=start.frame_id or abs(candidate.timestamp_s-start.timestamp_s)>options["joints"]["snapshot_tolerance_s"]:
                continue
            actions=_actions(candidate,spec.command.action,world.tool)
            result=_candidate_motion(world,candidate,first,start,options,seed,actions)
            attempts.append((candidate,actions,*result))
            if result[0]=="trajectory_available" or (
                    result[0]=="trajectory_conditional_unknown" and not options.get("prefer_observed_alternatives")):
                break
        if not attempts:
            return MotionPlan(plan.instruction,plan.environment,start,"requires_fresh_observation",("stale_grasp_candidate",),seed)
        candidate,actions,status,reasons,segments=next(
            (item for item in reversed(attempts) if item[2] in {"trajectory_available","trajectory_conditional_unknown"}),
            attempts[-1],
        )
        duration=segments[-1].samples[-1].time_s if segments and segments[-1].samples else 0.
        return MotionPlan(plan.instruction,plan.environment,start,status,reasons,seed,candidate,segments,
                          actions,first.protected_ids,first.constraints,deferred,world.checks,world.collision_ms,
                          (perf_counter_ns()-begin)/1e6,duration)


def _candidate_motion(world,candidate,step,start,options,seed,actions):
    points={w.name:w for w in candidate.waypoints}
    endpoints={e.name:e.joints_rad for e in candidate.endpoints}
    target=candidate.target_id
    common=dict(target=target,protected=step.protected_ids,protected_clearance_m=step.protected_clearance_m)
    if target not in world.proxies or any(key not in world.proxies for key in step.protected_ids):
        return "insufficient_scene_information",("missing_collision_proxy",),()
    base=Policy(**common)
    q=start.positions_rad
    jaw=start.jaw_width_m
    clock=0.
    segments=[]
    payload=math.hypot(*candidate.dimensions_m)/2+candidate.uncertainty_m
    def width_at(name):
        width=points[name].jaw_width_m
        if name in {"close_contact","lift","transport_endpoint","pre_release","release"}:
            width=min(candidate.opening_width_m,width+options.get("contact_width_padding_m",0.))
        return width
    def run(name,goal,width,policy,keys=(),allow=True):
        nonlocal q,jaw,clock
        seg=build_segment(world,name,q,goal,jaw,width,policy,clock,options,seed+len(segments),
                          mandatory=tuple(endpoints[k] for k in keys),allow_search=allow,
                          payload_m=payload if policy.phase=="carrying" else 0.)
        segments.append(seg)
        if seg.audit not in {"passed","conditional_unknown"}:
            return False
        q,jaw,clock=goal,width,seg.samples[-1].time_s
        return True
    def fail():
        s=segments[-1]
        return (s.search.status if s.search.status!="found" else "trajectory_validation_failed"),s.reasons,tuple(segments)
    def local(a,b,policy):
        x,y=points[a],points[b]
        tube=(x.pose.position_m,y.pose.position_m)
        keys=tuple(k for k in endpoints if k.startswith(a+"_to_"+b+"_"))
        return run(a+"_to_"+b,endpoints[b],width_at(b),
                   replace(policy,tube=tube,path_orientation=y.pose.orientation_xyzw),keys,False)
    def choose_orientation():
        strict=any(c.kind=="preserve_orientation" for c in step.constraints)
        return candidate.source_object_frame.orientation_xyzw,(.10 if strict else options["edges"]["carry_angle_rad"])
    start_orientation,rotation_limit=choose_orientation()
    holding=Policy("carrying",**common,object_to_tcp=candidate.object_to_tcp,
                   orientation=start_orientation,max_orientation_rad=rotation_limit)
    contacting=replace(base,phase="approach",allow_target_fingers=True)
    if not run("open_gripper",q,candidate.opening_width_m,base,allow=False):
        return fail()
    if not run("current_to_pre_grasp",endpoints["pre_grasp"],candidate.opening_width_m,base):
        return fail()
    if not local("pre_grasp","grasp",contacting):
        return fail()
    if not run("close_gripper",q,width_at("close_contact"),contacting,allow=False):
        return fail()
    if "lift" in points and not local("close_contact","lift",holding):
        return fail()
    if "release" in points:
        if not run("lift_to_transport_endpoint",endpoints["transport_endpoint"],width_at("transport_endpoint"),holding):
            return fail()
        if q!=endpoints["pre_release"] and not local("transport_endpoint","pre_release",holding):
            return fail()
        if not local("pre_release","release",holding):
            return fail()
        opening=Policy("release_open",**common,static_object=points["release"].carried_pose)
        if not run("release_open",q,points["release_open"].jaw_width_m,opening,allow=False):
            return fail()
        placed=Policy("released",**common,static_object=points["release_open"].carried_pose)
        if not local("release_open","retreat",placed):
            return fail()
    continuity=validate_sequence(segments)
    if continuity:
        return "trajectory_validation_failed",continuity,tuple(segments)
    return ("trajectory_conditional_unknown" if any(s.unknown_depth for s in segments) else "trajectory_available",
            (),tuple(segments))
