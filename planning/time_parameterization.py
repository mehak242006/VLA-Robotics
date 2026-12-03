"""Quintic stop-to-stop timing and independent dense trajectory validation."""
from dataclasses import replace
import math

from .motion_schema import Sample
from .rrt_connect import edge, interpolate, minimum


def blend(u):
    return u**3*(10+u*(-15+6*u)), 30*u*u*(1-u)**2, 60*u*(1-u)*(1-2*u)


def parameterize(path,space,jaw_a,jaw_b,jaw_speed,options,name,start_s=0.):
    """Time each straight geometric edge without rounding its corners."""
    points=tuple(path)
    if len(points)<2:
        return ()
    delta_jaw=jaw_b-jaw_a
    if delta_jaw and len(points)!=2:
        raise ValueError("A jaw transition must be represented as its own edge")
    samples=[]
    time=start_s
    for k,(a,b) in enumerate(zip(points,points[1:])):
        delta=tuple(y-x for x,y in zip(a,b))
        duration=max(options["minimum_segment_s"],
                     max(1.875*abs(v)/limit for v,limit in zip(delta,space.speed)),
                     max(math.sqrt(5.773503*abs(v)/limit) for v,limit in zip(delta,space.acceleration)),
                     1.875*abs(delta_jaw)/jaw_speed)
        n=max(1,math.ceil(duration/options["sample_period_s"]))
        for i in range(1 if k else 0,n+1):
            u=i/n
            f,v,acc=blend(u)
            samples.append(Sample(time+duration*u,interpolate(a,b,f),
                                  tuple(d*v/duration for d in delta),tuple(d*acc/duration**2 for d in delta),
                                  jaw_a+f*delta_jaw,name))
        time+=duration
    return tuple(samples)


def audit(samples,start,goal,space,check,edge_options,*,payload_m=0.,expected_jaw=None,jaw_speed=None):
    """Recompute constraints at timed samples and finer joint-space edge samples."""
    if not samples or samples[0].positions_rad!=start or samples[-1].positions_rad!=goal:
        return (),("endpoint_mismatch",),None,None,None,0,False
    reasons=set()
    observed=[]
    q_clear,p_clear,c_clear=[],[],[]
    unknown=False
    calls=0
    previous=None
    for sample in samples:
        q=sample.positions_rad
        jaw=sample.jaw_width_m
        time=sample.time_s
        if (not math.isfinite(time) or time<0 or not space.valid(q)
                or not math.isfinite(jaw)):
            reasons.add("invalid_timed_state")
            break
        if len(sample.velocities_rad_s)!=7 or any(
            not math.isfinite(v) or abs(v)>lim+1e-7 for v,lim in zip(sample.velocities_rad_s,space.speed)
        ):
            reasons.add("velocity_limit")
        if len(sample.accelerations_rad_s2)!=7 or any(
            not math.isfinite(v) or abs(v)>lim+1e-7 for v,lim in zip(sample.accelerations_rad_s2,space.acceleration)
        ):
            reasons.add("acceleration_limit")
        if previous is not None:
            dt=time-previous.time_s
            if dt<=0:
                reasons.add("nonmonotonic_timestamp")
                break
            if any(abs(x-y)/dt>limit+1e-6 for x,y,limit in zip(q,previous.positions_rad,space.speed)):
                reasons.add("finite_difference_velocity_limit")
            if any(abs(x-y)/dt>limit+1e-6 for x,y,limit in zip(
                sample.velocities_rad_s,previous.velocities_rad_s,space.acceleration)):
                reasons.add("finite_difference_acceleration_limit")
            if jaw_speed is not None and abs(jaw-previous.jaw_width_m)/dt>jaw_speed+1e-7:
                reasons.add("jaw_speed_limit")
            e=edge(previous.positions_rad,q,check,edge_options,jaw_a=previous.jaw_width_m,jaw_b=jaw,
                   scale=edge_options["audit_scale"],adaptive=False,payload_m=payload_m)
            calls+=e.sampled
            if not e.valid:
                reasons.update(e.reasons)
        s=check(q,jaw)
        calls+=1
        if not s.valid:
            reasons.update(s.reasons)
        unknown|=s.unknown_depth
        q_clear.append(s.clearance_m)
        p_clear.append(s.protected_m)
        c_clear.append(s.carried_m)
        observed.append(replace(sample,tcp=s.tcp,object_pose=s.object_pose))
        previous=sample
        if reasons:
            break
    if expected_jaw is not None and (abs(samples[0].jaw_width_m-expected_jaw[0])>1e-7
                                    or abs(samples[-1].jaw_width_m-expected_jaw[1])>1e-7):
        reasons.add("jaw_endpoint_mismatch")
    if any(abs(v)>1e-7 for s in (samples[0],samples[-1]) for v in s.velocities_rad_s):
        reasons.add("nonzero_boundary_velocity")
    return tuple(observed),tuple(sorted(reasons)),minimum(q_clear),minimum(p_clear),minimum(c_clear),calls,unknown
