"""Three-valued visual task verification using spatial relationships."""
import math
from spatial.geometry import Rect
from spatial.relationships import measure, DIRECTION
from spatial.geometry import settings as spatial_settings
from .observation import associate
from .schema import Condition


def region_containment(region, footprint, uncertainty):
    """Verify all four signed edges of the observed footprint."""
    if region is None:
        return Condition("sorting_region", "unknown", "missing_region_bounds")
    margin = min(footprint.xmin - region.xmin, region.xmax - footprint.xmax,
                 footprint.ymin - region.ymin, region.ymax - footprint.ymax)
    value = "true" if margin - uncertainty >= 0 else "false" if margin + uncertainty < 0 else "unknown"
    return Condition("sorting_region", value, "observed_footprint_containment", margin, uncertainty)


def check_protected(initial,objects,opts):
    conditions=[]
    for obj in initial:
        linked=associate(obj,objects,opts,gate=.12)
        if linked.matched is None:
            conditions.append(Condition("protected:"+obj.observation_id,"unknown",linked.status))
            continue
        other=linked.matched
        distance=math.dist(obj.world,other.world)
        uncertainty=(obj.uncertainty_m or .008)+(other.uncertainty_m or .008)
        limit=opts["protected_tolerance_m"]
        value="true" if distance+uncertainty<=limit else "false" if distance-uncertainty>limit else "unknown"
        conditions.append(Condition("protected:"+obj.observation_id,value,"visual_displacement",distance,uncertainty))
    return conditions


def placement(goal,target_base,refs,protected,objects,position,table,opts):
    conditions=check_protected(protected,objects,opts)
    linked=associate(target_base,objects,opts,predicted=position,gate=.050)
    subject=linked.matched
    if subject is None:
        return [*conditions,Condition("target_identity","unknown",linked.status)],None
    conditions.append(Condition("target_identity","true","reassociated"))
    if subject.dimensions is None or subject.uncertainty_m is None:
        return [*conditions,Condition("target_geometry","unknown","missing_observed_dimensions")],subject
    footprint=Rect.centered(subject.world,subject.dimensions)
    inflated=footprint.inflate(subject.uncertainty_m)
    # Compare the measured top against the pre-action dimensions. A tabletop fit
    # alone already assumes support and cannot independently verify a stacked object.
    top=subject.world[2]+subject.dimensions[2]/2
    error=abs(top-(table.height_m+target_base.dimensions[2]))
    supported=error<=opts["support_tolerance_m"]
    conditions.append(Condition("support","true" if supported else "false","observed_top_and_initial_height",error))
    conditions.append(Condition("table_workspace","true" if table.bounds.contains(inflated)
                                and table.workspace_xy.contains(inflated) else "unknown","uncertainty_inflated_footprint"))
    anchors=[]
    for initial in refs:
        ref=associate(initial,objects,opts,gate=.045)
        if ref.matched is None or ref.matched.dimensions is None:
            return [*conditions,Condition("reference_identity","unknown",ref.status)],subject
        anchors.append(ref.matched)
    if goal.relation=="region":
        conditions.append(region_containment(goal.region_bounds_world, footprint, subject.uncertainty_m))
    elif goal.relation=="displacement":
        start=target_base.world if goal.frame=="world" else target_base.base
        end=subject.world if goal.frame=="world" else subject.base
        delta=tuple(b-a for a,b in zip(start,end))
        axis,sign={"forward":(0,1.),"backward":(0,-1.),"left":(1,1.),"right":(1,-1.)}[goal.direction]
        desired=tuple(sign*goal.displacement_m if i==axis else 0. for i in range(3))
        err=math.dist(delta,desired)
        u=(target_base.uncertainty_m or .008)+subject.uncertainty_m
        limit=opts["placement_tolerance_m"]
        conditions.append(Condition("requested_displacement",
                                    "true" if err+u<=limit else "false" if err-u>limit else "unknown",
                                    "observed_center_displacement",err,u))
    else:
        relation=measure(subject,tuple(anchors),goal.relation,goal.frame,spatial_settings()["relations"])
        conditions.append(Condition("requested_relation",relation.status,"spatial_relationship",
                                    relation.measurement_m,relation.uncertainty_m))
        for ref in anchors:
            gap=footprint.gap(Rect.centered(ref.world,ref.dimensions))
            if goal.relation in DIRECTION:
                axis,sign=DIRECTION[goal.relation]
                a=subject.world if goal.frame=="world" else subject.base
                b=ref.world if goal.frame=="world" else ref.base
                gap=sign*(a[axis]-b[axis])-(subject.dimensions[axis]+ref.dimensions[axis])/2
            noise=subject.uncertainty_m+(ref.uncertainty_m or .008)
            limit=goal.clearance_m
            value="true" if gap-noise>=limit else "false" if gap+noise<limit else "unknown"
            conditions.append(Condition("reference_clearance",value,"observed_footprint_gap",gap,noise))
    for other in objects:
        if other.observation_id==subject.observation_id or other.world is None or other.dimensions is None:
            continue
        overlap=footprint.overlaps(Rect.centered(other.world,other.dimensions))
        if overlap:
            conditions.append(Condition("unoccupied_placement","false","observed_overlapping_footprint"))
            break
    if goal.orientation_policy=="preserve_existing_orientation":
        conditions.append(Condition("preserve_orientation","unknown","yaw_not_observed"))
    return conditions,subject


def verified(conditions):
    return bool(conditions) and all(c.value=="true" for c in conditions)
