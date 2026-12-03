"""Top-down opposing-contact candidates from fitted tabletop geometry."""
from pathlib import Path
import math
import tomllib

import pybullet as bullet

from simulation.grasp import DOWNWARD
from spatial.contracts import Pose
from .schema import GraspCandidate, Waypoint
from .transforms import Transform

SUPPORTED = {"upright_cube_fit","upright_cuboid_fit","thin_cuboid_fit","upright_cylinder_fit","sphere_fit"}


def settings() -> dict:
    return tomllib.loads((Path(__file__).resolve().parents[1]/"configs/action_planning.toml").read_text())


def geometry_status(obj, cfg) -> str | None:
    if obj.geometry is None:
        return "insufficient_geometry"
    if obj.geometry not in SUPPORTED:
        return "unsupported_geometry"
    if (not obj.world or not obj.dimensions or len(obj.dimensions)!=3
            or any(not math.isfinite(v) or v<=0 for v in obj.dimensions)
            or obj.uncertainty_m is None or not 0<=obj.uncertainty_m<=cfg["grasp"]["max_uncertainty_m"]):
        return "insufficient_geometry"
    if obj.geometry=="sphere_fit" and obj.uncertainty_m>cfg["grasp"]["sphere_max_uncertainty_m"]:
        return "insufficient_geometry"
    return None


def generate(obj,binding,desired,table,tool,configuration,cfg,frame_id,timestamp,target_index=0,*,raised_cylinder=False):
    """Enumerate grasp candidates. Opposing contacts are model-based estimates."""
    family=obj.geometry
    dx,dy,dz=obj.dimensions
    uncertainty=obj.uncertainty_m
    grasp=configuration["grasp"]
    guard=cfg["grasp"]
    is_round=family in {"upright_cylinder_fit","sphere_fit"}
    yaws=(0.,math.pi/2,math.pi/4) if is_round else (0.,math.pi/2)
    object_frame=Transform(obj.world)
    extra=guard["noncube_finger_clearance_m"]
    for idx,yaw in enumerate(yaws):
        rotation=Transform((0.,0.,0.),bullet.getQuaternionFromEuler((0.,0.,yaw))).compose(
            Transform((0.,0.,0.),DOWNWARD)).orientation_xyzw
        width=max(dx,dy) if is_round else dy if idx==0 else dx
        # Retain the legacy cube opening margin when feasible. The safety floor still
        # includes a separate uncertainty allowance inside the available opening.
        minimum=width+extra+2*uncertainty*guard["uncertainty_multiplier"]
        nominal=width+grasp["opening_clearance"] if family=="upright_cube_fit" else minimum+.001
        opening=max(minimum,min(nominal,tool.max_width_m))
        offset=grasp["grasp_center_offset"] if family=="upright_cube_fit" else .003
        if family=="upright_cylinder_fit":
            offset=min(.012,dz*.14)
            if raised_cylinder:
                # Stay within the observed central body band while moving the hand
                # clear of the observed upper envelope.
                offset=min(offset+.008,dz*.22)
        if family=="sphere_fit":
            radius=width/2
            offset=min(.003,radius*.15)
            width=2*math.sqrt(radius**2-offset**2)
        z=obj.world[2]+offset
        x,y=obj.world[:2]
        grasp_tf=Transform((x,y,z),rotation)
        relative=object_frame.inverse().compose(grasp_tf)
        pre=Transform((x,y,max(z,obj.world[2]+dz/2)+grasp["approach_clearance"]),rotation)
        lift=grasp_tf.raised(grasp["lift_height"])
        lift_obj=lift.compose(relative.inverse())
        contact_axis=(math.sin(yaw),-math.cos(yaw))
        points=tuple((x+s*contact_axis[0]*width/2,y+s*contact_axis[1]*width/2,z)
                     for s in (-1,1))
        limitations=["Estimated opposing contacts require physical verification",
                     "Object frame uses observed upright geometry and a canonical yaw; no hidden contacts are verified"]
        if family=="upright_cuboid_fit":
            limitations.append("Face axis is an AABB hypothesis; yaw and completeness require verification")
        if family=="upright_cylinder_fit":
            limitations.append("Use the central body band, not a presumed neck or cap")
        if family=="sphere_fit":
            limitations.append("Spherical symmetry and the estimated radius constrain contacts; friction remains unverified")
        reasons=[]
        if opening>tool.max_width_m+1e-8 or width<tool.min_width_m or width>tool.max_width_m:
            reasons.append("incompatible_gripper")
        edge_clearance=z-tool.fingertip_overhang_m-table.height_m
        if edge_clearance < guard["finger_table_clearance_m"]+min(uncertainty,.005):
            reasons.append("finger_table_clearance")
        if family=="thin_cuboid_fit" and dz < 2*(tool.fingertip_overhang_m+guard["surface_edge_allowance_m"]):
            reasons.append("insufficient_thin_edge")
        wps=[]
        def waypoint(name, tf, jaw, state, carried=None):
            wps.append(Waypoint(name,Pose("tcp","world",tf.position_m,tf.orientation_xyzw,"assumed",
                                          timestamp,uncertainty),jaw,state,carried))
        waypoint("pre_grasp",pre,opening,"at_source")
        waypoint("grasp",grasp_tf,opening,"at_source")
        waypoint("close_contact",grasp_tf,max(tool.min_width_m,min(width,tool.max_width_m)),"at_source")
        waypoint("lift",lift,min(width,tool.max_width_m),"carrying",lift_obj)
        if desired is not None:
            if desired.reference!="world" or desired.subject!="destination_object":
                reasons.append("invalid_destination_frame")
            q=desired.orientation_xyzw or object_frame.orientation_xyzw
            dest=Transform(desired.position_m,q)
            if dest.position_m[2]-dz/2 < table.height_m-.003:
                reasons.append("destination_below_support")
            release_obj=dest.raised(grasp["release_clearance"])
            release=release_obj.compose(relative)
            approach=max(lift.position_m[2],release.position_m[2]+configuration["placement"]["approach_clearance"])
            carry=release.raised(approach-release.position_m[2])
            waypoint("transport_endpoint",carry,min(width,tool.max_width_m),"carrying",carry.compose(relative.inverse()))
            waypoint("pre_release",carry,min(width,tool.max_width_m),"carrying",carry.compose(relative.inverse()))
            waypoint("release",release,min(width,tool.max_width_m),"carrying",release_obj)
            waypoint("release_open",release,opening,"released",dest)
            retreat=release.raised(configuration["placement"]["retreat_clearance"])
            waypoint("retreat",retreat,opening,"released",dest)
        alternative="-raised" if raised_cylinder else ""
        yield GraspCandidate(f"destination-{target_index}-grasp-{idx}{alternative}",frame_id,timestamp,
                             obj.observation_id,binding,family,obj.dimensions,uncertainty,
                             "top_down_radial" if is_round else "top_down_opposing_faces",(0.,0.,-1.),
                             rotation,points,width,opening,object_frame,relative,desired,tuple(wps),
                             tuple(limitations),rejections=tuple(reasons))


def score(candidate, tool, table, cfg):
    """Weighted geometric quality contributions. Select only hard-feasible candidates."""
    contact={"upright_cube_fit":1.,"upright_cuboid_fit":.88,"upright_cylinder_fit":.78,
             "sphere_fit":.64,"thin_cuboid_fit":.52}[candidate.geometry]
    table_gap=candidate.waypoints[1].pose.position_m[2]-tool.fingertip_overhang_m-table.height_m
    joints=[e.joint_margin_rad for e in candidate.endpoints if e.joint_margin_rad is not None]
    gaps=[e.minimum_obstacle_gap_m for e in candidate.endpoints if e.minimum_obstacle_gap_m is not None]
    values={"contact":contact,"aperture":max(0.,(tool.max_width_m-candidate.opening_width_m)/.08),
            "table":min(1.,max(0.,table_gap)/.05),
            "localization":max(0.,1-candidate.uncertainty_m/cfg["grasp"]["max_uncertainty_m"]),
            "joint_margin":min(1.,max(0.,min(joints,default=0.))/.40),
            "nearby":min(1.,max(0.,min(gaps,default=.06))/.06)}
    result=tuple((key,value*cfg["ranking"][key]) for key,value in values.items())
    return result,sum(value for _,value in result)
