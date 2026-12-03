"""Shape-specific estimates from observed RGB-D foreground, independent of asset truth."""
from dataclasses import dataclass
from dataclasses import replace

import cv2
import numpy as np

from .detector import Detection
from .geometry import RGBDFrame
from .point_cloud import reconstruct_world

SEMANTIC_PROMPTS = ("bottle","coffee mug","apple","cardboard box","cylindrical container","notebook","cube")
SEMANTIC_LABELS = {"coffee mug":"mug","cardboard box":"package","cylindrical container":"container"}
PLACEMENT_GEOMETRIES = frozenset({"upright_cube_fit","upright_cuboid_fit","thin_cuboid_fit",
                                 "upright_cylinder_fit"})


@dataclass(frozen=True)
class ShapeEstimate:
    surface_world_m: tuple | None
    visible_bounds_m: tuple[tuple, tuple] | None
    center_world_m: tuple | None = None
    dimensions_m: tuple | None = None
    uncertainty_m: float | None = None
    geometry: str | None = None
    reason: str | None = None
    upright_axis_world: tuple[float,float,float] | None = None


def classify_label(detection: Detection) -> Detection:
    """Normalize explicit prompts without injecting knowledge of scene inventory."""
    return replace(detection,object_class=SEMANTIC_LABELS.get(detection.object_class,detection.object_class))


def _points(frame: RGBDFrame, detection: Detection) -> np.ndarray:
    a,b,c,d = detection.bbox
    depths = frame.depth_m[b:d,a:c]
    valid = frame.calibration.valid_depth(depths)
    if detection.mask is not None:
        valid &= detection.mask
    y,x = np.nonzero(valid)
    return reconstruct_world(frame.calibration,np.column_stack((x+a,y+b)),depths[y,x])


def estimate_shape(frame: RGBDFrame, detection: Detection, table_m: float, *, min_points=36) -> ShapeEstimate:
    """Estimate a center only when metric data support an explicit model."""
    points = _points(frame,detection)
    points = points[points[:,2] > table_m+.004]
    if len(points) < min_points:
        return ShapeEstimate(None,None,reason="insufficient_foreground_depth")
    surface = tuple(map(float,np.median(points,axis=0)))
    low,high = np.quantile(points,(.01,.99),axis=0)
    bounds = tuple(tuple(map(float,p)) for p in (low,high))
    partial = ShapeEstimate(surface,bounds,reason="unsupported_or_unknown_geometry")
    a,b,c,d = detection.bbox
    if a==0 or b==0 or c==frame.width or d==frame.height:
        return replace(partial,reason="image_boundary_clipping")
    category = detection.object_class
    dx,dy,span = high-low
    h = float(high[2]-table_m)
    if min(dx,dy) < .018 or max(dx,dy,h) > .25:
        return replace(partial,reason="insufficient_shape_extent")
    if category in {"object","unknown"}:
        top = points[abs(points[:,2]-high[2])<.003]
        if len(top)<min_points:
            return partial
        hull = cv2.convexHull(top[:,:2].astype(np.float32))
        coverage = cv2.contourArea(hull)/(dx*dy)
        if coverage>=.88:
            category = "notebook" if h<=.035 else "package"
        elif .57<=coverage<=.86 and .8<=dx/dy<=1.25 and span>.35*h:
            category = "container"
        else:
            return partial
    if category in {"package","notebook","cube"}:
        top = points[abs(points[:,2]-high[2])<.003]
        if len(top)<min_points or (np.ptp(top[:,:2],axis=0) < (high-low)[:2]*.78).any():
            return replace(partial,reason="incomplete_planar_top")
        if category=="notebook" and h>.035 or category=="package" and h<.020:
            return replace(partial,reason="unsupported_height_profile")
        if category=="cube" and max(dx,dy,h)>1.22*min(dx,dy,h):
            return replace(partial,reason="inconsistent_cube_dimensions")
        geom = {"notebook":"thin_cuboid_fit","package":"upright_cuboid_fit","cube":"upright_cube_fit"}[category]
        # AABB in world axes. Yaw, hidden corners and thickness below the table are unobserved.
        return ShapeEstimate(surface,bounds,(float((low[0]+high[0])/2),float((low[1]+high[1])/2),table_m+h/2),
                             (float(dx+.004),float(dy+.004),h),.007,geom,upright_axis_world=(0.,0.,1.))
    if category in {"bottle","container"}:
        # The widest band should constrain footprint. A tapered top alone is insufficient.
        band = points[(points[:,2]<table_m+.80*h)&(points[:,2]>table_m+.12*h)]
        if len(band)<min_points or span < .35*h or h < .036:
            return replace(partial,reason="insufficient_visible_sidewall")
        lo,hi = np.quantile(band[:,:2],(.015,.985),axis=0)
        broader = hi-lo
        if min(broader) < .017 or min(broader)/max(broader)<.62:
            return replace(partial,reason="asymmetric_or_occluded_sidewall")
        measured = np.maximum(broader,np.array((dx,dy)))
        diameter = float(max(measured)+.004)
        axis_xy = (low[:2]+high[:2])/2
        uncertainty = float(.006+abs(measured[0]-measured[1])/2)
        if uncertainty>.014:
            return replace(partial,reason="uncertain_cylinder_footprint")
        return ShapeEstimate(surface,bounds,(float(axis_xy[0]),float(axis_xy[1]),table_m+h/2),
                             (diameter,diameter,h),uncertainty,"upright_cylinder_fit",upright_axis_world=(0.,0.,1.))
    if category in {"apple","sphere","orange"}:
        shift = np.mean(points,axis=0)
        centered = points-shift
        system = np.column_stack((2*centered,np.ones(len(points))))
        try:
            estimate,_,rank,_ = np.linalg.lstsq(system,np.sum(centered**2,axis=1),rcond=None)
        except np.linalg.LinAlgError:
            return replace(partial,reason="sphere_fit_failed")
        center = estimate[:3]+shift
        residual = np.linalg.norm(points-center,axis=1)
        radius = float(np.median(residual))
        if (rank<4 or not .013<radius<.09 or min(dx,dy,span)<.80*radius
                or abs(center[2]-radius-table_m)>.010
                or np.median(abs(residual-radius))>.0035):
            return replace(partial,reason="sphere_fit_unsupported")
        return ShapeEstimate(surface,bounds,tuple(map(float,center)),(2*radius,)*3,.010,"sphere_fit")
    return partial


def depth_regions(frame: RGBDFrame, table_m: float, *, bounds: tuple, min_area: int = 32) -> tuple[Detection,...]:
    """Classical depth foreground segments carry no semantic category evidence."""
    yy,xx = np.nonzero(frame.calibration.valid_depth(frame.depth_m))
    points = reconstruct_world(frame.calibration,np.column_stack((xx,yy)),frame.depth_m[yy,xx])
    x0,y0,x1,y1 = bounds
    good = ((points[:,0]>=x0)&(points[:,0]<=x1)&(points[:,1]>=y0)&(points[:,1]<=y1)
            &(points[:,2]>table_m+.006)&(points[:,2]<table_m+.23))
    mask = np.zeros(frame.depth_m.shape,np.uint8)
    mask[yy[good],xx[good]]=1
    _,labels,stats,centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    result = []
    for i,(x,y,w,h,area) in enumerate(stats):
        if i and area>=min_area and w>=5 and h>=5:
            region = labels[y:y+h,x:x+w]==i
            result.append(Detection("object","unknown",(int(x),int(y),int(x+w),int(y+h)),
                                    tuple(map(float,centroids[i])),region,int(area),frame.frame_id))
    return tuple(result)
