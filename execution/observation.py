"""Fresh RGB-D snapshots, task-local association, and depth-change checks."""
from dataclasses import asdict, dataclass, replace
import math
from time import perf_counter_ns

import numpy as np

from examples.environment_demo import observed_objects, scene_observation
from grounding.scene_objects import SceneObject
from planning.robot_mask import mask_robot
from planning.motion_schema import RobotState


@dataclass(frozen=True)
class Snapshot:
    obs: object
    camera: object
    robot: RobotState
    objects: tuple[SceneObject,...]
    camera_kind: str
    elapsed_ms: float

    def summary(self):
        f=self.obs.rgbd
        valid=np.isfinite(f.depth_m)
        return dict(id=self.robot.scene_id, timestamp_s=f.simulation_time,
                    calibration=self.obs.metadata(), viewpoint=self.camera_kind,
                    depth_valid_fraction=float(valid.mean()),
                    objects=[dict(id=o.observation_id,color=o.color,category=o.category,world=o.world,base=o.base,
                                  dimensions=o.dimensions,uncertainty_m=o.uncertainty_m,geometry=o.geometry,
                                  localization_reason=o.localization_reason,
                                  detection=o.detection.record()) for o in self.objects])


class ObservationManager:
    def __init__(self,scene,table,mode,detector,clip):
        self.scene=scene
        self.table=table
        self.mode=mode
        self.detector=detector
        self.clip=clip
        self.serial=0
        self.elapsed_ms=0.
        self.count=0

    def capture(self,alternate=False):
        t=perf_counter_ns()
        scene=self.scene
        raw=scene_observation(scene,viewpoint=alternate)
        raw=replace(raw,rgbd=replace(raw.rgbd,frame_id=self.serial))
        self.serial+=1
        measured=RobotState(scene.robot.get_joint_positions(),scene.robot.get_joint_velocities(),
                            scene.robot.get_gripper_width(),f"{raw.episode_id}:{raw.rgbd.frame_id}",
                            raw.rgbd.frame_id,raw.rgbd.simulation_time)
        masked=mask_robot(raw,measured.positions_rad,measured.jaw_width_m)
        objects=observed_objects(masked,self.table,scene.spec.identifier,self.mode,self.detector,classifier=self.clip)
        elapsed=(perf_counter_ns()-t)/1e6
        self.elapsed_ms+=elapsed
        self.count+=1
        viewpoint = "opposite" if alternate == "opposite" else "oblique" if alternate else "configured"
        return Snapshot(masked,raw,measured,objects,viewpoint,elapsed)


@dataclass(frozen=True)
class Association:
    status: str
    matched: SceneObject | None
    candidate_ids: tuple[str,...]
    distance_m: float | None = None


def _appearance(item):
    pixels=item.crop
    mask=item.detection.mask
    if mask is not None and mask.shape==pixels.shape[:2] and mask.any():
        pixels=pixels[mask]
    pixels=pixels.reshape(-1,3)
    return np.median(pixels,axis=0)/255 if len(pixels) else None


def associate(expected,objects,options,*,predicted=None,gate=None):
    """Relate one task-local identity to fresh observations with an ambiguity band."""
    origin=predicted if predicted is not None else expected.world
    if origin is None:
        return Association("lost",None,())
    limit=options["association_gate_m"] if gate is None else gate
    ref=_appearance(expected)
    choices=[]
    for obj in objects:
        if obj.world is None:
            continue
        if expected.color and obj.color and expected.color!=obj.color:
            continue
        if expected.category and obj.category and expected.category!=obj.category:
            continue
        distance=math.dist(origin,obj.world)
        noise=(expected.uncertainty_m or .007)+(obj.uncertainty_m or .007)
        if distance>limit+noise:
            continue
        art=_appearance(obj)
        color_error=0. if ref is None or art is None else min(.025,float(np.linalg.norm(ref-art))*.040)
        choices.append((distance+color_error,distance,obj))
    rank=sorted(choices,key=lambda x:(x[0],x[2].observation_id))
    ids=tuple(x[2].observation_id for x in rank)
    if not rank:
        return Association("predicted" if predicted is not None else "lost",None,())
    if len(rank)>1 and rank[1][0]-rank[0][0]<=options["ambiguity_margin_m"]:
        return Association("ambiguous",None,ids)
    return Association("confirmed",rank[0][2],ids,rank[0][1])


def depth_change(before,after,delta,*,ignore_world=(),corridor=()):
    """Count new nearer returns on corresponding rays in the same calibration.

    Robot-masked and newly occluded pixels are excluded. During transport only
    changes near the upcoming TCP corridor count, with the expected payload
    volume removed. Changed-view snapshots need a geometric reassociation.
    """
    a,b=before.obs,after.obs
    if a.calibration_id!=b.calibration_id:
        return 0
    d0,d1=a.rgbd.depth_m,b.rgbd.depth_m
    stable=np.isfinite(d0)&np.isfinite(d1)
    pixels=np.argwhere(stable&(d0-d1>delta))
    if not len(pixels):
        return 0
    if not ignore_world and not corridor:
        return len(pixels)
    row,col=pixels.T
    cal=b.rgbd.calibration
    world=cal.camera_to_world_points(cal.back_project_pixels(np.column_stack((col,row)),d1[row,col]))
    keep=np.ones(len(world),dtype=bool)
    for center,radius in ignore_world:
        keep&=np.linalg.norm(world-center,axis=1)>radius
    if corridor:
        nearby=np.zeros(len(world),dtype=bool)
        for point in corridor:
            nearby|=np.linalg.norm(world-point,axis=1)<.125
        keep&=nearby
    return int(np.count_nonzero(keep))
