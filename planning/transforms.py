"""Rigid transforms expressed as T_reference_subject, metres and XYZW."""
from dataclasses import dataclass
import math

import numpy as np
import pybullet as bullet

from grounding.frames import Point3
from spatial.contracts import Quaternion


@dataclass(frozen=True)
class Transform:
    position_m: Point3
    orientation_xyzw: Quaternion = (0.,0.,0.,1.)

    def __post_init__(self) -> None:
        pos, q = self.position_m,self.orientation_xyzw
        if len(pos)!=3 or len(q)!=4 or not all(math.isfinite(x) for x in (*pos,*q)):
            raise ValueError("Expected finite translation and XYZW quaternion")
        norm=math.hypot(*q)
        if not norm:
            raise ValueError("Zero quaternion")
        object.__setattr__(self,"position_m",tuple(pos))
        object.__setattr__(self,"orientation_xyzw",tuple(x/norm for x in q))

    def point(self, point: Point3) -> Point3:
        matrix=np.asarray(bullet.getMatrixFromQuaternion(self.orientation_xyzw)).reshape(3,3)
        return tuple(map(float,matrix @ point + self.position_m))

    def compose(self, other: "Transform") -> "Transform":
        """Compose T_A_B with T_B_C to produce T_A_C."""
        _,q=bullet.multiplyTransforms((0,0,0),self.orientation_xyzw,(0,0,0),other.orientation_xyzw)
        return Transform(self.point(other.position_m),q)

    def inverse(self) -> "Transform":
        x,y,z,w=self.orientation_xyzw
        inverse=Transform((0.,0.,0.),(-x,-y,-z,w))
        return Transform(inverse.point(tuple(-v for v in self.position_m)),inverse.orientation_xyzw)

    def raised(self, dz: float) -> "Transform":
        x,y,z=self.position_m
        return Transform((x,y,z+dz),self.orientation_xyzw)
