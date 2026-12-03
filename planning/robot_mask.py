"""Remove depth returns confirmed by an independent render of the known Panda model."""
from dataclasses import replace

import numpy as np
import pybullet as bullet
import pybullet_data

from perception.camera import depth_buffer_to_meters
from simulation.robot import PANDA_URDF


def mask_robot(obs, joints, gripper_width, *, agreement_m=.005):
    """Preserve nearer obstacles and mark occluded space unobserved.

    Uses robot kinematics, camera calibration and observed pixel depth. The
    scratch scene contains the Panda only and has no object segmentation.
    """
    frame=obs.rgbd
    cal=frame.calibration
    k=cal.intrinsics
    view=(np.diag((1.,-1.,-1.,1.))@cal.extrinsics.world_to_camera).ravel(order="F").tolist()
    n,f=cal.near,cal.far
    projection=bullet.computeProjectionMatrix(-k.cx*n/k.fx,(k.width-k.cx)*n/k.fx,
                                              -(k.height-1-k.cy)*n/k.fy,(k.cy+1)*n/k.fy,n,f)
    client=bullet.connect(bullet.DIRECT)
    try:
        bullet.setAdditionalSearchPath(pybullet_data.getDataPath(),physicsClientId=client)
        r=obs.base.rotation
        q=bullet.getQuaternionFromEuler((0,0,float(np.arctan2(r[1][0],r[0][0]))))
        model=bullet.loadURDF(PANDA_URDF,basePosition=obs.base.origin,baseOrientation=q,
                              useFixedBase=True,physicsClientId=client)
        arm=iter(joints)
        for index in range(bullet.getNumJoints(model,physicsClientId=client)):
            kind=bullet.getJointInfo(model,index,physicsClientId=client)[2]
            if kind in (bullet.JOINT_REVOLUTE,bullet.JOINT_PRISMATIC):
                position=next(arm) if kind==bullet.JOINT_REVOLUTE else gripper_width/2
                bullet.resetJointState(model,index,position,physicsClientId=client)
        _,_,_,depth,_=bullet.getCameraImage(k.width,k.height,view,projection,renderer=bullet.ER_TINY_RENDERER,
                                          flags=bullet.ER_NO_SEGMENTATION_MASK,physicsClientId=client)
    finally:
        bullet.disconnect(client)
    known=depth_buffer_to_meters(np.asarray(depth).reshape(k.height,k.width),n,f)
    matched=np.isfinite(known)&np.isfinite(frame.depth_m)&(abs(known-frame.depth_m)<=agreement_m)
    rgb=frame.rgb.copy()
    rgb[matched]=128
    return replace(obs,rgbd=replace(frame,rgb=rgb,depth_m=np.where(matched,np.nan,frame.depth_m),
                                   depth_buffer=np.where(matched,np.nan,frame.depth_buffer)))
