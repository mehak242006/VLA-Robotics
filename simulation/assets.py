"""Spawn registry assets as dynamic rigid bodies with conservative convex collisions."""
import math

import pybullet as bullet

from .environments import Asset


def spawn(client: int, asset: Asset, xy: tuple[float,float], table_z: float) -> int:
    """Place a Z-up asset with its nominal bottom above the tabletop."""
    dx, dy, dz = asset.dimensions_m
    arms = []
    if asset.shape == "mesh":
        mesh = str(asset.mesh_path())
        # Dynamic Bullet meshes use a convex hull without the concave-trimesh flag.
        shape = bullet.createCollisionShape(bullet.GEOM_MESH, fileName=mesh,
                                            meshScale=asset.scale, physicsClientId=client)
        visual = bullet.createVisualShape(bullet.GEOM_MESH, fileName=mesh,
                                         meshScale=asset.scale, physicsClientId=client)
    elif asset.shape in {"box","notebook"}:
        half = [dx/2,dy/2,dz/2]
        shape = bullet.createCollisionShape(bullet.GEOM_BOX,halfExtents=half,physicsClientId=client)
        if asset.shape == "notebook":
            arms = [(bullet.GEOM_BOX,0,0,half,(0,0,0),asset.rgba),
                    (bullet.GEOM_BOX,0,0,(dx*.475,dy*.48,dz*.34),(0,0,0),(.83,.81,.71,1))]
        else:
            visual = bullet.createVisualShape(bullet.GEOM_BOX,halfExtents=half,rgbaColor=asset.rgba,
                                             physicsClientId=client)
    else:
        cyl, box = bullet.GEOM_CYLINDER, bullet.GEOM_BOX
        if asset.shape == "bottle":
            arms = [(cyl,dx/2,dz*.70,(0,0,0),(0,0,-dz*.15),asset.rgba),
                    (cyl,dx*.29,dz*.21,(0,0,0),(0,0,dz*.305),asset.rgba),
                    (cyl,dx*.32,dz*.09,(0,0,0),(0,0,dz*.455),(.18,.19,.22,1))]
        elif asset.shape == "mug":
            arms = [(cyl,dy/2,dz,(0,0,0),(-(dx-dy)/2,0,0),asset.rgba),
                    (box,0,0,((dx-dy)*.54,.006,.004),(dy/2,0,dz*.25),asset.rgba),
                    (box,0,0,((dx-dy)*.54,.006,.004),(dy/2,0,-dz*.21),asset.rgba),
                    (box,0,0,(.004,.006,dz*.24),(dx/2-.004,0,dz*.02),asset.rgba)]
        elif asset.shape == "sphere":
            radius = min(dx,dy,dz)/2
            shape = bullet.createCollisionShape(bullet.GEOM_SPHERE,radius=radius,physicsClientId=client)
            visual = bullet.createVisualShape(bullet.GEOM_SPHERE,radius=radius,rgbaColor=asset.rgba,
                                             physicsClientId=client)
        else:
            arms = [(cyl,dx/2,dz,(0,0,0),(0,0,0),asset.rgba)]
    if arms:
        kinds,radii,lengths,extents,offsets,colors = map(list,zip(*arms))
        if asset.shape != "notebook":
            shape = bullet.createCollisionShapeArray(shapeTypes=kinds,radii=radii,lengths=lengths,
                                      halfExtents=extents,collisionFramePositions=offsets,physicsClientId=client)
        visual = bullet.createVisualShapeArray(shapeTypes=kinds,radii=radii,lengths=lengths,
                                 halfExtents=extents,visualFramePositions=offsets,rgbaColors=colors,physicsClientId=client)
    body = bullet.createMultiBody(asset.kilograms,shape,visual,(*xy,table_z+dz/2+.003),physicsClientId=client)
    if asset.shape == "mesh":
        texture = bullet.loadTexture(str(asset.mesh_path().with_name("texture_map.png")),physicsClientId=client)
        bullet.changeVisualShape(body,-1,textureUniqueId=texture,physicsClientId=client)
    bullet.changeDynamics(body,-1,lateralFriction=asset.friction,spinningFriction=.006,
                          rollingFriction=.003,restitution=0.,physicsClientId=client)
    return body


def validate_placement(config: dict, positions: tuple) -> None:
    """Screen nominal tabletop footprints, initial spacing and Cartesian XY bounds."""
    xt,yt = config["table"]["center_xy"]
    w,d,_ = config["table"]["size"]
    lo,hi = config["cartesian"]["workspace_min"],config["cartesian"]["workspace_max"]
    for i,(asset,(x,y)) in enumerate(positions):
        dx,dy,_ = asset.dimensions_m
        if (abs(x-xt)+dx/2 > w/2 or abs(y-yt)+dy/2 > d/2 or
                not lo[0]<=x<=hi[0] or not lo[1]<=y<=hi[1] or not math.isfinite(x+y)):
            raise ValueError(f"Out of bounds: {asset.identifier}")
        for other,(ox,oy) in positions[:i]:
            sx,sy,_ = other.dimensions_m
            if abs(x-ox)<(dx+sx)/2+.01 and abs(y-oy)<(dy+sy)/2+.01:
                raise ValueError(f"Initial footprints overlap: {asset.identifier}, {other.identifier}")
