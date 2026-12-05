"""Generate two independent offline robustness cohorts with different layouts."""
import math
from pathlib import Path

import pybullet as p

from datasets.common import dump, protected, records
from datasets.vision import capture
from simulation.environments import create_environment, list_environments
from simulation.objects import create_box
from .config import settings

BASE=Path("outputs/phase10b1/robustness")


def generate():
    forbidden=set(protected()["seeds"])
    forbidden.update(r["seed"] for r in records(Path("data/phase10a/vision.jsonl")))
    for novel in (False,True):
        root=BASE/("novel-cube-instances" if novel else "familiar-assets")
        samples=[]
        for e,env in enumerate(list_environments()):
            for layout in range(4):
                seed=932000+100*e+layout+1000*int(novel)
                if seed in forbidden:
                    raise ValueError("Robustness seed overlaps historical data")
                with create_environment(env,seed=seed) as scene:
                    scene.step(90)
                    bodies=scene.block_ids|scene.asset_ids
                    positions=[]
                    for i,body in enumerate(bodies.values()):
                        center,rotation=p.getBasePositionAndOrientation(body,physicsClientId=scene.client_id)
                        shift=((-.012 if i%2 else .012),(.015 if layout%2 else -.015),0)
                        moved=tuple(a+b for a,b in zip(center,shift))
                        positions.append(moved)
                        angles=p.getEulerFromQuaternion(rotation)
                        changed=p.getQuaternionFromEuler((*angles[:2],angles[2]+math.radians(12+9*layout)))
                        p.resetBasePositionAndOrientation(body,moved,changed,physicsClientId=scene.client_id)
                    diameters={}
                    if novel:
                        offsets=[(.10,y) for y in (-.20,-.07,.06,.19)]+[(.23,y) for y in (-.20,-.07,.06,.19)]
                        choices=[(x,y) for x,y in offsets if all(math.hypot(a-x,b-y)>.075 for a,b,_ in positions)]
                        for k,(x,y) in enumerate(choices[:2]):
                            size=(.028,.036)[k]
                            name=f"novel-cube-{k}"
                            scene.block_ids[name]=create_box(scene.client_id,(size,)*3,(x,y,scene.table_height+size/2),
                                                             ((.63,.18,.73,1.),(.10,.69,.72,1.))[k],0.)
                            diameters[name]=size
                    for view in (0,1):
                        identifier=f"{env}-{seed}-{view}"
                        scratch=root/"render"/identifier
                        row=capture(scene,scratch,view,camera_shift=(.05,.12,-.19) if view==0 else (.36,-.32,-.37),
                                    light_scale=.66 if view==0 else 1.18)
                        folder=root/"images"/"val"
                        folder.mkdir(parents=True,exist_ok=True)
                        (scratch/"rgb.png").replace(folder/(identifier+".png"))
                        boxes=[]
                        for obj in row["objects"]:
                            if obj["bbox_xyxy"] is None:
                                continue
                            label=obj["asset"].split("/")[-1]
                            boxes.append({"category":obj["category"],"bbox":obj["bbox_xyxy"],
                                          "asset":obj["asset"],"novel":label in diameters,
                                          "dimensions_m":[diameters[label]]*3 if label in diameters else obj["dimensions_m"]})
                        samples.append({"id":identifier,"seed":seed,"split":"val","environment":env,
                                        "camera":row["camera_position"],"brightness":.66 if view==0 else 1.18,
                                        "boxes":boxes})
        dump(root/"split.json",{"taxonomy":settings()["names"],"samples":samples})


if __name__=="__main__":
    generate()
