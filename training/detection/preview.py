"""Contact sheet for the exported annotations."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def draw(root, output):
    index=json.loads((root/"split.json").read_text(encoding="utf-8"))
    levels={}
    for row in index["samples"]:
        if row["split"]=="train":
            levels.setdefault(row["environment"],[]).append(row)
    strips=[]
    for env, rows in levels.items():
        tiles=[]
        ranked=sorted(rows,key=lambda r: min(b["visible_pixels"] for b in r["boxes"]))
        for row in (ranked[0],ranked[len(ranked)//2],ranked[-1]):
            image=cv2.imread(str(root/"images/train"/(row["id"]+".png")))
            for box in row["boxes"]:
                a,b,c,d=box["bbox"]
                cv2.rectangle(image,(a,b),(c-1,d-1),(50,235,190),1)
                cv2.putText(image,box["category"],(a,max(12,b-3)),cv2.FONT_HERSHEY_SIMPLEX,.39,(25,250,230),1)
            cv2.putText(image,env,(6,18),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),1)
            tiles.append(image)
        strips.append(np.hstack(tiles))
    output.parent.mkdir(parents=True,exist_ok=True)
    if not cv2.imwrite(str(output),np.vstack(strips)):
        raise OSError(output)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path("."))
    parser.add_argument("--output",type=Path,default=Path("samples.png"))
    params=parser.parse_args()
    draw(params.root,params.output)


if __name__=="__main__":
    main()
