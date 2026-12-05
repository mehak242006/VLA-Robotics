"""Explicit RGB-only supervised detector for trusted project checkpoints."""
from math import ceil, floor, isfinite
from pathlib import Path
from time import perf_counter

import numpy as np

from training.detection.config import checkpoint_metadata
from .detector import Detection, validate_rgb


PROFILES = ("original", "foreground", "duplicate", "verification", "stabilized", "boundary",
            "identity-verification")


def stabilization_options(profile):
    if profile not in PROFILES:
        raise ValueError(f"Unknown supervised profile: {profile}")
    return dict(depth_edges=profile in {"foreground","stabilized"},
                merge_identical_depth=profile in {"duplicate","stabilized","identity-verification"},
                extra_lift_view=profile in {"verification","stabilized","identity-verification"},
                recover_boundary=profile=="boundary")


def unique_depth_components(outputs):
    """Collapse repeat predictions of the exact same observed component."""
    kept={}
    unique=[]
    for output in outputs:
        item=output.detection
        if item.mask_source not in {"heuristic_depth_foreground","depth_layer_foreground"} or item.mask is None:
            unique.append(output)
            continue
        key=(item.object_class,item.bbox,item.mask.shape,item.mask.tobytes())
        if key not in kept:
            kept[key]=len(unique)
            unique.append(output)
        elif (item.confidence or 0) > (unique[kept[key]].detection.confidence or 0):
            unique[kept[key]]=output
    return tuple(unique)


def typed_boxes(boxes, scores, classes, names, width, height, frame_id, version, elapsed_ms):
    items=[]
    for coordinates, score, identifier in zip(boxes,scores,classes,strict=True):
        if not (all(isfinite(float(v)) for v in (*coordinates,score,identifier))
                and 0 <= score <= 1 and float(identifier).is_integer() and 0 <= int(identifier) < len(names)):
            raise ValueError("Invalid supervised output")
        left,top,right,bottom = coordinates
        if left >= right or top >= bottom:
            continue
        l,t = max(0,floor(left)),max(0,floor(top))
        r,b = min(width,ceil(right)),min(height,ceil(bottom))
        if l < r and t < b:
            items.append(Detection(names[int(identifier)],"unknown",(l,t,r,b),((l+r)/2,(t+b)/2),
                                   None,None,frame_id,float(score),model_version=version,inference_ms=elapsed_ms))
    return tuple(items)


class SupervisedDetector:
    def __init__(self, weights, *, device="cpu", trusted=False, confidence=.25, merge_identical_depth=False,
                 depth_edges=False, extra_lift_view=False, recover_boundary=False):
        if weights is None:
            raise FileNotFoundError("Supervised detection requires --supervised-weights")
        self.metadata=checkpoint_metadata(Path(weights))
        if not trusted:
            raise ValueError("Use only reviewed checkpoint artifacts and explicitly acknowledge trust")
        if not 0 < confidence < 1:
            raise ValueError("Confidence must lie strictly between zero and one")
        from ultralytics import YOLO
        self.model=YOLO(str(weights),task="detect")
        self.names=self.metadata["names"]
        if [self.model.names[i] for i in range(len(self.model.names))] != self.names:
            raise ValueError("Model class indices differ from the verified sidecar")
        self.device = 0 if device=="cuda" else None if device=="auto" else device
        self.confidence=confidence
        self.last_inference_ms=None
        self.merge_identical_depth=merge_identical_depth
        self.depth_edges=depth_edges
        self.extra_lift_view=extra_lift_view
        self.recover_boundary=recover_boundary

    def detect(self, rgb, *, frame_id=None):
        validate_rgb(rgb)
        start=perf_counter()
        result,=self.model.predict(np.ascontiguousarray(rgb[:,:,::-1]),imgsz=640,device=self.device,
                                   conf=self.confidence,verbose=False)
        elapsed=(perf_counter()-start)*1000
        self.last_inference_ms=elapsed
        boxes=result.boxes
        return typed_boxes(boxes.xyxy.cpu().numpy(),boxes.conf.cpu().numpy(),boxes.cls.cpu().numpy(),
                           self.names,rgb.shape[1],rgb.shape[0],frame_id,
                           f"{self.metadata['architecture']}:{self.metadata['sha256'][:12]}",elapsed)
