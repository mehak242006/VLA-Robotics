import json
from pathlib import Path

import numpy as np
import pytest

from perception.supervised_detector import SupervisedDetector, typed_boxes
from training.detection.config import PUBLIC, checkpoint_metadata, digest, settings
from training.detection.evaluate import public_box, score
from training.detection.export import manifest_check, normalized_box


def test_taxonomy_and_public_conversions():
    assert settings()["names"] == ["apple","bottle","container","cube","mug","notebook","package"]
    assert "Book" not in PUBLIC and "Pitcher (Container)" not in PUBLIC
    assert public_box({"bbox":[1,2,3,4]},9,8) == (1,2,4,6)
    assert normalized_box((0,10,100,30),100,40) == (.5,.5,1.,.5)
    with pytest.raises(ValueError,match="Invalid source"):
        normalized_box((0,0,101,30),100,40)


def test_box_protocol_and_missing_backend():
    items=typed_boxes([(-1.,2.,8.2,12.),(6.,3.,2.,9.)],[.9,.7],[1.,1.],settings()["names"],
                      10,10,20,"trusted-project",1.5)
    assert len(items)==1 and items[0].object_class=="bottle"
    assert items[0].bbox==(0,2,9,10)
    assert items[0].mask is None and items[0].mask_source is None
    assert items[0].record()["model_version"]=="trusted-project" and items[0].frame_id==20
    with pytest.raises(FileNotFoundError,match="supervised-weights"):
        SupervisedDetector(None)
    with pytest.raises(ValueError,match="Invalid supervised"):
        typed_boxes([(0,1,2,3)],[.5],[float("nan")],settings()["names"],10,10,20,"m",1.)


def test_checkpoint_mismatch_before_any_pickle_load(tmp_path):
    path=tmp_path/"untrusted.pt"
    path.write_bytes(b"data for hash contract test only")
    cfg=settings()
    data={key:cfg[key] for key in ("architecture","taxonomy_version","dataset_version","names")}
    data.update(phase="supervised_finetuned",sha256=digest(path),training={"epochs":1},
                dependencies={"ultralytics":"test"},validation={"map50":0},
                dataset_manifest_sha256="0"*64)
    path.with_suffix(".json").write_text(json.dumps(data),encoding="utf-8")
    assert checkpoint_metadata(path)["names"]==cfg["names"]
    with pytest.raises(ValueError,match="explicitly acknowledge trust"):
        SupervisedDetector(path)
    data["names"]=list(reversed(data["names"]))
    path.with_suffix(".json").write_text(json.dumps(data),encoding="utf-8")
    with pytest.raises(ValueError,match="names"):
        checkpoint_metadata(path)


def test_manifest_integrity_and_notebook_syntax(tmp_path):
    item=tmp_path/"item.txt"
    item.write_text("content")
    (tmp_path/"SHA256.json").write_text(json.dumps({"item.txt":digest(item)}),encoding="utf-8")
    assert manifest_check(tmp_path)==1
    item.write_text("changed")
    with pytest.raises(ValueError,match="corrupt"):
        manifest_check(tmp_path)
    folder=Path(__file__).resolve().parents[1]/"notebooks"
    for name in ("colab","kaggle"):
        notebook=json.loads((folder/f"phase10b1_detection_{name}.ipynb").read_text(encoding="utf-8"))
        for cell in notebook["cells"]:
            if cell["cell_type"]=="code":
                assert cell["execution_count"] is None
                compile("".join(cell["source"]),name,"exec")


def test_metrics_match_once_and_public_negative_unknown():
    actual=[
        {"id":"one","truth":[("apple",(0,0,10,10))],
         "predictions":[("apple",.9,(0,0,10,10)),("apple",.8,(0,0,10,10))]},
        {"id":"two","truth":[],"predictions":[("apple",.7,(0,0,10,10))]},
    ]
    scored=score(actual,["apple"],.25)
    assert (scored["tp"],scored["fp"],scored["fn"])==(1,2,0)
    assert scored["map50"]==1.
    assert score(actual,["apple"],.25,positive_images_only=True)["fp"]==1


def test_supervised_localization_returns_unknown_without_observed_foreground():
    from dataclasses import replace
    from examples.environment_demo import observed_objects,scene_observation
    from simulation.environments import create_environment
    from spatial.geometry import Tabletop

    with create_environment("benchmark",seed=42) as scene:
        observation=scene_observation(scene)
        frame=replace(observation.rgbd,depth_m=np.full_like(observation.rgbd.depth_m,np.nan))
        observation=replace(observation,rgbd=frame)
        boxes=typed_boxes([(10,20,56,60)],[.8],[1.],settings()["names"],frame.width,frame.height,
                          frame.frame_id,"m",1.)
        item,=observed_objects(observation,Tabletop.from_config(scene.config),"benchmark","supervised_yolo",
                               predictions=boxes)
        assert item.category=="bottle" and item.world is None and item.detection.mask is None


def test_recovery_rejects_unsafe_archive_before_extraction(tmp_path):
    from zipfile import ZipFile
    from training.detection.recover import inspect
    unsafe=tmp_path/"unsafe.zip"
    with ZipFile(unsafe,"w") as archive:
        archive.writestr("../escape.txt","bad")
    with pytest.raises(ValueError,match="Unsafe"):
        inspect(unsafe,5,{},tmp_path/"run")
    assert not (tmp_path/"run").exists()


def test_genuine_selected_supervised_cpu_inference():
    import os
    if os.environ.get("VLA_REAL_SUPERVISED_TEST") != "1":
        pytest.skip("Opt in only for the verified local training artifact")
    import cv2
    import torch
    from training.detection.recover import ROOT
    torch.set_num_threads(2)
    freeze=json.loads((ROOT/"frozen-selection.json").read_text())
    checkpoint=Path(freeze["checkpoint"])
    assert digest(checkpoint)==freeze["sha256"]
    detector=SupervisedDetector(checkpoint,trusted=True)
    source=next(Path("data/phase10b1/images/val").glob("*.png"))
    rgb=cv2.cvtColor(cv2.imread(str(source)),cv2.COLOR_BGR2RGB)
    detections=detector.detect(rgb,frame_id=202)
    assert len(detections)>=3
    assert all(d.mask is None and d.frame_id==202 and d.model_version for d in detections)


def test_duplicate_depth_evidence_keeps_distinct_and_conflicting_observations():
    from dataclasses import replace
    from types import SimpleNamespace
    from perception.supervised_detector import unique_depth_components
    first,=typed_boxes([(0,0,3,3)],[.6],[1.],settings()["names"],10,10,20,"m",1.)
    first=replace(first,mask=np.eye(3,dtype=bool),mask_source="heuristic_depth_foreground")
    same=replace(first,confidence=.9)
    distinct=replace(first,mask=~first.mask)
    conflict=replace(first,object_class="container")
    unlocalized=replace(first,mask=None)
    values=(first,same,distinct,conflict,unlocalized)
    retained=unique_depth_components(tuple(SimpleNamespace(detection=item) for item in values))
    assert len(retained)==4 and retained[0].detection is same
    assert retained[1].detection is distinct and retained[2].detection is conflict
