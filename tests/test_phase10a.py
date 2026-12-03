"""Small Phase 10A regressions with actual camera observations."""
import json

import cv2
import numpy as np
import pytest

from datasets.annotations import apply_review
from datasets.common import dump, fingerprint, protected, split, write_records
from datasets.public import coco_local
from datasets.quality import bundle, optical_points, validate_frame, verify_bundle
from datasets.vision import capture
from simulation.environments import create_environment


def test_synthetic_camera_and_masks_are_reproducible(tmp_path):
    frames = []
    for folder in ("a","b"):
        with create_environment("benchmark",seed=100000) as scene:
            scene.step(90)
            frame = capture(scene,tmp_path/folder,0)
            frame.update(id=folder,path=folder,frame="world")
            rgb,depth,mask = validate_frame(tmp_path,frame)
            assert rgb.shape == (240,320,3)
            assert np.count_nonzero(depth)
            assert len(np.unique(mask)) > 1
            frames.append(frame)
    assert frames[0]["sha256"] == frames[1]["sha256"]
    frames[0]["objects"][0]["bbox_xyxy"] = [0,0,1,1]
    with pytest.raises(ValueError,match="box"):
        validate_frame(tmp_path,frames[0])


def test_coco_filter_preserves_source_annotation_and_rights(tmp_path):
    rgb = tmp_path/"tiny.jpg"
    assert cv2.imwrite(str(rgb), np.zeros((16, 32, 3), dtype=np.uint8))
    source, output = tmp_path/"instances_val2017.json", tmp_path/"export.json"
    box = {"id":8,"image_id":2,"category_id":44,"bbox":[1,1,3,3],"iscrowd":0}
    dump(source, {"categories":[{"id":44,"name":"bottle"}],"images":[{"id":2,"height":16,"width":32,
                  "file_name":"tiny.jpg","license":9}],"licenses":[{"id":9,"name":"fixture"}],"annotations":[box]})
    assert coco_local(source,tmp_path,output,1)==1
    result = json.loads(output.read_text())
    assert result["annotations"] == [box]
    assert result["images"][0]["sha256"] == fingerprint(rgb)
    assert result["licenses"][0]["id"] == 9


def test_unattributed_reviews_fail_without_mutating_source(tmp_path):
    path = tmp_path/"language.jsonl"
    write_records(path,[{"id":"a","instruction":"Lift the cup","review_status":"unreviewed"}])
    source = fingerprint(path)
    input_path = tmp_path/"review.jsonl"
    write_records(input_path,[{"id":"a","instruction":"Lift the cup","decision":"accept","reviewer":""}])
    with pytest.raises(ValueError,match="reviewer"):
        apply_review(tmp_path,input_path)
    assert fingerprint(path) == source


def test_historical_inventory_and_group_split():
    audit = protected()
    assert 1260 in audit["seeds"]
    assert 100000 not in audit["seeds"]
    assert "benchmarks/phase8.json" in audit["files"]
    groups = [f"household-{seed}" for seed in range(100000,100050)]
    assert {split(group) for group in groups} == {"train","validation","test"}


def test_optical_points_keep_units_and_skip_missing_depth():
    depths = np.array([[0,1000],[2000,500]],dtype=np.uint16)
    mask = np.array([[True,True],[True,False]])
    assert np.allclose(optical_points(depths,mask,[2,4,0,0]),[[.5,0,1],[0,.5,2]])


def test_bundle_round_trip_and_checksum(tmp_path):
    root = tmp_path/"data"
    info = root/"vision"/"fixture.json"
    dump(info,{"test":True})
    output = tmp_path/"synthetic.zip"
    assert bundle(root,output)>0
    assert verify_bundle(output)==1
