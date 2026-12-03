"""Grounding regressions with offline fixtures and opt-in pretrained CLIP."""
import os
import json
from dataclasses import replace
from pathlib import Path
import numpy as np
import pytest
from grounding.frames import AXES, RobotFrame
from grounding.grounder import Grounder
from grounding.scene_objects import SceneObject, observe
from grounding.semantic_matcher import normalize
from language.baseline_decomposer import BaselineDecomposer
from language.schema import Command
from language.validation import descriptor
from perception import RGBDCamera
from perception.detector import Detection
from simulation import SimulationEnvironment
from scripts.validate_language_dataset import validate
from examples.grounding_demo import base_frame, perception
from examples.grounding_evaluation import associate

def obj(i,color,y,category=None,size=.05):
    return SceneObject(str(i),0,Detection("block",color,(0,0,8,8),(3,3),None,None),category,color,
                       np.zeros((8,8,3),np.uint8),(0,y,.6),(0,y,0),(size,)*3,geometry="upright_cube_fit")

def task(text):
    return BaselineDecomposer().decompose(text).task

def test_frames_and_backward_defaults():
    frame = RobotFrame((2,3,4),((0,-1,0),(1,0,0),(0,0,1)))
    np.testing.assert_allclose(frame.from_world(frame.to_world((.2,.1,.3))),(.2,.1,.3))
    assert AXES["left"]==(0,1,0) and AXES["right"]==(0,-1,0)
    assert Command("old").spatial_frame == task("Lift the cube").spatial_frame == "robot_base"

def test_grounding_ambiguity_groups_missing_and_stale():
    objects=(obj(1,"blue",.2),obj(2,"blue",-.3,size=.04),obj(3,"red",0))
    engine=Grounder()
    assert engine.ground(task("Lift the blue cube"),objects,0).status=="ambiguous_target"
    assert engine.ground(task("Lift the purple cube"),objects,0).status=="object_not_found"
    assert engine.ground(task("Lift the blue cube"),objects,1).status=="stale_frame"
    assert engine.ground(task("Lift both blue cubes"),objects,0).steps[0].targets[0].ids==("1","2")
    assert engine.ground(task("Lift all blue cubes"),objects,0).status=="requires_scene_information"
    for text,chosen in (("Lift the leftmost blue cube","1"),("Lift the rightmost blue cube","2"),
                        ("Lift the smallest blue cube","2")):
        assert engine.ground(task(text),objects,0).steps[0].targets[0].ids==(chosen,)

def test_hybrid_conflict_semantic_scores_and_failure():
    class Model:
        def scores(self,phrase,objects): return {"1":.32,"2":.9}
    objects=(obj(1,"blue",0),obj(2,"red",1))
    d=descriptor("blue cube")[0]
    assert Grounder("hybrid",Model()).match(d,objects).ids==("1",)
    assert Grounder("semantic",Model()).match(d,objects).ids==("2",)
    class Failure:
        def scores(self,*args): raise RuntimeError("unavailable")
    assert Grounder("hybrid",Failure()).match(d,objects).status=="neural_inference_failure"
    np.testing.assert_allclose(normalize([[3,4]]) @ normalize([[0,2]]).T, [[.8]])

def test_relations_constraints_capability_and_freshness():
    objects=(obj(1,"blue",0),obj(2,"red",1),obj(3,"green",2))
    engine=Grounder()
    outcome=engine.ground(task("Move the blue cube beside the red cube, then place the green cube behind the blue cube"),objects,0)
    assert outcome.status=="success" and outcome.steps[1].fresh_observation_required
    assert outcome.steps[1].references[0].ids==("1",)
    outcome=engine.ground(task("Place the red cube between the blue cube and the green cube without disturbing the green cube"),objects,0)
    assert [m.ids for m in outcome.steps[0].references]==[("1",),("3",)]
    assert outcome.steps[0].constraints[0].ids==("3",)
    outcome=engine.ground(task("Place the red cube on top of the blue cube"),objects,0)
    assert outcome.status=="success" and outcome.steps[0].capability=="unsupported_physical_capability"
    assert engine.ground(replace(task("Lift the cube"),spatial_frame="camera_optical"),objects,0).status=="unsupported_spatial_frame"

def test_geometry_not_inferred_from_color():
    item=replace(obj(1,"green",0),geometry=None,dimensions=None,world=None,base=None)
    assert Grounder().match(descriptor("green sphere")[0],(item,)).status=="unsupported_attribute"
    item=replace(item,category="sphere")
    out=Grounder().ground(task("Lift the green sphere"),(item,),0)
    assert out.status=="success" and out.steps[0].capability=="unsupported_physical_capability"

def test_rgbd_viewpoint_invariance():
    chosen=[]
    with SimulationEnvironment(seed=42) as scene:
        scene.step(180)
        for position in ((.36,-.12,1.94),(.58,-.42,1.65)):
            with RGBDCamera(scene) as cam:
                cfg=replace(cam.config,position=position)
            with RGBDCamera(scene,cfg) as cam:
                frame=cam.capture()
            ds,est,_=perception(frame,"classical")
            objects=observe(frame,ds,est,base_frame(scene),"classical")
            assert objects[0].observation_id.startswith("frame-0-object-")
            outcome=Grounder().ground(task("Lift the leftmost cube"),objects,frame.frame_id)
            assert outcome.status=="success"
            chosen.append(next(o.color for o in objects if o.observation_id in outcome.steps[0].targets[0].ids))
    assert chosen[0]==chosen[1]

def test_annotation_split_validation():
    path=Path(__file__).resolve().parents[1]/"datasets/language/seed_examples.jsonl"
    rows=[json.loads(line) for line in path.read_text().splitlines()]
    assert len(rows)==120 and not validate(rows)
    assert any("family crosses" in e for e in validate([rows[0],dict(rows[1],split="train")]))

@pytest.mark.skipif(os.environ.get("VLA_REAL_GROUNDING_TEST")!="1",reason="Optional CLIP weights")
def test_real_clip():
    from grounding.semantic_matcher import ClipMatcher
    m=ClipMatcher()
    with SimulationEnvironment() as scene:
        scene.step(180)
        with RGBDCamera(scene) as cam:
            f=cam.capture()
        d,e,_=perception(f,"classical")
        observations=observe(f,d,e,base_frame(scene),"classical")
    scores=m.scores("blue block",observations)
    assert len(scores)==4 and all(-1 <= v <= 1 for v in scores.values())

