"""Geometry, observation contracts, and production-boundary regressions."""
from dataclasses import replace
import json
import sys

import numpy as np
import pytest

from examples.spatial_evaluation import CASES, independent_checks
from examples.grounding_demo import base_frame, perception
from grounding.frames import RobotFrame
from grounding.grounder import Grounder
from grounding.scene_objects import SceneObject, observe
from language.baseline_decomposer import BaselineDecomposer
from perception import CameraConfig, RGBDCamera
from perception.detector import Detection
from simulation import SimulationEnvironment
from simulation.cartesian import CartesianController
from simulation.robot import PandaRobot
from spatial.contracts import Observation, Pose
from spatial.geometry import Rect, Tabletop, settings
from spatial.occupancy import Occupancy
from spatial.reasoner import solve
from spatial.relationships import measure


@pytest.fixture(scope="module")
def captured():
    with SimulationEnvironment(seed=42) as scene:
        scene.step(180)
        with RGBDCamera(scene) as camera:
            frame = camera.capture()
        obs = Observation("test",frame,base_frame(scene))
        detections, estimates, _ = perception(frame,"classical")
        objects = observe(frame,detections,estimates,obs.base,"classical")
        return obs, objects, Tabletop.from_config(scene.config)


def make_object(oid, color, world, obs, side=.05, uncertainty=0.):
    return SceneObject(oid,obs.rgbd.frame_id,Detection("cube",color,(0,0,1,1),(0,0),None,None),
                       "cube",color,np.zeros((1,1,3),np.uint8), world,obs.base.from_world(world),
                       (side,)*3,uncertainty_m=uncertainty,geometry="upright_cube_fit")


def process(text, obs, objects, table, **kwargs):
    task = BaselineDecomposer().decompose(text).task
    grounded = Grounder().ground(task,objects,obs.rgbd.frame_id)
    return solve(obs,objects,table,grounded,**kwargs)


def flat(table, fill=1):
    cells = np.full((120,90),fill,dtype=np.uint8)
    return Occupancy(table,.010,cells,np.zeros_like(cells,dtype=int),{})


def test_calibration_and_pose_contracts(captured):
    obs,_,_ = captured
    assert obs.error() is None
    t = np.asarray(obs.metadata()["T_world_robot_base"])
    np.testing.assert_allclose(t[:3,3],obs.base.origin)
    assert obs.metadata()["time_unit"] == "s"
    assert replace(obs,fresh=False).error()=="stale_observation"
    assert replace(obs,rgbd=replace(obs.rgbd,simulation_time=float("nan"))).error()=="invalid_observation"
    bad = replace(obs.rgbd.calibration.extrinsics,world_to_camera=np.zeros((4,4)))
    assert replace(obs,rgbd=replace(obs.rgbd,calibration=replace(obs.rgbd.calibration,extrinsics=bad))).error()=="invalid_calibration"
    assert Pose("tcp","world",(0.,0.,0.),(0.,0.,0.,3.)).orientation_xyzw==(0.,0.,0.,1.)
    with pytest.raises(ValueError):
        Pose("tcp","world",(0.,0.,0.),(0.,0.,0.,0.))
    base = RobotFrame((1.,2.,3.),((0.,-1.,0.),(1.,0.,0.),(0.,0.,1.)))
    np.testing.assert_allclose(base.from_world(base.to_world((.2,.3,.4))),(.2,.3,.4))


@pytest.mark.parametrize(("kind","inverse","offset"),(
    ("right of","left of",(0,-.1)),("left of","right of",(0,.1)),
    ("in front of","behind",(.1,0)),("behind","in front of",(-.1,0)),
))
def test_direction_signs(captured,kind,inverse,offset):
    obs,_,_ = captured
    rel = settings()["relations"]
    a = make_object("a","blue",(*offset,.625),obs)
    b = make_object("b","red",(0.,0.,.625),obs)
    assert measure(a,(b,),kind,"robot_base",rel).status=="true"
    assert measure(b,(a,),inverse,"robot_base",rel).status=="true"
    assert measure(a,(b,),inverse,"robot_base",rel).status=="false"


def test_distance_predicates_and_uncertainty(captured):
    obs,_,_ = captured
    rel = settings()["relations"]
    b = make_object("b","red",(0.,0.,.625),obs)
    a = make_object("a","blue",(.10,0.,.625),obs)
    c = make_object("c","green",(.20,0.,.625),obs)
    for kind in ("near","next to","aligned with"):
        assert measure(a,(b,),kind,"robot_base",rel).status=="true"
        assert measure(b,(a,),kind,"robot_base",rel).status=="true"
    assert measure(a,(b,c),"between","robot_base",rel).status=="true"
    assert measure(a,(b,b),"between","robot_base",rel).status=="unknown"
    far = make_object("far","blue",(.45,0.,.625),obs)
    assert measure(b,(far,),"far","world",rel).status=="true"
    uncertain = make_object("uncertain","blue",(.020,0.,.625),obs,uncertainty=.010)
    assert measure(uncertain,(b,),"in front of","world",rel).status=="unknown"


def test_occupancy_uses_depth_and_keeps_unknown(captured):
    obs,objects,table = captured
    graph, occ, result = process("Move the blue cube right of the green cube",obs,objects,table)
    assert graph.nodes and np.count_nonzero(occ.cells==1) and np.count_nonzero(occ.cells==2)
    assert result.steps[0].selected is not None
    assert not Rect(0,0,1,1).contains(Rect(0,-.1,.2,.2))
    assert Rect(0,0,1,1).inflate(.1).contains(Rect(0,-.1,.2,.2))
    empty = replace(obs,rgbd=replace(obs.rgbd,depth_m=np.full_like(obs.rgbd.depth_m,np.nan)))
    _,occ,result = process("Move the blue cube right of the green cube",empty,objects,table)
    assert np.all(occ.cells==0)
    assert not result.steps[0].selected
    assert any("unknown_occupancy" in c.reasons for c in result.steps[0].candidates)
    assert occ.classify(Rect(9,9,10,10))=="outside_tabletop"


def test_depth_obstacle_clearance_without_object_node(captured):
    obs, _, table = captured
    blue = make_object("blue", "blue", (.00, .10, .625), obs)
    occ = flat(table)
    # A foreground cell begins 5 mm beyond the requested destination footprint.
    occupied = occ.region(Rect(.0801, .1001, .0801, .1001))
    occ.cells[occupied] = 2
    occ.foreground[occupied] = 1
    _, _, report = process("Move the blue cube 5 cm forward", obs, (blue,), table, occupancy=occ)
    candidate, = report.steps[0].candidates
    assert candidate.occupancy == "observed_free"
    assert candidate.reasons == ("insufficient_depth_clearance",)


def test_goal_displacement_protection_and_ranking(captured):
    obs,_,table = captured
    blue = make_object("blue","blue",(.05,.12,.632),obs,side=.064)
    red = make_object("red","red",(.05,.04,.620),obs,side=.040)
    green = make_object("green","green",(.24,.04,.625),obs)
    occ = flat(table)
    outputs = (blue,red,green)
    _,_,result = process("Move the blue cube 8 cm right without disturbing the red cube",obs,outputs,table,occupancy=occ)
    candidate, = result.steps[0].candidates
    np.testing.assert_allclose(candidate.world_pose.position_m,(.05,.04,.632))
    assert {"protected_object_conflict","occupied"} <= set(candidate.reasons)
    assert candidate.world_pose.orientation_xyzw is None
    _,_,result = process("Move the blue cube to the right of the green cube",obs,outputs,table,occupancy=occ)
    step = result.steps[0]
    assert step.selected.status=="geometrically_valid" and not step.selected.reasons
    assert step.selected.world_pose.position_m[1] < green.world[1]-(.064+.05)/2
    valid_scores = [c.score for c in step.candidates if not c.reasons]
    assert valid_scores == sorted(valid_scores)
    _,_,already = process("Move the blue cube to the left of the green cube",obs,outputs,table,occupancy=occ)
    assert already.steps[0].satisfaction=="satisfied"


def test_statuses_constraints_and_symbolic_dependencies(captured):
    obs,objects,table = captured
    graph,_,result = process("Move the blue block to the right of the green cube, then move the red block behind the blue block",
                             obs,objects,table)
    second = result.steps[1]
    assert second.fresh_observation_required and not second.candidates
    assert any(dep.kind=="updated_spatial_reference" for dep in second.dependencies)
    assert graph.nodes[0].world_pose.subject=="object_center"
    for text, status in (
        ("Place the blue cube on top of the red cube","unsupported_elevated_placement"),
        ("Move the blue and red cubes beside the green cube","requires_group_planning"),
        ("Move the blue cube right of the orange cube","missing_reference"),
        ("Lift the green cube","missing_destination"),
        ("Move the blue cube -5 cm right","invalid_numerical_distance"),
    ):
        assert process(text,obs,objects,table)[2].status==status
    assert process("Lift the green cube",replace(obs,fresh=False),objects,table)[2].status=="stale_observation"
    assert process("Lift the green cube",obs,(replace(objects[0],frame_id=100),*objects[1:]),table)[2].status=="inconsistent_frame"
    unsupported = tuple(replace(o, geometry=None) if o.color=="blue" else o for o in objects)
    # Keep category evidence so unsupported geometry is reached after grounding.
    unsupported = tuple(replace(o, category="cube") if o.color=="blue" else o for o in unsupported)
    assert process("Move the blue cube right of the green cube",obs,unsupported,table)[2].status=="unsupported_geometry"


def test_camera_viewpoint_direction_consistency():
    with SimulationEnvironment(seed=42) as scene:
        scene.step(180)
        answers = []
        for position in ((.36,-.12,1.94),(.57,-.42,1.63)):
            cfg = replace(CameraConfig(**scene.config["rgbd_camera"]),position=position)
            with RGBDCamera(scene,cfg) as camera:
                frame = camera.capture()
            obs = Observation("views",frame,base_frame(scene))
            d,e,_ = perception(frame,"classical")
            objects = observe(frame,d,e,obs.base,"classical")
            graph,_,_ = process("Move the blue cube right of the green cube",obs,objects,Tabletop.from_config(scene.config))
            color = {o.observation_id:o.color for o in graph.nodes}
            answers.append(next(edge.status for edge in graph.edges if edge.kind=="left of"
                                and color[edge.subject]=="blue" and color[edge.references[0]]=="green"))
    assert answers == ["true","true"]


def test_independent_oracle_rejects_overlap_and_off_table(captured):
    _,_,table = captured
    case = next(c for c in CASES if c.family=="protected")
    pts = {"blue":(.1,.2,.625),"green":(.1,0,.625),"red":(.1,-.08,.625)}
    dims = dict.fromkeys(pts,.05)
    assert independent_checks((.1,-.08,.625),case,pts,dims,table)=="protected"
    assert independent_checks((1.,1.,.625),case,pts,dims,table)=="tabletop"
    assert independent_checks((.18,0,.625),case,pts,dims,table) is None


def test_visual_demo_serializes_without_motion_or_oracle(monkeypatch,tmp_path):
    from examples.spatial_reasoning_demo import main
    import pybullet
    def forbidden(*args, **kwargs):
        pytest.fail("demo accessed a motion command or simulator object pose")
    for method in ("move_joint","move_joints","move_home","open_gripper","close_gripper","set_gripper_width"):
        monkeypatch.setattr(PandaRobot,method,forbidden)
    monkeypatch.setattr(CartesianController,"move_to",forbidden)
    monkeypatch.setattr(pybullet,"getBasePositionAndOrientation",forbidden)
    monkeypatch.setattr(sys,"argv",["spatial","--direct","--output-dir",str(tmp_path)])
    main()
    payload = json.loads((tmp_path/"spatial_reasoning.json").read_text())
    graph = json.loads((tmp_path/"scene_graph.json").read_text())
    assert payload["steps"][0]["selected"]["world_pose"]["subject"]=="destination_object"
    assert graph["observation"]["calibration_id"]==graph["calibration_id"]
    assert all((tmp_path/name).is_file() for name in ("annotated_rgb.png","top_down.png","scene_graph.png"))
