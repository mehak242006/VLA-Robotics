"""Phase 7A transform, candidate, endpoint and integration regressions."""
from dataclasses import asdict, replace
import json
import math

import numpy as np
import pybullet as bullet
import pytest

from examples.action_planning_demo import main
from examples.environment_demo import observed_objects,scene_observation
from examples.grasp_experiments import controlled_object
from grounding.grounder import Grounder
from language.baseline_decomposer import BaselineDecomposer
from planning.action_planner import plan_actions
from planning.grasp import generate,geometry_status,settings
from planning.robot_mask import mask_robot
from planning.schema import Waypoint
from planning.transforms import Transform
from planning.validation import Sandbox
from simulation.environments import create_environment
from simulation.robot import PandaRobot
from spatial.contracts import Pose
from spatial.geometry import Tabletop
from spatial.reasoner import solve


@pytest.fixture(scope="module")
def frame():
    with create_environment("benchmark",seed=42) as scene:
        scene.step(180)
        joint=scene.robot.get_joint_positions()
        raw=scene_observation(scene)
        obs=mask_robot(raw,joint,scene.robot.get_gripper_width())
        table=Tabletop.from_config(scene.config)
        objects=observed_objects(obs,table,"benchmark","classical")
        return obs,table,objects,scene.config,joint,raw


def pipeline(frame,text):
    obs,table,objects,config,joint,_=frame
    g=Grounder().ground(BaselineDecomposer().decompose(text).task,objects,obs.rgbd.frame_id)
    _,occ,s=solve(obs,objects,table,g)
    return plan_actions(obs,objects,table,g,s,config,occupancy=occ,initial_joints=joint)


def test_compose_inverse_and_normalization():
    a=Transform((.4,.1,.6),(0,0,2,2))
    b=Transform((-.2,.1,0),tuple(bullet.getQuaternionFromEuler((.3,0,.2))))
    point=(.10,.23,.05)
    np.testing.assert_allclose(a.compose(b).point(point),a.point(b.point(point)),atol=1e-7)
    np.testing.assert_allclose(a.inverse().point(a.point(point)),point,atol=1e-7)
    assert math.isclose(math.hypot(*a.orientation_xyzw),1.)
    with pytest.raises(ValueError):
        Transform((0,0,0),(0,0,0,0))


def test_real_tool_calibration_and_finger_model(frame):
    obs,t,objects,cfg,joints,_=frame
    with Sandbox(obs,t,objects,cfg,settings(),None,initial_joints=joints) as s:
        assert s.tool.hand_to_tcp.position_m == (0.,0.,.105)
        assert s.tool.hand_to_tcp.orientation_xyzw == (0.,0.,0.,1.)
        assert s.tool.min_width_m==0. and s.tool.max_width_m==.080
        assert s.tool.fingertip_overhang_m==pytest.approx(.007249,abs=2e-6)
        assert s.tool.force_n == 4.
        assert s.tool.speed_m_s == .08


@pytest.mark.parametrize(("geometry","dims","allowed"),(
    ("upright_cube_fit",(.05,.05,.05),True),
    ("upright_cuboid_fit",(.078,.05,.051),True),
    ("upright_cylinder_fit",(.05,.05,.085),True),
    ("sphere_fit",(.05,.05,.05),True),
    ("thin_cuboid_fit",(.06,.055,.014),False),
))
def test_shape_family_contacts_and_clearance(frame,geometry,dims,allowed):
    obs,t,objects,cfg,joints,_=frame
    source=objects[0]
    world=(*source.world[:2],t.height_m+dims[2]/2)
    obj=replace(source,world=world,base=obs.base.from_world(world),dimensions=dims,geometry=geometry,uncertainty_m=.002)
    with Sandbox(obs,t,objects,cfg,settings(),None,initial_joints=joints) as s:
        choices=tuple(generate(obj,"symbolic",None,t,s.tool,cfg,settings(),0,.75))
        assert bool([c for c in choices if not c.rejections])==allowed
        for c in choices:
            assert c.binding_id=="symbolic"
            assert math.dist(*c.estimated_contacts_world)==pytest.approx(c.closing_width_m)
        if not allowed:
            assert any("finger_table_clearance" in c.rejections for c in choices)


def test_uncertain_unknown_and_aperture_screen(frame):
    obs,t,objects,cfg,joints,_=frame
    source=objects[0]
    rules=settings()
    assert geometry_status(replace(source,geometry=None),rules)=="insufficient_geometry"
    assert geometry_status(replace(source,geometry="irregular_mesh"),rules)=="unsupported_geometry"
    assert geometry_status(replace(source,uncertainty_m=.040),rules)=="insufficient_geometry"
    with Sandbox(obs,t,objects,cfg,rules,None,initial_joints=joints) as s:
        wide=replace(source,dimensions=(.076,.076,.05),uncertainty_m=.003)
        candidates=tuple(generate(wide,None,None,t,s.tool,cfg,rules,0,.75))
        assert all("incompatible_gripper" in c.rejections for c in candidates)


def test_ik_and_observed_obstacle_rejection(frame):
    obs,t,objects,cfg,joints,_=frame
    target=next(o for o in objects if o.color=="blue")
    rules=settings()
    far=Waypoint("far",Pose("tcp","world",(4.,.1,.8),(1.,0.,0.,0.)),.075,"at_source")
    with Sandbox(obs,t,objects,cfg,rules,None,initial_joints=joints) as s:
        assert s.ik(far).ik_status=="outside_workspace"
        candidate=next(generate(target,None,None,t,s.tool,cfg,rules,0,.75))
        goal=candidate.waypoints[0]
        endpoint=s.ik(goal)
        assert endpoint.ik_status=="feasible" and endpoint.position_error_m<.008
    world=goal.pose.position_m
    blocker=replace(target,observation_id="protected",world=world,base=obs.base.from_world(world))
    with Sandbox(obs,t,(*objects,blocker),cfg,rules,None,initial_joints=joints) as s:
        record=s.collision(goal,s.ik(goal),target.observation_id,("protected",))
        assert "protected_object_clearance" in record.failures


def test_ik_reports_best_failed_seed(frame,monkeypatch):
    from types import SimpleNamespace
    from planning import validation
    obs,t,objects,cfg,joints,_=frame
    with Sandbox(obs,t,objects,cfg,settings(),None,initial_joints=joints) as sandbox:
        failures=iter((.025,.015))
        def inaccurate(*args):
            return joints,SimpleNamespace(position_error=next(failures),orientation_error=.030),0
        monkeypatch.setattr(validation,"solve_loaded_ik",inaccurate)
        wp=Waypoint("grasp",Pose("tcp","world",(.1,0.,.75),(1.,0.,0.,0.)),.078,"at_source")
        result=sandbox.ik(wp,tuple(v+.01 for v in joints))
        assert result.ik_status=="residual_exceeded"
        assert result.position_error_m==.015


def test_plan_order_release_and_pick_only(frame):
    report=pipeline(frame,"Move the blue block to the right of the green cube")
    step=report.steps[0]
    assert step.selected_id
    candidate=next(c for c in step.candidates if c.candidate_id==step.selected_id)
    assert not candidate.rejections
    assert candidate.endpoints and all(e.ik_status=="feasible" for e in candidate.endpoints)
    grasp=candidate.source_object_frame.compose(candidate.object_to_tcp)
    np.testing.assert_allclose(grasp.position_m,candidate.waypoints[1].pose.position_m,atol=1e-6)
    desired=candidate.desired_object_pose
    release=next(w for w in candidate.waypoints if w.name=="release")
    target=Transform(desired.position_m).raised(frame[3]["grasp"]["release_clearance"]).compose(candidate.object_to_tcp)
    np.testing.assert_allclose(release.pose.position_m,target.position_m,atol=1e-6)
    assert [a.name for a in step.actions][:5]==["open_gripper","move_pre_grasp","approach_grasp","close_gripper","verify_grasp"]
    assert step.actions[-1].name=="verify_goal"
    assert all(a.verification_status=="pending" for a in step.actions if a.checkpoint_requirement)
    pick=pipeline(frame,"Pick up the blue block").steps[0]
    lift=pipeline(frame,"Lift the blue block").steps[0]
    for obj in (pick,lift):
        assert obj.actions[-1].name=="verify_retention"
    grip=pipeline(frame,"Grasp the blue block").steps[0]
    assert grip.actions[-1].name=="verify_grasp"
    assert pipeline(frame,"Move the blue block to the right of the green cube").steps[0].selected_id==step.selected_id
    json.dumps(asdict(report),allow_nan=False)


def test_dynamic_dependency_and_stale_rejection(frame):
    obs,t,objects,cfg,joints,_=frame
    text="Move the blue block to the right of the green cube, then move the red block behind the blue block"
    r=pipeline(frame,text)
    assert r.steps[0].selected_id and r.steps[1].fresh_observation_required and not r.steps[1].actions
    assert r.steps[1].dependencies
    g=Grounder().ground(BaselineDecomposer().decompose(text).task,objects,obs.rgbd.frame_id)
    assert plan_actions(replace(obs,fresh=False),objects,t,g,None,cfg).status=="stale_observation"
    _,_,spatial=solve(obs,objects,t,g)
    report=plan_actions(obs,objects,t,g,replace(spatial,timestamp_s=-1),cfg)
    assert report.status=="inconsistent_spatial_result"


def test_robot_mask_keeps_obstacle_depth_and_no_live_mutation(frame):
    obs,_,_,_,_,raw=frame
    masked=np.isnan(obs.rgbd.depth_m)&np.isfinite(raw.rgbd.depth_m)
    assert np.count_nonzero(masked)>100
    np.testing.assert_array_equal(obs.rgbd.depth_m[~masked],raw.rgbd.depth_m[~masked])
    with create_environment("benchmark",seed=42) as scene:
        scene.step(180)
        joints=scene.robot.get_joint_positions()
        raw=scene_observation(scene)
        snapshot=mask_robot(raw,joints,scene.robot.get_gripper_width())
        table=Tabletop.from_config(scene.config)
        objs=observed_objects(snapshot,table,"benchmark","classical")
        g=Grounder().ground(BaselineDecomposer().decompose("Lift the blue cube").task,objs,snapshot.rgbd.frame_id)
        _,occ,s=solve(snapshot,objs,table,g)
        before=scene.simulation_time
        assert plan_actions(snapshot,objs,table,g,s,scene.config,occupancy=occ,initial_joints=joints).steps[0].selected_id
        assert joints==scene.robot.get_joint_positions() and before==scene.simulation_time


def test_production_demo_never_reads_fixture_truth_or_moves_arm(monkeypatch,tmp_path):
    import sys
    def fail(*args,**kwargs):
        pytest.fail("Planning demo accessed fixture ground truth or commanded motion")
    monkeypatch.setattr(bullet,"getBasePositionAndOrientation",fail)
    for method in ("move_joint","move_joints","open_gripper","close_gripper","command_gripper_width"):
        monkeypatch.setattr(PandaRobot,method,fail)
    monkeypatch.setattr(sys,"argv",["action","--direct","--output-dir",str(tmp_path)])
    main()
    assert (tmp_path/"grasp_plan.png").is_file()
    assert json.loads((tmp_path/"action_plan.json").read_text())["status"]=="plan_available"
