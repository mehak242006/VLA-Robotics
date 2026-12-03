"""Phase 7B motion, collision, timing and issue-registry regressions."""
from dataclasses import asdict, replace
import json
import math
from pathlib import Path
import random

import pybullet as bullet
import pytest

from examples.environment_demo import observed_objects,scene_observation
from examples.motion_fixtures import TrueReplay, clear_inventory, fixture, rack_bodies
from examples.motion_planning_demo import snapshot
from grounding.grounder import Grounder
from language.baseline_decomposer import BaselineDecomposer
from planning.action_planner import plan_actions
from planning.collision_world import CollisionWorld,Policy
from planning.motion_planner import build_segment,current_matches,motion_from_actions,timed_samples,validate_sequence
from planning.motion_schema import StateCheck
from planning.robot_mask import mask_robot
from planning.rrt_connect import Space,edge,interpolate,settings,shortcut,solve_path
from planning.time_parameterization import audit,parameterize
from simulation.environments import create_environment
from simulation.robot import PandaRobot
from spatial.geometry import Tabletop
from spatial.reasoner import solve


def simple_space():
    return Space((-1.,)*7,(1.,)*7,(1.,)*7,(.6,)*7,(1.2,)*7,.01)


def q(x,y=0.):
    return (x,y,0.,0.,0.,0.,0.)


def wall(q,jaw=0.):
    blocked=abs(q[0])<.16 and abs(q[1])<.32
    return StateCheck(not blocked,("wall",) if blocked else (),.04)


def connector(check=wall):
    return lambda a,b:edge(a,b,check,settings()["edges"])


def test_configuration_space_limits_and_seeded_sampling():
    s=simple_space()
    assert s.valid(q(.5)) and not s.valid(q(1.)) and not s.valid(q(float("nan")))
    assert not s.valid((0.,)*6)
    assert interpolate(q(-.8),q(.8),.25)==pytest.approx(q(-.4))
    assert s.distance(q(.3,.4),q(0.))==pytest.approx(.5)
    a,b=random.Random(100),random.Random(100)
    assert [s.sample(a) for _ in range(6)]==[s.sample(b) for _ in range(6)]


def test_blocked_middle_and_seeded_rrt_path():
    s=simple_space()
    cfg=settings()["search"]|{"seconds":10.}
    a,b=q(-.75),q(.75)
    assert wall(a).valid and wall(b).valid and not connector()(a,b).valid
    first=solve_path(a,b,s,wall,connector(),cfg,42)
    second=solve_path(a,b,s,wall,connector(),cfg,42)
    assert first.algorithm=="rrt_connect" and first.status=="found"
    assert first.raw==second.raw and first.smooth==second.smooth
    assert first.raw[0]==a and first.raw[-1]==b and first.tree_nodes>2
    assert all(connector()(x,y).valid for x,y in zip(first.smooth,first.smooth[1:]))
    raw=solve_path(a,b,s,wall,connector(),cfg,42,smooth=False)
    assert raw.raw==first.raw and raw.smooth==raw.raw
    assert len(first.smooth)<=len(first.raw)


def test_validity_failure_status_and_budget():
    s=simple_space()
    cfg=settings()["search"]
    a,b=q(-.75),q(.75)
    clear=lambda *_:StateCheck(True)
    assert solve_path(a,b,s,clear,connector(clear),cfg,1).algorithm=="direct"
    assert solve_path(q(-2),b,s,wall,connector(),cfg,1).status=="invalid_start"
    assert solve_path(a,q(0),s,wall,connector(),cfg,1).status=="invalid_goal"
    assert solve_path(a,b,s,wall,connector(),cfg|{"iterations":0},1).status=="iteration_budget_exceeded"
    assert solve_path(a,b,s,wall,connector(),cfg|{"seconds":0.},1).status=="planning_timeout"
    assert solve_path(a,b,s,wall,connector(),cfg,1,allow_search=False).status=="direct_path_blocked"


def test_shortcuts_preserve_collision_detour():
    start,middle,end=q(-.70),q(0.,.78),q(.70)
    assert shortcut((start,middle,end),connector(),random.Random(4),40)==(start,middle,end)


def test_quintic_timing_and_independent_rejection():
    s=simple_space()
    cfg=settings()
    a,b=q(-.7),q(.8)
    samples=parameterize((a,q(0.,.6),b),s,.06,.06,.16,cfg["time"],"test")
    result=audit(samples,a,b,s,lambda *_:StateCheck(True),cfg["edges"])
    assert not result[1]
    assert samples[0].positions_rad==a and samples[-1].positions_rad==b
    assert all(x.time_s<y.time_s for x,y in zip(samples,samples[1:]))
    assert all(not any(v for v in x.velocities_rad_s) for x in (samples[0],samples[-1]))
    unsafe=list(samples)
    unsafe[1]=replace(unsafe[1],accelerations_rad_s2=(99.,)*7)
    assert "acceleration_limit" in audit(tuple(unsafe),a,b,s,lambda *_:StateCheck(True),cfg["edges"])[1]
    unsafe=parameterize((a,b),s,.06,.06,.16,cfg["time"],"unsafe")
    assert "wall" in audit(unsafe,a,b,s,wall,cfg["edges"])[1]


@pytest.fixture(scope="module")
def physical_fixture():
    opt=settings()
    with create_environment("benchmark",seed=42) as scene:
        clear_inventory(scene)
        obs=scene_observation(scene)
        table=Tabletop.from_config(scene.config)
        yield scene,obs,table,opt


def test_divider_rrt_and_independent_witness(physical_fixture):
    scene,obs,table,opt=physical_fixture
    with CollisionWorld(obs,table,(),scene.config,opt,None,scene.robot.get_joint_positions(),observed=False) as world:
        c=fixture(world,"divider","benchmark",0)
    ids=rack_bodies(scene,c.rack)
    try:
        truth=TrueReplay(scene,ids)
        assert not truth.path(c.witness,c.jaw,c.policy)
        assert "independent_robot_obstacle" in truth.path((c.start,c.goal),c.jaw,c.policy)
        with CollisionWorld(obs,table,(),scene.config,opt,None,c.start,static=c.rack,observed=False) as world:
            seg=build_segment(world,"test",c.start,c.goal,c.jaw,c.jaw,c.policy,0.,opt,42)
        assert seg.search.algorithm=="rrt_connect" and seg.audit=="passed"
        assert not truth.segment(seg,c.policy)
    finally:
        for body in ids.values():
            bullet.removeBody(body,physicsClientId=scene.client_id)


@pytest.mark.parametrize("kind,expected",(("protected","protected_clearance"),("carried","carried_obstacle_collision")))
def test_protected_and_carried_collision_reports(physical_fixture,kind,expected):
    scene,obs,table,opt=physical_fixture
    with CollisionWorld(obs,table,(),scene.config,opt,None,scene.robot.get_joint_positions(),observed=False) as base:
        c=fixture(base,kind,"benchmark",0)
    with CollisionWorld(obs,table,c.objects,scene.config,opt,None,c.start,static=c.rack,observed=False) as world:
        checks=[world.check(interpolate(c.start,c.goal,i/20),c.jaw,c.policy) for i in range(21)]
        assert checks[0].valid and checks[-1].valid
        assert any(expected in s.reasons for s in checks)
        assert any(hit.link and hit.obstacle and math.isfinite(hit.separation_m) for s in checks for hit in s.contacts)


def test_actual_table_and_self_collision(physical_fixture):
    scene,obs,table,opt=physical_fixture
    with CollisionWorld(obs,table,(),scene.config,opt,None,scene.robot.get_joint_positions(),observed=False) as world:
        close=world.space.sample(random.Random(33))
        rng=random.Random(142)
        found=set()
        for _ in range(450):
            found.update(world.check(close,.07).reasons)
            if "self_collision" in found and ("table_collision" in found or "finger_table_collision" in found):
                break
            close=world.space.sample(rng)
        assert "self_collision" in found
        assert {"table_collision","finger_table_collision"} & found


def test_action_plan_local_waypoints_freshness_and_no_mutation():
    with create_environment("benchmark",seed=42) as scene:
        scene.step(180)
        raw=scene_observation(scene)
        state=snapshot(scene,raw)
        obs=mask_robot(raw,state.positions_rad,state.jaw_width_m)
        table=Tabletop.from_config(scene.config)
        objects=observed_objects(obs,table,"benchmark","classical")
        text="Move the blue cube right of the green cube, then move the red cube behind the blue cube"
        grounded=Grounder().ground(BaselineDecomposer().decompose(text).task,objects,obs.rgbd.frame_id)
        _,occ,spatial=solve(obs,objects,table,grounded)
        action=plan_actions(obs,objects,table,grounded,spatial,scene.config,occupancy=occ,
                            initial_joints=state.positions_rad)
        result=motion_from_actions(obs,objects,table,scene.config,occ,action,state)
        assert result.status in {"trajectory_available","trajectory_conditional_unknown"}
        assert result.deferred and result.deferred[0][0]=="step-2"
        assert result.segments[0].start_rad==state.positions_rad
        assert not validate_sequence(result.segments)
        assert not any(s.search.algorithm=="rrt_connect" for s in result.segments if "to_grasp" in s.name or "to_release" in s.name)
        flat=list(timed_samples(result.segments))
        assert all(x.time_s<y.time_s for x,y in zip(flat,flat[1:]))
        assert snapshot(scene,raw)==state
        assert current_matches(state,state,settings()["joints"])
        stale=replace(state,timestamp_s=state.timestamp_s+.12)
        assert not current_matches(state,stale,settings()["joints"])
        assert motion_from_actions(obs,objects,table,scene.config,occ,action,stale).status=="requires_fresh_observation"
        assert json.dumps(asdict(result),allow_nan=False)


def test_planning_demo_has_no_motor_or_object_truth_access(monkeypatch,tmp_path):
    from examples.motion_planning_demo import main
    import sys
    def forbidden(*args,**kwargs):
        pytest.fail("Production demo attempted motor control or object ground truth")
    monkeypatch.setattr(bullet,"getBasePositionAndOrientation",forbidden)
    for method in ("move_joints","command_arm_positions","command_gripper_width"):
        monkeypatch.setattr(PandaRobot,method,forbidden)
    monkeypatch.setattr(sys,"argv",["motion","--direct","--output-dir",str(tmp_path)])
    main()
    result=json.loads((tmp_path/"motion_plan.json").read_text())
    assert result["status"]=="trajectory_available"
    assert (tmp_path/"tcp_trajectory.png").is_file()


def test_issue_registry_schema_and_resolution_evidence():
    root=Path(__file__).resolve().parents[1]
    rows=json.loads((root/"docs/known_issues.json").read_text())["issues"]
    required={"id","origin","description","severity","subsystem","original_result","references",
              "verified_cause","suspected_cause","planned_resolution_phase","investigation","acceptance_criteria",
              "status","attempted_fixes","verification_evidence"}
    assert len(rows)>=16 and len({row["id"] for row in rows})==len(rows)
    for row in rows:
        assert required<=row.keys()
        assert row["status"] in {"open","investigating","deferred","partially_resolved","resolved","physical_limitation"}
        assert all((root/ref).is_file() for ref in row["references"])
        if row["status"]=="resolved":
            assert row["verification_evidence"] and all((root/ref).is_file() for ref in row["verification_evidence"])
