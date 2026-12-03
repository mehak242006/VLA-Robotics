"""Closed-loop state, sensing, safe execution and recovery regressions."""
from dataclasses import asdict,replace
import json

import pybullet as p
import pytest

from execution.interventions import Injection
from execution.observation import associate
from execution.runtime import Monitor
from execution.schema import Condition,Result
from execution.state_machine import StateMachine
from execution.task_executor import TaskExecutor,settings
from execution.verification import verified,check_protected
from simulation.environments import create_environment
from simulation.robot import PandaRobot


def test_legal_transitions_and_events():
    events=[]
    forwarded=[]
    m=StateMachine(lambda:1.5,events,forwarded.append)
    with pytest.raises(ValueError,match="Illegal"):
        m.transition("completed")
    m.transition("interpreting_instruction")
    m.transition("observing_scene")
    m.observation_id="scene:2"
    m.transition("grounding_instruction")
    m.transition("requires_clarification")
    assert events==forwarded and events[-1].observation_id=="scene:2"
    assert events[-1].time_s==1.5
    with pytest.raises(ValueError,match="Illegal"):
        m.transition("observing_scene")


def test_real_single_task_no_pose_oracle_and_contact_verification(monkeypatch):
    with create_environment("benchmark",seed=42) as scene:
        scene.step(180)
        def forbidden(*args,**kwargs):
            pytest.fail("runtime queried hidden fixture poses")
        monkeypatch.setattr(p,"getBasePositionAndOrientation",forbidden)
        result=TaskExecutor(scene,recovery=False).run("Pick up the red cube")
        assert result.status=="completed" and result.motors_started
        assert [c.name for c in result.verification]==["grasp","held_visual_elevation"]
        assert all(v.value=="true" for v in result.verification)
        assert result.monitoring["held_samples"]>0 and result.monitoring["unintended_contacts"]==0
        assert len(result.trace)>5
        assert json.dumps(asdict(result),allow_nan=False)


def test_real_sorting_goals_released_and_camera_reobserved():
    with create_environment("warehouse",seed=42) as scene:
        scene.step(180)
        result=TaskExecutor(scene,recovery=False).run("Place the red object in the sorting region")
        assert result.status=="completed"
        assert "sorting_region" in {s.name for s in result.verification}
        assert "release" in {s.name for s in result.verification}
        assert result.final["id"]!=result.initial["id"]


def test_plan_only_cancellation_and_phase9_rejection(monkeypatch):
    def forbidden(*args,**kwargs):
        pytest.fail("non-executing request reached motors")
    with create_environment("benchmark",seed=42) as scene:
        scene.step(180)
        monkeypatch.setattr(PandaRobot,"command_arm_positions",forbidden)
        before=scene.robot.get_joint_positions()
        result=TaskExecutor(scene).run("Lift the blue cube",plan_only=True)
        assert result.status=="plan_only"
        assert scene.robot.get_joint_positions()==before
        cancelled=TaskExecutor(scene,cancel=lambda:True).run("Lift the blue cube")
        assert cancelled.status=="cancelled" and not cancelled.motors_started
        group=TaskExecutor(scene).run("Lift all the cubes")
        assert group.status=="unsupported_task" and group.reason=="phase9_orchestration_pending"
        ambiguous=TaskExecutor(scene).run("Pick up the cube")
        assert ambiguous.status=="requires_clarification"


def test_stale_plan_is_rejected_before_any_motion_with_no_recovery():
    with create_environment("benchmark",seed=42) as scene:
        scene.step(180)
        result=TaskExecutor(scene,recovery=False,intervention=Injection("stale_observation",scene)).run("Lift the red cube")
        assert result.status=="safely_stopped" and not result.motors_started
        assert result.reason=="stale_observation"
        assert any(e.name=="plan_invalidated" for e in result.events)


def test_recovery_uses_new_observation_and_no_reset(monkeypatch):
    with create_environment("benchmark",seed=42) as scene:
        scene.step(180)
        def forbidden(*args,**kwargs):
            pytest.fail("recovery reset the scene")
        monkeypatch.setattr(scene,"reset",forbidden)
        result=TaskExecutor(scene,intervention=Injection("stale_observation",scene)).run("Lift the red cube")
        assert result.status=="completed" and result.attempts==2
        assert result.recovery[0].reason=="stale_observation"
        assert result.recovery[0].elapsed_ms>0
        assert any(e.name=="recovery_plan_validated" for e in result.events)


def test_retry_budget_exhaustion_and_arm_start_guard():
    cfg=settings()
    cfg["limits"]["max_attempts"]=2
    def stale(stage,executor):
        if stage=="before_preflight":
            executor.scene.step(800)
    with create_environment("benchmark",seed=42) as scene:
        scene.step(180)
        result=TaskExecutor(scene,config=cfg,intervention=stale).run("Lift the red cube")
        assert result.status=="retry_budget_exhausted" and not result.motors_started and result.attempts==2
    with create_environment("benchmark",seed=42) as scene:
        scene.step(180)
        def move(stage,executor):
            if stage=="before_preflight":
                q=scene.robot.get_joint_positions()
                scene.robot.move_joints((q[0]+.03,*q[1:]))
        result=TaskExecutor(scene,recovery=False,intervention=move).run("Lift the red cube")
        assert result.reason=="invalidated_robot_state" and not result.motors_started


def test_identity_ambiguity_and_protected_displacement():
    opts=settings()["verification"]
    with create_environment("benchmark",seed=42) as scene:
        scene.step(180)
        executor=TaskExecutor(scene)
        shot=executor.observer.capture()
        initial=next(o for o in shot.objects if o.color=="red")
        first=replace(initial,observation_id="first")
        competing=replace(initial,observation_id="competing",world=(initial.world[0]+.004,*initial.world[1:]))
        assert associate(initial,(first,competing),opts).status=="ambiguous"
        shifted=replace(first,world=(initial.world[0]+.044,*initial.world[1:]))
        assert check_protected((initial,),(shifted,),opts)[0].value=="false"
        assert not verified([Condition("goal","unknown","occluded")])


@pytest.mark.parametrize("forces,centroid,illegal,expected",(
    ((0.,0.),None,False,"empty_grasp"),
    ((1.,0.),None,False,"partial_or_unstable_grasp"),
    ((1.,1.),(0.,0.,0.),True,"unintended_contact"),
))
def test_grasp_sensor_failures(forces,centroid,illegal,expected,monkeypatch):
    config=settings()
    with create_environment("benchmark",seed=42) as scene:
        monitor=Monitor(scene,config["monitor"],config["limits"],Result("x","x","benchmark",42,{}),lambda:False)
        monkeypatch.setattr(monitor,"contact",lambda *a,**k:(forces,centroid,illegal))
        assert monitor.confirm_grasp(None,.05,(0.,0.,0.)).reason==expected


def test_hold_on_grasp_loss_tracking_contact_and_slip(monkeypatch):
    cfg=settings()
    with create_environment("benchmark") as scene:
        monitor=Monitor(scene,cfg["monitor"],cfg["limits"],Result("x","x","benchmark",42,{}),lambda:False)
        q=scene.robot.get_joint_positions()
        monkeypatch.setattr(monitor,"contact",lambda *a,**k:((0.,0.),None,False))
        assert monitor.sample("lift",q,None,(0.,0.,0.),True)=="grasp_lost"
        assert monitor.sample("lift",(q[0]+.11,*q[1:]),None,(0.,0.,0.),True)=="tracking_error"
        monkeypatch.setattr(monitor,"contact",lambda *a,**k:((1.,1.),(.05,0.,0.),False))
        monitor.contact_centroid=(0.,0.,0.)
        assert monitor.sample("lift",q,None,(0.,0.,0.),True)=="tactile_slip"
        monkeypatch.setattr(monitor,"contact",lambda *a,**k:((0.,0.),None,True))
        assert monitor.sample("approach",q,None,(0.,0.,0.),False)=="unintended_contact"
