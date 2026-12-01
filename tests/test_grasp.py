"""Check the top-down plan and physical grasp outcomes in DIRECT mode."""

from collections.abc import Iterator

import pybullet as bullet
import pytest

from examples.grasping_demo import block_estimate
from simulation import SimulationEnvironment
from simulation.cartesian import CartesianResult, Position, Quaternion


@pytest.fixture
def scene() -> Iterator[SimulationEnvironment]:
    with SimulationEnvironment(seed=7) as environment:
        environment.step(180)
        yield environment


def test_plan_uses_dimensions_and_downward_grasp_frame(scene: SimulationEnvironment) -> None:
    center = (0.1, 0.0, 0.625)
    plan = scene.grasp.plan(center, (0.06, 0.045, 0.05), lift_height=0.15)
    assert plan.grasp == pytest.approx((0.1, 0.0, 0.63))
    assert plan.pre_grasp == pytest.approx((0.1, 0.0, 0.77))
    assert plan.lift == pytest.approx((0.1, 0.0, 0.78))
    assert plan.minimum_lift == pytest.approx(0.12)
    assert plan.opening_width == pytest.approx(0.069)
    rotation = bullet.getMatrixFromQuaternion(plan.orientation)
    assert (rotation[2], rotation[5], rotation[8]) == pytest.approx((0, 0, -1))


def test_plan_rejects_invalid_dimensions_and_workspace(scene: SimulationEnvironment) -> None:
    center = (0.1, 0.0, 0.625)
    for dimensions in ((0.05, 0, 0.05), (-0.05, 0.05, 0.05), (0.05, float("nan"), 0.05)):
        with pytest.raises(ValueError, match="Object dimensions"):
            scene.grasp.plan(center, dimensions)
    with pytest.raises(ValueError, match="gripper limit"):
        scene.grasp.plan(center, (0.05, 0.09, 0.05))
    with pytest.raises(ValueError, match="outside workspace"):
        scene.grasp.plan((0.6, 0.0, 0.625), (0.05,) * 3)
    with pytest.raises(ValueError, match="tabletop"):
        scene.grasp.plan((0.1, 0.0, 0.59), (0.05,) * 3)
    with pytest.raises(ValueError, match="outside workspace"):
        scene.grasp.plan(center, (0.05,) * 3, lift_height=1.0)


@pytest.mark.parametrize(("color", "seed"), [("red", 7), ("yellow", 101)])
def test_physics_grasp_retains_block_and_releases(color: str, seed: int) -> None:
    with SimulationEnvironment(seed=seed) as scene:
        scene.step(180)
        body = scene.block_ids[color]
        position, dimensions = block_estimate(scene, body)
        plan = scene.grasp.plan(position, dimensions)
        result = scene.grasp.grasp_and_lift(body, position, dimensions)
        assert result.success, result.reason
        assert result.lift_height == pytest.approx(0.13, abs=0.005)
        assert min(result.finger_forces) >= scene.config["grasp"]["minimum_finger_force"]
        assert result.gripper_width == pytest.approx(0.05, abs=0.005)
        assert result.relative_drift < scene.config["grasp"]["max_relative_drift"]
        assert result.held_seconds >= scene.config["grasp"]["hold_seconds"]
        assert bullet.getNumConstraints(physicsClientId=scene.client_id) == 0

        scene.grasp.lower_and_release(plan)
        scene.robot.move_home()
        scene.step(120)
        released, _ = block_estimate(scene, body)
        assert released == pytest.approx(position, abs=0.01)
        assert bullet.getContactPoints(body, scene.table_id, physicsClientId=scene.client_id)


def test_empty_grasp_has_zero_finger_contact(scene: SimulationEnvironment) -> None:
    body = scene.block_ids["red"]
    (x, y, z), dimensions = block_estimate(scene, body)
    result = scene.grasp.grasp_and_lift(body, (x - 0.1, y, z), dimensions)
    assert not result.success
    assert result.failure == "empty_grasp"
    assert result.finger_forces == (0, 0)
    assert result.gripper_width == pytest.approx(0, abs=0.002)
    assert result.lift_height == pytest.approx(0, abs=0.001)


def test_invalid_and_unreachable_targets_return_failures(scene: SimulationEnvironment) -> None:
    body = scene.block_ids["red"]
    _, dimensions = block_estimate(scene, body)
    initial = scene.robot.get_joint_positions()
    invalid = scene.grasp.grasp_and_lift(body, (float("nan"), 0, 0.625), dimensions)
    assert not invalid.success and invalid.failure == "invalid_target"
    assert "finite number" in invalid.reason
    assert scene.robot.get_joint_positions() == initial

    unreachable = scene.grasp.grasp_and_lift(body, (0.43, 0.40, 0.625), dimensions)
    assert not unreachable.success and unreachable.failure == "ik_failure"
    assert "IK solution" in unreachable.reason


def test_releasing_during_lift_is_detected(
    scene: SimulationEnvironment, monkeypatch: pytest.MonkeyPatch,
) -> None:
    body = scene.block_ids["blue"]
    position, dimensions = block_estimate(scene, body)
    plan = scene.grasp.plan(position, dimensions)
    move_to = scene.cartesian.move_to
    descended = False

    def open_during_lift(target: Position, orientation: Quaternion) -> CartesianResult:
        nonlocal descended
        result = move_to(target, orientation)
        if descended:
            scene.robot.open_gripper()
            scene.step(90)
        descended = target == pytest.approx(plan.grasp)
        return result

    monkeypatch.setattr(scene.cartesian, "move_to", open_during_lift)
    result = scene.grasp.grasp_and_lift(body, position, dimensions)
    assert not result.success and result.failure == "retention_failure"
    assert result.finger_forces == (0, 0)
    assert result.held_seconds == 0


def test_motion_timeout_is_reported(
    scene: SimulationEnvironment, monkeypatch: pytest.MonkeyPatch,
) -> None:
    body = scene.block_ids["green"]
    position, dimensions = block_estimate(scene, body)
    move_to = scene.cartesian.move_to

    def time_out(target: Position, orientation: Quaternion) -> CartesianResult:
        return move_to(target, orientation, timeout=scene.time_step)

    monkeypatch.setattr(scene.cartesian, "move_to", time_out)
    result = scene.grasp.grasp_and_lift(body, position, dimensions)
    assert not result.success and result.failure == "motion_failure"
    assert "simulated seconds" in result.reason
    assert result.held_seconds == 0


def test_grasp_controller_is_rebuilt_on_reset(scene: SimulationEnvironment) -> None:
    old = scene.grasp
    scene.reset(seed=42)
    scene.step(180)
    body = scene.block_ids["green"]
    position, dimensions = block_estimate(scene, body)
    with pytest.raises(RuntimeError, match="reset"):
        old.grasp_and_lift(body, position, dimensions)
    result = scene.grasp.grasp_and_lift(body, position, dimensions)
    assert result.success, result.reason
