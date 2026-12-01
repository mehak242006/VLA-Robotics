"""Exercise tabletop planning and end-to-end placement in DIRECT mode."""

import math
from collections.abc import Iterator

import pybullet as bullet
import pytest

from examples.grasping_demo import block_estimate
from simulation import SimulationEnvironment
from simulation.placement import BulletPlacementScene


@pytest.fixture
def scene() -> Iterator[SimulationEnvironment]:
    with SimulationEnvironment(seed=7) as environment:
        environment.step(180)
        yield environment


def test_pose_generation_distinguishes_object_and_tool(scene: SimulationEnvironment) -> None:
    planner = scene.pick_place.planner
    plan = planner.plan((0.05, 0.05, 0.05), (0.14, -0.10))
    assert plan.destination == pytest.approx((0.14, -0.10, 0.625))
    assert plan.placement == pytest.approx((0.14, -0.10, 0.630))
    assert plan.release == pytest.approx((0.14, -0.10, 0.638))
    assert plan.pre_place[2] >= plan.release[2] + 0.10
    assert plan.retreat[2] == pytest.approx(plan.release[2] + 0.12)
    assert plan.orientation == (1, 0, 0, 0)


@pytest.mark.parametrize(("target", "reason"), [
    ((0.0,), "Destination"),
    ((float("nan"), 0.0), "finite"),
    ((0.59, 0.0), "tabletop support area"),
    ((0.48, 0.0), "outside workspace"),
    ((0.14, -0.10, 0.65), "center height"),
    ((0.43, 0.40), "No accurate IK"),
])
def test_invalid_destination_does_not_move(
    scene: SimulationEnvironment, target: tuple[float, ...], reason: str,
) -> None:
    body = scene.block_ids["red"]
    position, size = block_estimate(scene, body)
    initial = scene.robot.get_joint_positions()
    result = scene.pick_place.pick_and_place(body, position, size, target)
    assert not result.success
    assert result.failure_stage == "validation"
    assert reason in result.failure_reason
    assert result.grasp is None and result.simulated_seconds == 0
    assert scene.robot.get_joint_positions() == initial


def test_other_block_blocks_destination(scene: SimulationEnvironment) -> None:
    body = scene.block_ids["red"]
    position, size = block_estimate(scene, body)
    occupied, _ = block_estimate(scene, scene.block_ids["blue"])
    result = scene.pick_place.pick_and_place(body, position, size, occupied[:2])
    assert not result.success and result.failure_stage == "validation"
    assert "overlaps another block" in result.failure_reason
    assert result.destination == pytest.approx(occupied, abs=0.001)


def test_physical_transport_release_accuracy_and_stability(scene: SimulationEnvironment) -> None:
    body = scene.block_ids["red"]
    position, size = block_estimate(scene, body)
    result = scene.pick_place.pick_and_place(body, position, size, (0.14, -0.10, 0.625), yaw=0.17)
    assert result.success, result.failure_reason
    assert result.grasp.success and result.retention.success
    assert min(result.retention.finger_forces) > 0.3
    assert result.retention.relative_drift <= 0.015
    assert result.released and result.stable
    assert result.horizontal_error <= 0.020
    assert result.vertical_error <= 0.006
    assert result.orientation_error <= 0.15
    assert result.placement_error == pytest.approx(math.dist(result.final_position, result.destination))
    assert result.simulated_seconds > 0 and result.wall_seconds > 0
    assert bullet.getNumConstraints(physicsClientId=scene.client_id) == 0
    assert not bullet.getContactPoints(scene.robot_id, body, physicsClientId=scene.client_id)
    scene.step(120)
    settled, _ = block_estimate(scene, body)
    assert settled == pytest.approx(result.final_position, abs=0.001)


def test_failed_grasp_propagates(scene: SimulationEnvironment) -> None:
    body = scene.block_ids["red"]
    (x, y, z), size = block_estimate(scene, body)
    result = scene.pick_place.pick_and_place(body, (x - 0.10, y, z), size, (0.14, -0.10))
    assert not result.success and result.failure_stage == "grasp"
    assert result.failure_kind == result.grasp.failure == "empty_grasp"
    assert result.released is None


def test_transport_stops_after_physical_loss(
    scene: SimulationEnvironment, monkeypatch: pytest.MonkeyPatch,
) -> None:
    body = scene.block_ids["red"]
    position, size = block_estimate(scene, body)
    original = scene.grasp.check_retention
    checks = 0

    def release_then_check(*args):
        nonlocal checks
        checks += 1
        scene.robot.open_gripper()
        scene.step(120)
        return original(*args)

    monkeypatch.setattr(scene.grasp, "check_retention", release_then_check)
    result = scene.pick_place.pick_and_place(body, position, size, (0.14, -0.10))
    assert not result.success and result.failure_stage == "transport"
    assert result.failure_kind == "retention_failure"
    assert result.grasp.success and result.retention.finger_forces == (0, 0)
    assert checks == 1


@pytest.mark.parametrize(("method", "kind"), [
    ("released", "release_failure"),
    ("stable", "unstable_placement"),
])
def test_verification_failure_is_structured(
    scene: SimulationEnvironment, monkeypatch: pytest.MonkeyPatch, method: str, kind: str,
) -> None:
    monkeypatch.setattr(BulletPlacementScene, method, lambda *args: False)
    body = scene.block_ids["red"]
    position, size = block_estimate(scene, body)
    result = scene.pick_place.pick_and_place(body, position, size, (0.14, -0.10))
    assert not result.success and result.failure_stage == "verification"
    assert result.failure_kind == kind and result.failure_reason
    assert result.final_position is not None and result.placement_error is not None


def test_outside_tolerance_is_a_failed_placement(scene: SimulationEnvironment) -> None:
    scene.config["placement"]["horizontal_tolerance"] = 0.001
    scene.reset(seed=7)
    scene.step(180)
    body = scene.block_ids["red"]
    position, size = block_estimate(scene, body)
    result = scene.pick_place.pick_and_place(body, position, size, (0.14, -0.10))
    assert not result.success and result.failure_kind == "placement_tolerance"
    assert result.released and result.stable
    assert result.horizontal_error > 0.001


def test_reset_replaces_controller_and_resets_time(scene: SimulationEnvironment) -> None:
    previous = scene.pick_place
    assert scene.simulation_time == pytest.approx(0.75)
    scene.reset()
    assert scene.simulation_time == 0
    scene.step(180)
    body = scene.block_ids["blue"]
    position, size = block_estimate(scene, body)
    with pytest.raises(RuntimeError, match="reset"):
        previous.pick_and_place(body, position, size, (0.31, 0.04))
    result = scene.pick_place.pick_and_place(body, position, size, (0.31, 0.04))
    assert result.success, result.failure_reason
