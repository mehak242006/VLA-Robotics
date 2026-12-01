"""Verify Panda kinematics and Cartesian motion in PyBullet DIRECT mode."""

import math
import sys
from collections.abc import Iterator
from pathlib import Path

import pybullet as bullet
import pytest

from examples import cartesian_control_demo
from simulation import SimulationEnvironment
from simulation.cartesian import CartesianMotionError, InverseKinematicsError
from simulation.environment import DEFAULT_CONFIG


@pytest.fixture
def scene() -> Iterator[SimulationEnvironment]:
    with SimulationEnvironment() as environment:
        yield environment


def test_grasp_target_pose_uses_world_link_frame(scene: SimulationEnvironment) -> None:
    controller = scene.cartesian
    joint_info = bullet.getJointInfo(
        scene.robot_id, controller.link_index, physicsClientId=scene.client_id
    )
    assert joint_info[12] == b"panda_grasptarget"
    state = bullet.getLinkState(scene.robot_id, controller.link_index, physicsClientId=scene.client_id)
    pose = controller.get_pose()
    assert pose.position == controller.get_position() == state[4]
    assert pose.orientation == controller.get_orientation() == state[5]
    assert math.hypot(*pose.orientation) == pytest.approx(1)
    assert pose.position[2] > scene.table_height


def test_ik_preserves_active_scene_and_returns_limited_angles(
    scene: SimulationEnvironment, monkeypatch: pytest.MonkeyPatch,
) -> None:
    controller = scene.cartesian
    initial_pose = controller.get_pose()
    positions = scene.robot.get_joint_positions()
    velocities = scene.robot.get_joint_velocities()
    block_id = scene.block_ids["red"]
    block_pose = bullet.getBasePositionAndOrientation(block_id, physicsClientId=scene.client_id)
    clients = []
    connect = bullet.connect

    def track_client(mode: int) -> int:
        client = connect(mode)
        clients.append(client)
        return client

    monkeypatch.setattr(bullet, "connect", track_client)
    target = (0.03, -0.10, 1.02)
    solution = controller.solve_ik(target)
    assert len(solution) == 7
    for joint, angle in zip(scene.robot.arm_joints, solution):
        assert joint.lower_limit <= angle <= joint.upper_limit
    assert scene.robot.get_joint_positions() == positions
    assert scene.robot.get_joint_velocities() == velocities
    assert controller.get_pose() == initial_pose
    assert bullet.getBasePositionAndOrientation(block_id, physicsClientId=scene.client_id) == block_pose
    assert len(clients) == 1 and not bullet.isConnected(clients[0])
    scene.robot.move_joints(solution)
    assert controller.target_reached(target)


def test_absolute_and_relative_motion_accuracy(scene: SimulationEnvironment) -> None:
    controller = scene.cartesian
    target = (0.07, 0.08, 1.01)
    result = controller.move_to(target)
    assert result.pose == controller.get_pose()
    assert result.position_error == pytest.approx(math.dist(result.pose.position, target))
    assert controller.position_error(target) == pytest.approx(result.position_error)
    assert result.position_error <= controller.position_tolerance
    assert result.orientation_error is None

    offset = (-0.05, 0.04, 0.02)
    requested = tuple(value + delta for value, delta in zip(result.pose.position, offset))
    relative = controller.move_by(offset)
    assert relative.requested_position == pytest.approx(requested)
    assert relative.position_error <= controller.position_tolerance
    assert not controller.target_reached((0.35, 0.35, 1.25))


def test_requested_orientation_is_reached(scene: SimulationEnvironment) -> None:
    controller = scene.cartesian
    initial = controller.get_orientation()
    target = (0.08, 0.08, 1.02)
    rotation = bullet.getQuaternionFromEuler((0.0, 0.0, 0.24))
    _, requested = bullet.multiplyTransforms((0, 0, 0), rotation, (0, 0, 0), initial)
    assert not controller.target_reached(controller.get_position(), requested)
    result = controller.move_to(target, requested)
    actual = result.pose.orientation
    dot = abs(sum(a * b for a, b in zip(actual, requested)))
    measured_error = 2 * math.acos(min(1.0, dot / (math.hypot(*actual) * math.hypot(*requested))))
    assert result.orientation_error == pytest.approx(measured_error, abs=1e-7)
    assert measured_error <= controller.orientation_tolerance
    assert result.position_error <= controller.position_tolerance
    assert controller.target_reached(target, tuple(-value for value in requested))


def test_invalid_targets_leave_arm_at_home(scene: SimulationEnvironment) -> None:
    controller = scene.cartesian
    initial = scene.robot.get_joint_positions()
    for position in ((0.1, 1.0), (0, 0, float("nan")), (0, 0, float("inf")), (0, True, 1.0)):
        with pytest.raises(ValueError, match="Target position"):
            controller.move_to(position)
    for quaternion in ((0, 0, 1), (0, 0, 0, 0), (0, 0, 0, 2), (0, 0, 0, float("nan"))):
        with pytest.raises(ValueError, match="Orientation quaternion"):
            controller.solve_ik((0.05, 0.1, 1.0), quaternion)
    with pytest.raises(ValueError, match="outside workspace"):
        controller.move_to((3.0, 0.0, 1.0))
    with pytest.raises(InverseKinematicsError, match="position error"):
        controller.move_to(controller.workspace_max)
    assert scene.robot.get_joint_positions() == initial
    scene.step(120)
    assert scene.robot.get_joint_positions() == pytest.approx(initial, abs=0.001)


def test_timeout_reports_error_and_allows_recovery(scene: SimulationEnvironment) -> None:
    controller = scene.cartesian
    with pytest.raises(TimeoutError, match="simulated seconds.*position error"):
        controller.move_to((0.1, 0.15, 0.99), timeout=0.10)
    stopped = scene.robot.get_joint_positions()
    scene.step(240)
    assert scene.robot.get_joint_positions() == pytest.approx(stopped, abs=0.005)
    controller.move_to((0.1, 0.15, 0.99))


def test_measured_miss_is_reported(
    scene: SimulationEnvironment, monkeypatch: pytest.MonkeyPatch,
) -> None:
    robot = scene.robot
    initial = robot.get_joint_positions()
    move_joints = robot.move_joints

    def finish_at_home(angles: tuple[float, ...], *, timeout: float | None = None) -> None:
        move_joints(initial, timeout=timeout)

    monkeypatch.setattr(robot, "move_joints", finish_at_home)
    with pytest.raises(CartesianMotionError, match="position error.*orientation error"):
        scene.cartesian.move_to((0.03, -0.10, 1.02), scene.cartesian.get_orientation())
    scene.step(120)
    assert robot.get_joint_positions() == pytest.approx(initial, abs=0.001)


def test_cartesian_controller_follows_scene_lifetime(scene: SimulationEnvironment) -> None:
    previous = scene.cartesian
    initial = previous.get_pose()
    previous.move_to((0.03, -0.10, 1.02))
    scene.reset()
    assert scene.cartesian.get_pose() == initial
    with pytest.raises(RuntimeError, match="closed or reset"):
        previous.get_pose()
    scene.close()
    with pytest.raises(RuntimeError, match="closed or reset"):
        scene.cartesian.solve_ik(initial.position)


def test_legacy_config_and_link_override(tmp_path: Path) -> None:
    config_path = tmp_path / "scene.toml"
    config = DEFAULT_CONFIG.read_text(encoding="utf-8")
    start, end = config.index("[cartesian]"), config.index("[blocks]")
    legacy = config[:start] + config[end:]
    config_path.write_text(legacy, encoding="utf-8")
    with SimulationEnvironment(config_path=config_path) as scene:
        assert scene.cartesian.link_name == "panda_grasptarget"
    config_path.write_text(
        legacy + '\n[cartesian]\nend_effector_link = "panda_hand"\n', encoding="utf-8"
    )
    with SimulationEnvironment(config_path=config_path) as scene:
        assert scene.cartesian.link_name == "panda_hand"
        assert scene.cartesian.get_position()[2] > 1.1


def test_demo_avoids_table_and_block_contact(monkeypatch: pytest.MonkeyPatch) -> None:
    class ContactCheckingEnvironment(SimulationEnvironment):
        def step(self, steps: int = 1) -> None:
            super().step(steps)
            for contact in bullet.getContactPoints(bodyA=self.robot_id, physicsClientId=self.client_id):
                body, link = contact[2:4]
                assert body not in self.block_ids.values()
                assert body != self.table_id or link == -1

    monkeypatch.setattr(cartesian_control_demo, "SimulationEnvironment", ContactCheckingEnvironment)
    monkeypatch.setattr(sys, "argv", ["cartesian_control_demo", "--direct"])
    cartesian_control_demo.main()
