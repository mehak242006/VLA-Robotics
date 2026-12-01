"""Exercise the Panda controller against real PyBullet physics in DIRECT mode."""

from collections.abc import Iterator
from pathlib import Path

import pybullet as bullet
import pytest

from simulation import SimulationEnvironment
from simulation.environment import DEFAULT_CONFIG


@pytest.fixture
def scene() -> Iterator[SimulationEnvironment]:
    with SimulationEnvironment() as environment:
        yield environment


def test_joint_discovery_and_state(scene: SimulationEnvironment) -> None:
    robot = scene.robot
    assert [joint.name for joint in robot.arm_joints] == [
        f"panda_joint{number}" for number in range(1, 8)
    ]
    assert [joint.name for joint in robot.finger_joints] == [
        "panda_finger_joint1", "panda_finger_joint2",
    ]
    for joint in robot.get_joint_info():
        data = bullet.getJointInfo(scene.robot_id, joint.index, physicsClientId=scene.client_id)
        assert joint.joint_type == data[2]
        assert (joint.lower_limit, joint.upper_limit, joint.max_force, joint.max_velocity) == data[8:12]
        assert joint.movable == (joint in robot.arm_joints + robot.finger_joints)
    assert robot.get_joint_positions() == pytest.approx(scene.config["robot"]["joint_positions"])
    assert robot.get_joint_velocities() == pytest.approx([0] * 7)


def test_individual_joint_motion_is_incremental_and_speed_limited(
    scene: SimulationEnvironment, monkeypatch: pytest.MonkeyPatch,
) -> None:
    robot = scene.robot
    joint = robot.arm_joints[0]
    initial = robot.get_joint_positions()
    positions = [initial[0]]
    velocities = []
    step = scene.step

    def record_step() -> None:
        step()
        positions.append(robot.get_joint_positions()[0])
        velocities.append(robot.get_joint_velocities()[0])

    monkeypatch.setattr(scene, "step", record_step)
    robot.move_joint(joint.index, initial[0] + 0.25)
    speed = min(scene.config["robot"]["joint_speed"], joint.max_velocity)
    assert len(positions) > 20
    assert max(abs(velocity) for velocity in velocities) <= speed + 0.01
    assert max(abs(b - a) for a, b in zip(positions, positions[1:])) <= (speed + 0.01) * scene.time_step
    tolerance = scene.config["robot"]["position_tolerance"]
    assert robot.get_joint_positions() == pytest.approx((initial[0] + 0.25, *initial[1:]), abs=tolerance)


def test_all_arm_joints_move_and_return_home(scene: SimulationEnvironment) -> None:
    robot = scene.robot
    target = [position + 0.10 for position in robot.home_positions]
    tolerance = scene.config["robot"]["position_tolerance"]
    robot.move_joints(target)
    assert robot.get_joint_positions() == pytest.approx(target, abs=tolerance)
    robot.move_home()
    robot.wait_for_motion(tolerance=tolerance)
    assert robot.get_joint_positions() == pytest.approx(robot.home_positions, abs=tolerance)


def test_home_can_differ_from_initial_pose(tmp_path: Path) -> None:
    config_path = tmp_path / "scene.toml"
    config = DEFAULT_CONFIG.read_text(encoding="utf-8")
    config_path.write_text(
        config.replace("home_positions = [0.0", "home_positions = [0.24"),
        encoding="utf-8",
    )
    with SimulationEnvironment(config_path=config_path) as scene:
        assert scene.robot.get_joint_positions()[0] == pytest.approx(0.0)
        scene.robot.move_home()
        assert scene.robot.get_joint_positions()[0] == pytest.approx(
            0.24, abs=scene.config["robot"]["position_tolerance"],
        )


def test_invalid_arm_commands_are_rejected_before_motion(scene: SimulationEnvironment) -> None:
    robot = scene.robot
    initial = robot.get_joint_positions()
    for index in (-1, True, robot.finger_joints[0].index):
        with pytest.raises(ValueError, match="Invalid arm joint index"):
            robot.move_joint(index, 0.1)
    joint = robot.arm_joints[0]
    for value in (float("inf"), float("nan"), "0.2"):
        with pytest.raises(ValueError, match="finite number"):
            robot.move_joint(joint.index, value)
    with pytest.raises(ValueError, match="must be within"):
        robot.move_joint(joint.index, joint.upper_limit + 0.1)
    with pytest.raises(ValueError, match="must be within"):
        robot.move_joints((0.25, *initial[1:-1], robot.arm_joints[-1].lower_limit - 0.1))
    with pytest.raises(ValueError, match="seven"):
        robot.move_joints([0.0])
    assert robot.get_joint_positions() == initial


def test_gripper_tracks_width_symmetrically(scene: SimulationEnvironment) -> None:
    robot = scene.robot
    tolerance = scene.config["robot"]["gripper_tolerance"]
    for move, width in (
        (robot.open_gripper, robot.open_gripper_width),
        (lambda: robot.set_gripper_width(0.04), 0.04),
        (robot.close_gripper, robot.min_gripper_width),
    ):
        move()
        assert robot.get_gripper_width() == pytest.approx(width, abs=2 * tolerance)
        for finger in robot.finger_joints:
            state = bullet.getJointState(scene.robot_id, finger.index, physicsClientId=scene.client_id)
            assert state[0] == pytest.approx(width / 2, abs=tolerance)
    for width in (-0.01, robot.max_gripper_width + 0.01, float("nan")):
        with pytest.raises(ValueError, match="Gripper width"):
            robot.set_gripper_width(width)


def test_timeout_holds_current_pose_and_allows_recovery(scene: SimulationEnvironment) -> None:
    robot = scene.robot
    joint = robot.arm_joints[0]
    goal = robot.get_joint_positions()[0] + 0.5
    with pytest.raises(TimeoutError, match="simulated seconds"):
        robot.move_joint(joint.index, goal, timeout=0.10)
    stopped = robot.get_joint_positions()[0]
    assert abs(goal - stopped) > 0.1
    scene.step(240)
    assert robot.get_joint_positions()[0] == pytest.approx(stopped, abs=0.005)
    robot.move_joint(joint.index, goal)
    assert robot.get_joint_positions()[0] == pytest.approx(goal, abs=0.005)


def test_controller_lifetime_follows_scene(scene: SimulationEnvironment) -> None:
    previous = scene.robot
    previous.move_joint(previous.arm_joints[0].index, 0.2)
    scene.reset()
    assert scene.robot.get_joint_positions() == pytest.approx(scene.config["robot"]["joint_positions"])
    with pytest.raises(RuntimeError, match="closed or reset"):
        previous.get_joint_positions()
    scene.robot.move_home()
    scene.close()
    with pytest.raises(RuntimeError, match="closed or reset"):
        scene.robot.get_gripper_width()
