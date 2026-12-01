"""Integration tests using the real, headless PyBullet engine."""

from pathlib import Path

import pybullet as bullet
import pytest

from simulation import SimulationEnvironment
from simulation.environment import DEFAULT_CONFIG
from simulation.objects import BLOCK_COLORS


def block_positions(environment: SimulationEnvironment) -> dict[str, tuple[float, ...]]:
    """Read simulator positions for setup and physics assertions."""
    return {
        name: bullet.getBasePositionAndOrientation(
            body, physicsClientId=environment.client_id
        )[0]
        for name, body in environment.block_ids.items()
    }


def test_scene_contains_panda_and_four_colored_blocks() -> None:
    with SimulationEnvironment() as environment:
        client = environment.client_id
        assert bullet.getNumBodies(physicsClientId=client) == 7
        assert bullet.getBodyInfo(environment.robot_id, physicsClientId=client)[1] == b"panda"
        joints = {
            bullet.getJointInfo(environment.robot_id, index, physicsClientId=client)[1]: index
            for index in range(bullet.getNumJoints(environment.robot_id, physicsClientId=client))
        }
        for finger in (b"panda_finger_joint1", b"panda_finger_joint2"):
            assert bullet.getJointState(
                environment.robot_id, joints[finger], physicsClientId=client
            )[0] == pytest.approx(environment.config["robot"]["finger_opening"])
        assert environment.block_ids.keys() == BLOCK_COLORS.keys()
        for name, body in environment.block_ids.items():
            rgba = bullet.getVisualShapeData(body, physicsClientId=client)[0][7]
            assert rgba == pytest.approx(BLOCK_COLORS[name])


def test_blocks_fall_and_rest_on_table() -> None:
    with SimulationEnvironment() as environment:
        initial_positions = block_positions(environment)
        environment.step(240)
        resting_height = environment.table_height + environment.config["blocks"]["size"] / 2
        for name, (_, _, height) in block_positions(environment).items():
            assert height < initial_positions[name][2]
            assert height == pytest.approx(resting_height, abs=0.002)
            assert bullet.getContactPoints(
                environment.block_ids[name], environment.table_id,
                physicsClientId=environment.client_id,
            )


def test_reset_reproduces_seeded_positions() -> None:
    with SimulationEnvironment(seed=4) as environment:
        initial_positions = block_positions(environment)
        environment.step(120)
        assert block_positions(environment) != initial_positions
        environment.reset()
        assert block_positions(environment) == initial_positions
        environment.reset(seed=12)
        new_positions = block_positions(environment)
        assert new_positions != initial_positions
        environment.reset()
        assert block_positions(environment) == new_positions


def test_config_sets_block_positions(tmp_path: Path) -> None:
    config = DEFAULT_CONFIG.read_text(encoding="utf-8")
    config_path = tmp_path / "scene.toml"
    config_path.write_text(
        config.replace("red = [0.02, -0.23]", "red = [0.15, -0.32]")
        .replace("position_jitter = 0.015", "position_jitter = 0.0"),
        encoding="utf-8",
    )
    with SimulationEnvironment(config_path=config_path) as environment:
        assert block_positions(environment)["red"][:2] == pytest.approx((0.15, -0.32))


def test_cleanup_is_idempotent_and_client_local() -> None:
    with SimulationEnvironment() as second:
        with SimulationEnvironment() as first:
            first.reset()
            assert bullet.getNumBodies(physicsClientId=second.client_id) == 7
        assert not bullet.isConnected(first.client_id)
        first.close()
        assert second.is_connected
        second.step()
        with pytest.raises(RuntimeError, match="closed"):
            first.step()
