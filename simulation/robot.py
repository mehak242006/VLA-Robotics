"""Discover and control the simulated Franka Panda joints."""

import math
import time
from collections.abc import Sequence
from dataclasses import dataclass
from numbers import Real
from typing import TYPE_CHECKING, Any

import pybullet as bullet

if TYPE_CHECKING:
    from .environment import SimulationEnvironment


PANDA_URDF = "franka_panda/panda.urdf"


@dataclass(frozen=True)
class JointInfo:
    """Joint metadata from the loaded URDF, in radians or meters."""

    name: str
    index: int
    joint_type: int
    lower_limit: float
    upper_limit: float
    max_force: float
    max_velocity: float

    @property
    def movable(self) -> bool:
        """Return whether the joint has a degree of freedom."""
        return self.joint_type != bullet.JOINT_FIXED


def _finite(value: float, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{label} must be a finite number")
    try:
        number = float(value)
    except OverflowError as error:
        raise ValueError(f"{label} must be a finite number") from error
    if not math.isfinite(number):
        raise ValueError(f"{label} must be a finite number")
    return number


def _positive(value: float, label: str) -> float:
    value = _finite(value, label)
    if value <= 0:
        raise ValueError(f"{label} must be positive")
    return value


class PandaRobot:
    """Control a Panda for the lifetime of one simulation scene."""

    def __init__(
        self,
        environment: "SimulationEnvironment",
        base_position: tuple[float, float, float],
        config: dict[str, Any],
    ) -> None:
        self._environment = environment
        self._client = environment.client_id
        self.body_id = bullet.loadURDF(
            PANDA_URDF, basePosition=base_position,
            useFixedBase=True, physicsClientId=self._client,
        )
        joints = []
        for index in range(bullet.getNumJoints(self.body_id, physicsClientId=self._client)):
            info = bullet.getJointInfo(self.body_id, index, physicsClientId=self._client)
            joints.append(JointInfo(info[1].decode(), info[0], info[2], *info[8:12]))
        self._joints = tuple(joints)
        self.arm_joints = tuple(joint for joint in joints if joint.joint_type == bullet.JOINT_REVOLUTE)
        self.finger_joints = tuple(
            joint for joint in joints if joint.joint_type == bullet.JOINT_PRISMATIC
            and joint.name.startswith("panda_finger_joint")
        )
        if len(self.arm_joints) != 7 or len(self.finger_joints) != 2:
            raise RuntimeError("Expected seven Panda arm joints and two finger joints")

        self._arm_by_index = {joint.index: joint for joint in self.arm_joints}
        self._arm_speed = _positive(config["joint_speed"], "Joint speed")
        self._arm_force = _positive(config["motor_force"], "Motor force")
        self._arm_tolerance = _positive(config["position_tolerance"], "Position tolerance")
        self._timeout = _positive(config["movement_timeout"], "Movement timeout")
        self._finger_speed = _positive(config["gripper_speed"], "Finger speed")
        self._finger_force = _positive(config["gripper_force"], "Gripper force")
        self._finger_tolerance = _positive(config["gripper_tolerance"], "Finger tolerance")
        self.home_positions = tuple(
            self._arm_targets(config.get("home_positions", config["joint_positions"])).values()
        )
        self.min_gripper_width = 2 * max(joint.lower_limit for joint in self.finger_joints)
        self.max_gripper_width = 2 * min(joint.upper_limit for joint in self.finger_joints)
        self.open_gripper_width = _finite(
            config.get("gripper_opening_width", 2 * config["finger_opening"]),
            "Open gripper width",
        )
        self._finger_targets(self.open_gripper_width)
        initial = self._arm_targets(config["joint_positions"])
        initial.update(self._finger_targets(2 * config["finger_opening"]))
        for joint, position in initial.items():
            bullet.resetJointState(
                self.body_id, joint.index, position, physicsClientId=self._client
            )
            self._set_motor(joint, position)
        self._targets = initial

    def get_joint_info(self) -> tuple[JointInfo, ...]:
        """Return metadata for all arm, finger and fixed joints."""
        return self._joints

    def get_joint_positions(self) -> tuple[float, ...]:
        """Read the seven arm angles in URDF order, in radians."""
        return tuple(state[0] for state in self._states(self.arm_joints))

    def get_joint_velocities(self) -> tuple[float, ...]:
        """Read the seven arm velocities in radians per second."""
        return tuple(state[1] for state in self._states(self.arm_joints))

    def move_joint(self, index: int, position: float, *, timeout: float | None = None) -> None:
        """Move one arm joint by its PyBullet index to an angle in radians."""
        if type(index) is not int or index not in self._arm_by_index:
            raise ValueError(f"Invalid arm joint index: {index!r}")
        joint = self._arm_by_index[index]
        self._move({joint: self._validate_position(joint, position)}, timeout)

    def move_joints(self, positions: Sequence[float], *, timeout: float | None = None) -> None:
        """Move all seven arm joints to the supplied angles in URDF order."""
        self._move(self._arm_targets(positions), timeout)

    def move_home(self, *, timeout: float | None = None) -> None:
        """Move the arm to the configured home pose."""
        self.move_joints(self.home_positions, timeout=timeout)

    def get_gripper_width(self) -> float:
        """Return the sum of the two finger displacements in meters."""
        return sum(state[0] for state in self._states(self.finger_joints))

    def set_gripper_width(self, width: float, *, timeout: float | None = None) -> None:
        """Move both fingers symmetrically to the requested width in meters."""
        self._move(self._finger_targets(width), timeout)

    def open_gripper(self, *, timeout: float | None = None) -> None:
        """Move the fingers to the configured open width."""
        self.set_gripper_width(self.open_gripper_width, timeout=timeout)

    def close_gripper(self, *, timeout: float | None = None) -> None:
        """Move the fingers to their minimum width."""
        self.set_gripper_width(self.min_gripper_width, timeout=timeout)

    def command_gripper_width(self, width: float) -> None:
        """Set a bounded finger motor target without waiting for obstructed travel."""
        targets = self._finger_targets(width)
        self._require_active()
        self._targets = targets
        for joint, position in targets.items():
            self._set_motor(joint, position)

    def command_arm_positions(self, positions: Sequence[float]) -> None:
        """Set bounded arm motor references for a caller-owned timed trajectory."""
        targets = self._arm_targets(positions)
        self._require_active()
        self._targets = targets
        for joint, position in targets.items():
            self._set_motor(joint, position)

    def wait_for_motion(
        self, *, tolerance: float | None = None, timeout: float | None = None,
    ) -> None:
        """Advance physics until the latest targets are reached or time runs out.

        Timeout uses simulated seconds. A tolerance override uses each joint's
        units. On timeout, the motors hold the measured positions.
        """
        timeout = self._timeout if timeout is None else _positive(timeout, "Timeout")
        if tolerance is not None:
            tolerance = _positive(tolerance, "Position tolerance")
        joints = tuple(self._targets)
        starts = tuple(state[0] for state in self._states(joints))
        goals = tuple(self._targets.values())
        tolerances = tuple(
            tolerance if tolerance is not None else (
                self._finger_tolerance if joint in self.finger_joints else self._arm_tolerance
            )
            for joint in joints
        )
        # Smoothstep's maximum slope is 1.5, so the shared duration
        # bounds each reference velocity and synchronizes all commanded joints.
        duration = max(
            1.5 * abs(goal - start) / self._speed(joint)
            for joint, start, goal in zip(joints, starts, goals)
        )
        step_time = self._environment.time_step
        step_budget = math.floor(timeout / step_time)
        for step in range(step_budget + 1):
            elapsed = step * step_time
            positions = tuple(state[0] for state in self._states(joints))
            if (step == 0 or elapsed >= duration) and all(
                abs(position - goal) <= limit
                for position, goal, limit in zip(positions, goals, tolerances)
            ):
                for joint, goal in self._targets.items():
                    self._set_motor(joint, goal)
                return
            if step == step_budget:
                break
            fraction = min(1.0, (elapsed + step_time) / duration) if duration else 1.0
            blend = fraction * fraction * (3 - 2 * fraction)
            for joint, start, goal in zip(joints, starts, goals):
                target = start + (goal - start) * blend
                self._set_motor(joint, target)
            self._environment.step()
            if self._environment.gui:
                time.sleep(step_time)

        self._hold_positions(joints, positions)
        raise TimeoutError(f"Panda movement did not reach its target within {timeout:g} simulated seconds")

    def _hold_positions(self, joints: Sequence[JointInfo], positions: Sequence[float]) -> None:
        self._targets = {
            joint: min(joint.upper_limit, max(joint.lower_limit, position))
            for joint, position in zip(joints, positions)
        }
        for joint, position in self._targets.items():
            self._set_motor(joint, position)

    def _require_active(self) -> None:
        if not self._environment.is_connected or self._environment.robot is not self:
            raise RuntimeError("Panda controller belongs to a closed or reset simulation scene")

    def _states(self, joints: Sequence[JointInfo]) -> tuple:
        self._require_active()
        return bullet.getJointStates(
            self.body_id, [joint.index for joint in joints], physicsClientId=self._client,
        )

    def _move(self, targets: dict[JointInfo, float], timeout: float | None) -> None:
        self._states(tuple(targets))
        if timeout is not None:
            timeout = _positive(timeout, "Timeout")
        self._targets = targets
        self.wait_for_motion(timeout=timeout)

    def _arm_targets(self, positions: Sequence[float]) -> dict[JointInfo, float]:
        if len(positions) != len(self.arm_joints):
            raise ValueError("Expected seven arm joint positions")
        return {
            joint: self._validate_position(joint, position)
            for joint, position in zip(self.arm_joints, positions)
        }

    def _finger_targets(self, width: float) -> dict[JointInfo, float]:
        width = _finite(width, "Gripper width")
        if not self.min_gripper_width <= width <= self.max_gripper_width:
            raise ValueError(
                f"Gripper width must be within [{self.min_gripper_width}, {self.max_gripper_width}] m"
            )
        return {joint: width / 2 for joint in self.finger_joints}

    @staticmethod
    def _validate_position(joint: JointInfo, position: float) -> float:
        position = _finite(position, f"{joint.name} target")
        if not joint.lower_limit <= position <= joint.upper_limit:
            raise ValueError(
                f"{joint.name} target must be within [{joint.lower_limit}, {joint.upper_limit}] rad"
            )
        return position

    def _speed(self, joint: JointInfo) -> float:
        speed = self._finger_speed if joint in self.finger_joints else self._arm_speed
        return min(speed, joint.max_velocity)

    def _set_motor(self, joint: JointInfo, position: float) -> None:
        force = self._finger_force if joint in self.finger_joints else self._arm_force
        bullet.setJointMotorControl2(
            self.body_id, joint.index, bullet.POSITION_CONTROL,
            targetPosition=position, force=min(force, joint.max_force),
            maxVelocity=self._speed(joint), physicsClientId=self._client,
        )
