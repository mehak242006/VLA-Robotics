"""World-frame Panda kinematics and Cartesian goal execution."""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, cast

import pybullet as bullet
import pybullet_data

from .robot import PANDA_URDF, PandaRobot, _finite, _positive


Position = tuple[float, float, float]
Quaternion = tuple[float, float, float, float]


@dataclass(frozen=True)
class EndEffectorPose:
    """Position in world meters and world orientation as an XYZW quaternion."""

    position: Position
    orientation: Quaternion


@dataclass(frozen=True)
class CartesianResult:
    """Measured pose and errors for a world-frame goal."""

    requested_position: Position
    pose: EndEffectorPose
    position_error: float
    orientation_error: float | None


class InverseKinematicsError(ValueError):
    """The numerical solver did not find a usable joint configuration."""


class CartesianMotionError(RuntimeError):
    """The simulated arm finished outside the requested Cartesian tolerance."""


def _components(values: Sequence[float], size: int, label: str) -> tuple[float, ...]:
    try:
        components = tuple(values)
    except TypeError as error:
        raise ValueError(f"{label} requires {size} finite components") from error
    if len(components) != size:
        raise ValueError(f"{label} requires {size} finite components")
    return tuple(_finite(value, label) for value in components)


def _position(values: Sequence[float], label: str = "Target position") -> Position:
    return cast(Position, _components(values, 3, label))


def _orientation(values: Sequence[float] | None) -> Quaternion | None:
    if values is None:
        return None
    quaternion = _components(values, 4, "Orientation quaternion")
    norm = math.hypot(*quaternion)
    if not math.isclose(norm, 1.0, rel_tol=0.0, abs_tol=0.001):
        raise ValueError("Orientation quaternion must have unit length (XYZW)")
    return cast(Quaternion, tuple(value / norm for value in quaternion))


def _read_pose(body_id: int, link_index: int, client: int) -> EndEffectorPose:
    state = bullet.getLinkState(
        body_id, link_index, computeForwardKinematics=True, physicsClientId=client,
    )
    # Elements 4 and 5 describe the URDF link frame in world coordinates.
    return EndEffectorPose(state[4], state[5])


def _measure(
    pose: EndEffectorPose, position: Position, orientation: Quaternion | None,
) -> CartesianResult:
    angle = None
    if orientation is not None:
        measured = _orientation(pose.orientation)
        assert measured is not None
        # q and -q describe the same rotation. Use the shorter quaternion chord.
        chord = min(math.dist(measured, orientation), math.dist(measured, tuple(-v for v in orientation)))
        angle = 4 * math.asin(min(1.0, chord / 2))
    return CartesianResult(position, pose, math.dist(pose.position, position), angle)


def _describe_errors(result: CartesianResult) -> str:
    message = f"position error {result.position_error:.6f} m"
    if result.orientation_error is not None:
        message += f", orientation error {result.orientation_error:.6f} rad"
    return message


def solve_loaded_ik(
    body_id: int, link: int, client: int, dofs: tuple[int, ...], arm_slots: tuple[int, ...],
    lower: tuple[float, ...], upper: tuple[float, ...], rest: tuple[float, ...],
    target: Position, rotation: Quaternion | None, iterations: int, residual: float,
) -> tuple[tuple[float, ...], CartesianResult, int]:
    """Solve and measure FK in a caller-owned scratch model, enforcing hard limits."""
    orientation_arg = () if rotation is None else (rotation,)
    solution = bullet.calculateInverseKinematics(
        body_id, link, target, *orientation_arg, lowerLimits=lower, upperLimits=upper,
        jointRanges=tuple(hi-lo for lo,hi in zip(lower,upper)), restPoses=rest,
        maxNumIterations=iterations, residualThreshold=residual, physicsClientId=client,
    )
    if len(solution) != len(dofs) or not all(math.isfinite(value) for value in solution):
        raise InverseKinematicsError("IK returned an invalid set of joint values")
    angles = tuple(min(upper[s],max(lower[s],solution[s])) for s in arm_slots)
    limited = sum(not lower[s]-1e-7 <= solution[s] <= upper[s]+1e-7 for s in arm_slots)
    for slot,value in zip(arm_slots,angles):
        bullet.resetJointState(body_id,dofs[slot],value,physicsClientId=client)
    return angles,_measure(_read_pose(body_id,link,client),target,rotation),limited


class CartesianController:
    """Compute and execute Cartesian goals for one Panda scene."""

    def __init__(
        self, robot: PandaRobot, client: int, base_position: Position, config: dict[str, Any],
    ) -> None:
        self._robot = robot
        self._client = client
        self._base_position = base_position
        self.link_name = config["end_effector_link"]
        self.workspace_min = _position(config["workspace_min"], "Workspace minimum")
        self.workspace_max = _position(config["workspace_max"], "Workspace maximum")
        if any(lo >= hi for lo, hi in zip(self.workspace_min, self.workspace_max)):
            raise ValueError("Workspace minimum must be below maximum on every axis")
        self.position_tolerance = _positive(config["position_tolerance"], "Cartesian position tolerance")
        self.orientation_tolerance = _positive(config["orientation_tolerance"], "Orientation tolerance")
        self._iterations = config["ik_max_iterations"]
        if type(self._iterations) is not int or self._iterations < 1:
            raise ValueError("IK maximum iterations must be a positive integer")
        self._residual = _positive(config["ik_residual_threshold"], "IK residual threshold")
        rest = config.get("ik_rest_positions")
        self._rest = None if rest is None else robot._arm_targets(rest)

        info = [
            bullet.getJointInfo(robot.body_id, joint.index, physicsClientId=client)
            for joint in robot.get_joint_info()
        ]
        links = {joint[12].decode(): joint[0] for joint in info}
        if self.link_name not in links:
            raise ValueError(f"Unknown Panda end-effector link: {self.link_name!r}")
        self.link_index = links[self.link_name]
        # PyBullet returns only movable DOFs, ordered by qIndex rather than link index.
        q_indices = {joint[0]: joint[3] for joint in info}
        self._dofs = tuple(sorted(
            (joint for joint in robot.get_joint_info() if q_indices[joint.index] >= 0),
            key=lambda joint: q_indices[joint.index],
        ))
        slots = {joint.index: slot for slot, joint in enumerate(self._dofs)}
        self._arm_slots = tuple(slots[joint.index] for joint in robot.arm_joints)

    def get_pose(self) -> EndEffectorPose:
        """Read the world pose of the configured URDF link frame."""
        self._robot._require_active()
        return _read_pose(self._robot.body_id, self.link_index, self._client)

    def get_position(self) -> Position:
        """Read the world position in meters."""
        return self.get_pose().position

    def get_orientation(self) -> Quaternion:
        """Read the world orientation as an XYZW quaternion."""
        return self.get_pose().orientation

    def position_error(self, position: Sequence[float]) -> float:
        """Return Euclidean distance from the measured pose to a world position."""
        return math.dist(self.get_position(), _position(position))

    def target_reached(
        self, position: Sequence[float], orientation: Sequence[float] | None = None,
    ) -> bool:
        """Check the measured pose against the configured tolerances."""
        return self._within_tolerance(_measure(self.get_pose(), _position(position), _orientation(orientation)))

    def solve_ik(
        self, position: Sequence[float], orientation: Sequence[float] | None = None,
    ) -> tuple[float, ...]:
        """Return seven joint angles, with candidate FK checked in an isolated client."""
        return self._solve(*self._validate_target(position, orientation))

    def move_to(
        self, position: Sequence[float], orientation: Sequence[float] | None = None,
        *, timeout: float | None = None,
    ) -> CartesianResult:
        """Move through joint space toward a world pose and verify the measured result."""
        target, rotation = self._validate_target(position, orientation)
        if timeout is not None:
            timeout = _positive(timeout, "Timeout")
        angles = self._solve(target, rotation)
        try:
            self._robot.move_joints(angles, timeout=timeout)
        except TimeoutError as error:
            result = _measure(self.get_pose(), target, rotation)
            raise TimeoutError(f"{error}; {_describe_errors(result)}") from error
        result = _measure(self.get_pose(), target, rotation)
        if not self._within_tolerance(result):
            self._robot._hold_positions(self._robot.arm_joints, self._robot.get_joint_positions())
            raise CartesianMotionError(f"Panda missed the Cartesian target: {_describe_errors(result)}")
        return result

    def move_by(
        self, displacement: Sequence[float], orientation: Sequence[float] | None = None,
        *, timeout: float | None = None,
    ) -> CartesianResult:
        """Move by a world-axis displacement, optionally requesting a world orientation."""
        dx, dy, dz = _position(displacement, "Displacement")
        x, y, z = self.get_position()
        return self.move_to((x + dx, y + dy, z + dz), orientation, timeout=timeout)

    def _validate_target(
        self, position: Sequence[float], orientation: Sequence[float] | None,
    ) -> tuple[Position, Quaternion | None]:
        target = _position(position)
        rotation = _orientation(orientation)
        if any(
            not lo <= coordinate <= hi
            for coordinate, lo, hi in zip(target, self.workspace_min, self.workspace_max)
        ):
            raise ValueError(
                f"Target position {target} is outside workspace "
                f"{self.workspace_min} to {self.workspace_max} m"
            )
        return target, rotation

    def _within_tolerance(self, result: CartesianResult) -> bool:
        return result.position_error <= self.position_tolerance and (
            result.orientation_error is None or result.orientation_error <= self.orientation_tolerance
        )

    def _solve(self, target: Position, rotation: Quaternion | None) -> tuple[float, ...]:
        current = tuple(state[0] for state in self._robot._states(self._dofs))
        lower = tuple(joint.lower_limit for joint in self._dofs)
        upper = tuple(joint.upper_limit for joint in self._dofs)
        rest = tuple(
            min(hi, max(lo, value if self._rest is None else self._rest.get(joint, value)))
            for joint, value, lo, hi in zip(self._dofs, current, lower, upper)
        )
        scratch = bullet.connect(bullet.DIRECT)
        if scratch < 0:
            raise RuntimeError("Could not open an isolated PyBullet client for IK")
        try:
            bullet.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=scratch)
            body_id = bullet.loadURDF(
                PANDA_URDF, basePosition=self._base_position, useFixedBase=True,
                flags=bullet.URDF_IGNORE_VISUAL_SHAPES | bullet.URDF_IGNORE_COLLISION_SHAPES,
                physicsClientId=scratch,
            )
            for joint, value in zip(self._dofs, current):
                bullet.resetJointState(body_id, joint.index, value, physicsClientId=scratch)
            angles,result,_ = solve_loaded_ik(
                body_id,self.link_index,scratch,tuple(joint.index for joint in self._dofs),self._arm_slots,
                lower,upper,rest,target,rotation,self._iterations,self._residual,
            )
            if not self._within_tolerance(result):
                raise InverseKinematicsError(
                    f"No accurate IK solution for {target}: {_describe_errors(result)}"
                )
            return angles
        finally:
            bullet.disconnect(physicsClientId=scratch)
