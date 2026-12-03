"""Plan and verify motor-driven top-down grasps of upright tabletop blocks."""

import math
import time
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import pybullet as bullet

from .cartesian import CartesianMotionError, InverseKinematicsError, Position, Quaternion, _position
from .robot import _finite, _positive

if TYPE_CHECKING:
    from .environment import SimulationEnvironment


DOWNWARD: Quaternion = (1.0, 0.0, 0.0, 0.0)


@dataclass(frozen=True)
class GraspPlan:
    """World-frame waypoints for an axis-aligned block estimate."""

    pre_grasp: Position
    grasp: Position
    lift: Position
    orientation: Quaternion
    opening_width: float
    object_width: float
    minimum_lift: float


@dataclass(frozen=True)
class GraspResult:
    """Outcome of one grasp attempt and measurements at its end."""

    success: bool
    failure: str | None = None
    reason: str | None = None
    finger_forces: tuple[float, float] = (0.0, 0.0)
    gripper_width: float | None = None
    lift_height: float | None = None
    relative_distance: float | None = None
    relative_drift: float | None = None
    held_seconds: float = 0.0


class GraspController:
    """Plan from estimates and verify the physical result using simulator state."""

    def __init__(self, environment: "SimulationEnvironment") -> None:
        self._environment = environment
        self._robot = environment.robot
        self._cartesian = environment.cartesian
        self._client = environment.client_id
        config = environment.config["grasp"]
        self._approach = _positive(config["approach_clearance"], "Approach clearance")
        self._offset = _finite(config["grasp_center_offset"], "Grasp center offset")
        self._tip_overhang = _positive(config["fingertip_overhang"], "Fingertip overhang")
        self._opening_clearance = _positive(config["opening_clearance"], "Opening clearance")
        self._spacing = _positive(config["waypoint_spacing"], "Waypoint spacing")
        self.lift_height = _positive(config["lift_height"], "Lift height")
        self._lift_fraction = _positive(config["minimum_lift_fraction"], "Minimum lift fraction")
        if self._lift_fraction > 1:
            raise ValueError("Minimum lift fraction must be at most 1")
        self._close_seconds = _positive(config["close_seconds"], "Closing duration")
        self._hold_seconds = _positive(config["hold_seconds"], "Hold duration")
        self._release_clearance = _positive(config["release_clearance"], "Release clearance")
        self._min_force = _positive(config["minimum_finger_force"], "Minimum finger force")
        self._width_tolerance = _positive(config["width_tolerance"], "Width tolerance")
        self._max_distance = _positive(config["max_relative_distance"], "Maximum relative distance")
        self._max_drift = _positive(config["max_relative_drift"], "Maximum relative drift")

    def plan(
        self, position: Sequence[float], dimensions: Sequence[float],
        *, lift_height: float | None = None,
    ) -> GraspPlan:
        """Plan for an upright block center and its world-axis XYZ dimensions."""
        self._robot._require_active()
        if self._cartesian.link_name != "panda_grasptarget":
            raise ValueError("Top-down grasping requires the panda_grasptarget frame")
        x, y, z = _position(position)
        size = _position(dimensions, "Object dimensions")
        if min(size) <= 0:
            raise ValueError("Object dimensions must be positive")
        height = self.lift_height if lift_height is None else _positive(lift_height, "Lift height")
        width = size[1] + self._opening_clearance
        if width > self._robot.max_gripper_width:
            raise ValueError(f"Required opening {width:.3f} m exceeds the gripper limit")
        # A half-turn about world X aims local +Z down and aligns finger travel with world Y.
        orientation = DOWNWARD
        grasp = (x, y, z + self._offset)
        if grasp[2] - self._tip_overhang <= self._environment.table_height:
            raise ValueError("Grasp would put the fingertips at or below the tabletop")
        pre_grasp = (x, y, max(grasp[2], z + size[2] / 2) + self._approach)
        lift = (x, y, grasp[2] + height)
        for waypoint in (pre_grasp, grasp, lift):
            self._cartesian._validate_target(waypoint, orientation)
        return GraspPlan(pre_grasp, grasp, lift, orientation, width, size[1], height * self._lift_fraction)

    def grasp_and_lift(
        self, body_id: int, position: Sequence[float], dimensions: Sequence[float],
        *, lift_height: float | None = None,
    ) -> GraspResult:
        """Close on a target body, lift it, and check contact and retention."""
        self._robot._require_active()
        try:
            if type(body_id) is not int or body_id not in self._environment.block_ids.values():
                raise ValueError("Expected an active tabletop block body ID")
            plan = self.plan(position, dimensions, lift_height=lift_height)
        except ValueError as error:
            return GraspResult(False, "invalid_target", str(error))

        return self.execute_grasp_plan(body_id,plan)

    def execute_grasp_plan(self, body_id: int, plan: GraspPlan) -> GraspResult:
        """Execute a supplied grasp-and-lift plan in an explicitly selected simulation."""
        self._robot._require_active()
        if type(body_id) is not int or body_id not in (*self._environment.block_ids.values(),
                                                       *self._environment.asset_ids.values()):
            return GraspResult(False,"invalid_target","Expected an active tabletop body ID")
        initial_z = self._body_position(body_id)[2]
        reference: Position | None = None
        held_seconds = 0.0

        def finish(failure: str | None = None, reason: str | None = None) -> GraspResult:
            return self._measure(body_id, initial_z, reference, held_seconds, failure, reason)

        try:
            self._robot.set_gripper_width(plan.opening_width)
            self._cartesian.move_to(plan.pre_grasp, plan.orientation)
            for waypoint in self._waypoints(plan.pre_grasp, plan.grasp):
                self._cartesian.move_to(waypoint, plan.orientation)

            self._robot.command_gripper_width(self._robot.min_gripper_width)
            for _ in self._advance(self._close_seconds):
                pass
            initial_grip = finish()
            if not self._has_grip(initial_grip, plan):
                if (
                    max(initial_grip.finger_forces) < self._min_force
                    and initial_grip.gripper_width is not None
                    and initial_grip.gripper_width < plan.object_width - self._width_tolerance
                ):
                    return finish("empty_grasp", "Gripper closed without a block between its fingers")
                return finish("insufficient_contact", "Closing did not establish bilateral finger contact and the expected aperture")
            reference = self._relative_position(self._body_position(body_id))

            for waypoint in self._waypoints(plan.grasp, plan.lift):
                self._cartesian.move_to(waypoint, plan.orientation)
                if not self._has_grip(finish(), plan):
                    return finish("retention_failure", "Block slipped during the lift")

            raised = self._body_position(body_id)[2] - initial_z
            if raised < plan.minimum_lift:
                return finish("insufficient_lift", f"Lifted {raised:.3f} m, required {plan.minimum_lift:.3f} m")

            for elapsed in self._advance(self._hold_seconds):
                measured = finish()
                assert measured.lift_height is not None
                if not self._has_grip(measured, plan) or measured.lift_height < plan.minimum_lift:
                    return finish("retention_failure", "Block failed to stay in the fingers at the required height")
                held_seconds = elapsed
            return finish()
        except InverseKinematicsError as error:
            return finish("ik_failure", str(error))
        except (TimeoutError, CartesianMotionError) as error:
            return finish("motion_failure", str(error))

    def lower_and_release(self, plan: GraspPlan) -> None:
        """Lower a successfully held block to just above its start and open."""
        self._robot._require_active()
        x, y, z = plan.grasp
        release = (x, y, z + min(self._release_clearance, plan.lift[2] - z))
        for waypoint in self._waypoints(self._cartesian.get_position(), release):
            self._cartesian.move_to(waypoint, plan.orientation)
        self._robot.set_gripper_width(plan.opening_width)
        self._cartesian.move_to(plan.pre_grasp, plan.orientation)

    def relative_object_position(self, body_id: int) -> Position:
        """Read the block center in the active grasp frame."""
        self._robot._require_active()
        return self._relative_position(self._body_position(body_id))

    def check_retention(
        self, body_id: int, plan: GraspPlan, initial_z: float, reference: Position,
    ) -> GraspResult:
        """Reuse the grip criteria to check transport or descent."""
        self._robot._require_active()
        measured = self._measure(body_id, initial_z, reference, 0.0, None, None)
        if self._has_grip(measured, plan):
            return measured
        return replace(
            measured, success=False, failure="retention_failure",
            reason="Block lost bilateral contact, aperture, or relative position",
        )

    def _body_position(self, body_id: int) -> Position:
        return bullet.getBasePositionAndOrientation(body_id, physicsClientId=self._client)[0]

    def _relative_position(self, position: Position) -> Position:
        pose = self._cartesian.get_pose()
        inverse = bullet.invertTransform(pose.position, pose.orientation)
        relative, _ = bullet.multiplyTransforms(*inverse, position, (0.0, 0.0, 0.0, 1.0))
        return relative

    def _measure(
        self, body_id: int, initial_z: float, reference: Position | None,
        held_seconds: float, failure: str | None, reason: str | None,
    ) -> GraspResult:
        position = self._body_position(body_id)
        relative = self._relative_position(position)
        forces = {joint.index: 0.0 for joint in self._robot.finger_joints}
        for contact in bullet.getContactPoints(self._robot.body_id, body_id, physicsClientId=self._client):
            if contact[3] in forces:
                forces[contact[3]] += contact[9]
        first, second = forces.values()
        return GraspResult(
            failure is None, failure, reason, (first, second), self._robot.get_gripper_width(),
            position[2] - initial_z, math.hypot(*relative),
            None if reference is None else math.dist(relative, reference), held_seconds,
        )

    def _has_grip(self, result: GraspResult, plan: GraspPlan) -> bool:
        assert result.gripper_width is not None and result.relative_distance is not None
        return (
            min(result.finger_forces) >= self._min_force
            and abs(result.gripper_width - plan.object_width) <= self._width_tolerance
            and result.relative_distance <= self._max_distance
            and (result.relative_drift is None or result.relative_drift <= self._max_drift)
        )

    def _waypoints(self, start: Position, end: Position) -> Iterator[Position]:
        steps = max(1, math.ceil(math.dist(start, end) / self._spacing))
        for step in range(1, steps + 1):
            fraction = step / steps
            yield (
                start[0] + (end[0] - start[0]) * fraction,
                start[1] + (end[1] - start[1]) * fraction,
                start[2] + (end[2] - start[2]) * fraction,
            )

    def _advance(self, seconds: float) -> Iterator[float]:
        dt = self._environment.time_step
        for step in range(1, math.ceil(seconds / dt) + 1):
            self._environment.step()
            if self._environment.gui:
                time.sleep(dt)
            yield step * dt
