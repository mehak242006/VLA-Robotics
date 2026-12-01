"""Plan supported tabletop destinations and execute physical pick-and-place."""

import math
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import pybullet as bullet

from .cartesian import CartesianMotionError, InverseKinematicsError, Position, Quaternion, _position
from .grasp import DOWNWARD, GraspResult
from .robot import _finite, _positive

if TYPE_CHECKING:
    from .environment import SimulationEnvironment


@dataclass(frozen=True)
class PlacementPlan:
    """Object-center destination and corresponding grasp-frame poses."""

    destination: Position
    pre_place: Position
    placement: Position
    release: Position
    retreat: Position
    orientation: Quaternion
    yaw: float | None


@dataclass(frozen=True)
class PickPlaceResult:
    """Measured outcome of a single operation, with timings in seconds."""

    success: bool
    destination: Position | None
    grasp: GraspResult | None
    final_position: Position | None
    horizontal_error: float | None
    vertical_error: float | None
    placement_error: float | None
    orientation_error: float | None
    stable: bool | None
    released: bool | None
    retention: GraspResult | None
    simulated_seconds: float
    wall_seconds: float
    failure_stage: str | None = None
    failure_reason: str | None = None
    failure_kind: str | None = None


class PlacementPlanner:
    """Compute tool poses from a tabletop model and supplied obstacle estimates."""

    def __init__(
        self, table_center: Sequence[float], table_size: Sequence[float],
        placement: dict[str, Any], grasp: dict[str, Any],
    ) -> None:
        self.table_height = table_size[2]
        self._center = tuple(table_center)
        self._half_size = (table_size[0] / 2, table_size[1] / 2)
        self._transport = _positive(placement["transport_clearance"], "Transport clearance")
        self._approach = _positive(placement["approach_clearance"], "Placement approach clearance")
        self._retreat = _positive(placement["retreat_clearance"], "Retreat clearance")
        self._clearance = _positive(placement["destination_clearance"], "Destination clearance")
        self._offset = _finite(grasp["grasp_center_offset"], "Grasp center offset")
        self._release = _positive(grasp["release_clearance"], "Release clearance")
        self._overhang = _positive(grasp["fingertip_overhang"], "Fingertip overhang")

    def plan(
        self, dimensions: Sequence[float], destination: Sequence[float],
        *, obstacles: Sequence[tuple[Position, Position]] = (),
        source_yaw: float = 0.0, yaw: float | None = None,
    ) -> PlacementPlan:
        """Plan an upright placement at world XY or a supported world XYZ center."""
        dx, dy, dz = _position(dimensions, "Object dimensions")
        if min(dx, dy, dz) <= 0:
            raise ValueError("Object dimensions must be positive")
        x, y, z = self.destination_center(destination, dz)
        center_z = self.table_height + dz / 2
        if not math.isclose(z, center_z, rel_tol=0.0, abs_tol=1e-6):
            raise ValueError(f"Destination center height must be {center_z:.6f} m for tabletop support")
        source_yaw = _finite(source_yaw, "Source yaw")
        yaw = None if yaw is None else math.remainder(_finite(yaw, "Destination yaw"), math.tau)
        footprint_yaw = source_yaw if yaw is None else yaw
        cosine, sine = abs(math.cos(footprint_yaw)), abs(math.sin(footprint_yaw))
        half_x = (cosine * dx + sine * dy) / 2
        half_y = (sine * dx + cosine * dy) / 2
        if any(
            abs(value - center) + half_block > half_table
            for value, center, half_block, half_table in zip(
                (x, y), self._center, (half_x, half_y), self._half_size
            )
        ):
            raise ValueError("Destination footprint extends outside the tabletop support area")
        for minimum, maximum in obstacles:
            if (
                x + half_x + self._clearance > minimum[0]
                and x - half_x - self._clearance < maximum[0]
                and y + half_y + self._clearance > minimum[1]
                and y - half_y - self._clearance < maximum[1]
            ):
                raise ValueError("Destination overlaps another block or its required clearance")

        place_z = center_z + self._offset
        release_z = max(place_z + self._release, self.table_height + self._overhang + self._release)
        obstacle_top = max((bounds[1][2] for bounds in obstacles), default=self.table_height)
        transport_z = max(
            self.table_height + self._transport + dz / 2 + self._offset,
            obstacle_top + self._clearance + dz / 2 + self._offset,
            release_z + self._approach,
        )
        delta = 0.0 if yaw is None else math.remainder(yaw - source_yaw, math.tau)
        orientation = (math.cos(delta / 2), math.sin(delta / 2), 0.0, 0.0)
        return PlacementPlan(
            (x, y, center_z), (x, y, transport_z), (x, y, place_z), (x, y, release_z),
            (x, y, release_z + self._retreat), orientation, yaw,
        )

    def destination_center(self, destination: Sequence[float], height: float) -> Position:
        """Normalize XY or XYZ coordinates to a finite object center."""
        try:
            coordinates = tuple(destination)
        except TypeError as error:
            raise ValueError("Destination requires two or three finite coordinates") from error
        if len(coordinates) == 2:
            coordinates = (*coordinates, self.table_height + height / 2)
        return _position(coordinates, "Destination")


class BulletPlacementScene:
    """Supply simulator estimates and placement verification measurements."""

    def __init__(self, environment: "SimulationEnvironment") -> None:
        self._environment = environment
        self._client = environment.client_id

    def obstacles(self, target: int) -> tuple[tuple[Position, Position], ...]:
        """Return world AABBs for the other blocks."""
        return tuple(
            bullet.getAABB(body, physicsClientId=self._client)
            for body in self._environment.block_ids.values() if body != target
        )

    def pose(self, body: int) -> tuple[Position, Quaternion]:
        """Return the block's world pose."""
        return bullet.getBasePositionAndOrientation(body, physicsClientId=self._client)

    def released(self, body: int) -> bool:
        """Check that the released block has no contact with the robot."""
        return not bullet.getContactPoints(
            self._environment.robot_id, body, physicsClientId=self._client,
        )

    def stable(self, body: int, linear_limit: float, angular_limit: float) -> bool:
        """Check table support and bounded linear and angular speeds."""
        linear, angular = bullet.getBaseVelocity(body, physicsClientId=self._client)
        return (
            math.hypot(*linear) <= linear_limit
            and math.hypot(*angular) <= angular_limit
            and bool(bullet.getContactPoints(body, self._environment.table_id, physicsClientId=self._client))
        )


class PickPlaceController:
    """Compose physical grasp, transport, release, and placement verification."""

    def __init__(self, environment: "SimulationEnvironment") -> None:
        self._environment = environment
        self._robot = environment.robot
        self._cartesian = environment.cartesian
        self._grasp = environment.grasp
        self._scene = BulletPlacementScene(environment)
        table = environment.config["table"]
        config = environment.config["placement"]
        self.planner = PlacementPlanner(table["center_xy"], table["size"], config, environment.config["grasp"])
        self._horizontal = _positive(config["horizontal_tolerance"], "Horizontal tolerance")
        self._preload = _positive(config["transport_preload"], "Transport preload")
        self._vertical = _positive(config["vertical_tolerance"], "Vertical tolerance")
        self._orientation = _positive(config["orientation_tolerance"], "Placement orientation tolerance")
        self._settle = _positive(config["settle_seconds"], "Settling duration")
        self._stability = _positive(config["stability_seconds"], "Stability duration")
        self._linear = _positive(config["max_linear_speed"], "Maximum linear speed")
        self._angular = _positive(config["max_angular_speed"], "Maximum angular speed")

    def plan(
        self, body: int, dimensions: Sequence[float], destination: Sequence[float],
        *, yaw: float | None = None,
    ) -> PlacementPlan:
        """Validate the destination against scene estimates and IK before motion."""
        self._robot._require_active()
        if type(body) is not int or body not in self._environment.block_ids.values():
            raise ValueError("Expected an active tabletop block body ID")
        _, source_orientation = self._scene.pose(body)
        source_yaw = bullet.getEulerFromQuaternion(source_orientation)[2]
        plan = self.planner.plan(
            dimensions, destination, obstacles=self._scene.obstacles(body), source_yaw=source_yaw, yaw=yaw,
        )
        for position in (plan.placement, plan.pre_place, plan.release, plan.retreat):
            self._cartesian._validate_target(position, plan.orientation)
        for position in (plan.pre_place, plan.release, plan.retreat):
            self._cartesian.solve_ik(position, plan.orientation)
        if plan.orientation != DOWNWARD:
            self._cartesian.solve_ik(plan.pre_place, DOWNWARD)
        return plan

    def pick_and_place(
        self, body: int, position: Sequence[float], dimensions: Sequence[float],
        destination: Sequence[float], *, yaw: float | None = None,
    ) -> PickPlaceResult:
        """Pick up the active block and place its center at the validated destination."""
        self._robot._require_active()
        sim_start = self._environment.simulation_time
        wall_start = time.perf_counter()
        plan: PlacementPlan | None = None
        requested: Position | None = None
        grasp: GraspResult | None = None
        retention: GraspResult | None = None
        released = None
        stable = None
        stage = "validation"

        def finish(kind: str | None = None, reason: str | None = None) -> PickPlaceResult:
            target = plan.destination if plan is not None else requested
            final = horizontal = vertical = error = angle = None
            if plan is not None:
                final, rotation = self._scene.pose(body)
                horizontal = math.dist(final[:2], plan.destination[:2])
                vertical = abs(final[2] - plan.destination[2])
                error = math.hypot(horizontal, vertical)
                if plan.yaw is not None:
                    goal = bullet.getQuaternionFromEuler((0.0, 0.0, plan.yaw))
                    dot = abs(sum(a * b for a, b in zip(rotation, goal)))
                    angle = 2 * math.acos(min(1.0, dot))
            return PickPlaceResult(
                kind is None, target, grasp, final, horizontal, vertical, error, angle, stable, released, retention,
                self._environment.simulation_time - sim_start, time.perf_counter() - wall_start,
                None if kind is None else stage, reason, kind,
            )

        try:
            requested = self.planner.destination_center(destination, _position(dimensions, "Object dimensions")[2])
            plan = self.plan(body, dimensions, destination, yaw=yaw)
            source = self._grasp.plan(position, dimensions)
            lift_height = plan.pre_place[2] - source.grasp[2]
            source = self._grasp.plan(position, dimensions, lift_height=lift_height)
        except InverseKinematicsError as error:
            return finish("ik_failure", str(error))
        except ValueError as error:
            return finish("invalid_target", str(error))

        stage = "grasp"
        initial_z = self._scene.pose(body)[0][2]
        grasp = self._grasp.grasp_and_lift(body, position, dimensions, lift_height=lift_height)
        if not grasp.success:
            return finish(grasp.failure or "grasp_failure", grasp.reason)

        reference = self._grasp.relative_object_position(body)
        try:
            stage = "transport"
            assert grasp.gripper_width is not None
            # A symmetric target near the measured aperture leaves less room for
            # the two independent finger motors to slide together around the block.
            self._robot.command_gripper_width(max(
                self._robot.min_gripper_width, grasp.gripper_width - self._preload,
            ))
            for waypoint in self._grasp._waypoints(source.lift, plan.pre_place):
                self._cartesian.move_to(waypoint, DOWNWARD)
                retention = self._grasp.check_retention(body, source, initial_z, reference)
                if not retention.success:
                    return finish("retention_failure", retention.reason)
            if plan.yaw is not None:
                self._cartesian.move_to(plan.pre_place, plan.orientation)
                retention = self._grasp.check_retention(body, source, initial_z, reference)
                if not retention.success:
                    return finish("retention_failure", retention.reason)

            stage = "descent"
            for waypoint in self._grasp._waypoints(plan.pre_place, plan.release):
                self._cartesian.move_to(waypoint, plan.orientation)
                retention = self._grasp.check_retention(body, source, initial_z, reference)
                if not retention.success:
                    return finish("retention_failure", retention.reason)

            stage = "release"
            self._robot.set_gripper_width(self._robot.max_gripper_width)
            for _ in self._grasp._advance(self._settle):
                pass

            stage = "retreat"
            for waypoint in self._grasp._waypoints(plan.release, plan.retreat):
                self._cartesian.move_to(waypoint, plan.orientation)
        except InverseKinematicsError as error:
            return finish("ik_failure", str(error))
        except (TimeoutError, CartesianMotionError) as error:
            return finish("motion_failure", str(error))

        stage = "verification"
        stable = True
        released = True
        for _ in self._grasp._advance(self._stability):
            stable &= self._scene.stable(body, self._linear, self._angular)
            released &= self._scene.released(body)
        if not released:
            return finish("release_failure", "The robot contacted the block after retreat")
        if not stable:
            return finish("unstable_placement", "The block did not remain supported and within speed limits")
        result = finish()
        assert result.horizontal_error is not None and result.vertical_error is not None
        if (
            result.horizontal_error > self._horizontal
            or result.vertical_error > self._vertical
            or (result.orientation_error is not None and result.orientation_error > self._orientation)
        ):
            return finish(
                "placement_tolerance",
                f"Placement outside tolerance (horizontal {result.horizontal_error:.4f} m, "
                f"vertical {result.vertical_error:.4f} m, orientation {result.orientation_error} rad)",
            )
        return result
