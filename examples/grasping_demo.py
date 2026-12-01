"""Demonstrate and benchmark physics-based tabletop grasps."""

import argparse
from collections import Counter

import pybullet as bullet

from simulation import SimulationEnvironment
from simulation.cartesian import CartesianMotionError, Position
from simulation.grasp import GraspResult
from simulation.objects import BLOCK_COLORS


class ContactMonitoringScene(SimulationEnvironment):
    """Record unexpected robot contact pairs at every physics step."""

    target_id: int | None = None

    def __init__(self, *, gui: bool = False, seed: int | None = None) -> None:
        self.unexpected_contacts: set[tuple[int, int]] = set()
        super().__init__(gui=gui, seed=seed)

    def step(self, steps: int = 1) -> None:
        """Advance physics and collect distinct robot-link/body contact pairs."""
        fingers = {joint.index for joint in self.robot.finger_joints}
        for _ in range(steps):
            super().step()
            for contact in bullet.getContactPoints(bodyA=self.robot_id, physicsClientId=self.client_id):
                body, link = contact[2:4]
                if body == self.target_id and link in fingers:
                    continue
                if body == self.table_id and link == -1:
                    continue
                self.unexpected_contacts.add((link, body))


def block_estimate(scene: SimulationEnvironment, body: int) -> tuple[Position, Position]:
    """Use ground truth as a temporary source for the block center and dimensions."""
    position, _ = bullet.getBasePositionAndOrientation(body, physicsClientId=scene.client_id)
    size = scene.config["blocks"]["size"]
    return position, (size, size, size)


def report(result: GraspResult) -> None:
    """Print the outcome, lift and sensor measurements."""
    print("Grasp verified" if result.success else f"Grasp failed ({result.failure}): {result.reason}")
    if result.lift_height is not None:
        print(
            f"Lift {1000 * result.lift_height:.1f} mm, retained {result.held_seconds:.3f} s, "
            f"opening {result.gripper_width:.4f} m, finger forces {result.finger_forces} N"
        )
        if result.relative_drift is not None:
            print(f"Block drift relative to gripper {1000 * result.relative_drift:.2f} mm")


def run_benchmark() -> None:
    """Evaluate every color at three independent seeded layouts in DIRECT mode."""
    outcomes: Counter[str] = Counter()
    contact_attempts = 0
    contact_pairs = 0
    heights: list[float] = []
    for seed in (7, 42, 101):
        for color in BLOCK_COLORS:
            with ContactMonitoringScene(seed=seed) as scene:
                scene.step(180)
                body = scene.block_ids[color]
                scene.target_id = body
                position, dimensions = block_estimate(scene, body)
                result = scene.grasp.grasp_and_lift(body, position, dimensions)
                outcomes["success" if result.success else result.failure or "unknown"] += 1
                count = len(scene.unexpected_contacts)
                contact_attempts += bool(count)
                contact_pairs += count
                if result.success and result.lift_height is not None:
                    heights.append(result.lift_height)
                print(f"Seed {seed}, {color}, settled position {tuple(round(v, 4) for v in position)}")
                report(result)
                print(f"Unexpected robot contact pairs {count}: {sorted(scene.unexpected_contacts)}")
    attempts = outcomes.total()
    successes = outcomes["success"]
    print(f"Successes {successes}/{attempts} ({100 * successes / attempts:.1f}%)")
    if heights:
        print(f"Successful lift range {1000 * min(heights):.1f}–{1000 * max(heights):.1f} mm")
    for failure in ("retention_failure", "ik_failure", "motion_failure"):
        print(f"{failure}: {outcomes[failure]}")
    print(f"Unexpected contacts in {contact_attempts} attempts, {contact_pairs} distinct pairs summed by attempt")


def main() -> None:
    """Lift a selected block, then lower it to its original area and return home."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--direct", action="store_true", help="Run without a window")
    parser.add_argument("--block", choices=BLOCK_COLORS, default="red")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--lift-height", type=float, help="Requested lift above the starting height (meters)")
    parser.add_argument("--benchmark", action="store_true", help="Run the 12-attempt DIRECT benchmark")
    args = parser.parse_args()
    if args.benchmark:
        run_benchmark()
        return

    try:
        with SimulationEnvironment(gui=not args.direct, seed=args.seed) as scene:
            scene.step(180)
            body = scene.block_ids[args.block]
            position, dimensions = block_estimate(scene, body)
            plan = scene.grasp.plan(position, dimensions, lift_height=args.lift_height)
            print(f"Target {args.block} at {position} m")
            print(f"Grasp {plan.grasp} m, orientation {plan.orientation}, opening {plan.opening_width:.3f} m")
            print(f"Pre-grasp {plan.pre_grasp} m, lift goal {plan.lift} m")
            result = scene.grasp.grasp_and_lift(body, position, dimensions, lift_height=args.lift_height)
            report(result)
            if not result.success:
                parser.exit(1)
            scene.grasp.lower_and_release(plan)
            scene.robot.move_home()
            print("Released block and returned home")
    except (ValueError, TimeoutError, CartesianMotionError) as error:
        parser.exit(1, f"{error}\n")
    except KeyboardInterrupt:
        parser.exit(130)


if __name__ == "__main__":
    main()
