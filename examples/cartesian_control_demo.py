"""Move the simulated Panda to world-frame Cartesian goals."""

import argparse

from simulation import SimulationEnvironment
from simulation.cartesian import CartesianMotionError, CartesianResult


def report(result: CartesianResult) -> None:
    """Print the requested and measured position and any orientation error."""
    requested = tuple(round(value, 6) for value in result.requested_position)
    measured = tuple(round(value, 6) for value in result.pose.position)
    message = (
        f"Requested {requested} m, measured {measured} m, "
        f"position error {1000 * result.position_error:.3f} mm"
    )
    if result.orientation_error is not None:
        message += f", orientation error {result.orientation_error:.6f} rad"
    print(message)


def main() -> None:
    """Run a short sequence of goals above the default tabletop."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--direct", action="store_true", help="Run without a window")
    args = parser.parse_args()
    try:
        with SimulationEnvironment(gui=not args.direct) as environment:
            robot = environment.robot
            cartesian = environment.cartesian
            robot.move_home()
            home = cartesian.get_pose()
            print(f"Home {cartesian.link_name} position {home.position} m")
            print(f"Home orientation (XYZW) {home.orientation}")
            report(cartesian.move_to((0.03, -0.10, 1.02)))
            report(cartesian.move_to((0.10, 0.09, 0.99), home.orientation))
            report(cartesian.move_to((-0.08, 0.15, 1.06), home.orientation))
            print("Relative world displacement (0.04, -0.06, 0.03) m")
            report(cartesian.move_by((0.04, -0.06, 0.03), home.orientation))
            try:
                cartesian.move_to((0.43, 0.40, 1.37))
            except ValueError as error:
                print(f"Rejected unreachable target: {error}")
            else:
                parser.exit(1, "Expected the unreachable demo target to be rejected\n")
            robot.move_home()
            print("Returned home")
    except (ValueError, TimeoutError, CartesianMotionError) as error:
        parser.exit(1, f"{error}\n")
    except KeyboardInterrupt:
        parser.exit(130)


if __name__ == "__main__":
    main()
