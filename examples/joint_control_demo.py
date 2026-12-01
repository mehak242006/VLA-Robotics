"""Demonstrate Panda joint and gripper control in the tabletop scene."""

import argparse

from simulation import SimulationEnvironment


def main() -> None:
    """Run small joint offsets around the default home pose."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--direct", action="store_true", help="Run without a window")
    args = parser.parse_args()
    try:
        with SimulationEnvironment(gui=not args.direct) as environment:
            robot = environment.robot
            for joint in robot.get_joint_info():
                if joint.movable:
                    unit = "rad" if joint in robot.arm_joints else "m"
                    print(
                        f"{joint.index:2} {joint.name:<24} type={joint.joint_type} "
                        f"limits=[{joint.lower_limit:g}, {joint.upper_limit:g}] {unit} "
                        f"force={joint.max_force:g} speed={joint.max_velocity:g} {unit}/s"
                    )
                else:
                    print(f"{joint.index:2} {joint.name:<24} fixed")

            print("Moving home")
            robot.move_home()
            base_joint = robot.arm_joints[0]
            robot.move_joint(base_joint.index, robot.home_positions[0] + 0.20)
            print("Moving multiple joints")
            pose = list(robot.home_positions)
            pose[0] -= 0.18
            pose[1] += 0.12
            pose[3] += 0.10
            pose[6] -= 0.20
            robot.move_joints(pose)

            robot.open_gripper()
            print(f"Open gripper width = {robot.get_gripper_width():.4f} m")
            robot.close_gripper()
            print(f"Closed gripper width = {robot.get_gripper_width():.4f} m")
            robot.move_home()
            print("Returned home")
    except TimeoutError as error:
        parser.exit(1, f"{error}\n")
    except KeyboardInterrupt:
        parser.exit(130)


if __name__ == "__main__":
    main()
