"""Load the Franka Panda and set its starting pose."""

import pybullet as bullet


def load_panda(
    client_id: int,
    base_position: tuple[float, float, float],
    joint_positions: list[float],
    finger_opening: float,
) -> int:
    """Mount the Panda on the table with both gripper fingers open."""
    robot_id = bullet.loadURDF(
        "franka_panda/panda.urdf",
        basePosition=base_position,
        useFixedBase=True,
        physicsClientId=client_id,
    )
    positions = {
        f"panda_joint{index}": angle
        for index, angle in enumerate(joint_positions, start=1)
    }
    positions["panda_finger_joint1"] = finger_opening
    positions["panda_finger_joint2"] = finger_opening

    for index in range(bullet.getNumJoints(robot_id, physicsClientId=client_id)):
        name = bullet.getJointInfo(robot_id, index, physicsClientId=client_id)[1].decode()
        if name in positions:
            angle = positions[name]
            bullet.resetJointState(robot_id, index, angle, physicsClientId=client_id)
            bullet.setJointMotorControl2(
                robot_id, index, bullet.POSITION_CONTROL,
                targetPosition=angle, physicsClientId=client_id,
            )
    return robot_id
