# Vision-Language-Action Robotics

This project aims to let a simulated Franka Panda execute natural-language tabletop manipulation commands. The PyBullet scene includes a fixed-base Panda, a ground plane, a solid tabletop workspace, and four dynamic colored blocks. It supports physics-based joint and gripper control, and Phase 2B adds forward and inverse kinematics and Cartesian end-effector goals.

## Install on Windows

Use 64-bit Python 3.11 and open PowerShell in the project directory. PyBullet 3.2.7 builds from source on Windows. Install Visual Studio 2022 Build Tools with the **Desktop development with C++** workload and a Windows SDK before running pip.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python --version
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If the `py` launcher is unavailable, run `-m venv .venv` with the full path to your Python 3.11 executable. If PowerShell blocks activation, use `.\.venv\Scripts\python.exe` in place of `python` in the install and run commands. In VS Code, select that same interpreter with **Python: Select Interpreter**.

## Run

```powershell
python main.py
python main.py --direct --steps 240 --seed 42
python -m pytest -q
```

The GUI runs until you close the window, press Ctrl+C in PowerShell, or reach an optional `--steps` limit. DIRECT mode runs 240 steps by default and exits automatically. Both modes advance the same fixed-step physics.

Edit `configs/simulation.toml` or pass `--config path\to\simulation.toml` to change the scene. Distances are in meters. Block positions are world-frame XY coordinates. The simulator adds seeded XY jitter and spawns each block slightly above the surface so it falls onto the table. Set `position_jitter = 0.0` for exact XY placement.

For scripted use, create a `SimulationEnvironment` in a `with` block, call `step()` to advance physics, and call `reset()` to rebuild the original scene. `reset(seed=...)` sets the seed for that reset and subsequent resets. The context manager disconnects the client on exit.

## Panda joint and gripper control

```powershell
python -m examples.joint_control_demo
python -m examples.joint_control_demo --direct
python -m pytest -q
```

The demo prints joint metadata, moves through small joint offsets, opens and closes the gripper, and returns the arm home. In scripts, use `environment.robot` to read arm positions and velocities, move one arm joint by its PyBullet index, move all seven in URDF order, or move home. After a scene reset, obtain the new controller from `environment.robot`.

Arm angles use radians. Gripper width is the combined displacement of both fingers in meters, with a 0–0.08 m range for the bundled Panda. The `[robot]` section of `configs/simulation.toml` sets the initial pose, home pose, open width, motor forces, speeds, position tolerances, and movement timeout. Gripper tolerance applies per finger. Commands advance physics until the joints reach their targets within tolerance. A timeout uses simulated seconds, raises `TimeoutError`, and commands the affected joints to hold their measured positions.

## Cartesian end-effector control

```powershell
python -m examples.cartesian_control_demo
python -m examples.cartesian_control_demo --direct
python -m pytest -q
```

Use `environment.cartesian` for Cartesian commands. `get_pose()` reads forward kinematics from the URDF link frame in PyBullet. The default frame is `panda_grasptarget`, a fixed frame 0.105 m along the local +Z axis from `panda_hand`. `panda_hand` is the hand frame and `panda_link8` is the upstream wrist flange. Positions and relative offsets use world axes in meters. Orientations are unit quaternions in XYZW order and express the link’s rotation in the world frame.

`solve_ik(position, orientation=None)` returns seven arm angles in URDF order. The numerical solver starts from the current joint configuration, which also serves as its rest pose unless `ik_rest_positions` is set under `[cartesian]`. PyBullet solves in a temporary DIRECT client, where the controller applies the URDF limits and validates the candidate with forward kinematics. Solving leaves the active simulation state intact.

`move_to(position, orientation=None)` and `move_by(displacement, orientation=None)` use the existing smooth joint motors and verify the measured end pose. When orientation is omitted, the solver is free to choose it. `position_error()` reports Euclidean error in meters and `target_reached()` checks the configured tolerances. A move returns the measured pose and errors. On a timeout or a measured miss, the controller commands the affected joints to hold their measured positions and reports the pose error.

The `[cartesian]` settings define the link, world-space bounding box, solver iteration limit, residual threshold and acceptance tolerances. By default the controller accepts at most 8 mm of position error and 0.025 rad of orientation error. If you move the table or robot base in a custom scene, update the world-space bounds to match.

| Default-scene demo goal | Position error | Orientation error |
| --- | ---: | ---: |
| (0.03, −0.10, 1.02) m | 3.369 mm | Unconstrained |
| (0.10, 0.09, 0.99) m | 5.180 mm | 0.004274 rad |
| (−0.08, 0.15, 1.06) m | 2.084 mm | 0.000240 rad |
| Relative (+0.04, −0.06, +0.03) m | 3.332 mm | 0.000358 rad |

These measurements are from the default Windows demo in GUI and DIRECT modes. The numerical solver can fail to converge to a reachable pose, especially near joint limits or singularities. The workspace box screens endpoints. Cartesian goals use joint-space interpolation, so the end-effector path can curve and arbitrary commands can cause contact. This phase covers pose control. Collision avoidance, grasping and pick-and-place remain future work.
