# Vision-Language-Action Robotics

This project aims to let a simulated Franka Panda execute natural-language tabletop manipulation commands. The PyBullet scene includes a fixed-base Panda, a ground plane, a solid tabletop workspace, and four dynamic colored blocks. Phase 2A adds physics-based joint and gripper control.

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

Phase 2A controls joint angles and gripper width. Arbitrary joint targets can contact the robot or scene. Inverse kinematics, collision avoidance, grasping, and pick-and-place are outside this phase.
