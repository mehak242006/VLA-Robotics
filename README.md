# Vision-Language-Action Robotics

This project aims to let a simulated Franka Panda execute natural-language tabletop manipulation commands. Phase 1 provides a PyBullet scene with a fixed-base Panda, an open gripper, a ground plane, a solid tabletop workspace, and four dynamic colored blocks.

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
