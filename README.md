# Vision-Language-Action Robotics

This project aims to let a simulated Franka Panda execute natural-language tabletop manipulation commands. The PyBullet scene includes a fixed-base Panda, a ground plane, a solid tabletop workspace, and four dynamic colored blocks. Phase 3B adds physics-based tabletop pick-and-place on top of joint, Cartesian, and grasp control.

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

These measurements are from the Phase 2B Windows demo in GUI and DIRECT modes. The numerical solver can fail to converge to a reachable pose, especially near joint limits or singularities. The workspace box screens endpoints. Cartesian goals use joint-space interpolation, so the end-effector path can curve and arbitrary commands can cause contact.

## Physics-based grasping and lifting

```powershell
python -m examples.grasping_demo --block yellow --seed 101 --lift-height 0.14
python -m examples.grasping_demo --direct --block blue --seed 7
python -m examples.grasping_demo --benchmark
python -m pytest -q
```

`environment.grasp.plan(position, dimensions)` accepts an estimated world-frame block center and XYZ dimensions. It aims the `panda_grasptarget` frame down, aligns the finger closing axis with world Y, and adds 24 mm to the estimated width for approach clearance. The pre-grasp clears the block's estimated top. The grasp frame ends 5 mm above the block center, accounting for the fingertips extending about 7.25 mm past that frame. The planner checks the endpoints against the workspace box and checks that the planned fingertips clear the table.

`grasp_and_lift(body_id, position, dimensions)` opens the fingers, moves to pre-grasp, and descends through Cartesian goals spaced at most 25 mm apart. Both finger motors then close against the block and settle for 0.65 simulated seconds. The arm lifts with the same waypoint spacing. Grasp forces come from physical finger contact and friction. The demo lowers a verified grasp near the original surface, opens the fingers, and returns home.

The blocks weigh 50 g. Their lateral, spinning, and rolling friction coefficients are 0.65, 0.005, and 0.001. The Panda retains its URDF finger friction settings. The finger motor cap is 4 N per finger, below the 20 N URDF limit, with adequate margin for the block's roughly 0.49 N weight. Physics runs at 240 Hz with 100 solver iterations. Parameters are in `configs/simulation.toml`.

Verification requires at least 0.3 N normal force on each finger, aperture within 12 mm of the estimated width, a block center within 35 mm of the grasp frame, and at most 15 mm of relative drift after closure. These checks run after each lift waypoint and at every physics step during the 0.35 s hold. The block must reach and maintain at least 80% of the requested lift above its starting height. The result reports measurements and a reason when validation, IK, motion, contact, or retention fails.

The demo and benchmark use simulator ground truth for temporary localization. The planner depends only on estimates. Verification currently uses PyBullet contacts and block poses. A later perception phase can supply image-based estimates and supplement that verification.

### Measured grasp benchmark

The benchmark ran in DIRECT mode on Windows with Python 3.11.9. It attempted all four colors at seeds 7, 42, and 101. Each attempt used a fresh scene with up to ±15 mm seeded XY jitter and 180 settling steps. The requested lift was 130 mm, with a 104 mm minimum for success and a 0.35 s hold. The benchmark checked robot contacts at every physics step. It excluded fingertip contact with the selected block and base contact with the table.

| Metric | Result |
| --- | ---: |
| Attempts | 12 |
| Successful grasps | 12 (100%) |
| Measured lift range | 129.6–129.8 mm |
| Final block drift relative to gripper | 0.38–2.11 mm |
| Retention failures | 0 |
| IK or motion failures | 0 |
| Attempts with unexpected robot contact | 0 |

The grasp measurements apply to upright, axis-aligned blocks in the default tabletop layouts. The approach assumes clearance around the block.

## Tabletop pick-and-place

```powershell
python -m examples.pick_place_demo --block yellow --seed 42
python -m examples.pick_place_demo --direct --block red --seed 7 --destination 0.14 -0.10 --yaw 0.17
python -m examples.pick_place_demo --benchmark
python -m examples.pick_place_demo --benchmark --output outputs/phase3b.json
python -m pytest -q
```

The source position and destination describe the **block center** in world meters. Pass destination X and Y to derive the supported center height from the tabletop and block height. An explicit Z must match that height (0.625 m for the default scene). The demo selects a clear, reachable destination when coordinates are omitted. Optional yaw is an absolute world-Z rotation in radians for an upright block. The source grasp still assumes an upright, approximately axis-aligned block.

`environment.pick_place.planner` computes the nominal placement pose, release pose above the surface, transport height, and retreat pose for the `panda_grasptarget` frame. It checks whether the rotated block footprint fits on the table and clears other block estimates. The simulator adapter supplies ground-truth block bounds and poses for validation and evaluation. The demo and benchmark also use simulator ground truth for temporary source localization. The planner can accept estimates from a future perception module.

`environment.pick_place.pick_and_place(body_id, source_position, dimensions, destination, yaw=None)` checks endpoint IK before grasping. It lifts to the planned transport height, moves through waypoints, descends, opens the physical fingers, lets the block settle, and retreats. During transport and descent, it reuses the bilateral force, aperture, and relative-drift checks after each waypoint. A symmetric aperture target 4 mm below the measured grasp width limits asymmetric finger travel while keeping the 4 N cap per finger.

Success requires table support, no robot contact, linear speed of at most 8 mm/s, and angular speed of at most 0.15 rad/s throughout the 0.15 s verification window after retreat. The final center must be within 20 mm horizontally and 6 mm vertically of the request. When yaw is requested, the full orientation error must be at most 0.15 rad. The result includes position errors, contact and retention measurements, simulated time, wall-clock time, and the stage and reason for failures.

### Phase 3B benchmark

The final DIRECT benchmark attempted every color in four fresh layouts (seeds 7, 42, 101, and 137). It used four fixed destination centers in XY, horizontal transport distances of 171–399 mm, 180 initial settling steps per scene, and the default verification tolerances. No yaw was requested for the benchmark. The contact monitor checked robot contacts every physics step and excluded fingertip contact with the selected block and base contact with the table. Timings cover the pick-and-place call, including validation and settling.

| Metric | Result |
| --- | ---: |
| Successful placements | 16/16 (100%) |
| Mean / median / max Euclidean error | 1.65 / 1.86 / 2.02 mm |
| Mean / median / max horizontal error | 1.65 / 1.86 / 2.02 mm |
| Grasp, retention, release, or placement-tolerance failures | 0 each |
| IK or motion failures | 0 |
| Attempts with unexpected robot contact | 0 |
| Mean execution duration | 9.72 s simulated / 1.37 s wall clock |

The initial run before adding the transport preload placed 10 of 16 blocks. Six exceeded the 15 mm retention drift limit during descent. The final run repeated all 16 combinations with the same drift limit and finger force cap. See [the recorded final trials](benchmarks/phase3b.json) for each requested and measured position, contact count, and timing.

The planner screens destinations and sets a transport clearance for the tabletop scene. It does not provide general collision avoidance, stacking, or retries after failure. Retention is sampled at waypoints, and arbitrary paths or yaw changes can still slip or collide.
