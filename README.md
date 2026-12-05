# Vision-Language-Action Robotics

This project aims to let a simulated Franka Panda execute natural-language tabletop manipulation commands. The PyBullet scene includes a fixed-base Panda, a ground plane, a solid tabletop workspace, and four dynamic colored blocks. Phase 4C estimates 3D block centers from calibrated RGB-D observations and the existing RGB detections.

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

## RGB-D observation

```powershell
python -m examples.camera_demo --direct --seed 42 --verify
python -m examples.camera_demo --seed 101 --width 320 --height 240 --output-dir outputs/camera-gui --verify
python -m pytest -q
```

`perception.RGBDCamera(scene)` observes the existing PyBullet client. One `capture()` call supplies RGB, raw depth, metric depth, calibration, frame ID, dimensions, and simulation time from one render. The camera can be used across scene resets. Frame IDs increase for the life of the camera, while the simulation timestamp restarts at reset. Closing the camera leaves the simulation client open.

The `[rgbd_camera]` section of `configs/simulation.toml` configures the fixed external camera. Its defaults are 640 × 480, a 55° vertical field of view, and 0.10–2.50 m clipping planes. The eye, look-at target, and up vector are world-frame values. The separate `[camera]` section controls the interactive GUI view. TinyRenderer runs on the CPU in both GUI and DIRECT modes. [PyBullet rendering guide](https://github.com/bulletphysics/bullet3/blob/master/docs/pybullet_quickstart_guide/PyBulletQuickstartGuide.md.html)

Images use top-left origin and `(u, v) = (column, row)`. RGB is an `H × W × 3` uint8 array. When passing it to an OpenCV operation that expects BGR, convert with `cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)`. Raw and metric depth are `H × W` float32 arrays.

The calibration uses CV camera axes **+X right, +Y down, +Z forward**. PyBullet stores its OpenGL view matrix in column-major order. Converting it to world-to-CV-camera coordinates flips the OpenGL Y and Z axes. Extrinsics expose that transform, its inverse, and the world-to-camera rotation and translation. Intrinsics expose `fx`, `fy`, `cx`, `cy`, dimensions, and the 3 × 3 matrix. TinyRenderer samples integer viewport coordinates and flips the rows before returning them, giving principal point `(width / 2, height / 2 − 1)` for this renderer. [TinyRenderer viewport and sampling](https://github.com/bulletphysics/bullet3/blob/master/examples/TinyRenderer/our_gl.cpp) [TinyRenderer row flip](https://github.com/bulletphysics/bullet3/blob/master/examples/SharedMemory/plugins/tinyRendererPlugin/TinyRendererVisualShapeConverter.cpp)

For normalized depth buffer value `d`, near plane `n`, and far plane `f`, metric depth is `n * f / (f - (f - n) * d)`. It measures camera-space **Z in meters**. Zero maps to the near plane. Far-plane or background values of one, non-finite values, and out-of-range samples become NaN. `project_world()`, `back_project()`, and `camera_to_world()` support point geometry using the same calibration. [PyBullet depth conversion reference](https://github.com/bulletphysics/bullet3/blob/master/examples/pybullet/examples/getCameraImageTest.py)

The demo writes `rgb.png`, `depth_m.npy`, `depth_preview.png`, and `calibration.json` to the ignored `outputs/camera/` directory by default. The preview uses a per-frame grayscale stretch with nearer valid pixels brighter and invalid pixels black. Use the NPY file for numerical depth. It preserves float32 values and NaNs.

### Calibration verification

`--verify` compares the pinhole projection to an independent calculation from the configured camera pose and FOV. It checks three tabletop points and the tops of four blocks. PyBullet collision rays supply the visible surface reference at the sampled pixels. The color check compares the RGB value to the known material at each block reference pixel. Production frames contain no segmentation masks or simulator object coordinates.

| Maximum error, seed 42 at 640 × 480 in DIRECT mode | Measured |
| --- | ---: |
| Projection | 0.00000865 px |
| World → pixel → world round trip | 0.000102 mm |
| Transform inverse residual | 2.22 × 10⁻¹⁶ |
| Optical depth on the tabletop | 0.00133 mm |
| Optical depth on block surfaces | 0.00094 mm |
| Reconstructed world surface position | 0.00151 mm |
| Normalized RGB channel difference at paired block pixels | 0.00517 |

These checks measure agreement within the ideal simulator at seven visible surface samples. The camera has a fixed pose and omits sensor noise and lens distortion. Verification requires visible reference surfaces.

Phase 4A verification on Windows with Python 3.11.9 passed all 66 DIRECT-mode tests, including all 47 prior tests. The camera demo exported valid files at 640 × 480 in DIRECT and 320 × 240 in GUI mode. A separate DIRECT pick-and-place run also completed with 1.92 mm horizontal placement error.

## RGB block detection

```powershell
python -m pip install -r requirements.txt
python -m examples.detection_demo --direct --seed 42 --masks
python -m examples.detection_demo --seed 101 --width 320 --height 240 --output-dir outputs/detection-gui
python -m examples.detection_demo --benchmark
python -m pytest -q
```

`HSVBlockDetector.detect(rgb, frame_id=...)` accepts an `H × W × 3` uint8 RGB image. It converts RGB to OpenCV HSV, thresholds red, blue, green, and yellow, removes small noise with morphological opening and closing, and filters connected components by area, bounding-box fill, and aspect ratio. The red mask combines two ranges at either end of the 0–179 hue scale. Each separated component can produce a detection, including multiple objects of one color. This is a classical threshold-based detector with no training or learned weights. [OpenCV color conversion](https://docs.opencv.org/4.x/d8/d01/group__imgproc__color__conversions.html)

[Detector settings](configs/detection.toml) store the inclusive HSV bands, a minimum area of 35 pixels scaled from 640 × 480, a maximum area of 8% of the frame, a minimum fill of 0.40, and a minimum short-to-long side ratio of 0.30. Defaults use one opening and one closing iteration with a 3 × 3 kernel.

Each detection provides the `block` class, color, half-open `(x_min, y_min, x_max, y_max)` pixel box, a floating-point visible-pixel centroid `(u, v)`, visible area in pixels, a Boolean mask cropped to the box, and the optional frame ID. The class comes from the tabletop assumption. Coordinates use a top-left origin with X right and Y down.

The demo writes `rgb.png`, `annotated.png`, and `detections.json` under the ignored `outputs/detection/` directory by default. With `--masks`, it also saves a binary PNG per color containing accepted components. JSON stores each cropped mask as half-open foreground runs over the row-major flattened crop. Annotations leave the original image intact.

### Phase 4B benchmark

Threshold development used seeds 1, 7, and 42. The held-out DIRECT evaluation used 24 fresh scenes, seeds 100–123, at 320 × 240, 480 × 360, and 640 × 480, with brightness gains of 0.50, 0.70, 1.00, and 1.20. The detector reads RGB alone. The evaluator separately renders simulator segmentation at the same pose and time, and constructs reference boxes and centroids from visible mask pixels. Any visible pixel makes a block eligible. Zero-pixel blocks are reported separately as fully occluded when their center projects in view, or out of view otherwise.

Matching pairs detections and references of the same color in descending bounding-box IoU, using each detection and reference at most once and requiring IoU ≥ 0.50. Unmatched detections count as false positives and unmatched visible references as false negatives. IoU and centroid error are averaged across matched pairs. Timing measures only `detect()`.

| Color | TP | FP | FN | Precision / recall / F1 | Mean box IoU | Mean centroid error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Red | 24 | 0 | 0 | 1.00 / 1.00 / 1.00 | 0.9979 | 0.0024 px |
| Blue | 24 | 0 | 0 | 1.00 / 1.00 / 1.00 | 0.9747 | 0.0217 px |
| Green | 24 | 0 | 0 | 1.00 / 1.00 / 1.00 | 0.9938 | 0.0082 px |
| Yellow | 24 | 0 | 0 | 1.00 / 1.00 / 1.00 | 0.9748 | 0.0242 px |
| **Overall** | **96** | **0** | **0** | **1.00 / 1.00 / 1.00** | **0.9853** | **0.0142 px** |

Mean detection time was **7.15 ms**. No attempted scenes had false positives, misses, fully occluded references, or out-of-view references. [Per-scene benchmark records](benchmarks/phase4b.json)

All 84 tests passed on Windows with Python 3.11.9, including the 66 tests from previous phases. The DIRECT and GUI demos each exported four detections. A separate DIRECT pick-and-place run completed with 1.92 mm horizontal error.

The detection evaluation covers the current simulated tabletop and fixed camera viewpoint. Shadows and low saturation can suppress detections. Heavy occlusion leaves too few pixels, touching same-color objects can merge, and similarly colored background regions can pass the filters.

## RGB-D block localization

```powershell
python -m examples.localization_demo --direct --seed 42 --point-clouds
python -m examples.localization_demo --seed 101 --width 320 --height 240 --output-dir outputs/localization-gui
python -m examples.localization_demo --benchmark
python -m pytest -q
```

`RGBDLocalizer.localize(frame, detections)` consumes a synchronized RGB-D frame and detector masks. It checks associated frame IDs, offsets each cropped Boolean mask into its full-image half-open box, and extracts the optical-axis depth at the selected pixels. It rejects non-finite and clipped samples and uses an eroded mask to estimate robust depth and height statistics. A median/MAD gate removes depth outliers. Valid depth fraction counts in-range samples before erosion and robust filtering.

For pixel `(u, v)` and metric optical depth `Z`, the CV camera point is `((u − cx) Z / fx, (v − cy) Z / fy, Z)`. NumPy back-projects all retained pixels in one batch, then applies the calibrated camera-to-world transform. CV camera axes point right, down, and forward. World XYZ and point-cloud coordinates use meters, with +Z up. [Pinhole back-projection reference](https://www.open3d.org/html/python_api/open3d.geometry.PointCloud.html)

The model assumes an upright, axis-aligned cube on a calibrated horizontal tabletop. It finds a supported upper surface from interior world-Z samples, then estimates its X and Y spans from trimmed top samples. The physical center uses the midpoint of those spans and halfway between the observed top and tabletop. Visible-surface centroids and observed point spans are reported separately from estimated dimensions and the supported 3D box. A footprint too narrow relative to the inferred height or clipped by the image is rejected. Yaw is left unset for this cube model.

[Localization settings](configs/localization.toml) set the static tabletop height to **0.60 m**, a minimum of 12 valid depth samples, a minimum valid-depth fraction of 45%, a 1 px mask erosion radius, and a 4 mm top-plane band. They also control robust gates, proportions, and cloud stride. No object-size prior is enabled by default. An optional isotropic `size_prior_m` supplies dimensions after an observed height consistency check, and those estimates are labeled accordingly. The horizontal uncertainty field is a heuristic based on pixel scale and the discrepancy between observed spans and inferred height.

The demo writes untouched `rgb.png`, 2D `detections.png`, reprojected 3D boxes and centers in `annotated.png`, and estimates and failures in `localizations.json`. `--point-clouds` adds per-detection ASCII PLY exports in world meters. The default directory `outputs/localization/` is ignored by Git. `scene_point_cloud(frame, stride=...)` is available for sampling scene-wide depth.

### Phase 4C benchmark

Development used seeds 7, 17, and 42. The clean DIRECT benchmark used **36 held-out scenes**, seeds 200–235, with ±45 mm XY layout jitter, three camera viewpoints, and resolutions of 320 × 240, 480 × 360, and 640 × 480. The evaluator alone uses simulator masks, block centers, and dimensions for scoring. It reuses same-color, one-to-one greedy matching at 2D box IoU ≥ 0.50. Zero-pixel references are reported separately. Error statistics use successful matches, and threshold coverage uses all visible references as the denominator.

| Clean metric | Measured |
| --- | ---: |
| Localized / visible references | 144 / 144 |
| Misses / localization failures / excluded references | 0 / 0 / 0 |
| Center error, mean / median / RMSE / max | 0.819 / 0.634 / 0.994 / 2.932 mm |
| Mean horizontal / absolute vertical error | 0.819 / 0.0055 mm |
| Dimension mean absolute error, X / Y / Z | 2.288 / 1.438 / 0.010 mm |
| Coverage within 5 / 10 / 20 mm | 100% / 100% / 100% |
| Mean localization time per frame | 4.36 ms |

Each color localized 36 of 36 references. Mean center errors were red 0.919 mm, blue 0.799 mm, green 0.730 mm, and yellow 0.828 mm. Timing covers localization only.

| Separate stress cohort | Localized / visible | Missed / rejected | Mean / max center error |
| --- | ---: | ---: | ---: |
| 1.5 mm Gaussian depth noise and 25% dropout, 9 scenes | 36 / 36 | 0 / 0 | 1.081 / 4.015 mm |
| 70% depth dropout, 9 scenes | 0 / 36 | 0 / 36 | — |
| Fixed image-space occlusion strip, 12 scenes | 32 / 48 | 6 / 10 | 1.627 / 6.999 mm |

The heavy-dropout cohort produced only insufficient-depth failures. In the occlusion cohort, 21 references were partly obscured. Five localized, six were missed by detection matching, and ten were rejected for incomplete top footprints. All scene records, per-color summaries, and failed or unmatched objects are in [the benchmark JSON](benchmarks/phase4c.json).

These results measure the current ideal simulator with an accurate tabletop calibration. Visible spans can underestimate width and length at low resolution or under occlusion, and a wrong support height biases the center and height. Arbitrary rotated or tilted shapes remain outside the supported model. Manipulation still uses its existing simulation inputs.

All 97 tests passed on Windows with Python 3.11.9, including all 84 previous tests. The GUI and DIRECT demonstrations each exported four localized blocks, and a separate DIRECT pick-and-place run completed with 1.92 mm horizontal error.

## Pretrained open-vocabulary detection

Phase 4D adds YOLOv8s-Worldv2 with pretrained CLIP ViT-B/32 text embeddings. The small YOLO-World checkpoint pairs a convolutional detector with a text-conditioned detection head. It was selected for prompt-based detection and CPU inference using one PyTorch stack. Prompt embeddings are computed at initialization and reused across frames without gradients. The benchmark uses the official 25.9 MB detector checkpoint and 354.0 MB CLIP checkpoint. Ultralytics provides AGPL-3.0 and Enterprise licensing options. The OpenAI CLIP repository uses the MIT license. Load only trusted local checkpoints. [YOLO-World model documentation](https://docs.ultralytics.com/models/yolo-world/) [Ultralytics licensing](https://www.ultralytics.com/license) [OpenAI CLIP](https://github.com/openai/CLIP)

Use a separate Python 3.11 environment to keep the Phase 4C headless OpenCV install. The neural environment uses Ultralytics 8.3.232 and OpenCV 4.13.0.92, with the matching Torch 2.8.0 and TorchVision 0.23.0 wheels. The Windows CPU Torch wheel downloaded for this run was approximately 619 MB. Allow several GB of disk for the environment, cached wheels, and checkpoints. Verification used an Intel Core Ultra 7 256V, 8 logical processors, 15.7 GiB total RAM, and four PyTorch CPU threads. CUDA was unavailable on this setup. [PyTorch wheel matrix](https://pytorch.org/get-started/previous-versions/)

```powershell
py -3.11 -m venv .venv-neural
.\.venv-neural\Scripts\Activate.ps1
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install setuptools==80.9.0 wheel
python -m pip install --no-build-isolation -r requirements-neural.txt
New-Item -ItemType Directory -Force weights/clip | Out-Null
curl.exe -fLsS https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8s-worldv2.pt -o weights/yolov8s-worldv2.pt
curl.exe -fLsS https://openaipublic.azureedge.net/clip/models/40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af/ViT-B-32.pt -o weights/clip/ViT-B-32.pt
```

On a compatible NVIDIA system, replace the CPU wheel installation with the matching CUDA wheel command in a fresh neural environment. CUDA selection is explicit and returns an error if unavailable. The CPU path below was verified.

```powershell
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -m examples.neural_detection_demo --direct --device cuda --novel
```

```powershell
$env:OMP_NUM_THREADS = "4"
python -m examples.neural_detection_demo --direct --device cpu --novel --mode hybrid
python -m examples.neural_detection_demo --device cpu --novel --mode neural --output-dir outputs/neural-gui
python -m examples.neural_detection_demo --direct --mode classical
python -m examples.neural_detection_demo --benchmark --device cpu
$env:VLA_REAL_NEURAL_TEST = "1"
python -m pytest -q tests/test_neural_detector.py -k real_pretrained
Remove-Item Env:VLA_REAL_NEURAL_TEST
```

`--vocabulary` accepts quoted text prompts, `--model` selects a trusted local YOLO-World checkpoint, and `--confidence` overrides the demo cutoff. [Neural configuration](configs/neural_detection.toml) specifies the default vocabulary, threshold, input size, NMS IoU and hybrid foreground and color thresholds. Demo outputs include RGB, annotations and structured predictions under the ignored `outputs/neural-detection/` directory.

- **Classical** runs the original HSV detector and supports 3D fitting through its existing masks. Its `block` label represents a tabletop heuristic. Semantic category accuracy is unavailable for this mode.
- **Neural** returns the actual model's boxes, text prompts, semantic labels and pretrained confidence. Color and visible area are unavailable in this mode.
- **Hybrid** refines only predicted boxes. It back-projects valid depth, removes the calibrated tabletop and selects a centrally supported elevated connected component. Its masks and color fractions are heuristics, separate from neural confidence. Explicit cube predictions are eligible for the existing geometric fit. Other labels can return a median visible-surface position and `unsupported_geometry` status, with physical center and dimensions unset.

The default test suite uses offline mocks and synthetic inputs where appropriate. The opt-in test runs the actual pretrained CPU detector with local weights, and can run without network access after setup. No project-specific training or fine-tuning was performed. A novel object in this benchmark is new to this project's tabletop fixture, and its pretraining exposure is unknown.

### Phase 4D benchmark

Development used seeds 7, 17, and 42. Lower confidence, alternate prompts, tighter crops, and 960-pixel input were tried on those development frames. Default cube predictions remained absent, so the final run used 640-pixel input, a 0.12 confidence cutoff, and class-agnostic NMS at 0.45 IoU. The 36 held-out DIRECT scenes used seeds 400–435 at three RGB resolutions. The six cohorts covered default blocks, wider XY layout jitter, brightness changes, a fixed occlusion strip, novel primitives, and novel colors and sizes. Each mode used the same captured RGB. The evaluator alone used a separate segmentation render and simulator metadata. Boxes were matched greedily by highest IoU at a minimum of 0.50, one prediction per reference regardless of label. Semantic and color accuracy were then calculated over matched boxes.

| Result across 144 visible objects | Classical | Neural | Hybrid |
| --- | ---: | ---: | ---: |
| TP / FP / FN | 127 / 5 / 17 | 22 / 0 / 122 | 22 / 0 / 122 |
| Precision / recall / F1 | 0.962 / 0.882 / 0.920 | 1.000 / 0.153 / 0.265 | 1.000 / 0.153 / 0.265 |
| Mean matched box IoU | 0.9885 | 0.8633 | 0.9818 |
| Semantic accuracy on matches | — | 54.5% | 54.5% |
| Color accuracy on matches | 100% | — | 100% |
| Mean inference / end-to-end perception time | 8.55 / 11.42 ms | 182.49 / 182.49 ms | 182.49 / 182.83 ms |

The model initialized in 10.07 seconds. Perception timings begin with a captured frame and exclude rendering. Classical center fitting localized 90 of 108 visible cubes with a mean error of 0.636 mm and a maximum error of 2.029 mm. Hybrid had no matched cube boxes, so it produced no cube-center error measurement. Its 22 matched novel regions had conservative visible-surface estimates and no supported physical-center or dimension fit. The independent fit path for an explicit cube prediction is exercised by offline geometry tests.

The neural model correctly recognized 12 of 12 spheres. It matched boxes for 10 of 12 cylinders and labeled all ten as spheres. It missed all 108 cubes and 12 cuboids. Each novel cohort had 11 matched neural boxes out of 24 visible objects. Cups and bottles were vocabulary entries, without reference examples in these fixtures. The classical detector matched 24/24 default, layout, and brightness objects per cohort, 19/24 in the partial cohort, 24/24 novel primitives, and 12/24 novel-color/size objects. Those classical boxes supply color labels, without novel semantic classes. [All Phase 4D benchmark trials](benchmarks/phase4d.json)

These results show sphere recognition and substantial domain mismatch on the synthetic tabletop. The classical baseline remains the reliable choice for the default cubes. Depth refinement can improve an existing box but cannot recover an object the pretrained model missed. Mixed-geometry classical demos report color regions without fitting cube geometry. Camera-driven manipulation remains outside Phase 4D.

The default environment passed 109 tests with one opt-in test skipped, including all 97 prior tests. The opt-in pretrained CPU test passed separately in the neural environment, which reported no broken dependencies. Both GUI neural and DIRECT hybrid demos returned two native boxes on the mixed fixture. A separate DIRECT pick-and-place run in the neural environment completed with 1.92 mm horizontal error. The pinned CLIP package emits a `pkg_resources` deprecation warning during initialization.

## Natural-language command interpretation

Phase 5A interprets one English command at a time. The language package can run by itself. It has no dependency on the simulator, perception, or robot control. FLAN-T5 is an instruction-tuned encoder-decoder Transformer. Small was tried first and scored 2/15 on the development comparison. Base scored 6/15 with the same extraction pipeline and was selected for held-out evaluation. The Small and Base SafeTensors files are 308 MB and 990 MB respectively. They use the Apache 2.0 license. [FLAN-T5 Small](https://huggingface.co/google/flan-t5-small) [FLAN-T5 Base](https://huggingface.co/google/flan-t5-base)

Install the optional Transformers 4.57.3 and SentencePiece dependencies in the existing neural environment. Verification used Windows, Python 3.11.9, and PyTorch 2.8.0 CPU on an Intel Core Ultra 7 256V with 15.7 GiB RAM. The selected tokenizer files and model are cached under the ignored `weights/` directory. Set the local path or device in [language configuration](configs/language.toml). The CPU build reported CUDA unavailable. CUDA selection requires a matching CUDA-enabled PyTorch build.

```powershell
.\.venv-neural\Scripts\Activate.ps1
python -m pip install -r requirements-language.txt
$env:HF_HOME = Join-Path (Get-Location) "weights/huggingface"
python -c "from huggingface_hub import snapshot_download; snapshot_download('google/flan-t5-base', revision='7bcac572ce56db69c1ea7c8af255c5d7c9672fc2', local_dir='weights/flan-t5-base', allow_patterns=['config.json','generation_config.json','model.safetensors','spiece.model','tokenizer.json','tokenizer_config.json','special_tokens_map.json'])"
$env:HF_HUB_OFFLINE = "1"
$env:OMP_NUM_THREADS = "4"
python -m examples.language_demo --command "Grasp the red cube" --mode transformer --device cpu
python -m examples.language_demo --command "Pick up the red cube" --mode baseline
python -m examples.language_demo --interactive --mode transformer --output outputs/language.json
python -m examples.language_demo --benchmark --device cpu
```

Once downloaded, the backend loads only local SafeTensors and tokenizer files. A single model instance answers short extraction questions with greedy decoding under `inference_mode`. It records each answer and the elapsed time. The validator normalizes generated slot formatting and supported synonyms, checks required fields and generated source evidence, and retains raw answers when validation rejects a prediction. It does not obtain fields from the baseline. Baseline mode runs a separately labeled deterministic grammar. Neither mode executes actions.

The schema records the original instruction, canonical action, typed target and references (descriptor, color, category, size and positional qualifiers), relation, direction, distance and original units, explicit destination, constraints, ambiguity indicators, validation errors and scene-resolution flag. Supported canonical actions are pick, grasp, lift, move, place and release. Relations include left of, right of, behind, in front of, next to, near, between, above and on top of. Object descriptions can include previously unseen nouns. Linguistic issues such as an unresolved pronoun can produce `ambiguous`. A valid referring phrase can instead receive `success` with `requires_scene_resolution` set. Other statuses are `incomplete`, `unsupported`, `invalid_model_output` and `inference_failure`. Multiple detected actions are deferred to Phase 5B.

The independently annotated dataset has [40 development commands](benchmarks/language/development.txt) and [120 held-out commands](benchmarks/language/held_out.txt), with no exact duplicates across splits. Each held-out success requires the correct status and exact canonical slots, including absent fields. Negative examples are scored on status. Field metrics use annotated values, with color also scored when absent from an annotated target. The held-out file spans spatial language, numerical movements, qualifiers, novel categories and combinations, explicit destinations, constraints, incomplete instructions, ambiguity and unsupported or multi-step commands. These are authored project fixtures.

```powershell
python -m pytest -q
$env:VLA_REAL_LANGUAGE_TEST = "1"
python -m pytest -q tests/test_language.py -k real_flan
Remove-Item Env:VLA_REAL_LANGUAGE_TEST
```

### Phase 5A benchmark

| Metric | FLAN-T5 Base | Baseline |
| --- | ---: | ---: |
| Exact interpretation | 30/120 (25.0%) | 119/120 (99.2%) |
| Exact supported commands | 21/96 (21.9%) | 95/96 (99.0%) |
| Valid structured output | 88/120 | 120/120 |
| Ambiguity detected | 0/8 | 8/8 |
| Unsupported detected / false positives | 8/8 / 10 | 8/8 / 0 |
| Novel category exact | 4/16 | 16/16 |
| Novel combination exact | 0/8 | 8/8 |
| Mean / median latency | 936.46 / 690.86 ms | 0.143 / 0.052 ms |
| Failed trials with a recorded error category | 90/90 | 1/1 |

CPU model initialization, including the first framework import, took 24.52 seconds. The benchmark did not meet the 85% Transformer target. The baseline benefited from the benchmark's restricted one-step grammar and missed the unmatched direction spelling “upwards.” That score measures the authored fixture, with broader English coverage still unverified.

The default suite passed 129 tests, including all 109 prior offline tests, with two opt-in model tests skipped. The separately executed pretrained language test passed with the Hub offline and reached a process peak working set of 1,211 MiB. A separate DIRECT manipulation regression completed with 1.92 mm horizontal placement error.

| Scored field | FLAN-T5 Base | Baseline |
| --- | ---: | ---: |
| Action | 89/96 | 96/96 |
| Full target | 37/96 | 95/96 |
| Target color | 55/96 | 96/96 |
| Target semantic category | 73/96 | 95/96 |
| Spatial relationship | 14/24 | 24/24 |
| Reference objects | 1/24 | 24/24 |
| Direction | 15/18 | 17/18 |
| Distance and unit | 4/16 | 15/16 |
| Explicit destination | 1/7 | 7/7 |
| Constraints | 0/3 | 3/3 |

Base produced an exact grasp for “Grasp the red cube” and extracted both references for “Place the sphere between the red and green blocks” in development. It interpreted “Move the blue block to the right of the green cube” as a directional move and dropped the reference. The held-out benchmark found 59 target mismatches, 23 reference mismatches, and 32 invalid model outputs. Error categories overlap. The benchmark records all original inputs, model answers, validated outputs, and field failures. [Full Phase 5A benchmark](benchmarks/phase5a.json)

A later fine-tuning iteration should train on independently annotated commands with varied wording, explicit missing-value labels, reference binding, ambiguous alternatives, and numeric units. Use canonical structured targets and keep validation separate. Partition by paraphrase family and object/relation combinations. Keep this benchmark frozen and add a separate blind set before evaluating a tuned model.

## Complex command decomposition

Phase 5B turns English instructions into symbolic task graphs. Each task has a stable identifier, ordered step IDs, Phase 5A commands, target groups, reference bindings, dependencies, local and global constraints, validation diagnostics, and backend provenance. The decomposition CLI defaults to the deterministic backend. The separate Transformer backend reuses the Phase 5A FLAN-T5 Base checkpoint and optional environment.

```powershell
python -m examples.decomposition_demo --command "Move the blue block beside the green cube, then lift the red block"
python -m examples.decomposition_demo --command "Pick up the yellow cube, then place it beside the red cube" --mode baseline
python -m examples.decomposition_demo --command "Move the blue block beside the green cube, then lift the red block" --mode transformer --device cpu
python -m examples.decomposition_demo --interactive --mode baseline --output outputs/task-demo.json
$env:HF_HUB_OFFLINE = "1"
$env:OMP_NUM_THREADS = "4"
python -m examples.decomposition_demo --benchmark --device cpu
python -m pytest -q
$env:VLA_REAL_DECOMPOSITION_TEST = "1"
python -m pytest -q tests/test_decomposition.py -k real_pretrained
Remove-Item Env:VLA_REAL_DECOMPOSITION_TEST
```

Run Transformer commands from the Phase 5A neural environment. Use `--device cuda` with a CUDA-enabled PyTorch build. The demo writes JSON to ignored `outputs/decomposition.json` or the supplied `--output` path.

- **Deterministic grammar.** `then`, `first`, `next`, `finally`, `followed by`, and action conjunctions sequence steps. Recognized `before` and `after` clauses may reverse textual order. An object conjunction stays inside a step. A concurrent action introduced by `while` is ambiguous and receives no ordering edge.
- **Groups and references.** Explicit groups retain the named member descriptors. `all`, `every`, and exact quantifiers such as `both` remain symbolic, with quantity supplied only by an explicit count. The graph binds unambiguous pronouns, named repeats, `same`, `first`, and `previously moved` within the task. For `the other block`, it keeps a scene-dependent selector and excludes prior candidates. When several objects could be “it,” clarification is required. In grouped actions, `targets` is authoritative and `command.target` exposes the first descriptor for Phase 5A compatibility.
- **Dependencies.** Ordered steps carry sequence edges. A later relative destination referencing a previously moved object gains an `updated_spatial_reference` edge from its last writer. Its relationship is explicitly deferred to execution time. The graph checks step identifiers, reference bindings, cycles, missing destinations, and contradictory restrictions. It stores no computed destination coordinates.
- **Constraints.** An inline `without` clause or speed modifier applies to its step. A standalone clause separated by a sequence delimiter is task-wide. Recognized kinds include avoid, immobility, slow movement, orientation preservation, and no stacking. Unknown restrictions are retained as unsupported. These are language-level declarations for a future planner.
- **Pretrained path.** FLAN-T5 first generates ordered clauses using [the decomposition configuration](configs/decomposition.toml). A decoder splits generated list punctuation or sequence markers. The same checkpoint interprets each clause through the Phase 5A Transformer. Shared code validates and binds the generated fields. The original and atomic model output are retained, and missing clauses or generated facts lacking source evidence can be rejected. This path never calls the deterministic interpreter.

“Pick up the yellow cube, then place it beside the red cube” links both actions to the same yellow cube binding. “Move the blue block to the right of the green cube, then place the red block behind the blue block” gives the second step an updated-spatial-reference dependency on the first. “Before moving the red block, place the blue block behind the green cube” orders the blue placement first and reports the missing destination for the red move.

### Decomposition evaluation

The [40 development instructions](benchmarks/language/decomposition_development.txt) include the supplied examples. The [104 held-out instructions](benchmarks/language/decomposition_held_out.txt) use independently written ordered annotations and no exact duplicates from development. Cohorts include basic sequences, temporal reversals, groups, pronouns, updated spatial references, constraints, novel terms, conversational phrasing, and negative cases. Each successful annotation lists atomic fields, expected binding states, dynamic producer indices, and global restrictions. Negative annotations record status and expected action count. Review used the English meaning of each instruction and the documented task schema. Phase 5A data and results are separate.

Exact match requires status and action count for each trial. For successful references it additionally requires all ordered atomic fields, target groups, binding states, sequence and dynamic edges, relation timing, and constraints. Field denominators are counted separately over supported annotated slots. Execution order is scored on multi-step tasks and compares the ordered action/target pairs. Error coverage counts failed predictions that received at least one error category.

| Held-out metric | Deterministic | FLAN-T5 Base |
| --- | ---: | ---: |
| Exact task | 99/104 (95.2%) | 4/104 (3.8%) |
| Exact supported task | 87/92 | 2/92 |
| Correct action count | 100/104 | 65/104 |
| Valid structured task | 104/104 | 48/104 |
| Exact atomic action | 165/172 | 23/172 |
| Execution order | 68/72 | 3/72 |
| Multi-object target group | 15/15 | 0/15 |
| Reference binding | 36/37 | 3/37 |
| Dependencies | 77/80 | 49/80 |
| Updated spatial dependency | 10/11 | 5/11 |
| Constraints | 14/15 | 0/15 |
| Ambiguities detected / false positives | 4/4 / 0 | 1/4 / 1 |
| Contradictions detected / false positives | 3/3 / 0 | 0/3 / 4 |
| Free-form exact | 8/12 | 0/12 |
| Mean / median latency | 0.582 / 0.426 ms | 2,487 / 2,104 ms |
| Failed trials with error categories | 5/5 | 100/100 |

For one-, two-, three-, and four-action tasks, deterministic exact results were 22/23, 69/73, 7/7, and 1/1. FLAN-T5 results were 0/23, 3/73, 1/7, and 0/1. The model missed the 85% target. Its frequent failures included 86 trials with target mismatches, 56 invalid outputs, and 39 incorrect action counts. Categories can overlap. The deterministic grammar missed “back” and four conversational instructions with passive constructions, implicit sequence markers, or indirect restrictions. [Per-trial benchmark and error analysis](benchmarks/phase5b.json)

The default suite passed 146 tests, including all 129 prior offline tests, with three opt-in model tests skipped. The real CPU FLAN-T5 decomposition test passed separately with the Hub offline. Future fine-tuning should use independently annotated task graphs with reversed temporal clauses, coreference, group selectors, explicit constraint scope, and examples that require clarification. Preserve the current held-out set and include a separate blind free-form test. This phase measures symbolic decomposition only.

## Phase 6A grounding

The demo connects a synchronized RGB-D camera to detection and localization, and a language interpreter to structured tasks. Detection supplies image regions and visual labels. Localization estimates observed 3D positions and uncertainty from calibrated depth. Language interpretation supplies actions, descriptors, relationships, dependencies and constraints. Grounding binds target, reference and protected-object slots to observations. Planning would determine destinations and safe motion. Execution would dispatch that motion and verify the result. Phase 6A ends at grounding.

A scene object carries an observation-scoped ID, source frame, region and mask when available, a read-only RGB crop, observed color, optional semantic category, pose-fit geometry, dimensions, surface centroid, world/base positions and uncertainty. Classical detection uses color and cube-fit evidence without emitting a semantic category from color. Observation IDs expire with their frame. The result retains the original task, candidate rankings, role bindings and readiness per step. Anaphora such as “it” reuses the object binding. Later steps that mention moved objects require fresh observations. Explicit groups retain member bindings, “both” requires exactly two matches and “all” remains conditional on scene coverage.

### Coordinate convention

The Panda base origin is at the configured base XY on the tabletop. Its mount has identity rotation relative to world. Base and world use metres. The calibrated camera optical frame uses X image-right, Y image-down and positive Z along the optical ray axis. World/base transforms come from calibration and the installed base pose. Robot-relative qualifiers follow these axes across camera viewpoints.

~~~text
                     +X forward
                          ^
                          |
          +Y left <--- Panda ---> -Y right
                          |
                          v
                     -X backward

               +Z up, -Z down
~~~

Existing commands default to robot_base. The schema also distinguishes world and camera_optical. Camera-relative spatial requests receive an unsupported status. Relative destination geometry remains symbolic. A successful visual match can describe an unsupported grasp shape. “On top of” and elevated “above” placements retain their language and reference bindings and receive unsupported physical capability. Basic cube stacking is a possible Phase 7 extension subject to feasibility experiments. Future execution benchmarks should report unsupported requests separately from attempted tasks.

### Matching and demonstration

Deterministic mode matches observed category, color and geometric qualifiers. Positional comparators use base coordinates by default and reject unresolved ties or insufficient localization. Semantic mode reuses the local pretrained OpenAI CLIP ViT-B/32 checkpoint from Phase 4D. It encodes padded RGB crops with available masks and the text prompt “a tabletop image of …”, normalizes the vectors and ranks by cosine similarity. Scores are uncalibrated. The official CLIP release uses MIT terms. [OpenAI CLIP source and license](https://github.com/openai/CLIP)

Hybrid mode filters known color/category contradictions, then ranks by 0.65 cosine + 0.30 attribute compatibility + 0.05 localization quality. The neural similarity floor is 0.20 and the ranking margin is 0.025. Ties, absent objects and unsupported attributes have explicit outcomes and clarification text. Semantic and hybrid mode surface CLIP failures. [Thresholds and weights](configs/grounding.toml)

The held-out run used fixed 10% neutral padding, optional region masks, and a single fixed prompt. A separate development diagnostic run afterward used four color-cube prompts on each of seeds 42 and 43, using detector colors to check top-1 retrieval. Both padding levels (0% and 10%) scored 8/8 without masks and 7/8 with masks. The held-out configuration remains frozen. Evaluate mask effects on independently annotated clutter and occlusion before changing defaults.

~~~powershell
python -m examples.grounding_demo --direct --seed 42 --command "Move the blue block to the right of the green cube"
.\.venv-neural\Scripts\python.exe -m examples.grounding_demo --mode hybrid --device cpu --command "Pick up the yellow cube, then place it beside the red cube" --output-dir outputs/grounding-gui
.\.venv-neural\Scripts\python.exe -m examples.grounding_demo --direct --benchmark --device cpu
python -m scripts.validate_language_dataset
~~~

Omit --direct for the PyBullet GUI. Use --language transformer and --perception neural or hybrid with the existing neural environment. Use --novel for the novel-color scene and --device cuda on a CUDA installation. The default is baseline language, classical RGB-D and deterministic grounding. Neural-only detection can ground categories from RGB and reports missing depth geometry for positional qualifiers. Outputs include a JSON report and an annotated copy of the RGB image showing roles, highest applicable cosine on each candidate, and base coordinates. The default seed grounded the blue target as frame-0-object-1 and green reference as frame-0-object-2 while preserving “right of” for future planning.

### Held-out evaluation

The CPU run used 174 authored instruction-scene pairs across scene seeds 610–627, separate from development seeds 42–43. Cohorts include two camera viewpoints, partial visibility, same-color distractors, size and position qualifiers, groups, multiple references and dependencies, negatives, and two novel cases. Each instruction has independently specified slots and identity roles. Evaluation alone projects simulator reference boxes and greedily associates detections one-to-one at IoU ≥ 0.50 without comparing labels. Unmatched expected objects count against accuracy. Both settings use camera-derived classical perception. Isolated grounding uses annotated language slots. End-to-end grounding adds baseline parsing of the original instruction. Exact match scores statuses and role bindings, including capability on stacking cases and freshness on dependent tasks. The supported-case denominator excludes 40 stacking, missing and intentionally ambiguous cases. Top-k is for the first expected target among the first k ranked entries, regardless of the final status.

| CPU grounding result | Deterministic | CLIP semantic | Hybrid |
| --- | ---: | ---: | ---: |
| Isolated exact | 161/174 | 46/174 | 166/174 |
| End-to-end exact | 149/174 | 42/174 | 154/174 |
| Isolated supported exact | 122/134 | 28/134 | 127/134 |
| End-to-end supported exact | 110/134 | 24/134 | 115/134 |
| End-to-end targets | 128/150 | 44/150 | 131/150 |
| End-to-end references | 69/72 | 26/72 | 71/72 |
| End-to-end constraints | 11/12 | 1/12 | 11/12 |
| End-to-end group exact | 26/28 | 0/28 | 27/28 |
| End-to-end group precision / recall | 100% / 95% | 32% / 52% | 98% / 98% |
| End-to-end top-1 / top-3 | 114/150 · 119/150 | 105/150 · 126/150 | 115/150 · 126/150 |
| End-to-end error coverage | 25/25 | 132/132 | 20/20 |

Localization was available for 69/74 camera detections across the held-out scenes. Multi-reference, ambiguity, missing, group and cohort denominators are in the JSON report. The dedicated coordinate regression checks confirm robot-relative qualifier invariance for two views. CLIP initialized in about 12.0 s. Isolated mean/median grounding times were 0.092/0.086 ms deterministic, 47.91/0.172 ms semantic and 0.768/0.127 ms hybrid. The shared cache charges the first CLIP encodes to isolated semantic mode, so these timings do not measure standalone cold pipelines. Per-trial perception and language timings are recorded separately. [Per-case benchmark](benchmarks/phase6a.json)

Pure semantic ranking had 85 ambiguous-target outcomes among failed isolated cases and struggled to distinguish actual absence from weak visual similarity. Isolated hybrid failed two position-qualifier cases with incomplete localization and missed the novel orange object under classical perception. It resolved the one novel-sphere test. Baseline parsing failed all 12 repetitions of the benchmark's conversational template, which isolated hybrid solved. Reused language templates across held-out scenes and the small novel-category cohort limit generalization claims. Independently authored evaluation is still needed, including the external reviewer's preliminary concern. These component results do not measure manipulation success or establish the final robot KPIs.

A separate smoke run with FLAN-T5, hybrid perception and semantic grounding processed “Lift the blue cube” and returned object_not_found with zero accepted detections. The benchmark table uses classical perception and baseline language. The default regression suite passed 153 tests with four opt-in tests skipped. The opt-in real CLIP CPU test passed with Hugging Face offline.

### Dataset preparation

There are 120 synthetic, unreviewed candidates and zero human-reviewed examples. Keep paraphrase families together, collect new phrases independently, and reserve human-authored and reviewed commands for evaluation. The validator checks provenance, split and review gates, exact and near duplicates, and Phase 5 holdout overlap. [Annotation guide](datasets/language/annotation_guide.md) · [Dataset workflow](datasets/language/README.md)

CLIPort is the primary public candidate for RGB-D tabletop pick/place. LIBERO is the fallback, pending clarification of its dataset terms. The assessment documents an actual LIBERO HDF5 range inspection, Panda retargeting, COCO and Open X-Embodiment, and input/action schema requirements. Phase 10 remains the milestone for actual public dataset ingestion, vision and language fine-tuning, and action-policy training. [Feasibility assessment](docs/dataset_feasibility.md) · [Dataset manifest](docs/dataset_manifest.json)

## Phase 6B scene graphs and spatial reasoning

~~~text
Natural language -> Language interpretation ------+
                                                   v
Camera RGB-D -----> Detection and localization -> Grounding -> Observed 3D scene graph
                                                       |                 |
                                                       +--------> Spatial goal conditions
                                                                         |
                                           Candidate object poses -> Geometric validation
                                                                         |
                                                                  Future action planning
~~~

Language interpretation and perception can run independently before grounding. The scene graph contains calibrated tabletop geometry and camera-derived object nodes. Object IDs are local to an observation, and symbolic bindings and target, reference and protection roles are recorded separately. Nodes carry world and base position, fitted dimensions, planar bounds, detection metadata and uncertainty. A cube fit supports upright geometry when localization quality is sufficient. It does not establish semantic class or yaw. The graph keeps uncertain and unsupported observations and records true, false and unknown relations. A graph edge describes an observation. A requested goal is a condition for a future scene.

### Frames and dataset contracts

Robot base remains the default, with +X forward, +Y left and +Z up. Simulation world has its own origin. Camera optical coordinates use +X pixel-right, +Y pixel-down and +Z forward. Camera-relative language remains unsupported. A transform T_reference_subject maps subject coordinates into the named reference. Pose contracts distinguish the hand, grasp target, TCP, observed object center and desired object pose. The contract uses metres, radians and normalized XYZW quaternions. Missing yaw stays unspecified, while goals can require an upright placement or preservation of existing orientation.

The observation contract wraps synchronized RGB uint8 and float metric optical Z, with NaN or clipped depth invalid, along with image dimensions, intrinsics, bidirectional extrinsics, base transform, calibration fingerprint, episode/frame identity, freshness, and a timestamp in simulation seconds. Scene graph JSON includes calibration metadata without embedding image buffers. The action contracts distinguish absolute Cartesian poses, relative translation and rotation-vector deltas, joint values with absolute/delta/velocity semantics, and width/open/close or suction gripper commands for a named embodiment. [Dataset adapter implications](docs/dataset_feasibility.md)

### Predicates, occupancy and candidates

- Directional edges use signed center displacement over 15 mm. The uncertainty band is the sum of the involved horizontal fit uncertainties. The sign-reversed edge gives the inverse relation. Above and below are descriptive, and elevated placement receives an unsupported status.
- For XY footprints, let gx and gy be the positive gaps on each axis. Boundary distance is hypot(gx, gy). Near uses 150 mm, far uses 300 mm and next-to requires disjoint footprints within 75 mm. Alignment uses a 25 mm tolerance along either axis. Overlap uses signed penetration on both projected axes. Directional goals additionally require edge-to-edge clearance along the requested axis.
- Between is ternary. The target footprint must fit along the reference segment, its center must be within 30 mm of that segment, and it must clear both references. Static table support uses bottom height and XY containment. Geometry at thresholds can remain indeterminate.
- A 12 mm tabletop raster uses calibrated depth transformed from optical to world coordinates. Two or more returns within 6 mm of the tabletop establish a free cell when no foreground return is present. Foreground marks occupancy even without an object detection. Insufficient evidence stays unknown. Candidate footprints are inflated by target uncertainty. Fitted obstacles add their own uncertainty, and depth obstacles are checked within the obstacle clearance cushion even when absent from the graph. Only depth assigned to a reliable moving-target footprint may be removed from future occupancy. A single view cannot certify occluded areas or recover unobserved shapes.
- The generator enumerates deterministic lateral and gap offsets for directional goals, several sides for near and next-to, and sample points along the segment for between. Explicit distances mean signed center displacement from the current object center, with no alternative displacement silently substituted. Direction-only commands without a distance and arbitrary tabletop coordinates outside the language schema are unresolved.
- Candidate validation checks target pose geometry, tabletop support, projected footprint within the configured Cartesian XY workspace, pose relationship, occupancy, clearance and protection. The default reference gap is 20 mm, obstacle gap 8 mm and protected gap 25 mm. Hard failures precede ranking by displacement, uncertainty and capped clearance. The desired Z is tabletop height plus half the fitted height. JSON retains rejected reasons and scores and reports selected poses in world and robot-base coordinates. The XY workspace test is a conservative destination screen. Phase 7A still needs grasp and release transforms, IK, collision checks and transport constraints.
- Protection retains task-wide and step scope. Destination clearance alone cannot enforce protection during transport. Later goals involving an updated reference retain the dependency and wait for a new observation. Multi-object target bindings and quantifiers are preserved. Destination allocation for groups is deferred so multiple objects cannot be assigned the same footprint.

The configuration is in [spatial.toml](configs/spatial.toml). Axis-aligned fits can overestimate extents for rotated objects and may miss unsupported contours. Finite sampling and conservative rasterization may reject a scene with a feasible placement. Generated poses describe future object centers and carry no independent reachability or trajectory guarantee.

### Run the demonstration

~~~powershell
python -m examples.spatial_reasoning_demo --direct --seed 42 --command "Move the blue block to the right of the green cube"
python -m examples.spatial_reasoning_demo --direct --command "Place the yellow cube between the red and green cubes" --output-dir outputs/spatial-between
python -m examples.spatial_reasoning_demo --direct --command "Move the blue block beside the green cube without disturbing the red block" --output-dir outputs/spatial-protected
python -m examples.spatial_reasoning_demo --direct --command "Move the blue block to the right of the green cube, then move the red block behind the blue block" --output-dir outputs/spatial-multi
python -m examples.spatial_reasoning_demo --direct --benchmark
.\.venv-neural\Scripts\python.exe -m examples.spatial_reasoning_demo --direct --benchmark --mode hybrid
~~~

Omit --direct for the PyBullet GUI. Baseline language, classical perception and deterministic grounding are defaults. Use --language transformer, --perception neural or hybrid, --mode semantic or hybrid, and --device cpu, cuda or auto in the appropriate model environment. Use --novel for a scene with unfamiliar colors and geometry. Exports include annotated_rgb.png, top_down.png, scene_graph.png, scene_graph.json and spatial_reasoning.json. The top-down map uses light gray for observed free space, dark gray for unknown, brown for depth obstacles, and outlines for future candidates. Green, cyan and pink mark target, reference and protected objects. A yellow outline marks the selected candidate. Phase 6B demonstrations issue no motion or gripper commands.

### Evaluation protocol

The benchmark uses 200 instruction-scene pairs, 10 deterministic held-out layouts (710–719) and 20 command families. Development layouts are 42–43. Layouts vary positions, cube sizes and viewpoint. Two have a masked RGB-D strip. The cylinder and the raw-depth obstacle check test geometry absent from classical cube detections. A uses controlled geometry and annotated task slots, B uses actual camera perception and those slots, and C uses raw text with baseline parsing and actual camera perception. A separate hybrid-grounding run uses the same B/C protocol. All earlier phase benchmarks remain intact.

The oracle uses fixture positions and dimensions, direct geometric inequalities, and an independent 10 mm XY feasibility sweep (exact endpoint for explicit displacement). It tests each accepted candidate using independent support, workspace, ground-truth obstacle and protected clearances, and the requested predicate. Truth association for observed nodes is one-to-one at box IoU ≥ 0.50, without using predicted color to form matches. Binary relation precision and recall are computed over all ordered fixture pairs and 11 relation types once per scene. Unknown edges contribute to recall misses when true and remain in accuracy denominators. Occupancy counts compare sampled raster centers against fixture footprints; the comparison does not label unseen geometric free space as observed. Candidate validity is over all accepted candidate poses. Feasible success requires an independently valid selected pose or independently satisfied current goal and correct binding. The all-case metric also scores expected safe rejection and preservation of symbolic dependencies, with error labels on failed rows. These are geometric results. [Per-trial metrics](benchmarks/phase6b.json)

| Held-out CPU metric | A controlled | B camera-derived | C end-to-end |
| --- | ---: | ---: | ---: |
| All-case exact outcomes | 198/200 | 176/200 | 166/200 |
| Independently feasible success | 116/118 | 104/118 | 94/118 |
| Feasible cases rejected | 2/118 | 14/118 | 24/118 |
| Correct goal and object bindings | 180/200 | 170/200 | 160/200 |
| Independently valid accepted candidates | 1,640/1,640 | 1,378/1,378 | 1,147/1,147 |
| Invalid candidate acceptance | 0/1,640 | 0/1,378 | 0/1,147 |
| Matched scene graph nodes | 50/50 | 40/50 | 40/50 |
| Relationship precision / recall / F1 | 100% / 100% / 100% | 100% / 57.5% / 73.0% | 100% / 57.5% / 73.0% |
| Relationship accuracy / unknown | 100% / 0% | 58.4% / 41.6% | 58.4% / 41.6% |
| Protected-cohort candidates independently valid | 234/234 | 234/234 | 234/234 |
| Dynamic dependency and group allocation deferrals | 10/10 each | 10/10 each | 10/10 each |
| Categorized failures | 2/2 | 24/24 | 34/34 |
| Reasoning mean / median, ms | 5.8 / 5.0 | 55.9 / 53.1 | 62.1 / 60.3 |
| Pipeline mean / median, ms | 6.4 / 5.6 | 368.5 / 300.1 | 375.1 / 312.1 |

Camera occupancy matched 3,683 of 4,320 sampled cells against fixture geometry, with 368 unknown. It marked 52 of 54 sampled fixture-occupied centers occupied. The two unsupported cohorts produced no accepted candidate in any setting. On the same layouts, offline CLIP hybrid grounding produced identical exact outcomes and valid-candidate counts to deterministic grounding in B and C. Its pipeline median was 400 ms in B and 372 ms in C. Timings reflect the measured CPU runs and include capture, detection and localization in B/C, with simulation setup and export outside the measurement.

In the earlier layouts 700–709, one accepted pose missed clearance from a cylinder without a classical object node. The fix checks raw-depth foreground within the clearance buffer. A diagnostic reproduced the failed layout and confirmed the corrected rejection before the 710–719 run. In the fresh run, camera-derived feasible-case success fell short of 90%. The main misses were explicit displacements and the missing cylinder node. The end-to-end parser also missed the conversational template on all ten layouts. Commands reuse families across layouts and provide limited evidence about paraphrases written independently. A finite candidate set and unobserved space can cause safe rejections.

For seed 42, the default right-of command selected world XYZ (0.1785, -0.3132, 0.6250) m. The between example selected (0.1622, -0.2404, 0.6250) m and the protected next-to example selected (0.2135, -0.1387, 0.6250) m. The multi-step demo generated only the first destination and deferred the second step until a new observation.

## Phase 6C environments and realistic objects

The environment registry adds three distinct inventories and preserves the default Benchmark Lab interface, scene setup and previous benchmark artifacts.

| Environment | Inventory |
| --- | --- |
| Benchmark Lab | Original red, green, blue and yellow cubes |
| Household Assistant | Two bottles, a mug and a scanned apple |
| Smart Warehouse | Two packages, a cylinder container and a bottle, with a calibrated sorting region |
| Office Assistant | Two thin notebooks, a scanned mug and a stationery container |

There are 12 added instances in six categories. The apple and mug use attributed, metric YCB Google 16k scans. The other ten use labeled procedural collision and visual geometry. Source assets, centered geometry, texture changes, licensing, object scales, masses, friction, collision models and cohort assignments are recorded in the [asset manifest and attribution](assets/README.md).

**Registry interface.** The [registry](simulation/environments.py) exposes ordinary Python functions for listing environments, retrieving serializable metadata without initializing Bullet, and selecting an environment through the shared factory. A scene retains reset(seed=...) and metadata(). The metadata is catalog and calibration data. Observation files contain camera-derived object and geometry estimates. A future frontend can consume the identifiers, inventories, example commands, capabilities and observation records through a service layer. There is no web service or frontend in this phase.

**Perception and grounding.** The original cube localizer and RGB threshold detector remain available in Benchmark Lab. Other classical scenes use calibrated elevated-depth components and optional HSV color, without claiming semantic labels. Neural runs the pretrained YOLO-World RGB detector with explicit prompts for bottle, coffee mug, apple, cardboard box, cylindrical container, notebook and cube. Hybrid adds foreground refinement, color and geometric checks to the YOLO boxes. A separate depth-CLIP mode classifies depth proposals using cosine scores from local pretrained CLIP, with a 0.22 floor and 0.008 top-two margin. It never runs as a fallback for YOLO. Deterministic, CLIP semantic and hybrid grounding are selected independently. Observations carry the class evidence, visible surface point, visible point bounds, and optional inferred center, dimensions, uncertainty and upright-axis evidence.

**Geometry.** Upright cuboids use a supported planar top and robust metric bounds. Cylinders use observed sidewall coverage plus a conservative diameter and estimated tabletop-supported height. The sphere hypothesis uses a least-squares fit with coverage, support and residual gates. Missing or sparse depth and unsupported contours retain an explicit failure reason. The mug remains a surface observation where reliable geometry is unavailable. AABB estimates are conservative approximations for supported shapes and do not establish yaw. Sphere fits are descriptive at this stage. The Phase 6B reasoner accepts sufficiently reliable tabletop footprints for cubes, cuboids, thin cuboids and cylinders. Its previous raw-depth clearance, protection, freshness and stacking checks still apply.

**Sorting.** Warehouse contains a fixed world XY region spanning (0.025, -0.105) to (0.155, 0.050) m. The visual marker has no collision body. A region destination requires the entire uncertainty-inflated footprint to fit inside the calibrated rectangle, clear obstacles and remain within the configured workspace. Candidate geometry alone does not establish contact feasibility or a collision-free route.

### Run the scenes

~~~powershell
python -m examples.environment_demo --list
python -m examples.environment_demo --environment benchmark --seed 42
python -m examples.environment_demo --environment household --seed 42
python -m examples.environment_demo --environment office --seed 42
python -m examples.environment_demo --environment warehouse --direct --seed 42 --command "Place the red object in the sorting region"
.\.venv-neural\Scripts\python.exe -m examples.environment_demo --environment household --direct --mode hybrid --device cpu
.\.venv-neural\Scripts\python.exe -m examples.environment_demo --environment office --direct --mode depth-clip --grounding hybrid --device cpu
.\.venv-neural\Scripts\python.exe -m examples.environment_demo --direct --benchmark
~~~

The default mode is classical with baseline language and deterministic grounding. Use --direct for headless rendering, --language transformer for the local FLAN-T5 backend, and --output-dir to override outputs/environments/<identifier>. Files include RGB and depth previews, semantic labels and visible 3D bounds, the top-down occupancy and candidate map, and JSON metadata, graph and goal results. Environment demonstrations initialize and settle physics without arm or gripper commands.

### Evaluation protocol

The benchmark uses 150 instruction–scene pairs per pipeline, with 24 fresh layouts (six seeds per environment), 16 asset identities including benchmark cubes, and 25 instruction families. Alternate viewpoints and masked depth strips are included. Detector boxes match simulator-rendered fixture boxes one-to-one at IoU ≥ 0.50. Semantic TP requires the correct class as well. A missed fixture remains in the denominator. Center and dimension errors use only observations where the estimator returned those fields and are reported alongside coverage. The spatial oracle uses independent fixture footprint inequalities, a 12 mm feasibility sweep, and support, reference and protection checks for every accepted candidate. These measure geometric predictions and verification, with no task execution.

The Phase 6B audit attributes 880 of 916 unknown binary comparisons to missing observations and 36 to unresolved comparisons among matched objects. The archived counters contain zero decisive disagreements out of 2,200 tests. The matched-unknown remainder can include unavailable fits, uncertainty bands and definitions near thresholds. The archive cannot uniquely allocate those 36 among those causes. [Phase 6B baseline](benchmarks/phase6b.json) · [Phase 6C per-case metrics](benchmarks/phase6c.json)

### Measured Phase 6C results

All 96 objects initialized stably across the 24 layouts. All 24 seeded resets reproduced their poses and velocities. No object had an unintended contact or penetration beyond the 4 mm contact tolerance. The nominal aperture screen passed 84/96 placements. The scanned apple and mug account for the 12 aperture flags.

| Pipeline | Exact outcomes | Correct targets | Correct references | Feasible destinations | Invalid accepted candidates |
| --- | ---: | ---: | ---: | ---: | ---: |
| Classical + deterministic grounding | 54/150 | 42/120 | 36/126 | 36/108 | 0/430 |
| YOLO hybrid perception + hybrid grounding | 18/150 | 0/120 | 0/126 | 0/108 | 0/0 |
| Depth-CLIP + deterministic grounding | 22/150 | 13/120 | 13/126 | 4/108 | 0/24 |
| Depth-CLIP + semantic grounding | 30/150 | 17/120 | 20/126 | 6/108 | 0/51 |
| Depth-CLIP + hybrid grounding | 62/150 | 56/120 | 40/126 | 35/108 | 0/406 |

The YOLO-World pass emitted zero boxes under the Phase 6C vocabulary and 0.12 confidence threshold. Its realistic semantic recall and F1 were 0%, with undefined precision and mean IoU. The Phase 4D primitive benchmark reported 26.5% F1 under a different vocabulary and scene distribution. The original opt-in YOLO regression still passed on CPU offline. The 18 exact outcomes with YOLO-only observations were expected rejections. That pipeline generated no accepted candidate.

On realistic scenes, depth proposals matched 72/72 fixture boxes at mean IoU 0.975 and also produced 18 unmatched proposals. With explicit CLIP classification, they yielded 9 semantic true positives, 35 false positives and 63 false negatives (20.5% precision, 12.5% recall, 15.5% F1). Correct classifications were six apples and three packages. Classical depth geometry localized 35/72 realistic fixtures with 1.24 mm mean center error and 1.80 mm mean dimension MAE over those fits. Depth-CLIP localized 35/72 with 1.74 mm and 2.58 mm, respectively. In both cases 55 of 90 proposals had unknown geometry. These errors describe successful fits and should be read with coverage.

Depth-CLIP with hybrid grounding correctly detected 14/18 ambiguity cases and bound 10/24 requested protections. It grounded 18/48 familiar-target cases and 4/42 held-out-instance cases; benchmark-cube targets scored 35/36. These cohorts reuse command families across layouts and have different object and wording distributions. Classical and depth-CLIP scene graphs scored 1,384/3,168 and 1,068/3,168 binary relationships respectively. In both, unresolved geometry and uncertainty account for the remaining comparisons. Every failed instruction trial has a category in the benchmark JSON.

On CPU with three Torch threads, YOLO initialization took 11.47 s, separate CLIP initialization took 3.09 s, and YOLO median forward-path latency was 337 ms per frame. The process working set was about 1.40 GiB with both models loaded. Median measured pipeline time for depth-CLIP plus hybrid grounding was 1.01 s. Reported times exclude asset loading, unrelated visualization and offline oracle checks.

The direct warehouse run selected object-center world XYZ (0.0900, 0.0035, 0.6395) m for “Place the red object in the sorting region.” Phase 7A still needs verified gripper contact and orientation models, object-to-TCP transforms, IK and clearance validation through the approach, transport and release. The full regression suite passed 178 tests with four opt-in tests skipped. All four opt-in YOLO, CLIP and FLAN-T5 tests passed separately offline.

## Phase 7A geometry-aware endpoint planning

~~~text
RGB-D -> observed geometry -> grounding -> validated object destination
                  |                              |
                  +-----> grasp hypotheses <----+
                                  |
                      scratch Panda IK and collisions
                                  |
                       action and checkpoint records
                                  |
                   Phase 7B trajectory validation
~~~

The planner consumes the Phase 6C observation and Phase 6B spatial result. Observation, task and scene identities are checked before using the result. The demonstration is planning-only. Motor-driven grasp experiments use a separate explicit command and isolated fixtures.

### Frames, contacts and action semantics

Robot-base +X is forward, +Y left and +Z up. Distances are metres and orientations are normalized XYZW quaternions. T_A_B maps coordinates in B into A. The installed Panda URDF places panda_grasptarget 0.105 m along hand +Z, with identity rotation. The planner verifies this transform against URDF forward kinematics. The TCP coincides with the Panda grasp-target link in this configuration. The fingers move along opposite hand Y axes. Each finger joint ranges from 0 to 0.04 m, giving a 0 to 0.08 m symmetric aperture. The collision mesh spans approximately 21.0 × 26.5 × 53.7 mm in its link frame. Its tip projects 7.25 mm beyond the grasp target. Planning preserves the existing 4 N per-finger effort and 0.08 m/s per-finger speed limits.

Top-down cube and cuboid candidates sample opposing directions along the estimated axes. For cuboids, these are AABB-based face hypotheses and require confirmation of actual faces and yaw. Round candidates use opposing contacts along a supported central cross-section. The cylinder hypothesis samples a body band below any presumed neck or cap. Sphere candidates require a sufficiently certain radius. The scanned apple exceeded the aperture with clearance in the controlled run. The tested thin notebook lacked a supported edge approach above the table. The scanned mug and other irregular or partially observed geometries remain unsupported for this grasp model. Geometry scores are weighted heuristic contributions, with mandatory clearance, aperture and IK checks ahead of ranking.

A candidate stores T_object_TCP computed from the estimated object frame and the proposed grasp TCP. The release TCP is generated from the desired object pose and the same transform, with an 8 mm release allowance above support. The resulting object frame predicts a held geometry for collision checks. It carries an explicit contact hypothesis and no verified attachment. Pick and lift stop at the retention checkpoint. Grasp stops after the initial grip checkpoint. Move and place require a validated object destination. A placement plan records open, pre-grasp, approach, close, verify-grasp, lift, verify-retention, transport endpoint, release approach, open, verify-release, retreat and verify-goal. Checkpoints are pending observations. Later steps require fresh scene observations, and multi-object scheduling is deferred.

### Validation and boundaries

The isolated DIRECT client loads real Panda collision meshes and shares the Cartesian controller's IK and hard-limit code. Each endpoint is checked by FK for position and angle residual. The planner samples short grasp, lift, release and retreat segments and screens local joint changes. The known fixed-flange collision overlap at the hand assembly is excluded from self-collision results. Checks use calibrated tabletop geometry, inflated obstacle and protected footprints, nominal contact geometry at the target, and raw observed depth near the tool and carried object. Unknown local depth gives a conditional plan. Before perception, a separate render of the calibrated robot at its measured joint state removes only pixels agreeing with model depth within 5 mm. Closer returns remain obstacles and previously occluded space remains unknown.

Transport endpoints and local segments do not define an executable collision-free trajectory. Phase 7B needs path search and swept-volume validation, including start-to-pre-grasp and transport, protected clearance, uncertainties and whole-arm limits. Phase 8 is responsible for collecting verification observations and recovering from lost or shifted grasps.

### Demonstration and benchmark

~~~powershell
python -m examples.action_planning_demo --environment benchmark --direct --seed 42
python -m examples.action_planning_demo --environment warehouse --direct --seed 42 --command "Place the red object in the sorting region"
python -m examples.action_planning_demo --environment benchmark --seed 42
python -m examples.action_planning_demo --physical
.\.venv-neural\Scripts\python.exe -m examples.action_planning_demo --direct --benchmark --with-neural
~~~

Select --mode classical, neural, hybrid or depth-clip. Grounding and language are independently configurable. --benchmark without --with-neural runs the isolated and classical camera/text pipelines. Outputs under outputs/action-planning include action_plan.json, grasp_plan.png, observed bounds, scene and spatial JSON, and the tabletop map. The grasp visualization indicates endpoint order, and the action JSON includes the candidate joint configurations and rejection evidence.

The benchmark uses 168 instruction–scene pairs per setting across 24 layouts and 28 command families. A uses controlled fixture geometry and independently specified destinations. B uses authored descriptors with actual RGB-D observations. C parses raw commands. Classical, YOLO and Depth-CLIP are separate camera pipelines. An independent evaluator reloads actual fixture meshes in a separate simulation, audits commanded joint configurations and endpoint contacts, and checks object-to-TCP and release transforms. An independent reference-grasp search establishes a feasible subset using its own IK and contact checks. It provides no infeasibility certificate. Endpoint predictions are geometric results. The physical experiment separately reports measured grasp and retention. [Phase 7A per-trial benchmark](benchmarks/phase7a.json)

The seed-42 cube demo selected TCP grasp XYZ (0.0276, 0.2250, 0.6300) m and TCP release XYZ (0.1785, -0.3132, 0.6380) m. The warehouse cylinder selected TCP grasp XYZ (-0.0478, 0.1667, 0.6505) m and TCP release XYZ (0.0640, 0.0035, 0.6585) m. Both commands produced planning results in DIRECT mode. The benchmark cube also produced a plan in the GUI.

In the separate controlled physical experiment, 8 of 11 fixtures passed screening and were attempted. All eight secured the target and retained it during the configured 0.35 s hold. This included three cubes, two packages, two cylinders and one small procedural sphere. There were zero measured slips and zero unintended contacts above the 0.3 N monitoring threshold. The scanned apple failed aperture screening, the notebook failed thin-edge/table clearance screening, and the mug was unsupported. None of these trials attempted transport or placement. The complete default suite passed 192 tests with four opt-in tests skipped. All four opt-in pretrained tests passed separately offline.

| Evaluation setting | Exact outcomes | Plan selected | Independently feasible solved | Invalid selected endpoints |
| --- | ---: | ---: | ---: | ---: |
| A controlled geometry | 127/168 | 85/168 | 85/101 | 0/85 |
| B classical RGB-D, authored descriptors | 62/168 | 38/168 | 37/101 | 0/38 |
| B Depth-CLIP, authored descriptors | 75/168 | 45/168 | 44/101 | 0/45 |
| B YOLO-derived, authored descriptors | 18/168 | 0/168 | 0/101 | 0/0 |
| C classical RGB-D, raw language | 56/168 | 38/168 | 37/101 | 0/38 |
| C Depth-CLIP, raw language | 69/168 | 45/168 | 44/101 | 0/45 |
| C YOLO-derived, raw language | 12/168 | 0/168 | 0/101 | 0/0 |

Exact outcomes include correct unsupported and deferred cases. The isolated feasible-case rate was 84.2%, below the 90% milestone target. Fifteen of the 16 feasible misses came from household cases. The controlled planner selected 28/42 plans in Benchmark Lab, 36/42 in Warehouse, 18/42 in Office and 3/42 in Household. By geometry it selected 28 cube, 12 cuboid and 45 cylinder plans. No scored thin, scanned-apple or irregular target produced an accepted plan. It selected 27/72 familiar and 30/66 held-out instance plans, with different geometry and task distributions in those cohorts. YOLO produced no plan and was evaluated without a substitute detector.

The isolated run generated 324 candidates over 126 cases. Aperture screening rejected 36 candidates. It passed 2,401/2,404 endpoint and local-sample IK checks. Mean FK residuals were 0.719 mm and 0.00024 rad, including evaluated failed fits. Collision checks rejected 118 endpoint or local-sample attempts. Independent tests passed ordering and transform consistency on all 85 selected controlled plans and protection on all ten selected controlled protected-object plans. All six dynamic dependencies retained their fresh-observation requirements. Across all seven settings the independent oracle rejected zero of 251 selected plans. All failed trials have categories.

The CPU benchmark was run in four independent environment partitions. Isolated median planner time was 217 ms, with median IK and collision-check timings of 75 ms and 23 ms per case. Reading the final working sets gave approximately 0.96–1.25 GiB per process, including the neural models and evaluator. These are concurrent-process measurements. [Machine-readable outcomes](benchmarks/phase7a.json)

## Phase 7B collision-aware motion planning

~~~text
Synchronized RGB-D + measured Panda state -> observed collision world
                         + Phase 7A grasp and action plan
                         -> direct joint interpolation
                         -> RRT-Connect on blocked transit segments
                         -> collision-checked shortcutting
                         -> quintic timing
                         -> denser validation and independent benchmark replay
~~~

The planner starts at the measured seven-joint position, velocity and jaw aperture for the same observation. A stale frame, mismatched timestamp, joint-limit violation, or moving start above the configured threshold receives an explicit failure. Both software paths use the calibrated robot-base and TCP contracts inherited from Phase 7A. The scratch world loads the actual Panda collision URDF and joint limits. It uses calibrated table and floor geometry, observed obstacle envelopes, and raw depth with explicit unknown regions. Controlled storage-divider geometry and independent true simulator fixtures are confined to the evaluation and physical experiment code. [Motion configuration](configs/motion_planning.toml)

Direct interpolation checks intermediate joint states with bounded angular spacing and a link-displacement bound. The bound includes estimated payload extent. The checker subdivides near modeled obstacles and examines gripper travel, self-collision, environment contact, and protected-object separation. Allowed target contact is scoped to the two fingers and the relevant approach/closure or holding state. The fixed Panda hand/flange contact and mounted base support retain their calibrated allowances. After grasp, FK and the candidate's object-to-TCP transform predict the carried geometry. After release, the placed geometry remains a prediction at the desired pose. Unknown near-tool depth makes an otherwise valid trajectory conditional and blocks the controlled executor.

RRT-Connect alternates trees rooted at the start and goal, samples bounded weighted joint configurations with a seeded generator, tries collision-checked extensions, and greedily connects opposing trees. It reports search timeout and iteration exhaustion as inconclusive. Shortcuts are independently screened against the same clearances. Grasp, lift, and release retain Phase 7A local waypoints and Cartesian corridor, orientation and progress checks. Global transport screens carried orientation. Segment boundaries and explicit gripper actions preserve the action order. Later dependent steps remain deferred until fresh observations are available.

Each retained straight joint edge receives a stop-to-stop quintic time law. The robot-model velocity limits, configured motor limits, arm acceleration limits and jaw speed bound determine duration. The Panda URDF limits are 2.175 rad/s and 87 N·m on joints 1–4 and 2.61 rad/s and 12 N·m on joints 5–7. Planning operates below the configured motor velocities and uses conservative acceleration bounds of 1.1–1.3 rad/s². The validator recomputes limits and finite differences, replays every timed sample and rechecks edges at finer resolution. The benchmark independently replays true simulator meshes at a fixed angular interval in a separate evaluation client. Clearance queries have a finite radius, and discrete sampling does not certify continuous swept-volume freedom or actual tracking. No torque or jerk guarantee is claimed.

### Demonstration and controlled execution

~~~powershell
python -m examples.motion_planning_demo --environment benchmark --direct
python -m examples.motion_planning_demo --environment warehouse --direct --command "Place the red object in the sorting region"
python -m examples.motion_planning_demo --obstacle-demo --direct --seed 42
python -m examples.motion_planning_demo --environment benchmark --seed 42
python -m examples.motion_planning_demo --physical
.\.venv-neural\Scripts\python.exe -m examples.motion_planning_demo --direct --benchmark --with-neural
~~~

The benchmark without --with-neural uses controlled and classical configurations. Perception remains independently selectable for individual demos. JSON and TCP overlays are written under outputs/motion-planning. The storage-divider overlay contrasts the rejected direct TCP projection with the planned TCP projection. The display also shows segment ends and the predicted payload center; it is a projection of the path, rather than the joint-space search tree. Only --physical streams motor references. Those experiments use fixed isolated scenarios, measured tracking and contact aborts, and no live-object attachments. General language-directed execution remains outside this phase.

### Benchmark and known issues

Phase 7B evaluates 160 cases per setting across 20 environment/seed layouts. Controlled cases have independently specified start-goal pairs. The standalone direct baseline and raw and smoothed RRT paths use the same pair, seed and extension budget. The benchmark uses storage-divider, protected-package, clearance and carry fixtures, limit-invalid endpoints, and a deliberately unclassified-feasibility slice. An independently replayed route is positive evidence of feasibility. Failure to find a route remains unknown. Camera-derived B uses authored descriptors; C passes raw commands through language and grounding. Both include upstream rejections. Camera feasibility is unclassified when no independent route witness is provided. Independently rejected proposals and conditional unknown-depth trajectories are excluded from validated availability. [Per-trial results](benchmarks/phase7b.json)

The tracked Household misses all targeted the blue bottle. The Phase 7A archive records twelve collision-only failures and three with collision and some IK residual failures. The replay reproduced failures at the grasp waypoint in all 45 candidate checks across those 15 cases, including the original alternate radial jaw orientations. Endpoint repair would require a supported contact-band or approach change; RRT-Connect cannot repair the recorded invalid grasp states. The original scanned apple dimensions, mug and notebook cases remain unchanged. [Issue registry](docs/known_issues.md)

Phase 8 will need fresh observation and start-state synchronization, reliable grasp and release verification, runtime tracking and contact monitoring, abort/recovery behavior, and replanning after a changed scene or invalidated payload hypothesis.

### Phase 7B measured results

| Setting | Exact outcomes | Independently validated trajectories | Rejected by independent replay |
| --- | ---: | ---: | ---: |
| A controlled | 129/130 with known labels | 109/160 | 0/109 proposals |
| B classical, authored descriptors | 41/160 | 21/160 | 5/47 proposals |
| B Depth-CLIP, authored descriptors | 43/160 | 18/160 | 0/38 proposals |
| B YOLO, authored descriptors | 15/160 | 0/160 | 0 proposals |
| C classical, raw language | 36/160 | 21/160 | 5/47 proposals |
| C Depth-CLIP, raw language | 38/160 | 18/160 | 0/38 proposals |
| C YOLO, raw language | 10/160 | 0/160 | 0 proposals |

Exact outcomes include correct ineligible or unsupported decisions. The controlled denominator excludes 30 cases with unclassified feasibility. In controlled trials, direct interpolation validated 20/160 cases. Raw RRT-Connect plus direct paths validated 105/160, and smoothing plus direct paths validated 109/160. On 70 blocked cases with independent witnesses, raw RRT-Connect validated 65/70 (92.9%) and the smoothed pipeline validated 69/70 (98.6%). Controlled feasible success was 89/90 (98.9%). The one feasible failure timed out. Twenty cases with unclassified feasibility yielded validated trajectories. Ten cylindrical-payload cases lacked a valid starting carry model because the payload intersected the robot. None of those ten establish an infeasible physical task.

Across selected controlled trajectories, mean joint-space length decreased from 2.617 to 1.913 rad and mean waypoint count from 8.66 to 3.98. Mean timed duration was 4.66 s. The lowest tracked modeled protected clearance was 27.25 mm; the lowest tracked carried clearance was 9.47 mm. Median controlled planning time was 69 ms, with a 267 ms mean and 1.46 s 95th percentile. Collision checks averaged 263 per controlled trial. End working sets in the concurrent CPU environment runs ranged from about 0.66 to 1.12 GiB per process. No independently invalid trajectory or velocity/acceleration violation was retained. Conditional depth cases and the five classical replay discrepancies in each camera setting remained separate from validated results. All failures were categorized.

Controlled output by environment was 30/40 in Benchmark Lab, 25/40 in Household, 29/40 in Warehouse and 25/40 in Office. The controlled payload slice validated five of five package routes and five of five cube routes; its five bottle and five container routes remained unclassified after invalid starting carry geometry. In camera runs, validated plans came from Benchmark Lab and Warehouse. Per-geometry, environment and cohort counts are in the benchmark. Every dynamic test retained the later-step deferral.

### Physical outcomes

Four of five isolated scenarios completed. Open-space arm motion used the direct planner. The divider task used RRT-Connect after direct collision rejection and measured a 7.34 mm minimum divider clearance. Cube pick, transport, release and retreat finished with 0.56 mm placement error and under 0.001 mm protected-object displacement. Cylinder sorting finished with 2.83 mm placement error and completed retreat. Both carried objects maintained verified retention during motion. The package trajectory crossed an insufficiently observed region and was withheld without motor commands. No unintended contacts were measured in the four executed trials. The largest joint tracking error was 0.022 rad and the largest TCP tracking error was 15.3 mm. Those are measured tracking errors, so Phase 8 should account for controller lag when choosing physical clearance thresholds.

Verification passed 204 offline tests with four opt-in tests skipped. All four pretrained checks passed separately with the Hub offline. Existing grasp and placement regressions ran in the full suite.

## Phase 8 closed-loop execution

Phase 8 adds a single-object simulator executive. It interprets the command, captures synchronized RGB-D and robot state, grounds the task, makes a spatial goal, selects a grasp and validates the complete timed trajectory. An explicit state machine gates approach, closure, lift, transport, release, retreat and final verification. Completion requires all mandatory observations and tactile checks. Unsupported multi-step or grouped commands return the Phase 9 pending outcome before motor commands.

### Observation, safety and verification

- Planning and revalidation use simulation timestamps, while wall time measures computational latency. The task associates visual identities across unique captures by category or color, observed position, appearance and uncertainty. The robot mask uses the calibrated model and measured joint state. Ambiguous identities are withheld. The configured and oblique cameras have separate calibrated extrinsics and calibration hashes.
- Preflight checks measured arm and jaw state, target and protected identities, and changed depth. The controller sends bounded motor references at the physics timestep. It checks joint and TCP tracking, native contact, and visual changes near the remaining TCP corridor during transport. Per-link contact points and normal force provide simulated tactile feedback. Runtime uses body identity only for structural robot/table filtering. Fixture poses and identities do not enter runtime perception.
- Grasp verification checks opposing pad contacts, force and aperture. Lift and transport combine contact retention with observed payload elevation, aperture and tactile centroid drift, and visual motion where observable. A safety stop holds the measured arm and preserves gripper state. Recovery while holding a payload remains deferred.
- Release verification checks jaw opening and contact loss. Fresh RGB-D after settling verifies identity, support, semantic relation and protected-object displacement. Directional clearance uses the requested axis and an uncertainty band. Planning prefers directional poses with reserve for visual verification. Protected objects retain their pre-action baseline across retries. Unknown conditions never count as success.
- Default budgets are three total attempts, two grasp retries, two replans, 20 s measured recovery planning time, 75 s simulated task time and 100 s wall time. Recovery captures a fresh scene, reassociates the target, and replans from measured joints. Unknown depth can trigger a calibrated alternate view and another candidate. Persistent unknown depth, ambiguous identities, protected violations and carrying failures withhold motion. Cancellation holds the arm and preserves grip where applicable. [Execution configuration](configs/execution.toml)

This is a simulation research system. Contact feedback is a secondary guard. Camera coverage is incomplete under occlusion. Sampled planning and runtime corridor checks cannot certify continuous clearance around every link or under physical controller lag.

### Run and inspect

~~~powershell
python -m examples.execution_demo --environment benchmark --direct --command "Move the blue block to the right of the green cube"
python -m examples.execution_demo --environment benchmark --command "Pick up the red cube"
python -m examples.execution_demo --environment warehouse --direct --command "Place the red object in the sorting region"
python -m examples.execution_demo --environment household --direct --command "Pick up the apple"
python -m examples.execution_demo --failure-demo --direct --seed 42
python -m examples.execution_demo --environment benchmark --direct --plan-only
.\.venv-neural\Scripts\python.exe -m examples.execution_demo --direct --benchmark --with-neural
~~~

Execution operates simulated motors by default. --plan-only stops after preflight. --no-recovery preserves all mandatory guards. --failure-demo injects a stale preflight observation and defaults to a single pickup. Use --mode, --grounding and --language to select explicit backends. The output directory contains initial and final RGB-D, detections, planned and measured TCP projections, tracking, aperture and force plots, structured JSON results and an event log. An event callback exposes the observations and outcomes to future consumers.

### Benchmark results

The benchmark covers 20 layouts across four environments with six command families per layout. The three principal settings share the same 120 cases. Controlled execution starts from matched fixture geometry, camera-derived execution starts from RGB-D detections and a structured task, and end-to-end execution starts from natural language and RGB-D. All three use camera and tactile feedback during execution.

| Setting | Cases | Runtime and independent completion | Independent success after motion | Confirmed grasp / attempted grasp |
| --- | ---: | ---: | ---: | ---: |
| Controlled | 120 | 8 | 16 | 16/16 |
| Camera-derived | 120 | 3 | 9 | 9/9 |
| End-to-end classical | 120 | 3 | 9 | 9/9 |
| Depth + CLIP | 48 | 0 | 1 | 1/1 |
| YOLO | 48 | 0 | 0 | 0/0 |
| Transformer language | 8 | 1 | 1 | 1/1 |

At least one paired pipeline demonstrated physical feasibility on 18 principal cases. Controlled execution completed 8/18 of these cases and independently succeeded on 16/18. Camera-derived and end-to-end execution each completed 3/18. Across the end-to-end classical cohort, Benchmark Lab completed 2/30 and Warehouse 1/30. Household and Office each completed 0/30. The three completions were two cubes and one cylinder.

Controlled retention was 15/16 and camera-derived and end-to-end retention were each 9/9. The respective release rates after a verified placement grasp were 9/9, 7/7 and 7/7. A released object still needs independent and runtime confirmation of the original goal. The evaluation recorded zero false success claims, zero unintended contact events under its contact criterion and zero motion after a plan invalidation. Sampled checks and the finite cohort limit what those counts establish.

Eleven paired fault cases completed 1/11 with recovery disabled and 3/11 with recovery enabled. Stale input and temporary dropout accounted for the two additional completions. Recovery was entered in nine trials and exhausted its retry budget in four. The exact diagnostic matched eight cases in each arm. The friction intervention did not induce slip. Persistent unknown depth and ambiguity were controlled scene challenges. The full report includes raw rows, environment and geometry breakdowns, timing, verification discrepancies, and the safety investigations. [Phase 8 benchmark](benchmarks/phase8.json)

### Results and Phase 9 boundary

`execution.json` separates the plan disposition, measured motion, runtime conditions, terminal outcome, and recovery attempts. `events.jsonl` records ordered state transitions and monitoring decisions. The benchmark adds independent fixture verification after execution. A plan-only run can produce a validated trajectory with zero executed samples.

Phase 9 will need to compose these single-object results, reobserve at each task boundary, and maintain reference identity and protected-object budgets across actions. It also needs explicit behavior for unknown outcomes and payload-held failures. Broader execution coverage and fewer final-verification misses remain open.

### Historical safety audits

The five Phase 7B classical discrepancies reproduced as target-finger contacts at approach or closure, with about 3.02–3.24 mm penetration in the true fixture replay. The execution profile adds 2 mm to modeled closure aperture and uses a bounded, force-limited tactile close. Independent replay validated 5/5 original and 12/12 fresh targeted proposals with the profile, compared with 0/5 and 10/12 under the Phase 7B profile. These tests address the reproduced contact discrepancy. Wider camera-world completeness remains unverified.

The Phase 7B 65/70 versus 69/70 result uses the same initial tree, search seed and extension budget. All four changes are the narrow fixture at scene seed 1103 and search seed 1106, repeated across four environments. The ten-waypoint raw path failed finer timed replay at a finger-obstacle collision. The four-waypoint shortcut passed both finer audits. Smoothing replaced a failing edge in an already found path. The prior benchmark remains preserved.

The original package transport remains conditional from both calibrated views, including during pickup and lift. Candidate and viewpoint changes did not establish coverage. Phase 8 withholds that execution. Household grasp-waypoint failures, mug and notebook limitations, and the original scanned-apple aperture constraint remain tracked. [Centralized issue tracker](docs/known_issues.md)

### Phase 8 stabilization

Matched replays identified final-view occlusion of the released target or a reference as a cause of physical successes ending in an unknown state. The executive now makes a bounded third calibrated observation from the opposite side when verification remains unknown, records conditions per final view, and withholds conflicting or ambiguous outcomes. A controlled external-load experiment independently produced grasp loss and verified a safe stop.

On the unchanged 120-case cohorts, jointly verified completion improved from 8 to 16 controlled cases and from 3 to 9 in both classical settings. Independent physical success stayed at 16/120 controlled and 9/120 in end-to-end classical. All 14 historical verification misses in the controlled and end-to-end settings completed on matched replay. A fresh 120-case classical holdout completed 14 tasks. The 25% end-to-end target remains unmet.

The Household audit traced 42 grasp-waypoint rejections to hand clearance against the blue bottle and three to IK. A raised central-band fallback recovered endpoint plans in all 15 controlled historical cases. Fresh camera localization remains mandatory before motion. Sorting-region decisions now keep either side of an uncertain boundary unknown, and a carrying stop records contact and observational evidence without authorizing any recovery motion.

~~~powershell
python -m examples.execution_demo --direct --environment benchmark --seed 1260 --command "Position the yellow block between the red and green blocks" --no-recovery --output-dir outputs/execution/stabilization-demo-between
python -m examples.execution_stabilization slip --output outputs/execution/stabilization-slip.json
~~~

The main remaining blockers are missing category observations, Household grasp coverage, package depth coverage and validated payload-held recovery. Multi-object orchestration should consume explicit unknown and hold states. [Failure analysis and reproduction](docs/execution_failure_analysis.md) · [Stabilization benchmark](benchmarks/phase8_stabilization.json) · [Known issues](docs/known_issues.md)

## Phase 10A datasets

The data preparation CLI generates calibrated synthetic RGB-D, imports bounded public detection and source-specific policy data, and collects fresh closed-loop Panda demonstrations. Reviewable language candidates, split protection, exports, and the offline validation workflow are documented in [dataset preparation](docs/dataset_preparation.md). [Measured results](benchmarks/phase10a.json) and [training plan](docs/training_plan.md).

## Phase 10B.1 detector checkpoint

The first supervised detector experiment is a manually executed, synthetic-only YOLO11n pilot. Compare the frozen validation results against classical, YOLO-World, and compatible COCO-pretrained labels before selecting a model. Keep the original Open Images subset evaluation-only. Trained model weights are required to exercise the opt-in runtime route. [GPU notebooks, package and evaluation commands](docs/detection_training.md)

### Trained detector checkpoint

The manually trained YOLO11n checkpoints have been recovered and evaluated under an explicit CPU backend. The full checkpoint was selected using the 315-image validation split before independent test evaluation. The [result report](docs/detection_training_results.md) contains the verified checkpoint path, reproduction commands, and the downstream safety and localization outcomes. Default perception remains classical.

### Supervised RGB-D stabilization

The [Phase 10B.1 stabilization audit](docs/perception_integration_stabilization.md) compares paired foreground masks, duplicate observations, raw-depth collision evidence, visual lift verification and the same historical execution tasks. The combined profile is experimental. Classical remains the default.
