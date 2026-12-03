"""Manage one PyBullet client and its Panda tabletop scene."""

import random
import tomllib
from pathlib import Path
from types import TracebackType
from typing import Self

import pybullet as bullet
import pybullet_data

from .cartesian import CartesianController
from .assets import spawn, validate_placement
from .environments import environment_metadata, environment_spec
from .grasp import GraspController
from .objects import BLOCK_COLORS, create_box
from .placement import PickPlaceController
from .robot import PandaRobot


DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "simulation.toml"


class SimulationEnvironment:
    """Own a simulation client and rebuild a reproducible scene on reset."""

    def __init__(
        self,
        *,
        gui: bool = False,
        config_path: str | Path = DEFAULT_CONFIG,
        seed: int | None = None,
        environment: str = "benchmark",
    ) -> None:
        self.spec = environment_spec(environment)
        with Path(config_path).open("rb") as config_file:
            self.config = tomllib.load(config_file)
        if Path(config_path).resolve() != DEFAULT_CONFIG:
            with DEFAULT_CONFIG.open("rb") as config_file:
                defaults = tomllib.load(config_file)
            # Older scene files use their initial pose and opening as defaults.
            overrides = self.config["robot"]
            robot_defaults = defaults["robot"]
            robot_defaults.pop("home_positions")
            robot_defaults.pop("gripper_opening_width")
            self.config["robot"] = robot_defaults | overrides
            self.config["cartesian"] = defaults["cartesian"] | self.config.get("cartesian", {})
            self.config["grasp"] = defaults["grasp"] | self.config.get("grasp", {})
            self.config["placement"] = defaults["placement"] | self.config.get("placement", {})
            self.config["blocks"] = defaults["blocks"] | self.config["blocks"]
            self.config["rgbd_camera"] = defaults["rgbd_camera"] | self.config.get("rgbd_camera", {})
        self.config["rgbd_camera"].update(dict(self.spec.camera_overrides))
        if self.spec.regions:
            self.config["semantic_regions"] = dict(self.spec.regions)
        self.time_step: float = self.config["physics"]["time_step"]
        self.seed = self.config["blocks"]["seed"] if seed is None else seed
        self.gui = gui
        self.client_id = bullet.connect(bullet.GUI if gui else bullet.DIRECT)
        if self.client_id < 0:
            raise RuntimeError("Could not connect to PyBullet")
        self._closed = False
        try:
            self.reset()
        except BaseException:
            self.close()
            raise

    @property
    def is_connected(self) -> bool:
        """Return whether this environment still owns a live client."""
        return not self._closed and bool(bullet.isConnected(self.client_id))

    def reset(self, *, seed: int | None = None) -> None:
        """Rebuild the world, optionally replacing the seed used for resets."""
        if not self.is_connected:
            raise RuntimeError("Simulation is closed")
        if seed is not None:
            self.seed = seed
        rng = random.Random(self.seed)
        client = self.client_id
        physics = self.config["physics"]
        bullet.resetSimulation(physicsClientId=client)
        self._steps = 0
        bullet.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=client)
        bullet.setGravity(*physics["gravity"], physicsClientId=client)
        bullet.setPhysicsEngineParameter(
            fixedTimeStep=self.time_step,
            numSolverIterations=physics["solver_iterations"],
            deterministicOverlappingPairs=1,
            physicsClientId=client,
        )
        bullet.setRealTimeSimulation(0, physicsClientId=client)
        self.plane_id = bullet.loadURDF("plane.urdf", physicsClientId=client)

        table = self.config["table"]
        width, depth, self.table_height = table["size"]
        table_x, table_y = table["center_xy"]
        self.table_id = create_box(
            client, (width, depth, self.table_height),
            (table_x, table_y, self.table_height / 2), (0.48, 0.34, 0.23, 1.0), 0.0,
        )
        robot = self.config["robot"]
        base_x, base_y = robot["base_xy"]
        base_position = (base_x, base_y, self.table_height)
        self.robot = PandaRobot(self, base_position, robot)
        self.robot_id = self.robot.body_id
        self.cartesian = CartesianController(
            self.robot, client, base_position, self.config["cartesian"]
        )
        self.grasp = GraspController(self)
        self.pick_place = PickPlaceController(self)

        blocks = self.config["blocks"]
        size = blocks["size"]
        jitter = blocks["position_jitter"]
        spawn_z = self.table_height + size / 2 + blocks["drop_height"]
        self.block_ids: dict[str, int] = {}
        self.asset_ids: dict[str, int] = {}
        for color, rgba in (BLOCK_COLORS.items() if self.spec.identifier == "benchmark" else ()):
            x, y = blocks["positions"][color]
            spawn_xy = (x + rng.uniform(-jitter, jitter), y + rng.uniform(-jitter, jitter))
            self.block_ids[color] = create_box(
                client, (size, size, size), (*spawn_xy, spawn_z), rgba, blocks["mass"],
            )
            bullet.changeDynamics(
                self.block_ids[color], -1,
                lateralFriction=blocks["lateral_friction"],
                spinningFriction=blocks["spinning_friction"],
                rollingFriction=blocks["rolling_friction"],
                physicsClientId=client,
            )

        placements = tuple(self.spec.positions(rng))
        validate_placement(self.config, placements)
        for asset, xy in placements:
            self.asset_ids[asset.identifier] = spawn(client, asset, xy, self.table_height)
        for _, (x0,y0,x1,y1) in self.spec.regions:
            half = ((x1-x0)/2,(y1-y0)/2,.00025)
            visual = bullet.createVisualShape(bullet.GEOM_BOX, halfExtents=half,
                                             rgbaColor=(.29,.44,.42,1), physicsClientId=client)
            bullet.createMultiBody(baseMass=0, baseVisualShapeIndex=visual,
                                   basePosition=((x0+x1)/2,(y0+y1)/2,self.table_height+.0004),
                                   physicsClientId=client)

        if self.gui:
            camera = self.config["camera"]
            bullet.configureDebugVisualizer(bullet.COV_ENABLE_GUI, 0, physicsClientId=client)
            bullet.resetDebugVisualizerCamera(
                camera["distance"], camera["yaw"], camera["pitch"], camera["target"],
                physicsClientId=client,
            )

    def step(self, steps: int = 1) -> None:
        """Advance physics by a fixed number of time steps."""
        if steps < 0:
            raise ValueError("steps must be nonnegative")
        if not self.is_connected:
            raise RuntimeError("Simulation is closed")
        for _ in range(steps):
            bullet.stepSimulation(physicsClientId=self.client_id)
            self._steps += 1

    def metadata(self) -> dict:
        """Return static configuration without exposing observed or true poses."""
        return environment_metadata(self.spec.identifier,config=self.config,seed=self.seed)

    @property
    def simulation_time(self) -> float:
        """Return the simulated seconds elapsed since the last scene reset."""
        return self._steps * self.time_step

    def close(self) -> None:
        """Disconnect this client. Repeated calls are safe."""
        if self.is_connected:
            bullet.disconnect(physicsClientId=self.client_id)
        self._closed = True

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()
