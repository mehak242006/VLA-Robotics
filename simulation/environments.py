"""Asset and scene manifests. Asset truth is reserved for setup and evaluation."""
from dataclasses import asdict, dataclass
from functools import lru_cache
import json
import math
from pathlib import Path
import random
import tomllib

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Asset:
    identifier: str
    category: str
    shape: str
    dimensions_m: tuple[float, float, float]
    original_dimensions_m: tuple[float, float, float]
    scale: tuple[float, float, float]
    kilograms: float
    friction: float
    rgba: tuple[float, float, float, float]
    cohort: str
    provenance: str
    source: str
    attribution: str
    license: str
    visual_mesh: str | None
    collision_geometry: str
    limitations: str

    def mesh_path(self, root: Path = ROOT) -> Path | None:
        if self.visual_mesh is None:
            return None
        path = (root / self.visual_mesh).resolve()
        if not path.is_relative_to(root.resolve()) or not path.is_file():
            raise FileNotFoundError(f"Missing visual mesh for {self.identifier}: {path}")
        return path

    def grasp_metadata(self, aperture_m: float) -> dict:
        """Report a static aperture screen for a possible side approach."""
        width = min(self.dimensions_m[:2])
        return {"nominal_min_side_m":width, "aperture_m":aperture_m,
                "aperture_compatible":width+.006<=aperture_m,
                "approach":"side envelope; upright support assumed",
                "conditions":"TCP alignment, contact, force, tipping and reach remain unverified"}


@lru_cache(maxsize=1)
def assets() -> dict[str, Asset]:
    rows = json.loads((ROOT/"assets/phase6c_manifest.json").read_text())["objects"]
    result = {}
    for row in rows:
        for name in ("dimensions_m","original_dimensions_m","scale","rgba"):
            row[name] = tuple(row[name])
        a = Asset(**row)
        if (a.identifier in result or a.shape not in {"sphere","mug","bottle","box","notebook","cylinder","mesh"}
                or any(len(v)!=3 or any(not math.isfinite(x) or x<=0 for x in v)
                       for v in (a.dimensions_m,a.original_dimensions_m,a.scale))
                or not (.005<=a.kilograms<=2 and 0<a.friction<=2)
                or len(a.rgba)!=4 or not all(0<=v<=1 for v in a.rgba)
                or a.cohort not in {"familiar","held_out"}
                or not all((a.category,a.source,a.attribution,a.license,a.collision_geometry,a.provenance))):
            raise ValueError(f"Invalid asset metadata: {a.identifier}")
        if a.shape=="mesh" and not a.visual_mesh:
            raise ValueError(f"Mesh path missing for {a.identifier}")
        a.mesh_path()
        result[a.identifier] = a
    return result


@dataclass(frozen=True)
class SceneSpec:
    identifier: str
    display_name: str
    description: str
    inventory: tuple[tuple[str, tuple[float,float]], ...]
    examples: tuple[str, ...]
    regions: tuple[tuple[str, tuple[float,float,float,float]], ...]
    position_jitter_m: float
    camera_overrides: tuple[tuple[str, tuple], ...]

    def positions(self, rng: random.Random):
        """Draw reproducible XY jitter. Separation is checked during scene construction."""
        for asset,(x,y) in self.inventory:
            yield assets()[asset], (x+rng.uniform(-self.position_jitter_m,self.position_jitter_m),
                                    y+rng.uniform(-self.position_jitter_m,self.position_jitter_m))


@lru_cache(maxsize=1)
def _specs() -> dict[str, SceneSpec]:
    configs = json.loads((ROOT/"configs/environments.json").read_text())
    result = {}
    for key, cfg in configs.items():
        inventory = tuple((p["asset"],tuple(p["xy"])) for p in cfg["inventory"])
        regions = tuple((n,tuple(v)) for n,v in cfg["regions"].items())
        names = [n for n,_ in inventory]
        if len(names)!=len(set(names)) or any(name not in assets() for name in names):
            raise ValueError(f"Invalid scene inventory: {key}")
        if any(len(v)!=4 or v[0]>=v[2] or v[1]>=v[3] for _,v in regions):
            raise ValueError(f"Invalid region rectangle: {key}")
        result[key] = SceneSpec(key,cfg["display_name"],cfg["description"],inventory,tuple(cfg["examples"]),
                                regions,cfg["position_jitter_m"],
                                tuple((name,tuple(value)) for name,value in cfg["camera_overrides"].items()))
    return result


def environment_spec(identifier: str) -> SceneSpec:
    try:
        return _specs()[identifier]
    except KeyError as exc:
        raise ValueError(f"Unknown environment: {identifier}") from exc


def list_environments() -> tuple[str, ...]:
    return tuple(_specs())


def environment_metadata(identifier: str, *, config: dict | None = None, seed: int | None = None) -> dict:
    """Serializable inventory and capabilities, available without opening a physics client."""
    scene = environment_spec(identifier)
    if config is None:
        config = tomllib.loads((ROOT/"configs/simulation.toml").read_text())
        config["rgbd_camera"].update(dict(scene.camera_overrides))
    spec = asdict(scene)
    aperture = config["robot"]["gripper_opening_width"]
    spec["inventory"] = [{**asdict(assets()[key]),"grasp_metadata":assets()[key].grasp_metadata(aperture)}
                         for key,_ in scene.inventory]
    if identifier=="benchmark":
        from .objects import BLOCK_COLORS
        size = config["blocks"]["size"]
        spec["inventory"] = [{"identifier":color,"category":"cube","dimensions_m":[size]*3}
                             for color in BLOCK_COLORS]
    return {**spec,"seed":config["blocks"]["seed"] if seed is None else seed,
            "table":config["table"],"workspace":{k:config["cartesian"][k] for k in ("workspace_min","workspace_max")},
            "rgbd_camera":config["rgbd_camera"],
            "capabilities":{"observation":True,"tabletop_goals":True,"geometry_aware_grasp":False,"stacking":False}}


def create_environment(identifier: str = "benchmark", **options):
    """Factory with the same seed, GUI and config arguments as the legacy constructor."""
    from .environment import SimulationEnvironment
    return SimulationEnvironment(environment=identifier, **options)
