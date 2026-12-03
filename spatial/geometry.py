"""Tabletop geometry primitives and configuration."""
from dataclasses import dataclass
from pathlib import Path
import math
import tomllib

from grounding.frames import Point3


@dataclass(frozen=True)
class Rect:
    xmin: float
    ymin: float
    xmax: float
    ymax: float

    @classmethod
    def centered(cls, point: Point3, dims: Point3) -> "Rect":
        x, y, _ = point
        dx, dy, _ = dims
        return cls(x-dx/2, y-dy/2, x+dx/2, y+dy/2)

    def inflate(self, margin: float) -> "Rect":
        return Rect(self.xmin-margin, self.ymin-margin, self.xmax+margin, self.ymax+margin)

    def contains(self, other: "Rect") -> bool:
        return (self.xmin <= other.xmin <= other.xmax <= self.xmax
                and self.ymin <= other.ymin <= other.ymax <= self.ymax)

    def gap(self, other: "Rect") -> float:
        return math.hypot(max(self.xmin-other.xmax, other.xmin-self.xmax, 0),
                          max(self.ymin-other.ymax, other.ymin-self.ymax, 0))

    def overlaps(self, other: "Rect") -> bool:
        return (max(self.xmin, other.xmin) <= min(self.xmax, other.xmax)
                and max(self.ymin, other.ymin) <= min(self.ymax, other.ymax))


@dataclass(frozen=True)
class Tabletop:
    bounds: Rect
    height_m: float
    workspace_xy: Rect
    regions: tuple[tuple[str, Rect], ...] = ()

    @classmethod
    def from_config(cls, config: dict) -> "Tabletop":
        table = config["table"]
        x, y = table["center_xy"]
        w, d, h = table["size"]
        lo, hi = config["cartesian"]["workspace_min"], config["cartesian"]["workspace_max"]
        bounds = Rect(x-w/2, y-d/2, x+w/2, y+d/2)
        regions = tuple((name, Rect(*extent)) for name, extent in config.get("semantic_regions", {}).items())
        if any(not bounds.contains(region) for _,region in regions):
            raise ValueError("Semantic region extends beyond the calibrated tabletop")
        return cls(bounds,h,Rect(lo[0], lo[1], hi[0], hi[1]),regions)


def settings() -> dict:
    return tomllib.loads((Path(__file__).resolve().parents[1] / "configs/spatial.toml").read_text())
