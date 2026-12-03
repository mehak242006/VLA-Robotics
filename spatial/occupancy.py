"""Conservative tabletop raster from metric depth and fitted object geometry."""
from dataclasses import dataclass
import math

import numpy as np
from perception.shape_localizer import PLACEMENT_GEOMETRIES

from .contracts import Observation
from .geometry import Rect, Tabletop

UNKNOWN, FREE, OCCUPIED = 0, 1, 2


@dataclass(frozen=True)
class Occupancy:
    tabletop: Tabletop
    resolution_m: float
    cells: np.ndarray
    foreground: np.ndarray
    target_cells: dict[str, np.ndarray]

    def region(self, rect: Rect) -> tuple[slice, slice]:
        t = self.tabletop.bounds
        s = self.resolution_m
        def interval(lo: float, hi: float, origin: float, limit: int) -> slice:
            first = math.floor((lo-origin)/s)
            last = math.floor((hi-origin)/s)+1
            return slice(min(limit, max(0, first)), min(limit, max(0, last)))
        return (interval(rect.xmin, rect.xmax, t.xmin, self.cells.shape[0]),
                interval(rect.ymin, rect.ymax, t.ymin, self.cells.shape[1]))

    def classify(self, rect: Rect, vacate: str | None = None) -> str:
        if not self.tabletop.bounds.contains(rect):
            return "outside_tabletop"
        region = self.region(rect)
        cells = self.cells[region]
        occupied = cells == OCCUPIED
        if vacate in self.target_cells:
            owned = self.target_cells[vacate][region]
            occupied = occupied & (self.foreground[region] > owned)
            if np.any(occupied):
                return "occupied"
            if np.any((cells != FREE) & (owned == 0)):
                return "unknown_occupancy"
            return "observed_free_after_target_vacates"
        if np.any(occupied):
            return "occupied"
        if np.any(cells != FREE):
            return "unknown_occupancy"
        return "observed_free"

    def has_foreground(self, rect: Rect, vacate: str | None = None) -> bool:
        """Check depth obstacles, excluding returns confidently assigned to the moving target."""
        region = self.region(rect)
        totals = self.foreground[region]
        owner = self.target_cells.get(vacate) if vacate is not None else None
        return bool(np.any(totals > (0 if owner is None else owner[region])))


def from_depth(obs: Observation, table: Tabletop, objects: tuple, cfg: dict) -> Occupancy:
    """Rasterize table depths and foreground returns independently of detections."""
    f = obs.rgbd
    tolerance = cfg["table_tolerance_m"]
    x0, y0, x1, y1 = table.bounds.xmin, table.bounds.ymin, table.bounds.xmax, table.bounds.ymax
    res = cfg["resolution_m"]
    shape = math.ceil((x1-x0)/res), math.ceil((y1-y0)/res)
    v, u = np.nonzero(f.calibration.valid_depth(f.depth_m))
    optical = f.calibration.back_project_pixels(np.column_stack((u, v)), f.depth_m[v, u])
    world = f.calibration.camera_to_world_points(optical)
    x, y, z = world.T
    valid = (x >= x0) & (x < x1) & (y >= y0) & (y < y1)
    x, y, z, u, v = (a[valid] for a in (x, y, z, u, v))
    ix, iy = np.floor((x-x0)/res).astype(int), np.floor((y-y0)/res).astype(int)
    indices = np.ravel_multi_index((ix, iy), shape)
    floor = abs(z-table.height_m) <= tolerance
    foreground = z > table.height_m + tolerance
    n = math.prod(shape)
    returns = np.bincount(indices[floor], minlength=n).reshape(shape)
    above = np.bincount(indices[foreground], minlength=n).reshape(shape)
    cells = np.where(above > 0, OCCUPIED, np.where(returns >= cfg["min_table_samples"], FREE, UNKNOWN))
    owners = {}
    for o in objects:
        if not o.world or not o.dimensions or o.geometry not in PLACEMENT_GEOMETRIES or o.detection.mask is None:
            continue
        a, b, c, d = o.detection.bbox
        rect = Rect.centered(o.world, o.dimensions)
        mask = (foreground & (u >= a) & (u < c) & (v >= b) & (v < d)
                & (x >= rect.xmin) & (x <= rect.xmax) & (y >= rect.ymin) & (y <= rect.ymax)
                & (z <= o.world[2]+o.dimensions[2]/2+tolerance))
        select = np.flatnonzero(mask)
        select = select[o.detection.mask[v[select]-b, u[select]-a]]
        owners[o.observation_id] = np.bincount(indices[select], minlength=n).reshape(shape)
    return Occupancy(table, res, cells, above, owners)
