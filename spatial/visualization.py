"""Camera and tabletop exports. Prospective poses are drawn as outlines."""
from dataclasses import asdict
import json
from pathlib import Path

import cv2
import numpy as np

from perception.visualization import annotate, save_png
from .contracts import Observation
from .geometry import settings
from .occupancy import Occupancy
from .reasoner import Report
from .scene_graph import SceneGraph

ROLE = {"target": (75, 245, 95), "reference": (60, 205, 245), "protected": (245, 110, 210)}
FONT = cv2.FONT_HERSHEY_SIMPLEX


def export(path: Path, obs: Observation, objects: tuple, graph: SceneGraph | None,
           occupancy: Occupancy | None, report: Report, backends: dict) -> None:
    path.mkdir(parents=True, exist_ok=True)
    def dump(name, value):
        (path/name).write_text(json.dumps(value, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    dump("spatial_reasoning.json", {"backends": backends, **asdict(report)})
    dump("scene_graph.json", {**asdict(graph), "observation": obs.metadata()} if graph else None)
    if graph is None or occupancy is None:
        return
    roles = {role.observation_id: role.kind for role in graph.roles}
    labels = [f"{o.observation_id} {o.color or '?'} {roles.get(o.observation_id,'other')}" for o in objects]
    save_png(path/"annotated_rgb.png", annotate(obs.rgbd.rgb, [o.detection for o in objects], labels=labels,
                                               outlines=[ROLE.get(roles.get(o.observation_id)) for o in objects]))
    table = graph.tabletop.bounds
    width, height = 720, 630
    scale = min((width-90)/(table.ymax-table.ymin), (height-140)/(table.xmax-table.xmin))
    left = (width-(table.ymax-table.ymin)*scale)/2
    def pixel(x, y):
        return round(left+(table.ymax-y)*scale), round(30+(table.xmax-x)*scale)
    def outline(canvas, rect, color, thickness=1):
        cv2.rectangle(canvas, pixel(rect.xmax, rect.ymax), pixel(rect.xmin, rect.ymin), color, thickness)

    palette = np.array(((65, 68, 76), (215, 219, 223), (145, 81, 64)), dtype=np.uint8)
    view = np.full((height, width, 3), 26, dtype=np.uint8)
    ul, lr = pixel(table.xmax, table.ymax), pixel(table.xmin, table.ymin)
    raster = palette[occupancy.cells[::-1, ::-1]]
    view[ul[1]:lr[1], ul[0]:lr[0]] = cv2.resize(raster, (lr[0]-ul[0], lr[1]-ul[1]),
                                                 interpolation=cv2.INTER_NEAREST)
    outline(view, graph.tabletop.workspace_xy, (80, 80, 100))
    for name, region in graph.tabletop.regions:
        outline(view,region,(56,125,112),2)
        x,y = pixel(region.xmax,region.ymax)
        cv2.putText(view,name,(x+4,y+15),FONT,.41,(20,65,59),1,cv2.LINE_AA)
    network = view.copy()
    centers = {}
    protected_margin = settings()["cell"]["protected_margin_m"]
    for node in graph.nodes:
        if node.footprint is None or node.world_pose is None:
            continue
        point = pixel(*node.world_pose.position_m[:2])
        centers[node.observation_id] = point
        color = ROLE.get(roles.get(node.observation_id), (230, 230, 230))
        outline(view, node.footprint, color, 2)
        outline(view, node.footprint.inflate(node.world_pose.uncertainty_m or 0), color)
        if any(role.observation_id == node.observation_id and role.kind == "protected" for role in graph.roles):
            outline(view, node.footprint.inflate(protected_margin+(node.world_pose.uncertainty_m or 0)), ROLE["protected"])
        cv2.circle(network, point, 6, color, -1)
        label = f"{node.color or '?'} #{node.observation_id.rsplit('-',1)[-1]}"
        for canvas in (view, network):
            text_origin = (point[0]+8, point[1]-6)
            cv2.putText(canvas, label, text_origin, FONT, .45, (24, 27, 30), 3, cv2.LINE_AA)
            cv2.putText(canvas, label, text_origin, FONT, .45, (255, 255, 255), 1, cv2.LINE_AA)
    for edge in graph.edges:
        if edge.status != "true" or edge.kind not in {"left of", "in front of", "near"}:
            continue
        a, b = centers.get(edge.subject), centers.get(edge.references[0])
        if a and b and (edge.kind != "near" or edge.subject < edge.references[0]):
            color = {"left of": (100, 165, 245), "in front of": (250, 192, 95), "near": (130, 199, 130)}[edge.kind]
            cv2.arrowedLine(network, a, b, color, 1, tipLength=.13)
    for step in report.steps:
        for c in reversed(step.candidates):
            outline(view, c.footprint, (55, 195, 205) if not c.reasons else (245, 115, 80))
        if step.selected:
            outline(view, step.selected.footprint, (255, 230, 60), 3)
    origin = pixel(*obs.base.origin[:2])
    for direction, label in (((.11,0,0), "+X forward"), ((0,.11,0), "+Y left")):
        end = pixel(*obs.base.to_world(direction)[:2])
        cv2.arrowedLine(view, origin, end, (20, 35, 65), 2, tipLength=.2)
        cv2.putText(view, label, end, FONT, .38, (20, 35, 65), 1)
    for i, line in enumerate(("Light gray free | dark gray unknown | brown depth obstacle",
                              "Green target | cyan reference | pink protected | outer line uncertainty",
                              "Proposal outlines  teal valid | orange rejected | yellow selected")):
        cv2.putText(view, line, (24, height-62+20*i), FONT, .49, (245, 245, 245), 1)
    cv2.putText(network, "Arrows  blue left of | amber in front of | green near",
                (24, height-32), FONT, .52, (245, 245, 245), 1)
    save_png(path/"top_down.png", view)
    save_png(path/"scene_graph.png", network)
