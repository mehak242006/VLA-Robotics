"""Phase 6B controlled, camera-derived and end-to-end evaluation."""
from collections import Counter
from dataclasses import dataclass, replace
import itertools
import json
import math
from pathlib import Path
import random
from statistics import mean, median
from time import perf_counter_ns

import numpy as np
import pybullet as bullet

from grounding.grounder import Grounder
from grounding.scene_objects import SceneObject, observe
from grounding.semantic_matcher import ClipMatcher
from language.baseline_decomposer import BaselineDecomposer
from language.decomposer import AtomicStep, build_task
from language.validation import validate
from perception import CameraConfig, RGBDCamera
from perception.detector import Detection
from simulation import SimulationEnvironment
from simulation.objects import BLOCK_COLORS, create_box
from spatial.contracts import Observation
from spatial.geometry import Tabletop, settings
from spatial.occupancy import Occupancy
from spatial.reasoner import solve
from .grounding_demo import base_frame, perception
from .grounding_evaluation import associate
from .neural_evaluation import references
from .neural_scenes import SceneObject as Fixture


@dataclass(frozen=True)
class Case:
    family: str
    text: str
    target: str
    kind: str
    refs: tuple[str, ...] = ()
    protected: str | None = None
    expected: str = "placement"
    delta: tuple[float, float] | None = None


CASES = (
    Case("right", "Move the blue block to the right of the green cube", "blue", "right of", ("green",)),
    Case("left", "Move the red cube to the left of the yellow cube", "red", "left of", ("yellow",)),
    Case("front", "Place the yellow cube in front of the red cube", "yellow", "in front of", ("red",)),
    Case("behind", "Move the green block behind the blue cube", "green", "behind", ("blue",)),
    Case("near", "Place the green cube near the yellow cube", "green", "near", ("yellow",)),
    Case("protected", "Move the blue cube beside the green cube without disturbing the red cube",
         "blue", "next to", ("green",), "red"),
    Case("between", "Place the yellow cube between the red and green cubes", "yellow", "between", ("red", "green")),
    Case("displacement", "Move the blue cube 8 cm right", "blue", "displacement", delta=(0., -.08)),
    Case("boundary", "Move the yellow cube 70 cm forward", "yellow", "displacement", expected="infeasible", delta=(.70, 0.)),
    Case("occupied", "Move the red cube 28 cm forward", "red", "displacement", delta=(.28, 0.)),
    Case("already", "Move the blue cube to the left of the red cube", "blue", "left of", ("red",)),
    Case("missing", "Move the blue cube behind the purple cube", "blue", "behind", ("purple",), expected="missing_reference"),
    Case("stacking", "Place the blue cube on top of the green cube", "blue", "on top of", ("green",), expected="unsupported_elevated_placement"),
    Case("dynamic", "Move the blue block to the right of the green cube, then move the red block behind the blue block",
         "blue", "right of", ("green",), expected="dynamic"),
    Case("group", "Move the red and blue blocks beside the green cube", "red", "next to", ("green",), expected="requires_group_planning"),
    Case("ambiguous", "Move the cube behind the green cube", "", "behind", ("green",), expected="ambiguous_grounding"),
    Case("contradiction", "Move the red cube beside the green cube without moving the red cube",
         "red", "next to", ("green",), "red", expected="contradiction"),
    Case("conversational", "Could you put the yellow cube close to the green cube for me?",
         "yellow", "near", ("green",)),
    Case("no_destination", "Lift the green cube without moving the red cube", "green", "", protected="red",
         expected="missing_destination"),
    Case("uncertain_geometry", "Move the orange cylinder beside the green cube", "orange", "next to", ("green",),
         expected="unsupported_geometry"),
)
DEVELOPMENT = (42, 43)
REGRESSION_LAYOUTS = tuple(range(700, 710))
HELD_OUT = tuple(range(710, 720))


def authored_task(case: Case):
    """Create independently specified slots without parsing the evaluated sentence."""
    def atom(action, target, kind, refs, direction="", distance=""):
        data = dict(action=action, target="object", relationship=kind, direction=direction,
                    distance=distance, references=";".join(f"{ref} cube" for ref in refs))
        return AtomicStep(validate(case.text, data), target)
    target = ("red and blue cubes" if case.family == "group" else "orange cylinder"
              if case.family == "uncertain_geometry" else f"{case.target} cube".strip())
    if case.delta:
        direction = "right" if case.delta[1] else "forward"
        distance = f"{abs(case.delta[0] or case.delta[1])*100:.0f} cm"
        atoms = (atom("move", target, "", (), direction, distance),)
    else:
        atoms = (atom("lift" if case.family == "no_destination" else "move", target, case.kind, case.refs),)
    if case.family == "dynamic":
        atoms += (atom("move", "red cube", "behind", ("blue",)),)
    constraints = (f"without moving the {case.protected} cube",) if case.protected else ()
    return build_task(case.text, atoms, global_constraints=constraints)


def fixture(scene, seed):
    """Create varied controlled geometry. Object state stays in evaluation code."""
    for body in scene.block_ids.values():
        bullet.removeBody(body, physicsClientId=scene.client_id)
    rng = random.Random(seed)
    anchors = {"red": (-.09,-.18), "green": (.25,-.18), "blue": (-.06,.20),
               "yellow": (.25,.20), "orange": (.06,-.34)}
    truth, sizes = [], {}
    for color, (x, y) in anchors.items():
        side = rng.uniform(.04, .065)
        position = (x+rng.uniform(-.065,.065), y+rng.uniform(-.05,.05), scene.table_height+side/2)
        if color == "orange":
            shape = bullet.createCollisionShape(bullet.GEOM_CYLINDER, radius=side/2, height=side,
                                                physicsClientId=scene.client_id)
            visual = bullet.createVisualShape(bullet.GEOM_CYLINDER, radius=side/2, length=side,
                                              rgbaColor=(.92,.41,.04,1), physicsClientId=scene.client_id)
            body = bullet.createMultiBody(.04, shape, visual, position, physicsClientId=scene.client_id)
        else:
            body = create_box(scene.client_id, (side,)*3, position, BLOCK_COLORS[color], .04)
        truth.append(Fixture(body, "cylinder" if color=="orange" else "cube", color))
        sizes[color] = side
    scene.step(180)
    centers = {o.color: tuple(bullet.getBasePositionAndOrientation(o.body, physicsClientId=scene.client_id)[0])
               for o in truth}
    return tuple(truth), sizes, centers


def independent_checks(position, case, centers, sizes, table, *, current=False):
    """Independent oracle using fixture dimensions, measured geometry and direct inequalities."""
    x, y, z = position
    a = sizes[case.target]/2
    tol = .003
    bounds = table.bounds
    ws = table.workspace_xy
    if min(x-a-bounds.xmin, bounds.xmax-x-a, y-a-bounds.ymin, bounds.ymax-y-a) < -tol:
        return "tabletop"
    if min(x-a-ws.xmin, ws.xmax-x-a, y-a-ws.ymin, ws.ymax-y-a) < -tol:
        return "workspace"
    if abs(z-(table.height_m+a)) > .006:
        return "height"
    for color, (cx, cy, _) in centers.items():
        if color == case.target:
            continue
        extent = a+sizes[color]/2
        gx, gy = abs(x-cx)-extent, abs(y-cy)-extent
        gap = math.hypot(max(0,gx), max(0,gy))
        clearance = .025 if color == case.protected else .020 if color in case.refs else .008
        if gap+tol < clearance:
            return "protected" if color == case.protected else f"object_clearance:{color}"
    if case.delta:
        start = centers[case.target]
        return None if math.hypot(x-start[0]-case.delta[0], y-start[1]-case.delta[1]) <= .006 else "distance"
    (rx, ry, _), *other = [centers[c] for c in case.refs]
    span = a+sizes[case.refs[0]]/2
    offsets = {"right of": ry-y, "left of": y-ry, "in front of": x-rx, "behind": rx-x}
    if case.kind in offsets and offsets[case.kind] < span + .020-tol:
        return "direction"
    if case.kind in {"near", "next to"}:
        limit = .15 if case.kind == "near" else .075
        if math.hypot(max(0,abs(x-rx)-span),max(0,abs(y-ry)-span)) > limit+tol:
            return "distance"
    if case.kind == "between":
        ux, uy = other[0][0]-rx, other[0][1]-ry
        length = math.hypot(ux, uy)
        if length <= 0:
            return "between"
        s = ((x-rx)*ux+(y-ry)*uy)/length
        offset = abs((x-rx)*uy-(y-ry)*ux)/length
        radius = a*(abs(ux)+abs(uy))/length
        if not radius-tol <= s <= length-radius+tol or offset > .030+tol:
            return "between"
    return None


def independently_feasible(case, centers, sizes, table):
    if case.expected not in {"placement", "dynamic", "infeasible"}:
        return False
    start = centers[case.target]
    z = table.height_m+sizes[case.target]/2
    points = ((start[0]+case.delta[0], start[1]+case.delta[1]),) if case.delta else itertools.product(
        np.arange(table.workspace_xy.xmin, table.workspace_xy.xmax, .01),
        np.arange(table.workspace_xy.ymin, table.workspace_xy.ymax, .01))
    return any(independent_checks((x,y,z),case,centers,sizes,table) is None for x,y in points)


def edge_stats(graph, assoc, centers, sizes):
    """Score binary truth over all fixture pairs, with absent nodes counted as unknown."""
    actual = {(assoc.get(e.subject), assoc.get(e.references[0]), e.kind): e.status
              for e in graph.edges if len(e.references)==1 and e.subject in assoc and e.references[0] in assoc}
    stats = {}
    for a,b in itertools.permutations(centers,2):
        x,y,z = (p-q for p,q in zip(centers[a], centers[b]))
        radii = (sizes[a]+sizes[b])/2
        gap = math.hypot(max(0,abs(x)-radii),max(0,abs(y)-radii))
        facts = {"left of": y>.015, "right of": y<-.015, "in front of": x>.015, "behind": x<-.015,
                 "above": z>.015, "below": z<-.015, "near": gap<.15, "far": gap>.30,
                 "next to": 0<gap<.075, "aligned with": min(abs(x),abs(y))<.025,
                 "footprint overlap": max(abs(x),abs(y))<radii}
        for kind, truth in facts.items():
            pred = actual.get((a,b,kind), "unknown")
            counter = stats.setdefault(kind, Counter())
            counter["total"] += 1
            counter["correct"] += pred == ("true" if truth else "false")
            counter["unknown"] += pred == "unknown"
            counter["tp"] += pred == "true" and truth
            counter["fp"] += pred == "true" and not truth
            counter["fn"] += pred != "true" and truth
    return stats


def occupancy_stats(occupancy, centers, sizes):
    """Compare sampled cell centers to independent fixture geometry."""
    stats = Counter()
    t = occupancy.tabletop.bounds
    for i in range(2, occupancy.cells.shape[0]-2, 4):
        for j in range(2, occupancy.cells.shape[1]-2, 4):
            x = t.xmin + (i+.5)*occupancy.resolution_m
            y = t.ymin + (j+.5)*occupancy.resolution_m
            inside = any(abs(x-p[0]) < sizes[key]/2 and abs(y-p[1]) < sizes[key]/2 for key,p in centers.items())
            # The oracle describes physical area, while unknown records lack of visibility.
            predicted = int(occupancy.cells[i,j])
            stats["total"] += 1
            stats["unknown"] += predicted == 0
            stats["correct_known"] += predicted == (2 if inside else 1)
            stats["occupied_total"] += inside
            stats["occupied_correct"] += inside and predicted == 2
    return stats


def trial(case, seed, setting, graph, report, mapping, centers, sizes, table, feasible, pipeline_ms, grounding_status, language_status):
    step = report.steps[0] if report.steps else None
    accepted = [c for c in step.candidates if c.status == "geometrically_valid"] if step else []
    issues = [independent_checks(c.world_pose.position_m, case, centers, sizes, table)
              for c in accepted] if case.expected in {"placement", "dynamic", "infeasible"} else ["unsupported"]*len(accepted)
    valid = sum(issue is None for issue in issues)
    target = tuple(mapping.get(i, "?") for i in step.goal.targets) if step else ()
    refs = tuple(mapping.get(i,"?") for i in step.goal.references) if step else ()
    protected = tuple(mapping.get(i,"?") for i in step.goal.protected) if step else ()
    intended_target = ("red","blue") if case.family == "group" else (case.target,) if case.target else ()
    goal_correct = bool(step and step.goal.relation == (case.kind or None) and set(target) == set(intended_target)
                        and refs == case.refs and protected == ((case.protected,) if case.protected else ()))
    dependency = bool(len(report.steps)>1 and report.steps[1].fresh_observation_required
                      and not report.steps[1].candidates) if case.expected=="dynamic" else None
    status = step.status if step else report.status
    success = (bool(step and goal_correct and ((step.selected and valid and issues[0] is None)
               or (step.satisfaction=="satisfied" and independent_checks(centers[case.target],case,centers,sizes,table) is None)))
               if feasible else not accepted)
    if case.expected == "dynamic":
        success = success and bool(dependency)
    elif case.expected == "contradiction":
        success = status in {"contradictory_constraints","contradictory_goal"}
    elif case.expected not in {"placement","infeasible"}:
        success = status == case.expected and not accepted
    errors = []
    if not success:
        if language_status != "success":
            errors.append("language:"+language_status)
        if grounding_status != "success":
            errors.append("grounding:"+grounding_status)
        if not goal_correct:
            errors.append("goal_binding")
        errors.append("spatial:"+status)
    if any(issues):
        errors.extend("independent:"+i for i in issues if i)
        success = False
    return dict(seed=seed,case=case.family,command=case.text,setting=setting,status=status,
                exact=bool(success),goal_correct=goal_correct,feasible=feasible,dependent_preserved=dependency,
                group_conflict=status=="requires_group_planning" if case.expected=="requires_group_planning" else None,
                accepted=len(accepted),valid=valid,errors=sorted(set(errors)),latency_ms=report.latency_ms,
                pipeline_ms=pipeline_ms,selected_world_m=step.selected.world_pose.position_m if step and step.selected else None,
                invalid_accepted=[{"world_m":c.world_pose.position_m,"reason":issue}
                                  for c,issue in zip(accepted,issues) if issue],
                candidates_evaluated=len(step.candidates) if step else 0,
                rejection_reasons=dict(Counter(reason for c in step.candidates for reason in c.reasons)) if step else {})


def summary(rows, layouts):
    feasible = [r for r in rows if r["feasible"]]
    accepted = sum(r["accepted"] for r in rows)
    valid = sum(r["valid"] for r in rows)
    protected = [r for r in rows if r["case"]=="protected"]
    rejections = [r for r in rows if r["case"] in {"stacking","uncertain_geometry"}]
    edges = {}
    cells = Counter()
    for layout in layouts:
        cells.update(layout["occupancy"])
        for name, counts in layout["edges"].items():
            edges.setdefault(name, Counter()).update(counts)
    total = Counter()
    for counts in edges.values():
        total.update(counts)
    def rate(a,b):
        return a/b if b else None
    return dict(all_exact=[sum(r["exact"] for r in rows),len(rows)],
                feasible_success=[sum(r["exact"] for r in feasible),len(feasible)],
                feasible_rejection=[sum(not r["exact"] for r in feasible),len(feasible)],
                goal_correct=[sum(r["goal_correct"] for r in rows),len(rows)],
                independent_valid=[valid,accepted],invalid_candidate_acceptance=[accepted-valid,accepted],
                coverage=[sum(s["nodes_matched"] for s in layouts),sum(s["nodes_expected"] for s in layouts)],
                edge_counts=dict(total),relationship_precision=rate(total["tp"],total["tp"]+total["fp"]),
                relationship_recall=rate(total["tp"],total["tp"]+total["fn"]),
                relationship_f1=rate(2*total["tp"],2*total["tp"]+total["fp"]+total["fn"]),
                relationship_accuracy=rate(total["correct"],total["total"]),
                relationship_unknown=rate(total["unknown"],total["total"]),
                relationships=edges,occupancy=cells,
                protection=[sum(r["valid"] for r in protected),sum(r["accepted"] for r in protected)],
                unsupported_rejection=[sum(not r["accepted"] for r in rejections),len(rejections)],
                dependent_preserved=[sum(r["dependent_preserved"] is True for r in rows),sum(r["dependent_preserved"] is not None for r in rows)],
                group_conflict=[sum(r["group_conflict"] is True for r in rows),sum(r["group_conflict"] is not None for r in rows)],
                mean_ms=mean(r["latency_ms"] for r in rows),median_ms=median(r["latency_ms"] for r in rows),
                mean_pipeline_ms=mean(r["pipeline_ms"] for r in rows),median_pipeline_ms=median(r["pipeline_ms"] for r in rows),
                cohorts={group:[sum(r["exact"] for r in rows if r["case"]==group),sum(r["case"]==group for r in rows)]
                         for group in sorted({r["case"] for r in rows})},
                error_coverage=[sum(not r["exact"] and bool(r["errors"]) for r in rows),sum(not r["exact"] for r in rows)])


def benchmark(mode="deterministic", device="cpu", seeds=HELD_OUT, output=None):
    cfg = settings()
    real = Grounder(mode, ClipMatcher(device) if mode!="deterministic" else None)
    control = Grounder()
    parser = BaselineDecomposer()
    trials = []
    layouts = {key: [] for key in ("A_controlled","B_camera","C_end_to_end")}
    for seed in seeds:
        with SimulationEnvironment(seed=seed) as scene:
            fixtures, sizes, centers = fixture(scene, seed)
            camera_cfg = CameraConfig(**scene.config["rgbd_camera"])
            if seed%2:
                camera_cfg = replace(camera_cfg, position=(.57,-.42,1.63), width=480, height=360)
            start = perf_counter_ns()
            with RGBDCamera(scene,camera_cfg) as camera:
                frame = camera.capture()
                visibility = np.ones(frame.depth_m.shape, dtype=bool)
                if seed%5==4:
                    visibility[:,frame.width//2-12:frame.width//2+12] = False
                    rgb = frame.rgb.copy()
                    rgb[~visibility] = 95
                    frame = replace(frame, rgb=rgb, depth_m=np.where(visibility,frame.depth_m,np.nan))
                ds, es, _ = perception(frame, "classical")
                obs = Observation(f"benchmark-{seed}",frame,base_frame(scene))
                objects = observe(frame,ds,es,obs.base,"classical")
                perception_ms = (perf_counter_ns()-start)/1e6
                refs,_ = references(scene,camera,fixtures,visibility)
                mapping = associate(objects, refs)
            table = Tabletop.from_config(scene.config)
        controlled = tuple(SceneObject(o.color,frame.frame_id,
                           Detection(o.category,o.color,(0,0,1,1),(.5,.5),None,None),
                           o.category,o.color,np.zeros((1,1,3),np.uint8),centers[o.color],
                           obs.base.from_world(centers[o.color]),(sizes[o.color],)*3,
                           uncertainty_m=0.,geometry="upright_cube_fit" if o.category=="cube" else None,
                           source="controlled_evaluation") for o in fixtures)
        res = cfg["cell"]["resolution_m"]
        shape = (math.ceil((table.bounds.xmax-table.bounds.xmin)/res),math.ceil((table.bounds.ymax-table.bounds.ymin)/res))
        gx = table.bounds.xmin + (np.arange(shape[0])+.5)*res
        gy = table.bounds.ymin + (np.arange(shape[1])+.5)*res
        masks = {color: ((abs(gx[:,None]-p[0]) < sizes[color]/2)
                         & (abs(gy[None,:]-p[1]) < sizes[color]/2)).astype(int)
                 for color,p in centers.items()}
        foreground = sum(masks.values())
        cells = np.where(foreground, 2, 1).astype(np.uint8)
        if seed%5==4:
            region = slice(shape[0]//2,shape[0]//2+3)
            cells[region] = np.where(foreground[region], 2, 0)
        controlled_occ = Occupancy(table,res,cells,foreground,masks)
        feasibility = {case.family: independently_feasible(case,centers,sizes,table) for case in CASES}
        for name in layouts:
            isolated = name=="A_controlled"
            detections, association = (controlled,{o.color:o.color for o in fixtures}) if isolated else (objects,mapping)
            # The same camera observation and depth evidence are shared across the scene's commands.
            cached = controlled_occ if isolated else None
            for index, case in enumerate(CASES):
                begin = perf_counter_ns()
                task = parser.decompose(case.text).task if name=="C_end_to_end" else authored_task(case)
                grounded = (control if isolated else real).ground(task,detections,frame.frame_id)
                graph, occ, report = solve(obs,detections,table,grounded,cfg=cfg,occupancy=cached)
                pipeline_ms = (perf_counter_ns()-begin)/1e6 + (0 if isolated else perception_ms)
                if index==0:
                    layouts[name].append(dict(seed=seed,nodes_matched=len(association),nodes_expected=len(fixtures),
                                               edges=edge_stats(graph, association,centers,sizes),
                                               occupancy=occupancy_stats(occ,centers,sizes)))
                trials.append(trial(case,seed,name,graph,report,association,centers,sizes,table,
                                    feasibility[case.family],pipeline_ms,grounded.status,task.status))
        print("Evaluated layout",seed,flush=True)
    result = {"protocol":{"seeds":seeds,"development_seeds":DEVELOPMENT,
                           "earlier_regression_seeds":REGRESSION_LAYOUTS,"pairs":len(seeds)*len(CASES),
                           "unique_layouts":len(seeds),"unique_command_families":len(CASES),
                           "camera_grounding":mode,"device":device,"thresholds":cfg,
                           "matching":"one-to-one descending IoU >= 0.50",
                           "oracle":"Fixture positions/dimensions, direct inequalities and 10 mm feasibility sweep"},
              "summary":{name:summary([r for r in trials if r["setting"]==name],layout)
                         for name,layout in layouts.items()},"layouts":layouts,"trials":trials}
    path = output or (Path(__file__).resolve().parents[1]/"benchmarks/phase6b.json"
                      if mode=="deterministic" else Path(f"outputs/phase6b-{mode}.json"))
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print({name:value["all_exact"] for name,value in result["summary"].items()})
