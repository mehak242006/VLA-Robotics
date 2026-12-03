"""Reproducible asset, camera, grounding and spatial evaluation for Phase 6C."""
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from itertools import product
import json
import math
from pathlib import Path
from statistics import mean, median
from time import perf_counter_ns

import numpy as np
import pybullet as bullet

from grounding.grounder import Grounder
from grounding.semantic_matcher import ClipMatcher
from language.baseline_decomposer import BaselineDecomposer
from perception import CameraConfig, RGBDCamera
from perception.localizer import LocalizerConfig, RGBDLocalizer
from perception.neural_detector import NeuralDetector, NeuralRegionAdapter
from perception.shape_localizer import classify_label
from simulation.environments import assets, create_environment, list_environments
from spatial.contracts import Observation
from spatial.geometry import Tabletop
from spatial.occupancy import from_depth
from spatial.geometry import settings
from spatial.reasoner import solve
from .detection_evaluation import box_iou
from .grounding_demo import base_frame
from .neural_evaluation import references
from .neural_scenes import SceneObject as Fixture
from .environment_demo import neural_config, observed_objects

SEEDS = tuple(range(820,826))


@dataclass(frozen=True)
class Case:
    text: str
    targets: tuple[str,...]
    relation: str
    refs: tuple[str,...] = ()
    protection: tuple[str,...] = ()
    kind: str = "destination"


CASES = {
    "benchmark": (
        Case("Move the blue cube right of the green cube",("blue",),"right of",("green",)),
        Case("Place the yellow cube between the red and green cubes",("yellow",),"between",("red","green")),
        Case("Place the green cube near the yellow cube",("green",),"near",("yellow",)),
        Case("Move the red cube in front of the blue cube without disturbing the green cube",("red",),"in front of",("blue",),("green",)),
        Case("Move the blue cube behind the green cube, then move the red cube beside the blue cube",("blue",),"behind",("green",),kind="dynamic"),
        Case("Place the blue cube on top of the green cube",("blue",),"on top of",("green",),kind="unsupported"),
    ),
    "household": (
        Case("Move the bottle to the right of the cup",(),"right of",("mug_red",),kind="ambiguous"),
        Case("Place the apple beside the mug",("apple_red",),"next to",("mug_red",)),
        Case("Move the small bottle behind the mug",("bottle_blue",),"behind",("mug_red",)),
        Case("Move the largest bottle left of the apple without disturbing the cup",("bottle_yellow",),"left of",("apple_red",),("mug_red",)),
        Case("Lift all the bottles",("bottle_blue","bottle_yellow"),"",kind="group"),
        Case("Move the orange behind the bottle",(),"behind",kind="missing"),
    ),
    "warehouse": (
        Case("Move the smallest package beside the largest package",("package_blue",),"next to",("package_cardboard",)),
        Case("Place the red container in the sorting region",("container_red",),"region"),
        Case("Place the red object in the sorting region",("container_red",),"region"),
        Case("Move the blue package to the left of the cardboard box",("package_blue",),"left of",("package_cardboard",)),
        Case("Place the bottle between the blue package and the larger package",("bottle_green",),"between",("package_blue","package_cardboard")),
        Case("Move the larger package behind the bottle without moving the red container",("package_cardboard",),"behind",("bottle_green",),("container_red",)),
        Case("Move the package to the right of the bottle",(),"right of",("bottle_green",),kind="ambiguous"),
    ),
    "office": (
        Case("Move the notebook behind the mug",(),"behind",("mug_ycb",),kind="ambiguous"),
        Case("Move the smallest notebook behind the mug",("notebook_green",),"behind",("mug_ycb",)),
        Case("Place the largest notebook beside the stationery container",("notebook_blue",),"next to",("container_yellow",)),
        Case("Move the mug to the right of the stationery container",("mug_ycb",),"right of",("container_yellow",)),
        Case("Place the container in front of the cup without disturbing the smallest notebook",("container_yellow",),"in front of",("mug_ycb",),("notebook_green",)),
        Case("Place the eraser beside the cup",(),"next to",("mug_ycb",),kind="missing"),
    ),
}


def resident_mib():
    """Measure the current process working set where supported."""
    try:
        import psutil
        return psutil.Process().memory_info().rss/2**20
    except ImportError:
        if __import__("os").name != "nt":
            return None
        import ctypes
        from ctypes import wintypes
        class Counters(ctypes.Structure):
            _fields_ = [("cb",wintypes.DWORD),("PageFaultCount",wintypes.DWORD),
                        *((name,ctypes.c_size_t) for name in ("PeakWorkingSetSize","WorkingSetSize",
                           "QuotaPeakPagedPoolUsage","QuotaPagedPoolUsage","QuotaPeakNonPagedPoolUsage",
                           "QuotaNonPagedPoolUsage","PagefileUsage","PeakPagefileUsage"))]
        values = Counters()
        values.cb = ctypes.sizeof(values)
        process = ctypes.windll.kernel32.GetCurrentProcess
        process.restype = wintypes.HANDLE
        get_memory = ctypes.windll.psapi.GetProcessMemoryInfo
        get_memory.argtypes = (wintypes.HANDLE,ctypes.POINTER(Counters),wintypes.DWORD)
        get_memory.restype = wintypes.BOOL
        ok = get_memory(process(),ctypes.byref(values),values.cb)
        return values.WorkingSetSize/2**20 if ok else None


def match(items, refs):
    rows = sorted((-box_iou(det.bbox,ref.box),i,j) for i,det in enumerate(items) for j,ref in enumerate(refs))
    matched, seen = {},set()
    for score,i,j in rows:
        if score > -.50:
            break
        if i not in matched and j not in seen:
            matched[i] = (refs[j].color,-score)
            seen.add(j)
    return matched


def physics_snapshot(scene):
    client = scene.client_id
    results = {}
    ids = scene.block_ids | scene.asset_ids
    for key,body in ids.items():
        p,q = bullet.getBasePositionAndOrientation(body,physicsClientId=client)
        lo,hi = bullet.getAABB(body,physicsClientId=client)
        v,w = bullet.getBaseVelocity(body,physicsClientId=client)
        contacts = bullet.getContactPoints(bodyA=body,physicsClientId=client)
        support = any(c[2]==scene.table_id for c in contacts)
        problems = [c for c in contacts if c[2]!=scene.table_id or c[8]<-.004]
        results[key] = dict(position=p,quaternion=q,bounds=(lo,hi),velocity=math.hypot(*v),rotation_speed=math.hypot(*w),
                            table_contact=support,penetration_or_collision=bool(problems))
    return results


def evaluate_perception(objects, refs, truth, *, categories):
    matched = match([o.detection for o in objects],refs)
    lookup = {o.observation_id:matched[i][0] for i,o in enumerate(objects) if i in matched}
    pairs = []
    for i,o in enumerate(objects):
        actual,iou = matched.get(i,(None,None))
        row = dict(actual=actual,predicted=o.category, iou=iou,geometry=o.geometry,
                   geometry_failure=o.localization_reason,observed_center=o.world,visible_surface=o.surface_world,
                   center_error_m=None,dimension_mae_m=None)
        if actual:
            row["category"] = categories[actual]
            if o.world:
                row["center_error_m"] = math.dist(o.world,truth[actual]["position"])
            if o.dimensions:
                lo,hi = truth[actual]["bounds"]
                row["dimension_mae_m"] = mean(abs(d-(b-a)) for d,a,b in zip(o.dimensions,lo,hi))
        pairs.append(row)
    return lookup,pairs


def predicate(kind, a, b, footprint_a, footprint_b):
    """Independent binary fixture relation checks for identity-associated nodes."""
    x,y,z = (u-v for u,v in zip(a,b))
    gx,gy = (abs(v)-(sa+sb)/2 for v,sa,sb in zip((x,y),footprint_a,footprint_b))
    gap = math.hypot(max(0,gx),max(0,gy))
    return {"right of":y<-.015,"left of":y>.015,"behind":x<-.015,"in front of":x>.015,
            "above":z>.015,"below":z<-.015,"near":gap<.15,"far":gap>.30,"next to":0<gap<.075,
            "aligned with":min(abs(x),abs(y))<.025,"footprint overlap":max(gx,gy)<0}.get(kind)


def dimensional(state):
    lo,hi=state["bounds"]
    return tuple(b-a for a,b in zip(lo,hi))


def candidate_error(point, case, truth, table, *, geometry=None):
    """Independent oracle with true estimated fixture AABBs and metric clearance."""
    x,y,z = point
    target = truth[case.targets[0]]
    dx,dy,dz = dimensional(target)
    hx,hy = dx/2,dy/2
    tolerance=.004
    if abs(z-(table.height_m+dz/2))>.012:
        return "height"
    for box,label in ((table.bounds,"tabletop"),(table.workspace_xy,"workspace")):
        if min(x-hx-box.xmin,y-hy-box.ymin,box.xmax-x-hx,box.ymax-y-hy)<-tolerance:
            return label
    for key,state in truth.items():
        if key in case.targets:
            continue
        px,py,_ = state["position"]
        sx,sy,_ = dimensional(state)
        gap = math.hypot(max(0,abs(px-x)-hx-sx/2),max(0,abs(py-y)-hy-sy/2))
        clearance = .025 if key in case.protection else .020 if key in case.refs else .008
        if gap+tolerance<clearance:
            return "protected" if key in case.protection else "obstacle:"+key
    if case.relation=="region":
        region = dict(table.regions)["sorting region"]
        return None if min(x-hx-region.xmin,y-hy-region.ymin,region.xmax-x-hx,region.ymax-y-hy)>=-tolerance else "region"
    if not case.refs:
        return None
    ref = truth[case.refs[0]]
    px,py,_ = ref["position"]
    sx,sy,_ = dimensional(ref)
    offsets = {"right of":(py-y,hy+sy/2),"left of":(y-py,hy+sy/2),
               "in front of":(x-px,hx+sx/2),"behind":(px-x,hx+sx/2)}
    if case.relation in offsets:
        actual,need=offsets[case.relation]
        return None if actual>=need+.020-tolerance else "direction"
    if case.relation in {"near","next to"}:
        gap = math.hypot(max(0,abs(x-px)-hx-sx/2),max(0,abs(y-py)-hy-sy/2))
        return None if gap<=(.15 if case.relation=="near" else .075)+tolerance else "distance"
    if case.relation=="between":
        other = truth[case.refs[1]]["position"]
        u,v = other[0]-px,other[1]-py
        length = math.hypot(u,v)
        if length<.001:
            return "between"
        along = ((x-px)*u+(y-py)*v)/length
        perp = abs((x-px)*v-(y-py)*u)/length
        radius = (abs(u)*hx+abs(v)*hy)/length
        return None if radius-tolerance<=along<=length-radius+tolerance and perp<=.030+tolerance else "between"
    return "unsupported"


def feasible(case,truth,table):
    if case.kind not in {"destination","dynamic"} or len(case.targets)!=1 or case.relation=="between" and len(case.refs)!=2:
        return False
    z = table.height_m+dimensional(truth[case.targets[0]])[2]/2
    ws=table.workspace_xy
    return any(candidate_error((x,y,z),case,truth,table) is None for x,y in product(
        np.arange(ws.xmin,ws.xmax,.012),np.arange(ws.ymin,ws.ymax,.012)))


def phase6b_diagnostic():
    """Attribute missed 6B graph labels from the frozen report where its counters permit."""
    src = Path(__file__).resolve().parents[1]/"benchmarks/phase6b.json"
    rows = json.loads(src.read_text())["layouts"]["B_camera"]
    total,wrong,unknown,missing = 0,0,0,0
    for row in rows:
        n,m = row["nodes_expected"],row["nodes_matched"]
        count = sum(x["total"] for x in row["edges"].values())
        total += count
        unknown += sum(x["unknown"] for x in row["edges"].values())
        wrong += sum(x["total"]-x["correct"]-x["unknown"] for x in row["edges"].values())
        missing += (n*(n-1)-m*(m-1))*len(row["edges"])
    return dict(total=total,missing_node_edges=missing,matched_unknown=unknown-missing,
                decided_disagreements=wrong,method="Archived counts separate missing identities; matched unknowns include absent fits and tolerance bands.")


def run_case(case, scene_name, seed, mode, objects, lookup, obs, table, engine, task,
             truth, eligible, occupancy):
    grounded = engine.ground(task,objects,obs.rgbd.frame_id)
    _,_,report = solve(obs,objects,table,grounded,occupancy=occupancy)
    step = report.steps[0] if report.steps else None
    target = tuple(lookup.get(i,"unmatched") for i in step.goal.targets) if step else ()
    refs = tuple(lookup.get(i,"unmatched") for i in step.goal.references) if step else ()
    protected = tuple(lookup.get(i,"unmatched") for i in step.goal.protected) if step else ()
    target_ok = set(target)==set(case.targets) if case.targets else None
    refs_ok = (set(refs)==set(case.refs) if case.relation=="between" else refs==case.refs) if case.refs else None
    protection_ok = protected==case.protection
    accepted = [c for c in step.candidates if not c.reasons] if step else []
    issues = []
    for c in accepted:
        problem = ("binding" if not target_ok or refs_ok is False or not protection_ok else
                   candidate_error(c.world_pose.position_m,case,truth,table))
        if problem:
            issues.append({"reason":problem,"position_m":c.world_pose.position_m})
    destination_ok = bool(eligible and step and target_ok and refs_ok is not False and protection_ok and (
        (step.selected and candidate_error(step.selected.world_pose.position_m,case,truth,table) is None)
        or (step.satisfaction=="satisfied" and candidate_error(truth[case.targets[0]]["position"],case,truth,table) is None)))
    ambiguity_ok = bool(grounded.status in {"ambiguous_target","ambiguous_language","multiple_matching_objects"} and not accepted)
    freshness = bool(len(report.steps)>1 and report.steps[1].fresh_observation_required and not report.steps[1].candidates)
    success = {"ambiguous":ambiguity_ok,"unsupported":bool(step and step.status=="unsupported_elevated_placement"),
               "group":bool(target_ok and not accepted),
               "missing":bool(not target and grounded.status in {"object_not_found","unsupported_attribute","language_failure"}),
               "dynamic":bool(destination_ok and freshness),
               "destination":destination_ok if eligible else not accepted and bool(target_ok and refs_ok is not False)}[case.kind]
    failures = []
    if not success:
        if task.status!="success":
            failures.append("language:"+task.status)
        if grounded.status!="success":
            failures.append("grounding:"+grounded.status)
        if target_ok is False:
            failures.append("target_mismatch")
        if refs_ok is False:
            failures.append("reference_mismatch")
        if not protection_ok:
            failures.append("protection_binding")
        failures.append("spatial:"+report.status)
    if issues:
        failures.append("independent_validation")
        success=False
    cohort = sorted({assets()[key].cohort if key in assets() else "benchmark" for key in case.targets})
    return dict(environment=scene_name,seed=seed,mode=mode,text=case.text,kind=case.kind,cohorts=cohort,
                expected_target=case.targets,observed_target=target,expected_references=case.refs,observed_references=refs,
                target_correct=target_ok,reference_correct=refs_ok,ambiguous_correct=ambiguity_ok if case.kind=="ambiguous" else None,
                protection_correct=protection_ok if case.protection else None,goal_feasible=eligible,
                destination_success=destination_ok,accepted=len(accepted),invalid=issues,exact=success,
                grounding_status=grounded.status,spatial_status=report.status,grounding_ms=grounded.latency_ms,
                reasoning_ms=report.latency_ms,failures=failures)


def describe_detection(rows, expected):
    by_category={}
    categories = sorted({r["predicted"] for r in rows if r["predicted"]} | set(expected))
    for cat in categories:
        counts = Counter()
        for r in rows:
            if r.get("category")==cat and r["predicted"]==cat:
                counts["tp"]+=1
            elif r["predicted"]==cat:
                counts["fp"]+=1
        counts["fn"]=expected.get(cat,0)-counts["tp"]
        by_category[cat]=dict(counts)
    tp=sum(x.get("tp",0) for x in by_category.values())
    fp=sum(x.get("fp",0) for x in by_category.values())
    fn=sum(x.get("fn",0) for x in by_category.values())
    ious=[r["iou"] for r in rows if r["iou"] is not None]
    centers=[r["center_error_m"] for r in rows if r["center_error_m"] is not None]
    dims=[r["dimension_mae_m"] for r in rows if r["dimension_mae_m"] is not None]
    rate=lambda a,b:a/b if b else None
    return dict(tp=tp,fp=fp,fn=fn,precision=rate(tp,tp+fp),recall=rate(tp,tp+fn),f1=rate(2*tp,2*tp+fp+fn),
                mean_iou=mean(ious) if ious else None,matched=[len(ious),sum(expected.values())],
                center_coverage=[len(centers),sum(expected.values())],mean_center_error_m=mean(centers) if centers else None,
                mean_dimension_mae_m=mean(dims) if dims else None,unknown_geometry=[sum(not r["geometry"] for r in rows),len(rows)],
                attempted_geometry_failures=dict(Counter(r["geometry_failure"] for r in rows if r["geometry_failure"])),
                semantic_on_matched=[tp,len(ious)],per_category=by_category)


def describe_trials(rows):
    def count(key,subset=rows):
        valid=[r for r in subset if r[key] is not None]
        return [sum(r[key] for r in valid),len(valid)]
    return dict(exact=count("exact"),targets=count("target_correct"),references=count("reference_correct"),
                ambiguity=count("ambiguous_correct"),protection=count("protection_correct"),
                feasible_destinations=count("destination_success",[r for r in rows if r["goal_feasible"]]),
                invalid_accepted=[sum(len(r["invalid"]) for r in rows),sum(r["accepted"] for r in rows)],
                error_coverage=[sum(bool(r["failures"]) for r in rows if not r["exact"]),sum(not r["exact"] for r in rows)],
                mean_grounding_ms=mean(r["grounding_ms"] for r in rows),mean_reasoning_ms=mean(r["reasoning_ms"] for r in rows),
                median_pipeline_ms=median(r["pipeline_ms"] for r in rows),
                grounded_instance_cohorts={k:count("target_correct",[r for r in rows if k in r["cohorts"]])
                                           for k in ("benchmark","familiar","held_out")},
                failure_counts=dict(Counter(x for r in rows for x in r["failures"])))


def benchmark(device="cpu",seeds=SEEDS,output=None):
    import torch
    torch.set_num_threads(min(4,torch.get_num_threads()))
    init=perf_counter_ns()
    runtime={"rss_before_mib":resident_mib()}
    config=neural_config(device)
    detector=NeuralDetector(config)
    runtime["yolo_init_ms"]=(perf_counter_ns()-init)/1e6
    init=perf_counter_ns()
    clip=ClipMatcher(device)
    runtime.update(clip_init_ms=(perf_counter_ns()-init)/1e6,rss_models_mib=resident_mib(),
                   device=detector.device,torch_threads=torch.get_num_threads(),prompts=config.prompts)
    cfg=settings()
    engines={key:Grounder(key,clip if key!="deterministic" else None) for key in ("deterministic","semantic","hybrid")}
    parser=BaselineDecomposer()
    pipeline_modes={"classical":("deterministic",),"hybrid":tuple(engines),"depth-clip":tuple(engines)}
    scenes,trial_rows=[],[]
    shape_rows=defaultdict(list)
    expected=defaultdict(Counter)
    rel_summary=defaultdict(Counter)
    for scene_name in list_environments():
        for seed in seeds:
            with create_environment(scene_name,seed=seed) as scene:
                scene.step(180)
                truth=physics_snapshot(scene)
                scene.reset(seed=seed)
                scene.step(180)
                reproducible=truth==physics_snapshot(scene)
                camera_cfg=CameraConfig(**scene.config["rgbd_camera"])
                if seed%2:
                    camera_cfg=replace(camera_cfg,position=(.48,-.39,1.64),width=480,height=360)
                table=Tabletop.from_config(scene.config)
                categories={key:assets()[key].category if key in assets() else "cube" for key in truth}
                fixtures=tuple(Fixture(body,categories[k],k) for k,body in (scene.block_ids|scene.asset_ids).items())
                start=perf_counter_ns()
                with RGBDCamera(scene,camera_cfg) as camera:
                    frame=camera.capture()
                    capture_ms=(perf_counter_ns()-start)/1e6
                    visible=np.ones(frame.depth_m.shape,dtype=bool)
                    if seed==max(seeds):
                        visible[:,frame.width//2-8:frame.width//2+8]=False
                        rgb=frame.rgb.copy()
                        rgb[~visible]=120
                        frame=replace(frame,rgb=rgb,depth_m=np.where(visible,frame.depth_m,np.nan))
                    refs,_=references(scene,camera,fixtures,visible)
                obs=Observation(f"{scene_name}-{seed}",frame,base_frame(scene))
                aperture=scene.config["robot"]["gripper_opening_width"]
            start=perf_counter_ns()
            predicted=detector.detect(frame.rgb,frame_id=frame.frame_id)
            neural_ms=(perf_counter_ns()-start)/1e6
            adapter=NeuralRegionAdapter(config,RGBDLocalizer(replace(LocalizerConfig.from_toml(),tabletop_z_m=table.height_m)))
            record=dict(environment=scene_name,seed=seed,physics=truth,seed_reproducible=reproducible,
                        capture_ms=capture_ms,neural_ms=neural_ms,
                        aperture_compatible={k:assets()[k].grasp_metadata(aperture)["aperture_compatible"]
                                             if k in assets() else True for k in truth})
            mapped={}
            for mode in ("classical","neural","hybrid","depth-clip"):
                start=perf_counter_ns()
                objects=observed_objects(obs,table,scene_name,mode,detector,adapter,predictions=predicted,
                                         classifier=clip)
                timing=(perf_counter_ns()-start)/1e6
                lookup,pairs=evaluate_perception(objects,refs,truth,categories=categories)
                mapped[mode]=(objects,lookup)
                record[mode]=dict(boxes=len(objects),processing_ms=timing,observations=pairs,
                                  missed_instances=sorted(set(truth)-set(lookup.values())))
                subset="benchmark" if scene_name=="benchmark" else "realistic"
                shape_rows[(subset,mode)].extend(pairs)
                expected[(subset,mode)].update(categories.values())
            occupancy_by_mode={}
            occupancy_ms={}
            for mode in pipeline_modes:
                start=perf_counter_ns()
                occupancy_by_mode[mode]=from_depth(obs,table,mapped[mode][0],cfg["cell"])
                occupancy_ms[mode]=(perf_counter_ns()-start)/1e6
            occupancy=occupancy_by_mode["hybrid"]
            sample_unknown=int(np.count_nonzero(occupancy.cells==0))
            record["occupancy"]={"unknown_cells":sample_unknown,"free_cells":int(np.count_nonzero(occupancy.cells==1)),
                                 "occupied_cells":int(np.count_nonzero(occupancy.cells==2))}
            for case in CASES[scene_name]:
                eligible=feasible(case,truth,table)
                start=perf_counter_ns()
                task=parser.decompose(case.text).task
                language_ms=(perf_counter_ns()-start)/1e6
                for pipeline,occupancy in occupancy_by_mode.items():
                    objects,lookup=mapped[pipeline]
                    for mode in pipeline_modes[pipeline]:
                        engine=engines[mode]
                        row=run_case(case,scene_name,seed,mode,objects,lookup,obs,table,engine,task,truth,eligible,occupancy)
                        inference_ms=neural_ms if pipeline=="hybrid" else 0
                        row["pipeline_ms"]=(capture_ms+inference_ms+record[pipeline]["processing_ms"]+language_ms+
                                            occupancy_ms[pipeline]+row["grounding_ms"]+row["reasoning_ms"])
                        trial_rows.append({"perception":pipeline,**row})
            record["relationships"]={}
            for pipeline,occupancy in occupancy_by_mode.items():
                    scene_counts=Counter()
                    objects,lookup=mapped[pipeline]
                    ground=engines["deterministic"].ground(parser.decompose(CASES[scene_name][0].text).task,objects,frame.frame_id)
                    graph,_,_=solve(obs,objects,table,ground,occupancy=occupancy)
                    by_edge={(lookup.get(e.subject),lookup.get(e.references[0]),e.kind):e.status
                             for e in graph.edges if len(e.references)==1}
                    for a,b in product(truth,repeat=2):
                        if a==b:
                            continue
                        for kind in ("left of","right of","in front of","behind","above","below","near","far","next to","aligned with","footprint overlap"):
                            answer=predicate(kind,truth[a]["position"],truth[b]["position"],dimensional(truth[a]),dimensional(truth[b]))
                            actual=by_edge.get((a,b,kind),"unknown")
                            scene_counts["total"]+=1
                            scene_counts["correct"]+=actual==("true" if answer else "false")
                            if actual=="unknown":
                                scene_counts["missing_node" if a not in lookup.values() or b not in lookup.values() else "matched_unknown"]+=1
                            elif actual!=("true" if answer else "false"):
                                scene_counts["decided_error"]+=1
                    rel_summary[pipeline].update(scene_counts)
                    record["relationships"][pipeline]=dict(scene_counts)
            scenes.append(record)
            print(scene_name,seed,"YOLO / depth-CLIP matched",
                  len(mapped["hybrid"][1]),len(mapped["depth-clip"][1]),"/",len(truth),flush=True)
    runtime["rss_final_mib"]=resident_mib()
    runtime["neural_mean_ms"]=mean(s["neural_ms"] for s in scenes)
    runtime["neural_median_ms"]=median(s["neural_ms"] for s in scenes)
    result=dict(protocol=dict(seeds=seeds,unique_layouts=len(scenes),unique_objects=len({k for s in scenes for k in s["physics"]}),
                              unique_families=sum(map(len,CASES.values())),
                              pairs_per_mode=len(seeds)*sum(map(len,CASES.values())),
                              matching="Descending one-to-one IoU >= .50; semantic scoring requires matching label",
                              destination_oracle="Independent 12 mm sweep and AABB ground-truth predicates"),
                simulation=dict(asset_loads=sum(len(s["physics"]) for s in scenes),stable=sum(
                    p["table_contact"] and p["velocity"]<.01 and p["rotation_speed"]<.10 for s in scenes for p in s["physics"].values()),
                    collision_or_penetration=sum(p["penetration_or_collision"] for s in scenes for p in s["physics"].values()),
                    seeded_resets=[sum(s["seed_reproducible"] for s in scenes),len(scenes)],
                    nominal_aperture=[sum(sum(s["aperture_compatible"].values()) for s in scenes),
                                      sum(len(s["physics"]) for s in scenes)]),
                resources=runtime,phase6b_diagnostic=phase6b_diagnostic(),relationships=rel_summary,
                perception={f"{subset}_{mode}":describe_detection(rows,expected[(subset,mode)]) for (subset,mode),rows in shape_rows.items()},
                grounding_spatial={f"{pipeline}_{mode}":describe_trials(
                    [r for r in trial_rows if r["mode"]==mode and r["perception"]==pipeline])
                    for pipeline,modes in pipeline_modes.items() for mode in modes},
                scenes=scenes,trials=trial_rows)
    path=output or Path(__file__).resolve().parents[1]/"benchmarks/phase6c.json"
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print({k:v["exact"] for k,v in result["grounding_spatial"].items()})
