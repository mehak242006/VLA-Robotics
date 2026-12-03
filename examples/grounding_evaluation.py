"""Held-out grounding evaluation with independent role annotations and mask matching."""
from collections import Counter
from dataclasses import asdict, replace
import json
from pathlib import Path
import statistics
from time import perf_counter_ns
import numpy as np
from grounding.grounder import Grounder
from grounding.scene_objects import observe
from grounding.semantic_matcher import ClipMatcher
from language.baseline_decomposer import BaselineDecomposer
from language.decomposer import AtomicStep, build_task
from language.validation import validate
from perception import CameraConfig, RGBDCamera
from simulation import SimulationEnvironment
from .detection_evaluation import box_iou
from .grounding_demo import base_frame, perception
from .neural_evaluation import references
from .neural_scenes import SceneObject, build_scene
from simulation.objects import create_box

# Directly annotated slots and expected roles. Language parser never authors references.
CASES = (
 ("color","Pick up the blue block",(("pick","blue block","",""),),("blue",),(),"success"),
 ("relative","Move the red cube behind the green cube",(("move","red cube","behind","green cube"),),("red",),("green",),"success"),
 ("between","Place the green cube between the red and yellow blocks",(("place","green cube","between","red block;yellow block"),),("green",),("red","yellow"),"success"),
 ("group","Move the red and blue blocks to the left of the green cube",(("move","red and blue blocks","left of","green cube"),),("red","blue"),("green",),"success"),
 ("quantified","Lift all yellow cubes",(("lift","all yellow cubes","",""),),("yellow",),(),"requires_scene_information"),
 ("binding","Pick up the yellow cube, then place it beside the red cube",(("pick","yellow cube","",""),("place","it","next to","red cube")),("yellow","yellow"),("red",),"success"),
 ("dynamic","Move the blue block to the right of the green cube, then place the red block behind the blue block",(("move","blue block","right of","green cube"),("place","red block","behind","blue block")),("blue","red"),("green","blue"),"success"),
 ("constraint","Lift the red block without disturbing the blue block",(("lift","red block","",""),),("red",),(),"success"),
 ("missing","Pick up the purple cube",(("pick","purple cube","",""),),(),(),"object_not_found"),
 ("ambiguous","Pick up the cube",(("pick","cube","",""),),(),(),"ambiguous_target"),
 ("qualifier","Pick up the leftmost cube",(("pick","leftmost cube","",""),),("@left",),(),"success"),
 ("stacking","Place the blue cube on top of the yellow cube",(("place","blue cube","on top of","yellow cube"),),("blue",),("yellow",),"success"),
 ("paraphrase","Would you be able to get the yellow cube off the table?",(("lift","yellow cube","",""),),("yellow",),(),"success"),
)
NOVEL = (
 ("novel_geometry","Pick up the sphere",(("pick","sphere","",""),),("yellow",),(),"success"),
 ("novel_color","Pick up the orange cube",(("pick","orange cube","",""),),("orange",),(),"success"),
)
DUPLICATES = (
 ("same_color","Pick up the blue cube",(("pick","blue cube","",""),),(),(),"ambiguous_target"),
 ("size","Pick up the smallest blue cube",(("pick","smallest blue cube","",""),),("blue_small",),(),"success"),
 ("same_color_left","Pick up the leftmost blue cube",(("pick","leftmost blue cube","",""),),("blue_small",),(),"success"),
 ("both","Lift both blue cubes",(("lift","both blue cubes","",""),),("blue","blue_small"),(),"success"),
)

def expected_task(case):
    _,text,steps,*_ = case
    atoms = tuple(AtomicStep(validate(text,{"action":a,"target":"object","relationship":r,
                                           "references":refs}),target)
                  for a,target,r,refs in steps)
    return build_task(text,atoms,global_constraints=("avoid the blue block",) if case[0]=="constraint" else ())

def associate(objects, refs):
    """One-to-one descending IoU matching, independent of predicted labels."""
    used, mapping = set(), {}
    for neg,i,j in sorted((-box_iou(o.detection.bbox,r.box),i,j) for i,o in enumerate(objects) for j,r in enumerate(refs)):
        key = objects[i].observation_id
        if neg > -0.5 or key in mapping or j in used:
            continue
        mapping[key] = refs[j].color
        used.add(j)
    return mapping

def score(result, case, mapping, left):
    """Exact status plus ordered target/reference roles and protected objects."""
    name,_,_,targets,refs,status = case
    def mapped(matches):
        return tuple(mapping.get(oid,"unmatched") for m in matches for oid in m.ids)
    targets = tuple(left if t=="@left" else t for t in targets)
    actual_t = mapped([m for s in result.steps for m in s.targets])
    actual_r = mapped([m for s in result.steps for m in s.references])
    protected = mapped([*result.global_constraints,*(m for s in result.steps for m in s.constraints)])
    expected_protected = ("blue",) if name=="constraint" else ()
    missing_upstream = bool(set((*targets,*refs,*expected_protected))-set(mapping.values()))
    expected_capability = name != "stacking" or any(s.capability=="unsupported_physical_capability" for s in result.steps)
    errors = []
    if result.status != status: errors.append("status:"+result.status)
    target_correct = set(actual_t)==set(targets) if name=="both" else actual_t==targets
    if not target_correct: errors.append("targets")
    if actual_r != refs: errors.append("references")
    if protected != expected_protected: errors.append("constraint")
    if not expected_capability: errors.append("capability")
    if name=="dynamic" and not any(s.fresh_observation_required for s in result.steps[1:]): errors.append("freshness")
    if errors and missing_upstream: errors.append("perception_missing_reference")
    ranked = [mapping.get(candidate.observation_id) for s in result.steps for m in s.targets for candidate in m.rankings]
    return {"exact":not errors,"errors":errors,"target_correct":target_correct,"reference_correct":actual_r==refs,
            "constraint_correct": protected==expected_protected, "top1":bool(targets and ranked and ranked[0]==targets[0]),
            "top3":bool(targets and targets[0] in ranked[:3]),
            "group_tp":len(set(actual_t)&set(targets)), "group_pred":len(set(actual_t)), "group_true":len(set(targets)),
            "targets":actual_t,"references":actual_r,"protected":protected}

def benchmark(device):
    """Reuse a rendered observation and CLIP cache for all instructions in a scene."""
    start = perf_counter_ns()
    clip = ClipMatcher(device)
    init = (perf_counter_ns()-start)/1e6
    engines = [Grounder("deterministic"),Grounder("semantic",clip),Grounder("hybrid",clip)]
    parser = BaselineDecomposer()
    rows = []
    for seed in range(610,628):
        novel = seed in (622,623)
        with SimulationEnvironment(seed=seed) as scene:
            truth = build_scene(scene,"novel_colors" if seed==623 else "novel" if novel else "layouts",seed)
            if seed>=624:
                small = create_box(scene.client_id,(.04,)*3,(.14,.36,scene.table_height+.025),(.10,.32,.95,1),.035)
                truth = (*truth,SceneObject(small,"cube","blue_small"))
            scene.step(180)
            cfg = CameraConfig(**scene.config["rgbd_camera"])
            if seed%2: cfg = replace(cfg,position=(0.58,-0.42,1.65),width=480,height=360)
            with RGBDCamera(scene,cfg) as camera:
                frame = camera.capture()
                visible = np.ones(frame.depth_m.shape,dtype=bool)
                if seed in (620,621):
                    visible[:,round(frame.width*.472):round(frame.width*.489)] = False
                    rgb=frame.rgb.copy()
                    rgb[~visible]=96
                    frame=replace(frame,rgb=rgb,depth_m=np.where(visible,frame.depth_m,np.nan))
                perception_start = perf_counter_ns()
                ds,est,surfaces = perception(frame,"classical")
                objects = observe(frame,ds,est,base_frame(scene),"classical",surfaces)
                perception_ms = (perf_counter_ns() - perception_start) / 1e6
                refs,excluded = references(scene,camera,truth,visible)
        identity = associate(objects,refs)
        left = max(refs,key=lambda ref:ref.center[1]).color
        for case in ((NOVEL[seed-622],) if novel else DUPLICATES if seed>=624 else CASES):
            language_start = perf_counter_ns()
            parsed = parser.decompose(case[1]).task
            language_ms = (perf_counter_ns() - language_start) / 1e6
            for setting,task in (("isolated",expected_task(case)),("end_to_end",parsed)):
                for engine in engines:
                    result = engine.ground(task,objects,frame.frame_id)
                    rows.append({"seed":seed,"case":case[0],"instruction":case[1],"setting":setting,"mode":engine.mode,
                                 "excluded":excluded,"localization_available":sum(o.world is not None for o in objects),
                                 "observation_count":len(objects),"language_status":task.status,"status":result.status,
                                 "perception_ms":perception_ms,"language_ms":language_ms if setting=="end_to_end" else None,
                                 "latency_ms":result.latency_ms, "rankings":[asdict(s) for s in result.steps],
                                 **score(result,case,identity,left)})
        print("Evaluated scene",seed,flush=True)
    def summarize(group):
        fields = {"target_correct":None,"reference_correct":{"relative","between","group","binding","dynamic","stacking"},
                  "constraint_correct":{"constraint"},"top1":None,"top3":None}
        def counts(items, field):
            return {"correct":sum(item[field] for item in items),"total":len(items)}
        groups = [r for r in group if r["case"] in {"group","quantified","both"}]
        tp = sum(r["group_tp"] for r in groups)
        predicted = sum(r["group_pred"] for r in groups)
        expected = sum(r["group_true"] for r in groups)
        scenes = {r["seed"]: r for r in group}.values()
        supported = [r for r in group if r["case"] not in {"stacking","missing","ambiguous","same_color"}]
        return {"exact":counts(group,"exact"),"mean_ms":statistics.mean(r["latency_ms"] for r in group),
                "median_ms":statistics.median(r["latency_ms"] for r in group),
                "supported_exact":counts(supported,"exact"),
                "multi_reference":counts([r for r in group if r["case"]=="between"],"reference_correct"),
                "ambiguity":counts([r for r in group if r["case"] in {"ambiguous","same_color"}],"exact"),
                "missing":counts([r for r in group if r["case"]=="missing"],"exact"),
                "localization":{"available":sum(r["localization_available"] for r in scenes),
                                "detected":sum(r["observation_count"] for r in scenes)},
                "errors":dict(Counter(e for r in group for e in r["errors"])),
                "error_coverage":counts([{"covered":bool(r["errors"])} for r in group if not r["exact"]],"covered"),
                "fields":{key:counts([r for r in group if (subset is None or r["case"] in subset)
                                      and (key=="reference_correct" or key=="constraint_correct" or r["case"] not in {"missing","ambiguous"})],key)
                          for key,subset in fields.items()},
                "group":{"true_positive":tp,"predicted":predicted,"expected":expected,
                         "precision":tp / predicted if predicted else None,"recall":tp / expected if expected else None,
                         "exact":counts(groups,"target_correct")},
                "cohorts":{c:counts([r for r in group if r["case"]==c],"exact") for c in sorted({r["case"] for r in group})}}
    summary = {setting:{engine.mode:summarize([r for r in rows if r["setting"]==setting and r["mode"]==engine.mode])
                        for engine in engines} for setting in ("isolated","end_to_end")}
    payload = {"protocol":{"development_seeds":[42,43],"held_out_seeds":list(range(610,628)),
                           "matching":"Greedy one-to-one IoU >= 0.50; score visible identity roles and status, no oracle input",
                           "device":clip.device,"clip_initialization_ms":init,"pairs":len(rows)//6,
                           "perception":"classical","language":"baseline in end_to_end"},"summary":summary,"trials":rows}
    path = Path(__file__).resolve().parents[1]/"benchmarks/phase6a.json"
    path.write_text(json.dumps(payload,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print({s:{m:v["exact"] for m,v in modes.items()} for s,modes in summary.items()})
