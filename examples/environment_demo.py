"""Capture, interpret and reason in registry environments without motion commands."""
import argparse
from dataclasses import replace
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from grounding.grounder import Grounder
from grounding.scene_objects import observe
from grounding.semantic_matcher import ClipMatcher
from language.baseline_decomposer import BaselineDecomposer
from perception import CameraConfig, RGBDCamera
from perception.localizer import LocalizerConfig, RGBDLocalizer
from perception.neural_detector import NeuralConfig, NeuralDetector, NeuralRegionAdapter
from perception.shape_localizer import SEMANTIC_LABELS, SEMANTIC_PROMPTS, classify_label, depth_regions, estimate_shape
from perception.visualization import annotate, save_png
from simulation.environments import create_environment, list_environments
from spatial.contracts import Observation
from spatial.geometry import Tabletop
from spatial.reasoner import solve
from spatial.visualization import export
from .grounding_demo import base_frame, perception as legacy_perception

EXTRA_HSV = {"white": [[[0,0,135],[179,54,255]]], "brown": [[[5,70,35],[24,235,170]]]}


def scene_observation(scene, *, viewpoint=False, episode_id=None) -> Observation:
    """Read synchronized sensor pixels and calibrated static configuration."""
    cfg = CameraConfig(**scene.config["rgbd_camera"])
    if viewpoint == "opposite":
        cfg = replace(cfg,position=(.52,.54,1.67),width=640,height=480)
    elif viewpoint:
        cfg = replace(cfg,position=(.52,-.41,1.67),width=480,height=360)
    with RGBDCamera(scene,cfg) as camera:
        frame = camera.capture()
    return Observation(episode_id or f"{scene.spec.identifier}-{scene.seed}",frame,base_frame(scene))


def neural_config(device: str, benchmark=False) -> NeuralConfig:
    config = NeuralConfig.load()
    return replace(config, device=device) if benchmark else replace(
        config,device=device,prompts=SEMANTIC_PROMPTS,foreground_above_table_m=.004,
        min_foreground_pixels=16,extra_hsv=config.extra_hsv|EXTRA_HSV)


def observed_objects(obs: Observation, table: Tabletop, scene_name: str, mode: str,
                     neural=None, adapter=None, *, predictions=None, classifier=None):
    """Produce objects exclusively from camera pixels and algorithm outputs."""
    frame = obs.rgbd
    if mode=="supervised_yolo" and neural is None and predictions is None:
        raise ValueError("Supervised detector is required")
    if adapter is None and mode!="neural":
        template = neural.config if neural is not None and mode!="supervised_yolo" else neural_config("cpu",scene_name=="benchmark")
        loc = RGBDLocalizer(replace(LocalizerConfig.from_toml(),tabletop_z_m=table.height_m))
        adapter = NeuralRegionAdapter(template,loc)
    if scene_name=="benchmark" and mode not in {"depth-clip","supervised_yolo"}:
        if mode=="classical" or predictions is None:
            ds,es,surfaces = legacy_perception(frame,mode,neural,adapter)
        elif mode=="neural":
            ds,es,surfaces = predictions,(None,)*len(predictions),()
        else:
            outputs = adapter.refine(frame,predictions)
            ds,es,surfaces = (tuple(o.detection for o in outputs),tuple(o.localization for o in outputs),
                              tuple(o.surface_centroid_m for o in outputs))
        return observe(frame,ds,es,obs.base,mode,surfaces)
    if mode in {"classical","depth-clip"}:
        region = table.workspace_xy
        ds = depth_regions(frame,table.height_m,bounds=(region.xmin,region.ymin,region.xmax,region.ymax))
    else:
        source = neural.detect(frame.rgb,frame_id=frame.frame_id) if predictions is None else predictions
        ds = tuple(classify_label(d) for d in source)
    if mode=="neural":
        return observe(frame,ds,(None,)*len(ds),obs.base,mode)
    refined = adapter.refine(frame,ds,depth_edges=mode=="supervised_yolo" and getattr(neural,"depth_edges",False),
                             recover_boundary=mode=="supervised_yolo" and getattr(neural,"recover_boundary",False))
    if mode=="supervised_yolo" and getattr(neural,"merge_identical_depth",False):
        from perception.supervised_detector import unique_depth_components
        refined = unique_depth_components(refined)
    ds = tuple(o.detection for o in refined)
    estimates = tuple(o.localization for o in refined)
    if mode=="depth-clip":
        if classifier is None:
            raise ValueError("Depth-CLIP requires the pretrained image/text encoder")
        proposals = observe(frame,ds,estimates,obs.base,"classical")
        scores = {name:classifier.scores(name,proposals) for name in SEMANTIC_PROMPTS}
        labeled = []
        for obj in proposals:
            ranking = sorted(((values[obj.observation_id],name) for name,values in scores.items()),reverse=True)
            (similarity,name),(runner_up,_) = ranking[:2]
            category = SEMANTIC_LABELS.get(name,name) if similarity>=.22 and similarity-runner_up>=.008 else "unknown"
            labeled.append(replace(obj.detection,object_class=category,text_prompt=name))
        ds = tuple(labeled)
    shapes = tuple(None if estimate and estimate.success or mode=="supervised_yolo" and d.mask is None
                   else estimate_shape(frame,d,table.height_m)
                   for estimate,d in zip(estimates,ds))
    return observe(frame,ds,estimates,obs.base,mode,shapes=shapes)


def write_depth(path: Path, obs: Observation) -> None:
    """Export a clipped metric-depth preview, with zero reserved for invalid pixels."""
    frame = obs.rgbd
    good = frame.calibration.valid_depth(frame.depth_m)
    preview = np.zeros(frame.depth_m.shape,dtype=np.uint8)
    preview[good] = np.round(1+254*np.clip((frame.depth_m[good]-.4)/1.5,0,1)).astype(np.uint8)
    save_png(path/"depth.png",preview)
    save_png(path/"rgb.png",frame.rgb)


def write_detections(path: Path, obs: Observation, objects: tuple) -> None:
    """Draw semantic labels and project visible metric bounds from camera evidence."""
    import cv2
    from itertools import product
    frame = obs.rgbd
    canvas = annotate(frame.rgb,[o.detection for o in objects],
                      labels=[f"{o.category or '?'}{f' {o.detection.confidence:.2f}' if o.detection.confidence is not None else ''} | {o.color or '?'} | {o.geometry or 'geometry uncertain'}"
                              for o in objects])
    for obj in objects:
        if obj.visible_bounds_world is None:
            continue
        corners = list(product(*zip(*obj.visible_bounds_world)))
        pixels = []
        for corner in corners:
            try:
                pixels.append(tuple(round(v) for v in frame.calibration.project_world(corner)))
            except ValueError:
                pixels.append(None)
        for i,start in enumerate(pixels):
            for axis in (1,2,4):
                j = i ^ axis
                if i<j and start is not None and pixels[j] is not None:
                    cv2.line(canvas,start,pixels[j],(250,202,82),1,cv2.LINE_AA)
    save_png(path/"semantic_bounds.png",canvas)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--environment",choices=list_environments(),default="benchmark")
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--direct",action="store_true")
    parser.add_argument("--list",action="store_true",help="List environment identifiers")
    parser.add_argument("--command")
    parser.add_argument("--mode",choices=("classical","neural","hybrid","depth-clip","supervised_yolo"),default="classical")
    parser.add_argument("--supervised-weights",type=Path)
    parser.add_argument("--trust-checkpoint",action="store_true")
    parser.add_argument("--grounding",choices=("deterministic","semantic","hybrid"),default="deterministic")
    parser.add_argument("--language",choices=("baseline","transformer"),default="baseline")
    parser.add_argument("--device",choices=("cpu","cuda","auto"),default="cpu")
    parser.add_argument("--output-dir",type=Path)
    parser.add_argument("--benchmark",action="store_true")
    opt = parser.parse_args()
    if opt.list:
        print("\n".join(list_environments()))
        return
    if opt.benchmark:
        from .environment_evaluation import benchmark
        benchmark(opt.device)
        return
    start = perf_counter_ns()
    config = neural_config(opt.device,opt.environment=="benchmark")
    neural = NeuralDetector(config) if opt.mode in {"neural","hybrid"} else None
    if opt.mode=="supervised_yolo":
        from perception.supervised_detector import SupervisedDetector
        neural=SupervisedDetector(opt.supervised_weights,device=opt.device,trusted=opt.trust_checkpoint)
    matcher = ClipMatcher(opt.device) if opt.grounding!="deterministic" or opt.mode=="depth-clip" else None
    parser_backend = BaselineDecomposer()
    if opt.language=="transformer":
        from language.transformer_decomposer import TransformerDecomposer
        from language.transformer_parser import TransformerInterpreter, TransformerConfig
        parser_backend = TransformerDecomposer(TransformerInterpreter(replace(TransformerConfig.load(),device=opt.device)))
    init_ms = (perf_counter_ns()-start)/1e6
    with create_environment(opt.environment,gui=not opt.direct,seed=opt.seed) as scene:
        scene.step(180)
        obs = scene_observation(scene)
        table = Tabletop.from_config(scene.config)
        metadata = scene.metadata()
    adapter = NeuralRegionAdapter(config,RGBDLocalizer(replace(LocalizerConfig.from_toml(),tabletop_z_m=table.height_m)))
    start = perf_counter_ns()
    objects = observed_objects(obs,table,opt.environment,opt.mode,neural,adapter,classifier=matcher)
    perception_ms = (perf_counter_ns()-start)/1e6
    task = parser_backend.decompose(opt.command or metadata["examples"][0]).task
    grounded = Grounder(opt.grounding,matcher if opt.grounding!="deterministic" else None).ground(
        task,objects,obs.rgbd.frame_id)
    graph,occ,result = solve(obs,objects,table,grounded)
    path = opt.output_dir or Path("outputs/environments")/opt.environment
    export(path,obs,objects,graph,occ,result,
           {"detector":opt.mode,"grounding":opt.grounding,"language":opt.language,"device":opt.device,
            "model_init_ms":init_ms,"perception_ms":perception_ms,"grounding_ms":grounded.latency_ms})
    import json
    (path/"environment.json").write_text(json.dumps(metadata,indent=2)+"\n",encoding="utf-8")
    write_depth(path,obs)
    write_detections(path,obs,objects)
    print(f"{opt.environment}: {len(objects)} observations, {grounded.status}, {result.status}")
    for step in result.steps:
        if step.selected:
            print(f"{step.step_id}: proposed world XYZ {step.selected.world_pose.position_m}")
    print(path.resolve())


if __name__=="__main__":
    main()
