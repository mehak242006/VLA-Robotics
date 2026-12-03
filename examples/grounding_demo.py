"""Capture, interpret, and ground an instruction without moving the robot."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
from time import perf_counter_ns

from grounding.frames import RobotFrame
from grounding.grounder import Grounder
from grounding.scene_objects import observe
from grounding.semantic_matcher import ClipMatcher
from language.baseline_decomposer import BaselineDecomposer
from perception import RGBDCamera
from perception.detector import HSVBlockDetector
from perception.localizer import RGBDLocalizer
from perception.visualization import annotate, save_png
from simulation import SimulationEnvironment

def perception(frame, mode, backend=None, adapter=None):
    """Keep detection and geometry on the existing perception interfaces."""
    if mode == "classical":
        detections = HSVBlockDetector().detect(frame.rgb, frame_id=frame.frame_id)
        return detections, RGBDLocalizer().localize(frame,detections), ()
    detections = backend.detect(frame.rgb,frame_id=frame.frame_id)
    if mode == "neural":
        return detections, (None,)*len(detections), ()
    results = adapter.refine(frame,detections)
    return tuple(r.detection for r in results), tuple(r.localization for r in results), tuple(r.surface_centroid_m for r in results)

def base_frame(scene):
    """The Panda URDF in this scene is mounted with identity rotation."""
    return RobotFrame((*scene.config["robot"]["base_xy"],scene.table_height))

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--direct",action="store_true")
    parser.add_argument("--command",default="Move the blue block to the right of the green cube")
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--language",choices=("baseline","transformer"),default="baseline")
    parser.add_argument("--perception",choices=("classical","neural","hybrid"),default="classical")
    parser.add_argument("--mode",choices=("deterministic","semantic","hybrid"),default="deterministic")
    parser.add_argument("--device",choices=("cpu","cuda","auto"),default="cpu")
    parser.add_argument("--novel",action="store_true")
    parser.add_argument("--benchmark",action="store_true")
    parser.add_argument("--output-dir",type=Path,default=Path("outputs/grounding"))
    opt = parser.parse_args()
    if opt.benchmark:
        from .grounding_evaluation import benchmark
        benchmark(opt.device)
        return
    from dataclasses import asdict
    start = perf_counter_ns()
    clip = ClipMatcher(opt.device) if opt.mode != "deterministic" else None
    init_ms = (perf_counter_ns()-start)/1e6
    language = BaselineDecomposer()
    if opt.language == "transformer":
        from language.transformer_parser import TransformerConfig, TransformerInterpreter
        from language.transformer_decomposer import TransformerDecomposer
        language = TransformerDecomposer(TransformerInterpreter(replace(TransformerConfig.load(),device=opt.device)))
    neural, adapter = None,None
    if opt.perception != "classical":
        from perception.neural_detector import NeuralConfig, NeuralDetector, NeuralRegionAdapter
        config = replace(NeuralConfig.load(),device=opt.device)
        neural, adapter = NeuralDetector(config), NeuralRegionAdapter(config)
    with SimulationEnvironment(gui=not opt.direct,seed=opt.seed) as scene:
        if opt.novel:
            from .neural_scenes import build_scene
            build_scene(scene,"novel_colors",opt.seed)
        scene.step(180)
        with RGBDCamera(scene) as camera:
            frame = camera.capture()
        detections, estimates, surfaces = perception(frame,opt.perception,neural,adapter)
        objects = observe(frame,detections,estimates,base_frame(scene),opt.perception,surfaces)
    interpreted = language.decompose(opt.command)
    result = Grounder(opt.mode,clip).ground(interpreted.task,objects,frame.frame_id)
    roles = {}
    similarities = {}
    for step in result.steps:
        for role, matches in (("target",step.targets),("reference",step.references),("protected",step.constraints)):
            for match in matches:
                for oid in match.ids:
                    roles.setdefault(oid,[]).append(role)
                for rank in match.rankings:
                    if rank.similarity is not None:
                        similarities.setdefault(rank.observation_id, []).append(rank.similarity)
                if match.status == "multiple_matching_objects":
                    for rank in match.rankings:
                        roles.setdefault(rank.observation_id,[]).append("candidate")
    for match in result.global_constraints:
        for oid in match.ids:
            roles.setdefault(oid,[]).append("protected")
        for rank in match.rankings:
            if rank.similarity is not None:
                similarities.setdefault(rank.observation_id, []).append(rank.similarity)
    labels = []
    outlines = []
    palette = {"candidate": (255, 175, 50), "target": (80, 255, 110),
               "reference": (80, 220, 255), "protected": (255, 110, 215)}
    for obj in objects:
        oid = obj.observation_id
        names = tuple(dict.fromkeys(roles.get(oid, [])))
        scores = similarities.get(oid)
        score = f" sim={max(scores):.2f}" if scores else ""
        position = " ".join(f"{value:+.2f}" for value in obj.base) if obj.base is not None else "?"
        label = f"{oid} {obj.color or '?'} {'/'.join(names)}{score} base[m]={position}"
        labels.append(label)
        outlines.append(next((palette[name] for name in palette if name in names), None))
    opt.output_dir.mkdir(parents=True,exist_ok=True)
    save_png(opt.output_dir/"annotated.png",annotate(frame.rgb,detections,labels=labels,outlines=outlines))
    payload = {"language":opt.language,"perception":opt.perception,"model_init_ms":init_ms,
               "interpretation":interpreted.record(),"grounding":asdict(result),
               "observations":[{"id":o.observation_id,"world":o.world,"base":o.base,"dimensions":o.dimensions,
                                "category":o.category,"geometry":o.geometry,"surface":o.surface_world,
                                "uncertainty_m":o.uncertainty_m,"detection":o.detection.record()} for o in objects]}
    report = json.dumps(payload,indent=2,allow_nan=False)
    (opt.output_dir/"grounding.json").write_text(report+"\n",encoding="utf-8")
    print(report)

if __name__ == "__main__":
    main()
