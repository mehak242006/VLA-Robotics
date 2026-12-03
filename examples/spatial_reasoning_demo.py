"""Capture a scene and generate geometric object destinations without robot motion."""
import argparse
from dataclasses import replace
from pathlib import Path

from grounding.grounder import Grounder
from grounding.scene_objects import observe
from grounding.semantic_matcher import ClipMatcher
from language.baseline_decomposer import BaselineDecomposer
from perception import RGBDCamera
from simulation import SimulationEnvironment
from spatial.contracts import Observation
from spatial.geometry import Tabletop
from spatial.reasoner import solve
from spatial.visualization import export
from .grounding_demo import base_frame, perception


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--direct", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--command", default="Move the blue block to the right of the green cube")
    parser.add_argument("--language", choices=("baseline", "transformer"), default="baseline")
    parser.add_argument("--perception", choices=("classical", "neural", "hybrid"), default="classical")
    parser.add_argument("--mode", choices=("deterministic", "semantic", "hybrid"), default="deterministic")
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu")
    parser.add_argument("--novel", action="store_true")
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/spatial"))
    opt = parser.parse_args()
    if opt.benchmark:
        from .spatial_evaluation import benchmark
        benchmark(opt.mode, opt.device)
        return
    matcher = ClipMatcher(opt.device) if opt.mode != "deterministic" else None
    language = BaselineDecomposer()
    if opt.language == "transformer":
        from language.transformer_parser import TransformerConfig, TransformerInterpreter
        from language.transformer_decomposer import TransformerDecomposer
        language = TransformerDecomposer(TransformerInterpreter(replace(TransformerConfig.load(), device=opt.device)))
    neural, adapter = None, None
    if opt.perception != "classical":
        from perception.neural_detector import NeuralConfig, NeuralDetector, NeuralRegionAdapter
        config = replace(NeuralConfig.load(), device=opt.device)
        neural, adapter = NeuralDetector(config), NeuralRegionAdapter(config)
    with SimulationEnvironment(gui=not opt.direct, seed=opt.seed) as scene:
        if opt.novel:
            from .neural_scenes import build_scene
            build_scene(scene, "novel_colors", opt.seed)
        scene.step(180)
        with RGBDCamera(scene) as camera:
            frame = camera.capture()
        detections, estimates, surfaces = perception(frame, opt.perception, neural, adapter)
        obs = Observation(f"seed-{opt.seed}-{'novel' if opt.novel else 'default'}", frame, base_frame(scene))
        objects = observe(frame, detections, estimates, obs.base, opt.perception, surfaces)
        table = Tabletop.from_config(scene.config)
    task = language.decompose(opt.command).task
    grounded = Grounder(opt.mode, matcher).ground(task, objects, frame.frame_id)
    graph, occupancy, result = solve(obs, objects, table, grounded)
    export(opt.output_dir, obs, objects, graph, occupancy, result,
           {"perception": opt.perception, "language": opt.language, "grounding": opt.mode,
            "requested_device": opt.device, "clip_device": matcher.device if matcher else None})
    print(result.status)
    for step in result.steps:
        print(step.step_id, step.status, step.selected.world_pose.position_m if step.selected else step.explanation)


if __name__ == "__main__":
    main()
