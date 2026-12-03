"""Planning-only demonstration. Physical validation has a separate explicit switch."""
import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path

import cv2
import numpy as np

from grounding.grounder import Grounder
from grounding.semantic_matcher import ClipMatcher
from language.baseline_decomposer import BaselineDecomposer
from perception.visualization import save_png
from planning.action_planner import plan_actions
from planning.robot_mask import mask_robot
from simulation.environments import create_environment, list_environments
from spatial.geometry import Tabletop
from spatial.reasoner import solve
from spatial.visualization import export
from .environment_demo import (NeuralDetector, neural_config, observed_objects, scene_observation,
                               write_detections)


def visualize(path, raw, report):
    """Project contact estimates and endpoints. Lines indicate order only."""
    frame=raw.rgbd
    image=np.pad(frame.rgb,((0,0),(0,244),(0,0)),constant_values=25)
    stages={"pre_grasp":"Pre-grasp","grasp":"Grasp","lift":"Lift",
            "transport_endpoint":"Transport endpoint","release":"Release","retreat":"Retreat"}
    def project(p):
        try:
            return tuple(round(v) for v in frame.calibration.project_world(p))
        except ValueError:
            return None
    for step in report.steps:
        for candidate in step.candidates:
            selected=step.selected_id==candidate.candidate_id
            color=(255,225,50) if selected else (240,103,80) if candidate.rejections else (90,225,230)
            for p in candidate.estimated_contacts_world:
                pixel=project(p)
                if pixel:
                    cv2.drawMarker(image,pixel,color,cv2.MARKER_CROSS,8,1)
            jaws=[project(p) for p in candidate.estimated_contacts_world]
            if selected and all(p is not None for p in jaws):
                cv2.line(image,*jaws,color,2,cv2.LINE_AA)
            prev=None
            for wp in candidate.waypoints:
                pixel=project(wp.pose.position_m)
                if pixel:
                    cv2.circle(image,pixel,4 if selected else 2,color,1)
                    if prev is not None:
                        cv2.line(image,prev,pixel,color,1,cv2.LINE_AA)
                prev=pixel
            if selected:
                for index,wp in enumerate((w for w in candidate.waypoints if w.name in stages),1):
                    pixel=project(wp.pose.position_m)
                    y=127+index*43
                    if pixel:
                        tag=(pixel[0]+(10 if index%2 else -19),pixel[1]+(12 if index%3 else -10))
                        cv2.putText(image,str(index),tag,cv2.FONT_HERSHEY_SIMPLEX,.42,color,1,cv2.LINE_AA)
                    cv2.putText(image,f"{index}  {stages[wp.name]}",(frame.width+14,y),
                                cv2.FONT_HERSHEY_SIMPLEX,.47,color,1,cv2.LINE_AA)
                    values=" ".join(f"{v:+.3f}" for v in wp.pose.position_m)
                    cv2.putText(image,values,(frame.width+33,y+17),cv2.FONT_HERSHEY_SIMPLEX,.40,
                                (215,218,224),1,cv2.LINE_AA)
    legends=(("Proposed grasp endpoints",(248,249,250)),("Yellow  selected",(255,225,50)),
             ("Orange  rejected",(240,103,80)),("Cyan  alternative",(90,225,230)),
             ("Crosses  estimated contacts",(220,222,226)),("Lines show endpoint order",(220,222,226)),
             ("World XYZ in metres",(220,222,226)))
    for i,(label,color) in enumerate(legends):
        cv2.putText(image,label,(frame.width+14,25+i*17),cv2.FONT_HERSHEY_SIMPLEX,.44,color,1,cv2.LINE_AA)
    save_png(path/"grasp_plan.png",image)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--environment",choices=list_environments(),default="benchmark")
    parser.add_argument("--direct",action="store_true")
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--command")
    parser.add_argument("--mode",choices=("classical","neural","hybrid","depth-clip"),default="classical")
    parser.add_argument("--grounding",choices=("deterministic","semantic","hybrid"),default="deterministic")
    parser.add_argument("--language",choices=("baseline","transformer"),default="baseline")
    parser.add_argument("--device",choices=("cpu","cuda","auto"),default="cpu")
    parser.add_argument("--output-dir",type=Path)
    group=parser.add_mutually_exclusive_group()
    group.add_argument("--benchmark",action="store_true")
    group.add_argument("--physical",action="store_true")
    parser.add_argument("--with-neural",action="store_true",help="Include Depth-CLIP and YOLO in the benchmark")
    opt=parser.parse_args()
    if opt.physical:
        from .grasp_experiments import experiment
        experiment()
        return
    if opt.benchmark:
        from .action_planning_evaluation import benchmark
        benchmark(opt.device,with_neural=opt.with_neural)
        return
    opt.output_dir=opt.output_dir or Path("outputs/action-planning")/opt.environment
    neural=NeuralDetector(neural_config(opt.device,opt.environment=="benchmark")) if opt.mode in {"neural","hybrid"} else None
    clip=ClipMatcher(opt.device) if opt.grounding!="deterministic" or opt.mode=="depth-clip" else None
    language=BaselineDecomposer()
    if opt.language=="transformer":
        from language.transformer_decomposer import TransformerDecomposer
        from language.transformer_parser import TransformerInterpreter,TransformerConfig
        language=TransformerDecomposer(TransformerInterpreter(replace(TransformerConfig.load(),device=opt.device)))
    with create_environment(opt.environment,gui=not opt.direct,seed=opt.seed) as scene:
        scene.step(180)
        raw=scene_observation(scene)
        joints=scene.robot.get_joint_positions()
        obs=mask_robot(raw,joints,scene.robot.get_gripper_width())
        table=Tabletop.from_config(scene.config)
        configuration=scene.config
        default=scene.spec.examples[0]
    objects=observed_objects(obs,table,opt.environment,opt.mode,neural,classifier=clip)
    task=language.decompose(opt.command or default).task
    grounding=Grounder(opt.grounding,clip if opt.grounding!="deterministic" else None).ground(task,objects,obs.rgbd.frame_id)
    graph,occupancy,spatial=solve(obs,objects,table,grounding)
    report=plan_actions(obs,objects,table,grounding,spatial,configuration,environment=opt.environment,
                        occupancy=occupancy,initial_joints=joints)
    backend={"environment":opt.environment,"perception":opt.mode,"grounding":opt.grounding,
             "language":opt.language,"device":opt.device}
    export(opt.output_dir,raw,objects,graph,occupancy,spatial,backend)
    visualize(opt.output_dir,raw,report)
    write_detections(opt.output_dir,raw,objects)
    (opt.output_dir/"action_plan.json").write_text(json.dumps({"backends":backend,**asdict(report)},
                     indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(f"{opt.environment}: {report.status}")
    for step in report.steps:
        print(step.step_id,step.status,step.selected_id or step.reasons)
    print(opt.output_dir.resolve())


if __name__=="__main__":
    main()
