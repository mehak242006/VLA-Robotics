"""Planning-only Phase 7B demonstration, with explicit controlled experiment switches."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

import cv2

from grounding.grounder import Grounder
from grounding.semantic_matcher import ClipMatcher
from language.baseline_decomposer import BaselineDecomposer
from perception.visualization import save_png
from planning.action_planner import plan_actions
from planning.motion_planner import motion_from_actions
from planning.motion_schema import RobotState
from planning.robot_mask import mask_robot
from simulation.environments import create_environment,list_environments
from spatial.geometry import Tabletop
from spatial.reasoner import solve
from spatial.visualization import export
from .environment_demo import NeuralDetector, neural_config, observed_objects, scene_observation


def snapshot(scene,raw):
    return RobotState(scene.robot.get_joint_positions(),scene.robot.get_joint_velocities(),
                      scene.robot.get_gripper_width(),f"{raw.episode_id}:{raw.rgbd.frame_id}",
                      raw.rgbd.frame_id,raw.rgbd.simulation_time)


def save_plan(path,result):
    path.mkdir(parents=True,exist_ok=True)
    (path/"motion_plan.json").write_text(json.dumps(asdict(result),indent=2,allow_nan=False)+"\n",encoding="utf-8")


def visualize(path,frame,result):
    """Render a TCP projection. It is not the joint-space tree."""
    canvas=frame.rgb.copy()
    colors=((255,218,72),(100,230,240),(104,222,118),(239,138,245))
    for i,segment in enumerate(result.segments):
        color=colors[i%len(colors)]
        prev=None
        begin=None
        for sample in segment.samples:
            if sample.tcp is None:
                continue
            try:
                pt=tuple(round(x) for x in frame.calibration.project_world(sample.tcp.position_m))
            except ValueError:
                prev=None
                continue
            if begin is None:
                begin=pt
                cv2.circle(canvas,pt,5,color,1,cv2.LINE_AA)
            if prev:
                cv2.line(canvas,prev,pt,color,2,cv2.LINE_AA)
            if sample.object_pose is not None and segment.phase=="carrying":
                try:
                    carried=tuple(round(x) for x in frame.calibration.project_world(sample.object_pose.position_m))
                    cv2.circle(canvas,carried,2,(255,160,82),-1)
                except ValueError:
                    pass
            prev=pt
        if prev:
            cv2.circle(canvas,prev,5,color,2,cv2.LINE_AA)
    cv2.rectangle(canvas,(0,0),(canvas.shape[1],45),(19,23,31),-1)
    cv2.putText(canvas,f"{result.status} | {result.duration_s:.2f} s | {result.collision_checks} collision queries",
                (8,17),cv2.FONT_HERSHEY_SIMPLEX,.42,(250,250,250),1,cv2.LINE_AA)
    cv2.putText(canvas,"TCP projection | circles: segment ends | orange: predicted payload center",
                (8,36),cv2.FONT_HERSHEY_SIMPLEX,.40,(230,230,230),1,cv2.LINE_AA)
    save_png(path/"tcp_trajectory.png",canvas)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--environment",choices=list_environments(),default="benchmark")
    parser.add_argument("--direct",action="store_true")
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--command")
    parser.add_argument("--mode",choices=("classical","depth-clip","hybrid","neural"),default="classical")
    parser.add_argument("--device",choices=("cpu","cuda","auto"),default="cpu")
    parser.add_argument("--output-dir",type=Path)
    parser.add_argument("--with-neural",action="store_true",help="Include Depth-CLIP and YOLO benchmark pipelines")
    group=parser.add_mutually_exclusive_group()
    group.add_argument("--physical",action="store_true")
    group.add_argument("--benchmark",action="store_true")
    group.add_argument("--obstacle-demo",action="store_true")
    args=parser.parse_args()
    if args.physical:
        from .motion_experiments import experiment
        experiment()
        return
    if args.benchmark:
        from .motion_evaluation import benchmark
        benchmark(args.device,with_neural=args.with_neural)
        return
    if args.obstacle_demo:
        from .motion_fixtures import obstacle_demo
        obstacle_demo(args.seed,direct=args.direct)
        return
    output=args.output_dir or Path("outputs/motion-planning")/args.environment
    model=NeuralDetector(neural_config(args.device,args.environment=="benchmark")) if args.mode in {"hybrid","neural"} else None
    clip=ClipMatcher(args.device) if args.mode=="depth-clip" else None
    with create_environment(args.environment,seed=args.seed,gui=not args.direct) as scene:
        scene.step(180)
        raw=scene_observation(scene)
        state=snapshot(scene,raw)
        obs=mask_robot(raw,state.positions_rad,state.jaw_width_m)
        table=Tabletop.from_config(scene.config)
        config=scene.config
        command=args.command or scene.spec.examples[0]
    objects=observed_objects(obs,table,args.environment,args.mode,model,classifier=clip)
    task=BaselineDecomposer().decompose(command).task
    grounded=Grounder("hybrid" if clip else "deterministic",clip).ground(task,objects,obs.rgbd.frame_id)
    graph,occupancy,spatial=solve(obs,objects,table,grounded)
    actions=plan_actions(obs,objects,table,grounded,spatial,config,environment=args.environment,
                         occupancy=occupancy,initial_joints=state.positions_rad)
    result=motion_from_actions(obs,objects,table,config,occupancy,actions,state,seed=args.seed)
    export(output,raw,objects,graph,occupancy,spatial,{"perception":args.mode,"motion":"rrt_connect"})
    save_plan(output,result)
    visualize(output,raw.rgbd,result)
    print(result.status,result.reasons)
    for segment in result.segments:
        print(segment.name,segment.search.algorithm,segment.search.status,segment.audit,segment.reasons)
    print(output.resolve())


if __name__=="__main__":
    main()
