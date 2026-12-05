"""Run or plan a single simulated task, with explicit model and failure controls."""
import argparse
from dataclasses import replace
from pathlib import Path
import signal
from threading import Event

from execution.artifacts import export
from execution.interventions import Injection
from execution.schema import Result
from execution.task_executor import TaskExecutor
from examples.environment_demo import NeuralDetector,neural_config
from grounding.semantic_matcher import ClipMatcher
from simulation.environments import create_environment,list_environments


def load_backends(mode,grounding,language,device,environment=None,*,supervised_weights=None,trust_checkpoint=False,
                  supervised_profile="original"):
    neural=NeuralDetector(neural_config(device,environment=="benchmark")) if mode in {"neural","hybrid"} else None
    if mode=="supervised_yolo":
        from perception.supervised_detector import SupervisedDetector, stabilization_options
        neural=SupervisedDetector(supervised_weights,device=device,trusted=trust_checkpoint,
                                  **stabilization_options(supervised_profile))
    clip=ClipMatcher(device) if mode=="depth-clip" or grounding!="deterministic" else None
    parser=None
    if language=="transformer":
        from language.transformer_decomposer import TransformerDecomposer
        from language.transformer_parser import TransformerConfig,TransformerInterpreter
        parser=TransformerDecomposer(TransformerInterpreter(replace(TransformerConfig.load(),device=device)))
    return neural,clip,parser


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--environment",choices=list_environments(),default="benchmark")
    parser.add_argument("--direct",action="store_true")
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--command")
    parser.add_argument("--mode",choices=("classical","neural","hybrid","depth-clip","supervised_yolo"),default="classical")
    parser.add_argument("--supervised-weights",type=Path)
    parser.add_argument("--supervised-profile",choices=("original","stabilized"),default="original")
    parser.add_argument("--trust-checkpoint",action="store_true")
    parser.add_argument("--grounding",choices=("deterministic","semantic","hybrid"),default="deterministic")
    parser.add_argument("--language",choices=("baseline","transformer"),default="baseline")
    parser.add_argument("--device",choices=("cpu","cuda","auto"),default="cpu")
    parser.add_argument("--plan-only",action="store_true")
    parser.add_argument("--benchmark",action="store_true")
    parser.add_argument("--with-neural",action="store_true")
    parser.add_argument("--failure-demo",action="store_true")
    parser.add_argument("--no-recovery",action="store_true")
    parser.add_argument("--output-dir",type=Path)
    args=parser.parse_args()
    if args.benchmark:
        from .execution_evaluation import benchmark
        benchmark(with_neural=args.with_neural,device=args.device)
        return
    command=args.command or ("Pick up the red cube" if args.failure_demo else None)
    stop=Event()
    try:
        detector,clip,language=load_backends(args.mode,args.grounding,args.language,args.device,args.environment,
                                          supervised_weights=args.supervised_weights,trust_checkpoint=args.trust_checkpoint,
                                          supervised_profile=args.supervised_profile)
    except (ImportError,FileNotFoundError,RuntimeError,ValueError) as exc:
        result=Result("backend-initialization",command or "",args.environment,args.seed,
                      dict(language=args.language,perception=args.mode,grounding=args.grounding,device=args.device),
                      status="failed",reason="unavailable_required_model")
        result.monitoring["backend_error"]=f"{type(exc).__name__}: {exc}"
        path=args.output_dir or Path("outputs/execution")/args.environment
        export(path,result,())
        print(result.status,result.reason,path.resolve())
        return
    with create_environment(args.environment,seed=args.seed,gui=not args.direct) as scene:
        scene.step(180)
        injection=Injection("stale_observation",scene) if args.failure_demo else None
        executor=TaskExecutor(scene,language=language,perception=args.mode,grounding=args.grounding,
                              detector=detector,clip=clip,recovery=not args.no_recovery,cancel=stop.is_set,
                              intervention=injection,backends=dict(language=args.language,perception=args.mode,
                                                                  grounding=args.grounding,device=args.device))
        previous_signal=signal.signal(signal.SIGINT,lambda *_:stop.set())
        try:
            result=executor.run(command or scene.spec.examples[0],plan_only=args.plan_only)
        finally:
            signal.signal(signal.SIGINT,previous_signal)
        path=args.output_dir or Path("outputs/execution")/("failure-demo" if args.failure_demo else args.environment)
        export(path,result,executor.snapshots)
        print(result.status,result.reason,"attempts",result.attempts,"sim seconds",round(result.elapsed_sim_s,2))
        print(path.resolve())


if __name__=="__main__":
    main()
