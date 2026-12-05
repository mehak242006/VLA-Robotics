"""Replay the existing single-object cases after retrieving trusted trained weights."""
import argparse
from pathlib import Path

from examples.execution_evaluation import CASES, SEEDS, create_environment, row, write_report
from perception.supervised_detector import PROFILES, SupervisedDetector, stabilization_options


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights",type=Path,required=True)
    p.add_argument("--trust-checkpoint",action="store_true")
    p.add_argument("--environment",choices=list(CASES),action="append")
    p.add_argument("--seed",type=int,action="append")
    p.add_argument("--output",type=Path,default=Path("outputs/phase10b1/closed-loop.json"))
    p.add_argument("--demo",action="store_true")
    p.add_argument("--case",type=int,help="Zero-based case index for one demo environment")
    p.add_argument("--merge-identical-depth",action="store_true")
    p.add_argument("--profile",choices=PROFILES,default="original")
    a=p.parse_args()
    if not a.output.resolve().is_relative_to(Path("outputs").resolve()):
        p.error("Evaluation output must be under outputs/")
    if a.case is not None and (not a.demo or len(a.environment or ())!=1
                               or not 0<=a.case<len(CASES[a.environment[0]])):
        p.error("--case requires --demo and one environment with a valid case index")
    import torch
    torch.set_num_threads(2)
    options=stabilization_options(a.profile)
    options["merge_identical_depth"] |= a.merge_identical_depth
    detector=SupervisedDetector(a.weights,trusted=a.trust_checkpoint,**options)
    envs=a.environment or list(CASES)
    seeds=a.seed or SEEDS
    cases=[]
    for env in envs:
        for seed in seeds:
            index=a.case if a.case is not None else 2 if env=="office" else 0
            chosen=(CASES[env][index],) if a.demo else CASES[env]
            for case in chosen:
                with create_environment(env,seed=seed) as scene:
                    cases.append(row(scene,case,"C_supervised",("supervised_yolo","deterministic",detector,None,None),
                                     False,diagnostics=True,
                                     artifact_path=a.output.parent/"demos"/f"{env}-{seed}" if a.demo else None))
                progress=a.output.with_suffix(".json.part")
                write_report(progress,cases,[],{"checkpoint":detector.metadata["sha256"],
                             "merge_identical_depth":detector.merge_identical_depth,"profile":a.profile},envs,seeds)
                progress.replace(a.output)
                print(env,seed,case.text,cases[-1]["reason"],flush=True)


if __name__=="__main__":
    main()
