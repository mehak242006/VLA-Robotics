"""Replay the existing single-object cases after retrieving trusted trained weights."""
import argparse
from pathlib import Path

from examples.execution_evaluation import CASES, SEEDS, create_environment, row, write_report
from perception.supervised_detector import SupervisedDetector


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights",type=Path,required=True)
    p.add_argument("--trust-checkpoint",action="store_true")
    p.add_argument("--environment",choices=list(CASES),action="append")
    p.add_argument("--seed",type=int,action="append")
    p.add_argument("--output",type=Path,default=Path("outputs/phase10b1/closed-loop.json"))
    a=p.parse_args()
    if not a.output.resolve().is_relative_to(Path("outputs").resolve()):
        p.error("Evaluation output must be under outputs/")
    detector=SupervisedDetector(a.weights,trusted=a.trust_checkpoint)
    envs=a.environment or list(CASES)
    seeds=a.seed or SEEDS
    cases=[]
    for env in envs:
        for seed in seeds:
            for case in CASES[env]:
                with create_environment(env,seed=seed) as scene:
                    cases.append(row(scene,case,"C_supervised",("supervised_yolo","deterministic",detector,None,None),
                                     False,diagnostics=True))
    write_report(a.output,cases,[],{"checkpoint":detector.metadata["sha256"]},envs,seeds)


if __name__=="__main__":
    main()
