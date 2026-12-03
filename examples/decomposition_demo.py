"""Print or export symbolic complex-command tasks without loading a robot."""

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter_ns

from language.baseline_decomposer import BaselineDecomposer
from language.transformer_decomposer import TransformerDecomposer
from language.transformer_parser import ModelLoadError, TransformerConfig, TransformerInterpreter


def main() -> None:
    """Run baseline or isolated pretrained decomposition from the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    input_mode = parser.add_mutually_exclusive_group(required=True)
    input_mode.add_argument("--command")
    input_mode.add_argument("--interactive", action="store_true")
    input_mode.add_argument("--benchmark", action="store_true")
    parser.add_argument("--mode", choices=("baseline", "transformer"), default="baseline")
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu")
    parser.add_argument("--output", type=Path, default=Path("outputs") / "decomposition.json")
    args = parser.parse_args()

    start = perf_counter_ns()
    try:
        if args.benchmark or args.mode == "transformer":
            config = replace(TransformerConfig.load(), device=args.device)
            interpreter = TransformerInterpreter(config)
            decomposer = TransformerDecomposer(interpreter)
        else:
            decomposer = BaselineDecomposer()
    except (ValueError, OSError, ModelLoadError) as error:
        parser.exit(1, f"{error}\n")
    initialization = (perf_counter_ns() - start) / 1e6
    if args.benchmark:
        from .decomposition_evaluation import benchmark

        benchmark(decomposer, {
            "device": interpreter.device, "initialization_ms": initialization,
            "language_config": asdict(config), "decomposition_config": asdict(decomposer.config),
        })
        return

    records = []
    while True:
        if args.command is not None:
            instruction = args.command
        else:
            try:
                instruction = input("Instruction (blank to quit): ")
            except (EOFError, KeyboardInterrupt):
                break
            if not instruction.strip():
                break
        record = decomposer.decompose(instruction).record()
        records.append(record)
        print(json.dumps(record, indent=2, allow_nan=False))
        if args.command is not None:
            break
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(records, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
