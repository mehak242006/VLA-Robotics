"""Run offline one-step command interpretation without connecting to a robot."""

import argparse
import json
import time
from dataclasses import asdict, replace
from pathlib import Path

from language.baseline_parser import BaselineInterpreter
from language.transformer_parser import ModelLoadError, TransformerConfig, TransformerInterpreter


def main() -> None:
    """Read one or more commands, or run the fixed language benchmark."""
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--command")
    action.add_argument("--interactive", action="store_true")
    action.add_argument("--benchmark", action="store_true")
    parser.add_argument("--mode", choices=("transformer", "baseline"), default="transformer")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--output", type=Path, help="Save command results as JSON")
    args = parser.parse_args()
    if args.benchmark and args.mode != "transformer":
        parser.error("Benchmark evaluates both backends and requires the pretrained model")
    start = time.perf_counter_ns()
    try:
        if args.mode == "baseline":
            backend = BaselineInterpreter()
        else:
            config = TransformerConfig.load()
            if args.device:
                config = replace(config, device=args.device)
            backend = TransformerInterpreter(config)
    except (ValueError, OSError, ModelLoadError) as error:
        parser.exit(1, f"{error}\n")
    elapsed_ms = (time.perf_counter_ns() - start) / 1e6
    if args.benchmark:
        from .language_evaluation import benchmark
        from language.transformer_parser import ROOT

        weights = ROOT / backend.config.model_dir / "model.safetensors"
        benchmark(backend, elapsed_ms, {
            "configuration": asdict(backend.config), "device": backend.device,
            "model": "google/" + Path(backend.config.model_dir).name, "weights_bytes": weights.stat().st_size,
        })
        return

    records = []
    while True:
        if args.command is not None:
            command = args.command
        else:
            try:
                command = input("Instruction (blank to quit): ")
            except (EOFError, KeyboardInterrupt):
                break
            if not command.strip():
                break
        result = backend.interpret(command).record()
        records.append(result)
        print(json.dumps(result, indent=2, allow_nan=False))
        if args.command is not None:
            break
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(records, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
