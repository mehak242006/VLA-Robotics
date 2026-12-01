"""Launch the Phase 1 simulator in GUI or DIRECT mode."""

import argparse
import time
from pathlib import Path

from simulation.environment import DEFAULT_CONFIG, SimulationEnvironment


def main() -> None:
    """Parse CLI options and run the fixed-step simulation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--direct", action="store_true", help="Run without a window")
    parser.add_argument("--steps", type=int, help="Stop after this many physics steps")
    parser.add_argument("--seed", type=int, help="Override the configured seed")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()
    if args.steps is not None and args.steps < 0:
        parser.error("--steps must be nonnegative")

    try:
        with SimulationEnvironment(
            gui=not args.direct, config_path=args.config, seed=args.seed,
        ) as environment:
            if args.direct:
                environment.step(240 if args.steps is None else args.steps)
                return

            completed_steps = 0
            while environment.is_connected and (
                args.steps is None or completed_steps < args.steps
            ):
                environment.step()
                completed_steps += 1
                time.sleep(environment.time_step)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
