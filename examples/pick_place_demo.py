"""Run or benchmark physical pick-and-place for the tabletop blocks."""

import argparse
import json
import math
import statistics
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from simulation import SimulationEnvironment
from simulation.cartesian import Position
from simulation.objects import BLOCK_COLORS
from simulation.placement import PickPlaceResult

from .grasping_demo import ContactMonitoringScene, block_estimate


BENCHMARK_LAYOUTS = (
    (7, (0.14, -0.10)),
    (42, (0.17, 0.07)),
    (101, (0.07, 0.04)),
    (137, (0.29, -0.06)),
)


def choose_destination(
    scene: SimulationEnvironment, body: int, source: Position, dimensions: Position,
    yaw: float | None,
) -> tuple[float, float]:
    """Select a free, reachable tabletop location away from the source."""
    for _, destination in BENCHMARK_LAYOUTS:
        if math.dist(source[:2], destination) < 2 * max(dimensions[:2]):
            continue
        try:
            scene.pick_place.plan(body, dimensions, destination, yaw=yaw)
        except ValueError:
            continue
        return destination
    raise ValueError("No default destination is clear and reachable")


def report(result: PickPlaceResult) -> None:
    """Print placement status and measured endpoint errors."""
    print("Placement verified" if result.success else f"Failed during {result.failure_stage}: {result.failure_reason}")
    print(f"Requested object center {result.destination} m, measured {result.final_position} m")
    if result.horizontal_error is not None:
        print(
            f"Horizontal {result.horizontal_error * 1000:.2f} mm, vertical "
            f"{result.vertical_error * 1000:.2f} mm, overall {result.placement_error * 1000:.2f} mm"
        )
    if result.orientation_error is not None:
        print(f"Orientation error {result.orientation_error:.4f} rad")
    print(f"Simulated {result.simulated_seconds:.3f} s, wall clock {result.wall_seconds:.3f} s")


def benchmark(output: Path | None) -> None:
    """Run all four colors in four fresh layouts and optionally save all trials."""
    trials = []
    results = []
    failure_stages: Counter[str] = Counter()
    failure_kinds: Counter[str] = Counter()
    for seed, destination in BENCHMARK_LAYOUTS:
        for color in BLOCK_COLORS:
            with ContactMonitoringScene(seed=seed) as scene:
                scene.step(180)
                body = scene.block_ids[color]
                scene.target_id = body
                source, dimensions = block_estimate(scene, body)
                result = scene.pick_place.pick_and_place(body, source, dimensions, destination)
                results.append(result)
                if result.failure_stage is not None:
                    failure_stages[result.failure_stage] += 1
                    failure_kinds[result.failure_kind or "unknown"] += 1
                pairs = sorted(scene.unexpected_contacts)
                trials.append({
                    "seed": seed, "block": color, "source": source,
                    "requested_xy": destination, "transport_distance_m": math.dist(source[:2], destination),
                    "unexpected_robot_contacts": pairs, "result": asdict(result),
                })
                print(f"Seed {seed}, {color}, source {tuple(round(v, 4) for v in source)} m")
                report(result)
                print(f"Unexpected robot contact pairs {pairs}")

    errors = [r.placement_error for r in results if r.success and r.placement_error is not None]
    horizontal = [r.horizontal_error for r in results if r.success and r.horizontal_error is not None]
    summary = {
        "attempts": len(results), "successes": sum(r.success for r in results),
        "failure_stages": dict(failure_stages), "failure_kinds": dict(failure_kinds),
        "unexpected_contact_attempts": sum(bool(t["unexpected_robot_contacts"]) for t in trials),
        "mean_simulated_seconds": statistics.mean(r.simulated_seconds for r in results),
        "mean_wall_seconds": statistics.mean(r.wall_seconds for r in results),
        "successful_placement_error_m": {
            "mean": statistics.mean(errors), "median": statistics.median(errors), "max": max(errors),
        } if errors else None,
        "successful_horizontal_error_m": {
            "mean": statistics.mean(horizontal), "median": statistics.median(horizontal), "max": max(horizontal),
        } if horizontal else None,
    }
    print(f"Successful placements {summary['successes']}/{summary['attempts']}")
    print(json.dumps(summary, indent=2))
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps({"summary": summary, "trials": trials}, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    """Run the selected demo or the fixed DIRECT benchmark."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--direct", action="store_true", help="Run without a window")
    parser.add_argument("--block", choices=BLOCK_COLORS, default="red")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--destination", nargs="+", type=float, help="World object center X Y [Z] in meters")
    parser.add_argument("--yaw", type=float, help="Optional upright object yaw in radians")
    parser.add_argument("--benchmark", action="store_true", help="Run the 16-trial DIRECT benchmark")
    parser.add_argument("--output", type=Path, help="Save individual benchmark results to JSON")
    args = parser.parse_args()
    if args.output is not None and not args.benchmark:
        parser.error("--output requires --benchmark")
    if args.benchmark:
        benchmark(args.output)
        return

    try:
        with SimulationEnvironment(gui=not args.direct, seed=args.seed) as scene:
            scene.step(180)
            body = scene.block_ids[args.block]
            position, dimensions = block_estimate(scene, body)
            destination = args.destination
            if destination is None:
                destination = choose_destination(scene, body, position, dimensions, args.yaw)
            print(f"Initial {args.block} block position {position} m")
            result = scene.pick_place.pick_and_place(body, position, dimensions, destination, yaw=args.yaw)
            report(result)
            if not result.success:
                parser.exit(1)
            scene.robot.move_home()
            print("Returned home")
    except (ValueError, TimeoutError) as error:
        parser.exit(1, f"{error}\n")
    except KeyboardInterrupt:
        parser.exit(130)


if __name__ == "__main__":
    main()
