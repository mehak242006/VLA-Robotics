"""Read-only baseline analysis and matched execution replay for Phase 8."""
import argparse
from collections import Counter
import json
from pathlib import Path

from examples.execution_evaluation import CASES, TaskExecutor, create_environment, injected_cases, load_backends, row, summarize

BASELINE = Path("benchmarks/phase8.json")
PRINCIPAL = ("A_controlled", "B_classical", "C_classical")
CASE_BY_ID = {(env, case.text): case for env, cases in CASES.items() for case in cases}
STAGES = ("instruction_interpretation", "supported_task_validation", "target_detection",
          "reference_detection", "localization", "grounding", "spatial_goal_generation",
          "destination_feasibility", "grasp_generation", "grasp_endpoint_validation",
          "motion_planning", "independent_trajectory_validation", "runtime_preflight",
          "physical_execution", "grasp_verification", "retention", "transport", "release",
          "retreat", "final_reassociation", "final_semantics", "independent_task_success",
          "joint_completion")

# These reasons localize a failure to an interval in the historical schema.
FAILURE_INTERVALS = {
    "unsupported_action": (0, 1), "phase9_orchestration_pending": (0, 1),
    "ambiguous_language": (0, 0), "incomplete": (0, 0),
    "object_not_found": (2, 2), "missing_reference": (3, 3),
    "unsupported_attribute": (2, 5), "unsupported": (0, 1),
    "ambiguous_target": (2, 5), "ambiguous_reference": (3, 5),
    "insufficient_geometry": (4, 5), "insufficient_localization": (4, 5),
    "unsupported_geometry": (8, 8), "incompatible_gripper": (8, 8),
    "missing_destination": (6, 7), "no_valid_grasp": (8, 9),
    "endpoint_or_local_collision": (9, 10), "invalid_start": (10, 10),
    "unknown_depth": (10, 10), "trajectory_validation_failed": (10, 10),
    "final_goal_unconfirmed": (19, 20), "placement_not_verified": (19, 20),
    "initial_goal_unconfirmed": (19, 20),
}


def trial_id(record):
    return "|".join(str(record[key]) for key in ("setting", "environment", "seed", "command"))


def replays(records):
    models = {setting: ("classical", "deterministic", None, None, None) for setting in PRINCIPAL}
    if any(r["setting"] not in PRINCIPAL for r in records):
        import torch
        torch.set_num_threads(min(2, torch.get_num_threads()))
        detector, clip, language = load_backends("hybrid", "hybrid", "transformer", "cpu")
        models.update(C_yolo=("hybrid", "deterministic", detector, None, None),
                      C_depth_clip=("depth-clip", "hybrid", None, clip, None),
                      C_transformer=("classical", "deterministic", None, None, language))
    for old in records:
        case = CASE_BY_ID[old["environment"], old["command"]]
        with create_environment(old["environment"], seed=old["seed"]) as scene:
            yield row(scene, case, old["setting"], models[old["setting"]], False, diagnostics=True)


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def final_miss(record):
    return record["motor_started"] and record["independent_success"] and not record["runtime_success"]


def stage_evidence(record, stage):
    name = STAGES[stage]
    case = CASE_BY_ID[record["environment"], record["command"]]
    if (name == "reference_detection" and not case.refs
            or name in {"destination_feasibility", "transport", "release", "retreat"} and case.action not in {"move", "place"}):
        return "not_applicable"
    direct = {
        "physical_execution": record["motor_started"],
        "independent_task_success": record["independent_success"],
        "joint_completion": record["completed"],
    }
    if name in direct:
        return "pass" if direct[name] else "fail"
    if name == "grasp_verification" and record["grasp_attempted"]:
        return "pass" if record["grasp_verified"] else "fail"
    if name == "retention" and record["retained"]:
        return "pass"
    if name == "release" and record["release_observed"]:
        return "pass"
    if name in {"final_reassociation", "final_semantics"} and record["runtime_success"]:
        return "pass"
    if name == "independent_trajectory_validation":
        return "unrecorded"
    events = record.get("stages", ())
    if events:
        passed_events = {
            "grounding": ("target_grounded", None),
            "runtime_preflight": ("trajectory_validated", None),
            "transport": ("motion_segment_completed", "pre_release_to_release"),
            "retreat": ("motion_segment_completed", "release_open_to_retreat"),
        }
        if name in passed_events:
            event, reason = passed_events[name]
            if any(e["event"] == event and (reason is None or e["reason"] == reason) for e in events):
                return "pass"
        if name == "runtime_preflight" and any(e["event"] == "plan_invalidated" for e in events):
            return "fail"
    if record["motor_started"] and stage < 13:
        return "pass"
    limits = FAILURE_INTERVALS.get(record["reason"])
    if limits is not None:
        first, last = limits
        if stage < first:
            return "pass"
        if stage > last:
            return "not_reached"
        if first == last:
            return "fail"
    return "unrecorded"


def funnel(records):
    result = {}
    for index, stage in enumerate(STAGES):
        categories = {name: [] for name in ("pass", "fail", "not_reached", "not_applicable", "unrecorded")}
        for record in records:
            categories[stage_evidence(record, index)].append(record)
        passed, failed = len(categories["pass"]), len(categories["fail"])
        entered = passed + failed
        result[stage] = {
            "known_entering": entered, "known_passing": passed, "known_failing": failed,
            "not_reached": len(categories["not_reached"]), "unrecorded": len(categories["unrecorded"]),
            "not_applicable": len(categories["not_applicable"]),
            "conditional_success": [passed, entered], "overall_success_lower_bound": [passed, len(records)],
            "primary_failure_reasons": Counter(r["reason"] for r in categories["fail"]),
            "secondary_failure_reasons": Counter(reason for r in categories["fail"]
                                                 for reason in r["failures"] if reason != r["reason"]),
            "representative_trials": [trial_id(r) for r in categories["fail"][:3]],
        }
    return result


def analyze(data):
    records = data["trials"]
    identifiers = {trial_id(r) for r in records}
    if len(identifiers) != len(records):
        raise ValueError("Duplicate Phase 8 trial identifiers")
    settings = {}
    for setting, original_summary in data["summary"].items():
        selected = [r for r in records if r["setting"] == setting]
        reasons = {}
        for record in selected:
            if record["completed"]:
                continue
            entry = reasons.setdefault(record["reason"], {"count": 0, "examples": [], "secondary": Counter()})
            entry["count"] += 1
            if len(entry["examples"]) < 3:
                entry["examples"].append(trial_id(record))
            entry["secondary"].update(reason for reason in record["failures"] if reason != record["reason"])
        settings[setting] = {
            "cases": len(selected),
            "funnel": funnel(selected),
            "terminal_reasons": reasons,
            "household_and_office": {trial_id(r): r["reason"] for r in selected
                                     if r["environment"] in ("household", "office")},
            "independent_after_motion_verifier_misses": [trial_id(r) for r in selected if final_miss(r)],
            "baseline_metrics": original_summary,
        }
    controlled = [r for r in records if r["setting"] == PRINCIPAL[0]]
    return {"source": str(BASELINE), "record_count": len(records), "fault_count": len(data["fault_trials"]),
            "funnel_method": "Direct outcomes and conservative implications of terminal reasons. Unrecorded steps require instrumented replay. Independent final checks cover all rows, including unactuated placements.",
            "controlled_cohorts": dict(Counter(r["kind"] for r in controlled)),
            "controlled_feasibility_labels": dict(Counter(r["feasibility"] for r in controlled)),
            "settings": settings}


def physical_slip():
    """External-load challenge with evaluator-only before/after contact evidence."""
    import pybullet as p

    records = []
    for recovery in (False, True):
        with create_environment("benchmark", seed=42) as scene:
            scene.step(180)
            body = scene.block_ids["blue"]
            fingers = {joint.index for joint in scene.robot.finger_joints}
            experiment = {"attempted": False, "recovery_enabled": recovery}

            def measure():
                contacts = p.getContactPoints(scene.robot_id, body, physicsClientId=scene.client_id)
                position, _ = p.getBasePositionAndOrientation(body, physicsClientId=scene.client_id)
                return {"z_m": position[2], "pad_contacts": sorted({c[3] for c in contacts
                                                                     if c[3] in fingers and c[9] > .13})}

            def load(stage, executor):
                if stage != "before_lift_to_transport_endpoint" or experiment["attempted"]:
                    return
                experiment["attempted"] = True
                experiment["before"] = measure()
                for _ in range(24):
                    p.applyExternalForce(body, -1, (0., 0., -65.), (0., 0., 0.),
                                         p.LINK_FRAME, physicsClientId=scene.client_id)
                    scene.step()
                    if not measure()["pad_contacts"]:
                        break
                experiment["after"] = measure()

            result = TaskExecutor(scene, recovery=recovery, intervention=load).run(
                "Move the blue block to the right of the green cube")
            experiment.update(status=result.status, reason=result.reason, recovery_attempts=len(result.recovery),
                              events=[dict(event=e.name, state=e.state, reason=e.reason) for e in result.events])
            before, after = experiment.get("before"), experiment.get("after")
            experiment["confirmed_loss"] = bool(before and after and set(before["pad_contacts"]) == fingers
                                                and not after["pad_contacts"]
                                                and before["z_m"] - after["z_m"] > .01)
            records.append(experiment)
    return records


def package_coverage():
    """Audit the sampled tabletop regions that make the package plan conditional."""
    from unittest.mock import patch
    from examples.execution_investigations import unknown_depth
    from planning.validation import DepthGuard
    from spatial.geometry import Rect

    records = []
    for viewpoint, height in ((False, None), (True, None), ("opposite", None), (False, .16), (False, .19)):
        unknown = Counter()
        examples = []

        class RecordingGuard(DepthGuard):
            def checks(self, lo, hi, excluded):
                hit, unseen = super().checks(lo, hi, excluded)
                if unseen:
                    reason = self.occupancy.classify(Rect(lo[0], lo[1], hi[0], hi[1]), excluded)
                    unknown[reason] += 1
                    if len(examples) < 8:
                        examples.append(dict(low=lo, high=hi, reason=reason))
                return hit, unseen

        with patch("planning.validation.DepthGuard", RecordingGuard):
            record, = unknown_depth((viewpoint,), lift_height=height)
        records.append(record | {"lift_height_override_m": height,
                                 "unknown_guard_checks": dict(unknown), "sampled_bounds_m": examples})
    return records


def demo(name, output):
    if name == "office-controlled":
        setting, env, seed, index, fault = "A_controlled", "office", 1264, 2, None
        case = CASES[env][index]
    elif name in ("apple-rejection", "household-controlled"):
        setting, env, seed, fault = "A_controlled", "household", 1260, None
        index = 1 if name == "apple-rejection" else 0
        case = CASES[env][index]
    else:
        setting, seed = "C_classical", 42
        fault, env, case = next(trial for trial in injected_cases() if trial[0] == name)
    with create_environment(env, seed=seed) as scene:
        record = row(scene, case, setting, ("classical", "deterministic", None, None, None),
                     bool(fault), fault, diagnostics=True, artifact_path=output)
    save(output / "independent.json", record)
    print(record["status"], record["reason"], "independent_success", record["independent_success"])


def balanced_cases(baseline):
    """Fixed supplemental samples drawn from separately labeled original cohorts."""
    controlled = [r for r in baseline["trials"] if r["setting"] == "A_controlled"]
    criteria = {
        "physically_witnessed": lambda r: r["motor_started"] and r["independent_success"],
        "unsupported": lambda r: r["kind"] == "unsupported",
        "ambiguous": lambda r: r["kind"] == "ambiguous",
        "aperture_incompatible": lambda r: r["reason"] == "incompatible_gripper",
        "safety_rejection": lambda r: r["reason"] == "unknown_depth",
        "unknown_feasibility": lambda r: r["kind"] == "plan" and r["feasibility"] == "unknown"
                                         and r["reason"] == "no_valid_grasp",
    }
    cohorts = {}
    for name, include in criteria.items():
        unique_families = {}
        for record in controlled:
            if include(record):
                unique_families.setdefault((record["environment"], record["command"]), record)
        cohorts[name] = list(unique_families.values())[:2]
    return cohorts


def comparison(old_rows, new_rows):
    old_matched = {trial_id(record): record for record in old_rows}
    matched = [old_matched.get(trial_id(record)) for record in new_rows]
    if any(record is None for record in matched):
        raise ValueError("Unmatched original trial")
    return {
        "coverage": [len(new_rows), len(old_rows)],
        "baseline_on_matched_cases": summarize(matched) if matched else None,
        "stabilized": summarize(new_rows) if new_rows else None,
        "improved": [trial_id(new) for old, new in zip(matched, new_rows) if not old["completed"] and new["completed"]],
        "regressed": [trial_id(new) for old, new in zip(matched, new_rows) if old["completed"] and not new["completed"]],
        "wall_time_budget_failures": [trial_id(new) for new in new_rows if new["reason"] == "execution_timeout"],
    }


def assemble(baseline, directory):
    def read(name):
        path = directory / f"stabilization-{name}.json"
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else []

    principal_rows = [r for env in CASES for r in read(env)]
    neural_rows = read("neural")
    holdout = read("holdout")
    faults = read("faults")
    verification_before = read("before")
    verification_after = read("after")
    balanced = read("balanced")
    before = baseline["trials"]
    calibration_trials = principal_rows + neural_rows
    historical_witnesses = {trial_id(r) for r in before if r["feasibility"] == "positive_execution_witness"}
    for record in calibration_trials:
        if trial_id(record) in historical_witnesses:
            record["feasibility"] = "positive_execution_witness"
    for record in holdout:
        if record["grasp_verified"] and record["independent_success"] and (record["held"] or record["independent_release"]):
            record["feasibility"] = "positive_execution_witness"
    settings = {}
    for setting in baseline["summary"]:
        old = [r for r in before if r["setting"] == setting]
        new = [r for r in calibration_trials if r["setting"] == setting]
        settings[setting] = comparison(old, new)
        settings[setting]["funnel"] = funnel(new)
        settings[setting]["verification_recall_after_motion"] = [
            sum(r["completed"] for r in new), sum(r["motor_started"] and r["independent_success"] for r in new)]
        witnessed = [r for r in new if r["feasibility"] == "positive_execution_witness"]
        settings[setting]["physical_success_on_historical_witness_subset"] = [
            sum(r["motor_started"] and r["independent_success"] for r in witnessed), len(witnessed)]
    return {
        "baseline": str(BASELINE), "identical_trial_comparison": settings,
        "verification_replays": {"before": verification_before, "after": verification_after},
        "trials": calibration_trials, "faults": faults, "historical_faults": baseline["fault_trials"],
        "fault_metrics": {
            setting: summarize(selected)
            for setting in ("no_recovery", "recovery_enabled")
            if (selected := [r for r in faults if r["setting"] == setting])
        },
        "external_load_fault": read("slip"),
        "package_coverage": read("coverage"),
        "household_grasp_replay": read("household-audit"),
        "household_raised_grasp_replay": read("household-raised"),
        "phase7b_regression_replay": read("regression-audits"),
        "balanced_cohorts": {cohort: {"completed_cases": sum(r["completed"] for r in balanced if r["supplemental_cohort"] == cohort),
                                      "scored_cases": sum(r["supplemental_cohort"] == cohort for r in balanced),
                                      "planned_cases": len(candidates)}
                             for cohort, candidates in balanced_cases(baseline).items()},
        "balanced_trials": balanced,
        "holdout": {"coverage": [len(holdout), 120], "trials": holdout,
                    "metrics": summarize(holdout) if holdout else None,
                    "authored_cohorts": Counter(r["kind"] for r in holdout)},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("audit", "verification", "principal", "neural", "holdout", "slip",
                                         "coverage", "merge", "demo", "balanced", "refresh-grasps"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--environment", choices=CASES)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--resume", action="store_true", help="Reuse saved trials and rerun wall-time failures")
    parser.add_argument("--demo", choices=("office-controlled", "household-controlled", "apple-rejection",
                                           "temporary_dropout", "stale_observation"))
    options = parser.parse_args()
    if options.output.resolve() == BASELINE.resolve():
        parser.error("The historical benchmark is read-only")
    if options.mode == "demo":
        if options.demo is None:
            parser.error("demo mode requires --demo")
        demo(options.demo, options.output)
        return
    if options.mode == "slip":
        save(options.output, physical_slip())
        return
    if options.mode == "coverage":
        save(options.output, package_coverage())
        return
    baseline = json.loads(BASELINE.read_text(encoding="utf-8"))
    if options.mode == "audit":
        save(options.output, analyze(baseline))
        return
    if options.mode == "merge":
        save(options.output, assemble(baseline, Path("outputs/execution")))
        return
    if options.mode == "balanced":
        results = []
        for cohort, candidates in balanced_cases(baseline).items():
            for record in replays(candidates):
                results.append(dict(record, supplemental_cohort=cohort))
                save(options.output, results)
        return
    if options.mode == "refresh-grasps":
        complete = json.loads(options.output.read_text(encoding="utf-8"))
        affected = [r for r in complete if r["geometry"] == "upright_cylinder_fit"
                    and r["reason"] in {"no_valid_grasp", "endpoint_or_local_collision"}]
        replacements = {trial_id(r): r for r in replays(affected)}
        save(options.output, [replacements.get(trial_id(r), r) for r in complete])
        return
    eligible = set(baseline["summary"]) - set(PRINCIPAL) if options.mode == "neural" else set(PRINCIPAL)
    selected = [r for r in baseline["trials"] if r["setting"] in eligible
                and (options.environment is None or r["environment"] == options.environment)
                and (options.seed is None or r["seed"] == options.seed)]
    if options.mode == "verification":
        selected = [r for r in selected if r["setting"] != "B_classical" and final_miss(r)]
    if options.mode == "holdout":
        selected = [dict(r, seed=r["seed"] + 180) for r in selected if r["setting"] == "C_classical"]
    results = json.loads(options.output.read_text(encoding="utf-8")) if options.resume and options.output.exists() else []
    complete = {trial_id(r) for r in results if r["reason"] != "execution_timeout"}
    selected = [r for r in selected if trial_id(r) not in complete]
    for record in replays(selected):
        results = [old for old in results if trial_id(old) != trial_id(record)]
        results.append(record)
        save(options.output, results)
        print(trial_id(record), record["reason"], flush=True)


if __name__ == "__main__":
    main()
