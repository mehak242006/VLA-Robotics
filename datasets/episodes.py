"""Collect fresh Panda episodes through the existing physically monitored executive."""
from dataclasses import asdict

from examples.execution_evaluation import (Case, TaskExecutor, create_environment, independent,
                                           system_truth)
from spatial.geometry import Tabletop
from .common import dump, normalized, protected, write_records
from .vision import image


CASES = (
    ("benchmark", Case("Lift the red block", "lift", ("red",), "red block")),
    ("benchmark", Case("Raise the blue block", "lift", ("blue",), "blue block")),
    ("benchmark", Case("Pick the yellow block up", "pick", ("yellow",), "yellow block")),
    ("warehouse", Case("Could you place the red object in the sorting region?", "place", ("container_red",),
                       "red object", "region")),
)
PARTITIONS = ("train","train","validation","test")


def collect(root, attempts):
    if not 1 <= attempts <= 200:
        raise ValueError("Expected 1–200 physical attempts")
    audit = protected()
    def rows():
        for index in range(attempts):
            env, case = CASES[index % len(CASES)]
            partition = PARTITIONS[index % len(CASES)]
            seed = 181000 + index
            if seed in audit["seeds"] or normalized(case.text) in audit["commands"]:
                raise ValueError("Historical case conflict")
            episode_id = f"panda-{seed}"
            folder = root / "episodes" / episode_id
            metadata = folder / "episode.json"
            if metadata.exists():
                import json
                old = json.loads(metadata.read_text(encoding="utf-8"))
                if old["split"] != partition:
                    old["split"] = partition
                    dump(metadata,old)
                yield old
                continue
            with create_environment(env, seed=seed) as scene:
                scene.step(180)
                before = system_truth(scene)
                executive = TaskExecutor(scene, recovery=False)
                result = executive.run(case.text)
                pose = result.motion.candidate.desired_object_pose if result.motion and result.motion.candidate else None
                success, _, _, _ = independent(scene, case, before, system_truth(scene), Tabletop.from_config(scene.config), pose)
                disposition = "success" if success and result.status == "completed" else (
                    "already_satisfied" if result.status == "already_satisfied" else "failure")
                folder.mkdir(parents=True, exist_ok=True)
                import cv2
                import numpy as np
                observations = []
                for index, shot in enumerate(executive.snapshots):
                    frame = shot.camera.rgbd
                    rgb = f"rgb-{index:03d}.png"
                    depth = f"depth-{index:03d}.png"
                    image(folder / rgb, cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2BGR))
                    image(folder / depth, np.rint(np.nan_to_num(frame.depth_m)*1000).astype(np.uint16))
                    observations.append({"rgb": rgb, "depth_mm": depth, **shot.obs.metadata(),
                                         "robot_state": asdict(shot.robot)})
                dump(folder / "trace.json", [asdict(sample) for sample in result.trace])
                dump(folder / "events.json", [asdict(event) for event in result.events])
                if result.motion:
                    dump(folder / "plan.json", asdict(result.motion))
                record = {"id": episode_id, "group": episode_id, "split": partition,
                          "seed": seed, "environment": env, "instruction": case.text, "source": "Phase 10A simulation",
                          "version": "10A", "embodiment": "Franka Panda", "representation": "joint_position_targets",
                          "joint_units": "rad", "cartesian_units": "m", "frame": "world",
                          "sampling": "sparse recorded measured timestamps; controller commands run at physics rate",
                          "observations": observations, "trace": "trace.json", "events": "events.json",
                          "plan": "plan.json" if result.motion else None, "missing_fields": ["dense_action_stream"],
                          "runtime_result": result.status, "independent_success": success,
                          "success": disposition == "success", "disposition": disposition, "reason": result.reason,
                          "path": folder.relative_to(root).as_posix(), "provenance": "physical motor rollout and independent evaluator"}
                dump(metadata, record)
            print(episode_id, disposition, result.reason, flush=True)
            yield record
    write_records(root / "episodes.jsonl", rows())
