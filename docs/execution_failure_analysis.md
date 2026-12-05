# Phase 8 stabilization

## Baseline audit

The historical benchmark contains 464 trials and 22 paired fault trials. The three principal settings each use the same 120 instruction-scene cases. The baseline audit preserves all 23 funnel stages and identifies which stage outcomes were directly observed, inferred from a downstream milestone, or unavailable in the historical record. An unrecorded stage contributes to neither side of the conditional rate. Physical execution in the historical schema is recorded as motor start. Independent task checks also ran on unactuated scenes, where a relation could already hold.

| Principal setting | Grasp attempts | Confirmed grasps | Independent successes after motion | Joint completion |
| --- | ---: | ---: | ---: | ---: |
| Controlled | 16 | 16 | 16/120 | 8/120 |
| Camera-derived structured | 9 | 9 | 9/120 | 3/120 |
| End-to-end classical | 9 | 9 | 9/120 | 3/120 |

The 120 cases comprise 70 authored manipulation cases, 20 unsupported cases, 15 ambiguous cases, 10 labeled incompatible, and five grouped commands. Eighteen cases have positive physical witnesses across paired settings. The other 102 lack a witness under this protocol, and the baseline does not establish their physical infeasibility. The authored incompatibility labels represent case design. The oversized apple is screened by the aperture model, and a notebook grasp still requires independent evidence about finger-table clearance. Controlled and classical independent checks found nine and ten relations already satisfied without motion, respectively. Those outcomes remain distinct from execution success. [Baseline funnel and trial identifiers](../benchmarks/phase8_stabilization_baseline.json)

## Prioritized causes

| Priority | Observed failure | Evidence and scope | Phase 9 impact |
| --- | --- | --- | --- |
| 1 | Missing category evidence at grounding | Fifty end-to-end failures across ten repeated command families. Classical detections do not supply category evidence for the non-cube nouns involved. A cylindrical fit alone cannot distinguish a bottle from a container. | Blocks broad command coverage. A truthful category source is required. |
| 2 | Final occlusion after correct physical placement | Matched evaluation compares post-action camera conditions with evaluation-only fixture measurements. Missing yellow top footprint and blue reference top-surface evidence dominate the replayed misses. | Leaves downstream actions without terminal goal evidence. Stabilization adds a bounded calibrated view. |
| 3 | Grasp endpoint or geometry limits | In the 15 historical Household cases, 42 of 45 candidates violated hand-to-bottle clearance and three failed IK. The bounded raised alternatives recover an endpoint plan in all 15 controlled cases. | The object still needs an observed collision model and runtime preflight. Mug, notebook, and original apple fixtures remain. |
| 4 | Scene observability at preflight and planning | Controlled terminal reasons include 20 target-loss results and 15 unknown-depth results. The target-loss label spans preflight and approach. An observed-path certificate is still required for the package. | Can safely interrupt a task. A future coordinator needs a status it can act on. |
| 5 | Fault diagnosis granularity | Original exact diagnosis matched 8/11 schedules in each arm. Target movement can first present as identity loss. An added obstacle and occupied destination both present as changed depth. | Causes can require different recovery policies. Preserve the observed reason and the evaluator's injected cause separately. |

The historical genuine YOLO path reported 46 object-not-found results out of 48. Depth + CLIP failed through several different paths, including 14 insufficient-geometry and 12 ambiguous-target results. These observations establish where those trials stopped. They do not isolate an individual model or preprocessing defect.

## Final verification change

The executive starts from the configured final view, then tries the existing oblique view when the result remains unknown. A third calibrated view on the opposite side can resolve occlusion after retreat. All views use fresh RGB-D, the measured joint-state robot mask, and the same uncertainty-aware predicates. The executive requires a complete set of conditions from one coherent view. Explicit ambiguity, violated conditions, and contradictory observed target centers prevent completion. Each candidate view's conditions are serialized with its observation ID. The extra viewpoint applies to final verification only, so it cannot authorize an unknown path.

All 14 historical verification misses reproduced with the old executive and completed with the stabilized executive. The historical runs had six unknown target identities and eight lost reference identities. The matched condition records are in the benchmark. One replay in each arm initially exceeded the wall-time budget while other runs were active. Both finished when retried.

The direction regression checks true, false, and unknown bands using the robot-base convention (+X) forward, (+Y) left, and (+Z) up. Sorting-region containment treats an edge within observed uncertainty as unknown on either side of the boundary. The seed 1260 between-placement regression verifies third-view reacquisition with hidden simulator pose queries disabled. Calibration coverage checks distinct camera transforms at the same simulated timestamp.

## Household, Office and package coverage

The Household scratch replay identified the Panda hand against the nominal blue bottle envelope in all 42 geometric rejections. The closest points ranged from 0.107 mm penetration to 3.497 mm separation, below the existing clearance requirement. The execution planner now tries a higher central body-band grasp only when no original candidate passes and a grasp-waypoint obstacle collision is recorded. The change is bounded by 8 mm and 22% of the observed height above center. It uses the same aperture, IK, endpoint, local-motion, trajectory, and preflight checks. In the seed 1260 controlled demonstration the raised trajectory validated, but raw RGB-D could not localize the target at preflight. No motor command was sent.

Office seed 1264 independently demonstrated a controlled yellow-container grasp. Its fixture diameter is 61 mm. Configured and opposite-side RGB-D estimate 63.6 mm and 62.8 mm. With the observed uncertainty and the configured 9 mm approach allowance, both require more than the 80 mm opening. This is an observation-limited aperture decision for a physically compatible object. The aperture allowance remains in force. Household and Office classical tasks continue to be blocked first by category or geometry evidence. Mug handles and thin tabletop edges remain unverified.

The package depth trace places the unknowns in the tabletop occupancy raster under sampled tool or payload bounds. The configured and oblique views remain conditional in pickup, lift, and transport. The opposite-side view fails to produce a valid grasp. Tested 0.16 m and 0.19 m lifts leave the configured plan conditional, including before transport. The audit cannot isolate how much missing coverage comes from occlusion versus sparse returns.

## Confirmed external-load fault

The historical low-friction intervention produced no contact loss. The new evaluation challenge applies a bounded downward load after verified lift and before transport in the same seed-42 placement. In both arms, the independent evaluator measured both finger contacts before the load and neither afterward. The target fell from approximately 0.7542 m to 0.6197 m. Both executions diagnosed grasp loss and stopped. External force and independent pose measurement are confined to evaluation. On a recovery-enabled stop while carrying, the runtime holds measured arm state, preserves closure, and assesses opposing contact. If contact persists, it can capture an additional observation to check elevation. This trial reported lost contact with no recovery motion. Transport replanning remains deferred.

## Final evaluation

| Original setting | Joint completion before | Joint completion after | Runtime recall after independently successful motion |
| --- | ---: | ---: | ---: |
| Controlled | 8/120 | 16/120 | 16/16 |
| Camera-derived structured | 3/120 | 9/120 | 9/9 |
| End-to-end classical | 3/120 | 9/120 | 9/9 |
| Depth + CLIP | 0/48 | 1/48 | 1/1 |
| Genuine YOLO | 0/48 | 0/48 | No physical successes |
| Transformer language | 1/8 | 1/8 | 1/1 |

The final comparison scores all 464 original cases. Independent physical success stayed at 16/120 controlled, 9/120 structured, and 9/120 end-to-end classical. On the 18 original cases with a physical feasibility witness, controlled success after motion was 16/18. The classical holdout completed 14/120 and independently confirmed all 14, with 13/30 in Benchmark Lab, 1/30 in Warehouse, and 0/30 each in Office and Household. Its completions were 13 cubes and one cylinder. The separately scored balanced sample completed both physical-witness cases and withheld completion in all eight negative or uncertain cases.

All 111 unsuccessful end-to-end classical original cases have a terminal category. Ten original unactuated relations were independently true without a runtime completion claim. There were no after-motion verifier misses, false success claims, unintended contact events under the existing benchmark criterion, or executions of invalidated plans in the original scored grid or holdout. Controlled retention was 15/16, classical retention was 9/9, and classical release was 7/7 following a placement grasp. The collision audit passed 5/5 original and 12/12 fresh targeted replay cases with the Phase 8 padding.

The original 11 matched fault schedules again yielded 1/11 completions without recovery and 3/11 with recovery, with exact benchmark diagnosis at 8/11 in each arm. The full 11-case denominator keeps the two controlled scene challenges and the friction intervention that failed to induce loss. The independently confirmed external-load case adds one observed loss per arm, diagnosed in both. Broader fault-diagnosis and recovery targets remain unestablished. The end-to-end mean simulated time stayed at 1.51 s across all 120 cases including rejections. Mean wall time increased from 1.83 s to 4.52 s, and p95 from 10.92 s to 19.57 s under mixed host load. Those timings include the extra camera processing and host contention, so they cannot isolate the view's latency cost.

Phase 9 readiness remains limited by observed category and geometry coverage, package depth, and the absence of independently validated payload-held replanning. The unchanged end-to-end grid reached 7.5%, below the 25% stabilization target.

## Reproduction

Run from the project root. The full original grids can be partitioned by environment. Use the neural environment and cached checkpoints for the neural grid.

The historical verification replay used commit `0594cf2cabe6263355adf6a240fea89808cc9d7d` for the task executive. The new runner's `verification` mode selects the 14 exact historical misses by case ID. The merged artifact includes final detection summaries and evaluation-only pose evidence for the two implementations.

~~~powershell
python -m examples.execution_stabilization audit --output benchmarks/phase8_stabilization_baseline.json
python -m examples.execution_stabilization verification --output outputs/execution/stabilization-after.json
python -m examples.execution_stabilization principal --environment benchmark --output outputs/execution/stabilization-benchmark.json
python -m examples.execution_stabilization principal --environment household --output outputs/execution/stabilization-household.json
python -m examples.execution_stabilization principal --environment warehouse --output outputs/execution/stabilization-warehouse.json
python -m examples.execution_stabilization principal --environment office --output outputs/execution/stabilization-office.json
python -m examples.execution_stabilization neural --output outputs/execution/stabilization-neural.json
python -m examples.execution_stabilization holdout --output outputs/execution/stabilization-holdout.json
python -m examples.execution_stabilization balanced --output outputs/execution/stabilization-balanced.json
python -m examples.execution_stabilization slip --output outputs/execution/stabilization-slip.json
python -m examples.execution_stabilization coverage --output outputs/execution/stabilization-coverage.json
python -m examples.execution_stabilization merge --output benchmarks/phase8_stabilization.json
~~~

The holdout uses seeds 1440–1444 and the same six command families per environment. The merged report records evaluation coverage and compares earlier and later results only on identical case IDs. Absolute wall-time metrics depend on host load. A wall-time budget failure is distinct from a failed physical verification. [Stabilization results](../benchmarks/phase8_stabilization.json)

Run the following commands for recorded demonstrations. The named controlled Office demonstration uses fixture geometry for the initial annotation. Runtime preflight and grasp verification still depend on camera and contact feedback.

~~~powershell
python -m examples.execution_demo --direct --environment benchmark --seed 1260 --command "Position the yellow block between the red and green blocks" --no-recovery --output-dir outputs/execution/stabilization-demo-between
python -m examples.execution_demo --direct --environment benchmark --command "Pick up the red cube" --output-dir outputs/execution/stabilization-demo-pickup
python -m examples.execution_demo --direct --environment warehouse --command "Place the red object in the sorting region" --output-dir outputs/execution/stabilization-demo-warehouse
python -m examples.execution_demo --direct --environment warehouse --command "Move the blue object behind the red object" --no-recovery --output-dir outputs/execution/stabilization-demo-package
python -m examples.execution_stabilization demo --demo office-controlled --output outputs/execution/stabilization-demo-office-controlled
python -m examples.execution_stabilization demo --demo household-controlled --output outputs/execution/stabilization-demo-household-controlled
python -m examples.execution_stabilization demo --demo apple-rejection --output outputs/execution/stabilization-demo-apple-rejection
python -m examples.execution_stabilization demo --demo stale_observation --output outputs/execution/stabilization-demo-stale_observation
python -m examples.execution_stabilization demo --demo temporary_dropout --output outputs/execution/stabilization-demo-temporary_dropout
~~~

## Supervised detector stabilization evidence

The combined supervised experiment localized 400/460 matched fixtures but completed 0/120 unchanged historical cases and 2/120 fresh cases. Mask precision remained high in the paired development views, while edge separation lost foreground completeness. A Benchmark Lab raw-depth witness exposed a cutoff mismatch at the cube boundary. A conservative local experiment cleared that gate and still withheld success after unresolved visual elevation. [Perception stabilization analysis](perception_integration_stabilization.md)
