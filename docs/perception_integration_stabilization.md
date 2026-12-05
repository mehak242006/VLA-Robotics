# Phase 10B.1 perception integration stabilization

The original supervised pipeline remains available. The classical detector remains the default. The combined experimental profile did not meet the checkpoint targets and should not replace either baseline. The selected checkpoint SHA-256 is 9e33957346535b0a61eecfe23a6edd3457f95b43c837635ee49522fa16b79b06. The previous benchmark and training artifacts are preserved.

## Baseline and failure audit

The preceding supervised run detected and correctly categorized 460/460 visible fixture matches but produced 30 additional predictions. It localized 400/460, produced 45 grasp candidates and 20 available trajectories, independently succeeded after motion in 7/120 cases, and reported 3/120 verified completions. The classical baseline completed 9/120. Nine matched classical completions failed in the original supervised run. The audit preserves the earliest recorded divergence, observed gate, terminal outcome, and executed stages per case. A terminal label alone cannot distinguish every underlying physical cause.

All 60 original matched fixtures without metric centers were mugs. Other unresolved geometric limits include thin notebook edges, the oversized apple, and aperture margin for Office containers and Warehouse packages. The profile continues to use the original geometric models and uncertainty requirements. No grasp strategy was added for otherwise unsupported objects.

Of the seven original independent after-motion successes, the benchmark lift withheld success after missing visual elevation. Three Warehouse placements withheld success at final semantic verification. The other three Warehouse cases jointly verified. The report preserves the final conditions and separate independent outcomes.

## Development evidence and changes

| Paired original-camera development results across 12 scenes | Matched fixtures | Mask IoU | Mask precision | Mask recall | Metric centers | Mean center error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Classical | 48 | 0.9831 | 1.0000 | 0.9831 | 30/48 | 0.91 mm |
| Original supervised | 48 | 0.9750 | 1.0000 | 0.9750 | 42/48 | 2.04 mm |
| Depth discontinuity foreground | 48 | 0.9526 | 1.0000 | 0.9526 | 42/48 | 2.11 mm |
| Combined experiment | 48 | 0.9526 | 1.0000 | 0.9526 | 42/48 | 2.11 mm |

The supervised mask variants reuse identical detector proposals and RGB-D for each paired frame. Classical observes the same frame independently. Simulator segmentation is captured separately and used only to score masks. The depth-edge variant removes farther pixels at measured discontinuities and withholds a component when two have similar support. In this cohort it removed useful target pixels and added no metric centers. Mean dimension-vector error was 3.39 mm original and 3.32 mm combined. Mask-stage times are recorded in the JSON. Mean observed times were 37 ms original and 18 ms combined with shared detections under concurrent host load. These wall-time samples do not establish a speedup or a memory delta.

The exact-component merge preserves unknown masks, different depth masks, and conflicting semantic labels. Static scenes retained three additional observations with or without merging. During Benchmark Lab seed 42 approach, however, two predictions refined to the same observed blue-cube mask. The original, foreground-only and verification-only variants stopped for ambiguous identity. Duplicate-only physically lifted the blue cube, but visual elevation was unknown. The combined profile completed that fixed development case. Lift verification can use the existing opposite camera when the first two views remain insufficient. It requires an observed mask and matching semantic label, retains the same elevation and tactile requirements, and stops on ambiguous evidence.

Exact merging plus lift verification also completed seed 42 with the original foreground extractor. That narrower profile was evaluated only on the development case. A small warm CPU run using the same model boxes measured median post-detection times of 7.80 ms original, 6.98 ms combined, and 7.31 ms for exact merging plus lift verification. Process RSS after warmup was about 320 MiB in all profiles. These timings exclude inference and additional verification captures. The shared process measurements do not isolate allocation peaks.

The raw-depth audit reproduced Benchmark Lab seed 1260. At close-to-lift, the collision witness was a measured point owned by the blue fixture in evaluation, at approximately 7.12 mm above the tabletop. It fell between the 7 mm raw guard cutoff and the 8 mm mask cutoff. The separate boundary experiment accepts a low return in that gap only when it is adjacent to an accepted cube component and supported by measured depth and hue continuity. The raw collision checks and occupancy stay unchanged. The retest removed that rejection and physically grasped, then withheld completion because visual elevation remained unknown. The boundary experiment is excluded from the reported 240-case combined-profile evaluation.

The package remained conditional in configured and oblique views. The padded independent collision replay passed all 5 original target-finger regressions and all 12 fresh cases. Unknown occupancy and the existing contact policies remain in force. Fusion, stand-alone geometry changes, and occupancy relaxation were excluded from the experiment.

## Frozen execution benchmarks

| Setting | Grasp candidates | Available trajectories | Independent success after motion | Verified completion |
| --- | ---: | ---: | ---: | ---: |
| Original supervised, historical | 45/120 | 20/120 | 7/120 | 3/120 |
| Combined, same historical cases | 33/120 | 11/120 | 3/120 | 0/120 |
| Combined, fresh layouts | 36/120 | 15/120 | 8/120 | 2/120 |

Both combined evaluations scored 115 initial frames and localized 400/460 matched fixtures. Historical verified completion was 0/30 in each environment. Fresh results were 1/30 in Benchmark Lab, 1/30 in Household, 0/30 in Warehouse and 0/30 in Office. Fresh seeds 24100–24104 were reserved for this run and remained separate from paired development seeds 24000–24002. All original task families, including unsupported and ambiguous instructions, remained in both overall denominators. The report also records the positive physical witness subsets.

The combined profile recorded zero false successes and zero unintended contacts under the evaluation criterion in both 120-case cohorts. All 120 unsuccessful historical cases and all 118 unsuccessful fresh cases have terminal categories. The foremost combined-profile blockers were aperture, ambiguous targets, invalid starts, local collision rejection, and visual payload evidence. The experimental changes are not ready for default promotion. Public-image training and unseen-object generalization remain open.

## Reproduce and inspect

Run from the repository root in the existing neural environment. Select a trusted local checkpoint explicitly. Runtime keeps its original safety guards.

~~~powershell
python -m training.detection.stabilize masks
python -m training.detection.stabilize collision-witness
python -m training.detection.stabilize boundary-witness
python -m training.detection.replay --weights weights/detection/phase10b1-best.pt --trust-checkpoint --profile stabilized --environment benchmark --output outputs/phase10b1-stabilization/historical-benchmark.json
python -m training.detection.replay --weights weights/detection/phase10b1-best.pt --trust-checkpoint --profile stabilized --environment household --seed 24100 --seed 24101 --seed 24102 --seed 24103 --seed 24104 --output outputs/phase10b1-stabilization/fresh-household.json
python -m training.detection.replay --weights weights/detection/phase10b1-best.pt --trust-checkpoint --profile stabilized --seed 42 --demo --output outputs/phase10b1-stabilization/ablation-stabilized.json
python -m training.detection.stabilize report
~~~

Repeat the two benchmark commands for the other environments. Use the profile selector to isolate foreground, duplicate handling, or verification. The additional identity-verification profile combines the latter two with the original mask extractor and is a controlled experiment only. The general execution CLI exposes the original and combined profiles explicitly. The default global perception backend remains classical.

The report includes per-environment and per-geometry data, failure stage accounting, and paths for recorded demonstration artifacts. [Machine-readable benchmark](../benchmarks/phase10b1_stabilization.json)

The complete regression suite reported 246 passed and five skipped. All four genuine pretrained checks and the genuine trained-checkpoint CPU test passed separately offline.
