# Phase 10B.1 trained detector results

The five-epoch pilot and 50-epoch full run are distinct, both completed their configured schedules, and neither stopped early. Both recorded batch 16, the same official initialization, identical dataset checksums, and matching training settings outside the schedule and run name. The supplied logs report cumulative training times of 116.665 s and 1,066.26 s. The reported accelerator was a Tesla T4. GPU memory was not recorded in the recovered artifacts.

| Run | Colab precision | Colab recall | Colab AP50 | Colab AP50–95 | Local validation AP50–95 | Local matched IoU | Mean CPU inference |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Pilot | 0.99938 | 1.000 | 0.995 | 0.93085 | 0.92946 | 0.94789 | 207.5 ms |
| Full | 0.99963 | 1.000 | 0.995 | 0.99493 | 0.96874 | 0.96032 | 207.5 ms |

Colab and the local evaluator use different scoring implementations and inference settings. The local results compare the same 315 validation images. The best logged pilot epoch was 5. Full epochs 49 and 50 both round to 0.995 AP50–95 in the CSV, so the displayed precision cannot establish a unique best epoch. Validation recall saturated early, while tighter box overlap continued to improve. The test split reuses the training asset identities, so layout-level saturation cannot establish real-world generalization. Original confusion matrices and curves are in the recovered run directories.

The full model was selected using its tighter localization and similar CPU latency, before test or public evaluation. The frozen weights are `outputs/phase10b1/recovered/full/weights/best.pt`, SHA-256 `9e33957346535b0a61eecfe23a6edd3457f95b43c837635ee49522fa16b79b06`. Runtime uses CPU, 640-pixel model input, and confidence 0.25. Average precision gathers predictions down to 0.001. The preparation benchmark remains unchanged.

## Independent detection

| Model and vocabulary | Matches / labels | False positives | AP50 | AP50–95 |
| --- | ---: | ---: | ---: | ---: |
| Classical, class-agnostic | 1,190 / 1,332 | 159 | 0.87958 | 0.67998 |
| Genuine YOLO-World, project names | 0 / 1,332 | 0 | 0 | 0 |
| COCO YOLO11n, apple and bottle only | 17 / 354 | 10 | 0.29295 | 0.26500 |
| Frozen supervised YOLO11n, seven classes | 1,332 / 1,332 | 0 | 1.00000 | 0.96993 |

All use the same 333 images. Compatible class denominators differ. Mean centroid error for the frozen model's matched boxes was 0.054 px. On the held-out synthetic test, precision, recall, and F1 were all 1.0 at the frozen threshold. The per-class and per-environment numbers are in the machine-readable report. Concurrent benchmark load increased test inference time, so the quieter validation run is the preferred estimate for CPU throughput. Peak RSS during supervised test inference was approximately 273 MiB.

The conditional public evaluation included 254 images with exact Apple, Bottle, or Mug labels and scored 528 boxes. There were zero matches and 14 false positives at the frozen threshold. Unverified image-class pairs and ambiguous cross-source category mappings are outside the evaluator's denominator. The model has no measured real-world transfer on this cohort.

The fresh familiar-asset robustness cohort included 32 views with altered brightness, angle, fixture positions and orientation. It matched 63/128 boxes with 85 false positives and AP50–95 of 0.443. A separate 32-view clutter cohort added smaller, genuinely new procedural cube instances. It matched 78/191 total boxes with 106 false positives and AP50–95 of 0.444. The new cubes alone matched 12/63. This is a small novel-instance check within a known category. Occlusion is not separately isolated from the camera and layout changes.

## Runtime failure evidence

Across all 120 historical cases, jointly verified completion was 3/120 versus the stabilized classical result of 9/120. All three completions were in Warehouse. Independent physical success after motion was 7/120. There were zero false success declarations and zero reported unintended contacts under the existing criterion. All 117 unsuccessful cases have a categorized terminal outcome. Three execution timeouts from the loaded primary run stay in that comparison. The three same-case reruns completed without a timeout and produced one additional verified Warehouse pickup, one lost target, and one unverified lift.

The initial-observation evaluation covered 115 cases. It matched and correctly categorized all 460 visible reference boxes and returned 30 additional predictions. Of the matched objects, 400 had metric centers, with mean center error 2.02 mm and mean dimension-vector error 3.23 mm. Eligible target and reference bindings were correct for 100/100 and 35/35 cases. These denominators exclude cases without a unique binding or observations. The executive constructed 90 goals, reached the motion-planner stage with a grasp candidate in 45 cases, and produced 20 available trajectories. A candidate or available trajectory can still fail later safety or verification gates.

- In Benchmark Lab seed 1260, the initial blue cube was correctly detected, localized, and grounded. Planning rejected the lift because its starting collision check found raw depth returns. The independent evaluator did not establish that these returns were a physical collision.
- In Benchmark Lab seed 42, duplicate predictions refined to the exact same observed blue cube. The standard replay stopped for ambiguous identity during approach. The separate exact-mask merge experiment passed that gate, confirmed opposing contact, and independently lifted the cube. Runtime still withheld success because it could not visually verify payload elevation. The standard replay and default detector settings keep the merge disabled.
- Household blue bottles acquired category and geometric observations, but unknown depth or an invalid trajectory start stopped the historical pickup cases. The original apple fixture kept its aperture rejection. The Office yellow container remained aperture-limited with its observed diameter and uncertainty.
- The Warehouse replay includes independently verified physical successes. A different Warehouse sorting rollout hit the execution wall-clock budget during concurrent evaluation. Unknown package occupancy and prior target-finger safety checks remain in force.

The full regression run reported 240 passed and five skipped. The focused detector run after the optional merge change reported eight passed and one opt-in skip. The four existing pretrained checks and the genuine selected-checkpoint CPU inference check all passed offline.

Keep the supervised detector as an opt-in research backend. The synthetic detection gain does not justify a default change. Public transfer, view robustness, carried-object verification and calibrated clearance remain blockers to reliable downstream use.

## Reproduce

Run from the repository root with the existing neural environment. Use only the downloaded run files you trust. SHA-256 confirms consistency with the saved sidecar and dataset manifests. It does not authenticate an untrusted pickle checkpoint. YOLO11 is offered under AGPL-3.0 and Enterprise terms. Review the obligations if distributing the combined code or checkpoint. [Ultralytics license](https://www.ultralytics.com/license)

~~~powershell
python -m training.detection.recover
python -m training.detection.evaluate --root data/phase10b1 --backend supervised --weights outputs/phase10b1/recovered/full/weights/best.pt --trust-checkpoint --split test --confirm-test --output outputs/phase10b1/integrated-test-supervised.json
python -m training.detection.evaluate --backend supervised --weights outputs/phase10b1/recovered/full/weights/best.pt --trust-checkpoint --public data/phase10a/public/detection.json --output outputs/phase10b1/integrated-public.json
python -m training.detection.robustness
python -m training.detection.replay --weights outputs/phase10b1/recovered/full/weights/best.pt --trust-checkpoint --environment household --output outputs/phase10b1/integrated-household.json
python -m training.detection.replay --weights outputs/phase10b1/recovered/full/weights/best.pt --trust-checkpoint --seed 42 --demo --output outputs/phase10b1/integrated-demos.json
python -m training.detection.replay --weights weights/detection/phase10b1-best.pt --trust-checkpoint --seed 1262 --environment warehouse --case 2 --demo --output outputs/phase10b1/verified-demo/warehouse.json
python -m training.detection.replay --weights weights/detection/phase10b1-best.pt --trust-checkpoint --seed 42 --environment benchmark --demo --merge-identical-depth --output outputs/phase10b1/dedup/benchmark.json
python -m training.detection.integration_report
~~~

Repeat replay for benchmark, warehouse, and office to populate all 120 unchanged cases. The perception measurements compare only the initial observed frame against separately rendered fixture masks and measured poses. The ground-truth measurements and object IDs stay in the evaluator. The runtime still requires observed RGB-D localization, a validated trajectory, and final task verification. This experiment uses synthetic training data, and the public benchmark remains evaluation-only. The public evaluator limits false-positive scoring to annotated class-positive images because other image-class pairs lack exhaustive labels. [Measured report](../benchmarks/phase10b1_results.json)
