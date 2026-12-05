# Phase 10B training plan

Phase 10A execution ends at data preparation and frozen offline baselines. Establish data quality and independent labels before model updates.

1. Review the 100-record language batch and hold entire template families out of supervised fitting. Use reviewed JSONL first for the FLAN-T5 experiment. Compare action, object, reference, constraints, and composed structured-task output separately.
2. Establish synthetic object recognition with the grouped training split and use Open Images validation as a separately scored real domain check. Acquire a separately licensed official training subset before claiming real-domain supervised training. Use per-domain detection recall and semantic F1.
3. Train CLIP-style ranking using positive and matched hard-negative crops. Report class/color and spatial cohorts separately. Scene context is needed for spatial expressions, so single-crop CLIP is only a reference score.
4. Use calibrated depth, mask and physical supervision for metric geometry estimates. Evaluate clean, noisy, dropout, and aperture-critical objects separately, with calibrated uncertainty. Preserve runtime unknown-depth and collision guards.
5. Keep source-specific PushT planar policy features separate from Panda behavior cloning. Native Panda trace is sparsely logged at measured timestamps and has limited positive coverage. Collect additional independently verified sequences with synchronized dense actuation before training a dense action policy.

## Final evaluation protocol

- **TSR** is independently verified original task success divided by all eligible supported, independently witnessed feasible tasks in the frozen supported cohort. Solver failures, no attempts, ambiguity within the supported cohort, and unsafe aborts remain failures.
- **GCA** is eligible manipulation trials meeting both grasp and tracking criteria divided by eligible manipulation trials, including no-grasp failures. Require independent retention plus the predeclared joint and TCP tracking bounds. Report per-attempt grasp success separately.
- **Command interpretation accuracy** is exact agreement with an independently reviewed typed command across the frozen language cohort divided by all cohort commands. Include authored ambiguity and unsupported labels and report field-wise scores.
- **TCR** is the fraction of issued benchmark tasks reaching independently verified terminal success. Report the supported-cohort and original all-case denominators separately. Correct rejections belong in their own metric.
- **Error analysis coverage** is categorized failed runs divided by all failed runs. Unknown may be recorded as unresolved only with its stage and supporting evidence.

Project targets are 80–85% TSR, at least 90% GCA, at least 85% command interpretation accuracy, at least 80% TCR, and 100% error-analysis coverage. They remain future acceptance criteria.

## Phase 10B.1 readiness gate

Run the five-epoch GPU pilot before authorizing the full detector schedule. Use synthetic validation for model selection. Review the loaded class indexes, measured VRAM, retained checkpoint and validation outputs before full training. Release synthetic test results after selecting the final model and report public conditional-class coverage separately. [Detection training and license notes](detection_training.md)
