# Known issues

Historical metrics retain their original denominators. Verified causes and hypotheses use separate fields. A reproducible test or benchmark is required before resolving an issue.

[Machine-readable registry](known_issues.json)

## VLA-001 — YOLO-World misses synthetic tabletop primitives

4D · high · perception · deferred · 10

- Original result — Semantic detection F1 26.5%; 0/108 cube matches; ten cylinder matches labeled sphere
- Verified — Cube boxes were absent under the documented evaluated settings.
- Suspected — Render-scale, prompt and domain mismatch.
- Investigation — Evaluate resolution and domain adaptation on a frozen split.
- Acceptance — Report classwise precision and recall and recover at least 80% cube recall without hiding false positives.
- Attempted — Alternate prompts, lower threshold, tighter crops and 960px development inputs.
- References — [benchmarks/phase4d.json](../benchmarks/phase4d.json)

## VLA-002 — FLAN-T5 single-command interpretation is unreliable

5A · high · language · deferred · 10

- Original result — 30/120 exact (25.0%); no novel-combination exact successes (0/8)
- Verified — Output slot and reference errors were measured.
- Suspected — Training-set/domain mismatch and constrained extraction errors.
- Investigation — Compare constrained decoding and task-specific adapters on frozen commands.
- Acceptance — Meet 85% exact with explicit group, novelty and missing-reference slices.
- Attempted — Compared Small and Base, retained Base and schema validation.
- References — [benchmarks/phase5a.json](../benchmarks/phase5a.json)

## VLA-003 — Neural decomposition misses complex instructions

5B · high · language · deferred · 10

- Original result — 4/104 exact (3.8%)
- Verified — Ordered annotated steps and dependencies disagree.
- Suspected — Insufficient task-specific supervision and schema adherence.
- Investigation — Fine-tune and evaluate dependency and order jointly.
- Acceptance — Reach 85% exact with independent dependency and constraint checks.
- Attempted — Optional offline CPU inference regression verifies model execution.
- References — [benchmarks/phase5b.json](../benchmarks/phase5b.json)

## VLA-004 — Rule-based parser is fragile to conversational phrasing

5B · high · language · deferred · 10

- Original result — Phase 6A baseline failed all 12 conversational repeats; Phase 7A authored vs raw classical exact 62/168 vs 56/168
- Verified — Several paraphrases fail the grammar before grounding.
- Suspected — Limited authored template coverage.
- Investigation — Compare independently authored paraphrase families with descriptor-preserving grammar or adaptation.
- Acceptance — At least 85% exact on a fresh free-form slice with no leakage.
- Attempted — Incremental vocabulary and constraint grammar additions.
- References — [benchmarks/phase6a.json](../benchmarks/phase6a.json)

## VLA-005 — Standalone CLIP grounding is unreliable

6A · high · grounding · partially_resolved · 10

- Original result — 46/174 isolated exact; 85 ambiguous-target outcomes among the failed isolated cases
- Verified — Semantic similarity alone often leaves competing objects.
- Suspected — Crop ambiguity and insufficient contextual comparisons.
- Investigation — Calibrate uncertainty and combine visual and attribute signals on frozen cases.
- Acceptance — Meet 85% exact on supported standalone cases or retain an explicitly qualified alternative.
- Attempted — Hybrid attribute and geometry gates raised isolated exact to 166/174 on the same benchmark.
- References — [benchmarks/phase6a.json](../benchmarks/phase6a.json)

## VLA-006 — Camera-derived relationship graph contains many unknowns

6B · high · spatial · open · 10

- Original result — 58.4% camera relationship accuracy; 880/916 unknowns associated with missing observations
- Verified — Missing observations explain 880 unknown comparisons; 36 persist for matched nodes.
- Suspected — Residual cases may reflect fit uncertainty or predicate behavior near thresholds.
- Investigation — Improve detection/coverage and audit the matched-unknown slice separately.
- Acceptance — Raise availability without increasing false true relations.
- Attempted — Preserved explicit unknowns and audited archived graph errors.
- References — [benchmarks/phase6b.json](../benchmarks/phase6b.json) · [benchmarks/phase6c.json](../benchmarks/phase6c.json)

## VLA-007 — YOLO returns zero boxes on realistic environment vocabulary

6C · critical · perception · deferred · 10

- Original result — 0/72 realistic fixtures detected; no Phase 7A YOLO endpoint plans or Phase 7B YOLO trajectories
- Verified — Zero boxes under the evaluated configuration with the model loaded.
- Suspected — Prompt and synthetic domain mismatch.
- Investigation — Compare controlled prompt and adaptation experiments with no fallback.
- Acceptance — Recover validated classwise detection at predeclared precision and recall thresholds.
- Attempted — Ran real offline backend and retained no-detection results.
- References — [benchmarks/phase6c.json](../benchmarks/phase6c.json) · [benchmarks/phase7a.json](../benchmarks/phase7a.json) · [benchmarks/phase7b.json](../benchmarks/phase7b.json)

## VLA-008 — Depth-CLIP classification confuses realistic categories

6C · high · perception · deferred · 10

- Original result — 15.5% semantic F1; 9 TP, 35 FP, 63 FN
- Verified — Proposal boxes can be good while classifications are wrong.
- Suspected — Embedding domain mismatch and uncalibrated class thresholds.
- Investigation — Separate proposal recall from classification and calibrate on unseen instances.
- Acceptance — Pre-register semantic F1 target and outperform the baseline on held-out assets.
- Attempted — Introduced explicit confidence and top-two margin gates.
- References — [benchmarks/phase6c.json](../benchmarks/phase6c.json)

## VLA-009 — Realistic object localization coverage is low

6C · high · geometry · open · 10

- Original result — 35/72 realistic fixtures localized using classical depth; fitted centers averaged 1.24 mm error
- Verified — Missing or insufficiently supported fits produce explicit unknown geometry.
- Suspected — Occlusion and unmodeled object shape contribute in varying proportions.
- Investigation — Compare multiview geometry fits and measure coverage alongside error.
- Acceptance — Improve coverage on a held-out set while bounding center and dimension error.
- Attempted — Added supported cuboid/cylinder hypotheses and retained unfitted surfaces.
- References — [benchmarks/phase6c.json](../benchmarks/phase6c.json)

## VLA-010 — Held-out object-instance grounding remains weak

6C · high · grounding · deferred · 10

- Original result — 4/42 held-out-instance targets correct with Depth-CLIP hybrid (18/48 familiar)
- Verified — Held-out cohort score is low; cohort distributions differ.
- Suspected — Geometry, class confusion and language effects are all plausible.
- Investigation — Use matched cohorts and report per-asset outcomes.
- Acceptance — At least 80% target binding on held-out instances with no cohort leakage.
- Attempted — Introduced asset-level cohort tags, matched detections and per-trial scoring.
- References — [benchmarks/phase6c.json](../benchmarks/phase6c.json)

## VLA-011 — Controlled isolated grasp/action planning missed the target

7A · high · grasp planning · open · 8+

- Original result — 85/101 feasible plans (84.2%) versus 90% target
- Verified — Independent evaluator verified the feasible subset; selected endpoints passed checks.
- Suspected — Limited grasp templates and local approach restrictions.
- Investigation — Investigate geometry-supported grasp variation separately from transit search.
- Acceptance — At least 90% on a frozen feasible endpoint suite, with zero independently invalid accepted endpoint plans.
- Attempted — Validated ranked top-down hypotheses and conservative proxies.
- References — [benchmarks/phase7a.json](../benchmarks/phase7a.json)

## VLA-012 — Household causes most isolated feasible misses

7A · high · grasp planning · investigating · 8+

- Original result — 15/16 isolated feasible misses were Household, all targeting bottle_blue
- Verified — Twelve misses recorded robot-obstacle collision rejections; three additionally recorded unreachable-grasp IK residuals on some candidates.
- Suspected — Specific clearances may depend on proxy inflation and contact-band height; this is not proven as the sole cause.
- Investigation — Reproduce baseline candidates, verify surviving body-band contact with collision probes, and compare on fresh fixtures.
- Acceptance — Demonstrate a justified reachable grasp approach on held-out household layouts with no hidden geometry.
- Attempted — Replayed the original hypotheses without modifying the fixture or relaxing limits. The dedicated replay reproduced all 45 candidate failures at the grasp waypoint. The three included radial jaw orientations did not fix the original endpoint or its sampled local approach. Phase 8 retains Household grasp-waypoint restrictions and does not open a path around an invalid grasp endpoint.
- Stabilization — Measured 42 hand-to-bottle clearance violations and three IK failures. The raised body-band fallback passed endpoint validation in all 15 controlled cases. A seed 1260 runtime regression validates the raised trajectory and stops before motors when camera preflight cannot localize the target.
- References — [benchmarks/phase7a.json](../benchmarks/phase7a.json) · [examples/household_motion_audit.py](../examples/household_motion_audit.py) · [benchmarks/phase7b.json](../benchmarks/phase7b.json)

## VLA-013 — Mug lacks a supported grasp model

7A · medium · geometry · open · 8+

- Original result — No accepted irregular-mesh grasp; scanned mug screened out in isolated tests
- Verified — Existing notebook/cuboid/cylinder grasp models do not apply.
- Suspected — Handle grasp may require explicit observed geometry and contact modeling.
- Investigation — Assess visible rim/body grasp alternatives and verify contacts.
- Acceptance — Accept only geometrically validated and physically tested mug grasps.
- Attempted — Kept the mesh as a conservative obstacle.
- References — [benchmarks/phase7a.json](../benchmarks/phase7a.json)

## VLA-014 — Notebook edge and table clearance prevent current grasps

7A · medium · grasp planning · physical_limitation · 8+

- Original result — Notebook screened out for thin-edge clearance and aperture signs; no selected thin-object plan
- Verified — Finger-to-table collision clearance is mandatory.
- Suspected — A purpose-built edge or fixture approach may work for suitably observed instances.
- Investigation — Test under-finger clearance with real geometry and without table penetration.
- Acceptance — Show positive measured table clearance and successful retention.
- Attempted — Explicit pre-contact clearance and edge-thickness screens.
- References — [benchmarks/phase7a.json](../benchmarks/phase7a.json)

## VLA-015 — Scanned apple exceeds the planned aperture with margin

7A · medium · grasp planning · physical_limitation · 8+

- Original result — Original apple screened out as incompatible; separately modeled 50 mm sphere succeeded
- Verified — The specified aperture is 80 mm and the original fitted grasp interval exceeds it with required clearance.
- Suspected — Different gripper or verified pose-specific grasp geometry could change eligibility.
- Investigation — Preserve the original fixture and test only explicitly different hardware/approach assumptions.
- Acceptance — Reject incompatible plans; any proposed alternative must verify width and physical retention.
- Attempted — Retained original dimensions and labeled smaller controlled sphere separately.
- References — [benchmarks/phase7a.json](../benchmarks/phase7a.json)

## VLA-016 — Endpoint validation leaves the intervening trajectory unverified

7A · critical · motion planning · partially_resolved · 7B / 8

- Original result — 0/251 independently invalid selected endpoints, with transit left pending
- Verified — Endpoint validation cannot imply interpolated path validity.
- Suspected — Discrete sampling may miss collisions below resolution.
- Investigation — Validate intermediate joint states plus inverse model clearance and measure execution in isolated cases.
- Acceptance — Use independent, denser replay and report any proxy-vs-fixture discrepancies; keep continuous guarantees out of scope.
- Attempted — Added direct interpolation and RRT-Connect with phase checks and replay guards. Independent Phase 7B replay validated 89/90 witnessed cases and 69/70 witnessed blocked-direct cases, with one timeout across the latter slice. Phase 8 reproduced the four narrow raw-path failures from the same RRT tree. Finer timed replay hit a finger obstacle before shortcutting. The same search with the retained shortcut passed both audits.
- References — [benchmarks/phase7a.json](../benchmarks/phase7a.json) · [benchmarks/phase7b.json](../benchmarks/phase7b.json)

## VLA-017 — Occlusion limits collision-world completeness

6B · high · collision modeling · partially_resolved · 8 / 10

- Original result — One early 6B accepted destination missed clearance from an undetected cylinder; corrected and replayed
- Verified — Raw-depth foreground clearance fixed that observed example; unknown or hidden regions remain.
- Suspected — Single-view geometry cannot represent occlusion and all object contours.
- Investigation — Calibrate multiview collision coverage and perception-change handling.
- Acceptance — Reject unsafe uncertain trajectories or report them as conditional without automatic execution.
- Attempted — Added raw-depth foreground buffers and a fresh independent rerun. Phase 8 tried two calibrated views and alternative motion candidates on the original package task. The pickup and lift regions remained unknown and execution was withheld.
- References — [benchmarks/phase6b.json](../benchmarks/phase6b.json)

## VLA-018 — Observed collision proxies missed true fixture contacts in camera proposals

7B · high · motion and collision modeling · partially_resolved · 8 / 10

- Original result — Classical B and C each proposed 47 trajectories; independent fixture replay rejected five in each setting
- Verified — Phase 8 reproduced all five Phase 7B failures at the target finger during approach or closure. True fixture penetration was 3.02 to 3.24 mm.
- Suspected — The nominal surrogate width and closure policy did not cover the true contact envelope. General proxy differences remain possible.
- Investigation — Add independent multiview safety validation and compare observed footprints with exact held-out fixtures.
- Acceptance — No independently invalid camera-derived trajectories in frozen evaluation, with explicit reporting of unknown coverage.
- Attempted — Excluded all five rejected proposals per setting; conditional trajectories do not execute. Phase 8 adds 2 mm of total modeled closure aperture and a bounded force-limited tactile close. Corrected replay validated 5/5 original and 12/12 fresh targeted cases; the prior policy validated 0/5 and 10/12 respectively.
- References — [benchmarks/phase7b.json](../benchmarks/phase7b.json) · [examples/execution_investigations.py](../examples/execution_investigations.py)

## VLA-019 — Two cylindrical carried-fixture models fail at the initial tool state

7B · medium · payload collision modeling · investigating · 8

- Original result — Five bottle and five container controlled carry cases remained unclassified with invalid start; the separate cylinder physical trial completed
- Verified — The policy reported carried-robot collision for the supplied start transforms.
- Suspected — The controlled starting offset may not represent a physically verified grasp for taller cylinders.
- Investigation — Generate the carried state from a measured retained grasp and compare shape-specific collision proxies.
- Acceptance — Demonstrate independently valid start poses and transport on diverse cylinders without bypassing tool collisions.
- Attempted — Kept the original cases with unknown feasibility and ran a separate real-motor warehouse cylinder trial.
- References — [benchmarks/phase7b.json](../benchmarks/phase7b.json)

## VLA-020 — Package transport remains conditional in both calibrated views

8 · high · collision and observation · open · 9 / 10

- Original result — Original Phase 7B package transport remained conditional in Phase 8 configured and oblique checks.
- Verified — Both views retained unknown pickup/lift corridor cells. No motors executed that trial.
- Suspected — Fixed camera visibility around the tool and payload limits corridor coverage.
- Investigation — Test multiview fusion or an independently supported visible approach.
- Acceptance — Reproduce verified package transport with observed corridor coverage, identity and retained grasp.
- Attempted — Tried the calibrated oblique view and validated candidate alternatives under the existing collision guards.
- References — [README.md](../README.md) · [examples/execution_investigations.py](../examples/execution_investigations.py)

## VLA-021 — Calibration and measured robot state can invalidate a pending plan

8 · high · runtime safety · partially_resolved · 9 / 10

- Original result — The controlled stale-observation intervention changed the simulation clock before preflight. The original plan was withheld.
- Verified — Freshness and state checks reject old snapshots and changed joints before motor commands.
- Suspected — Longer inference and changing physical scenes increase the need to revalidate at more checkpoints.
- Investigation — Exercise asynchronous perception and controller resets with bounded cancellation.
- Acceptance — No motion from an invalidated plan in frozen tests, with explicit freshness events.
- Attempted — Implemented fresh preflight capture and bounded replan. The stale red-cube pickup completed after replanning.
- References — [README.md](../README.md) · [examples/execution_investigations.py](../examples/execution_investigations.py)

## VLA-022 — Occlusion and uncertainty limit visual final-goal verification

8 · high · goal verification · partially_resolved · 9 / 10

- Original result — The first camera could not fit a released cube when the arm partly obscured its top footprint.
- Verified — An oblique camera recovered the center. At a nominal gap, uncertainty still prevented a definite clearance conclusion.
- Suspected — Camera placement and coarse geometrical assumptions reduce usable footprint evidence.
- Investigation — Compare independent multiview verification and test physically witnessed positives.
- Acceptance — Bound false success at zero on a frozen set and reduce physically verified false failures.
- Attempted — Added alternate final-view verification, conservative elevation checks and a signed directional verification reserve.
- Stabilization — Matched replay separates incomplete yellow target footprints from insufficient blue reference top-surface support. Added a bounded opposite-side calibrated view after unknown results, with conflicting target estimates and explicit identity ambiguity withholding success.
- Verification — The seed 1260 between placement uses the third calibrated view and passes the pose-oracle exclusion regression. The stabilization benchmark records each final condition and its observation.
- References — [README.md](../README.md) · [examples/execution_investigations.py](../examples/execution_investigations.py)

## VLA-023 — Raw RRT comparison differed at replay, not at search

8 · high · benchmark methodology · resolved · 9 / 10

- Original result — Phase 7B reported 65/70 raw versus 69/70 smoothed blocked feasible cases.
- Verified — The four narrow cases used the same 19-node tree, scene seed 1103 and search seed 1106. Finer timed sampling rejects the raw ten-waypoint path and accepts the four-waypoint shortcut.
- Suspected — Coarser tree edge validation can miss a collision that denser replay reveals.
- Investigation — Retain search versus replay counters separately in subsequent metrics.
- Acceptance — Reproduce all four cases with the same tree and budget and record the replay reasons.
- Attempted — The matched-budget audit reproduced finger-obstacle rejection on each raw path and passed independent replay on each shortcut.
- References — [README.md](../README.md) · [examples/execution_investigations.py](../examples/execution_investigations.py)

## VLA-024 — Classical grounding lacks non-cube category evidence

8 stabilization · high · perception and grounding · open · 10

- Original result — Fifty of 120 end-to-end cases ended at `unsupported_attribute`, covering ten repeated command families.
- Verified — The deterministic matcher requires evidence for an explicit noun. The classical observation source omits category labels, and the only category inference in the matcher is the observed upright cube fit.
- Attempted — Isolated failures by command family and retained category checks. A generic cylinder cannot establish a bottle or container identity.
- Acceptance — Validate category evidence on a frozen scene cohort and preserve rejection for wrong or ambiguous identities.
- References — [Failure analysis](execution_failure_analysis.md) · [Baseline audit](../benchmarks/phase8_stabilization_baseline.json)

## Phase 10A data coverage and open dependencies

| Issues | Available evidence and training objective | Acceptance and dependencies |
| --- | --- | --- |
| VLA-001, VLA-007 | Synthetic semantic boxes and official Open Images validation boxes. Train detector recall across simulated tabletop and public RGB domains. | Report frozen per-domain recall, precision and class confusion. The original sparse or zero YOLO coverage remains open. |
| VLA-002, VLA-003, VLA-004 | Candidate language records with typed machine prelabels and a 100-record review batch. Train structured command prediction after review. | Use independent reviewed labels and split by template family. Compare exact task structure, status and field accuracy before runtime use. |
| VLA-005, VLA-008, VLA-010, VLA-024 | Positive and negative crop pairs with category, color and selected relative spatial qualifiers. Train crop retrieval and scene-aware grounding separately. | Require known category evidence and report ambiguity, held-out layout accuracy, and public-domain gaps. Distinct held-out assets remain future work. |
| VLA-009, VLA-012, VLA-019 | Masked visible depth with metric physical annotations, near-aperture and cylinder cohorts, and clean/noise/dropout tests. | Report localization error and calibration. Household approach and Office aperture checks still need independent physical validation. |
| VLA-013, VLA-014, VLA-015, VLA-017, VLA-020, VLA-022 | Irregular geometry and thin-object observations, depth validity, and recorded runtime failures. | Preserve rejection for unverified grasp/contact geometry and unknown swept occupancy. Dataset coverage does not authorize a grasp or complete a collision model. |

[Phase 10A cohort cards](dataset_cards/phase10a.md) and [training acceptance protocol](training_plan.md).

## Phase 10B.1 detector readiness

VLA-001, VLA-007 and VLA-024 now have a seven-class YOLO export, frozen validation definitions, and an opt-in model route. Project precision, recall, and mAP acceptance depend on an actual checkpoint and the held-out synthetic test. VLA-009, VLA-012 and VLA-022 still require observed depth, uncertainty-aware localization, and independent runtime checks. [Detection training and acceptance](detection_training.md)

## Phase 10B.1 trained detector

The opt-in supervised model now provides independently evaluated semantic detections from the recovered synthetic-trained checkpoint. Report synthetic layout performance, public conditional-class results, and runtime RGB-D outcomes as separate measures. Open issues remain open until their end-to-end acceptance criteria are met. [Trained detection and integration results](detection_training_results.md)

## VLA-025 — Repeat supervised predictions can interrupt grasp approach

10B.1 · high · perception and association · investigating

- Verified — Benchmark Lab seed 42 confirmed the blue target at preflight. During approach, two supervised detections refined to the same blue-cube box and world center from observed depth. Association rejected the ambiguous identity.
- Experiment — An explicit replay option merges detections only when their semantic class, refined bounding box, and actual depth foreground mask agree exactly. Distinct masks, competing classes, and unresolved detections remain separate.
- Acceptance — Demonstrate reduced duplicate-driven stops on an independent camera-motion cohort, retain rejection for genuinely ambiguous identities, and show no new unsafe contacts or false completion.
- Evidence — [Integration benchmark](../benchmarks/phase10b1_results.json) and [detection results](detection_training_results.md).

## VLA-026 — Foreground and collision height cutoffs leave an unassigned target return

10B.1 stabilization · high · RGB-D collision integration · partially resolved in a controlled experiment

- Original result — Benchmark Lab seed 1260 had correct blue-cube detection and grounding, followed by an invalid lift-start collision result.
- Verified — The independent collision witness traced the hit to one observed blue-cube return at 7.12 mm above support. The raw guard tracks returns above 7 mm, while the configured mask starts above 8 mm.
- Attempted — An optional boundary experiment accepted only neighboring calibrated returns with measured hue and depth continuity. The collision rejection cleared, and visual lift verification still withheld success.
- Acceptance — Verify the boundary policy on held-out targets and adjacent hazards with unchanged collision and occupancy checks.
- Evidence — [Perception stabilization audit](perception_integration_stabilization.md) · [Measured benchmark](../benchmarks/phase10b1_stabilization.json)
