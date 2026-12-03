# Phase 10A cohort cards

| Cohort | Data origin | Split and intended use | Main limit |
| --- | --- | --- | --- |
| Synthetic RGB-D | Calibrated TinyRenderer captures in all four environments | Grouped by environment and layout. Train, validation and test use distinct layout seeds. | Existing fixture identities recur across splits. Novel asset identities and environments need separate cohorts. |
| Open Images boxes | Official V5 validation boxes and JPEG mirror | Validation only, with original IDs and attribution | RGB only. Geometry and manipulation capability remain unknown. |
| Grounding | Visible crops paired with color/category and selected observable spatial descriptions | Inherits the source scene split | Crop-only text pairing does not encode scene context. Coverage of comparative sizes, unsupported descriptions and ambiguity is limited. |
| Language | 120 historical candidates and new deterministic compositional candidates | Original provenance retained. New candidates grouped by template family. | Machine prelabels require human review. No claim of independent authored structured supervision at scale. |
| PushT | Genuine LeRobot planar-pusher episodes | Source-provided train split | Different embodiment/action space. No depth, metric calibration, or gripper information. |
| Panda demonstrations | Fresh motor rollouts and independent task scoring | Separate successes, failures and already-satisfied with historical cases excluded | Sparse controller logging and constrained task-family coverage. |
