# Phase 10B.1 supervised detection

The checkpoint prepares a synthetic-only experiment for manually executed GPU training. The taxonomy vla-detection-v1 has fixed zero-based classes apple, bottle, container, cube, mug, notebook, and package. These seven names match synthetic semantics. Geometry, color, asset identity, and manipulation feasibility remain separate. A public book does not establish a notebook identity, a coffee cup does not guarantee a mug, and a pitcher does not establish the project container class. Public evaluation scores exact Apple, Bottle, and Mug mappings. COCO pretrained weights have compatible apple and bottle output names in the prepared cohorts.

## License and sources

YOLO11n is the lightweight starting point and uses the official 5.6 MB v8.3.0 checkpoint. The software and models are offered under AGPL-3.0 and Enterprise terms. Ultralytics describes the AGPL option for compatible open research and source disclosure. Review obligations for the complete combined project and fine-tuned weights before publishing or using this pipeline in a proprietary or commercial context. Obtain applicable permission or select another detector if those terms conflict with the intended use. The portable archive includes no model weights and installs the separately distributed dependency. [YOLO11 model documentation](https://docs.ultralytics.com/models/yolo11/) and [Ultralytics license terms](https://www.ultralytics.com/license).

Synthetic RGB uses existing project assets. The YCB mug and apple are rendered adaptations of the Yale-CMU-Berkeley Object and Model Set, CC BY 4.0. Original asset attribution and modifications are bundled under assets/README.md. The training archive excludes original source meshes, public images, unrelated metadata, and robot rollout videos. [YCB distribution](https://registry.opendata.aws/ycb-benchmarks/)

No public train images were admitted. Official training boxes, verified image labels, and attribution indexes together require 3.27 GB before any image download. A regular YOLO objective treats unlabeled regions as background, and positive labels and boxes alone cannot establish completeness across the seven project classes. A future public-only or mixed experiment requires verified class coverage or a loss/evaluation protocol that masks unknown labels. Keep class IDs global when combining sources. Exclude group-of from ordinary instance supervision, retain usable truncated or occluded instance boxes where their source labels are verified, and keep subtype mappings explicit. The 445 official public validation images remain evaluation-only. Public scores cover images with positive annotated coverage for the exact class. False positives on unverified image-class pairs are outside that denominator. [Official Open Images format and downloads](https://storage.googleapis.com/openimages/web/download_v7.html)

## Data and experiments

The exporter first revalidates Phase 10A RGB, depth, masks, camera metadata and provenance. It then makes a detector-only copy with normalized YOLO labels. Training, validation and test use the original 1,356 / 315 / 333 image layout split. Train/test asset identities overlap by design. There is no unseen-asset cohort or measured full-object occlusion fraction. Small-object and per-environment cohorts are available. Use train previews and validation scores for selection. Release the test set only after choosing a model. The original public validation cohort stays separate.

The initial pilot is five epochs. The full profile is 50 epochs with patience 10, 640 pixels, batch 16, seed 10401, AMP, and AdamW. Reduce the batch to 8 or 4 for limited VRAM. Worker count and device are configurable. Color hue stays fixed to preserve later color evidence. Moderate saturation, brightness, scale, translation and rotation apply only to RGB and labels. Flips, mosaic, mixup, copy-paste and perspective warps are disabled. Augmented pixels do not enter metric RGB-D geometry training.

Reserve about 2 GB of writable space for dependencies already installed, extracted RGB data and retained results, plus the cloud runtime's environment allocation. For a T4-class GPU, start with 8-12 GB available VRAM for the batch-16 pilot. A planning estimate of 30-90 seconds per epoch gives 3-8 minutes for the pilot and 25-75 minutes for 50 epochs, plus setup and validation. These are estimates pending the actual pilot and depend on the GPU, input pipeline and batch size.

## Run manually on Colab or Kaggle

1. Use a Python 3.11+ runtime with a CUDA accelerator. In Kaggle enable Internet if the dependency and official initialization are not attached as offline inputs.
2. Upload the training ZIP manually to Colab or attach it as a Kaggle input. Open the supplied notebook and set the ZIP path and expected SHA-256 from the companion checksum file.
3. Install dependencies, extract to writable storage, verify the archive and file checksums, then run validation and preview the samples.
4. Fetch the official initialization in the notebook and verify its SHA-256. Run only the pilot first. Review loss, validation, resource use, and saved checkpoint.
5. When approved, run the full cell. Retain last.pt and its original run directory for interruptions. Copy the run to a persistent location manually before a session ends. On resume re-extract the dataset to the same location used by the interrupted run and set the argument to the trusted last.pt. Resume continues the original profile and epoch schedule.
6. Download best.pt and the adjacent best.json together, plus results.csv, validation visualizations and dataset-SHA256.json. Keep originals and place the verified project checkpoint in weights/detection on Windows.

## Windows evaluation and runtime integration

Use the existing neural environment. The runtime requires a trusted local .pt and matching JSON sidecar with seven class indices, architecture, dataset and taxonomy versions, SHA-256, validation, dependency and training provenance. Pickle-backed checkpoints can execute code on load. Check the artifact's origin before acknowledging trust. An absent or incompatible model produces an explicit failure. The runtime uses typed semantic boxes with no model mask. Existing depth foreground extraction can provide a separately marked observed mask. Without one, geometry stays unavailable.

~~~powershell
python -m training.detection.export build
python -m training.detection.export validate --root data/phase10b1
python -m training.detection.smoke --root data/phase10b1
python -m training.detection.train --root data/phase10b1 --profile pilot
python -m training.detection.evaluate --root data/phase10b1 --backend pretrained --weights weights/detection/yolo11n.pt --output outputs/phase10b1/pretrained.json
python -m training.detection.evaluate --root data/phase10b1 --backend supervised --weights weights/detection/best.pt --trust-checkpoint --split test --confirm-test --output outputs/phase10b1/test.json
python -m training.detection.evaluate --root data/phase10b1 --backend supervised --weights weights/detection/best.pt --trust-checkpoint --public data/phase10a/public/detection.json --output outputs/phase10b1/public-validation.json
python -m examples.execution_demo --direct --mode supervised_yolo --supervised-weights weights/detection/best.pt --trust-checkpoint --environment household --plan-only --command "Lift the blue bottle" --output-dir outputs/phase10b1/household-plan
python -m training.detection.replay --weights weights/detection/best.pt --trust-checkpoint --output outputs/phase10b1/closed-loop.json
~~~

Use the same validation rows for classical, genuine YOLO-World, and supervised experiments where compatible. Classical evaluation is class-agnostic. The pretrained supervised baseline uses its compatible COCO labels. The evaluator reports confidence-threshold precision/recall/F1, AP at IoU 0.50 and 0.50:0.95, confusion, FP/FN, matched IoU, detection confidence calibration, latency and available process memory counters. The full training workflow also saves Ultralytics validation plots. For learned localization and downstream execution compare observations, grounded bindings, and physical verification with existing independent criteria and separate output files. Preserve all collision, depth and recovery guards.

The initial targets are 90% precision, 85% recall and 85% mAP@0.50 on synthetic test, stronger compatible per-class evidence, practical CPU latency, and no safety regression. These are future acceptance criteria. Public or downstream task improvements require separate measurement.
