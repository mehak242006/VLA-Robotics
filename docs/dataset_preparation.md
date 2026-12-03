# Phase 10A dataset preparation

Run from the repository root using Python 3.11. Base vision and validation need the existing simulation dependencies. Use the existing neural environment for the optional PyTorch and pretrained checks.

~~~powershell
python -m scripts.prepare_datasets sources
python -m scripts.prepare_datasets audit
python -m scripts.prepare_datasets vision --root data/phase10a-pilot --count 2 --views 3
python -m scripts.prepare_datasets vision --count 167 --views 3
python -m scripts.prepare_datasets language --count 1800
python -m scripts.prepare_datasets grounding --count 5000
python -m scripts.prepare_datasets review --count 100
python -m scripts.prepare_datasets episodes --count 170
python -m scripts.prepare_datasets pusht --count 50
python -m scripts.prepare_datasets validate
python -m scripts.prepare_datasets export
python -m scripts.prepare_datasets visualize
python -m scripts.prepare_datasets smoke
python -m scripts.evaluate_phase10a_models
python -m scripts.prepare_datasets package
python -m scripts.prepare_datasets verify-package
python -m scripts.report_phase10a
~~~

The Open Images adapter reads the official [boxes CSV](https://storage.googleapis.com/openimages/v5/validation-annotations-bbox.csv), [boxable classes](https://storage.googleapis.com/openimages/v5/class-descriptions-boxable.csv), and [attribution rows](https://storage.googleapis.com/openimages/2018_04/validation/validation-images-with-rotation.csv) from `data/phase10a/public` as `boxes.csv`, `classes.csv`, and `images.csv`. Then run `python -m scripts.prepare_datasets public --count 500`. Individual image fetches are capped and resume by source ID. The original Open Images validation split remains an evaluation source. The COCO adapter accepts an already available official instances JSON and corresponding image folder with `coco --input ... --images ...`. [Dataset source and license manifest](dataset_manifest.json)

## Data contracts and split protections

`vision.jsonl` records calibrated optical-axis depth in millimetres, where zero encodes invalid pixels. Instance PNGs use zero for background and an observation-specific positive ID for visible pixels. Boxes are pixel XYXY, half-open. Object dimensions and world poses are offline annotations from the fixture, and invisible objects have no box. Full unoccluded pixel counts are unavailable. Visible pixel area is a visibility indicator. Viewpoints, lighting, layouts and depth noise/dropout vary. Existing asset size, textures, color and benchmark fixture definitions are preserved. Individual views of one scene share a split via a deterministic salted hash. Official public validation remains validation.

The manifest records historical JSON benchmark hashes and discovered seeds and command texts. Generated scene seeds are disjoint. Old evaluation observations and episodes are excluded. Language candidates exclude normalized historical instruction matches and group template families together. The validator checks cross-split exact RGB duplicates and a near-identical thumbnail fingerprint. Scene grouping keeps adjacent views together. Semantic paraphrase deduplication across unrelated templates and a separate unseen-asset benchmark remain open. Pretrained exposure to public images and language is unknown. [Cohort cards](dataset_cards/phase10a.md)

PushT keeps native two-dimensional actions, reward, done and success. Its video stream and source transition count are verified per episode. Panda uses native joint targets in radians, world-space positions in metres, original observation timestamps, contact feedback, and explicit missing fields. Success requires runtime and independent evaluation. Neither the observed simulator poses nor benchmark independent measurements are fed into runtime perception.

For Panda, the two lift families are training candidates, the yellow pickup family is validation, and the Warehouse sorting family is test. This small split is by task family, so it cannot match the vision split proportions. The evaluation index records all held-out trials and marks positive physical witnesses separately.

## Measured coverage

The 24-frame pilot preceded the full **2,004-frame** synthetic dataset. The full set covers 668 layouts and splits into 1,356 train, 315 validation, and 333 test observations. It contains 8,016 visible boxes. Semantic counts are 2,004 cube, 1,503 bottle, 1,002 each for mug, cylindrical container, package, and notebook, and 501 apple. Corresponding geometry families include cube, tapered cylinder, irregular mesh, cylinder, cuboid, thin cuboid, and irregular round. Fixed scene inventories explain the unequal counts.

There are 5,000 contrastive pairs across 212 scenes, evenly split between positive and negative. Of these, 2,504 use color/category naming and 2,496 add spatial attributes. There are 1,800 newly generated language candidates plus 120 preserved Phase 6A candidates. The generated split contains 1,267 train, 252 validation, and 281 test candidates. The review queue contains 100 records. No record in the prepared set was human-reviewed in this phase.

The Open Images import contains 445 decoded official validation JPEGs and 963 selected boxes. The available validated classes produced fewer than the requested 500 images. PushT contains 50 complete RGB episodes and 6,235 transitions. The source has no success flags set for these selected episodes. Retain the actual rewards and termination flags. The PushT source export cannot be counted as successful task demonstrations or directly executable Panda supervision.

The main Panda collection contains 170 physical attempts, with 105 independently verified successes and 65 failures. Benchmark Lab accounted for 91 successes and Warehouse for 14. Train, validation, and test contain 86, 42, and 42 attempts. The separately retained 24-attempt pilot informed prompt selection. Image capture is event-driven and telemetry is sampled, so the exports do not provide a dense synchronized action-video stream.

On eight synthetic validation views, classical detection matched 28/32 boxes and genuine YOLO-World returned zero detections. CLIP ranked the correct oracle crop first for 28/32 descriptions. FLAN-T5 matched the compact action sequence and first-target label on 2/6 separate examples. That small language check does not score complete constraint/dependency graphs. [Machine-readable measurements](../benchmarks/phase10a.json)

## Review and portability

Edit the ignored `review_batch.jsonl` in a JSONL editor. Fill `reviewer`, choose `accept`, `correct`, `reject`, or `flag_ambiguity`, and add review notes. Corrections carry a complete typed task object. Run `apply-review --input path/to/review.jsonl` to write a separate audit trail. Teacher-generated candidates are not independently verified labels.

`package --output outputs/phase10a/synthetic.zip` packages synthetic data and relative-path exports. The archive includes per-file SHA-256 hashes. Extract into a Colab or Kaggle workspace, verify hashes against `SHA256.json`, and pass the extracted root to the loader. Install the base pinned project dependencies and add the project's neural dependencies for the selected checkpoint. Existing asset notices apply to rendered materials. Public originals and policy videos are excluded from the portable archive. Bring trained checkpoints back separately into the Windows project weights directory with checksum verification and matching model metadata. [Training plan and KPI protocol](training_plan.md)
