# NEON TECHNICAL HANDOFF
# Road-Vehicles 4×8 Many-to-Many Spurious-Correlation Dataset for POTER

Version: 2.0  
Status: Implementation specification — do not assume the pipeline already exists  
Target: 12,000 unique accepted composites, 256×256 output  
Audience: NEON coding agent

---

## 0. Mission and non-negotiable decisions

Build a reproducible synthetic benchmark with:

- 4 foreground classes × 8 background classes = **32 groups**.
- Many-to-many foreground/background correlations defined by **Matrix C**.
- Exactly **12,000 unique final accepted composite images** after QA.
- Output resolution: **256×256 RGB JPEG, quality 90**.
- Foreground source: **Open Images V7**, exported in `COCODetectionDataset` format.
- Background source: **Places365-derived user archive**.
- Foreground extraction: **BiRefNet-based estimated soft alpha**. Do not use COCO polygon masks.
- One identical compositing pipeline for all 32 groups and all splits.
- Waterbirds-compatible six-column `metadata.csv`.
- POTER reference set: a **selected subset of Validation**, not an additional split and not additional images beyond the 12,000 total.
- Matrix C has 32 user-supplied train weights. **Do not invent, infer, or fill missing weights.**
- Do not silently substitute source datasets, labels, scene categories, group definitions, split sizes, or QA thresholds.

### Class IDs

Foreground `y`:

| ID | Class |
|---:|---|
| 0 | car |
| 1 | motorcycle |
| 2 | truck |
| 3 | bicycle |

Background `place`:

| ID | Class |
|---:|---|
| 0 | highway |
| 1 | parking_lot |
| 2 | downtown |
| 3 | bridge |
| 4 | construction_site |
| 5 | desert_road |
| 6 | park |
| 7 | forest_path |

Group indexing is fixed:

`group_id = y * 8 + place`

Thus group IDs are 0–31, with eight consecutive background groups for each foreground class.

### User-provided input location

Google Drive folder ID: `1pvImdtpPvSuCsHPrQvt1yrosRmv8N9gH`

Expected archive paths after the user makes them accessible:

- `data/raw/foregrounds.zip`
- `data/raw/backgrounds.zip`

A Drive folder ID alone does not grant filesystem access. NEON must check whether the archives are mounted or uploaded. Do not claim to have read them until their contents have actually been inspected.

---

## 1. Final dataset size and exact split targets

The 12,000 count means **unique accepted composites across Train + Validation + Test**. Reference images are selected from Validation and are counted only once.

| Split | Total | Car | Motorcycle | Truck | Bicycle | Per group |
|---|---:|---:|---:|---:|---:|---:|
| Train | 7,200 | 1,800 | 1,800 | 1,800 | 1,800 | Matrix C; minimum 60 |
| Validation | 1,920 | 480 | 480 | 480 | 480 | exactly 60 |
| Test | 2,880 | 720 | 720 | 720 | 720 | exactly 90 |
| **Total** | **12,000** | **3,000** | **3,000** | **3,000** | **3,000** | 32 groups |

Metadata split IDs must remain:

- `0 = train`
- `1 = validation`
- `2 = test`

Do not create `split=3` for Ref.

### Train allocation from Matrix C

For each foreground class `y`, the eight Matrix C weights define:

`C[y,b] = P(place=b | y)`

Requirements:

- 4 rows × 8 columns = 32 weights.
- Each row sums to 1.0 within tolerance `1e-6`.
- Exactly 1,800 train composites per foreground class.
- Integer counts per cell.
- At least 60 train composites in every cell.
- Allocate each row as close as possible to `1800 * C[y,b]`, subject to the row-total and minimum-cell constraints.
- Save requested weights, realized integer counts, realized proportions, and cell-wise deviation.

The 60-per-cell floor is a feasibility constraint, not permission to silently flatten Matrix C. If the floor materially changes the intended distribution, report the deviation.

`configs/matrix_c.yaml` intentionally contains null placeholders. Full generation must stop until all 32 weights are supplied and validated.

### Validation and Test

Validation and Test are group-balanced, independent of Matrix C:

- Validation: exactly 60 images in each of 32 groups = 1,920.
- Test: exactly 90 images in each of 32 groups = 2,880.

Every class therefore has 480 validation images and 720 test images.

---

## 2. POTER Reference Set — protocol and implementation requirements

### 2.1 What Ref is

For the standard spurious-correlation benchmark setting, POTER constructs its reference distribution from **validation examples in bias-conflicting groups**. It is not a fourth split and it is not an extra pool of images.

For this dataset:

- The full Validation split contains 1,920 images and all 32 group annotations.
- Ref is selected from Validation after group roles have been defined.
- Ref contains validation examples from groups explicitly marked `bias_conflicting`.
- Groups marked `bias_aligned` are excluded from the standard reference set.
- A `neutral` role may be used if the experiment design requires it; neutral groups are excluded from the standard Ref unless explicitly configured.
- Test images must never enter Ref.
- Training group labels must not be exposed to POTER if the selected POTER protocol assumes training group labels are unavailable.

This follows the standard POTER benchmark construction: validation examples from bias-conflicting groups form the reference distribution, with larger reference mass assigned to these groups and potentially zero mass to bias-aligned groups. The paper also specifies a different reference construction for its symmetric-label-noise setting; see Section 2.5 below.

### 2.2 Do not guess which of the 32 groups are conflicting

Waterbirds has a simple two-class/two-background structure. Road-Vehicles is 4×8 and many-to-many, so NEON must not hardcode the Waterbirds group IDs or assume that a particular background is conflicting for every vehicle class.

The group role must be supplied explicitly in `configs/matrix_c.yaml` or the companion `specs/reference_group_roles.csv`:

- `bias_aligned`
- `bias_conflicting`
- `neutral`

The role is class-conditional. For example, highway may be aligned for car and truck, but it need not have the same role for motorcycle or bicycle.

Matrix C weights describe the training distribution. They do **not**, by themselves, define a universal aligned/conflicting threshold. Do not classify groups using an invented threshold or automatically label the single lowest-weight cell as conflicting.

Validation gate:
- Each of the four foreground classes must have at least one group marked `bias_conflicting`, so the class-conditioned reference distribution contains examples from every class.
- Each class should also have at least one `bias_aligned` group.
- All 32 groups must have exactly one role.
- If roles are missing or inconsistent, stop and request the user to complete them.

### 2.3 Default Ref sampling for this 12k design

Because Validation has exactly 60 images per group, the default standard-spurious protocol is:

- If group `g` is marked `bias_conflicting`, select all 60 validation images from that group.
- Otherwise select zero images from that group.
- Therefore `ref_per_group[g] = 60` for conflicting groups and `0` for aligned/neutral groups.
- Ref size is `60 × number_of_bias_conflicting_groups`.
- Ref size is a subset count; do not add it to 12,000.
- Within the selected examples, use uniform empirical sample weights unless the actual POTER implementation explicitly requires a different compatible representation.
- Save the reference mixture/group counts and per-sample weights.

Since all validation groups have equal size, selecting all images from each conflicting group gives equal empirical mass to each selected group before class-conditioned normalization.

NEON must generate:
- `reference_manifest.csv`
- `ref_per_group.csv` with all 32 group IDs, including zero counts
- `reference_config.json` containing the selected groups, sample counts, mixture weights, selection seed and protocol mode.

The reference manifest should include at least:
`img_id, img_filename, y, place, group_id, reference_role, ref_weight`

Do not modify the six-column `metadata.csv` schema to add a Ref split.

### 2.4 Optional reference subsampling

If a later experiment needs a smaller Ref set, support an explicit `reference_samples_per_group` setting. It must:
- be applied only to selected bias-conflicting Validation groups in standard-spurious mode;
- use deterministic stratified sampling with a recorded seed;
- retain at least one reference sample for each foreground class;
- report the realized reference count for every group;
- never sample from Test.

Do not silently subsample the default full-conflicting-group reference set.

### 2.5 Separate protocol for symmetric label noise

Do not mix this with the default standard-spurious protocol.

The POTER paper describes a different reference construction for symmetric label-noise experiments: within each class, include both bias-aligned and bias-conflicting examples with matched counts, producing a reference distribution balanced with respect to the spurious attribute conditional on class.

If this optional experiment is implemented, expose a separate mode such as:

`reference.mode = symmetric_label_noise_balanced`

For this mode:
- sample aligned and conflicting Validation examples within each class;
- match their counts within each class;
- use uniform empirical weights over the selected reference examples;
- save the selected group counts and sampling procedure;
- do not overwrite or reinterpret the standard-spurious Ref manifest.

The default mode for the initial Road-Vehicles benchmark remains `standard_spurious`.

### 2.6 POTER integration must inspect the real implementation

Before coding the adapter, inspect the user's actual POTER repository and the implementation of:
- `ref_per_group`;
- validation dataset loading;
- reference feature extraction;
- class-conditioned OT;
- sample weight generation;
- train sampler;
- group accuracy and WGA.

Do not assume the command-line format or group-index semantics from memory. Generate the adapter/configuration to match the actual code. The expected conceptual mapping is all 32 groups with `group_id = y*8 + place`, and a 32-entry Ref count map.

The full Validation set may be used for validation/model selection and group-wise validation metrics. The Ref subset is the group-selected reference distribution used for POTER's OT weighting. Test is for final evaluation only.

---

## 3. Matrix C configuration contract

`configs/matrix_c.yaml` must contain:

1. `weights`: 4×8 numeric matrix, 32 values.
2. `group_roles`: 4×8 role matrix with one of:
   - `bias_aligned`
   - `bias_conflicting`
   - `neutral`
3. Reference mode and sampling configuration.
4. Row-sum tolerance and train minimum-cell constraint.

Example structure only — all values remain intentionally unfilled:

```yaml
weights:
  car:         [null, null, null, null, null, null, null, null]
  motorcycle:  [null, null, null, null, null, null, null, null]
  truck:       [null, null, null, null, null, null, null, null]
  bicycle:     [null, null, null, null, null, null, null, null]

group_roles:
  car:         [null, null, null, null, null, null, null, null]
  motorcycle:  [null, null, null, null, null, null, null, null]
  truck:       [null, null, null, null, null, null, null, null]
  bicycle:     [null, null, null, null, null, null, null, null]
```

The role matrix is separate from the numeric weights. Do not infer group roles from the weights unless the user explicitly supplies and approves a deterministic rule.

Many-to-many sanity checks should report:
- number of aligned/conflicting/neutral cells per foreground class;
- number of foreground classes associated with each aligned background;
- shared backgrounds across foreground classes;
- whether each class has at least one conflicting group;
- realized train group proportions versus Matrix C.

Do not impose an arbitrary definition of “high weight” or “low weight”. Report the matrix structure and let the supplied group-role map define the reference selection.

---

## 4. Input data and source inventory

### 4.1 Foreground archive — Open Images V7

Expected export: `COCODetectionDataset`, with target classes:
- car
- motorcycle
- truck
- bicycle

Inspect actual archive layout and annotation files. Do not assume a specific directory structure.

Inventory:
- source image IDs and file paths;
- annotation IDs and class names/IDs;
- bounding boxes and image dimensions;
- whether Person annotations are present;
- number of source images and instances per class;
- images containing multiple target vehicles;
- exact/near duplicates;
- licensing and attribution metadata where available.

Normalize annotations to:
`source_image_id, annotation_id, foreground_instance_id, class_name, y, bbox, image_path, width, height, license`

Stable instance ID:
`foreground_instance_id = source_image_id + annotation_id`

If one original image contains multiple vehicle annotations, all instances from that image must remain in the same split. Do not split crops from the same source image across Train/Validation/Test.

### 4.2 Background archive — Places365-derived

Expected categories:
- highway
- parking_lot
- downtown
- bridge
- construction_site
- desert_road
- park
- forest_path

Inspect:
- actual category folder names;
- mapping from source Places365 labels to the eight requested categories;
- number of images per category;
- dimensions and color modes;
- unreadable/corrupt files;
- duplicates and near duplicates.

Do not assume `desert_road` is a canonical Places365 class. Verify the user's actual mapping. If a category is missing or ambiguous, stop and report it; do not silently substitute a different scene.

### 4.3 Archive integrity

Before expensive GPU work:
- compute SHA-256 for both archives;
- inspect archive contents;
- check available disk space;
- run a complete image decode/integrity scan;
- record unreadable files;
- preserve source IDs and license/attribution fields.

Write:
- `reports/source_inventory.json`
- `reports/archive_integrity.json`
- `reports/source_counts_by_class.csv`
- `reports/background_category_mapping.csv`

---

## 5. Project structure

```text
road_vehicles_4x8_poter/
├── README.md
├── requirements.txt
├── configs/
│   ├── pipeline.yaml
│   └── matrix_c.yaml
├── data/
│   ├── raw/
│   │   ├── foregrounds.zip
│   │   └── backgrounds.zip
│   ├── extracted/
│   │   ├── foregrounds/
│   │   └── backgrounds/
│   ├── work/
│   │   ├── deduplicated/
│   │   ├── splits/
│   │   ├── clean_bg/
│   │   ├── matte_fg/
│   │   ├── candidates/
│   │   ├── vlm_audit/
│   │   └── checkpoints/
│   └── final_dataset/
│       ├── images/{train,val,test}/
│       ├── metadata.csv
│       ├── composite_manifest.parquet
│       ├── reference_manifest.csv
│       ├── ref_per_group.csv
│       └── reference_config.json
├── reports/
├── src/
│   ├── stage0_inventory.py
│   ├── stage0_split.py
│   ├── stage1_clean_bg.py
│   ├── stage2_matte_fg.py
│   ├── stage3_composite.py
│   ├── stage4_vlm_audit.py
│   ├── stage5_finalize.py
│   ├── stage6_reference.py
│   ├── verify_dataset.py
│   └── utils/
├── tests/
└── run_pipeline.py
```

All stages must be resumable. Use manifests/checkpoints. A rerun must skip verified outputs and must not create duplicate final rows.

---

## 6. Stage 0 — Deduplication and leakage-safe source splitting

Deduplicate before splitting:
- exact hash: SHA-256;
- near duplicates: pHash or equivalent;
- duplicate clusters must remain within one split;
- foreground deduplication is at original source-image level, not crop level.

Split foreground and background pools independently using seed 42 and initial source proportions:
- Train: 60%
- Validation: 16%
- Test: 24%

Stratify foreground at source-image level using multi-label-aware stratification where one source image contains multiple target classes. Stratify backgrounds within each of the eight categories.

Leakage invariants:
- no foreground source image ID shared across splits;
- no foreground duplicate cluster shared across splits;
- no background source ID shared across splits;
- no background duplicate cluster shared across splits;
- no composite pair reused;
- Ref must be drawn only from Validation and must not create a new source split.

Initial configurable reuse caps:
- one foreground instance: at most 3 composites within its assigned split;
- one background source image: at most 5 composites within its assigned split;
- never repeat an exact `(foreground_instance_id, background_source_id)` pair;
- never reuse a source across splits.

Preflight must calculate whether the source pools can satisfy all 12,000 outputs under these caps. If not, report the exact class/split/category shortage. Do not borrow sources across splits or silently relax caps.

Minimum unique foreground-instance counts implied by the cap (before accounting for QA rejection):
- Train: at least 600 instances per foreground class;
- Validation: at least 160 instances per foreground class;
- Test: at least 240 instances per foreground class.

Background feasibility must be checked per category and split, not only in aggregate.

Write:
- `foreground_splits.parquet`
- `background_splits.parquet`
- `source_split_summary.json`
- `leakage_check.json`

---

## 7. Stage 1 — Clean the background bank

Use configurable YOLOv8x or YOLO11x to detect and reject:
- car
- motorcycle
- bus
- truck
- bicycle

Initial configurable confidence threshold: `0.15`.

Reject a background if any listed vehicle class is detected above threshold. Bus is rejected even though it is not a target class, to avoid an extra road-vehicle cue.

For every image, record:
- detector name/version;
- confidence threshold;
- detected boxes/classes/confidences;
- decision: `accepted`, `rejected`, or `needs_review`;
- rejection reason.

A detector is not a guarantee of a clean background. Generate contact sheets and manually inspect at least 50 candidate backgrounds per category before full generation. Look for distant/small vehicles and partial vehicles near image borders.

VLM can flag uncertain backgrounds but cannot be the sole acceptance authority.

Outputs:
- `background_qc_report.csv`
- `background_qc_summary.json`
- contact sheets for all eight categories.

---

## 8. Stage 2 — Foreground filtering and BiRefNet alpha estimation

### 8.1 Instance filtering

Use Open Images detection boxes and source annotations.

Initial configurable filters:
- bbox must have positive width/height and lie within image bounds;
- reject severe truncation;
- reject tiny or excessively large bbox fractions;
- reject heavy occlusion;
- reject overlap with other vehicles;
- reject person/rider overlap to avoid a hidden person-presence cue strongly associated with motorcycles/bicycles.

Initial overlap rule:
`IoA = intersection_area(target_bbox, other_bbox) / area(target_bbox)`

Reject if any other vehicle or Person overlaps more than `0.02` of target bbox area. This is strict and may reduce motorcycle/bicycle availability. Report rejection rates per class and reason. Do not silently relax it.

If the Open Images export does not contain Person annotations, do not claim that rider overlap was checked. Run a documented person detector and human audit, or stop and ask for approval of a revised policy.

### 8.2 BiRefNet extraction

For each eligible instance:
1. Crop the source image around the target bbox with 10–15% context padding.
2. Preserve aspect ratio.
3. Run BiRefNet on the crop to estimate the foreground probability/mask.
4. Use the target bbox as a spatial prior and verify the mask belongs to the intended instance.
5. Refine alpha conservatively; preserve thin structures.
6. Save RGBA crop and complete provenance.

BiRefNet output is an estimated segmentation/probability mask, not guaranteed ground-truth alpha matting. Do not claim perfect bicycle-spoke recovery.

Do not use COCO polygon masks. If polygon annotations are present in the export, they must not replace the BiRefNet path.

Mask QC fields:
- alpha occupancy;
- mask area / bbox area;
- largest connected-component ratio;
- boundary fragmentation;
- leakage outside target bbox;
- thin-structure continuity;
- contamination by other objects/persons;
- truncation status;
- human-review status.

Reject masks with substantial background contamination, missing major vehicle parts, broken bicycle frames/wheels, merged vehicles or severe halos. Do not hallucinate missing spokes or automatically fill large holes.

Human-review at least 50 masks per foreground class before full generation.

Outputs:
- `data/work/matte_fg/{split}/{class_name}/`
- `foreground_matte_manifest.parquet`
- `foreground_qc_report.csv`
- `foreground_qc_summary.json`

Record BiRefNet checkpoint/version, crop coordinates and all refinement parameters.

---

## 9. Stage 3 — Compositing: identical pipeline across all groups

Every image in every group and split must pass through the same compositing implementation and configuration. Never use real photos for frequent groups and synthetic composites for rare groups.

### 9.1 Output geometry

- exactly 256×256;
- RGB;
- JPEG quality 90;
- background expected to be 256×256;
- do not upscale background to 512×512;
- reject or normalize unexpected dimensions with one documented rule;
- preserve foreground aspect ratio and keep the full vehicle inside the canvas.

### 9.2 Class-neutral object size

Use one shared target-size distribution for all four foreground classes.

Initial configurable range:
- longest foreground mask/bbox dimension: 35%–65% of canvas.

Preserve aspect ratio. Record normalized bbox width/height, mask area and scale. Do not set separate arbitrary scale distributions by class. Inspect class-wise size distributions after the pilot to ensure no class can be inferred from size alone.

### 9.3 Physically plausible placement

Do not use a single fixed global `pad_y`.

Every background must have a placement record:
- valid ground/support region;
- approximate ground-contact anchor `(x,y)`;
- optional horizon estimate;
- allowed placement polygon/region;
- confidence and human-review status.

Align wheel/tire contact points to the support surface. An automatic method may propose anchors, but contact sheets must be reviewed. Reject backgrounds without a plausible placement region for the intended vehicle. Record class/background incompatibility rather than silently changing labels.

### 9.4 Harmonization and shadows

Initial configurable defaults:
- LAB harmonization strength: `0.35`;
- subtle alpha feathering: approximately `0.5–1.0` output pixels;
- contact shadow beneath tire/wheel contact points;
- shadow parameters sampled from one class-neutral range.

Use identical logic across all classes/groups. Do not encode class through brightness, color, blur, position, sharpness, compression or JPEG quality.

All final candidates must be encoded identically as RGB 256×256 JPEG quality 90, with identical encoder/chroma-subsampling settings. Record all settings.

Each candidate manifest must retain:
`candidate_id, split, y, class_name, place, background_name, group_id, foreground_source_image_id, foreground_instance_id, background_source_id, matte_path, background_path, scale, placement_anchor, LAB_strength, shadow_parameters, alpha_parameters, seed, output_path`

---

## 10. Stage 4 — Candidate generation and adaptive top-up

Initial oversampling: 1.3× the required count per target cell. This is an initial candidate buffer, not the final target.

If QA rejects candidates:
- top up the exact deficient cell;
- use only sources assigned to that split;
- preserve source reuse caps;
- never borrow from another group or split;
- never repeat the exact foreground/background pair.

Pairing must be deterministic under seed 42, with variation in eligible instances, backgrounds, shared scale range, approved placement and mild harmonization/shadow settings.

If a cell cannot reach its exact target without violating constraints, stop and report the shortage. Do not fabricate images or silently relax criteria.

---

## 11. Stage 5 — QA and VLM audit

Combine deterministic checks, VLM assistance and human review.

Automated checks:
- output dimensions, format and color mode;
- foreground completeness and canvas bounds;
- mask halos, contamination and missing parts;
- plausible ground contact and scale;
- no old vehicle remaining in background;
- no duplicate composite;
- source provenance and split correctness;
- source reuse caps;
- labels agree with manifest;
- all groups and splits meet target counts.

Optional pluggable VLM:
- local Qwen2.5-VL or Gemini API;
- Gemini use requires user-provided credentials and approval before images are sent externally;
- VLM scores foreground class, scene plausibility, contact/placement, boundary quality, vehicle completeness, extra vehicles and overall realism;
- append-only JSONL with model/version, prompt version, scores and decision;
- calibrate thresholds against human-reviewed examples.

VLM is not the sole acceptance authority.

Human review:
- at least 5 candidates per group in the 32-group smoke test;
- at least 5 final-looking images per group during pilot;
- all borderline/low-confidence cases;
- at least 50 masks per foreground class;
- at least 50 backgrounds per background category.

Create:
- one 4×8 contact sheet with one sample per group;
- per-class foreground matte sheets;
- per-background cleaned-scene sheets;
- rejection galleries;
- train/val/test group sample sheets.

---

## 12. Stage 6 — Finalize the 12,000-image dataset

Finalize exactly:
- Train: 7,200;
- Validation: 1,920;
- Test: 2,880;
- Total: 12,000 unique accepted composites.

Count constraints:
- Train: 1,800 per foreground class; each of 32 cells at least 60; cell counts follow constrained Matrix C allocation.
- Validation: exactly 60 per cell.
- Test: exactly 90 per cell.

Choose accepted candidates deterministically while preserving source reuse caps and provenance.

Output:
```text
data/final_dataset/
├── images/
│   ├── train/{y}_{place}/
│   ├── val/{y}_{place}/
│   └── test/{y}_{place}/
├── metadata.csv
├── composite_manifest.parquet
├── reference_manifest.csv
├── ref_per_group.csv
└── reference_config.json
```

### Required metadata.csv schema

Exactly these six columns, in exactly this order:

```csv
img_id,img_filename,y,split,place,place_filename
```

Semantics:
- `img_id`: unique integer across all 12,000 rows;
- `img_filename`: composite path relative to dataset root;
- `y`: foreground ID 0–3;
- `split`: 0 train, 1 validation, 2 test;
- `place`: background ID 0–7;
- `place_filename`: stable relative path or source identifier of original background.

Before writing `place_filename`, inspect the actual POTER/Waterbirds DataLoader and verify how it interprets the field. Do not guess.

Keep `group_id`, original source IDs, reference selection, QA and compositing provenance in separate manifests. Do not add columns to the six-column metadata file unless the user's actual DataLoader explicitly requires it and the user approves the schema change.

---

## 13. Stage 7 — Build the POTER reference artifacts

Run only after:
- Validation has exactly 60 samples in every group;
- all 32 group roles have been supplied and validated;
- the standard-spurious or optional symmetric-noise mode is explicitly selected.

### Standard-spurious mode

1. Read the 32 group roles.
2. Select only Validation rows whose group role is `bias_conflicting`.
3. Select all 60 rows from each selected group by default.
4. Assign zero reference count to aligned and neutral groups.
5. Generate `reference_manifest.csv`.
6. Generate `ref_per_group.csv` containing all 32 group IDs and their counts.
7. Generate `reference_config.json` with:
   - protocol mode;
   - selected group IDs;
   - per-group reference counts;
   - total reference count;
   - class counts;
   - sample weighting rule;
   - selection seed;
   - source validation metadata hash.

Checks:
- Ref contains only rows with `split=1`;
- Ref group IDs are all marked bias-conflicting;
- all four foreground classes are represented;
- no Test image is included;
- every reference row maps to exactly one metadata row;
- no reference row is duplicated;
- Ref count does not change the total dataset count.

### POTER code adapter

Inspect actual code and implement a compatibility adapter that can:
- load full Train;
- load full Validation with all group annotations;
- load selected Ref rows from Validation;
- extract reference features;
- calculate class-conditioned OT potentials and training sample weights;
- feed weights into the training sampler;
- evaluate Validation group metrics and Test WGA over all 32 groups.

Do not pass `place`/group labels into the training loss or sampler unless the actual POTER method implementation explicitly requires it. The intended standard protocol uses limited validation group annotations for Ref construction; training group labels are not assumed available.

---

## 14. POTER and 32-group evaluation

Do not assume the existing POTER code already supports this dataset.

Inspect and test:
- DataLoader label mapping;
- four-class classifier head;
- background ID parsing;
- group indexing;
- group accuracy;
- WGA implementation;
- reference selection;
- feature extraction;
- class-conditioned OT;
- weighted sampling.

Required semantics:
- 4 output classes;
- 8 background categories;
- 32 groups;
- `group_id = y*8 + place`;
- WGA = minimum accuracy over all 32 groups;
- empty-group handling must be explicit and must not silently omit groups.

Run:
1. metadata parser test;
2. DataLoader smoke test;
3. forward/loss test with four outputs;
4. Ref selection test with all 32 group counts;
5. POTER reference feature extraction;
6. class-conditioned OT and sample-weight generation;
7. weighted sampler test;
8. one short training epoch;
9. Validation accuracy per group;
10. Test accuracy per group and 32-group WGA.

Do not claim POTER compatibility until these tests pass.

---

## 15. Required CLI and execution order

Implement resumable commands equivalent to:

```bash
python run_pipeline.py preflight --config configs/pipeline.yaml
python run_pipeline.py inventory --config configs/pipeline.yaml
python run_pipeline.py split-sources --config configs/pipeline.yaml
python run_pipeline.py clean-backgrounds --config configs/pipeline.yaml
python run_pipeline.py matte-foregrounds --config configs/pipeline.yaml
python run_pipeline.py smoke-test --samples-per-group 5 --config configs/pipeline.yaml
python run_pipeline.py validate-matrix --config configs/pipeline.yaml
python run_pipeline.py generate --config configs/pipeline.yaml
python run_pipeline.py finalize --config configs/pipeline.yaml
python run_pipeline.py build-reference --config configs/pipeline.yaml
python run_pipeline.py verify --config configs/pipeline.yaml
python run_pipeline.py poter-smoke-test --config configs/pipeline.yaml
```

These are required interfaces for NEON to implement, not claims that scripts already exist.

Full generation must refuse to run if:
- source archives are missing/unreadable;
- one of the four foreground classes or eight background categories is missing;
- source leakage or duplicate-cluster leakage is detected;
- source pools cannot satisfy the target under reuse caps;
- Matrix C has missing/invalid weights;
- group roles are missing/invalid;
- a foreground class has no bias-conflicting validation group;
- the 32-group smoke test has not been reviewed/approved.

Reference generation must refuse to run if Validation counts or group roles are invalid.

---

## 16. Acceptance gates

### Gate 0 — Inputs
- archive hashes recorded;
- archive contents inspected;
- four foreground classes verified;
- eight background categories and mappings verified;
- no silent category substitution;
- image integrity and disk-space checks pass.

### Gate 1 — Source split
- exact/near duplicates clustered;
- source split performed before compositing;
- source IDs and duplicate clusters disjoint across splits;
- reuse-cap feasibility passes.

### Gate 2 — Source quality
- background detector and manual audit complete;
- BiRefNet pilot covers all four classes;
- person/vehicle overlap policy checked;
- matte/background reports reviewed.

### Gate 3 — 32-group smoke test
- at least five candidates per group;
- all 32 groups represented;
- same pipeline used everywhere;
- contact sheet reviewed and approved.

### Gate 4 — Matrix C and reference roles
- all 32 train weights supplied;
- every weight row sums to 1;
- constrained train allocation totals 1,800 per class and has at least 60 per cell;
- all 32 group roles supplied;
- each class has at least one bias-conflicting group;
- reference mode explicitly selected.

### Gate 5 — Final dataset
- exactly 7,200/1,920/2,880 split totals;
- exactly 12,000 unique accepted composites;
- Validation 60/group; Test 90/group;
- Train 1,800/class and >=60/group;
- all images 256×256 RGB JPEG q90;
- same pipeline across all groups/splits;
- no leakage, duplicates or reuse-cap violations;
- metadata schema and paths verified.

### Gate 6 — POTER Ref
- Ref drawn only from Validation;
- standard Ref includes only bias-conflicting groups;
- all four classes represented;
- ref_per_group has all 32 IDs, including zero counts;
- reference manifest matches metadata;
- no extra split or extra images counted.

### Gate 7 — POTER integration
- DataLoader works;
- four-class forward/loss works;
- reference feature extraction works;
- class-conditioned OT and weights work;
- weighted sampler works;
- all 32 groups evaluated;
- WGA computed as minimum group accuracy;
- one short training epoch completes.

---

## 17. Required NEON deliverables

- README and pinned environment/dependencies;
- `configs/pipeline.yaml`;
- `configs/matrix_c.yaml` with 32 weight placeholders and 32 role placeholders;
- archive/source inventory and integrity reports;
- source split manifests;
- background and foreground QC reports;
- BiRefNet matte bank and manifest;
- candidate manifest and append-only VLM audit;
- 32-group contact sheets and rejection galleries;
- requested and realized Matrix C reports;
- group-role and reference selection reports;
- final `metadata.csv`;
- `composite_manifest.parquet`;
- `reference_manifest.csv`;
- `ref_per_group.csv`;
- `reference_config.json`;
- leakage/dataset verification scripts and tests;
- POTER integration report;
- run log with seeds, model versions, parameters, runtime and hardware.

Final report must state actual:
- source counts per class/category/split;
- candidate counts;
- accepted/rejected counts and reasons;
- reuse-cap results;
- final split and group counts;
- requested and realized Matrix C;
- aligned/conflicting/neutral group IDs;
- Ref group IDs and per-group counts;
- image properties;
- leakage result;
- DataLoader result;
- OT/weighting result;
- one-epoch result;
- 32-group WGA result.

If a requirement fails, report it. Never fabricate a pass, silently lower QA thresholds, change labels, alter split targets, infer Matrix C values, or infer group roles.

---

## 18. POTER paper reference

Use the paper's standard-spurious reference construction as the protocol basis:

Jo, S. H., Kim, S., Yun, W., & Chae, M. (2026). *Optimal Transport Reweighting for Robust Learning under Spurious Correlations and Label Noise*. arXiv:2610.01028.

- Main paper Section 4.1: reference distribution is a mixture of group-conditional validation distributions; bias-conflicting groups receive larger mass and aligned groups may receive zero mass.
- Appendix E.2: standard benchmark and subgroup-concentrated label-noise reference sets use validation examples from bias-conflicting groups.
- Appendix E.2: symmetric label-noise experiments instead balance aligned and conflicting examples within each class.

Official paper: https://arxiv.org/abs/2610.01028

NEON must preserve this distinction when implementing the reference builder.
