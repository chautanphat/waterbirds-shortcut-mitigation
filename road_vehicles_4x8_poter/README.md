# Road-Vehicles 4×8 Many-to-Many Spurious-Correlation Dataset for POTER

Implements the complete v2.0 specification in `NEON_HANDOFF_RoadVehicles_4x8_POTER.md`:
- **32 groups** (`4` foreground classes × `8` background classes, `group_id = y * 8 + place`)
- **12,000 unique accepted composites**: Train `7,200` (`1,800`/class, Matrix C constrained integer allocation with floor `>= 60`/group), Validation `1,920` (`60`/group), Test `2,880` (`90`/group)
- **Output format**: `256×256` RGB JPEG quality 90 (`subsampling=2`, identical encoder across all groups & splits)
- **Foreground extraction**: BiRefNet estimated soft alpha ONLY (COCO polygon masks explicitly forbidden)
- **POTER Reference Set**: Selected subset of Validation (`split=1`) — never an extra split and never counted beyond 12,000. Supports `standard_spurious` (default: all 60 Val images from `bias_conflicting` groups) and separate `symmetric_label_noise_balanced` mode.

## Execution Order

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

## Required User Inputs Before Full Execution

1. **Gate 0 (Source Archives)**: Place `foregrounds.zip` (Open Images V7 `COCODetectionDataset`) and `backgrounds.zip` (Places365-derived 8 categories) under `data/raw/`. Ensure adequate free disk space (recommended >= 20 GB).
2. **Gate 2 & 3 (Visual Audits)**: Review contact sheets under `reports/contact_sheets/` and set `"approved": true` in `reports/smoke_test_approval.json` after approving the 32-group smoke test.
3. **Gate 4 (Matrix C & Group Roles)**: Supply all 32 numeric weights (each row summing to 1.0 ± 1e-6) and all 32 explicit roles (`bias_aligned`, `bias_conflicting`, `neutral`) in `configs/matrix_c.yaml` (or roles in `specs/reference_group_roles.csv`). The pipeline refuses to infer missing values.

## POTER Integration Notes (Inspected from `baselines/poter/`)

- `baselines/poter/extract_features.py` accepts `--ref_per_group` as `g0:n0,g1:n1,...` and builds `Subset(val_data, selected)` via `make_reference_subset`. `stage6_reference.py` emits the exact 32-group CLI string in `reference_config.json`.
- `baselines/poter/ot_reweight.py` (`compute_ot_potentials`, `compute_sample_weights`) natively supports multi-class (4 classes) class-conditioned Sinkhorn OT without using training group labels.
- `baselines/poter/data/cub_dataset.py` and `confounder_dataset.py` hardcode binary classes/groups (`n_classes=2`, `n_groups=4`, binary `group_str`). `src/poter_adapter.py` provides `RoadVehiclesConfounderDataset` (`n_classes=4`, `n_groups=32`, `group_id = y*8 + place`, fixed `group_str`) wrapped in the repository's real `DRODataset` and `WeightedRandomSampler`, plus an explicit 32-group WGA evaluator that never silently drops empty groups.
- Neither `baselines/poter/data/cub_dataset.py` nor `src/datasets/waterbirds.py` loads `place_filename` from disk; it is stored as the stable Places365-style relative background provenance identifier in the exact 6-column `metadata.csv`.

## Running Tests

```bash
../.venv/Scripts/python.exe -m pytest -v tests/
```
