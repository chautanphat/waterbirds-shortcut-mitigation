# RoadVehicles frozen-source reconstruction package

This package distinguishes three reproducibility levels:

1. **Frozen-image verification:** check every released JPEG against the 12,000-row recipe. This checks bytes in the existing archive; it does not recreate them.
2. **Split recovery:** rebuild source-connected components from provenance and apply the released component allocation to recover the exact validation selection/reference membership. The historical allocation is locked, rather than re-solving a nonunique integer program.
3. **Source replay:** render composites from saved RGBA mattes and original backgrounds, or regenerate mattes from original foreground photographs, COCO bounding-box annotations and a supplied local BiRefNet model. Compare every resulting JPEG to the original SHA-256. Any mismatch produces a nonzero exit status and a per-image ledger.

## Contents and provenance

- `composite_recipe.csv`: all train/validation/test image IDs, labels, source IDs, crop coordinates, seeds, final placement anchors, recorded transforms and expected JPEG hashes.
- `foreground_inventory.csv`, `background_inventory.csv`: exact required asset paths. Paths are relative and portable.
- `validation_components.csv`: frozen pool choice keyed by the smallest image ID in each connected component; `expected_validation_split.csv`: independent reference membership used for verification.
- `render_core.py`: exact numerical functions exported from the production source; `renderer_provenance.json` records source-file hashes.
- `source_archives.json`: original archive hashes and sizes. The production configuration identifies foregrounds as Open Images V7 exported as COCO detection annotations, and backgrounds as a Places365-derived user archive. COCO polygon masks were not used.
- `verification_report.json`: actual local audit results. Missing source counts are for the roots supplied to the audit, not a claim about all disks or external storage.

The package contains no original or composite photographs, matte images, model weights, or credentials. A metadata inventory is not permission to redistribute the underlying images. Original foreground license fields may be `unknown`. Background paths identify the user archive; a verified mapping back to public Places365 source IDs is not available here.

## Install and verify

Use Python 3.10 or later. `requirements-tested.txt` records the CPU environment used for the checks. `historical_environment.json` preserves the production preflight's package versions and hardware (Python 3.13.16, Tesla T4); this is an environment inventory, not a tested installation lockfile or a pinned matting checkpoint.

```bash
python -m pip install -r requirements-tested.txt
python -m unittest test_reconstruction.py
python reconstruct_roadvehicles.py audit --archive /path/RoadVehicles_4x8_POTER_final.zip --output audit --report audit/report.json
```

The last command produces the recovered validation membership and checks the original archive without extracting its images. The RNG audit compares the recorded rounded scale, LAB, feather and shadow parameters to replayed seed draws; it does not establish pixel agreement.

## Render from archived mattes

Arrange sources as `sources/backgrounds/<category>/<image>.jpg`; mattes as `mattes/<split>/<class>/<instance>.png`, exactly as named by the inventories. Use a new output directory.

```bash
python reconstruct_roadvehicles.py replay --sources sources --mattes mattes --limit 1 --output replay_smoke --report smoke_report.json
python reconstruct_roadvehicles.py replay --sources sources --mattes mattes --output replay_all --report full_report.json
```

`--limit 1` chooses one image per split/group (96 images); `--limit 0` is the full 12,000. The final clamped placement anchor is replayed while consuming the original jitter draws so later RNG values stay aligned. The original pixels are never used to render or adjust the result.

## Render from original foreground photographs

Arrange the foreground archive under `sources/foregrounds/<class>/data/` and its `labels.json` under `sources/foregrounds/<class>/`. Supply a local Hugging Face BiRefNet model directory, including its implementation/configuration and weights. This optional path additionally requires compatible `torch`, `transformers` and the model's own dependencies; it never fetches a model automatically.

```bash
python reconstruct_roadvehicles.py replay --sources sources --model /path/local_birefnet --limit 1 --output rematte_smoke --report rematte_report.json
```

The exact annotation bbox is read by annotation ID, crop coordinates are checked, and the production spatial-prior refinement is applied. Historical records identify `ZhengPeng7/BiRefNet` but do not pin a checkpoint revision or weight hash. CPU inference and a newer checkpoint can change matte pixels; byte-identical reconstruction cannot be promised. Do not substitute output hashes or tune masks to force agreement. Preserve failed comparisons.

## Current boundary

The raw source archives and matte bank were not present among the inspected local assets when this package was prepared. Full historical source reconstruction has therefore **not** been executed. Exact split recovery, archive byte checks and synthetic renderer regression tests are separately reported. To close the remaining check, recover original backgrounds and saved mattes, or both source archives and the original model revision and recreate the recorded inference environment; then run the 96-image smoke test followed by the full replay and retain its hash ledger. Public download/reconstruction from upstream dataset IDs remains unverified. This local package does not establish an anonymous public repository or guaranteed public data access.
