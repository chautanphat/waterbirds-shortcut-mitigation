"""Stage 7 — POTER Reference Set builder (Gate 6).

Protocol rules (Sections 2 & 13, Jo et al. 2026 arXiv:2610.01028):
- Ref is a SELECTED SUBSET OF VALIDATION (split=1), NOT an additional split and NOT extra images
  beyond the 12,000 total.
- Default mode (`standard_spurious`):
  * Requires Validation to have exact 60 images per group (configurable for synthetic unit tests)
    and all 32 explicit group roles supplied & validated.
  * Selects Validation examples ONLY from groups marked `bias_conflicting`.
  * Default selects all 60 validation examples per conflicting group (`ref_per_group[g] = 60`),
    and 0 for `bias_aligned` and `neutral` groups.
  * Supports optional deterministic stratified subsampling via `reference_samples_per_group`
    (never silent; always recorded with seed).
  * Every foreground class (0..3) MUST be represented.
  * Uniform empirical weights over selected samples.
- Optional separate mode (`symmetric_label_noise_balanced`):
  * Matches counts of `bias_aligned` and `bias_conflicting` Validation examples within each class.
  * Never silently overwrites the standard-spurious manifest (writes to distinct filenames if requested
    or records explicit mode in config).
- Generates:
  * data/final_dataset/reference_manifest.csv
  * data/final_dataset/ref_per_group.csv  (ALL 32 group IDs 0..31 including zeros!)
  * data/final_dataset/reference_config.json (including exact `--ref_per_group` CLI string
    matching baselines/poter/extract_features.py and SHA-256 of Validation metadata).
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np
import pandas as pd

from .utils.config import (
    BACKGROUND_CLASSES,
    EXPECTED_VAL_PER_GROUP,
    FOREGROUND_CLASSES,
    METADATA_COLUMNS,
    NUM_BACKGROUND_CLASSES,
    NUM_FOREGROUND_CLASSES,
    NUM_GROUPS,
    SPLIT_NAME_TO_ID,
    CheckpointManager,
    group_id_from_yp,
    record_run_event,
    resolve_path,
    utc_now_iso,
    write_csv,
    write_json,
    yp_from_group_id,
)
from .utils.hashing import sha256_bytes
from .utils.matrix_c import MatrixCResult, load_and_validate_matrix_c

REFERENCE_MANIFEST_COLUMNS = (
    "img_id",
    "img_filename",
    "y",
    "place",
    "group_id",
    "reference_role",
    "ref_weight",
)


def format_poter_ref_per_group_arg(ref_per_group: Mapping[int, int]) -> str:
    """Format 32-group dict into exact `--ref_per_group` string for baselines/poter/extract_features.py."""
    return ",".join(f"{g}:{int(ref_per_group.get(g, 0))}" for g in range(NUM_GROUPS))


def build_reference_artifacts(
    cfg: Mapping[str, Any],
    project_root: Path,
    matrix_res: Optional[MatrixCResult] = None,
    mode: Optional[str] = None,
    reference_samples_per_group: Optional[int] = None,
    seed: Optional[int] = None,
    expected_val_per_group: int = EXPECTED_VAL_PER_GROUP,
    output_prefix: Optional[str] = None,
) -> Dict[str, Any]:
    """Build and verify POTER Reference Set artifacts strictly from Validation (split=1)."""
    t0 = time.perf_counter()
    sel_seed = int(cfg["dataset"]["seed"] if seed is None else seed)
    ref_mode = str(mode or cfg["reference"].get("default_mode", "standard_spurious"))
    if ref_mode not in ("standard_spurious", "symmetric_label_noise_balanced"):
        raise ValueError(
            f"Unsupported reference mode '{ref_mode}'. "
            "Allowed: 'standard_spurious', 'symmetric_label_noise_balanced'."
        )

    if matrix_res is None:
        matrix_res = load_and_validate_matrix_c(
            resolve_path(project_root, cfg["matrix_c"]["file"]),
            roles_csv_path=project_root / "specs" / "reference_group_roles.csv",
        )

    export_root = resolve_path(project_root, cfg["export"]["root"])
    metadata_path = export_root / cfg["export"]["metadata_file"]
    if not metadata_path.is_file():
        raise FileNotFoundError(
            f"Final dataset metadata.csv not found at {metadata_path}. Run `finalize` first."
        )

    meta_df = pd.read_csv(metadata_path)
    if tuple(meta_df.columns) != METADATA_COLUMNS:
        raise ValueError(
            f"metadata.csv schema mismatch: got {tuple(meta_df.columns)}, expected {METADATA_COLUMNS}"
        )
    if meta_df["img_id"].duplicated().any():
        raise ValueError("metadata.csv contains duplicate img_id values.")

    # Verify Validation has exact expected_val_per_group in EVERY one of the 32 groups
    val_df = meta_df[meta_df["split"] == SPLIT_NAME_TO_ID["val"]].copy().reset_index(drop=True)
    val_df["group_id"] = val_df["y"].astype(int) * NUM_BACKGROUND_CLASSES + val_df["place"].astype(int)

    bad_val_groups = []
    for g in range(NUM_GROUPS):
        cnt = int((val_df["group_id"] == g).sum())
        if cnt != expected_val_per_group:
            bad_val_groups.append((g, cnt))
    if bad_val_groups:
        raise RuntimeError(
            f"Refusing to build Reference Set: Validation must have exact {expected_val_per_group} "
            f"samples in every group; mismatches: {bad_val_groups[:10]}"
        )

    # Stable SHA-256 of validation metadata rows
    val_hash = sha256_bytes(val_df[list(METADATA_COLUMNS)].to_csv(index=False).encode("utf-8"))

    rng = np.random.default_rng(sel_seed)
    selected_indices: List[int] = []
    ref_per_group: Dict[int, int] = {g: 0 for g in range(NUM_GROUPS)}

    if ref_mode == "standard_spurious":
        target_k = expected_val_per_group if reference_samples_per_group is None else int(reference_samples_per_group)
        if not (1 <= target_k <= expected_val_per_group):
            raise ValueError(
                f"reference_samples_per_group={target_k} out of range [1, {expected_val_per_group}]."
            )

        for g in range(NUM_GROUPS):
            role = matrix_res.roles[g]
            if role != "bias_conflicting":
                ref_per_group[g] = 0
                continue
            g_idxs = val_df.index[val_df["group_id"] == g].to_numpy()
            if target_k == expected_val_per_group:
                chosen = g_idxs.tolist()
            else:
                chosen = sorted(rng.choice(g_idxs, size=target_k, replace=False).tolist())
            selected_indices.extend(chosen)
            ref_per_group[g] = len(chosen)

    else:
        # symmetric_label_noise_balanced: match aligned & conflicting counts within each class
        for y in range(NUM_FOREGROUND_CLASSES):
            aligned_groups = [
                group_id_from_yp(y, b)
                for b in range(NUM_BACKGROUND_CLASSES)
                if matrix_res.roles[group_id_from_yp(y, b)] == "bias_aligned"
            ]
            conflict_groups = [
                group_id_from_yp(y, b)
                for b in range(NUM_BACKGROUND_CLASSES)
                if matrix_res.roles[group_id_from_yp(y, b)] == "bias_conflicting"
            ]
            if not aligned_groups or not conflict_groups:
                raise RuntimeError(
                    f"symmetric_label_noise_balanced requires >=1 aligned and >=1 conflicting group "
                    f"for class '{FOREGROUND_CLASSES[y]}'."
                )
            aligned_pool = val_df.index[val_df["group_id"].isin(aligned_groups)].to_numpy()
            conflict_pool = val_df.index[val_df["group_id"].isin(conflict_groups)].to_numpy()
            matched_n = min(len(aligned_pool), len(conflict_pool))
            if reference_samples_per_group is not None:
                matched_n = min(matched_n, int(reference_samples_per_group) * min(len(aligned_groups), len(conflict_groups)))
            if matched_n < 1:
                raise RuntimeError(f"Zero matched reference samples for class '{FOREGROUND_CLASSES[y]}'.")

            # Distribute matched_n as evenly as possible across groups within each role
            for pool_groups in (aligned_groups, conflict_groups):
                base = matched_n // len(pool_groups)
                rem = matched_n % len(pool_groups)
                for idx_g, g in enumerate(sorted(pool_groups)):
                    take = base + (1 if idx_g < rem else 0)
                    g_idxs = val_df.index[val_df["group_id"] == g].to_numpy()
                    chosen = sorted(rng.choice(g_idxs, size=take, replace=False).tolist())
                    selected_indices.extend(chosen)
                    ref_per_group[g] = len(chosen)

    # Anti-leakage & integrity checks (Section 13)
    if not selected_indices:
        raise RuntimeError("Reference selection produced zero samples.")
    if len(selected_indices) != len(set(selected_indices)):
        raise RuntimeError("Duplicate validation rows selected in Reference Set.")

    ref_df = val_df.loc[sorted(selected_indices)].copy().reset_index(drop=True)
    if not (ref_df["split"] == SPLIT_NAME_TO_ID["val"]).all():
        raise RuntimeError("LEAKAGE: Non-validation row detected in Reference Set!")
    if (ref_df["split"] == SPLIT_NAME_TO_ID["test"]).any():
        raise RuntimeError("LEAKAGE: Test row detected in Reference Set!")
    if set(ref_df["y"].astype(int).unique().tolist()) != set(range(NUM_FOREGROUND_CLASSES)):
        raise RuntimeError(
            f"Reference Set missing one or more foreground classes: got {sorted(ref_df['y'].unique().tolist())}"
        )
    if ref_mode == "standard_spurious":
        for gid in ref_df["group_id"].unique().tolist():
            if matrix_res.roles[int(gid)] != "bias_conflicting":
                raise RuntimeError(f"Non-conflicting group {gid} entered standard_spurious Ref!")

    # Verify 1-to-1 mapping back to metadata.csv
    meta_id_set = set(meta_df["img_id"].astype(int).tolist())
    if not set(ref_df["img_id"].astype(int).tolist()).issubset(meta_id_set):
        raise RuntimeError("Reference img_ids not present in metadata.csv!")

    # Uniform empirical sample weights
    uniform_weight = 1.0 / float(len(ref_df))
    manifest_rows: List[Dict[str, Any]] = []
    for row in ref_df.itertuples(index=False):
        gid = int(row.group_id)
        manifest_rows.append(
            {
                "img_id": int(row.img_id),
                "img_filename": str(row.img_filename),
                "y": int(row.y),
                "place": int(row.place),
                "group_id": gid,
                "reference_role": matrix_res.roles[gid],
                "ref_weight": round(uniform_weight, 10),
            }
        )

    per_group_rows: List[Dict[str, Any]] = []
    for g in range(NUM_GROUPS):
        y, place = yp_from_group_id(g)
        cnt = int(ref_per_group[g])
        per_group_rows.append(
            {
                "group_id": g,
                "y": y,
                "foreground_class": FOREGROUND_CLASSES[y],
                "place": place,
                "background_class": BACKGROUND_CLASSES[place],
                "role": matrix_res.roles[g],
                "val_count": expected_val_per_group,
                "ref_count": cnt,
                "ref_mixture_weight": round(cnt / float(len(ref_df)), 8),
            }
        )

    # Prevent symmetric_label_noise_balanced from silently overwriting standard_spurious files
    if output_prefix is None:
        prefix = "" if ref_mode == "standard_spurious" else f"{ref_mode}_"
    else:
        prefix = output_prefix

    manifest_out = export_root / f"{prefix}reference_manifest.csv"
    per_group_out = export_root / f"{prefix}ref_per_group.csv"
    config_out = export_root / f"{prefix}reference_config.json"

    write_csv(manifest_out, manifest_rows, fieldnames=REFERENCE_MANIFEST_COLUMNS)
    write_csv(per_group_out, per_group_rows)

    selected_groups = [g for g in range(NUM_GROUPS) if ref_per_group[g] > 0]
    class_counts = {
        FOREGROUND_CLASSES[y]: int((ref_df["y"] == y).sum())
        for y in range(NUM_FOREGROUND_CLASSES)
    }
    config_payload = {
        "timestamp_utc": utc_now_iso(),
        "protocol_mode": ref_mode,
        "source_split": "val",
        "source_split_id": SPLIT_NAME_TO_ID["val"],
        "is_additional_split": False,
        "counts_toward_total_12000": False,
        "dataset_total_images_unchanged": int(len(meta_df)),
        "selected_group_ids": selected_groups,
        "ref_per_group": {str(g): int(ref_per_group[g]) for g in range(NUM_GROUPS)},
        "poter_ref_per_group_cli_arg": format_poter_ref_per_group_arg(ref_per_group),
        "total_reference_count": int(len(ref_df)),
        "class_counts": class_counts,
        "sample_weighting_rule": "uniform_empirical",
        "uniform_sample_weight": uniform_weight,
        "reference_samples_per_group_override": reference_samples_per_group,
        "selection_seed": sel_seed,
        "validation_metadata_sha256": val_hash,
        "artifacts": {
            "reference_manifest_csv": str(manifest_out),
            "ref_per_group_csv": str(per_group_out),
            "reference_config_json": str(config_out),
        },
        "checks": {
            "only_split_1_validation": True,
            "zero_test_rows": True,
            "all_four_classes_represented": True,
            "all_32_group_ids_present_in_ref_per_group": len(per_group_rows) == NUM_GROUPS,
            "no_duplicate_rows": True,
            "one_to_one_metadata_match": True,
        },
    }
    write_json(config_out, config_payload)
    write_json(project_root / "reports" / f"{prefix}reference_report.json", config_payload)

    CheckpointManager(project_root).save(
        f"stage6_reference_{ref_mode}",
        {
            "status": "completed",
            "protocol_mode": ref_mode,
            "total_reference_count": len(ref_df),
            "selected_group_ids": selected_groups,
        },
    )
    record_run_event(
        project_root,
        stage="build-reference",
        status="completed",
        seed=sel_seed,
        params={"mode": ref_mode, "reference_samples_per_group": reference_samples_per_group},
        runtime_sec=time.perf_counter() - t0,
        details={"total_reference_count": len(ref_df), "selected_groups": len(selected_groups)},
    )
    return config_payload
