"""Independent verification script for Gate 5 (Final Dataset) and Gate 6 (POTER Ref)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

import numpy as np
import pandas as pd
from PIL import Image

from .utils.config import (
    EXPECTED_OUTPUT_HEIGHT,
    EXPECTED_OUTPUT_WIDTH,
    EXPECTED_SPLIT_TOTALS,
    EXPECTED_TEST_PER_GROUP,
    EXPECTED_TOTAL_ACCEPTED,
    EXPECTED_TRAIN_MIN_PER_GROUP,
    EXPECTED_TRAIN_PER_CLASS,
    EXPECTED_VAL_PER_GROUP,
    METADATA_COLUMNS,
    NUM_BACKGROUND_CLASSES,
    NUM_FOREGROUND_CLASSES,
    NUM_GROUPS,
    SPLIT_ID_TO_NAME,
    SPLIT_NAME_TO_ID,
    group_id_from_yp,
    record_run_event,
    resolve_path,
    utc_now_iso,
    write_json,
)
from .utils.hashing import sha256_file
from .utils.matrix_c import MatrixCResult, load_and_validate_matrix_c


def verify_final_dataset(
    cfg: Mapping[str, Any],
    project_root: Path,
    matrix_res: Optional[MatrixCResult] = None,
    expected_total: int = EXPECTED_TOTAL_ACCEPTED,
    expected_split_totals: Optional[Mapping[str, int]] = None,
    expected_val_per_group: int = EXPECTED_VAL_PER_GROUP,
    expected_test_per_group: int = EXPECTED_TEST_PER_GROUP,
    expected_train_per_class: int = EXPECTED_TRAIN_PER_CLASS,
    expected_train_min_per_group: int = EXPECTED_TRAIN_MIN_PER_GROUP,
    check_every_image_pixels: bool = True,
) -> Dict[str, Any]:
    """Verify every Gate 5 and Gate 6 requirement independently."""
    t0 = time.perf_counter()
    seed = int(cfg["dataset"]["seed"])
    export_root = resolve_path(project_root, cfg["export"]["root"])
    max_fg_reuse = int(cfg["source_reuse"]["max_foreground_instance_reuse_per_split"])
    max_bg_reuse = int(cfg["source_reuse"]["max_background_image_reuse_per_split"])

    errors: List[str] = []
    checks: Dict[str, Any] = {}

    if matrix_res is None:
        matrix_res = load_and_validate_matrix_c(
            resolve_path(project_root, cfg["matrix_c"]["file"]),
            roles_csv_path=project_root / "specs" / "reference_group_roles.csv",
        )

    metadata_path = export_root / cfg["export"]["metadata_file"]
    manifest_path = export_root / "composite_manifest.parquet"
    ref_manifest_path = export_root / "reference_manifest.csv"
    ref_per_group_path = export_root / "ref_per_group.csv"
    ref_config_path = export_root / "reference_config.json"

    for name, p in (
        ("metadata.csv", metadata_path),
        ("composite_manifest.parquet", manifest_path),
        ("reference_manifest.csv", ref_manifest_path),
        ("ref_per_group.csv", ref_per_group_path),
        ("reference_config.json", ref_config_path),
    ):
        if not p.is_file():
            errors.append(f"Missing required final artifact: {name} ({p})")
    if errors:
        report = {"timestamp_utc": utc_now_iso(), "passed": False, "errors": errors, "checks": checks}
        write_json(project_root / "reports" / "verification_report.json", report)
        raise RuntimeError("Dataset verification failed:\n- " + "\n- ".join(errors))

    meta_df = pd.read_csv(metadata_path)
    man_df = pd.read_parquet(manifest_path)

    # 1. Exact 6-column metadata schema
    if tuple(meta_df.columns) != METADATA_COLUMNS:
        errors.append(f"metadata.csv columns {tuple(meta_df.columns)} != {METADATA_COLUMNS}")
    if len(meta_df) != expected_total:
        errors.append(f"Total rows in metadata.csv is {len(meta_df)}, expected {expected_total}")
    if meta_df["img_id"].nunique() != len(meta_df):
        errors.append("Duplicate img_id values in metadata.csv")
    if meta_df["img_filename"].nunique() != len(meta_df):
        errors.append("Duplicate img_filename values in metadata.csv")
    if not set(meta_df["split"].unique().tolist()).issubset({0, 1, 2}):
        errors.append(f"Invalid split values in metadata.csv: {sorted(meta_df['split'].unique().tolist())}")

    meta_df["group_id"] = meta_df["y"].astype(int) * NUM_BACKGROUND_CLASSES + meta_df["place"].astype(int)

    # 2. Split and group counts
    exp_splits = dict(expected_split_totals or EXPECTED_SPLIT_TOTALS)
    realized_splits: Dict[str, int] = {}
    for sp_id, sp_name in SPLIT_ID_TO_NAME.items():
        sub = meta_df[meta_df["split"] == sp_id]
        realized_splits[sp_name] = int(len(sub))
        if len(sub) != exp_splits[sp_name]:
            errors.append(f"Split '{sp_name}' count {len(sub)} != expected {exp_splits[sp_name]}")
        g_counts = sub["group_id"].value_counts().to_dict()
        for g in range(NUM_GROUPS):
            c = int(g_counts.get(g, 0))
            if sp_name == "val" and c != expected_val_per_group:
                errors.append(f"Val group {g} count {c} != {expected_val_per_group}")
            elif sp_name == "test" and c != expected_test_per_group:
                errors.append(f"Test group {g} count {c} != {expected_test_per_group}")
            elif sp_name == "train":
                y_g, b_g = g // NUM_BACKGROUND_CLASSES, g % NUM_BACKGROUND_CLASSES
                if c < expected_train_min_per_group:
                    errors.append(f"Train group {g} count {c} < minimum {expected_train_min_per_group}")
                if expected_total == EXPECTED_TOTAL_ACCEPTED and c != int(matrix_res.train_counts[y_g, b_g]):
                    errors.append(
                        f"Train group {g} count {c} != Matrix C target {int(matrix_res.train_counts[y_g, b_g])}"
                    )
        if sp_name == "train":
            for y in range(NUM_FOREGROUND_CLASSES):
                yc = int((sub["y"] == y).sum())
                if yc != expected_train_per_class:
                    errors.append(f"Train class y={y} count {yc} != {expected_train_per_class}")

    checks["split_counts"] = realized_splits

    # 3. Image file existence, exact 256x256 RGB JPEG, and exact uniqueness
    bad_images: List[str] = []
    file_hashes = set()
    dup_hashes = 0
    if check_every_image_pixels:
        for fn in meta_df["img_filename"].astype(str).tolist():
            p = export_root / fn
            if not p.is_file():
                bad_images.append(f"missing:{fn}")
                continue
            try:
                with Image.open(p) as im:
                    im.load()
                    if im.size != (EXPECTED_OUTPUT_WIDTH, EXPECTED_OUTPUT_HEIGHT) or im.mode != "RGB" or (im.format or "").upper() != "JPEG":
                        bad_images.append(f"bad_props:{fn}:{im.size}:{im.mode}:{im.format}")
                h = sha256_file(p)
                if h in file_hashes:
                    dup_hashes += 1
                file_hashes.add(h)
            except Exception as exc:
                bad_images.append(f"corrupt:{fn}:{type(exc).__name__}")
    if bad_images:
        errors.append(f"{len(bad_images)} invalid/missing image files (sample: {bad_images[:10]})")
    if dup_hashes > 0:
        errors.append(f"Detected {dup_hashes} duplicate image file SHA-256 hashes in final dataset")
    checks["image_integrity"] = {
        "checked": len(meta_df) if check_every_image_pixels else 0,
        "bad_images": len(bad_images),
        "duplicate_file_hashes": dup_hashes,
    }

    # 4. Provenance leakage, exact-pair uniqueness, and reuse caps
    if len(man_df) != len(meta_df):
        errors.append(f"composite_manifest.parquet rows ({len(man_df)}) != metadata.csv rows ({len(meta_df)})")

    fg_src_splits = man_df.groupby("foreground_source_image_id")["split"].nunique()
    fg_cross = int((fg_src_splits > 1).sum())
    bg_src_splits = man_df.groupby("background_source_id")["split"].nunique()
    bg_cross = int((bg_src_splits > 1).sum())
    if fg_cross > 0:
        errors.append(f"LEAKAGE: {fg_cross} foreground source_image_id(s) shared across splits!")
    if bg_cross > 0:
        errors.append(f"LEAKAGE: {bg_cross} background_source_id(s) shared across splits!")

    pair_dups = int(man_df.duplicated(subset=["foreground_instance_id", "background_source_id"]).sum())
    if pair_dups > 0:
        errors.append(f"Detected {pair_dups} repeated exact (foreground_instance_id, background_source_id) pairs!")

    fg_max_use = int(man_df.groupby(["split", "foreground_instance_id"]).size().max())
    bg_max_use = int(man_df.groupby(["split", "background_source_id"]).size().max())
    if fg_max_use > max_fg_reuse:
        errors.append(f"Foreground instance reuse cap violated: max={fg_max_use} > cap={max_fg_reuse}")
    if bg_max_use > max_bg_reuse:
        errors.append(f"Background image reuse cap violated: max={bg_max_use} > cap={max_bg_reuse}")

    checks["provenance_and_caps"] = {
        "fg_cross_split_overlap": fg_cross,
        "bg_cross_split_overlap": bg_cross,
        "repeated_exact_pairs": pair_dups,
        "max_fg_reuse_in_split": fg_max_use,
        "max_bg_reuse_in_split": bg_max_use,
    }

    # 5. Gate 6 — POTER Reference Set verification
    ref_df = pd.read_csv(ref_manifest_path)
    rpg_df = pd.read_csv(ref_per_group_path)
    ref_cfg = json.loads(ref_config_path.read_text(encoding="utf-8"))

    if len(rpg_df) != NUM_GROUPS or set(rpg_df["group_id"].astype(int).tolist()) != set(range(NUM_GROUPS)):
        errors.append("ref_per_group.csv does not contain all 32 group IDs 0..31")
    if ref_df["img_id"].duplicated().any():
        errors.append("reference_manifest.csv contains duplicate img_id rows")

    meta_by_id = meta_df.set_index("img_id")
    missing_ref_ids = set(ref_df["img_id"].astype(int)) - set(meta_by_id.index.astype(int))
    if missing_ref_ids:
        errors.append(f"Reference manifest contains {len(missing_ref_ids)} img_ids missing from metadata.csv")
    else:
        matched = meta_by_id.loc[ref_df["img_id"].astype(int)]
        if not (matched["split"] == SPLIT_NAME_TO_ID["val"]).all():
            errors.append("LEAKAGE: Reference manifest includes non-Validation rows!")
        if (matched["split"] == SPLIT_NAME_TO_ID["test"]).any():
            errors.append("LEAKAGE: Reference manifest includes Test rows!")
        if set(matched["y"].astype(int).unique().tolist()) != set(range(NUM_FOREGROUND_CLASSES)):
            errors.append("Reference set does not cover all 4 foreground classes!")
        if ref_cfg.get("protocol_mode") == "standard_spurious":
            for gid in ref_df["group_id"].astype(int).unique().tolist():
                if matrix_res.roles[gid] != "bias_conflicting":
                    errors.append(f"Non-conflicting group {gid} present in standard_spurious Ref!")

    checks["reference"] = {
        "protocol_mode": ref_cfg.get("protocol_mode"),
        "ref_total": int(len(ref_df)),
        "ref_groups_nonzero": int((rpg_df["ref_count"] > 0).sum()),
        "dataset_total_unchanged": int(len(meta_df)),
    }

    passed = len(errors) == 0
    report = {
        "timestamp_utc": utc_now_iso(),
        "passed": passed,
        "gate5_passed": passed,
        "gate6_passed": passed,
        "errors": errors,
        "checks": checks,
    }
    write_json(project_root / "reports" / "verification_report.json", report)
    record_run_event(
        project_root,
        stage="verify",
        status="completed" if passed else "failed",
        seed=seed,
        runtime_sec=time.perf_counter() - t0,
        details={"passed": passed, "error_count": len(errors)},
    )
    if not passed:
        raise RuntimeError("Dataset verification FAILED:\n- " + "\n- ".join(errors))
    return report
