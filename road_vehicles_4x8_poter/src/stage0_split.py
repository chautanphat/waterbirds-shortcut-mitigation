"""Stage 0 — Deduplication, duplicate-cluster grouping, and leakage-safe source splitting (Gate 1).

Enforces all leakage invariants BEFORE any compositing:
- Exact hash (SHA-256) + near-duplicate hash (64-bit DCT pHash) on ORIGINAL source images.
- Foreground deduplication is at original source-image level (never crop level); all
  annotations from one source image remain in the same split.
- Duplicate clusters remain strictly within a single split.
- Multi-label-aware cluster stratification for foregrounds (60% train / 16% val / 24% test, seed 42).
- Per-category cluster stratification for backgrounds (60% train / 16% val / 24% test, seed 42).
- Reuse-cap feasibility check (FG <= 3 per split, BG <= 5 per split); reports exact
  shortages and fails if infeasible rather than borrowing across splits or relaxing caps.
- Writes:
  * data/work/splits/foreground_splits.parquet
  * data/work/splits/background_splits.parquet
  * reports/source_split_summary.json
  * reports/leakage_check.json
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .utils.config import (
    BACKGROUND_CLASSES,
    EXPECTED_TEST_PER_GROUP,
    EXPECTED_TRAIN_MIN_PER_GROUP,
    EXPECTED_TRAIN_PER_CLASS,
    EXPECTED_VAL_PER_GROUP,
    FOREGROUND_CLASSES,
    NUM_FOREGROUND_CLASSES,
    SPLIT_NAME_TO_ID,
    CheckpointManager,
    record_run_event,
    resolve_path,
    utc_now_iso,
    write_json,
)
from .utils.hashing import cluster_duplicates, compute_phash64, sha256_file
from .utils.matrix_c import MatrixCValidationError, load_and_validate_matrix_c

SPLIT_ORDER = ("train", "val", "test")


def _stratify_clusters_multilabel(
    cluster_class_counts: Mapping[str, np.ndarray],
    proportions: Mapping[str, float],
    seed: int = 42,
) -> Dict[str, str]:
    """Deterministic multi-label-aware greedy stratified assignment of clusters to splits.

    Each cluster contributes a count vector over the K classes (instances per class).
    Clusters are processed in descending order of total weight (with deterministic
    seeded tie-breaking) and assigned to the split that minimizes weighted squared
    shortfall relative to target class quotas.
    """
    if not cluster_class_counts:
        return {}
    rng = np.random.default_rng(seed)
    cids = sorted(cluster_class_counts.keys())
    k = len(next(iter(cluster_class_counts.values())))
    totals = np.zeros(k, dtype=np.float64)
    for cid in cids:
        totals += cluster_class_counts[cid]

    targets = {
        sp: totals * float(proportions[sp])
        for sp in SPLIT_ORDER
    }
    current = {sp: np.zeros(k, dtype=np.float64) for sp in SPLIT_ORDER}
    inv_total = np.where(totals > 0, 1.0 / np.maximum(totals, 1.0), 0.0)

    # Shuffle cluster order deterministically (seed=42) instead of sorting by descending
    # cluster size, so multi-vehicle crowd images distribute evenly 60/16/24 across splits
    # rather than concentrating in train.
    order = rng.permutation(len(cids)).tolist()

    assignment: Dict[str, str] = {}
    for idx in order:
        cid = cids[idx]
        vec = cluster_class_counts[cid]
        best_split = SPLIT_ORDER[0]
        best_cost = float("inf")
        for sp in SPLIT_ORDER:
            # Evaluate normalized squared error across all splits if cid is placed in `sp`
            delta = (current[sp] + vec) - targets[sp]
            before = current[sp] - targets[sp]
            # Marginal increase in normalized L2 error
            cost = float(np.sum((delta * inv_total) ** 2) - np.sum((before * inv_total) ** 2))
            if cost < best_cost - 1e-15:
                best_cost = cost
                best_split = sp
        assignment[cid] = best_split
        current[best_split] += vec
    return assignment


def _compute_image_hashes(unique_images: pd.DataFrame, id_col: str) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for row in unique_images.itertuples(index=False):
        img_id = getattr(row, id_col)
        img_path = Path(row.image_path)
        rows.append(
            {
                id_col: img_id,
                "sha256": sha256_file(img_path),
                "phash": compute_phash64(img_path),
            }
        )
    return pd.DataFrame(rows)


def check_leakage(fg_splits: pd.DataFrame, bg_splits: pd.DataFrame) -> Dict[str, Any]:
    """Verify strict source-ID and duplicate-cluster disjointness across Train/Val/Test."""
    fg_img_overlap: List[str] = []
    fg_cluster_overlap: List[str] = []
    bg_img_overlap: List[str] = []
    bg_cluster_overlap: List[str] = []

    if not fg_splits.empty:
        fg_img_splits = fg_splits.groupby("source_image_id")["split_name"].nunique()
        fg_img_overlap = sorted(fg_img_splits[fg_img_splits > 1].index.tolist())
        fg_cl_splits = fg_splits.groupby("dup_cluster_id")["split_name"].nunique()
        fg_cluster_overlap = sorted(fg_cl_splits[fg_cl_splits > 1].index.tolist())

    if not bg_splits.empty:
        bg_img_splits = bg_splits.groupby("background_source_id")["split_name"].nunique()
        bg_img_overlap = sorted(bg_img_splits[bg_img_splits > 1].index.tolist())
        bg_cl_splits = bg_splits.groupby("dup_cluster_id")["split_name"].nunique()
        bg_cluster_overlap = sorted(bg_cl_splits[bg_cl_splits > 1].index.tolist())

    passed = not (fg_img_overlap or fg_cluster_overlap or bg_img_overlap or bg_cluster_overlap)
    return {
        "passed": passed,
        "foreground_source_image_overlap_count": len(fg_img_overlap),
        "foreground_source_image_overlap_sample": fg_img_overlap[:20],
        "foreground_cluster_overlap_count": len(fg_cluster_overlap),
        "foreground_cluster_overlap_sample": fg_cluster_overlap[:20],
        "background_source_id_overlap_count": len(bg_img_overlap),
        "background_source_id_overlap_sample": bg_img_overlap[:20],
        "background_cluster_overlap_count": len(bg_cluster_overlap),
        "background_cluster_overlap_sample": bg_cluster_overlap[:20],
    }


def check_reuse_feasibility(
    fg_splits: pd.DataFrame,
    bg_splits: pd.DataFrame,
    max_fg_reuse: int = 3,
    max_bg_reuse: int = 5,
    train_bg_column_targets: Optional[Mapping[str, int]] = None,
) -> Dict[str, Any]:
    """Check whether source pools can satisfy all 12,000 targets under strict reuse caps.

    Foreground minimums per class (for cap=3):
    - train: ceil(1800 / 3) = 600
    - val  : ceil(480 / 3)  = 160
    - test : ceil(720 / 3)  = 240

    Background minimums per category (for cap=5):
    - val  : ceil(4 * 60 / 5) = 48
    - test : ceil(4 * 90 / 5) = 72
    - train: ceil(sum_y train_target[y, b] / 5) if Matrix C available, else lower bound ceil(4 * 60 / 5) = 48.
    """
    fg_targets = {
        "train": EXPECTED_TRAIN_PER_CLASS,
        "val": 8 * EXPECTED_VAL_PER_GROUP,
        "test": 8 * EXPECTED_TEST_PER_GROUP,
    }
    fg_report: List[Dict[str, Any]] = []
    shortages: List[str] = []

    for sp in SPLIT_ORDER:
        req_composites = fg_targets[sp]
        min_instances = math.ceil(req_composites / max_fg_reuse)
        sub = fg_splits[fg_splits["split_name"] == sp]
        for c in FOREGROUND_CLASSES:
            avail = int((sub["class_name"] == c).sum())
            feasible = avail >= min_instances
            fg_report.append(
                {
                    "split": sp,
                    "class_name": c,
                    "available_instances": avail,
                    "required_composites": req_composites,
                    "min_instances_at_cap": min_instances,
                    "deficit": max(0, min_instances - avail),
                    "feasible": feasible,
                }
            )
            if not feasible:
                shortages.append(
                    f"FG shortage [{sp}/{c}]: available={avail} < required_min={min_instances} "
                    f"(for {req_composites} composites at reuse cap {max_fg_reuse})"
                )

    bg_report: List[Dict[str, Any]] = []
    for sp in SPLIT_ORDER:
        sub = bg_splits[bg_splits["split_name"] == sp]
        for b_name in BACKGROUND_CLASSES:
            if sp == "val":
                req_composites = 4 * EXPECTED_VAL_PER_GROUP
            elif sp == "test":
                req_composites = 4 * EXPECTED_TEST_PER_GROUP
            else:
                req_composites = (
                    int(train_bg_column_targets[b_name])
                    if train_bg_column_targets and b_name in train_bg_column_targets
                    else 4 * EXPECTED_TRAIN_MIN_PER_GROUP
                )
            min_bgs = math.ceil(req_composites / max_bg_reuse)
            avail = int((sub["background_name"] == b_name).sum())
            feasible = avail >= min_bgs
            bg_report.append(
                {
                    "split": sp,
                    "background_name": b_name,
                    "available_images": avail,
                    "required_composites": req_composites,
                    "min_images_at_cap": min_bgs,
                    "deficit": max(0, min_bgs - avail),
                    "feasible": feasible,
                    "uses_matrix_c_train_targets": bool(train_bg_column_targets) if sp == "train" else True,
                }
            )
            if not feasible:
                shortages.append(
                    f"BG shortage [{sp}/{b_name}]: available={avail} < required_min={min_bgs} "
                    f"(for {req_composites} composites at reuse cap {max_bg_reuse})"
                )

    return {
        "feasible": len(shortages) == 0,
        "max_foreground_instance_reuse_per_split": max_fg_reuse,
        "max_background_image_reuse_per_split": max_bg_reuse,
        "shortages": shortages,
        "foreground": fg_report,
        "background": bg_report,
    }


def run_split_sources(
    cfg: Mapping[str, Any],
    project_root: Path,
    near_dup_max_hamming: int = 6,
    force: bool = False,
) -> Dict[str, Any]:
    """Run Stage 0 deduplication and leakage-safe source splitting (Gate 1)."""
    t0 = time.perf_counter()
    seed = int(cfg["dataset"]["seed"])
    proportions = {k: float(v) for k, v in cfg["splits"]["source_proportions"].items()}
    max_fg_reuse = int(cfg["source_reuse"]["max_foreground_instance_reuse_per_split"])
    max_bg_reuse = int(cfg["source_reuse"]["max_background_image_reuse_per_split"])
    fail_if_infeasible = bool(cfg["source_reuse"].get("fail_if_infeasible", True))

    fg_inv_path = project_root / "data" / "work" / "deduplicated" / "foreground_inventory.parquet"
    bg_inv_path = project_root / "data" / "work" / "deduplicated" / "background_inventory.parquet"
    if not fg_inv_path.is_file() or not bg_inv_path.is_file():
        raise FileNotFoundError(
            "Stage 0 inventory outputs not found. Run `python run_pipeline.py inventory` first."
        )

    fg_out = project_root / "data" / "work" / "splits" / "foreground_splits.parquet"
    bg_out = project_root / "data" / "work" / "splits" / "background_splits.parquet"
    ckpt = CheckpointManager(project_root)
    fingerprint = f"seed:{seed}|ham:{near_dup_max_hamming}|props:{proportions}|fg:{sha256_file(fg_inv_path)}|bg:{sha256_file(bg_inv_path)}"

    if not force and ckpt.is_done("stage0_split", fingerprint=fingerprint) and fg_out.is_file() and bg_out.is_file():
        return pd.io.json.loads((project_root / "reports" / "source_split_summary.json").read_text(encoding="utf-8"))

    fg_df = pd.read_parquet(fg_inv_path)
    bg_df = pd.read_parquet(bg_inv_path)

    # 1. Foreground exact + near-duplicate clustering at ORIGINAL SOURCE-IMAGE level
    fg_unique = fg_df[["source_image_id", "image_path"]].drop_duplicates("source_image_id").sort_values("source_image_id")
    fg_hashes = _compute_image_hashes(fg_unique, "source_image_id")
    fg_img_to_cluster, fg_clusters = cluster_duplicates(
        fg_hashes["source_image_id"].tolist(),
        fg_hashes["sha256"].tolist(),
        fg_hashes["phash"].tolist(),
        max_hamming=near_dup_max_hamming,
        prefix="fgc",
    )
    fg_hashes["dup_cluster_id"] = fg_hashes["source_image_id"].map(fg_img_to_cluster)
    fg_merged = fg_df.merge(fg_hashes, on="source_image_id", how="left")

    # Multi-label-aware cluster stratification for foregrounds
    fg_cluster_vecs: Dict[str, np.ndarray] = {}
    for cid, grp in fg_merged.groupby("dup_cluster_id"):
        vec = np.zeros(NUM_FOREGROUND_CLASSES, dtype=np.float64)
        for y_val, cnt in grp["y"].value_counts().items():
            vec[int(y_val)] = float(cnt)
        fg_cluster_vecs[str(cid)] = vec
    fg_cluster_to_split = _stratify_clusters_multilabel(fg_cluster_vecs, proportions, seed=seed)
    fg_merged["split_name"] = fg_merged["dup_cluster_id"].map(fg_cluster_to_split)
    fg_merged["split"] = fg_merged["split_name"].map(SPLIT_NAME_TO_ID).astype(int)

    # 2. Background exact + near-duplicate clustering and per-category stratification
    bg_unique = bg_df[["background_source_id", "image_path"]].drop_duplicates("background_source_id").sort_values("background_source_id")
    bg_hashes = _compute_image_hashes(bg_unique, "background_source_id")
    bg_img_to_cluster, bg_clusters = cluster_duplicates(
        bg_hashes["background_source_id"].tolist(),
        bg_hashes["sha256"].tolist(),
        bg_hashes["phash"].tolist(),
        max_hamming=near_dup_max_hamming,
        prefix="bgc",
    )
    bg_hashes["dup_cluster_id"] = bg_hashes["background_source_id"].map(bg_img_to_cluster)
    bg_merged = bg_df.merge(bg_hashes, on="background_source_id", how="left")

    # Stratify background clusters jointly over all 8 categories (so cross-folder duplicates never split!)
    bg_cluster_vecs: Dict[str, np.ndarray] = {}
    for cid, grp in bg_merged.groupby("dup_cluster_id"):
        vec = np.zeros(len(BACKGROUND_CLASSES), dtype=np.float64)
        for place_val, cnt in grp["place"].value_counts().items():
            vec[int(place_val)] = float(cnt)
        bg_cluster_vecs[str(cid)] = vec
    bg_cluster_to_split = _stratify_clusters_multilabel(bg_cluster_vecs, proportions, seed=seed + 1000)
    bg_merged["split_name"] = bg_merged["dup_cluster_id"].map(bg_cluster_to_split)
    bg_merged["split"] = bg_merged["split_name"].map(SPLIT_NAME_TO_ID).astype(int)

    # 3. Leakage verification
    leakage = check_leakage(fg_merged, bg_merged)
    write_json(project_root / "reports" / "leakage_check.json", leakage)
    if not leakage["passed"]:
        raise RuntimeError(f"CRITICAL LEAKAGE DETECTED in source splitting: {leakage}")

    # 4. Reuse-cap feasibility check (use Matrix C train column totals if already supplied)
    train_bg_col_targets: Optional[Dict[str, int]] = None
    try:
        matrix_res = load_and_validate_matrix_c(
            resolve_path(project_root, cfg["matrix_c"]["file"]),
            roles_csv_path=project_root / "specs" / "reference_group_roles.csv",
        )
        train_bg_col_targets = matrix_res.many_to_many_report["train_bg_column_totals"]
    except (MatrixCValidationError, FileNotFoundError):
        train_bg_col_targets = None

    feasibility = check_reuse_feasibility(
        fg_merged,
        bg_merged,
        max_fg_reuse=max_fg_reuse,
        max_bg_reuse=max_bg_reuse,
        train_bg_column_targets=train_bg_col_targets,
    )

    # Save parquet outputs regardless so shortages can be diagnosed
    fg_out.parent.mkdir(parents=True, exist_ok=True)
    fg_merged.to_parquet(fg_out, index=False)
    bg_merged.to_parquet(bg_out, index=False)

    summary = {
        "timestamp_utc": utc_now_iso(),
        "seed": seed,
        "near_duplicate_max_hamming": near_dup_max_hamming,
        "source_proportions": proportions,
        "foreground": {
            "total_instances": int(len(fg_merged)),
            "unique_source_images": int(fg_merged["source_image_id"].nunique()),
            "duplicate_clusters": int(len(fg_clusters)),
            "clusters_with_duplicates": int(sum(len(v) > 1 for v in fg_clusters.values())),
            "instances_by_split_and_class": {
                sp: {
                    c: int(((fg_merged["split_name"] == sp) & (fg_merged["class_name"] == c)).sum())
                    for c in FOREGROUND_CLASSES
                }
                for sp in SPLIT_ORDER
            },
        },
        "background": {
            "total_images": int(len(bg_merged)),
            "duplicate_clusters": int(len(bg_clusters)),
            "clusters_with_duplicates": int(sum(len(v) > 1 for v in bg_clusters.values())),
            "images_by_split_and_category": {
                sp: {
                    b: int(((bg_merged["split_name"] == sp) & (bg_merged["background_name"] == b)).sum())
                    for b in BACKGROUND_CLASSES
                }
                for sp in SPLIT_ORDER
            },
        },
        "leakage_check": leakage,
        "reuse_feasibility": feasibility,
        "gate1_passed": bool(leakage["passed"] and feasibility["feasible"]),
    }
    write_json(project_root / "reports" / "source_split_summary.json", summary)

    ckpt.save(
        "stage0_split",
        {
            "status": "completed" if summary["gate1_passed"] else "blocked_infeasible",
            "fingerprint": fingerprint,
            "gate1_passed": summary["gate1_passed"],
        },
    )
    record_run_event(
        project_root,
        stage="split-sources",
        status="completed" if summary["gate1_passed"] else "failed_infeasible",
        seed=seed,
        params={"near_dup_max_hamming": near_dup_max_hamming, "proportions": proportions},
        runtime_sec=time.perf_counter() - t0,
        details={"gate1_passed": summary["gate1_passed"], "shortages": feasibility["shortages"]},
    )

    if fail_if_infeasible and not feasibility["feasible"]:
        raise RuntimeError(
            "Gate 1 reuse-cap feasibility check FAILED (will NOT borrow across splits or relax caps):\n- "
            + "\n- ".join(feasibility["shortages"])
        )
    return summary
