"""Stage 6 — Finalize the exact 12,000-image dataset (Gate 5).

Specification rules (Section 12):
- Finalize exactly:
  * Train: 7,200 (1,800 per class, >= 60 per cell, exact Matrix C constrained integer counts)
  * Validation: 1,920 (exact 60 per group)
  * Test: 2,880 (exact 90 per group)
  * Total: 12,000 unique accepted composites.
- Deterministically select accepted candidates while strictly enforcing:
  * FG instance reuse <= 3 within each split;
  * BG image reuse <= 5 within each split;
  * never repeat exact (foreground_instance_id, background_source_id) pair;
  * zero cross-split source leakage;
  * zero duplicate composite hashes.
- Output directory layout:
  data/final_dataset/
  ├── images/{train,val,test}/{y}_{place}/
  ├── metadata.csv               (EXACT 6 columns: img_id,img_filename,y,split,place,place_filename)
  └── composite_manifest.parquet (separate full provenance manifest)
- Also writes requested vs realized Matrix C report & split contact sheets.
"""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Set, Tuple

import numpy as np
import pandas as pd

from .stage4_vlm_audit import run_qa_audit
from .utils.config import (
    BACKGROUND_CLASSES,
    EXPECTED_SPLIT_TOTALS,
    EXPECTED_TOTAL_ACCEPTED,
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
from .utils.contact_sheets import build_4x8_group_contact_sheet
from .utils.matrix_c import MatrixCResult, load_and_validate_matrix_c


def _select_accepted_for_split(
    split_name: str,
    accepted_df: pd.DataFrame,
    group_targets: Mapping[int, int],
    max_fg_reuse: int,
    max_bg_reuse: int,
) -> pd.DataFrame:
    """Deterministically select exact target counts per group enforcing reuse caps."""
    selected_rows: List[Dict[str, Any]] = []
    fg_counts: Dict[str, int] = {}
    bg_counts: Dict[str, int] = {}
    used_pairs: Set[Tuple[str, str]] = set()
    used_hashes: Set[str] = set()
    shortages: List[str] = []

    # Process largest target groups first for maximum packing feasibility
    group_order = sorted(range(NUM_GROUPS), key=lambda g: (-int(group_targets[g]), g))

    for gid in group_order:
        need = int(group_targets[gid])
        sub = (
            accepted_df[accepted_df["group_id"] == gid]
            .sort_values("candidate_id")
            .to_dict(orient="records")
        )
        # Prefer candidates whose FG & BG currently have lowest usage (greedy balanced selection)
        picked = 0
        remaining = list(sub)
        while picked < need and remaining:
            # Rank remaining eligible candidates by (fg_use + bg_use, max(fg_use, bg_use), candidate_id)
            best_idx = None
            best_key = None
            for idx, r in enumerate(remaining):
                fid = str(r["foreground_instance_id"])
                bid = str(r["background_source_id"])
                sha = str(r.get("output_sha256", ""))
                fu = fg_counts.get(fid, 0)
                bu = bg_counts.get(bid, 0)
                if fu >= max_fg_reuse or bu >= max_bg_reuse:
                    continue
                if (fid, bid) in used_pairs:
                    continue
                if sha and sha in used_hashes:
                    continue
                key = (fu + bu, max(fu, bu), str(r["candidate_id"]))
                if best_key is None or key < best_key:
                    best_key = key
                    best_idx = idx
            if best_idx is None:
                break
            chosen = remaining.pop(best_idx)
            fid = str(chosen["foreground_instance_id"])
            bid = str(chosen["background_source_id"])
            sha = str(chosen.get("output_sha256", ""))
            fg_counts[fid] = fg_counts.get(fid, 0) + 1
            bg_counts[bid] = bg_counts.get(bid, 0) + 1
            used_pairs.add((fid, bid))
            if sha:
                used_hashes.add(sha)
            selected_rows.append(chosen)
            picked += 1

        if picked < need:
            y, place = yp_from_group_id(gid)
            shortages.append(
                f"Split '{split_name}' group {gid} ({FOREGROUND_CLASSES[y]}/{BACKGROUND_CLASSES[place]}): "
                f"selected {picked} < required {need} under caps (fg<={max_fg_reuse}, bg<={max_bg_reuse}). "
                "Top up this exact deficient cell before finalizing."
            )

    if shortages:
        raise RuntimeError(
            "Finalization blocked — cannot reach exact target counts without violating constraints:\n- "
            + "\n- ".join(shortages)
        )

    return pd.DataFrame(selected_rows)


def run_finalize(
    cfg: Mapping[str, Any],
    project_root: Path,
    matrix_res: Optional[MatrixCResult] = None,
    expected_split_totals: Optional[Mapping[str, int]] = None,
    group_targets_override: Optional[Mapping[str, Mapping[int, int]]] = None,
    run_qa_if_missing: bool = True,
) -> Dict[str, Any]:
    """Finalize the dataset into data/final_dataset/ with exact 6-column metadata.csv."""
    t0 = time.perf_counter()
    seed = int(cfg["dataset"]["seed"])
    max_fg_reuse = int(cfg["source_reuse"]["max_foreground_instance_reuse_per_split"])
    max_bg_reuse = int(cfg["source_reuse"]["max_background_image_reuse_per_split"])

    if matrix_res is None:
        matrix_res = load_and_validate_matrix_c(
            resolve_path(project_root, cfg["matrix_c"]["file"]),
            roles_csv_path=project_root / "specs" / "reference_group_roles.csv",
        )

    cand_manifest_p = project_root / "data" / "work" / "candidates" / "candidate_manifest.parquet"
    if not cand_manifest_p.is_file():
        raise FileNotFoundError(
            "Candidate manifest not found. Run `python run_pipeline.py generate` first."
        )
    qa_decisions_p = project_root / "data" / "work" / "vlm_audit" / "qa_decisions.parquet"
    if not qa_decisions_p.is_file():
        if run_qa_if_missing:
            run_qa_audit(cfg, project_root, manifest_path=cand_manifest_p)
        else:
            raise FileNotFoundError(f"QA decisions not found: {qa_decisions_p}")

    cand_df = pd.read_parquet(cand_manifest_p)
    qa_df = pd.read_parquet(qa_decisions_p)
    accepted_ids = set(qa_df.loc[qa_df["decision"] == "accepted", "candidate_id"].astype(str))
    accepted_df = cand_df[cand_df["candidate_id"].astype(str).isin(accepted_ids)].copy()

    if group_targets_override is not None:
        split_targets = {sp: dict(group_targets_override[sp]) for sp in ("train", "val", "test")}
    else:
        split_targets = {
            "train": {
                group_id_from_yp(y, b): int(matrix_res.train_counts[y, b])
                for y in range(NUM_FOREGROUND_CLASSES)
                for b in range(NUM_BACKGROUND_CLASSES)
            },
            "val": {
                group_id_from_yp(y, b): int(matrix_res.val_counts[y, b])
                for y in range(NUM_FOREGROUND_CLASSES)
                for b in range(NUM_BACKGROUND_CLASSES)
            },
            "test": {
                group_id_from_yp(y, b): int(matrix_res.test_counts[y, b])
                for y in range(NUM_FOREGROUND_CLASSES)
                for b in range(NUM_BACKGROUND_CLASSES)
            },
        }

    selected_by_split: List[pd.DataFrame] = []
    for sp in ("train", "val", "test"):
        sp_df = accepted_df[accepted_df["split"] == sp].copy()
        chosen = _select_accepted_for_split(
            split_name=sp,
            accepted_df=sp_df,
            group_targets=split_targets[sp],
            max_fg_reuse=max_fg_reuse,
            max_bg_reuse=max_bg_reuse,
        )
        selected_by_split.append(chosen)

    final_df = pd.concat(selected_by_split, ignore_index=True)

    # Check exact split totals
    totals_expected = dict(expected_split_totals or EXPECTED_SPLIT_TOTALS)
    for sp, exp_n in totals_expected.items():
        actual_n = int((final_df["split"] == sp).sum())
        if actual_n != exp_n:
            raise RuntimeError(f"Final split '{sp}' total mismatch: got {actual_n}, expected {exp_n}.")

    # Export to data/final_dataset/
    export_root = resolve_path(project_root, cfg["export"]["root"])
    images_root = export_root / "images"
    if images_root.exists():
        shutil.rmtree(images_root)
    images_root.mkdir(parents=True, exist_ok=True)

    # Sort deterministically by (split_id, group_id, candidate_id) and assign 1-based unique img_id
    final_df["split_id"] = final_df["split"].map(SPLIT_NAME_TO_ID).astype(int)
    final_df = final_df.sort_values(["split_id", "group_id", "candidate_id"]).reset_index(drop=True)

    metadata_rows: List[Dict[str, Any]] = []
    manifest_rows: List[Dict[str, Any]] = []
    sample_by_split_group: Dict[str, Dict[int, Path]] = {"train": {}, "val": {}, "test": {}}

    for idx, row in enumerate(final_df.to_dict(orient="records"), start=1):
        sp = str(row["split"])
        sp_id = int(row["split_id"])
        y = int(row["y"])
        place = int(row["place"])
        gid = int(row["group_id"])

        rel_img = f"images/{sp}/{y}_{place}/rv_{idx:06d}.jpg"
        dest_img = export_root / rel_img
        dest_img.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(Path(str(row["output_path"])), dest_img)

        if gid not in sample_by_split_group[sp]:
            sample_by_split_group[sp][gid] = dest_img

        place_fn = str(row.get("place_filename") or f"/{BACKGROUND_CLASSES[place]}/{Path(str(row['background_source_id'])).name}")
        metadata_rows.append(
            {
                "img_id": idx,
                "img_filename": rel_img,
                "y": y,
                "split": sp_id,
                "place": place,
                "place_filename": place_fn,
            }
        )
        manifest_rows.append(
            {
                **row,
                "img_id": idx,
                "img_filename": rel_img,
                "final_output_path": str(dest_img.resolve()),
                "place_filename": place_fn,
                "group_role": matrix_res.roles[gid],
            }
        )

    # Exact 6-column metadata.csv (no extra columns!)
    metadata_path = export_root / cfg["export"]["metadata_file"]
    write_csv(metadata_path, metadata_rows, fieldnames=METADATA_COLUMNS)

    # Separate full-provenance manifest
    comp_manifest_path = export_root / "composite_manifest.parquet"
    pd.DataFrame(manifest_rows).to_parquet(comp_manifest_path, index=False)

    # Write requested vs realized Matrix C report
    write_csv(project_root / "reports" / "matrix_c_allocation.csv", matrix_res.cell_report)
    write_json(
        project_root / "reports" / "matrix_c_summary.json",
        {
            "timestamp_utc": utc_now_iso(),
            "row_summary": matrix_res.row_summary,
            "many_to_many_report": matrix_res.many_to_many_report,
        },
    )

    # Split 4x8 sample sheets
    split_sheets: Dict[str, str] = {}
    for sp in ("train", "val", "test"):
        sheet_p = project_root / "reports" / "contact_sheets" / f"final_{sp}_4x8.jpg"
        build_4x8_group_contact_sheet(
            sample_by_split_group[sp],
            sheet_p,
            title=f"Final Dataset ({sp.upper()}) — 4x8 Group Sample Sheet",
        )
        split_sheets[sp] = str(sheet_p)

    summary = {
        "timestamp_utc": utc_now_iso(),
        "export_root": str(export_root),
        "metadata_csv": str(metadata_path),
        "composite_manifest_parquet": str(comp_manifest_path),
        "total_images": len(metadata_rows),
        "split_counts": {sp: int((final_df["split"] == sp).sum()) for sp in ("train", "val", "test")},
        "contact_sheets": split_sheets,
    }
    write_json(project_root / "reports" / "finalize_summary.json", summary)

    CheckpointManager(project_root).save(
        "stage5_finalize",
        {"status": "completed", "total_images": len(metadata_rows), "split_counts": summary["split_counts"]},
    )
    record_run_event(
        project_root,
        stage="finalize",
        status="completed",
        seed=seed,
        runtime_sec=time.perf_counter() - t0,
        details=summary["split_counts"],
    )
    return summary
