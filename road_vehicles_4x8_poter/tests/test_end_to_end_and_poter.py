"""End-to-end synthetic 32-group pipeline + Reference Set + REAL POTER integration (Gate 7) tests."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from src.poter_adapter import evaluate_32_groups, run_poter_smoke_test
from src.stage3_composite import generate_candidates_for_split, run_generate_candidates, run_smoke_test
from src.stage4_vlm_audit import (
    GeminiVLMAuditor,
    PluggableVLMAuditor,
    VLM_AUDIT_DIMENSIONS,
    parse_vlm_json_response,
    run_qa_audit,
)
from src.stage5_finalize import run_finalize
from src.stage6_reference import build_reference_artifacts
from src.utils.config import (
    BACKGROUND_CLASSES,
    FOREGROUND_CLASSES,
    METADATA_COLUMNS,
    NUM_BACKGROUND_CLASSES,
    NUM_FOREGROUND_CLASSES,
    NUM_GROUPS,
    SPLIT_NAME_TO_ID,
    group_id_from_yp,
    load_pipeline_config,
    write_json,
)
from src.utils.matrix_c import validate_and_allocate_matrix_c
from src.verify_dataset import verify_final_dataset

from tests.test_matrix_c import _valid_matrix_cfg


def _create_synthetic_clean_banks(proj: Path, fg_per_class_split: int = 8, bg_per_cat_split: int = 8):
    """Create synthetic clean BG bank + BiRefNet RGBA FG bank across train/val/test with zero leakage."""
    fg_rows = []
    bg_rows = []
    split_fg_rows = []
    split_bg_rows = []

    for sp_name, sp_id in SPLIT_NAME_TO_ID.items():
        # Backgrounds
        for place, bg_name in enumerate(BACKGROUND_CLASSES):
            for k in range(bg_per_cat_split):
                bid = f"{bg_name}/{sp_name}_{bg_name}_{k:03d}.jpg"
                p = proj / "data" / "work" / "clean_bg" / "normalized" / sp_name / bg_name / f"{sp_name}_{bg_name}_{k:03d}.png"
                p.parent.mkdir(parents=True, exist_ok=True)
                rng = np.random.default_rng(100000 * (sp_id + 1) + 1000 * (place + 1) + k)
                arr = rng.integers(30, 220, size=(256, 256, 3), dtype=np.uint8)
                Image.fromarray(arr, mode="RGB").save(p, format="PNG")
                rec = {
                    "background_source_id": bid,
                    "split_name": sp_name,
                    "split": sp_id,
                    "place": place,
                    "background_name": bg_name,
                    "place_filename": f"/{bid}",
                    "clean_image_path": str(p.resolve()),
                    "ground_anchor_x": 128 + int((k % 5) * 6 - 12),
                    "ground_anchor_y": 212 + int((k % 3) * 4),
                    "horizon_y": 100,
                    "placement_confidence": 0.9,
                    "human_review_status": "approved",
                    "support_polygon_json": "[[40,150],[216,150],[235,240],[20,240]]",
                }
                bg_rows.append(rec)
                split_bg_rows.append({"background_source_id": bid, "split_name": sp_name, "split": sp_id})

        # Foregrounds (RGBA mattes)
        for y, fg_name in enumerate(FOREGROUND_CLASSES):
            for k in range(fg_per_class_split):
                src_id = f"{sp_name}_{fg_name}_src_{k:03d}"
                fid = f"{src_id}__1"
                p = proj / "data" / "work" / "matte_fg" / sp_name / fg_name / f"{fid}.png"
                p.parent.mkdir(parents=True, exist_ok=True)
                rng = np.random.default_rng(500000 * (sp_id + 1) + 1000 * (y + 1) + k)
                rgba = np.zeros((120, 160, 4), dtype=np.uint8)
                rgba[20:105, 18:142, :3] = rng.integers(40, 240, size=(85, 124, 3), dtype=np.uint8)
                rgba[20:105, 18:142, 3] = 245
                Image.fromarray(rgba, mode="RGBA").save(p, format="PNG")
                fg_rows.append(
                    {
                        "foreground_instance_id": fid,
                        "source_image_id": src_id,
                        "split_name": sp_name,
                        "split": sp_id,
                        "y": y,
                        "class_name": fg_name,
                        "matte_path": str(p.resolve()),
                        "decision": "accepted",
                    }
                )
                split_fg_rows.append({"foreground_instance_id": fid, "source_image_id": src_id, "split_name": sp_name, "split": sp_id})

    (proj / "data" / "work" / "clean_bg").mkdir(parents=True, exist_ok=True)
    (proj / "data" / "work" / "matte_fg").mkdir(parents=True, exist_ok=True)
    (proj / "data" / "work" / "splits").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(bg_rows).to_parquet(proj / "data" / "work" / "clean_bg" / "placement_records.parquet", index=False)
    pd.DataFrame(fg_rows).to_parquet(proj / "data" / "work" / "matte_fg" / "foreground_matte_manifest.parquet", index=False)
    pd.DataFrame(split_fg_rows).to_parquet(proj / "data" / "work" / "splits" / "foreground_splits.parquet", index=False)
    pd.DataFrame(split_bg_rows).to_parquet(proj / "data" / "work" / "splits" / "background_splits.parquet", index=False)
    write_json(proj / "reports" / "leakage_check.json", {"passed": True})
    return pd.DataFrame(fg_rows), pd.DataFrame(bg_rows)


def test_gemini_vlm_refuses_without_explicit_approval():
    with pytest.raises(PermissionError, match="explicit user approval"):
        GeminiVLMAuditor(api_key="dummy", external_transmission_approved=False)


def test_vlm_json_parsing_and_fallback_flag():
    fenced = '```json\n{"foreground_class_match": 5, "overall_realism": 4, "flag_for_human_review": false}\n```'
    parsed = parse_vlm_json_response(fenced)
    assert parsed["foreground_class_match"] == 5
    assert parsed["flag_for_human_review"] is False

    malformed = "Sorry, I cannot output JSON right now."
    bad = parse_vlm_json_response(malformed)
    assert bad["flag_for_human_review"] is True
    assert "parse_error" in bad


def test_qa_audit_with_vlm_stub_flags_borderline_and_resumes_by_model_version(tmp_path: Path):
    repo_root = Path(__file__).resolve().parents[1]
    proj = tmp_path / "rv_vlm"
    (proj / "configs").mkdir(parents=True)
    (proj / "configs" / "pipeline.yaml").write_text(
        (repo_root / "configs" / "pipeline.yaml").read_text(encoding="utf-8"), encoding="utf-8"
    )
    cfg, root = load_pipeline_config(proj / "configs" / "pipeline.yaml")
    fg_df, bg_df = _create_synthetic_clean_banks(root, fg_per_class_split=2, bg_per_cat_split=2)
    cand_df = generate_candidates_for_split(
        split_name="train",
        group_targets={0: 2},
        fg_pool_split=fg_df[fg_df["split_name"] == "train"].reset_index(drop=True),
        bg_pool_split=bg_df[bg_df["split_name"] == "train"].reset_index(drop=True),
        output_dir=root / "data" / "work" / "candidates",
        cfg=cfg,
        oversample_multiplier=1.0,
    )
    man_p = root / "data" / "work" / "candidates" / "candidate_manifest.parquet"
    cand_df.to_parquet(man_p, index=False)

    # First run deterministic_only
    qa_det = run_qa_audit(cfg, root, manifest_path=man_p, vlm_auditor=None)
    assert qa_det["accepted"] == 2

    # Then run with Qwen2.5-VL stub — must re-audit (not skipped by deterministic_only!) and flag low score
    class _StubQwen(PluggableVLMAuditor):
        model_version = "qwen25vl:Qwen/Qwen2.5-VL-7B-Instruct:4bit"
        calls = 0

        def score_image(self, image_path: Path, expected_fg: str, expected_bg: str):
            self.calls += 1
            score = 2 if self.calls == 1 else 5
            return {**{k: score for k in VLM_AUDIT_DIMENSIONS}, "flag_for_human_review": False}

    stub = _StubQwen()
    qa_vlm = run_qa_audit(cfg, root, manifest_path=man_p, vlm_auditor=stub, vlm_min_score=3.0)
    assert stub.calls == 2
    assert qa_vlm["needs_human_review"] == 1
    assert qa_vlm["accepted"] == 1
    # Re-running with SAME model version resumes from append-only audit_log.jsonl with 0 extra VLM calls!
    qa_vlm2 = run_qa_audit(cfg, root, manifest_path=man_p, vlm_auditor=stub, vlm_min_score=3.0)
    assert stub.calls == 2
    assert qa_vlm2["needs_human_review"] == 1


def test_32_group_evaluator_explicit_empty_group_handling():
    # Missing group 31 -> WGA must be None and empty_groups == [31]
    groups = np.arange(31, dtype=np.int64)
    labels = groups // 8
    preds = labels.copy()
    res = evaluate_32_groups(preds, labels, groups)
    assert res["wga_valid_all_32_groups"] is False
    assert res["worst_group_accuracy"] is None
    assert res["empty_groups"] == [31]

    # All 32 groups present -> exact min group accuracy
    groups_all = np.arange(32, dtype=np.int64)
    labels_all = groups_all // 8
    preds_all = labels_all.copy()
    preds_all[17] = (preds_all[17] + 1) % 4  # group 17 gets 0.0 accuracy
    res_all = evaluate_32_groups(preds_all, labels_all, groups_all)
    assert res_all["wga_valid_all_32_groups"] is True
    assert res_all["empty_groups"] == []
    assert res_all["worst_group_accuracy"] == 0.0


def test_full_synthetic_32group_pipeline_ref_verify_and_real_poter_integration(tmp_path: Path):
    repo_root = Path(__file__).resolve().parents[1]
    proj = tmp_path / "rv_e2e"
    (proj / "configs").mkdir(parents=True)
    (proj / "specs").mkdir(parents=True)
    (proj / "reports").mkdir(parents=True)
    (proj / "configs" / "pipeline.yaml").write_text(
        (repo_root / "configs" / "pipeline.yaml").read_text(encoding="utf-8"), encoding="utf-8"
    )
    (proj / "configs" / "matrix_c.yaml").write_text(
        (repo_root / "configs" / "matrix_c.yaml").read_text(encoding="utf-8"), encoding="utf-8"
    )
    cfg, root = load_pipeline_config(proj / "configs" / "pipeline.yaml")
    fg_df, bg_df = _create_synthetic_clean_banks(root, fg_per_class_split=8, bg_per_cat_split=8)

    # 1. Gate 3 Smoke test: 5 samples per group across all 32 groups = 160 candidates + 4x8 contact sheet
    smoke = run_smoke_test(cfg, root, samples_per_group=5, split_name="train")
    assert smoke["groups_covered"] == 32
    assert smoke["total_candidates"] == 160
    assert Path(smoke["contact_sheet_4x8"]).is_file()

    # Full generation MUST refuse while smoke_test_approval.json has approved=false
    with pytest.raises(RuntimeError, match="not been approved"):
        run_generate_candidates(cfg, root, require_smoke_approval=True)

    # 2. Generate scaled synthetic 32-group dataset (2 per group in train/val/test = 192 images total)
    # respecting ALL reuse caps (fg <= 3, bg <= 5) and zero cross-split leakage
    cand_dir = root / "data" / "work" / "candidates"
    targets_2 = {g: 2 for g in range(NUM_GROUPS)}
    frames = []
    for sp in ("train", "val", "test"):
        df_sp = generate_candidates_for_split(
            split_name=sp,
            group_targets=targets_2,
            fg_pool_split=fg_df[fg_df["split_name"] == sp].reset_index(drop=True),
            bg_pool_split=bg_df[bg_df["split_name"] == sp].reset_index(drop=True),
            output_dir=cand_dir,
            cfg=cfg,
            oversample_multiplier=1.3,
        )
        frames.append(df_sp)
    full_cand = pd.concat(frames, ignore_index=True)
    full_cand.to_parquet(cand_dir / "candidate_manifest.parquet", index=False)

    # 3. Deterministic QA + append-only JSONL audit log
    qa = run_qa_audit(cfg, root)
    assert qa["accepted"] >= 192
    assert Path(qa["audit_log_jsonl"]).is_file()

    # 4. Finalize exact 64/64/64 = 192 dataset with exact 6-column metadata.csv
    matrix_res = validate_and_allocate_matrix_c(_valid_matrix_cfg())
    fin = run_finalize(
        cfg,
        root,
        matrix_res=matrix_res,
        expected_split_totals={"train": 64, "val": 64, "test": 64},
        group_targets_override={"train": targets_2, "val": targets_2, "test": targets_2},
    )
    assert fin["total_images"] == 192
    meta_df = pd.read_csv(root / "data" / "final_dataset" / "metadata.csv")
    assert tuple(meta_df.columns) == METADATA_COLUMNS

    # 5. Build POTER Reference Set in default `standard_spurious` mode
    ref_cfg = build_reference_artifacts(
        cfg, root, matrix_res=matrix_res, mode="standard_spurious", expected_val_per_group=2
    )
    assert ref_cfg["protocol_mode"] == "standard_spurious"
    assert ref_cfg["dataset_total_images_unchanged"] == 192
    assert ref_cfg["checks"]["only_split_1_validation"] is True
    assert ref_cfg["checks"]["zero_test_rows"] is True
    assert ref_cfg["checks"]["all_four_classes_represented"] is True
    assert len(ref_cfg["ref_per_group"]) == 32
    # Verify ref_per_group counts match 2 for bias_conflicting and 0 for aligned/neutral
    for g in range(NUM_GROUPS):
        expected_c = 2 if matrix_res.roles[g] == "bias_conflicting" else 0
        assert ref_cfg["ref_per_group"][str(g)] == expected_c

    # Also test optional subsampling (1 sample per conflicting group)
    ref_sub = build_reference_artifacts(
        cfg,
        root,
        matrix_res=matrix_res,
        mode="standard_spurious",
        reference_samples_per_group=1,
        expected_val_per_group=2,
        output_prefix="sub1_",
    )
    assert all(
        ref_sub["ref_per_group"][str(g)] == (1 if matrix_res.roles[g] == "bias_conflicting" else 0)
        for g in range(NUM_GROUPS)
    )

    # Also test separate `symmetric_label_noise_balanced` mode (does NOT overwrite standard_spurious!)
    ref_sym = build_reference_artifacts(
        cfg,
        root,
        matrix_res=matrix_res,
        mode="symmetric_label_noise_balanced",
        expected_val_per_group=2,
    )
    assert ref_sym["protocol_mode"] == "symmetric_label_noise_balanced"
    assert (root / "data" / "final_dataset" / "reference_config.json").is_file()
    assert (root / "data" / "final_dataset" / "symmetric_label_noise_balanced_reference_config.json").is_file()
    # Within each class, aligned count must equal conflicting count!
    for y in range(NUM_FOREGROUND_CLASSES):
        al_sum = sum(
            ref_sym["ref_per_group"][str(group_id_from_yp(y, b))]
            for b in range(NUM_BACKGROUND_CLASSES)
            if matrix_res.roles[group_id_from_yp(y, b)] == "bias_aligned"
        )
        cf_sum = sum(
            ref_sym["ref_per_group"][str(group_id_from_yp(y, b))]
            for b in range(NUM_BACKGROUND_CLASSES)
            if matrix_res.roles[group_id_from_yp(y, b)] == "bias_conflicting"
        )
        assert al_sum == cf_sum and al_sum > 0

    # 6. Independent dataset & reference verification (Gates 5 & 6)
    ver = verify_final_dataset(
        cfg,
        root,
        matrix_res=matrix_res,
        expected_total=192,
        expected_split_totals={"train": 64, "val": 64, "test": 64},
        expected_val_per_group=2,
        expected_test_per_group=2,
        expected_train_per_class=16,
        expected_train_min_per_group=2,
        check_every_image_pixels=True,
    )
    assert ver["passed"] is True
    assert ver["checks"]["provenance_and_caps"]["fg_cross_split_overlap"] == 0
    assert ver["checks"]["provenance_and_caps"]["bg_cross_split_overlap"] == 0
    assert ver["checks"]["provenance_and_caps"]["repeated_exact_pairs"] == 0

    # 7. Gate 7: REAL POTER integration test (all 10 checks from Section 14 against baselines/poter!)
    poter_rep = run_poter_smoke_test(
        cfg,
        root,
        pretrained_backbone=False,  # offline deterministic init for CI speed
        batch_size=16,
    )
    assert poter_rep["gate7_passed"] is True
    assert poter_rep["tests"]["3_four_class_forward_loss"]["logits_shape"][1] == 4
    assert poter_rep["tests"]["4_ref_selection_32_groups"]["ref_per_group_entries"] == 32
    assert poter_rep["tests"]["6_class_conditioned_ot_weights"]["uses_train_group_labels"] is False
    assert poter_rep["tests"]["7_weighted_sampler"]["sampler_type"] == "WeightedRandomSampler"
    assert poter_rep["tests"]["8_one_training_epoch"]["train_group_labels_used_in_loss"] is False
    assert poter_rep["tests"]["9_validation_32_group_eval"]["wga_valid_all_32_groups"] is True
    assert poter_rep["tests"]["10_test_32_group_eval_and_wga"]["wga_valid_all_32_groups"] is True
    assert poter_rep["tests"]["10_test_32_group_eval_and_wga"]["worst_group_accuracy"] is not None
