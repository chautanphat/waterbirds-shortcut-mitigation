"""Build the unified run & claim ledger integrating P0/P1, E1 (B2), E2 (Temp Tuning), and P0 RCC.

Also audits LaTeX cross-references (standalone main.tex vs extended.tex), BibTeX keys,
anonymization hygiene, and headline claim parity.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REV = ROOT / "revision_ot_diagnostics"
EV = REV / "evidence"
PAPER = ROOT / "paper_ot_diagnostics"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def recompute_from_predictions(pred_csv: Path) -> dict:
    df = pd.read_csv(pred_csv)
    cols = set(df.columns)
    if {"y_true", "y_pred", "group_id"}.issubset(cols):
        y_true = df["y_true"].to_numpy()
        y_pred = df["y_pred"].to_numpy()
        grp = df["group_id"].to_numpy()
    elif {"y", "pred", "g"}.issubset(cols):
        y_true = df["y"].to_numpy()
        y_pred = df["pred"].to_numpy()
        grp = df["g"].to_numpy()
    elif {"correct", "group_id"}.issubset(cols):
        correct = df["correct"].to_numpy(dtype=float)
        grp = df["group_id"].to_numpy()
        y_true = None
        y_pred = None
    else:
        raise ValueError(f"Unrecognized prediction schema in {pred_csv}: {list(df.columns)}")
    if y_true is not None:
        correct = (y_true == y_pred).astype(float)
    avg = 100.0 * float(np.mean(correct))
    g_accs = {}
    for g in np.unique(grp):
        g_accs[int(g)] = 100.0 * float(np.mean(correct[grp == g]))
    vals = sorted(g_accs.values())
    wga = vals[0]
    w4 = float(np.mean(vals[:4]))
    w8 = float(np.mean(vals[:8]))
    return {
        "recomp_avg_pct": avg,
        "recomp_wga_pct": wga,
        "recomp_worst4_pct": w4,
        "recomp_worst8_pct": w8,
        "n_test": int(len(df)),
        "n_groups": int(len(g_accs)),
        "pred_sha256": sha256_file(pred_csv),
    }


def build_unified_runs() -> pd.DataFrame:
    base = pd.read_csv(EV / "run_registry.csv")
    base["source_suite"] = "p0_p1_registry"
    base["prob_sha256"] = ""
    base["eval_scope"] = "test_evaluated"

    # Check if P1 verified summary runs are already in base
    p1 = pd.read_csv(EV / "p1_verified_summary.csv")
    existing_paths = set(base["artifact_path"].dropna().astype(str))
    extra_rows = []
    for r in p1.itertuples():
        ap = str(r.artifact_path)
        if ap in existing_paths:
            # Attach prob_sha256 if sampling_probabilities.csv exists
            pfile = ROOT / ap / "sampling_probabilities.csv"
            if pfile.is_file():
                base.loc[base["artifact_path"] == ap, "prob_sha256"] = sha256_file(pfile)
            continue
        pfile = ROOT / ap / "sampling_probabilities.csv"
        pred_file = ROOT / ap / "test_predictions.csv"
        rec = recompute_from_predictions(pred_file) if pred_file.is_file() else {}
        extra_rows.append({
            "run_id": f"p1/{r.block}/{r.method}_s{r.seed}",
            "dataset": "RoadVehicles",
            "regime": r.block,
            "method": r.method,
            "seed": int(r.seed),
            "backbone": "ResNet-50_IMAGENET1K_V1",
            "epochs_cfg": 300,
            "epochs_logged": 300,
            "precision": "FP16",
            "dro_rho": 0.5 if "dro" in str(r.method) or "dual" in str(r.method) else 0.0,
            "val_protocol": "disjoint_960sel_420ref",
            "manifest_sha256": getattr(r, "manifest_sha256", ""),
            "val_wga_pct": float(r.val_wga_pct),
            "recomp_avg_pct": rec.get("recomp_avg_pct", float(r.recomp_avg_pct)),
            "recomp_wga_pct": rec.get("recomp_wga_pct", float(r.recomp_wga_pct)),
            "recomp_worst4_pct": rec.get("recomp_worst4_pct", float(r.recomp_worst4_pct)),
            "n_test": rec.get("n_test", 2880),
            "n_groups": rec.get("n_groups", 32),
            "pred_sha256": rec.get("pred_sha256", ""),
            "prob_sha256": sha256_file(pfile) if pfile.is_file() else "",
            "status": "completed",
            "artifact_path": ap,
            "source_suite": "p1_confirmation",
            "eval_scope": "test_evaluated",
        })

    # 1) Block C temperature tuning (E2: 9 runs; T1 test-evaluated, T2/T4 val-only)
    bc_dir = REV / "extracted/blockc_temp9"
    bc_val = pd.read_csv(bc_dir / "summaries/validation_per_seed.csv")
    bc_proto = json.loads((bc_dir / "summaries/protocol.json").read_text(encoding="utf-8"))
    for r in bc_val.itertuples():
        run_name = f"T{int(r.temperature)}_s{int(r.seed)}"
        rdir = bc_dir / "runs" / run_name
        cfg = json.loads((rdir / "config.json").read_text(encoding="utf-8")) if (rdir / "config.json").is_file() else {}
        pfile = rdir / "sampling_probabilities.csv"
        pred_file = bc_dir / "summaries" / f"selected_test_predictions_s{int(r.seed)}.csv"
        is_winner = (float(r.temperature) == 1.0)
        rec = recompute_from_predictions(pred_file) if (is_winner and pred_file.is_file()) else {}
        extra_rows.append({
            "run_id": f"e2_rv_temp9/{run_name}",
            "dataset": "RoadVehicles",
            "regime": "block_c_8x_truck_rare_temp9",
            "method": f"fixed_T_{r.temperature:g}_dro",
            "seed": int(r.seed),
            "backbone": "ResNet-50_IMAGENET1K_V1",
            "epochs_cfg": 300,
            "epochs_logged": int(r.epochs_completed),
            "batch_size": 128,
            "lr": 1e-5,
            "weight_decay": 1.0,
            "precision": "FP16",
            "clip_cap": 20.0,
            "dro_rho": 0.5,
            "val_protocol": "disjoint_960sel_420ref",
            "manifest_sha256": getattr(r, "metadata_sha256", cfg.get("metadata_sha256", "")),
            "cache_sha256": cfg.get("cache_sha256", ""),
            "val_wga_pct": float(r.val_wga),
            "recomp_avg_pct": rec.get("recomp_avg_pct", np.nan),
            "recomp_wga_pct": rec.get("recomp_wga_pct", np.nan),
            "recomp_worst4_pct": rec.get("recomp_worst4_pct", np.nan),
            "n_test": rec.get("n_test", np.nan),
            "n_groups": rec.get("n_groups", 32),
            "pred_sha256": rec.get("pred_sha256", ""),
            "prob_sha256": sha256_file(pfile) if pfile.is_file() else "",
            "status": "completed",
            "artifact_path": str(rdir.relative_to(ROOT)).replace("\\", "/"),
            "source_suite": "e2_rv_temp_search",
            "eval_scope": "test_evaluated" if is_winner else "validation_only",
        })

    # 2) NICO++ B2 E1 (9 runs: nominal, matched, perclass x 3 seeds)
    b2_e1 = REV / "extracted/nico_b2_e1"
    b2_e1_test = pd.read_csv(b2_e1 / "test_results.csv")
    b2_e1_val = pd.read_csv(b2_e1 / "validation_summary.csv")
    b2_e1_proto = json.loads((b2_e1 / "b2_protocol.json").read_text(encoding="utf-8"))
    val_map_e1 = {(str(r.arm), int(r.seed)): float(r.val_wga) for r in b2_e1_val.itertuples()}
    for r in b2_e1_test.itertuples():
        rdir = b2_e1 / "runs" / f"{r.arm}_s{int(r.seed)}"
        pfile = rdir / "sampling_probabilities.csv"
        pred_file = rdir / "test_predictions.csv"
        rec = recompute_from_predictions(pred_file) if pred_file.is_file() else {}
        extra_rows.append({
            "run_id": f"e1_nico_b2/{r.arm}_s{int(r.seed)}",
            "dataset": "NICO++_B2",
            "regime": "nico_b2_12x",
            "method": f"b2_{r.arm}_dro",
            "seed": int(r.seed),
            "backbone": "ResNet-50_IMAGENET1K_V1",
            "epochs_cfg": 100,
            "epochs_logged": 100,
            "batch_size": 128,
            "lr": 1e-5,
            "weight_decay": 1.0,
            "precision": "FP16",
            "clip_cap": 20.0,
            "dro_rho": 0.5,
            "val_protocol": "disjoint_360ref_360sel_1800test",
            "manifest_sha256": b2_e1_proto.get("manifest_sha256", ""),
            "cache_sha256": b2_e1_proto.get("ot_scores_sha256", ""),
            "val_wga_pct": val_map_e1.get((str(r.arm), int(r.seed)), np.nan),
            "recomp_avg_pct": rec.get("recomp_avg_pct", float(r.test_avg)),
            "recomp_wga_pct": rec.get("recomp_wga_pct", float(r.test_wga)),
            "recomp_worst4_pct": rec.get("recomp_worst4_pct", float(r.worst4)),
            "n_test": rec.get("n_test", 1800),
            "n_groups": rec.get("n_groups", 36),
            "pred_sha256": rec.get("pred_sha256", ""),
            "prob_sha256": sha256_file(pfile) if pfile.is_file() else "",
            "status": "completed",
            "artifact_path": str(rdir.relative_to(ROOT)).replace("\\", "/"),
            "source_suite": "e1_nico_b2",
            "eval_scope": "test_evaluated",
        })

    # 3) NICO++ B2 E2 (9 runs: transfer T=1, sharp T=1.19, flat T=3.36 x 3 seeds)
    b2_e2 = REV / "extracted/nico_b2_e2"
    b2_e2_test = pd.read_csv(b2_e2 / "test_results.csv")
    b2_e2_val = pd.read_csv(b2_e2 / "validation_summary.csv")
    b2_e2_proto = json.loads((b2_e2 / "b2_protocol.json").read_text(encoding="utf-8"))
    test_map_e2 = {(str(r.arm), int(r.seed)): r for r in b2_e2_test.itertuples()}
    for r in b2_e2_val.itertuples():
        arm = str(r.arm)
        seed = int(r.seed)
        rdir = b2_e2 / "runs" / f"{arm}_s{seed}"
        pfile = rdir / "sampling_probabilities.csv"
        pred_file = rdir / "test_predictions.csv"
        in_test = (arm, seed) in test_map_e2
        rec = recompute_from_predictions(pred_file) if (in_test and pred_file.is_file()) else {}
        tr = test_map_e2.get((arm, seed))
        extra_rows.append({
            "run_id": f"e2_nico_b2/{arm}_s{seed}",
            "dataset": "NICO++_B2",
            "regime": "nico_b2_12x_temp_search",
            "method": f"b2_{arm}_dro",
            "seed": seed,
            "backbone": "ResNet-50_IMAGENET1K_V1",
            "epochs_cfg": 100,
            "epochs_logged": 100,
            "batch_size": 128,
            "lr": 1e-5,
            "weight_decay": 1.0,
            "precision": "FP16",
            "clip_cap": 20.0,
            "dro_rho": 0.5,
            "val_protocol": "disjoint_360ref_360sel_1800test",
            "manifest_sha256": b2_e2_proto.get("manifest_sha256", ""),
            "cache_sha256": b2_e2_proto.get("ot_scores_sha256", ""),
            "val_wga_pct": float(r.val_wga),
            "recomp_avg_pct": rec.get("recomp_avg_pct", float(tr.test_avg) if tr else np.nan),
            "recomp_wga_pct": rec.get("recomp_wga_pct", float(tr.test_wga) if tr else np.nan),
            "recomp_worst4_pct": rec.get("recomp_worst4_pct", float(tr.worst4) if tr else np.nan),
            "n_test": rec.get("n_test", 1800 if tr else np.nan),
            "n_groups": rec.get("n_groups", 36),
            "pred_sha256": rec.get("pred_sha256", ""),
            "prob_sha256": sha256_file(pfile) if pfile.is_file() else "",
            "status": "completed",
            "artifact_path": str(rdir.relative_to(ROOT)).replace("\\", "/"),
            "source_suite": "e2_nico_b2_temp_search",
            "eval_scope": "test_evaluated" if in_test else "validation_only",
        })

    unified = pd.concat([base, pd.DataFrame(extra_rows)], ignore_index=True)
    return unified


def audit_latex_manuscript() -> dict:
    """Audit standalone main.tex (DiagnosticSupplement=0) and extended.tex (=1) for refs, cites, anonymization."""
    main_sections = [
        "00_abstract.tex", "01_introduction.tex", "02_related_work.tex",
        "03_setup.tex", "04_math_analysis.tex", "06_source_audit.tex",
        "05_results.tex", "05_unified_table.tex", "07_limitations_conclusion.tex",
    ]
    all_sections = main_sections + ["08_appendix.tex"]

    def strip_supplement(tex: str) -> str:
        # Remove \ifdiagnosticssupplement ... \fi blocks (non-nested)
        return re.sub(r"\\ifdiagnosticssupplement.*?\\fi", "", tex, flags=re.DOTALL)

    def collect_labels_and_refs(files: list[str], standalone: bool) -> tuple[set[str], set[str], set[str]]:
        labels, refs, cites = set(), set(), set()
        for fname in files:
            txt = (PAPER / "sections" / fname).read_text(encoding="utf-8")
            # Remove LaTeX comments
            txt = re.sub(r"(?<!\\)%.*", "", txt)
            if standalone:
                txt = strip_supplement(txt)
            labels.update(re.findall(r"\\label\{([^}]+)\}", txt))
            refs.update(re.findall(r"\\(?:eq)?ref\{([^}]+)\}", txt))
            for grp in re.findall(r"\\cite(?:\[[^\]]*\])?\{([^}]+)\}", txt):
                for k in grp.split(","):
                    cites.add(k.strip())
        return labels, refs, cites

    bib_txt = (PAPER / "references.bib").read_text(encoding="utf-8")
    bib_keys = set(re.findall(r"@\w+\{([^,\s]+),", bib_txt))

    m_lab, m_ref, m_cite = collect_labels_and_refs(main_sections, standalone=True)
    e_lab, e_ref, e_cite = collect_labels_and_refs(all_sections, standalone=False)

    # Anonymization scan across all .tex files (report aggregate count only so audit JSON stays anonymous)
    forbidden = [
        "Nguyen Phu Trong", "N. P. Trong", "nptrong2530",
        "University of Science", "Vietnam National University",
        "revision_ot_diagnostics/", "lab_P1", "chautanphat", "KonTum01",
    ]
    total_anon_hits = 0
    for tex_file in list(PAPER.glob("*.tex")) + list((PAPER / "sections").glob("*.tex")):
        content = tex_file.read_text(encoding="utf-8")
        for term in forbidden:
            total_anon_hits += content.count(term)

    return {
        "standalone_missing_refs": sorted(m_ref - m_lab),
        "extended_missing_refs": sorted(e_ref - e_lab),
        "standalone_missing_cites": sorted(m_cite - bib_keys),
        "extended_missing_cites": sorted(e_cite - bib_keys),
        "anonymization_patterns_checked": len(forbidden),
        "anonymization_total_hits": total_anon_hits,
    }


def main():
    unified = build_unified_runs()
    out_csv = EV / "unified_run_ledger.csv"
    unified.to_csv(out_csv, index=False)

    # Verify headline numbers directly from unified ledger
    def mean_wga(suite, method):
        sub = unified[(unified["source_suite"] == suite) & (unified["method"] == method)]
        return float(sub["recomp_wga_pct"].mean()) if len(sub) else None

    p0_rcc = json.loads((EV / "p0_rcc_gate2_summary.json").read_text(encoding="utf-8"))
    latex_audit = audit_latex_manuscript()

    # Check primary contrasts
    b2_nom = mean_wga("e1_nico_b2", "b2_nominal_dro")
    b2_mat = mean_wga("e1_nico_b2", "b2_matched_dro")
    b2_pc = mean_wga("e1_nico_b2", "b2_perclass_dro")
    b2_tr = mean_wga("e2_nico_b2_temp_search", "b2_transfer_dro")
    b2_fl = mean_wga("e2_nico_b2_temp_search", "b2_flat_candidate_dro")
    rv_t1 = mean_wga("e2_rv_temp_search", "fixed_T_1_dro")

    p1_c1 = unified[(unified["regime"] == "P1_block_c_8x_truck_rare") & (unified["method"] == "C1_global_nom_dro")]["recomp_wga_pct"].mean()
    p1_c2 = unified[(unified["regime"] == "P1_block_c_8x_truck_rare") & (unified["method"] == "C2_global_match_dro")]["recomp_wga_pct"].mean()
    p1_cp1 = unified[(unified["regime"] == "P1_block_cplus_8x_car_rare") & (unified["method"] == "CP1_global_nom_dro")]["recomp_wga_pct"].mean()
    p1_cp2 = unified[(unified["regime"] == "P1_block_cplus_8x_car_rare") & (unified["method"] == "CP2_global_match_dro")]["recomp_wga_pct"].mean()

    audit_report = {
        "total_runs_in_unified_ledger": int(len(unified)),
        "runs_by_source_suite": {k: int(v) for k, v in unified["source_suite"].value_counts().items()},
        "runs_by_eval_scope": {k: int(v) for k, v in unified["eval_scope"].value_counts().items()},
        "headline_wga_parity": {
            "rv_truck_rare_nominal": round(float(p1_c1), 2),
            "rv_truck_rare_matched": round(float(p1_c2), 2),
            "rv_truck_rare_delta": round(float(p1_c2 - p1_c1), 2),
            "rv_truck_rare_local_T1": round(float(rv_t1), 2),
            "rv_car_rare_nominal": round(float(p1_cp1), 2),
            "rv_car_rare_matched": round(float(p1_cp2), 2),
            "rv_car_rare_delta": round(float(p1_cp2 - p1_cp1), 2),
            "nico_b2_nominal": round(float(b2_nom), 2),
            "nico_b2_matched": round(float(b2_mat), 2),
            "nico_b2_perclass": round(float(b2_pc), 2),
            "nico_b2_delta_matched_minus_nominal": round(float(b2_mat - b2_nom), 2),
            "nico_b2_transfer_T1": round(float(b2_tr), 2),
            "nico_b2_local_T3p36": round(float(b2_fl), 2),
        },
        "rcc_p0_summary": {
            "tau043_tv_rcc_vs_matched": p0_rcc["real_benchmarks_tau043_tv_rcc_vs_matched"],
            "hetero_max_tv_rcc_vs_matched": p0_rcc["controlled_sweeps_max_tv_rcc_vs_matched_by_regime"],
            "replication_max_abs_delta_T": p0_rcc["replication_max_abs_delta_T"],
        },
        "latex_audit": latex_audit,
    }
    (EV / "unified_claim_audit.json").write_text(json.dumps(audit_report, indent=2), encoding="utf-8")
    print(json.dumps(audit_report, indent=2))


if __name__ == "__main__":
    main()
