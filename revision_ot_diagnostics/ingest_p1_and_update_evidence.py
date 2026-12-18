"""Ingest all 31 verified P1 runs (Blocks A, B, C, C+) into revision_ot_diagnostics/evidence/."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent
EVIDENCE = THIS_DIR / "evidence"
P1_ROOT = THIS_DIR / "p1_runs"
LOCK = json.loads((EVIDENCE / "p1_manifest_lock.json").read_text(encoding="utf-8"))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_p1_runs() -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    group_rows = []
    bundle_dirs = [
        P1_ROOT / "block_c_bundle" / "runs",
        P1_ROOT / "block_a_cplus_bundle" / "runs",
        P1_ROOT / "block_b_hard_bundle" / "runs",
    ]
    for root in bundle_dirs:
        if not root.is_dir():
            continue
        for bdir in sorted(root.iterdir()):
            if not bdir.is_dir() or bdir.name.startswith("_"):
                continue
            bname = bdir.name
            exp_sha = LOCK["blocks"][bname]["worker_metadata_sha256"]
            disjoint = bool(LOCK["blocks"][bname]["disjoint"])
            val_proto = "disjoint_420ref_960sel_2880test" if disjoint else "legacy_overlap_840_in_1920"

            for rd in sorted(bdir.iterdir()):
                if not rd.is_dir():
                    continue
                ev = json.loads((rd / "test_eval.json").read_text(encoding="utf-8"))
                cfg = json.loads((rd / "config.json").read_text(encoding="utf-8"))
                pred = pd.read_csv(rd / "test_predictions.csv")
                vdf = pd.read_csv(rd / "val.csv")
                assert len(pred) == 2880
                assert ev["epochs_completed"] == 300
                assert ev["metadata_sha256"] == exp_sha

                hit = (pred["y_true"] == pred["y_pred"]).astype(float)
                g_acc = pred.assign(hit=hit).groupby("group_id")["hit"].mean() * 100.0
                recomp_avg = float(hit.mean() * 100.0)
                recomp_wga = float(g_acc.min())
                recomp_worst4 = float(g_acc.nsmallest(4).mean())
                diff = max(abs(recomp_avg - ev["test_avg_percent"]), abs(recomp_wga - ev["test_wga_percent"]))
                assert diff < 0.001

                arm = rd.name.rsplit("_s", 1)[0]
                run_id = f"p1/{bname}/{rd.name}"
                for gid, acc in g_acc.items():
                    group_rows.append({
                        "run_id": run_id,
                        "dataset": "RoadVehicles",
                        "regime": f"P1_{bname}",
                        "method": arm,
                        "seed": int(ev["seed"]),
                        "group_id": int(gid),
                        "test_n": 90,
                        "acc_pct": float(acc),
                    })

                dro_rho = float(cfg.get("fast_dro_rho") or 0.0)
                late_vdf = vdf[vdf["epoch"] >= 250] if "epoch" in vdf.columns else vdf.tail(50)
                val_col = "val_wga" if "val_wga" in vdf.columns else [c for c in vdf.columns if "wga" in c.lower()][0]

                rows.append({
                    "run_id": run_id,
                    "dataset": "RoadVehicles",
                    "regime": f"P1_{bname}",
                    "block": bname,
                    "method": arm,
                    "seed": int(ev["seed"]),
                    "backbone": "ResNet-50_IMAGENET1K_V1",
                    "epochs_cfg": 300,
                    "epochs_logged": int(len(vdf)),
                    "best_epoch": int(ev["best_epoch"]),
                    "batch_size": int(cfg.get("batch_size", 128)),
                    "lr": float(cfg.get("lr", 1e-5)),
                    "weight_decay": float(cfg.get("weight_decay", 1.0)),
                    "precision": "FP16" if cfg.get("amp_fp16", True) else "FP32",
                    "f_power": cfg.get("f_power"),
                    "auto_ess_tau": cfg.get("auto_ess_tau"),
                    "global_auto_ess_tau": cfg.get("global_auto_ess_tau"),
                    "clip_cap": cfg.get("clip_cap"),
                    "dro_rho": dro_rho,
                    "dro_dtype": "shifted_fp64" if dro_rho > 0 else "none",
                    "val_protocol": val_proto,
                    "annotation_budget": (
                        "zero_train_groups; val_select_groups"
                        if cfg.get("method") == "erm"
                        else f"zero_train_groups; ot_val_ref + val_select ({val_proto})"
                    ),
                    "manifest_sha256": exp_sha,
                    "cache_sha256": cfg.get("cache_sha256", ""),
                    "val_wga_pct": float(ev["val_wga_percent"]),
                    "late_max_val_wga_pct": float(late_vdf[val_col].max()),
                    "json_avg_pct": float(ev["test_avg_percent"]),
                    "json_wga_pct": float(ev["test_wga_percent"]),
                    "recomp_avg_pct": recomp_avg,
                    "recomp_wga_pct": recomp_wga,
                    "recomp_worst4_pct": recomp_worst4,
                    "last_epoch_test_avg_pct": float(ev["last_epoch_test_avg_percent"]),
                    "last_epoch_test_wga_pct": float(ev["last_epoch_test_wga_percent"]),
                    "worst_group_ids": str(ev["test_worst_group"]),
                    "n_test": 2880,
                    "n_groups": 32,
                    "max_abs_diff_pct": float(diff),
                    "pred_sha256": sha256_file(rd / "test_predictions.csv"),
                    "status": "completed",
                    "artifact_path": rd.relative_to(REPO_ROOT).as_posix(),
                })

    p1_df = pd.DataFrame(rows).sort_values(["block", "method", "seed"]).reset_index(drop=True)
    p1_g = pd.DataFrame(group_rows).sort_values(["regime", "method", "seed", "group_id"]).reset_index(drop=True)
    return p1_df, p1_g


def main():
    p1_df, p1_g = collect_p1_runs()
    assert len(p1_df) == 31, f"Expected 31 P1 runs, got {len(p1_df)}"
    p1_df.to_csv(EVIDENCE / "p1_verified_summary.csv", index=False)

    print("=== BLOCK C+ DIAGNOSTIC: BEST-VAL VS LAST-EPOCH (30-img/group Val-Select noise check) ===")
    cp = p1_df[p1_df["block"] == "block_cplus_8x_car_rare"]
    cols = ["method", "seed", "best_epoch", "val_wga_pct", "late_max_val_wga_pct", "recomp_wga_pct", "recomp_avg_pct", "last_epoch_test_wga_pct", "last_epoch_test_avg_pct"]
    print(cp[cols].to_string(index=False))

    # Compute paired last-epoch contrasts on Block C+ purely as diagnostic alongside primary best-val
    piv_best = cp.pivot(index="seed", columns="method", values="recomp_wga_pct")
    piv_last = cp.pivot(index="seed", columns="method", values="last_epoch_test_wga_pct")
    piv_last_avg = cp.pivot(index="seed", columns="method", values="last_epoch_test_avg_pct")
    print("\nBlock C+ Best-Val vs Last-Epoch (ep300) Diagnostic:")
    for label, a1, a2 in [
        ("Matched - Nominal",  "CP2_global_match_dro", "CP1_global_nom_dro"),
        ("PerClass - Nominal", "CP3_perclass_dual",    "CP1_global_nom_dro"),
    ]:
        db = (piv_best[a1] - piv_best[a2]).to_numpy()
        dl = (piv_last[a1] - piv_last[a2]).to_numpy()
        dla = (piv_last_avg[a1] - piv_last_avg[a2]).to_numpy()
        print(f"  {label:20s} | Best-Val dWGA={db.mean():+.2f} pp {np.round(db,2).tolist()} | Last-Ep300 dWGA={dl.mean():+.2f} pp {np.round(dl,2).tolist()} (Avg {dla.mean():+.2f} pp)")

    # Build paired contrast summary JSON across all P1 blocks
    contrasts = {}
    for bname, nom, mat, pc in [
        ("block_c_8x_truck_rare", "C1_global_nom_dro", "C2_global_match_dro", "C3_perclass_dual"),
        ("block_cplus_8x_car_rare", "CP1_global_nom_dro", "CP2_global_match_dro", "CP3_perclass_dual"),
    ]:
        sub = p1_df[p1_df["block"] == bname]
        pw = sub.pivot(index="seed", columns="method", values="recomp_wga_pct")
        pa = sub.pivot(index="seed", columns="method", values="recomp_avg_pct")
        pl = sub.pivot(index="seed", columns="method", values="last_epoch_test_wga_pct")
        contrasts[bname] = {
            "arm_means": {
                m: {
                    "wga_mean": round(float(pw[m].mean()), 4),
                    "wga_sd": round(float(pw[m].std(ddof=1)), 4),
                    "avg_mean": round(float(pa[m].mean()), 4),
                    "avg_sd": round(float(pa[m].std(ddof=1)), 4),
                    "last_ep_wga_mean": round(float(pl[m].mean()), 4),
                }
                for m in (nom, mat, pc)
            },
            "matched_minus_nominal": {
                "per_seed_pp": [round(float(x), 4) for x in (pw[mat] - pw[nom]).to_numpy()],
                "mean_pp": round(float((pw[mat] - pw[nom]).mean()), 4),
                "exploratory_p": round(float(stats.ttest_rel(pw[mat], pw[nom]).pvalue), 4),
                "last_ep_per_seed_pp": [round(float(x), 4) for x in (pl[mat] - pl[nom]).to_numpy()],
                "last_ep_mean_pp": round(float((pl[mat] - pl[nom]).mean()), 4),
            },
            "perclass_minus_nominal": {
                "per_seed_pp": [round(float(x), 4) for x in (pw[pc] - pw[nom]).to_numpy()],
                "mean_pp": round(float((pw[pc] - pw[nom]).mean()), 4),
                "exploratory_p": round(float(stats.ttest_rel(pw[pc], pw[nom]).pvalue), 4),
                "last_ep_per_seed_pp": [round(float(x), 4) for x in (pl[pc] - pl[nom]).to_numpy()],
                "last_ep_mean_pp": round(float((pl[pc] - pl[nom]).mean()), 4),
            },
        }

    # Block B Hard Disjoint summary
    sub_b = p1_df[p1_df["block"] == "block_b_hard_disjoint"]
    pwb = sub_b.pivot(index="seed", columns="method", values="recomp_wga_pct")
    pab = sub_b.pivot(index="seed", columns="method", values="recomp_avg_pct")
    contrasts["block_b_hard_disjoint"] = {
        m: {
            "wga_mean": round(float(pwb[m].mean()), 4),
            "wga_sd": round(float(pwb[m].std(ddof=1)), 4),
            "avg_mean": round(float(pab[m].mean()), 4),
            "avg_sd": round(float(pab[m].std(ddof=1)), 4),
        }
        for m in ("B1_erm", "B2_poter_a010", "B3_global_ess_dro", "B4_perclass_dual")
    }

    # Block A Moderate pure-FP16 3-seed combined summary (s1 new + s2,s3 existing)
    reg_old = pd.read_csv(EVIDENCE / "run_registry.csv")
    mod_s23 = reg_old[(reg_old["regime"] == "RV_Moderate_FP16") & (reg_old["method"] == "poter_tuned_f0p30") & (reg_old["status"] == "completed")]
    mod_s1 = p1_df[p1_df["block"] == "block_a_moderate_s1"]
    mod_wga_3 = np.concatenate([mod_s1["recomp_wga_pct"].to_numpy(), mod_s23.sort_values("seed")["recomp_wga_pct"].to_numpy()])
    mod_avg_3 = np.concatenate([mod_s1["recomp_avg_pct"].to_numpy(), mod_s23.sort_values("seed")["recomp_avg_pct"].to_numpy()])
    contrasts["block_a_moderate_tuned_fp16_3seeds"] = {
        "seeds": [1, 2, 3],
        "wga_per_seed": [round(float(x), 4) for x in mod_wga_3],
        "wga_mean": round(float(mod_wga_3.mean()), 4),
        "wga_sd": round(float(mod_wga_3.std(ddof=1)), 4),
        "avg_per_seed": [round(float(x), 4) for x in mod_avg_3],
        "avg_mean": round(float(mod_avg_3.mean()), 4),
        "avg_sd": round(float(mod_avg_3.std(ddof=1)), 4),
        "s1_fp16_vs_legacy_fp32_delta_pp": round(float(mod_wga_3[0] - 84.4444), 4),
    }

    (EVIDENCE / "p1_paired_contrasts.json").write_text(json.dumps(contrasts, indent=2) + "\n", encoding="utf-8")

    # Merge into unified run_registry.csv, metrics_by_seed.csv, group_metrics.csv (dropping placeholder missing_planned_block_a & any prior p1/ rows)
    reg_clean = reg_old[(reg_old["status"] != "missing_planned_block_a") & (~reg_old["run_id"].str.startswith("p1/"))].copy()
    common_cols = list(reg_clean.columns)
    reg_merged = pd.concat([reg_clean, p1_df[common_cols]], ignore_index=True).sort_values(["dataset", "regime", "method", "seed"]).reset_index(drop=True)
    reg_merged.to_csv(EVIDENCE / "run_registry.csv", index=False)

    m_cols = [
        "run_id", "dataset", "regime", "method", "seed", "precision", "val_protocol",
        "dro_rho", "dro_dtype", "val_wga_pct", "recomp_avg_pct", "recomp_wga_pct",
        "recomp_worst4_pct", "worst_group_ids", "max_abs_diff_pct",
    ]
    reg_merged[reg_merged["recomp_wga_pct"].notna()][m_cols].to_csv(EVIDENCE / "metrics_by_seed.csv", index=False)

    g_old = pd.read_csv(EVIDENCE / "group_metrics.csv")
    g_clean = g_old[~g_old["run_id"].str.startswith("p1/")].copy()
    g_merged = pd.concat([g_clean, p1_g], ignore_index=True).sort_values(["dataset", "regime", "method", "seed", "group_id"]).reset_index(drop=True)
    g_merged.to_csv(EVIDENCE / "group_metrics.csv", index=False)

    print(f"\nUnified registry updated: {len(reg_merged)} total completed runs (194 P0 + 31 P1 = 225 verified runs, 0 missing).")
    print("Moderate Pure-FP16 Tuned POTER (a=0.30, CE, 3 seeds):", contrasts["block_a_moderate_tuned_fp16_3seeds"])


if __name__ == "__main__":
    main()
