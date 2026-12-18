"""Extract and audit P1 backup ZIPs against revision_ot_diagnostics/CONTRACT.md."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import zipfile

import numpy as np
import pandas as pd
from scipy import stats

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent
LOCK = json.loads((THIS_DIR / "evidence" / "p1_manifest_lock.json").read_text(encoding="utf-8"))
PROV = pd.read_parquet(REPO_ROOT / "data" / "roadvehicles" / "data" / "final_dataset" / "composite_manifest.parquet").set_index("img_id", verify_integrity=True)


def stable_occ(p: np.ndarray, M: int) -> float:
    p = np.clip(np.asarray(p, dtype=np.float64), 0.0, 1.0)
    out = np.empty_like(p)
    ones = p >= 1.0
    out[ones] = 1.0
    nz = ~ones
    out[nz] = -np.expm1(M * np.log1p(-p[nz]))
    return float(np.sum(out))


def audit_zip(zip_path: Path, extract_tag: str) -> None:
    dst = THIS_DIR / "p1_runs" / extract_tag
    dst.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(dst)
        print(f"Extracted {len(zf.namelist())} files from {zip_path.name} -> {dst.relative_to(REPO_ROOT)}")

    runs_root = dst / "runs"
    for bdir in sorted(runs_root.iterdir()):
        if not bdir.is_dir() or bdir.name.startswith("_"):
            continue
        bname = bdir.name
        exp_sha = LOCK["blocks"][bname]["worker_metadata_sha256"]
        rows = []
        group_accs = []
        for rd in sorted(bdir.iterdir()):
            if not rd.is_dir():
                continue
            ev = json.loads((rd / "test_eval.json").read_text(encoding="utf-8"))
            pred = pd.read_csv(rd / "test_predictions.csv")
            assert len(pred) == 2880, f"Unexpected test len in {rd.name}: {len(pred)}"
            assert ev["epochs_completed"] == 300, f"Incomplete epochs in {rd.name}: {ev['epochs_completed']}"
            assert ev["metadata_sha256"] == exp_sha, f"SHA mismatch in {rd.name}: {ev['metadata_sha256']} != {exp_sha}"

            hit = (pred["y_true"] == pred["y_pred"]).astype(float)
            g_acc = pred.assign(hit=hit).groupby("group_id")["hit"].mean() * 100.0
            recomp_avg = float(hit.mean() * 100.0)
            recomp_wga = float(g_acc.min())
            diff = max(abs(recomp_avg - ev["test_avg_percent"]), abs(recomp_wga - ev["test_wga_percent"]))
            assert diff < 0.001, f"Recomp mismatch {diff} in {rd.name}"

            arm = rd.name.rsplit("_s", 1)[0]
            for gid, acc in g_acc.items():
                group_accs.append({"block": bname, "arm": arm, "seed": ev["seed"], "group_id": int(gid), "acc_pct": float(acc)})

            sp_info = {}
            sp_path = rd / "sampling_probabilities.csv"
            if sp_path.is_file():
                sp = pd.read_csv(sp_path)
                p_col = "p" if "p" in sp.columns else ("probability" if "probability" in sp.columns else sp.columns[-1])
                p = sp[p_col].to_numpy(dtype=np.float64)
                p = p / p.sum()
                N = len(p)
                sp_info["e_glob_sp"] = float(1.0 / np.sum(p * p))
                sp_info["u_img_tot"] = stable_occ(p, N)
                if "img_id" in sp.columns:
                    sub = PROV.loc[sp["img_id"].to_numpy()]
                    q_by_c = {int(c): float(p[sub["y"].to_numpy() == c].sum()) for c in range(4)}
                    sp_info["q_by_c"] = q_by_c

            rows.append({
                "arm": arm,
                "seed": int(ev["seed"]),
                "best_ep": int(ev["best_epoch"]),
                "val_wga": float(ev["val_wga_percent"]),
                "test_avg": recomp_avg,
                "test_wga": recomp_wga,
                "worst4": float(g_acc.nsmallest(4).mean()),
                "worst_group": ev["test_worst_group"],
                "rec_car": ev["per_class_recall_percent"]["car"],
                "rec_moto": ev["per_class_recall_percent"]["motorcycle"],
                "rec_truck": ev["per_class_recall_percent"]["truck"],
                "rec_bike": ev["per_class_recall_percent"]["bicycle"],
                "ot_ess_pct": ev["ot_summary"].get("ess_pct") if ev.get("ot_summary") else None,
                "ot_details": ev["ot_summary"].get("auto_ess_details") if ev.get("ot_summary") else None,
                "sp_info": sp_info,
            })

        df = pd.DataFrame(rows).sort_values(["arm", "seed"]).reset_index(drop=True)
        print(f"\n==================== BLOCK: {bname} ({len(df)} runs, 300/300 ep, SHA verified) ====================")
        print(df[["arm", "seed", "best_ep", "val_wga", "test_avg", "test_wga", "worst4", "worst_group", "rec_car", "rec_truck", "ot_ess_pct"]].to_string(index=False))

        print("\n--- ARM SUMMARY (Mean +/- SD) ---")
        for arm, g in df.groupby("arm"):
            w_m = g["test_wga"].mean()
            w_s = g["test_wga"].std(ddof=1) if len(g) > 1 else 0.0
            a_m = g["test_avg"].mean()
            a_s = g["test_avg"].std(ddof=1) if len(g) > 1 else 0.0
            w4_m = g["worst4"].mean()
            print(f"  {arm:22s}: WGA={w_m:5.2f} +/- {w_s:4.2f}% | Avg={a_m:5.2f} +/- {a_s:4.2f}% | Worst4={w4_m:5.2f}% | ValWGA={g['val_wga'].mean():5.2f}%")

        # Paired contrasts for 8x blocks
        arms_present = set(df["arm"])
        nom_arm = next((a for a in arms_present if "global_nom" in a), None)
        mat_arm = next((a for a in arms_present if "global_match" in a), None)
        pc_arm = next((a for a in arms_present if "perclass" in a), None)
        if nom_arm and mat_arm and pc_arm:
            piv_w = df.pivot(index="seed", columns="arm", values="test_wga")
            piv_a = df.pivot(index="seed", columns="arm", values="test_avg")
            piv_w4 = df.pivot(index="seed", columns="arm", values="worst4")
            print("\n--- PAIRED CONTRASTS (CONTRACT Section 4.2) ---")
            for label, a1, a2 in [
                ("PRIMARY:   Matched - Nominal",  mat_arm, nom_arm),
                ("SECONDARY: PerClass - Nominal", pc_arm,  nom_arm),
                ("SECONDARY: PerClass - Matched", pc_arm,  mat_arm),
            ]:
                dw = (piv_w[a1] - piv_w[a2]).to_numpy()
                da = (piv_a[a1] - piv_a[a2]).to_numpy()
                dw4 = (piv_w4[a1] - piv_w4[a2]).to_numpy()
                pw = stats.ttest_rel(piv_w[a1], piv_w[a2]).pvalue
                pa = stats.ttest_rel(piv_a[a1], piv_a[a2]).pvalue
                print(
                    f"  {label:30s}: dWGA={dw.mean():+.2f} pp {np.round(dw, 2).tolist()} (explor. p={pw:.4f}) | "
                    f"dAvg={da.mean():+.2f} pp {np.round(da, 2).tolist()} (p={pa:.4f}) | dWorst4={dw4.mean():+.2f} pp"
                )

            print("\n--- STAGE-1 ESS & CLASS MASS CHECK (seed 1) ---")
            for arm in [nom_arm, mat_arm, pc_arm]:
                r1 = df[(df["arm"] == arm) & (df["seed"] == 1)].iloc[0]
                det = r1["ot_details"]
                print(
                    f"  {arm:22s}: global_ess={det.get('global_ess_pct')}% | shared_T={det.get('shared_temp_mad')} | "
                    f"q_y={r1['sp_info'].get('q_by_c')} | u_img={r1['sp_info'].get('u_img_tot', 0):.1f}"
                )
                for c, cv in det["per_class"].items():
                    print(f"      class {c} (n={cv['n']:4d}): ESS={cv['ess']:6.2f} ({cv['ess_pct']:5.2f}%) | chi2={cv['chi2']:.4f} | T={cv['temp_mad']}")

            # Per-group mean accuracy comparison across the 32 groups (focus on worst groups)
            gdf = pd.DataFrame(group_accs).groupby(["group_id", "arm"])["acc_pct"].mean().unstack()
            gdf["Matched_minus_Nom"] = gdf[mat_arm] - gdf[nom_arm]
            gdf["PerClass_minus_Nom"] = gdf[pc_arm] - gdf[nom_arm]
            print("\n--- 8 LOWEST-ACCURACY GROUPS UNDER NOMINAL ---")
            print(gdf.sort_values(nom_arm).head(8).round(2).to_string())


if __name__ == "__main__":
    audit_zip(Path(sys.argv[1]), sys.argv[2])
