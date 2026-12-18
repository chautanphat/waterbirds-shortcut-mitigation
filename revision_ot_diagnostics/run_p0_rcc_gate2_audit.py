"""Priority P0 Frozen-Score Validation & Gate 2 Audit (CPU-only).

Compares Global Nominal, Global Matched, Per-Class ESS, and Reference-Relative
Concentration Calibration (RCC) on:
  A. Real benchmark frozen OT score caches:
     - NICO++ B2 (direct b2_ot_scores.npz, N=5400, K=6)
     - RoadVehicles 8x truck-rare clean disjoint (exact unclipped recovery verified against C2/C3/T1)
     - RoadVehicles 8x car-rare clean disjoint (exact unclipped recovery verified against CP2/CP3)
  B. Controlled class-count and score-distribution sweeps (homogeneous vs heterogeneous scores)
  C. Class-wise uniform replication audit on real benchmark scores
  D. Clipped monotonicity stress check

Outputs saved to revision_ot_diagnostics/evidence/:
  - p0_rcc_real_benchmarks.csv
  - p0_rcc_pairwise_diff.csv
  - p0_rcc_controlled_sweeps.csv
  - p0_rcc_replication_audit.csv
  - p0_rcc_gate2_summary.json
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / "revision_ot_diagnostics"
EVIDENCE = AUDIT / "evidence"
POTER_ROOT = ROOT / "baselines" / "poter"
if str(POTER_ROOT) not in sys.path:
    sys.path.insert(0, str(POTER_ROOT))

import ot_reweight as otr


def expected_unique_images(p: np.ndarray, draws: int) -> float:
    p = np.clip(np.asarray(p, dtype=np.float64), 0.0, 1.0)
    out = np.empty_like(p)
    one = p >= 1.0
    out[one] = 1.0
    nz = ~one
    out[nz] = -np.expm1(draws * np.log1p(-p[nz]))
    return float(np.sum(out))


def recover_unclipped_f0_from_run(run_dir: Path, verify_runs: list[tuple[str, Path]] | None = None):
    """Recover exact within-class shifted OT scores f0 = f* - min_c(f*) from an unclipped global run."""
    cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    df = pd.read_csv(run_dir / "sampling_probabilities.csv")
    df["y"] = df["group_id"].to_numpy() // 8
    y = df["y"].to_numpy(dtype=int)
    p = df["p"].to_numpy(dtype=np.float64)
    p = p / p.sum()
    t_shared = float(cfg["ot_summary"]["auto_ess_details"]["shared_temp_mad"])
    clip_cap = float(cfg["clip_cap"])
    n_total = len(y)
    classes = np.unique(y)
    k_cls = len(classes)

    f0 = np.zeros(n_total, dtype=np.float64)
    max_within_w = 0.0
    for c in classes:
        m = (y == c)
        p_c = p[m]
        w_within = p_c / p_c.mean()
        max_within_w = max(max_within_w, float(w_within.max()))
        assert float(w_within.max()) < clip_cap - 1e-3, (
            f"Class {c} appears clipped ({w_within.max():.3f} >= {clip_cap}); cannot invert cleanly"
        )
        # w_within proportional to exp(-f0 / T) and min(f0) == 0 -> max(w_within) corresponds to f0 == 0
        f0[m] = -t_shared * np.log(np.maximum(p_c, 1e-300) / np.max(p_c))
        f0[m] -= f0[m].min()

    # Cross-check exact reconstruction against saved companion runs (Matched / Per-Class / Fixed-T)
    verif = {}
    if verify_runs:
        for tag, other_dir in verify_runs:
            ocfg = json.loads((other_dir / "config.json").read_text(encoding="utf-8"))
            odf = pd.read_csv(other_dir / "sampling_probabilities.csv")
            assert np.array_equal(odf["img_id"].to_numpy(), df["img_id"].to_numpy()), f"img_id mismatch in {tag}"
            p_saved = odf["p"].to_numpy(dtype=np.float64)
            p_saved /= p_saved.sum()
            mode = ocfg["ot_summary"]["mode"]
            if mode == "global_auto_ess":
                tau_g = float(ocfg["global_auto_ess_tau"])
                w_rec, _ = otr.compute_global_auto_ess_weights(f0, y, target_ess_ratio=tau_g, clip_cap=clip_cap)
            elif mode == "auto_ess_l1":
                tau_pc = float(ocfg["auto_ess_tau"])
                w_rec, _ = otr.compute_auto_ess_weights(f0, y, target_ess_ratio=tau_pc, clip_cap=clip_cap)
            elif mode == "fixed_global_temperature":
                t_fix = float(ocfg["ot_summary"]["auto_ess_details"]["shared_temp_mad"])
                w_rec, _ = otr.compute_global_auto_ess_weights(f0, y, fixed_temperature=t_fix, clip_cap=clip_cap)
            else:
                raise ValueError(f"Unsupported verify mode: {mode}")
            p_rec = w_rec / w_rec.sum()
            verif[tag] = {
                "tv_dist": float(0.5 * np.sum(np.abs(p_rec - p_saved))),
                "max_abs_diff": float(np.max(np.abs(p_rec - p_saved))),
            }

    roles = pd.read_csv(ROOT / "road_vehicles_4x8_poter/specs/reference_group_roles.csv").set_index("group_id")
    is_conflict = df["group_id"].map(roles["role"]).eq("bias_conflicting").to_numpy()
    return {
        "f_star": f0,
        "y": y,
        "group_id": df["group_id"].to_numpy(dtype=int),
        "is_conflict": is_conflict,
        "max_within_w_at_source": max_within_w,
        "verification": verif,
    }


def load_real_benchmarks() -> dict:
    # 1) NICO++ B2 direct frozen OT cache
    b2_dir = AUDIT / "extracted/nico_b2_e1"
    z = np.load(b2_dir / "b2_ot_scores.npz")
    manifest = pd.read_csv(b2_dir / "b2_manifest.csv").set_index("img_id").loc[z["img_ids"]]
    b2 = {
        "f_star": z["f_star"].astype(np.float64),
        "y": z["y_train"].astype(int),
        "is_conflict": manifest["role"].eq("C").to_numpy(),
        "verification": {"direct_npz": True},
    }

    # 2) Clean 8x RoadVehicles truck-rare (verified against C2 Matched, C3 Per-Class, T1 Fixed-T)
    bc = AUDIT / "p1_runs/block_c_bundle/runs/block_c_8x_truck_rare"
    bt = AUDIT / "extracted/blockc_temp9/runs"
    rv_truck = recover_unclipped_f0_from_run(
        bc / "C1_global_nom_dro_s1",
        verify_runs=[
            ("C2_matched", bc / "C2_global_match_dro_s1"),
            ("C3_perclass", bc / "C3_perclass_dual_s1"),
            ("T1_fixed", bt / "T1_s1"),
        ],
    )

    # 3) Clean 8x RoadVehicles car-rare (verified against CP2 Matched, CP3 Per-Class)
    bcp = AUDIT / "p1_runs/block_a_cplus_bundle/runs/block_cplus_8x_car_rare"
    rv_car = recover_unclipped_f0_from_run(
        bcp / "CP1_global_nom_dro_s1",
        verify_runs=[
            ("CP2_matched", bcp / "CP2_global_match_dro_s1"),
            ("CP3_perclass", bcp / "CP3_perclass_dual_s1"),
        ],
    )

    return {
        "NICO++_B2": b2,
        "RV_8x_truck_rare": rv_truck,
        "RV_8x_car_rare": rv_car,
    }


def evaluate_four_samplers(
    f_star: np.ndarray,
    y: np.ndarray,
    tau: float,
    is_conflict: np.ndarray | None = None,
    clip_cap: float = 20.0,
) -> tuple[dict, dict]:
    """Run Global Nominal, Global Matched, Per-Class ESS, and RCC on identical frozen scores."""
    n_total = len(y)
    classes, counts = np.unique(y, return_counts=True)
    k_cls = len(classes)
    e_max = float((k_cls ** 2) / np.sum(1.0 / counts.astype(np.float64)))
    hm_over_am = e_max / float(n_total)

    methods = {}

    # 1. Global Nominal: global ESS / N == tau
    w_nom, d_nom = otr.compute_global_auto_ess_weights(f_star, y, target_ess_ratio=tau, clip_cap=clip_cap)
    methods["Global_Nominal"] = (
        w_nom / w_nom.sum(),
        {
            "temp": d_nom["shared_temp_mad"],
            "target_reached": d_nom["target_reached"],
            "fallback_reason": d_nom["fallback_reason"],
            "solver_residual": abs((d_nom["global_ess"] / n_total) - tau),
            "is_monotone": None,
        },
    )

    # 2. Global Matched: global ESS / E_max == tau  <=>  global ESS / N == tau * (E_max / N)
    tau_matched = tau * hm_over_am
    w_mat, d_mat = otr.compute_global_auto_ess_weights(f_star, y, target_ess_ratio=tau_matched, clip_cap=clip_cap)
    methods["Global_Matched"] = (
        w_mat / w_mat.sum(),
        {
            "temp": d_mat["shared_temp_mad"],
            "target_reached": d_mat["target_reached"],
            "fallback_reason": d_mat["fallback_reason"],
            "solver_residual": abs((d_mat["global_ess"] / e_max) - tau),
            "is_monotone": None,
        },
    )

    # 3. Per-Class ESS: e_y == tau for every class y
    w_pc, d_pc = otr.compute_auto_ess_weights(f_star, y, target_ess_ratio=tau, clip_cap=clip_cap)
    pc_reached = all(v["target_reached"] for v in d_pc["per_class"].values())
    pc_res = max(abs((v["ess_pct"] / 100.0) - tau) for v in d_pc["per_class"].values())
    pc_temps = [v["temp_mad"] for v in d_pc["per_class"].values()]
    methods["Per_Class"] = (
        w_pc / w_pc.sum(),
        {
            "temp": float(np.mean(pc_temps)),
            "temp_min": float(np.min(pc_temps)),
            "temp_max": float(np.max(pc_temps)),
            "target_reached": pc_reached,
            "fallback_reason": None if pc_reached else "class_clamped",
            "solver_residual": float(pc_res),
            "is_monotone": None,
        },
    )

    # 4. RCC: C_ref(T) == tau (single shared temperature)
    w_rcc, d_rcc = otr.compute_rcc_weights(f_star, y, target_c_ref=tau, clip_cap=clip_cap)
    methods["RCC"] = (
        w_rcc / w_rcc.sum(),
        {
            "temp": d_rcc["shared_temp_mad"],
            "target_reached": d_rcc["target_reached"],
            "fallback_reason": d_rcc["fallback_reason"],
            "solver_residual": d_rcc["solver_residual"],
            "is_monotone": d_rcc["is_monotone_on_grid"],
            "max_neg_step": d_rcc["max_negative_step"],
            "feasible_min": d_rcc["feasible_c_ref_min"],
            "feasible_max": d_rcc["feasible_c_ref_max"],
        },
    )

    rows = {}
    probs_map = {}
    for name, (p, meta) in methods.items():
        probs_map[name] = p
        st = otr.compute_reference_relative_concentration(p, y)
        occ = expected_unique_images(p, n_total)
        conf_mass = float(p[is_conflict].sum()) if is_conflict is not None else np.nan
        conf_prev = float(np.mean(is_conflict)) if is_conflict is not None else np.nan
        # Class-balanced conflict enrichment (average per-class conflict mass / within-class conflict prevalence)
        if is_conflict is not None:
            cls_enr = []
            for c in classes:
                m = (y == c)
                c_prev = float(is_conflict[m].mean())
                if c_prev > 0.0:
                    c_mass = float(p[m & is_conflict].sum() / p[m].sum())
                    cls_enr.append(c_mass / c_prev)
            mean_cls_enr = float(np.mean(cls_enr)) if cls_enr else np.nan
            glob_enr = conf_mass / conf_prev if conf_prev > 0.0 else np.nan
        else:
            mean_cls_enr = np.nan
            glob_enr = np.nan

        rows[name] = {
            "method": name,
            "tau": tau,
            "n_total": n_total,
            "hm_over_am": hm_over_am,
            "conv_ess_pct": 100.0 * st["ess_conventional_ratio"],
            "att_ess_pct": 100.0 * st["ess_attainable_ratio"],
            "c_ref_pct": 100.0 * st["c_ref_direct"],
            "e_y_min_pct": 100.0 * st["e_y_min"],
            "e_y_max_pct": 100.0 * st["e_y_max"],
            "e_y_range_pct": 100.0 * st["e_y_range"],
            "e_y_std_pct": 100.0 * st["e_y_std"],
            "conflict_mass_pct": 100.0 * conf_mass if np.isfinite(conf_mass) else np.nan,
            "conflict_enrichment_global": glob_enr,
            "conflict_enrichment_cls_mean": mean_cls_enr,
            "expected_occupancy": occ,
            "expected_occupancy_pct": 100.0 * occ / n_total,
            "selected_temp": meta["temp"],
            "target_reached": meta["target_reached"],
            "fallback_reason": meta["fallback_reason"],
            "solver_residual": meta["solver_residual"],
            "is_monotone": meta.get("is_monotone"),
        }
    return rows, probs_map


def pairwise_prob_metrics(p_a: np.ndarray, p_b: np.ndarray) -> dict:
    p_a = np.asarray(p_a, dtype=np.float64)
    p_b = np.asarray(p_b, dtype=np.float64)
    tv = float(0.5 * np.sum(np.abs(p_a - p_b)))
    l1 = float(np.sum(np.abs(p_a - p_b)))
    eps = 1e-15
    kl_ab = float(np.sum(p_a * np.log(np.maximum(p_a, eps) / np.maximum(p_b, eps))))
    kl_ba = float(np.sum(p_b * np.log(np.maximum(p_b, eps) / np.maximum(p_a, eps))))
    js = 0.5 * (
        float(np.sum(p_a * np.log(np.maximum(p_a, eps) / np.maximum(0.5 * (p_a + p_b), eps))))
        + float(np.sum(p_b * np.log(np.maximum(p_b, eps) / np.maximum(0.5 * (p_a + p_b), eps))))
    )
    max_rel = float(np.max(np.abs(p_a - p_b) / np.maximum(p_b, eps)))
    corr = float(np.corrcoef(p_a, p_b)[0, 1]) if np.std(p_a) > 0 and np.std(p_b) > 0 else 1.0
    return {
        "tv_dist": tv,
        "l1_dist": l1,
        "sym_kl": 0.5 * (kl_ab + kl_ba),
        "js_div": js,
        "max_rel_diff": max_rel,
        "pearson_r": corr,
    }


def run_controlled_sweeps() -> pd.DataFrame:
    """Part B: Controlled class-count x score-distribution sweeps."""
    rng = np.random.default_rng(20261208)
    allocations = {
        "1x_balanced": [500, 500, 500, 500],
        "2x_mild": [333, 444, 556, 667],
        "4x_moderate": [220, 360, 540, 880],
        "8x_severe": [125, 375, 500, 1000],
        "16x_extreme": [67, 267, 600, 1066],
    }
    # Three score-dispersion regimes across the 4 classes (rare class = class 0, majority = class 3)
    regimes = {
        "homogeneous_mad": [1.0, 1.0, 1.0, 1.0],
        "hetero_rare_sharp": [2.8, 1.4, 0.9, 0.5],     # rare class has sharper scores -> lower e_0 at shared T
        "hetero_rare_flat": [0.4, 0.9, 1.5, 2.8],      # rare class has flatter scores -> higher e_0 at shared T
        "hetero_bimodal_rare": "bimodal_rare",         # rare class has heavy minority cluster (low f0)
    }

    records = []
    tau = 0.43
    for reg_name, spec in regimes.items():
        for alloc_name, counts in allocations.items():
            y = np.concatenate([np.full(n, c, dtype=int) for c, n in enumerate(counts)])
            if isinstance(spec, list):
                f_parts = [rng.exponential(scale=s, size=n) for n, s in zip(counts, spec)]
            else:
                # Rare class 0: 15% near 0, 85% around 4; majority classes: gentle normal/exp spread
                f_parts = []
                for c, n in enumerate(counts):
                    if c == 0:
                        k_lo = max(1, int(0.15 * n))
                        fc = np.concatenate([rng.uniform(0.0, 0.2, k_lo), rng.normal(4.0, 0.5, n - k_lo)])
                        fc = np.maximum(fc, 0.0)
                    else:
                        fc = rng.exponential(scale=0.6 + 0.2 * c, size=n)
                    f_parts.append(fc)
            f_star = np.concatenate(f_parts)
            rows, probs = evaluate_four_samplers(f_star, y, tau=tau, is_conflict=None, clip_cap=20.0)

            diff_rcc_gm = pairwise_prob_metrics(probs["RCC"], probs["Global_Matched"])
            diff_rcc_pc = pairwise_prob_metrics(probs["RCC"], probs["Per_Class"])
            diff_gm_pc = pairwise_prob_metrics(probs["Global_Matched"], probs["Per_Class"])
            records.append({
                "regime": reg_name,
                "allocation": alloc_name,
                "hm_over_am": rows["RCC"]["hm_over_am"],
                "T_nom": rows["Global_Nominal"]["selected_temp"],
                "T_matched": rows["Global_Matched"]["selected_temp"],
                "T_rcc": rows["RCC"]["selected_temp"],
                "T_pc_mean": rows["Per_Class"]["selected_temp"],
                "delta_T_rcc_vs_matched": rows["RCC"]["selected_temp"] - rows["Global_Matched"]["selected_temp"],
                "rcc_c_ref_pct": rows["RCC"]["c_ref_pct"],
                "rcc_att_ess_pct": rows["RCC"]["att_ess_pct"],
                "matched_c_ref_pct": rows["Global_Matched"]["c_ref_pct"],
                "matched_att_ess_pct": rows["Global_Matched"]["att_ess_pct"],
                "rcc_ey_std_pct": rows["RCC"]["e_y_std_pct"],
                "matched_ey_std_pct": rows["Global_Matched"]["e_y_std_pct"],
                "tv_rcc_vs_matched": diff_rcc_gm["tv_dist"],
                "tv_rcc_vs_perclass": diff_rcc_pc["tv_dist"],
                "tv_matched_vs_perclass": diff_gm_pc["tv_dist"],
                "max_rel_rcc_vs_matched": diff_rcc_gm["max_rel_diff"],
                "occ_rcc": rows["RCC"]["expected_occupancy"],
                "occ_matched": rows["Global_Matched"]["expected_occupancy"],
                "occ_perclass": rows["Per_Class"]["expected_occupancy"],
                "rcc_monotone": rows["RCC"]["is_monotone"],
            })
    return pd.DataFrame(records)


def run_replication_audit(benchmarks: dict) -> pd.DataFrame:
    """Part C: Class-wise uniform replication on real benchmark frozen scores."""
    records = []
    tau = 0.43
    for bname, data in benchmarks.items():
        f_base, y_base = data["f_star"], data["y"]
        classes = np.unique(y_base)
        k_cls = len(classes)
        # Replicate class 0 by 1x, class 1 by 2x, ..., last class by 4x (unequal class replication)
        mults = {int(c): int(1 + (idx % 4)) for idx, c in enumerate(classes)}
        f_rep = np.concatenate([np.repeat(f_base[y_base == c], mults[int(c)]) for c in classes])
        y_rep = np.concatenate([np.repeat(y_base[y_base == c], mults[int(c)]) for c in classes])

        r_base, _ = evaluate_four_samplers(f_base, y_base, tau=tau, clip_cap=20.0)
        r_rep, _ = evaluate_four_samplers(f_rep, y_rep, tau=tau, clip_cap=20.0)
        for m in ["Global_Nominal", "Global_Matched", "Per_Class", "RCC"]:
            records.append({
                "benchmark": bname,
                "method": m,
                "T_base": r_base[m]["selected_temp"],
                "T_replicated": r_rep[m]["selected_temp"],
                "abs_delta_T": abs(r_rep[m]["selected_temp"] - r_base[m]["selected_temp"]),
                "c_ref_base_pct": r_base[m]["c_ref_pct"],
                "c_ref_rep_pct": r_rep[m]["c_ref_pct"],
                "att_ess_base_pct": r_base[m]["att_ess_pct"],
                "att_ess_rep_pct": r_rep[m]["att_ess_pct"],
                "conv_ess_base_pct": r_base[m]["conv_ess_pct"],
                "conv_ess_rep_pct": r_rep[m]["conv_ess_pct"],
            })
    return pd.DataFrame(records)


def check_clipped_non_monotonicity() -> dict:
    """Part D: Investigate whether clip_cap=20.0 can break monotonicity of C_ref(T)."""
    rng = np.random.default_rng(123)
    worst_drop = 0.0
    worst_case = None
    # Search across synthetic sharp/heavy-tailed distributions with clip_cap=20.0
    t_grid = np.geomspace(1e-3, 20.0, 400)
    for trial in range(100):
        n = 200
        # 2 to 10 near-zero outliers + heavy gap to rest
        k_out = int(rng.integers(2, 12))
        gap = float(rng.uniform(0.5, 8.0))
        eps_spread = float(rng.uniform(0.01, 0.3))
        f0 = np.concatenate([rng.uniform(0.0, eps_spread, k_out), rng.uniform(gap, gap + 1.0, n - k_out)])
        f0 -= f0.min()
        e_vals = []
        for t in t_grid:
            w = otr._class_weights_from_temp(f0, float(t), clip_cap=20.0)
            e_vals.append(float((w.sum() ** 2) / ((w ** 2).sum() * n)))
        diffs = np.diff(e_vals)
        min_diff = float(diffs.min())
        if min_diff < worst_drop:
            worst_drop = min_diff
            idx = int(np.argmin(diffs))
            worst_case = {
                "trial": trial,
                "k_out": k_out,
                "gap": round(gap, 4),
                "t_before": float(t_grid[idx]),
                "t_after": float(t_grid[idx + 1]),
                "e_before": float(e_vals[idx]),
                "e_after": float(e_vals[idx + 1]),
                "drop": min_diff,
            }
    return {
        "clip_cap": 20.0,
        "non_monotone_counterexample_found": bool(worst_drop < -1e-6),
        "worst_drop": float(worst_drop),
        "worst_case": worst_case,
    }


def main():
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    benchmarks = load_real_benchmarks()

    print("=== Score Recovery Verification ===")
    for bname, data in benchmarks.items():
        print(f"  {bname}: N={len(data['y'])}, K={len(np.unique(data['y']))}, verif={data['verification']}")

    # Part A: Real benchmarks across tau in {0.20, 0.30, 0.43, 0.60}
    real_rows = []
    pair_rows = []
    for bname, data in benchmarks.items():
        for tau in [0.20, 0.30, 0.43, 0.60]:
            rows, probs = evaluate_four_samplers(
                data["f_star"], data["y"], tau=tau, is_conflict=data["is_conflict"], clip_cap=20.0
            )
            for mname, r in rows.items():
                real_rows.append({"benchmark": bname, **r})
            pairs = [
                ("RCC", "Global_Matched"),
                ("RCC", "Per_Class"),
                ("Global_Matched", "Per_Class"),
                ("RCC", "Global_Nominal"),
            ]
            for a, b in pairs:
                pm = pairwise_prob_metrics(probs[a], probs[b])
                pair_rows.append({
                    "benchmark": bname,
                    "tau": tau,
                    "pair": f"{a}_vs_{b}",
                    "delta_T": rows[a]["selected_temp"] - rows[b]["selected_temp"],
                    "delta_occ": rows[a]["expected_occupancy"] - rows[b]["expected_occupancy"],
                    "delta_conflict_mass_pct": rows[a]["conflict_mass_pct"] - rows[b]["conflict_mass_pct"],
                    **pm,
                })

    df_real = pd.DataFrame(real_rows)
    df_pair = pd.DataFrame(pair_rows)
    df_sweeps = run_controlled_sweeps()
    df_rep = run_replication_audit(benchmarks)
    mono_info = check_clipped_non_monotonicity()

    df_real.to_csv(EVIDENCE / "p0_rcc_real_benchmarks.csv", index=False)
    df_pair.to_csv(EVIDENCE / "p0_rcc_pairwise_diff.csv", index=False)
    df_sweeps.to_csv(EVIDENCE / "p0_rcc_controlled_sweeps.csv", index=False)
    df_rep.to_csv(EVIDENCE / "p0_rcc_replication_audit.csv", index=False)

    print("\n=== REAL BENCHMARKS AT tau=0.43 ===")
    cols_show = [
        "benchmark", "method", "conv_ess_pct", "att_ess_pct", "c_ref_pct",
        "e_y_min_pct", "e_y_max_pct", "e_y_std_pct", "conflict_mass_pct",
        "expected_occupancy", "selected_temp", "target_reached",
    ]
    print(df_real[df_real["tau"] == 0.43][cols_show].to_string(index=False))

    print("\n=== PAIRWISE PROBABILITY DIFFERENCES ON REAL BENCHMARKS (ALL TAUS) ===")
    p_cols = ["benchmark", "tau", "pair", "delta_T", "tv_dist", "max_rel_diff", "pearson_r", "delta_occ", "delta_conflict_mass_pct"]
    print(df_pair[df_pair["pair"] != "RCC_vs_Global_Nominal"][p_cols].to_string(index=False))

    print("\n=== CONTROLLED SWEEPS AT 8x AND 16x (tau=0.43) ===")
    s_cols = [
        "regime", "allocation", "T_matched", "T_rcc", "delta_T_rcc_vs_matched",
        "matched_c_ref_pct", "rcc_att_ess_pct", "tv_rcc_vs_matched", "tv_rcc_vs_perclass", "max_rel_rcc_vs_matched",
    ]
    print(df_sweeps[df_sweeps["allocation"].isin(["8x_severe", "16x_extreme"])][s_cols].to_string(index=False))

    print("\n=== REPLICATION INVARIANCE AUDIT ON REAL SCORES ===")
    print(df_rep[["benchmark", "method", "T_base", "T_replicated", "abs_delta_T", "c_ref_base_pct", "c_ref_rep_pct", "att_ess_base_pct", "att_ess_rep_pct"]].to_string(index=False))

    print("\n=== CLIPPED MONOTONICITY CHECK ===")
    print(json.dumps(mono_info, indent=2))

    # Gate 2 summary JSON
    real_rcc_gm = df_pair[df_pair["pair"] == "RCC_vs_Global_Matched"]
    real_rcc_pc = df_pair[df_pair["pair"] == "RCC_vs_Per_Class"]
    summary = {
        "recovery_verification": {k: v["verification"] for k, v in benchmarks.items()},
        "real_benchmarks_max_tv_rcc_vs_matched": float(real_rcc_gm["tv_dist"].max()),
        "real_benchmarks_tau043_tv_rcc_vs_matched": {
            r["benchmark"]: float(r["tv_dist"])
            for _, r in real_rcc_gm[real_rcc_gm["tau"] == 0.43].iterrows()
        },
        "real_benchmarks_tau043_tv_rcc_vs_perclass": {
            r["benchmark"]: float(r["tv_dist"])
            for _, r in real_rcc_pc[real_rcc_pc["tau"] == 0.43].iterrows()
        },
        "real_benchmarks_all_rcc_monotone": bool(df_real[df_real["method"] == "RCC"]["is_monotone"].all()),
        "controlled_sweeps_max_tv_rcc_vs_matched_by_regime": {
            reg: float(part["tv_rcc_vs_matched"].max())
            for reg, part in df_sweeps.groupby("regime")
        },
        "replication_max_abs_delta_T": {
            m: float(part["abs_delta_T"].max())
            for m, part in df_rep.groupby("method")
        },
        "clipped_monotonicity_search": mono_info,
    }
    (EVIDENCE / "p0_rcc_gate2_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
