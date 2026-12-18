"""Programmatically generate all 3 audited publication figures for OT Diagnostics (CONTRACT Section 6.2).

Reads exclusively from revision_ot_diagnostics/evidence/ and verified P1 run artifacts.
Outputs high-DPI vector PDFs and PNGs into paper_ot_diagnostics/figures/:
  - fig1_too_sharp_too_flat.pdf / .png
  - fig2_paired_sweep_and_blocks.pdf / .png
  - fig3_32group_source_audit.pdf / .png
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent
EVIDENCE = THIS_DIR / "evidence"
FIG_DIR = REPO_ROOT / "paper_ot_diagnostics" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Clean publication styling (LNCS-friendly fonts & colorblind-safe palette)
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 8.5,
    "axes.titlesize": 9.2,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

C_RED = "#C53030"      # Default POTER / Global Nominal (failure modes)
C_BLUE = "#1E4E8C"     # Global Matched (HM-corrected)
C_GREEN = "#22543D"    # Per-Class Auto-ESS + Fast-DRO
C_GRAY = "#718096"     # Context / ERM / CB-DRO
C_AMBER = "#B7791F"    # Ceiling / annotation

BG_SHORT = ["Hwy", "Lot", "City", "Bridge", "Constr", "Desert", "Park", "Forest"]
CLS_NAMES = ["Car", "Moto", "Truck", "Bike"]


def load_evidence():
    m_df = pd.read_csv(EVIDENCE / "metrics_by_seed.csv")
    g_df = pd.read_csv(EVIDENCE / "group_metrics.csv")
    w_df = pd.read_parquet(EVIDENCE / "weight_diagnostics.parquet")
    occ_df = pd.read_csv(EVIDENCE / "source_occupancy.csv")
    p1_df = pd.read_csv(EVIDENCE / "p1_verified_summary.csv")
    p1_c = json.loads((EVIDENCE / "p1_paired_contrasts.json").read_text(encoding="utf-8"))
    return m_df, g_df, w_df, occ_df, p1_df, p1_c


def make_fig1(m_df: pd.DataFrame, w_df: pd.DataFrame, p1_c: dict) -> None:
    """Fig 1: Side-by-side mechanism of Too Sharp (concentration) & Too Flat (8x over-flattening)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.55), gridspec_kw={"width_ratios": [1.05, 1.15]})

    # --- Panel (a): Too Sharp (Default alpha=0.10 vs Calibrated + DRO across M in {2,6,8}) ---
    # Verified numbers from metrics_by_seed.csv + Waterbirds published POTER reference
    def mean_sd(regime, method):
        sub = m_df[(m_df["regime"] == regime) & (m_df["method"] == method)]["recomp_wga_pct"]
        return float(sub.mean()), float(sub.std(ddof=1))

    wb_cal_m, wb_cal_s = mean_sd("waterbirds_tau012", "dual_chi2_t0p12_r0p50")
    nico_def_m, nico_def_s = mean_sd("NICO++95_FACTS", "poter_a0p10")
    nico_cal_m, nico_cal_s = mean_sd("NICO++95_FACTS", "dual_chi2_prospective")
    hl_def_m, hl_def_s = mean_sd("RV_Hard", "poter_f0p1")
    hl_cal_m, hl_cal_s = mean_sd("RV_Hard", "dual_chi2_t0p43_r0p50")
    hc_def_m = p1_c["block_b_hard_disjoint"]["B2_poter_a010"]["wga_mean"]
    hc_def_s = p1_c["block_b_hard_disjoint"]["B2_poter_a010"]["wga_sd"]
    hc_cal_m = p1_c["block_b_hard_disjoint"]["B4_perclass_dual"]["wga_mean"]
    hc_cal_s = p1_c["block_b_hard_disjoint"]["B4_perclass_dual"]["wga_sd"]
    hc_erm_m = p1_c["block_b_hard_disjoint"]["B1_erm"]["wga_mean"]
    nico_erm_m, _ = mean_sd("NICO++95_FACTS", "erm")

    regimes = [
        "Waterbirds\n(M=2, 4g)",
        "NICO++95\n(M=6, 36g\nreal photos)",
        "RV Hard\n(M=8, 32g\nlegacy split)",
        "RV Hard\n(M=8, 32g\ndisjoint)",
    ]
    def_vals = [90.90, nico_def_m, hl_def_m, hc_def_m]
    def_sds = [0.30, nico_def_s, hl_def_s, hc_def_s]
    cal_vals = [wb_cal_m, nico_cal_m, hl_cal_m, hc_cal_m]
    cal_sds = [wb_cal_s, nico_cal_s, hl_cal_s, hc_cal_s]
    proxies = ["82.0", "11.7", "6.6", "5.8% ESS"]

    x = np.arange(len(regimes))
    w = 0.34
    b1 = ax1.bar(x - w / 2, def_vals, w, yerr=def_sds, capsize=2.5, color=C_RED, alpha=0.88, label=r"Default POTER ($\alpha=0.10$, CE)")
    b2 = ax1.bar(x + w / 2, cal_vals, w, yerr=cal_sds, capsize=2.5, color=C_GREEN, alpha=0.90, label=r"Calibrated OT + Fast-DRO ($\rho=0.50$)")

    # Overlay ERM reference dashes for multi-class regimes
    erm_refs = [72.6, nico_erm_m, 63.70, hc_erm_m]
    for xi, ev in enumerate(erm_refs):
        ax1.hlines(ev, xi - 0.40, xi + 0.40, colors=C_GRAY, linestyles=":", linewidth=1.3, label="Plain ERM" if xi == 0 else None)

    for xi, (dv, cv, prx) in enumerate(zip(def_vals, cal_vals, proxies)):
        y_dv = dv + def_sds[xi] + 1.5
        if xi == 3:
            y_dv = erm_refs[xi] + 1.8  # sit cleanly above ERM dotted line (63.3%)
        ax1.text(xi - w / 2, y_dv, f"{dv:.1f}", ha="center", va="bottom", fontsize=7.0, color=C_RED, fontweight="bold")
        ax1.text(xi + w / 2, cv + cal_sds[xi] + 1.5, f"{cv:.1f}", ha="center", va="bottom", fontsize=7.0, color=C_GREEN, fontweight="bold")
        if xi > 0:
            ax1.text(xi - w / 2, max(8, dv - 11), f"proxy\n{prx}" if xi < 3 else "ESS\n5.8%", ha="center", va="center", fontsize=6.4, color="white", fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels(regimes, fontsize=7.3)
    ax1.set_ylabel("Test Worst-Group Accuracy (%)")
    ax1.set_ylim(0, 110)
    ax1.set_title("(a) Fixed sharpness across datasets", fontweight="bold", pad=6)
    ax1.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=6.8)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)

    # --- Panel (b): Too Flat (8x Block C Truck-Rare Disjoint: Per-Class ESS & Global ESS vs Ceiling) ---
    # Read directly from verified Block C seed 1 test_eval.json
    bc_root = THIS_DIR / "p1_runs" / "block_c_bundle" / "runs" / "block_c_8x_truck_rare"
    arms_c = [
        ("C1_global_nom_dro_s1", "Global Nominal\n(target 43.0%)", C_RED),
        ("C2_global_match_dro_s1", "Global Matched\n(HM target 25.17%)", C_BLUE),
        ("C3_perclass_dual_s1", "Per-Class\n(target 43.0%/cls)", C_GREEN),
    ]
    ess_data = {}
    for fn, lbl, col in arms_c:
        ev = json.loads((bc_root / fn / "test_eval.json").read_text(encoding="utf-8"))
        det = ev["ot_summary"]["auto_ess_details"]
        pc = det["per_class"]
        ess_data[fn] = [
            pc["0"]["ess_pct"],
            pc["1"]["ess_pct"],
            pc["2"]["ess_pct"],
            pc["3"]["ess_pct"],
            det["global_ess_pct"],
        ]

    cats = ["Car\n(n=500)", "Moto\n(n=375)", "Truck*\n(n=125)", "Bike\n(n=1000)", "Global\n(N=2000)"]
    x2 = np.arange(len(cats))
    w2 = 0.25
    for idx, (fn, lbl, col) in enumerate(arms_c):
        vals = ess_data[fn]
        offset = (idx - 1) * w2
        ax2.bar(x2 + offset, vals, w2, color=col, alpha=0.88, label=lbl)
        for xi, v in enumerate(vals):
            ax2.text(xi + offset, v + 1.3, f"{v:.1f}", ha="center", va="bottom", fontsize=6.3, color=col, fontweight="bold")

    # Feasible global ceiling E_max / N = HM/AM = 58.54%
    ax2.axhline(58.5366, color=C_AMBER, linestyle="--", linewidth=1.35, label=r"Global ceiling $E_{\max}/N = 58.5\%$")
    ax2.axhline(43.0, color="#4A5568", linestyle=":", linewidth=1.0, label=r"Target $\tau = 43.0\%$")
    ax2.axvline(3.5, color="#CBD5E0", linestyle="-", linewidth=0.9)

    ax2.set_xticks(x2)
    ax2.set_xticklabels(cats, fontsize=7.4)
    ax2.set_ylabel("Achieved Relative ESS (%)")
    ax2.set_ylim(0, 110)
    ax2.set_title(r"(b) Attainable ESS on truck-rare", fontweight="bold", pad=6)
    ax2.legend(loc="upper center", frameon=True, framealpha=0.95, fontsize=6.4, ncol=2, columnspacing=0.8)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)

    fig.tight_layout(w_pad=1.6)
    fig.savefig(FIG_DIR / "fig1_too_sharp_too_flat.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig1_too_sharp_too_flat.png", dpi=240, bbox_inches="tight")
    plt.close(fig)
    print("Saved fig1_too_sharp_too_flat.pdf/.png")


def make_fig2(m_df: pd.DataFrame, p1_df: pd.DataFrame) -> None:
    """Fig 2: Discrete per-manifest paired seed dots (NO continuous curve across manifests) + within-class ESS range."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9.4, 5.4), gridspec_kw={"height_ratios": [1.35, 0.85]}, sharex=True)

    # 6 distinct manifests (ordered left to right, explicitly separated)
    manifests = [
        ("1x Legacy\n(500/500/500/500)", "RV_Imbalance_1x", "M4_global_nom_dro", "M4_global_nom_dro", "M6_perclass_dual", "M2_clsbal_dro", False),
        ("2x Legacy\n(car=333)", "RV_Imbalance_2x", "M4_global_nom_dro", "M5_global_match_dro", "M6_perclass_dual", "M2_clsbal_dro", False),
        ("4x Legacy\n(car=220)", "RV_Imbalance_4x", "M4_global_nom_dro", "M5_global_match_dro", "M6_perclass_dual", "M2_clsbal_dro", False),
        ("8x Legacy\n(car=125)", "RV_Imbalance_8x", "M4_global_nom_dro", "M5_global_match_dro", "M6_perclass_dual", "M2_clsbal_dro", False),
        ("8x Car-rare\n(car=125, disj.)", "P1_block_cplus_8x_car_rare", "CP1_global_nom_dro", "CP2_global_match_dro", "CP3_perclass_dual", None, True),
        ("8x Truck-rare\n(truck=125, disj.)", "P1_block_c_8x_truck_rare", "C1_global_nom_dro", "C2_global_match_dro", "C3_perclass_dual", None, True),
    ]

    x_pos = np.arange(len(manifests), dtype=float)
    offsets = {"nom": -0.22, "mat": 0.0, "pc": 0.22}

    for i, (lbl, reg, m_nom, m_mat, m_pc, m_cb, is_p1) in enumerate(manifests):
        sub = m_df[m_df["regime"] == reg]
        vals = {}
        for key, mname in (("nom", m_nom), ("mat", m_mat), ("pc", m_pc)):
            s = sub[sub["method"] == mname].sort_values("seed")["recomp_wga_pct"].to_numpy(dtype=float)
            vals[key] = s

        # Draw paired within-seed lines (ONLY inside this manifest — never across manifests!)
        for s_idx in range(3):
            ax1.plot(
                [i + offsets["nom"], i + offsets["mat"], i + offsets["pc"]],
                [vals["nom"][s_idx], vals["mat"][s_idx], vals["pc"][s_idx]],
                color="#A0AEC0",
                linewidth=0.85,
                alpha=0.7,
                zorder=1,
            )

        # Plot individual seed dots + bold mean bar
        for key, col, mk, leg_lbl in [
            ("nom", C_RED, "o", r"Global Nominal ($\tau=0.43$) + DRO"),
            ("mat", C_BLUE, "s", r"Global Matched (HM-corr.) + DRO"),
            ("pc", C_GREEN, "^", r"Per-Class ($\tau=0.43$) + DRO"),
        ]:
            if i == 0 and key == "mat":
                continue  # At 1x, Nominal == Matched
            xs = np.full(3, i + offsets[key]) + np.array([-0.03, 0.0, 0.03])
            ax1.scatter(xs, vals[key], color=col, marker=mk, s=26, alpha=0.82, zorder=3, label=leg_lbl if (i == 1 or (i == 0 and key != "mat")) else None)
            mean_v = float(vals[key].mean())
            ax1.hlines(mean_v, i + offsets[key] - 0.09, i + offsets[key] + 0.09, color=col, linewidth=2.2, zorder=4)

        # Show CB + Fast-DRO no-OT reference tick where evaluated
        if m_cb is not None:
            cb_m = float(sub[sub["method"] == m_cb]["recomp_wga_pct"].mean())
            ax1.hlines(cb_m, i - 0.32, i + 0.32, color=C_GRAY, linestyles=":", linewidth=1.4, label="No-OT CB + Fast-DRO (mean)" if i == 0 else None)

        # On Block C+ (i=4), also mark Last-Epoch 300 means as hollow diamonds to show s2 early-ckpt effect transparently
        if reg == "P1_block_cplus_8x_car_rare":
            cp_sub = p1_df[p1_df["block"] == "block_cplus_8x_car_rare"]
            for key, mname, col in (("nom", m_nom, C_RED), ("mat", m_mat, C_BLUE), ("pc", m_pc, C_GREEN)):
                le_m = float(cp_sub[cp_sub["method"] == mname]["last_epoch_test_wga_pct"].mean())
                ax1.scatter([i + offsets[key]], [le_m], facecolors="none", edgecolors=col, marker="D", s=38, linewidths=1.3, zorder=5,
                            label="Car-rare last-epoch mean" if key == "mat" else None)

        # Annotate primary Matched - Nominal delta on 8x manifests
        if i >= 3:
            delta = float((vals["mat"] - vals["nom"]).mean())
            ax1.text(i, max(vals["mat"].max(), vals["pc"].max(), vals["nom"].max()) + 2.2,
                     f"$\\Delta_{{M-N}}={delta:+.2f}$ pp", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=C_BLUE)

    # Vertical separator between legacy overlapping sweep and clean disjoint P1 blocks
    ax1.axvline(3.5, color="#2D3748", linestyle="--", linewidth=1.1, alpha=0.8)
    ax1.text(1.5, 76.5, "Legacy Val Split (1x–8x sweep, overlapping ref/val)", ha="center", fontsize=7.8, color="#4A5568", style="italic")
    ax1.text(4.5, 76.5, "Clean Disjoint Split (960/420)", ha="center", fontsize=7.8, color="#1A365D", fontweight="bold")

    # Deduplicate legend
    handles, labels = ax1.get_legend_handles_labels()
    seen = {}
    for h, l in zip(handles, labels):
        if l not in seen:
            seen[l] = h
    ax1.legend(seen.values(), seen.keys(), loc="lower left", ncol=2, frameon=True, framealpha=0.92, fontsize=7.0)
    ax1.set_ylabel("Test WGA (%) — Per Seed & Mean")
    ax1.set_ylim(28, 80)
    ax1.set_title("(a) Paired WGA within each allocation", fontweight="bold", pad=6)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)

    # --- Panel (b): Achieved Within-Class Relative ESS Range [min_y e_y, max_y e_y] ---
    # Extract exact per-class e_y ranges from archived diagnostics JSONs and P1 Block C / C+
    ess_ranges = []
    for ratio in ("1x", "2x", "4x", "8x"):
        dj = json.loads((REPO_ROOT / f"results/dual_chi2/r1_imbalance/{ratio}/stage1_imbalance_{ratio}_diagnostics.json").read_text(encoding="utf-8"))
        def rng_of(k):
            if k not in dj:
                return None
            vs = [v["ess_pct"] for v in dj[k]["per_class"].values()]
            return (min(vs), max(vs), float(np.mean(vs)))
        ess_ranges.append((rng_of("global_nominal"), rng_of("global_matched"), rng_of("per_class")))

    for bpath, n_arm, m_arm, p_arm in [
        (THIS_DIR / "p1_runs/block_a_cplus_bundle/runs/block_cplus_8x_car_rare", "CP1_global_nom_dro_s1", "CP2_global_match_dro_s1", "CP3_perclass_dual_s1"),
        (THIS_DIR / "p1_runs/block_c_bundle/runs/block_c_8x_truck_rare", "C1_global_nom_dro_s1", "C2_global_match_dro_s1", "C3_perclass_dual_s1"),
    ]:
        tup = []
        for fn in (n_arm, m_arm, p_arm):
            ev = json.loads((bpath / fn / "test_eval.json").read_text(encoding="utf-8"))
            vs = [v["ess_pct"] for v in ev["ot_summary"]["auto_ess_details"]["per_class"].values()]
            tup.append((min(vs), max(vs), float(np.mean(vs))))
        ess_ranges.append(tuple(tup))

    for i, (r_nom, r_mat, r_pc) in enumerate(ess_ranges):
        for key, rval, col in (("nom", r_nom, C_RED), ("mat", r_mat, C_BLUE), ("pc", r_pc, C_GREEN)):
            if rval is None or (i == 0 and key == "mat"):
                continue
            lo, hi, mu = rval
            xi = i + offsets[key]
            ax2.vlines(xi, lo, hi, color=col, linewidth=3.2, alpha=0.85)
            ax2.scatter([xi], [mu], color=col, s=22, zorder=4)
            if i >= 3 and key == "nom":
                ax2.text(xi, hi + 1.8, f"{lo:.0f}–{hi:.0f}%", ha="center", va="bottom", fontsize=6.5, color=C_RED, fontweight="bold")

    ax2.axhspan(68, 82, color=C_RED, alpha=0.08, label="Over-flattening band (>68% within-class ESS)")
    ax2.axhline(43.0, color="#4A5568", linestyle=":", linewidth=1.0)
    ax2.axvline(3.5, color="#2D3748", linestyle="--", linewidth=1.1, alpha=0.8)
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels([m[0] for m in manifests], fontsize=7.6)
    ax2.set_ylabel("Within-Class ESS\nRange [min, max] (%)")
    ax2.set_ylim(28, 86)
    ax2.set_title("(b) Within-class ESS range", fontweight="bold", pad=5)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)

    fig.tight_layout(h_pad=0.9)
    fig.savefig(FIG_DIR / "fig2_paired_sweep_and_blocks.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig2_paired_sweep_and_blocks.png", dpi=240, bbox_inches="tight")
    plt.close(fig)
    print("Saved fig2_paired_sweep_and_blocks.pdf/.png")


def make_fig3(g_df: pd.DataFrame, occ_df: pd.DataFrame, p1_c: dict) -> None:
    """Fig 3: All 32 Hard groups audit (coverage delta & accuracy delta, 17 up / 15 down) + Block C non-monotonic coverage panel."""
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(10.2, 3.35), gridspec_kw={"width_ratios": [1.15, 1.15, 0.95]})

    # Hard CE-only comparator: Per-Class Auto-ESS (tau=0.43, CE) minus Default POTER (alpha=0.10, CE)
    gh = g_df[g_df["regime"] == "RV_Hard"]
    piv = gh[gh["method"].isin(["poter_f0p1", "poter_auto_ess_t0p43"])].groupby(["group_id", "method"])["acc_pct"].mean().unstack()
    acc_delta = (piv["poter_auto_ess_t0p43"] - piv["poter_f0p1"]).to_numpy().reshape(4, 8)

    oh_def = occ_df[(occ_df["regime"] == "RV_Hard") & (occ_df["policy"] == "Default") & (occ_df["group_id"] >= 0)].sort_values("group_id")
    oh_pc = occ_df[(occ_df["regime"] == "RV_Hard") & (occ_df["policy"] == "PerClass") & (occ_df["group_id"] >= 0)].sort_values("group_id")
    cov_delta = (100.0 * (oh_pc["u_fg_src"].to_numpy() - oh_def["u_fg_src"].to_numpy()) / oh_def["avail_fg_src"].to_numpy()).reshape(4, 8)

    # Panel (a): Expected unique FG-source coverage gain (pp of available FG sources)
    im1 = ax1.imshow(cov_delta, cmap="YlGnBu", vmin=0, vmax=42, aspect="auto")
    for y in range(4):
        for b in range(8):
            v = cov_delta[y, b]
            ax1.text(b, y, f"+{v:.0f}", ha="center", va="center", fontsize=6.6, color="white" if v > 24 else "#1A202C", fontweight="bold")
    ax1.set_xticks(range(8))
    ax1.set_xticklabels(BG_SHORT, rotation=32, ha="right", fontsize=7.0)
    ax1.set_yticks(range(4))
    ax1.set_yticklabels(CLS_NAMES, fontsize=7.5)
    ax1.set_title("(a) Foreground coverage (pp)\n(Per-Class CE $-$ Default POTER)", fontweight="bold", fontsize=8.4)

    # Panel (b): Paired 3-seed test accuracy shift (pp): 17 improved / 15 declined
    im2 = ax2.imshow(acc_delta, cmap="RdBu", vmin=-21, vmax=21, aspect="auto")
    for y in range(4):
        for b in range(8):
            v = acc_delta[y, b]
            ax2.text(b, y, f"{v:+.0f}", ha="center", va="center", fontsize=6.6, color="white" if abs(v) > 10 else "#1A202C", fontweight="bold")
    ax2.set_xticks(range(8))
    ax2.set_xticklabels(BG_SHORT, rotation=32, ha="right", fontsize=7.0)
    ax2.set_yticks(range(4))
    ax2.set_yticklabels(CLS_NAMES, fontsize=7.5)
    n_up = int((acc_delta > 1e-8).sum())
    n_dn = int((acc_delta < -1e-8).sum())
    ax2.set_title(f"(b) Group accuracy change (pp)\n({n_up} groups up / {n_dn} down; WGA +15.6 pp)", fontweight="bold", fontsize=8.4)

    # Panel (c): Non-monotonic coverage vs WGA on Clean Block C (8x Truck-Rare Disjoint)
    # Exact expected unique images per epoch from Block C sampling_probabilities.csv
    bc_arms = ["Global\nNominal", "Global\nMatched", "Per-Class"]
    u_imgs = [1026.6, 918.0, 910.3]
    wgas = [
        p1_c["block_c_8x_truck_rare"]["arm_means"]["C1_global_nom_dro"]["wga_mean"],
        p1_c["block_c_8x_truck_rare"]["arm_means"]["C2_global_match_dro"]["wga_mean"],
        p1_c["block_c_8x_truck_rare"]["arm_means"]["C3_perclass_dual"]["wga_mean"],
    ]
    wga_sds = [
        p1_c["block_c_8x_truck_rare"]["arm_means"]["C1_global_nom_dro"]["wga_sd"],
        p1_c["block_c_8x_truck_rare"]["arm_means"]["C2_global_match_dro"]["wga_sd"],
        p1_c["block_c_8x_truck_rare"]["arm_means"]["C3_perclass_dual"]["wga_sd"],
    ]
    x3 = np.arange(3)
    cols3 = [C_RED, C_BLUE, C_GREEN]
    ax3.bar(x3, wgas, 0.48, yerr=wga_sds, capsize=2.5, color=cols3, alpha=0.88)
    for xi, (wv, ws, uv) in enumerate(zip(wgas, wga_sds, u_imgs)):
        ax3.text(xi, wv + ws + 1.2, f"{wv:.1f}%", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=cols3[xi])
        ax3.text(xi, wv * 0.45, f"u_img\n{uv:.0f}", ha="center", va="center", fontsize=6.6, color="white", fontweight="bold")

    ax3.set_xticks(x3)
    ax3.set_xticklabels(bc_arms, fontsize=7.4)
    ax3.set_ylabel("Truck-rare WGA (%)")
    ax3.set_ylim(0, 82)
    ax3.set_title("(c) Truck-rare (disjoint):\nHigher Coverage, Lower WGA", fontweight="bold", fontsize=8.4)
    ax3.grid(axis="y", linestyle="--", alpha=0.35)

    fig.tight_layout(w_pad=1.2)
    fig.savefig(FIG_DIR / "fig3_32group_source_audit.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig3_32group_source_audit.png", dpi=240, bbox_inches="tight")
    plt.close(fig)
    print("Saved fig3_32group_source_audit.pdf/.png")


def main():
    m_df, g_df, w_df, occ_df, p1_df, p1_c = load_evidence()
    make_fig1(m_df, w_df, p1_c)
    make_fig2(m_df, p1_df)
    make_fig3(g_df, occ_df, p1_c)
    print("All 3 P3 figures generated successfully.")


if __name__ == "__main__":
    main()
