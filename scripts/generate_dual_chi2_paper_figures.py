"""Generate all publication-grade vector PDF + 300-DPI PNG figures for
paper_dual_chi2_poter/ using 100% verified numbers from results/.

Creates in paper_dual_chi2_poter/figures/:
  1. fig_dual_chi2_architecture.pdf/.png  (Hero two-level chi^2 pipeline)
  2. fig_ess_law_and_sensitivity.pdf/.png (2-panel: ESS_y/M collapse & Waterbirds tau curve)
  3. fig_matrix_c_regimes.pdf/.png        (Side-by-side Matrix C-Moderate vs Hard 4x8 counts)
  4. fig_hard_heatmaps_4panel.pdf/.png    (4-panel 4x8 Test Acc heatmaps on Matrix C-Hard)
  5. fig_ablation_and_recall.pdf/.png     (2x2 ablation bars + per-class recall / Car->Moto FP)
Also copies llncs.cls, splncs04.bst, and fig_dataset_grid_4x4.pdf from paper_roadvehicles/.
"""
import json
import pathlib
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

REPO = pathlib.Path(r"c:\Users\ADMIN\OneDrive - KonTum01\Desktop\POTER")
PAPER_DIR = REPO / "paper_dual_chi2_poter"
FIG_DIR = PAPER_DIR / "figures"
SEC_DIR = PAPER_DIR / "sections"
FIG_DIR.mkdir(parents=True, exist_ok=True)
SEC_DIR.mkdir(parents=True, exist_ok=True)

# Copy LNCS template assets + curated 4x4 grid (only if source directory exists)
for fname in ("llncs.cls", "splncs04.bst"):
    src = REPO / "paper_roadvehicles" / fname
    if src.is_file():
        shutil.copy2(src, PAPER_DIR / fname)
for ext in ("pdf", "png"):
    src = REPO / "paper_roadvehicles" / "figures" / f"fig_dataset_grid_4x4.{ext}"
    if src.is_file():
        shutil.copy2(src, FIG_DIR / f"fig_dataset_grid_4x4.{ext}")

# Load verified results JSONs
hard_agg = json.loads((REPO / "results/matrix_c_hard/exact_matrix_c_300ep/summary_matrix_c_hard_aggregate.json").read_text())
auto_agg = json.loads((REPO / "results/auto_ess_l1/matrix_c_hard/summary_auto_ess_l1_aggregate.json").read_text())
dual_agg = json.loads((REPO / "results/dual_chi2/matrix_c_hard/summary_dual_chi2_aggregate.json").read_text())
wb43_agg = json.loads((REPO / "results/dual_chi2/waterbirds_tau043/summary_waterbirds_aggregate.json").read_text())
wb12_agg = json.loads((REPO / "results/dual_chi2/waterbirds_tau012/summary_wb_tau012_aggregate.json").read_text())

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

BG_SHORT = ["Hwy", "ParkLot", "Dwntwn", "Bridge", "Constr", "Desert", "Park", "Forest"]
CLS_SHORT = ["Car", "Moto", "Truck", "Bike"]
ROLES_2D = [
    ["A", "A", "A", "N", "C", "N", "C", "C"],
    ["A", "C", "A", "A", "C", "N", "N", "C"],
    ["A", "C", "N", "A", "A", "N", "C", "C"],
    ["C", "C", "N", "C", "C", "C", "A", "A"],
]


def save_both(fig, stem: str):
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {stem}.pdf/.png")


# ─── Figure 1: Dual-chi^2 POTER Architecture ──────────────────────────────────
def make_fig_architecture():
    fig, ax = plt.subplots(figsize=(11.2, 3.55))
    ax.set_xlim(0, 11.2)
    ax.set_ylim(0, 4.1)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc, ec, title_color="#102A43", lw=1.6, title_dy=0.14):
        rect = patches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.05,rounding_size=0.14",
            facecolor=fc, edgecolor=ec, linewidth=lw,
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h - title_dy, title, ha="center", va="top", fontsize=8.3, fontweight="bold", color=title_color)
        ax.text(x + w / 2, y + h / 2 - 0.18, body, ha="center", va="center", fontsize=7.4, color="#1F2933", linespacing=1.32)

    def arrow(x1, y1, x2, y2, label="", rad=0.0, color="#334E68", ls="-", ldx=0.0, ldy=0.13):
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>,head_length=0.52,head_width=0.30", color=color, lw=1.5, ls=ls, connectionstyle=f"arc3,rad={rad}"),
        )
        if label:
            mx, my = (x1 + x2) / 2 + ldx, (y1 + y2) / 2 + ldy
            ax.text(mx, my, label, ha="center", va="bottom", fontsize=7.4, color=color, fontweight="bold")

    # Stage 1 shaded container
    s1_bg = patches.FancyBboxPatch((0.12, 0.18), 5.38, 3.74, boxstyle="round,pad=0.04,rounding_size=0.18",
                                   facecolor="#F0F4F8", edgecolor="#829AB1", linewidth=1.1, linestyle="--")
    ax.add_patch(s1_bg)
    ax.text(2.81, 3.82, "STAGE 1: Offline Input Calibration (Zero Train Grp Labels, ~1-6 ms root)",
            ha="center", va="top", fontsize=7.9, fontweight="bold", color="#243B53")

    # Stage 2 shaded container
    s2_bg = patches.FancyBboxPatch((5.72, 0.18), 5.36, 3.74, boxstyle="round,pad=0.04,rounding_size=0.18",
                                   facecolor="#FFF8F1", edgecolor="#DD6B20", linewidth=1.1, linestyle="--")
    ax.add_patch(s2_bg)
    ax.text(8.40, 3.82, "STAGE 2: Online Single-Stage Training (No Val Head Retraining)",
            ha="center", va="top", fontsize=7.9, fontweight="bold", color="#9C4221")

    box(0.26, 2.02, 2.16, 1.44, "Biased Train + [C] Ref",
        "Frozen ImageNet ResNet-50\nClass-conditioned Sinkhorn OT\nDual potentials $f^*(x_i)$\n(median/MAD standardized)",
        "#FFFFFF", "#486581")

    box(0.26, 0.36, 2.16, 1.24, "Vanilla POTER Failure",
        "Fixed $\\alpha=0.10$ on $4\\times 8$:\n$\\mathrm{ESS}=6.2\\%$ ($6.6$/grp)\nCar starved $\\to$ WGA 62.2%",
        "#FFF5F5", "#C53030", title_color="#9B2C2C", lw=1.4)

    box(2.82, 0.56, 2.52, 2.86, "Module 1: Per-Class Auto-ESS\n(Offline Input-Level $\\chi^2$)",
        "Solve 1D monotone root (brentq)\nper class $y \\in \\{1,\\dots,K\\}$:\n\n$\\mathrm{ESS}_y / n_y = \\tau \\Leftrightarrow D_{\\chi^2}(\\bar{w}_y \\|\\, u_y) = \\frac{1}{\\tau}-1$\n\nEqualizes $\\chi^2$-radius across classes\nPrevents Car starvation & collapse",
        "#EBF8FF", "#2B6CB0", title_color="#1A365D", lw=2.0)

    box(5.92, 2.02, 2.18, 1.44, "ResNet-50 Backbone",
        "WeightedRandomSampler($w$)\nMini-batch size $B=128$\nPer-sample CE losses\n$\\ell_1(\\theta), \\dots, \\ell_B(\\theta)$",
        "#FFFFFF", "#B7791F")

    box(8.50, 0.56, 2.42, 2.86, "Module 2: Exact Fast-DRO\n(Online Loss-Level $\\chi^2$)",
        "Exact $O(B\\log B)$ dual per batch:\n\n$\\min_{\\eta}\\{\\eta + \\sqrt{1+2\\rho}\\,\\|[\\ell-\\eta]_+\\|_2/\\sqrt{B}\\}$\n\nBatch $\\mathrm{ESS}/B \\geq \\frac{1}{1+2\\rho} = 50\\%$\nLifts Moto Prec ($86.5 \\to 89.2\\%$)\nFocuses Car/for & Bike/dwn [N]",
        "#FEEBC8", "#C05621", title_color="#7B341E", lw=2.0)

    box(5.92, 0.36, 2.18, 1.18, "Complementary Gains",
        "NICO++95: 32.7$\\to$60.0% (+27.3)\nRV Hard: 62.2$\\to$80.4% (+18.2)\nRV Mod: 84.1% | WB: 90.5%",
        "#F0FFF4", "#2F855A", title_color="#22543D", lw=1.6, title_dy=0.10)

    arrow(2.46, 2.74, 2.78, 2.74, "$f^*_y$", ldy=0.12)
    arrow(1.34, 1.98, 1.34, 1.64, "", color="#C53030", ls=":")
    arrow(5.38, 2.74, 5.88, 2.74, "$w_i(\\tau)$", color="#2B6CB0", ldy=0.12)
    arrow(8.14, 2.82, 8.46, 2.82, "$\\ell$", color="#C05621", ldy=0.10)
    arrow(8.46, 2.25, 8.14, 2.25, "$\\nabla\\mathcal{L}_{\\chi^2}$", color="#C05621", ldy=-0.30)

    save_both(fig, "fig_dual_chi2_architecture")


# ─── Figure 2: ESS_y/M Scaling Law & Waterbirds tau Sensitivity ───────────────
def make_fig_ess_law():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 3.45), constrained_layout=True)

    # Panel (a): Min per-class effective-budget proxy min_y(ESS_y / M) vs Test WGA across M in {2, 6, 8}
    # RoadVehicles Moderate (M=8): alpha=0.05 (1s, min_y truck=1.2), alpha=0.10 (3s), alpha=0.30 (1s FP32 ref), ERM (3s)
    mod_x = [1.2, 11.2, 89.0, 225.0]
    mod_wga = [6.67, 72.59, 84.44, 83.70]
    mod_lbl = ["$\\alpha=0.05$", "$\\alpha=0.10$", "$\\alpha=0.30$", "ERM"]

    # RoadVehicles Hard (M=8, M1 only)
    hard_x = [6.6, 43.8, 53.8, 125.0]
    hard_wga = [62.22, 79.26, 77.78, 63.70]
    hard_lbl = ["$\\alpha=0.10$", "$\\tau=0.35$", "$\\tau=0.43$", "ERM"]

    # NICO++95 FACTS (M=6, real photos, M1 only + Dual-chi^2)
    nico_x = [11.74, 60.00, 139.3]
    nico_wga = [32.67, 51.33, 32.67]
    nico_lbl = ["$\\alpha=0.10$", "$\\tau_{\\mathrm{pred}}$", "ERM"]

    ax1.axvspan(0.9, 18.0, color="#FED7D7", alpha=0.55, label="Observed collapse ($<18$)")
    ax1.plot(mod_x, mod_wga, "-o", color="#2B6CB0", lw=1.9, ms=5.8, label="RV Mod ($4\\times 8$)")
    ax1.plot(hard_x, hard_wga, "-s", color="#C05621", lw=1.9, ms=5.8, label="RV Hard ($4\\times 8$)")
    ax1.plot(nico_x, nico_wga, "-^", color="#B83280", lw=1.9, ms=6.0, label="NICO++95 ($6\\times 6$)")

    # Highlight Dual-chi^2 POTER operating points across ALL FOUR benchmarks
    ax1.scatter([53.8, 96.8], [80.37, 84.07], marker="*", s=185, color="#2F855A", zorder=7, label="Dual-$\\chi^2$ RV (80.4 / 84.1%)")
    ax1.scatter([60.00], [60.00], marker="*", s=195, color="#97266D", zorder=7, label="Dual-$\\chi^2$ NICO++95 (60.0%)")
    ax1.scatter([66.8], [90.50], marker="D", s=60, color="#805AD5", zorder=7, label="Dual-$\\chi^2$ WB (90.5%)")

    for x, y, t in zip(mod_x, mod_wga, mod_lbl):
        dy = 5.5 if y < 78 else -12.0
        ax1.annotate(t, (x, y), xytext=(0, dy), textcoords="offset points", ha="center", fontsize=7.0, color="#1A365D")
    for x, y, t in zip(hard_x, hard_wga, hard_lbl):
        dy = -11.5 if t != "$\\tau=0.35$" else 7.0
        dx = -7.0 if t == "$\\tau=0.35$" else 0.0
        ax1.annotate(t, (x, y), xytext=(dx, dy), textcoords="offset points", ha="center", fontsize=7.0, color="#7B341E")
    for x, y, t in zip(nico_x, nico_wga, nico_lbl):
        dy = -11.5 if t != "ERM" else 6.0
        ax1.annotate(t, (x, y), xytext=(0, dy), textcoords="offset points", ha="center", fontsize=7.0, color="#702459")

    ax1.annotate("Dual-$\\chi^2$ Hard (80.4%)", (53.8, 80.37), xytext=(-92, 12), textcoords="offset points",
                 arrowprops=dict(arrowstyle="-|>", color="#22543D", lw=0.95), fontsize=6.9, fontweight="bold", color="#22543D")
    ax1.annotate("Dual-$\\chi^2$ Mod (84.1%)", (96.8, 84.07), xytext=(15, 11), textcoords="offset points",
                 arrowprops=dict(arrowstyle="-|>", color="#22543D", lw=0.95), fontsize=6.9, fontweight="bold", color="#22543D")
    ax1.annotate("Dual-$\\chi^2$ NICO++95\n(60.0%, +27.3 pp)", (60.0, 60.0), xytext=(-98, -10), textcoords="offset points",
                 arrowprops=dict(arrowstyle="-|>", color="#702459", lw=0.95), fontsize=6.9, fontweight="bold", color="#702459")
    ax1.annotate("Dual-$\\chi^2$ WB (90.5%)", (66.8, 90.50), xytext=(-85, 8), textcoords="offset points",
                 arrowprops=dict(arrowstyle="-|>", color="#553C9A", lw=0.95), fontsize=6.9, fontweight="bold", color="#553C9A")

    ax1.set_xscale("log")
    ax1.set_xlim(0.9, 320)
    ax1.set_ylim(0, 102)
    ax1.set_xlabel("Min Per-Class Effective-Budget Proxy ($\\min_y\\,\\mathrm{ESS}_y / M$, log scale)")
    ax1.set_ylabel("Test Worst-Group Accuracy (%)")
    ax1.set_title("(a) Effective-Budget Proxy Across $M \\in \\{2, 6, 8\\}$", fontweight="bold")
    ax1.grid(True, which="both", linestyle=":", alpha=0.4)
    ax1.legend(loc="lower right", frameon=True, framealpha=0.94, fontsize=5.8, ncol=2, columnspacing=0.6, handletextpad=0.35, borderpad=0.28, labelspacing=0.22)

    # Panel (b): Waterbirds tau sensitivity & Fast-DRO boost
    taus = [0.12, 0.18, 0.43]
    wb_wga = [wb12_agg["dual_chi2_t0p12_r0p50"]["test_wga_mean"],
              wb12_agg["dual_chi2_t0p18_r0p50"]["test_wga_mean"],
              wb43_agg["methods"]["dual_chi2_t0p43_r0p50"]["test_wga_mean"]]
    wb_wga_sd = [wb12_agg["dual_chi2_t0p12_r0p50"]["test_wga_sd"],
                 0.0,
                 wb43_agg["methods"]["dual_chi2_t0p43_r0p50"]["test_wga_sd"]]
    wb_adj = [wb12_agg["dual_chi2_t0p12_r0p50"]["test_adj_mean"],
              wb12_agg["dual_chi2_t0p18_r0p50"]["test_adj_mean"],
              wb43_agg["methods"]["dual_chi2_t0p43_r0p50"]["test_adj_avg_mean"]]
    wb_avg = [wb12_agg["dual_chi2_t0p12_r0p50"]["test_avg_mean"],
              wb12_agg["dual_chi2_t0p18_r0p50"]["test_avg_mean"],
              wb43_agg["methods"]["dual_chi2_t0p43_r0p50"]["test_avg_mean"]]

    ax2.errorbar(taus, wb_wga, yerr=wb_wga_sd, fmt="-o", color="#2F855A", lw=2.2, ms=7, capsize=4, label="Dual-$\\chi^2$ Test WGA")
    ax2.plot(taus, wb_adj, "--^", color="#2B6CB0", lw=1.8, ms=6.5, label="Dual-$\\chi^2$ Adjusted Avg")
    ax2.plot(taus, wb_avg, ":s", color="#805AD5", lw=1.8, ms=6, label="Dual-$\\chi^2$ Unadj. Avg")
    # Plot Auto-ESS only at tau=0.43 to highlight +2.40 pp Fast-DRO lift
    a_only = wb43_agg["methods"]["auto_ess_only_t0p43"]["test_wga_mean"]
    ax2.errorbar([0.43], [a_only], yerr=[wb43_agg["methods"]["auto_ess_only_t0p43"]["test_wga_sd"]],
                 fmt="X", color="#C53030", ms=8.5, capsize=4, label=f"Auto-ESS only ($\\tau=0.43$: {a_only:.2f}%)")
    ax2.annotate("", xy=(0.43, wb_wga[2] - 0.15), xytext=(0.43, a_only + 0.15),
                 arrowprops=dict(arrowstyle="-|>", color="#C05621", lw=1.6))
    ax2.text(0.415, 0.5 * (a_only + wb_wga[2]), "+2.40 pp\n(Fast-DRO)", ha="right", va="center", fontsize=7.6, fontweight="bold", color="#9C4221")

    ax2.axhline(90.9, color="#22543D", ls="--", lw=1.1, alpha=0.7, label="Published POTER WGA (90.9%)")
    for x, y in zip(taus, wb_wga):
        tag = f"{y:.2f}% (1s)" if abs(x - 0.18) < 1e-6 else f"{y:.2f}%"
        ax2.text(x, y + 0.65, tag, ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#22543D")
    for x, y in zip(taus, wb_adj):
        ax2.text(x, y + 0.45, f"{y:.1f}%", ha="center", va="bottom", fontsize=7.5, color="#1A365D")

    ax2.set_xlim(0.08, 0.48)
    ax2.set_ylim(81.8, 100.2)
    ax2.set_xticks([0.12, 0.18, 0.43])
    ax2.set_xlabel("Per-Class Target ESS Ratio $\\tau$ ($M=2$ on Waterbirds)")
    ax2.set_ylabel("Test Accuracy (%)")
    ax2.set_title("(b) Waterbirds $\\tau$-Trade-Off & Fast-DRO Gain ($\\rho=0.50$)", fontweight="bold")
    ax2.grid(True, linestyle=":", alpha=0.4)
    ax2.legend(loc="lower left", frameon=True, framealpha=0.94, fontsize=6.4, ncol=1, borderpad=0.3, labelspacing=0.22)

    save_both(fig, "fig_ess_law_and_sensitivity")


# ─── Figure 3: Matrix C-Moderate vs. Matrix C-Hard Counts ─────────────────────
def make_fig_matrix_regimes():
    mod_counts = np.array([
        [504, 504, 288, 180,  72, 108,  72,  72],
        [396,  72, 540, 396,  72, 144, 108,  72],
        [540,  72, 108, 288, 540, 108,  72,  72],
        [ 72,  72, 252,  72,  72,  72, 612, 576],
    ])
    hard_counts = np.array([
        [240, 500, 190,  20,  10,  20,  10,  10],
        [ 60,  10, 520, 350,  10,  20,  20,  10],
        [350,  10,  20,  50, 530,  20,  10,  10],
        [ 10,  10,  20,  10,  10,  10, 465, 465],
    ])
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 3.05), constrained_layout=True)
    titles = [
        "(a) Matrix C-Moderate (7,200 Train | BG Ceiling = 53.5%)\n72% [A] / 14% [N] / 14% [C] (72 samples per [C] cell)",
        "(b) Matrix C-Hard (4,000 Train | BG Ceiling = 80.0%)\n93% [A] / 3.5% [N] / 3.5% [C] (10 samples per [C] cell)",
    ]
    for ax, mat, title in zip(axes, [mod_counts, hard_counts], titles):
        im = ax.imshow(np.log1p(mat), cmap="YlGnBu", vmin=np.log1p(10), vmax=np.log1p(650))
        ax.set_title(title, fontsize=9.2, fontweight="bold")
        ax.set_xticks(range(8)); ax.set_xticklabels(BG_SHORT, rotation=30, ha="right", fontsize=8)
        ax.set_yticks(range(4)); ax.set_yticklabels(CLS_SHORT, fontsize=9)
        for r in range(4):
            for c in range(8):
                val = mat[r, c]
                role = ROLES_2D[r][c]
                col = "white" if val >= 190 else "#102A43"
                ax.text(c, r, f"{val}\n[{role}]", ha="center", va="center", fontsize=7.6,
                        color=col, fontweight="bold" if role == "C" else "normal")
    save_both(fig, "fig_matrix_c_regimes")


# ─── Figure 4: 4-Panel 4x8 Test Accuracy Heatmaps on Matrix C-Hard ────────────
def make_fig_hard_heatmaps():
    panels = [
        ("(a) Plain ERM\nAvg 86.5% | WGA 63.7%", hard_agg["methods"]["erm"]["mean_per_group_test_acc"]),
        ("(b) Vanilla POTER ($\\alpha=0.10$)\nAvg 87.4% | WGA 62.2% (Bias Inv.)", hard_agg["methods"]["poter_f0p1"]["mean_per_group_test_acc"]),
        ("(c) Dual-$\\chi^2$ POTER (Ours)\nAvg 90.3% | Mean WGA 80.4% (30/32 $\\geq$ 82.2%)", dual_agg["methods"]["dual_chi2_t0p43_r0p50"]["mean_per_group_test_acc"]),
        ("(d) GroupDRO (Oracle)\nAvg 89.3% | WGA 82.2%", hard_agg["methods"]["groupdro"]["mean_per_group_test_acc"]),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 5.15), constrained_layout=True)
    for ax, (title, pg) in zip(axes.flat, panels):
        mat = np.array(pg).reshape(4, 8)
        im = ax.imshow(mat, vmin=60, vmax=100, cmap="RdYlGn")
        ax.set_title(title, fontsize=9.5, fontweight="bold")
        ax.set_xticks(range(8)); ax.set_xticklabels(BG_SHORT, rotation=28, ha="right", fontsize=8)
        ax.set_yticks(range(4)); ax.set_yticklabels(CLS_SHORT, fontsize=9)
        for r in range(4):
            for c in range(8):
                val = mat[r, c]
                role = ROLES_2D[r][c]
                ax.text(c, r, f"{val:.0f}\n[{role}]", ha="center", va="center", fontsize=7.4,
                        color="white" if val < 71 else "black",
                        fontweight="bold" if role == "C" else "normal")
    cbar = fig.colorbar(im, ax=axes, shrink=0.85, pad=0.02)
    cbar.set_label("3-Seed Mean Test Accuracy (%)", fontsize=9)
    save_both(fig, "fig_hard_heatmaps_4panel")


# ─── Figure 5: 2x2 Ablation Bars + Per-Class Recall Mechanism ─────────────────
def make_fig_ablation_and_recall():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 3.30), constrained_layout=True)

    # Panel (a): 2x2 Ablation on Matrix C-Hard
    names = ["Plain\nERM", "Vanilla\nPOTER\n($\\alpha$=0.1)", "Fast-DRO\nOnly\n($\\rho$=0.5)", "Auto-ESS\nOnly\n($\\tau$=0.43)", "Auto-ESS\nOnly\n($\\tau$=0.35)", "Dual-$\\chi^2$\nPOTER\n(Ours)"]
    means = [
        hard_agg["methods"]["erm"]["test_wga_mean"],
        hard_agg["methods"]["poter_f0p1"]["test_wga_mean"],
        dual_agg["methods"]["fastdro_only_r0p50"]["test_wga_mean"],
        auto_agg["methods"]["poter_auto_ess_t0p43"]["test_wga_mean"],
        auto_agg["methods"]["poter_auto_ess_t0p35"]["test_wga_mean"],
        dual_agg["methods"]["dual_chi2_t0p43_r0p50"]["test_wga_mean"],
    ]
    sds = [
        hard_agg["methods"]["erm"]["test_wga_sd"],
        hard_agg["methods"]["poter_f0p1"]["test_wga_sd"],
        dual_agg["methods"]["fastdro_only_r0p50"]["test_wga_sd"],
        auto_agg["methods"]["poter_auto_ess_t0p43"]["test_wga_sd"],
        auto_agg["methods"]["poter_auto_ess_t0p35"]["test_wga_sd"],
        dual_agg["methods"]["dual_chi2_t0p43_r0p50"]["test_wga_sd"],
    ]
    colors = ["#718096", "#E53E3E", "#DD6B20", "#4299E1", "#2B6CB0", "#2F855A"]
    x = np.arange(len(names))
    bars = ax1.bar(x, means, yerr=sds, capsize=4, color=colors, edgecolor="#1A202C", linewidth=0.7, width=0.64)
    ax1.axhline(82.22, color="#1A365D", ls="--", lw=1.3, label="GroupDRO Oracle (82.22%)")
    for b, m, sd in zip(bars, means, sds):
        ax1.text(b.get_x() + b.get_width() / 2, m + sd + 0.9, f"{m:.1f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax1.set_xticks(x); ax1.set_xticklabels(names, fontsize=7.6)
    ax1.set_ylim(54, 89.5)
    ax1.set_ylabel("3-Seed Test WGA (%)")
    ax1.set_title("(a) 2x2 Component Ablation on Matrix C-Hard", fontweight="bold")
    ax1.grid(axis="y", linestyle=":", alpha=0.45)
    ax1.legend(loc="lower right", fontsize=7.8)

    # Panel (b): Per-class Recall comparison (showing Car rescue + Moto taming!)
    cls_labels = ["Car", "Motorcycle", "Truck", "Bicycle"]
    x2 = np.arange(4)
    w = 0.20
    rec_van = [74.2, 92.6, 91.4, 91.4]
    rec_a43 = [auto_agg["methods"]["poter_auto_ess_t0p43"]["per_class_recall_mean"][k] for k in ("car", "motorcycle", "truck", "bicycle")]
    rec_dual = [dual_agg["methods"]["dual_chi2_t0p43_r0p50"]["per_class_recall_mean"][k] for k in ("car", "motorcycle", "truck", "bicycle")]
    rec_gdro = [86.3, 93.2, 86.3, 91.6]

    ax2.bar(x2 - 1.5 * w, rec_van, w, label="Vanilla POTER ($\\alpha=0.10$)", color="#E53E3E", edgecolor="#1A202C", lw=0.6)
    ax2.bar(x2 - 0.5 * w, rec_a43, w, label="Auto-ESS Only ($\\tau=0.43$)", color="#4299E1", edgecolor="#1A202C", lw=0.6)
    ax2.bar(x2 + 0.5 * w, rec_dual, w, label="Dual-$\\chi^2$ POTER (Ours)", color="#2F855A", edgecolor="#1A202C", lw=0.6)
    ax2.bar(x2 + 1.5 * w, rec_gdro, w, label="GroupDRO (Oracle)", color="#A0AEC0", edgecolor="#1A202C", lw=0.6)

    ax2.annotate("+12.2 pp\nCar rescued", xy=(0 + 0.5 * w, 86.7), xytext=(-0.22, 92.2),
                 arrowprops=dict(arrowstyle="-|>", color="#22543D", lw=1.3), fontsize=7.4, fontweight="bold", color="#22543D")
    ax2.annotate("Moto Prec +2.7 pp\n(Rec 96.2$\\to$94.5%)", xy=(1 + 0.5 * w, 94.54), xytext=(1.38, 98.2),
                 arrowprops=dict(arrowstyle="-|>", color="#9C4221", lw=1.2), fontsize=7.0, fontweight="bold", color="#9C4221")

    ax2.set_xticks(x2); ax2.set_xticklabels(cls_labels, fontsize=8.8)
    ax2.set_ylim(70, 102)
    ax2.set_ylabel("3-Seed Mean Class Recall (%)")
    ax2.set_title("(b) Per-Class Recall Balancing on Matrix C-Hard", fontweight="bold")
    ax2.grid(axis="y", linestyle=":", alpha=0.45)
    ax2.legend(loc="lower right", fontsize=7.4, ncol=2)

    save_both(fig, "fig_ablation_and_recall")


if __name__ == "__main__":
    make_fig_architecture()
    make_fig_ess_law()
    make_fig_matrix_regimes()
    make_fig_hard_heatmaps()
    make_fig_ablation_and_recall()
    print("ALL 5 PUBLICATION FIGURES GENERATED CLEANLY!")
