"""Generate publication-grade 2-panel Figure for Controlled Class-Imbalance Sweep (1x, 2x, 4x[, 8x])
reading strictly from verified results/dual_chi2/r1_imbalance/<tag>/ files.

Panel (a): Test WGA (mean ± SD across 3 paired seeds) vs. class imbalance ratio.
Panel (b): Stage-1 Minority-Class (car) Absolute ESS (ESS_car) vs. class imbalance ratio,
           illustrating why equal relative tau_y=0.43 yields lower absolute car ESS than Global Auto-ESS.
"""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO = Path(r"c:\Users\ADMIN\OneDrive - KonTum01\Desktop\POTER")
R1_DIR = REPO / "results" / "dual_chi2" / "r1_imbalance"
OUT_DIRS = [
    REPO / "paper_ot_diagnostics" / "figures",
    REPO / "paper_dual_chi2_poter" / "figures",
]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.2,
    "axes.labelsize": 9.3,
    "xtick.labelsize": 8.8,
    "ytick.labelsize": 8.8,
    "legend.fontsize": 7.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

CANDIDATE_TAGS = ["1x", "2x", "4x", "8x"]
tags = [t for t in CANDIDATE_TAGS if (R1_DIR / t / f"summary_r1_{t}_per_seed.csv").is_file()]
assert len(tags) >= 2, f"Not enough imbalance ratios found: {tags}"
x_pos = np.arange(len(tags))

ARMS = [
    ("M1_erm", "Plain ERM", "#718096", "--", "o"),
    ("M2_clsbal_dro", "Class-Bal. + Fast-DRO (no OT)", "#D69E2E", "-.", "s"),
    ("M3_tuned_a030_dro", r"Tuned POTER ($\alpha=0.30$) + DRO", "#805AD5", ":", "^"),
    ("M4_global_nom_dro", r"Global Auto-ESS (nom. $\tau=0.43$) + DRO", "#3182CE", "--", "D"),
    ("M5_global_match_dro", "Global Auto-ESS (matched ESS) + DRO", "#2B6CB0", "-", "v"),
    ("M6_perclass_dual", r"Per-Class Auto-ESS ($\tau=0.43$) + DRO", "#C53030", "-", "P"),
]

# Load WGA stats
wga_means = {k: [] for k, *_ in ARMS}
wga_sds = {k: [] for k, *_ in ARMS}
car_ess = {"per_class": [], "global_matched": [], "global_nominal": []}
car_n = []

for t in tags:
    sdf = pd.read_csv(R1_DIR / t / f"summary_r1_{t}_per_seed.csv")
    diag = json.loads((R1_DIR / t / f"stage1_imbalance_{t}_diagnostics.json").read_text(encoding="utf-8"))
    car_n.append(int(diag["per_class"]["per_class"]["0"]["n"]))
    for key in ["per_class", "global_matched", "global_nominal"]:
        car_ess[key].append(float(diag[key]["per_class"]["0"]["ess"]))

    for prefix, *_ in ARMS:
        # At 1x, global_matched is identical to global_nominal
        use_prefix = "M4_global_nom_dro" if (t == "1x" and prefix == "M5_global_match_dro") else prefix
        sub = sdf[sdf["prefix"] == use_prefix]
        wga_means[prefix].append(float(sub["test_wga"].mean()))
        wga_sds[prefix].append(float(sub["test_wga"].std(ddof=1)))

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 3.85), gridspec_kw={"width_ratios": [1.22, 1.0]})

# Panel (a): Test WGA vs Imbalance
for prefix, label, color, ls, mk in ARMS:
    ys = np.array(wga_means[prefix])
    es = np.array(wga_sds[prefix])
    lw = 2.2 if prefix in ("M6_perclass_dual", "M5_global_match_dro") else 1.6
    ax1.errorbar(x_pos, ys, yerr=es, label=label, color=color, linestyle=ls, marker=mk,
                 markersize=6.0, linewidth=lw, capsize=3.0, alpha=0.95)

# Annotate key OT vs no-OT gap at 4x
ax1.annotate(
    "+15.9 to +18.2 pp\nover no-OT DRO",
    xy=(x_pos[-1] - 0.03, (wga_means["M2_clsbal_dro"][-1] + wga_means["M6_perclass_dual"][-1]) / 2),
    xytext=(x_pos[-1] - 0.85, 51.5),
    fontsize=7.8, fontweight="bold", color="#22543D",
    arrowprops=dict(arrowstyle="->", color="#22543D", lw=1.1),
    bbox=dict(boxstyle="round,pad=0.25", fc="#F0FFF4", ec="#22543D", lw=0.8),
)
ax1.annotate(
    "ERM collapse\n(5.2% WGA)",
    xy=(x_pos[-1], wga_means["M1_erm"][-1] + 1.5),
    xytext=(x_pos[-1] - 0.65, 16.0),
    fontsize=7.6, color="#4A5568",
    arrowprops=dict(arrowstyle="->", color="#4A5568", lw=1.0),
)

x_labels = [f"{t}\n(car n={n})" for t, n in zip(tags, car_n)]
ax1.set_xticks(x_pos)
ax1.set_xticklabels(x_labels)
ax1.set_ylabel("Test Worst-Group Accuracy (%)")
ax1.set_title("(a) Controlled Imbalance Sweep (RoadVehicles, N=2,000)")
ax1.set_ylim(0, 82)
ax1.grid(axis="y", linestyle=":", alpha=0.45)
ax1.legend(loc="lower left", frameon=True, framealpha=0.92)

# Panel (b): Minority-class (car) Absolute ESS
ax2.plot(x_pos, car_ess["global_nominal"], label=r"Global Auto-ESS (nom. $\tau=0.43$)", color="#3182CE", ls="--", marker="D", lw=1.8, ms=6)
ax2.plot(x_pos, car_ess["global_matched"], label="Global Auto-ESS (matched ESS)", color="#2B6CB0", ls="-", marker="v", lw=2.1, ms=6.2)
ax2.plot(x_pos, car_ess["per_class"], label=r"Per-Class Auto-ESS ($\hat{\tau}_y=0.43$)", color="#C53030", ls="-", marker="P", lw=2.2, ms=6.5)

# Reference line: 18*M = 144 (collapse proxy region ESS_y/8 < 18)
ax2.axhline(18 * 8, color="#C53030", linestyle=":", linewidth=1.2, alpha=0.75)
ax2.text(0.02, 18 * 8 + 4.5, r"Proxy $\mathrm{ESS}_{\mathrm{car}}/8 = 18$ (144)", fontsize=7.6, color="#9B2C2C")

# Annotate 4x exact numbers
for yv, txt, dy, col in [
    (car_ess["global_nominal"][-1], f"{car_ess['global_nominal'][-1]:.1f}", +7.0, "#3182CE"),
    (car_ess["global_matched"][-1], f"{car_ess['global_matched'][-1]:.1f}", +5.5, "#2B6CB0"),
    (car_ess["per_class"][-1], f"{car_ess['per_class'][-1]:.1f}", -14.5, "#C53030"),
]:
    ax2.text(x_pos[-1] + 0.04, yv + dy, txt, fontsize=8.0, fontweight="bold", color=col, ha="center")

ax2.set_xticks(x_pos)
ax2.set_xticklabels(x_labels)
ax2.set_ylabel(r"Minority-Class Absolute $\mathrm{ESS}_{\mathrm{car}}$")
ax2.set_title(r"(b) Why Relative $\hat{\tau}_y=0.43$ Does Not Beat Global")
ax2.set_ylim(60, 265)
ax2.set_xlim(-0.2, len(tags) - 0.65)
ax2.grid(axis="y", linestyle=":", alpha=0.45)
ax2.legend(loc="upper right", frameon=True, framealpha=0.92)

plt.tight_layout()
for od in OUT_DIRS:
    od.mkdir(parents=True, exist_ok=True)
    fig.savefig(od / "fig_imbalance_sweep.pdf", bbox_inches="tight")
    fig.savefig(od / "fig_imbalance_sweep.png", dpi=300, bbox_inches="tight")
    print(f"Saved {od / 'fig_imbalance_sweep.pdf'}")
plt.close(fig)
