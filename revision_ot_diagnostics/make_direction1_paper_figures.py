"""Render the two manuscript figures and their detailed appendix counterparts."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "revision_ot_diagnostics/evidence"
OUT = ROOT / "paper_ot_diagnostics/figures"
BLUE, PALE, RUST = "#176a83", "#aad0dc", "#ad4229"


def allocation(report, arms, name):
    fig, axes = plt.subplots(2, 2, figsize=(6.7, 3.65), layout="constrained")
    for i, (label, rows) in enumerate(report.groupby("setting", sort=False)):
        rows = rows.set_index("arm").loc[arms]
        x = np.arange(len(arms))
        top, bottom = axes[:, i]
        top.bar(x, rows.B_q, color=BLUE, width=.6)
        top.bar(x, rows.W_q, bottom=rows.B_q, color=PALE, width=.6)
        top.set(title=label, xticks=x, xticklabels=arms, ylim=(0, 1.6))
        for j, row in enumerate(rows.itertuples()):
            bottom.plot([row.null_conflict_mass_q025_pct, row.null_conflict_mass_q975_pct],
                        [j, j], color=PALE, lw=4, solid_capstyle="butt")
        bottom.scatter(rows.null_conflict_mass_mean_pct, x, marker="|", s=82, color=BLUE)
        bottom.scatter(rows.observed_conflict_mass_pct, x, s=24, color=RUST)
        bottom.set(yticks=x, yticklabels=arms, ylim=(len(arms)-.5, -.5),
                   xlim=(0, 1.08*rows.observed_conflict_mass_pct.max()),
                   xlabel="Conflict-group draw probability (%)")
        top.grid(axis="y", alpha=.2)
        bottom.grid(axis="x", alpha=.2)
    axes[0, 0].set_ylabel(r"Concentration ($1/C_{\mathrm{ref}}-1$)")
    axes[0, 0].legend(handles=[Patch(color=BLUE, label="Between groups"),
                              Patch(color=PALE, label="Within groups")],
                     frameon=False, loc="upper left", fontsize=7)
    axes[1, 1].legend(handles=[
        Line2D([], [], color=PALE, lw=4, label="Central 95% of null"),
        Line2D([], [], color=BLUE, marker="|", lw=0, label="Null mean"),
        Line2D([], [], color=RUST, marker="o", lw=0, label="OT assignment", markersize=4)],
        frameon=False, loc="upper left", fontsize=7)
    fig.savefig(OUT / name)
    plt.close(fig)


def temperature(path, full):
    items = [("conflict_mass", "Conflict mass (%)" if full else "Conflict-group draw mass (%)", RUST)]
    if full:
        items = [("relative_ess", "Attainable ESS (%)", BLUE), *items,
                 ("coverage", "Coverage (%)", "#2d7556")]
    fig, axes = plt.subplots(len(items), 2, figsize=(6.7, 5.0 if full else 1.95),
                             squeeze=False, sharex=True, layout="constrained")
    for j, (label, rows) in enumerate(path.groupby("setting", sort=False)):
        axes[0, j].set_title(label)
        a = rows.historical_candidate
        for i, (column, ylabel, color) in enumerate(items):
            ax = axes[i, j]
            ax.plot(rows.temperature, rows[column]*100, color=color)
            ax.scatter(rows.loc[a, "temperature"], rows.loc[a, column]*100, color=color, s=18, zorder=3)
            ax.set(xscale="log", ylabel=ylabel if j == 0 else None)
            ax.grid(alpha=.2)
        axes[-1, j].set_xlabel("Shared temperature $T$")
    fig.align_ylabels(axes[:, 0])
    fig.savefig(OUT / ("direction1_temperature_full.pdf" if full else "direction1_conflict_path.pdf"))
    plt.close(fig)


def abc_retraining(runs, paired, paired_summary):
    fig, axes = plt.subplots(2, 2, figsize=(6.7, 4.3), layout="constrained",
                             gridspec_kw={"height_ratios": [1.15, 1.0]})
    arm_order = ["A", "B", "C"]
    arm_labels = ["A\n(Matched)", "B\n(Group perm.)", "C\n(Class perm.)"]
    arm_colors = {"A": BLUE, "B": "#2d7556", "C": RUST}
    contrast_order = ["A-C", "A-B", "B-C"]
    contrast_labels = ["A − C\n(primary)", "A − B\n(within-group)", "B − C\n(supp.)"]
    contrast_colors = {"A-C": RUST, "A-B": BLUE, "B-C": "#5c6b73"}

    for col, dataset in enumerate(["Truck-rare", "NICO++ B2"]):
        top, bot = axes[0, col], axes[1, col]
        sub = runs[runs.dataset == dataset]
        seeds = sorted(sub.seed.unique())
        offsets = np.linspace(-0.11, 0.11, len(seeds))
        markers = dict(zip(seeds, ("o", "s", "^", "v", "P"), strict=False))
        exp_img = sub["expected_images"].mean()
        top.set_title(f"{dataset}", fontweight="bold", fontsize=9.5)

        # Top panel: paired seed lines across arms A -> B -> C + arm means
        x_pos = np.arange(3, dtype=float)
        for seed, jitter in zip(seeds, offsets):
            s_rows = sub[sub.seed == seed].set_index("arm").loc[arm_order]
            top.plot(x_pos + jitter, s_rows["test_wga"].to_numpy(),
                     color=".74", lw=1.0, zorder=1)
            for xi, arm in enumerate(arm_order):
                top.scatter(xi + jitter, s_rows.loc[arm, "test_wga"],
                            color=arm_colors[arm], marker=markers[seed],
                            s=28, edgecolor="white", linewidth=0.5, zorder=3)
        for xi, arm in enumerate(arm_order):
            vals = sub[sub.arm == arm]["test_wga"]
            mean_val = vals.mean()
            max_val = vals.max()
            top.plot([xi - 0.22, xi + 0.22], [mean_val, mean_val],
                     color=arm_colors[arm], lw=2.3, solid_capstyle="round", zorder=4)
            offset = 2.0 if dataset == "Truck-rare" else 1.4
            top.text(xi, max_val + offset, f"{mean_val:.1f}%", ha="center", va="bottom",
                     fontsize=7.8, fontweight="bold", color=arm_colors[arm])
        top.set(xticks=x_pos, xticklabels=arm_labels, xlim=(-0.48, 2.48),
                ylim=(33, 81) if dataset == "Truck-rare" else (35, 71))
        top.tick_params(axis="x", labelsize=8)
        top.text(0.03, 0.06, f"Fixed $E/E_{{\\max}}=43\\%$, $\\mathbb{{E}}[U]={exp_img:,.0f}$",
                 transform=top.transAxes, fontsize=7.0, color=".35", va="bottom", ha="left")
        if col == 0:
            top.set_ylabel("Test WGA (%)")
        top.grid(axis="y", alpha=.2)

        # Bottom panel: paired per-seed delta WGA + mean + descriptive 95% t-CI
        p_sub = paired[paired.dataset == dataset]
        ps_sub = paired_summary[paired_summary.dataset == dataset].set_index("contrast")
        y_pos = np.arange(len(contrast_order), dtype=float)
        bot.axvline(0.0, color=".45", ls="--", lw=0.9, zorder=1)
        for yi, cname in enumerate(contrast_order):
            row = ps_sub.loc[cname]
            c = contrast_colors[cname]
            bot.plot([row["dwga_ci95_lo"], row["dwga_ci95_hi"]], [yi, yi],
                     color=c, alpha=0.35, lw=4.5, solid_capstyle="butt", zorder=2)
            for seed, offset in zip(seeds, offsets):
                val = p_sub[(p_sub.contrast == cname) & (p_sub.seed == seed)]["delta_wga"].iloc[0]
                bot.scatter(val, yi + offset, color=c, marker=markers[seed],
                            s=24, edgecolor="white", linewidth=0.45, zorder=4)
            bot.scatter(row["dwga_mean"], yi, color=c, marker="D", s=34,
                        edgecolor="black", linewidth=0.5, zorder=5)
            pad = 1.2 if dataset == "Truck-rare" else 0.9
            bot.text(row["dwga_ci95_hi"] + pad, yi, f"{row['dwga_mean']:+.1f}",
                     va="center", ha="left", fontsize=7.8, fontweight="bold", color=c)
        bot.set(yticks=y_pos, yticklabels=contrast_labels if col == 0 else ["", "", ""],
                ylim=(len(contrast_order) - 0.45, -0.58),
                xlabel=r"Paired $\Delta$Test WGA (pp)")
        bot.tick_params(axis="y", labelsize=8)
        if dataset == "Truck-rare":
            bot.set_xlim(-12, 54)
        else:
            bot.set_xlim(-15, 29)
        bot.grid(axis="x", alpha=.2)

    axes[0, 1].legend(
        handles=[Line2D([], [], color=".55", marker="o", lw=1, markersize=4, label="Seed fits"),
                 Line2D([], [], color=".2", lw=2.2, label="Mean")],
        frameon=False, loc="upper right", fontsize=7.2, ncol=2, handletextpad=0.35, columnspacing=0.8,
    )
    axes[1, 1].legend(
        handles=[
            Line2D([], [], color=".35", marker="D", lw=0, markersize=4.5, markeredgecolor="black", label="Mean"),
            Line2D([], [], color=".45", alpha=0.45, lw=4.5, label="95% paired $t$-CI"),
        ],
        frameon=False, loc="upper left", fontsize=7.0, handletextpad=0.35, borderaxespad=0.25,
    )
    fig.align_ylabels(axes[:, 0])
    fig.savefig(OUT / "direction1_abc_retraining.pdf")
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False})
    report = pd.read_csv(EVIDENCE / "audit_a_permutation/report_table.csv")
    path = pd.read_csv(EVIDENCE / "direction1_optimization/temperature_path.csv")
    path["coverage"] = path.expected_images / path.n
    allocation(report, ["Nominal", "Matched"], "direction1_allocation.pdf")
    allocation(report, ["Nominal", "Matched", "Per-class", "RCC"], "direction1_allocation_full.pdf")
    temperature(path, full=False)
    temperature(path, full=True)
    points = pd.read_csv(EVIDENCE / "audit_a_permutation/group_changes.csv")
    fig, axes = plt.subplots(1, 2, figsize=(6.7, 2.4), sharey=True, layout="constrained")
    for ax, (label, rows) in zip(axes, points.groupby("setting", sort=False)):
        ax.axhline(0, color=".6", lw=.6)
        ax.axvline(0, color=".6", lw=.6)
        for conflict, cell in rows.groupby("conflict"):
            ax.scatter(cell.delta_global_mass_pp, cell.delta_test_accuracy_pp,
                       color=RUST if conflict else BLUE, s=14, alpha=.78)
        ax.set(title=label, xlabel="Change in group draw probability (pp)")
    axes[0].set_ylabel("Change in test accuracy (pp)")
    axes[1].legend(handles=[Line2D([], [], color=c, marker="o", lw=0, markersize=4, label=l)
                           for c, l in [(RUST, "Conflicting"), (BLUE, "Other")]],
                   frameon=False, fontsize=7)
    fig.savefig(OUT / "direction1_group_changes.pdf")
    plt.close(fig)
if __name__ == "__main__":
    main()
