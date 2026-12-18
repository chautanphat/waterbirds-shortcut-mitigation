"""Rebuild the paired-image figure from the archived manifest and paired audit."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = ROOT / "data/roadvehicles/data/final_dataset"
OUT = HERE / "figures"
ROLES = ["bias_aligned", "bias_conflicting"]
CLASSES = ["car", "motorcycle", "truck", "bicycle"]
ARMS = ["B1_erm", "B2_poter_a010", "B3_global_ess_dro", "B4_perclass_dual"]


def main():
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
    frame = pd.read_parquet(DATA / "composite_manifest.parquet")
    test = frame.loc[(frame.split == "test") & frame.group_role.isin(ROLES)]
    eligible = test.groupby("foreground_instance_id").group_role.nunique()
    paired = test[test.foreground_instance_id.isin(eligible[eligible == 2].index)]
    fig, axes = plt.subplots(2, 4, figsize=(6.4, 3.25), layout="constrained")
    for col, cls in enumerate(CLASSES):
        rows = paired[paired.class_name == cls]
        instance = rows.foreground_instance_id.min()
        for row, role in enumerate(ROLES):
            sample = rows[(rows.foreground_instance_id == instance) & (rows.group_role == role)]
            item = sample.sort_values("img_id").iloc[0]
            ax = axes[row, col]
            with Image.open(DATA / item.img_filename) as img:
                ax.imshow(img)
            ax.set(xticks=[], yticks=[], xlabel=item.background_name.replace("_", " "))
            for spine in ax.spines.values():
                spine.set_visible(False)
            if row == 0:
                ax.set_title(cls.capitalize())
            if col == 0:
                ax.set_ylabel(["Aligned", "Conflicting"][row])
    fig.savefig(OUT / "paired_scenes.pdf", bbox_inches="tight")
    plt.close(fig)

    scores = pd.read_csv(ROOT / "revision_roadvehicles/paired_foreground_context.csv")
    assert scores.groupby(["arm", "seed"]).size().eq(391).all()
    gap = scores.groupby(["arm", "seed"]).aligned_minus_conflicting_pp.mean().unstack().loc[ARMS]
    by_class = scores.groupby(["arm", "class_name"]).aligned_minus_conflicting_pp.mean().unstack()
    fig, (ax, cx) = plt.subplots(1, 2, figsize=(6.55, 2.35), layout="constrained",
                                 gridspec_kw={"width_ratios": [1.27, 1]})
    labels = ["ERM", "Default POTER", "Global ESS + DRO", "Per-class ESS + DRO"]
    ax.axvline(0, color="#686868", linewidth=0.8)
    for i, (_, values) in enumerate(gap.iterrows()):
        ax.plot(values, i + np.linspace(-0.12, 0.12, 3), "o", color="#236482", markersize=4)
    ax.set(yticks=range(4), yticklabels=labels, xlim=(-10, 15), ylim=(3.5, -0.5),
           xlabel="Aligned minus conflicting (pp)", title="Gap across three seeds")
    values = by_class.loc[ARMS, CLASSES].to_numpy()
    cx.imshow(values, cmap="RdBu", vmin=-22, vmax=22, aspect="auto")
    for i, row in enumerate(values):
        for j, v in enumerate(row):
            cx.text(j, i, f"{v:+.1f}", ha="center", va="center",
                    color="white" if abs(v) >= 12 else "#111111", fontsize=8)
    cx.set(xticks=range(4), xticklabels=["Car", "Moto.", "Truck", "Bicycle"],
           yticks=[], title="Mean gap by vehicle (pp)")
    for axes in [ax, cx]:
        for spine in ["top", "right", "left"]:
            axes.spines[spine].set_visible(False)
    fig.savefig(OUT / "paired_gaps.pdf", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
