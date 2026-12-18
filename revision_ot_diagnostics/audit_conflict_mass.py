"""Recompute the clean eightfold-imbalance allocation audit from saved draw probabilities."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / "revision_ot_diagnostics"
roles = pd.read_csv(ROOT / "road_vehicles_4x8_poter/specs/reference_group_roles.csv").set_index("group_id")
registry = pd.read_csv(AUDIT / "evidence/p1_verified_summary.csv")
records = []
for run in registry[registry.block.str.startswith("block_c")].itertuples():
    data = pd.read_csv(ROOT / run.artifact_path / "sampling_probabilities.csv")
    assert data.img_id.is_unique and len(data) == 2000 and np.isclose(data.p.sum(), 1)
    data["y"] = data.group_id // 8
    for group, cell in data.groupby("group_id"):
        cls = data[data.y == group // 8]
        mass = cell.p.sum()
        records.append(dict(block=run.block, method=run.method, seed=run.seed, group=group, y=group//8,
                            role=roles.loc[group, "role"], n=len(cell), n_class=len(cls), mass=mass,
                            class_mass=cls.p.sum(), conditional_mass=mass/cls.p.sum(),
                            exposure_ratio=2000*mass/len(cell), expected_draws=2000*mass,
                            conditional_ess=mass**2/cell.p.pow(2).sum(),
                            expected_unique=-np.expm1(2000*np.log1p(-cell.p)).sum(),
                            class_relative_ess=cls.p.sum()**2/(len(cls)*cls.p.pow(2).sum())))
df = pd.DataFrame(records)
assert len(df) == 2*3*3*32
df.to_csv(AUDIT / "evidence/offline_sampler_diagnostics.csv",index=False)
classes = df[df.role == "bias_conflicting"].groupby(["block","method","seed","y"]).agg(
    mass=("conditional_mass","sum"), count=("n","sum"), size=("n_class","first"),
    relative_ess=("class_relative_ess","first")).reset_index()
classes["enrichment"] = classes.mass / (classes["count"]/classes["size"])
fig, axes = plt.subplots(1,2,figsize=(8,3.1),sharex=True,sharey=True,layout="constrained")
for ax,(block,part) in zip(axes,classes.groupby("block",sort=True)):
    for name,arm in part.groupby("method"):
        a = arm.groupby("y").mean(numeric_only=True)
        label = "Nominal" if "nom" in name else "Matched" if "match" in name else "Per-class"
        ax.scatter(a.relative_ess*100,a.enrichment,label=label,marker={"Nominal":"o","Matched":"s","Per-class":"^"}[label],s=35)
    ax.set(title="Car rare" if "cplus" in block else "Truck rare",xlabel="Within-class relative ESS (%)")
    ax.axhline(1,color="0.6",lw=.8,ls="--")
axes[0].set_ylabel("Conflicting mass / class prevalence")
axes[1].legend(fontsize=8)
fig.savefig(ROOT / "paper_ot_diagnostics/figures/conflict_enrichment.pdf")
