"""Regenerate the concentration audit and the paired contrasts in Figure 1."""
from hashlib import sha256
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "baselines/poter"))
from ot_reweight import compute_global_auto_ess_weights


def b2_audit():
    folder = HERE / "extracted/nico_b2_e1"
    scores = folder / "b2_ot_scores.npz"
    assert sha256(scores.read_bytes()).hexdigest() == "0d1f11d8ae230ae16ea6b4715e1b5f811855a0918b4c39b5fcd09a395e03e80f"
    with np.load(scores) as cache:
        f, y, ids = cache["f_star"], cache["y_train"], cache["img_ids"]
        assert str(cache["manifest"]) == sha256((folder / "b2_manifest.csv").read_bytes()).hexdigest()
    counts = np.bincount(y)
    ceiling = len(counts)**2 / (1 / counts).sum()
    records = []
    for policy, denominator in [("Nominal", len(y)), ("Matched", ceiling)]:
        for tau in [.30, .43, .50]:
            target = tau * denominator / len(y)
            w, info = compute_global_auto_ess_weights(f, y, target_ess_ratio=target)
            p = w / w.sum()
            actual = 1 / (p @ p)
            assert info["target_reached"] and abs(actual/len(y) - target) < 1e-6
            assert np.allclose(np.bincount(y, weights=p), 1 / len(counts))
            if tau == .43:
                saved = pd.read_csv(folder / "runs" / f"{policy.lower()}_s1" / "sampling_probabilities.csv")
                assert np.array_equal(saved.img_id, ids)
                assert np.allclose(p, saved.p, atol=1e-12, rtol=1e-8)
            records.append(dict(policy=policy, target=tau, target_count=tau*denominator,
                                ess_fraction=actual/len(y), relative_ess=actual/ceiling,
                                temperature=info["shared_temp_mad"],
                                **{f"e_{k}":v["ess_pct"]/100 for k,v in info["per_class"].items()}))
    return pd.DataFrame(records)


def make_figure(audit):
    ledger = pd.read_csv(HERE / "evidence/run_registry.csv")
    methods = ["B1_4_global_matched_dro", "A6_global_ess_dro"]
    parent = ledger[ledger.method.isin(methods) & ledger.dataset.str.contains("NICO", case=False)]
    wide = parent.pivot(index="seed", columns="method", values="recomp_wga_pct")
    assert list(wide.index) == [1, 2, 3]
    seed_effects = pd.read_csv(HERE / "evidence/conditional_uncertainty.csv").set_index("setting")
    points = [np.fromstring(seed_effects.loc[s, "paired_wga_pp"], sep=" ") for s in ["Truck-rare", "Car-rare", "B2"]]
    points.append((wide[methods[0]] - wide[methods[1]]).to_numpy())
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.15, 2.65), layout="constrained",
                                     gridspec_kw={"width_ratios": [1, 1.28]})
    for name, color, marker in [("Nominal", "#ad511f", "s"), ("Matched", "#176578", "o")]:
        rows = audit[audit.policy == name]
        left.scatter(100*rows.target, 100*rows.relative_ess, color=color, marker=marker, label=name, s=38)
    left.set(xticks=[30,43,50], xlim=(26,54), ylim=(20,102), xlabel="Requested target (%)",
             ylabel="Achieved ESS / ceiling (%)", title="(a) Frozen NICO++ B2 scores")
    left.legend(fontsize=8, loc="upper left", frameon=False)
    names = ["RV truck-rare", "RV car-rare", "NICO++ B2", "NICO++ parent"]
    right.axvline(0, lw=1, color="0.55")
    for i, values in enumerate(points):
        right.scatter(values, i+np.array([-.13,0,.13]), marker="o", s=24, facecolor="white", edgecolor="#176578")
        right.scatter(values.mean(), i, marker="D", s=26, color="#202020", zorder=3)
    right.set(yticks=range(4), yticklabels=names, ylim=(3.5,-.55), xticks=[-2,0,2,4,6,8,10],
              xlabel="Matched minus Nominal WGA (pp)", title="(b) Test performance at target 43%")
    for ax in (left,right):
        ax.spines[["top","right"]].set_visible(False)
        ax.tick_params(labelsize=8)
        ax.title.set_size(10)
    fig.savefig(HERE.parent / "paper_ot_diagnostics/figures/attainable_ess.pdf")
    plt.close(fig)


if __name__ == "__main__":
    table = b2_audit()
    table.to_csv(HERE / "evidence/b2_target_feasibility.csv", index=False)
    make_figure(table)
    print(table.round(5).to_string(index=False))
