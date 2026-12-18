"""Recompute uncertainty from aligned predictions on the three clean primary manifests."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

HERE = Path(__file__).resolve().parent


def paired_summary(left, right, replicates=10000):
    """Lists of seed-matched prediction tables. Share bootstrap draws across all fits."""
    predictions = []
    reference = None
    for frame in [*left, *right]:
        frame = frame.set_index("img_id", verify_integrity=True).sort_index()
        labels = frame[["y_true", "group_id"]]
        if reference is None:
            reference = labels
        if not reference.equals(labels):
            raise ValueError("Test IDs, labels or groups differ between runs")
        predictions.append(frame.y_pred.eq(frame.y_true).to_numpy())
    n = len(left)
    if n != len(right) or n < 2:
        raise ValueError("Need at least two paired seeds")
    scores = np.stack(predictions)
    groups = reference.groupby("group_id", sort=True).indices.values()
    rng = np.random.default_rng(20261208)
    minima = np.ones((replicates, 2*n))
    observed = []
    for ids in groups:
        correct = scores[:, ids].astype(float)
        observed.append(correct.mean(axis=1))
        # Multinomial counts are equivalent to drawing len(ids) images with replacement.
        for start in range(0, replicates, 250):
            chunk = minima[start:start+250]
            counts = rng.multinomial(len(ids), np.full(len(ids), 1/len(ids)), size=len(chunk))
            np.minimum(chunk, counts @ correct.T / len(ids), out=chunk)
    acc = np.sort(np.array(observed), axis=0)
    wga = 100*(acc[0,:n]-acc[0,n:])
    boot = 100*(minima[:,:n]-minima[:,n:]).mean(axis=1)
    low, high = np.quantile(boot, [.025,.975])
    half = t.ppf(.975,n-1)*wga.std(ddof=1)/np.sqrt(n)
    return dict(paired_wga_pp=" ".join(f"{x:+.2f}" for x in wga), mean=wga.mean(),
                sd=wga.std(ddof=1), median=np.median(wga), positive=sum(wga>0),
                negative=sum(wga<0), zero=sum(wga==0), seed_lo=wga.mean()-half,
                seed_hi=wga.mean()+half, image_lo=low, image_hi=high,
                worst4=100*(acc[:4,:n].mean()-acc[:4,n:].mean()),
                overall=100*(scores[:n].mean()-scores[n:].mean()))


def main():
    p1 = HERE/"p1_runs"
    b2 = HERE/"extracted/nico_b2_e1/runs"
    e2 = HERE/"extracted/nico_b2_e2/runs"
    inputs = [
        ("Truck-rare", p1/"block_c_bundle/runs/block_c_8x_truck_rare", "C2_global_match_dro", "C1_global_nom_dro"),
        ("Car-rare", p1/"block_a_cplus_bundle/runs/block_cplus_8x_car_rare", "CP2_global_match_dro", "CP1_global_nom_dro"),
        ("B2", b2, "matched", "nominal"),
        ("B2 vs transferred T", b2, "matched", "transfer"),
        ("B2 vs local T", b2, "matched", "flat_candidate"),
    ]
    result = []
    for setting, path, left, right in inputs:
        arms = []
        for arm in [left, right]:
            folder = e2 if arm in ("transfer", "flat_candidate") else path
            arms.append([pd.read_csv(folder/f"{arm}_s{s}"/"test_predictions.csv") for s in (1,2,3)])
        result.append(dict(setting=setting, **paired_summary(*arms)))
    out = pd.DataFrame(result)
    out.to_csv(HERE/"evidence/conditional_uncertainty.csv", index=False)
    print(out.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
