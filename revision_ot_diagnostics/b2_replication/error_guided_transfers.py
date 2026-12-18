"""Train the two locked B2 probability transfers with mean cross-entropy."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t


SOURCE = Path(__file__).resolve().parent.parent
NAME = "B2_POTER_airways_transfers_CE"
ARMS = ("repeated_errors", "matched_random")
SEEDS = tuple(range(41001, 41006))
CONTEXTS = ("autumn", "water")
CONTEXT_METRICS = [f"airways_{context}_accuracy" for context in CONTEXTS]
PRIMARY = "airways_autumn_water_accuracy"
METRICS = [PRIMARY, *CONTEXT_METRICS, "airways_accuracy", "test_wga", "worst4", "test_avg"]


def prepare(_root, _scratch, manifest, output, _pretrained_file):
    from nico_b2_experiment import worker

    assignments = SOURCE / "assignments.npz"
    with np.load(assignments, allow_pickle=False) as saved:
        locked = {name: saved[name] for name in ("img_ids", "group_id", "y_train", "p")}
        vectors = {(arm, seed): saved[f"{arm}_{seed}"] for arm in ARMS for seed in SEEDS}
    train = pd.read_csv(manifest).query("split_name == 'train'")
    for field, column in (("img_ids", "img_id"), ("group_id", "group_id"), ("y_train", "y")):
        np.testing.assert_array_equal(locked[field], train[column])
    plan = pd.read_csv(SOURCE / "transfer_plan.csv")
    plan.to_csv(output / "transfer_plan.csv", index=False)
    print(plan[["arm", "seed", "context", "donor_img_id", "recipient_img_id",
                "recipient_draws_before", "recipient_draws_after"]].round(3).to_string(index=False), flush=True)
    manifest_hash = worker.sha256_file(manifest)

    def make_cache(arm, seed, _manifest):
        return dict(img_ids=locked["img_ids"], group_id=locked["group_id"], y_train=locked["y_train"],
                    original_p=locked["p"], p=vectors[arm, seed], arm=arm,
                    manifest_sha256=manifest_hash, fixed_probability_transfer=True)

    return assignments, make_cache


def report(metrics, root, frame, output):
    airways = frame.loc[frame.class_name.eq("airways"), ["group_id", "context_name"]].drop_duplicates()
    context_groups = airways.set_index("context_name").loc[list(CONTEXTS), "group_id"].to_numpy()
    group_results = []
    for row in metrics.itertuples(index=False):
        path = root / "runs" / f"{row.arm}_s{row.seed}" / "test_eval.json"
        accuracy = np.asarray(json.loads(path.read_text(encoding="utf-8"))["per_group"])
        target = accuracy[context_groups]
        group_results.append(dict(arm=row.arm, seed=row.seed, airways_accuracy=accuracy[airways.group_id].mean(),
                                  **dict(zip(CONTEXT_METRICS, target)), **{PRIMARY: target.mean()}))
    measured = metrics.merge(pd.DataFrame(group_results), on=["arm", "seed"], validate="one_to_one")
    combined = pd.concat([measured, pd.read_csv(SOURCE / "audited_baselines.csv")], ignore_index=True)
    combined.to_csv(output / "comparison_all_fits.csv", index=False)
    by_fit = combined.set_index(["arm", "seed"], verify_integrity=True)
    pairs, summaries = [], []
    for left, right in [(ARMS[0], ARMS[1]), (ARMS[0], "original_mean_ce"),
                        (ARMS[1], "original_mean_ce"), (ARMS[0], "original_fast_dro")]:
        delta = by_fit.loc[left].loc[list(SEEDS), METRICS] - by_fit.loc[right].loc[list(SEEDS), METRICS]
        pairs.append(delta.reset_index().assign(left=left, right=right))
        summary = delta.agg(["mean", "std"]).T
        half_width = t.ppf(0.975, len(SEEDS) - 1) * summary["std"] / np.sqrt(len(SEEDS))
        summary["ci95_lo"], summary["ci95_hi"] = summary["mean"] - half_width, summary["mean"] + half_width
        summaries.append(summary.rename_axis("metric").reset_index().assign(left=left, right=right))
    return measured, pd.concat(pairs, ignore_index=True), pd.concat(summaries, ignore_index=True)


if __name__ == "__main__":
    import replication

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True)
    args = parser.parse_args()
    replication.main(NAME, args.images, config=(NAME, 0.0, ARMS), prepare=prepare, report=report)
