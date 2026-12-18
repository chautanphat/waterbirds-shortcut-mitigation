"""Run the fixed-reference and matched-random POTER weight swaps on NICO++ B2."""
import argparse
import json
from pathlib import Path
import shutil
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.stats import t


SOURCE = Path(__file__).resolve().parent.parent
NAME = "B2_POTER_reference_swaps_CE"
ARMS = ("reference_score", "matched_random")
SEEDS = tuple(range(41001, 41006))
SWAPS = 16
TAIL_FRACTION = 0.20
TOP_NEIGHBORS = 5
RANDOM_MATCH_POOL = 5
RANDOM_KEY = 20261212
METRICS = ["airways_accuracy", "airways_outdoor_accuracy", "test_wga", "worst4", "test_avg"]


def target_rows(train):
    return np.flatnonzero((train.class_name == "airways") & (train.context_name == "outdoor"))


def reference_margin(images, references, labels, own_class):
    images = np.asarray(images, dtype=np.float64)
    references = np.asarray(references, dtype=np.float64)

    def unit_rows(x):
        norm = np.linalg.norm(x, axis=1, keepdims=True)
        if not np.isfinite(norm).all() or (norm <= 0).any():
            raise ValueError("Reference ranking needs finite, nonzero embeddings")
        return x / norm

    similarities = unit_rows(images) @ unit_rows(references).T

    def class_similarity(class_id):
        values = similarities[:, labels == class_id]
        if values.shape[1] < TOP_NEIGHBORS:
            raise ValueError("Not enough reference images to compute the fixed top-five score")
        return np.partition(values, -TOP_NEIGHBORS, axis=1)[:, -TOP_NEIGHBORS:].mean(axis=1)

    others = np.unique(labels[labels != own_class])
    return class_similarity(own_class) - np.max([class_similarity(c) for c in others], axis=0)


def swap_plan(train, p, margins):
    target = target_rows(train)
    ids = train.img_id.to_numpy()
    if len(target) != 317 or margins.shape != (len(target),) or not np.isfinite(margins).all():
        raise ValueError("Expected one finite reference score for each of the 317 airways/outdoor images")
    if p.shape != (len(train),) or not np.isfinite(p).all() or (p < 0).any():
        raise ValueError("Invalid locked sampling vector")
    margin = pd.Series(margins, index=target)
    by_p = target[np.lexsort((ids[target], -p[target]))]
    tail = int(np.ceil(TAIL_FRACTION * len(by_p)))
    high, eligible = by_p[:tail], by_p[tail:]
    low = by_p[-tail:]
    donors = high[np.lexsort((ids[high], margin.loc[high]))[:SWAPS]]
    recipients = eligible[np.lexsort((ids[eligible], -margin.loc[eligible]))[:SWAPS]]
    low_rows = np.isin(np.arange(len(p)), low)
    log_p = np.log(np.maximum(p, np.finfo(np.float64).tiny))
    orders, audits = {}, []
    for seed in SEEDS:
        rng = np.random.default_rng(np.random.SeedSequence([RANDOM_KEY, seed]))
        remaining = np.setdiff1d(eligible, recipients)
        random_recipients = []
        for recipient in recipients:
            matches = remaining[low_rows[remaining] == low_rows[recipient]]
            distance = np.abs(log_p[matches] - log_p[recipient])
            nearest = matches[np.lexsort((ids[matches], distance))[:RANDOM_MATCH_POOL]]
            choice = rng.choice(nearest)
            random_recipients.append(choice)
            remaining = remaining[remaining != choice]

        for arm, chosen in zip(ARMS, (recipients, np.asarray(random_recipients))):
            order = np.arange(len(p))
            order[donors], order[chosen] = chosen, donors
            if not np.all(p[donors] > p[chosen]):
                raise ValueError("Every swap must move a higher weight to a lower-probability image")
            np.testing.assert_array_equal(np.sort(order), np.arange(len(p)))
            np.testing.assert_array_equal(train.group_id.to_numpy()[order], train.group_id.to_numpy())
            outside = np.setdiff1d(np.arange(len(p)), target)
            np.testing.assert_array_equal(order[outside], outside)
            orders[f"{arm}{seed}"] = order
            audits.append(pd.DataFrame(dict(
                arm=arm, seed=seed, pair=np.arange(1, SWAPS + 1), donor_img_id=ids[donors],
                recipient_img_id=ids[chosen], reference_recipient_img_id=ids[recipients],
                recipient_band=np.where(low_rows[chosen], "low", "middle"),
                donor_original_p=p[donors], recipient_original_p=p[chosen],
                reference_recipient_original_p=p[recipients], transferred_probability=p[donors]-p[chosen],
                donor_margin=margin.loc[donors].to_numpy(), recipient_margin=margin.loc[chosen].to_numpy(),
            )))
    return orders, pd.concat(audits, ignore_index=True)


def prepare(root, scratch, manifest, output, pretrained_file):
    import torch
    from nico_b2_experiment import worker

    started = perf_counter()
    frame = pd.read_csv(manifest)
    train = frame.query("split_name == 'train'").reset_index(drop=True)
    target = train.iloc[target_rows(train)]
    refs = frame.query("split_name == 'val_ref' and role == 'C'")
    with np.load(SOURCE / "assignments.npz", allow_pickle=False) as original:
        locked = {name: original[name] for name in ("p", "img_ids", "group_id", "y_train")}
    for name, column in [("img_ids", "img_id"), ("group_id", "group_id"), ("y_train", "y")]:
        np.testing.assert_array_equal(locked[name], train[column])
    if len(target) != 317 or target.y.nunique() != 1 or len(refs) != 300:
        raise ValueError("Unexpected B2 airways/outdoor or conflicting reference split")

    score_path = root / "reference_margins.csv"
    score_receipt = root / "reference_margins.json"
    score_identity = {name: worker.sha256_file(path) for name, path in {
        "bundle_sha256": SOURCE / "bundle_hashes.json", "pretrained_sha256": pretrained_file,
    }.items()}
    if score_receipt.is_file():
        receipt = json.loads(score_receipt.read_text(encoding="utf-8"))
        if receipt != {**score_identity, "scores_sha256": worker.sha256_file(score_path)}:
            raise ValueError("Saved reference scores do not match this notebook or pretrained backbone")
    else:
        subset = scratch / "reference_feature_manifest.csv"
        pd.concat([target, refs]).to_csv(subset, index=False)
        with torch.cuda.device(0):
            feature_file = scratch / "reference_features.pt"
            worker.extract_nicopp_feature_cache(subset, feature_file, device=torch.device("cuda:0"))
            feat = torch.load(feature_file, map_location="cpu", weights_only=False)
        if feat["manifest_sha256"] != worker.sha256_file(subset) or feat["ref_mode"] != "conflicting":
            raise ValueError("Unexpected feature cache for reference scoring")
        np.testing.assert_array_equal(feat["y_train"], target.y)
        np.testing.assert_array_equal(feat["y_val"], refs.y)
        margins = reference_margin(feat["X_train"], feat["X_val"], feat["y_val"], int(target.y.iloc[0]))
        pd.DataFrame(dict(img_id=target.img_id, reference_margin=margins)).to_csv(score_path, index=False)
        score_receipt.write_text(json.dumps({**score_identity, "scores_sha256": worker.sha256_file(score_path)},
                                            indent=2), encoding="utf-8")
    scores = pd.read_csv(score_path, float_precision="round_trip")
    np.testing.assert_array_equal(scores.img_id, target.img_id)
    orders, audits = swap_plan(train, locked["p"], scores.reference_margin.to_numpy())
    assignments = output / "sampler_assignments.npz"
    np.savez_compressed(assignments, **locked, **orders)
    scores.assign(original_p=locked["p"][target_rows(train)]).to_csv(output / "reference_margins.csv", index=False)
    shutil.copyfile(score_receipt, output / score_receipt.name)
    audits.to_csv(output / "weight_swap_pairs.csv", index=False)
    print(f"Prepared reference scores and audited {SWAPS} swaps per fit in {perf_counter()-started:.1f} s", flush=True)

    with np.load(SOURCE / "b2_ot_scores.npz", allow_pickle=False) as original_scores:
        frozen_scores = original_scores["f_star"]
        np.testing.assert_array_equal(original_scores["img_ids"], locked["img_ids"])
    manifest_hash = worker.sha256_file(manifest)

    def make_cache(arm, seed, _manifest):
        order = orders[f"{arm}{seed}"]
        return dict(f_star=frozen_scores, y_train=locked["y_train"], img_ids=locked["img_ids"],
                    group_id=locked["group_id"], manifest_sha256=manifest_hash, order=order, arm=arm,
                    original_p=locked["p"], p=locked["p"][order])

    return assignments, make_cache


def report(metrics, root, frame, output):
    airways = frame.loc[frame.class_name == "airways", "group_id"].unique()
    outdoor = frame.loc[(frame.class_name == "airways") & (frame.context_name == "outdoor"), "group_id"].unique()
    accuracy = []
    for row in metrics.itertuples(index=False):
        path = root / "runs" / f"{row.arm}_s{row.seed}" / "test_eval.json"
        values = np.asarray(json.loads(path.read_text(encoding="utf-8"))["per_group"])
        accuracy.append(dict(arm=row.arm, seed=row.seed, airways_accuracy=values[airways].mean(),
                             airways_outdoor_accuracy=values[outdoor].item()))
    metrics = metrics.merge(pd.DataFrame(accuracy), on=["arm", "seed"], validate="one_to_one")
    baseline = pd.read_csv(SOURCE / "audited_baselines.csv")
    combined = pd.concat([metrics, baseline], ignore_index=True)
    combined.to_csv(output / "comparison_all_fits.csv", index=False)
    data = combined.set_index(["arm", "seed"], verify_integrity=True)
    paired, summary = [], []
    for left, right in [("reference_score", "matched_random"), ("reference_score", "original_mean_ce"),
                        ("matched_random", "original_mean_ce"), ("reference_score", "original_fast_dro")]:
        diff = data.loc[left].loc[list(SEEDS), METRICS] - data.loc[right].loc[list(SEEDS), METRICS]
        paired.append(diff.reset_index().assign(left=left, right=right))
        stats = diff.agg(["mean", "std"]).T
        error = t.ppf(0.975, len(SEEDS)-1) * stats["std"] / np.sqrt(len(SEEDS))
        stats["ci95_lo"], stats["ci95_hi"] = stats["mean"] - error, stats["mean"] + error
        summary.append(stats.rename_axis("metric").reset_index().assign(left=left, right=right))
    return metrics, pd.concat(paired, ignore_index=True), pd.concat(summary, ignore_index=True)


if __name__ == "__main__":
    import replication

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True)
    args = parser.parse_args()
    replication.main("reference_swaps", args.images, config=(NAME, 0.0, ARMS), prepare=prepare, report=report)
