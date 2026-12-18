"""Audit the B2 P0/P1 ZIPs and compare A–B at matched seeds on CPU."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.stats import t


SEEDS = tuple(range(41001, 41006))
METRICS = ["wga", "worst4", "overall"]
RUNTIME_FIELDS = ("pretrained_sha256", "devices", "torch", "torchvision", "cuda", "cudnn", "numpy", "python")
IGNORED_CONFIG = {"cache_sha256", "manifest_sha256", "fast_dro_rho", "ot_summary"}


def read_csv(archive, name):
    return pd.read_csv(BytesIO(archive.read(name)), float_precision="round_trip")


def audit_zip(path, stage, arms, rho, manifest, locked):
    train = manifest.loc[manifest.split_name == "train"]
    test = manifest.loc[manifest.split_name == "test"].set_index("img_id", verify_integrity=True)
    assert len(train) == 5400 and len(test) == 1800
    assert test.group_id.value_counts().sort_index().tolist() == [50] * 36
    group_info = test[["group_id", "class_name", "context_name"]].drop_duplicates().set_index("group_id")
    airways = group_info.index[group_info.class_name == "airways"]
    results, groups, windows, configs, runtimes = [], [], [], {}, set()
    with ZipFile(path) as archive:
        assert archive.testzip() is None
        for name, expected in json.loads(archive.read("bundle/bundle_hashes.json")).items():
            assert sha256(archive.read("bundle/" + name)).hexdigest() == expected, name
        env = json.loads(archive.read("environment.json"))
        assert env["stage"] == stage and env["fast_dro_rho"] == (rho or 0)
        assert env["devices"] == ["Tesla T4", "Tesla T4"]
        reported = read_csv(archive, "test_results.csv").set_index(["arm", "seed"], verify_integrity=True)
        assert set(reported.index) == {(arm, seed) for arm in arms for seed in SEEDS}
        for arm, seed in sorted(reported.index):
            directory = f"runs/{arm}_s{seed}"
            receipt = json.loads(archive.read(f"{directory}/validation_complete.json"))
            config = json.loads(archive.read(f"{directory}/config.json"))
            assert receipt["config"] == config and config["seed"] == receipt["seed"] == seed
            assert config["fast_dro_rho"] == rho and receipt["epochs_completed"] == config["epochs"] == 100
            assert config["ot_summary"]["mode"] == f"locked_assignment_{arm}"
            configs[arm, seed] = {k: v for k, v in config.items() if k not in IGNORED_CONFIG}
            records = json.loads(archive.read(f"{directory}/environments.json"))
            assert records and all(row["stage"] == stage and row["fast_dro_rho"] == (rho or 0) for row in records)
            runtimes.update(json.dumps({field: row[field] for field in RUNTIME_FIELDS}) for row in records)

            weights = read_csv(archive, f"{directory}/sampling_probabilities.csv")
            np.testing.assert_array_equal(weights.img_id, train.img_id)
            np.testing.assert_array_equal(weights.group_id, train.group_id)
            np.testing.assert_allclose(weights.p, locked["p"][locked[f"{arm}{seed}"]],
                                       atol=1e-15, rtol=1e-12)
            trace = read_csv(archive, f"{directory}/val.csv")
            np.testing.assert_array_equal(trace.epoch, np.arange(100))
            checkpoint = trace.sort_values(["val_wga", "val_avg", "epoch"], ascending=[False, False, True]).iloc[0]
            assert checkpoint.epoch == receipt["best_epoch"] == reported.loc[(arm, seed), "best_epoch"]

            prediction = read_csv(archive, f"{directory}/test_predictions.csv").set_index(
                "img_id", verify_integrity=True,
            ).sort_index()
            truth = test.sort_index()
            pd.testing.assert_index_equal(prediction.index, truth.index)
            np.testing.assert_array_equal(prediction.y_true, truth.y)
            np.testing.assert_array_equal(prediction.group_id, truth.group_id)
            correct = prediction.y_true == prediction.y_pred
            np.testing.assert_array_equal(prediction.correct, correct)
            scores = correct.groupby(truth.group_id).mean() * 100
            wga, worst4, overall = scores.min(), scores.nsmallest(4).mean(), correct.mean() * 100
            np.testing.assert_allclose(reported.loc[(arm, seed), ["test_wga", "worst4", "test_avg"]].astype(float),
                                       [wga, worst4, overall], atol=1e-10, rtol=0)
            worst = scores.index[scores == wga]
            names = group_info.loc[worst, "class_name"] + "/" + group_info.loc[worst, "context_name"]
            results.append(dict(stage=stage, arm=arm, seed=seed, wga=wga, worst4=worst4, overall=overall,
                                airways_accuracy=scores.loc[airways].mean(), worst_groups=" | ".join(names)))
            for group_id, score in scores.items():
                groups.append(dict(stage=stage, arm=arm, seed=seed, group_id=group_id, test_accuracy=score))
            airways_scores = trace[[f"val_g{i}" for i in airways]].mean(axis=1)
            for start in range(0, 100, 20):
                windows.append(dict(stage=stage, arm=arm, seed=seed, first_epoch=start + 1, last_epoch=start + 20,
                                    val_airways_accuracy=airways_scores.iloc[start:start+20].mean()))
    return pd.DataFrame(results), pd.DataFrame(groups).join(group_info, on="group_id"), pd.DataFrame(windows), configs, runtimes


def contrasts(results):
    effects = []
    for stage, left, right in (("P0", "A", "C"), ("P0", "A", "B"), ("P0", "B", "C"), ("P1", "A", "B")):
        stage_data = results.loc[results.stage == stage].set_index(["arm", "seed"], verify_integrity=True)
        cols = METRICS + ["airways_accuracy"]
        effect = stage_data.loc[left, cols] - stage_data.loc[right, cols]
        effects.append(effect.assign(contrast=f"{stage} {left}-{right}"))
    loss_diff = effects[3].drop(columns="contrast") - effects[1].drop(columns="contrast")
    effects.append(loss_diff.assign(contrast="(A-B) CE minus Fast-DRO"))
    pairs = pd.concat(effects).reset_index()
    summary = pairs.melt(id_vars=["seed", "contrast"], var_name="metric").groupby(
        ["contrast", "metric"], sort=False,
    ).value.agg(["mean", "std", "median", "count"]).reset_index()
    margin = t.ppf(0.975, summary["count"] - 1) * summary["std"] / np.sqrt(summary["count"])
    summary["ci95_low"] = summary["mean"] - margin
    summary["ci95_high"] = summary["mean"] + margin
    return pairs, summary


def main(p0_path, p1_path, output):
    with ZipFile(p0_path) as p0, ZipFile(p1_path) as p1:
        assert p0.read("bundle/b2_manifest.csv") == p1.read("bundle/b2_manifest.csv")
        for name in ("assignment.py", "fast_nicopp_facts_worker.py", "fast_matrix_c_hard_worker.py"):
            member = f"bundle/scripts/{name}"
            assert p0.read(member) == p1.read(member), member
        manifest = read_csv(p0, "bundle/b2_manifest.csv")
        with (
            np.load(BytesIO(p0.read("bundle/assignments.npz"))) as a,
            np.load(BytesIO(p1.read("bundle/assignments.npz"))) as b,
        ):
            for name in b.files:
                np.testing.assert_array_equal(a[name], b[name], err_msg=name)
            locked = {name: a[name] for name in a.files}
    p0 = audit_zip(p0_path, "P0", "ABC", 0.5, manifest, locked)
    p1 = audit_zip(p1_path, "P1", "AB", None, manifest, locked)
    for key, p1_config in p1[3].items():
        assert p0[3][key] == p1_config, f"Unexpected configuration differences for {key}"
    results, groups, windows = (pd.concat([p0[i], p1[i]], ignore_index=True) for i in range(3))
    pairs, summary = contrasts(results)
    output.mkdir(parents=True, exist_ok=True)
    for name, frame in (("run_metrics", results), ("group_metrics", groups), ("airways_validation", windows),
                        ("paired_effects", pairs), ("paired_summary", summary)):
        frame.to_csv(output / f"{name}.csv", index=False)
    runtime = {stage: [json.loads(row) for row in sorted(data[4])] for stage, data in (("P0", p0), ("P1", p1))}
    (output / "training_environments.json").write_text(json.dumps(runtime, indent=2) + "\n", encoding="utf-8")
    print("Training runtime records match." if p0[4] == p1[4] and len(p0[4]) == 1
          else "Runtime records vary. Inspect training_environments.json before interpreting cross-loss differences.")
    print(summary.loc[summary.metric == "wga"].round(3).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("p0", type=Path)
    parser.add_argument("p1", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    main(args.p0, args.p1, args.output)
