"""Recompute the Direction 1 CPU results from the released inputs."""
import json
import subprocess
import sys

import numpy as np
import pandas as pd

from run_audit_a_permutation import ROOT, REV, EVIDENCE, LEDGER, file_hash


TABLE1 = {
    "Truck-rare": ("C1_global_nom_dro", "C2_global_match_dro"),
    "Car-rare": ("CP1_global_nom_dro", "CP2_global_match_dro"),
    "NICO++ B2": ("b2_nominal_dro", "b2_matched_dro"),
    "NICO++ parent": ("A6_global_ess_dro", "B1_4_global_matched_dro"),
}


def table1_predictions(ledger):
    rows = ledger.loc[ledger.method.isin({m for pair in TABLE1.values() for m in pair})]
    assert len(rows) == 24 and rows.groupby("method").seed.nunique().eq(3).all()
    return rows


def prediction_metrics(path, record):
    assert file_hash(path) == record.pred_sha256, path
    pred = pd.read_csv(path)
    assert pred.img_id.is_unique and len(pred) == record.n_test
    correct = pred.y_true.eq(pred.y_pred)
    accuracy = pred.assign(is_correct=correct).groupby("group_id").is_correct.mean().sort_values()
    assert len(accuracy) == record.n_groups
    values = 100 * np.array([accuracy.iloc[0], accuracy.iloc[:4].mean(), correct.mean()])
    np.testing.assert_allclose(values, [
        record.recomp_wga_pct, record.recomp_worst4_pct, record.recomp_avg_pct,
    ], atol=5e-5, rtol=0)
    return values


def verify_tables():
    ledger = pd.read_csv(LEDGER)
    rows = table1_predictions(ledger)
    results = {}
    for row in rows.itertuples():
        results.setdefault(row.method, []).append(
            prediction_metrics(ROOT/row.artifact_path/"test_predictions.csv", row))
    comparisons = []
    for name, (nominal, matched) in TABLE1.items():
        before, after = np.mean(results[nominal],axis=0), np.mean(results[matched],axis=0)
        comparisons.append(dict(setting=name, nominal_wga=before[0], matched_wga=after[0],
                                delta_worst4=after[1]-before[1], delta_avg=after[2]-before[2]))
    t1 = pd.DataFrame(comparisons)
    t1.to_csv(EVIDENCE/"direction1_optimization/replayed_table1_accuracy.csv",index=False)
    np.testing.assert_allclose(t1.matched_wga.to_numpy().round(2), [67.78,58.89,61.33,59.33])
    parent = rows.loc[rows.method.isin(TABLE1["NICO++ parent"])]
    parent_targets = {}
    for row in parent.itertuples():
        config_path = ROOT/row.artifact_path/"config.json"
        target = json.loads(config_path.read_text(encoding="utf-8"))["global_auto_ess_tau"]
        np.testing.assert_allclose(target, row.global_auto_ess_tau, rtol=0, atol=1e-12)
        parent_targets.setdefault(row.method, []).append(target)
    parent_ceiling = 0.845101132406299
    fractions = []
    for method in TABLE1["NICO++ parent"]:
        values = parent_targets[method]
        assert len(set(values)) == 1
        fractions.append(100 * values[0] / parent_ceiling)
    np.testing.assert_array_equal(np.round(fractions, 2), [50.95,43.06])
    t2 = pd.read_csv(EVIDENCE/"direction1_optimization/temperature_selection.csv")
    np.testing.assert_allclose(t2.test_wga_pct.dropna().to_numpy().round(2), [71.11,67.78,57.33,56.67,61.33])
    same_ess = pd.read_csv(EVIDENCE/"audit_a_permutation/same_ess_comparison.csv")
    np.testing.assert_allclose(same_ess.group_tv_pp.round(2), [.55,.38])
    print("Verified the calibration table against 24 prediction files, the archived temperature table against the validation replay,"
          " and Matched versus Per-Class group TV in Figure 1's analysis.")
    print(f"Parent NICO++ target-implied relative ESS: {fractions[0]:.2f}% -> {fractions[1]:.2f}%.")


def main():
    manifest = ROOT/"REPRODUCIBILITY_MANIFEST.json"
    if manifest.is_file():
        for path, digest in json.loads(manifest.read_text(encoding="utf-8"))["sha256"].items():
            assert file_hash(ROOT/path) == digest, path
    commands = [
        ["-m", "pytest", "-q", "-p", "no:cacheprovider", str(REV/"tests")],
        [str(REV/"run_audit_a_permutation.py")],
        [str(REV/"run_direction1_cpu_followup.py")],
        [str(REV/"audit_abc_experiments.py")],
        [str(REV/"make_direction1_paper_figures.py")],
        [str(REV/"render_assignment_revision.py")],
    ]
    for command in commands:
        subprocess.run([sys.executable,*command],cwd=ROOT,check=True)
    verify_tables()


if __name__ == "__main__":
    main()
