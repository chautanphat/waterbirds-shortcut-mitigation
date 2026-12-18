"""Compare aligned and conflicting test scenes for the same vehicle cutout."""
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data/roadvehicles/data/final_dataset/composite_manifest.parquet"
RUNS = ROOT / "revision_ot_diagnostics/p1_runs/block_b_hard_bundle/runs/block_b_hard_disjoint"
ARMS = ["B1_erm", "B2_poter_a010", "B3_global_ess_dro", "B4_perclass_dual"]
ROLES = ["bias_aligned", "bias_conflicting"]


def main():
    manifest = pd.read_parquet(MANIFEST)
    test = manifest.loc[manifest.split == "test"].set_index("img_id", verify_integrity=True)
    assert len(test) == 2880
    assert test.groupby("foreground_instance_id").y.nunique().max() == 1
    rows = []
    for arm in ARMS:
        for seed in (1, 2, 3):
            predictions = pd.read_csv(RUNS / f"{arm}_s{seed}" / "test_predictions.csv")
            predictions = predictions.set_index("img_id", verify_integrity=True)
            assert predictions.index.sort_values().equals(test.index.sort_values())
            scored = test.join(predictions[["y_true", "y_pred", "group_id", "correct"]], rsuffix="_run")
            assert scored.y.eq(scored.y_true).all() and scored.group_id.eq(scored.group_id_run).all()
            assert scored.correct.eq(scored.y_pred.eq(scored.y_true)).all()
            cell = scored.loc[scored.group_role.isin(ROLES)].groupby(
                ["foreground_instance_id", "class_name", "group_role"]
            ).correct.mean()
            paired = cell.unstack("group_role")[ROLES].dropna().reset_index()
            paired["arm"] = arm
            paired["seed"] = seed
            paired["aligned_minus_conflicting_pp"] = 100 * (
                paired.bias_aligned - paired.bias_conflicting
            )
            rows.append(paired)
    results = pd.concat(rows, ignore_index=True)
    results.to_csv(Path(__file__).with_name("paired_foreground_context.csv"), index=False)
    print(results.groupby(["arm", "seed"]).aligned_minus_conflicting_pp.mean().unstack().round(2))
    print(results.groupby("arm")[ROLES].mean().mul(100).round(2))
    print(rows[0].class_name.value_counts())


if __name__ == "__main__":
    main()
