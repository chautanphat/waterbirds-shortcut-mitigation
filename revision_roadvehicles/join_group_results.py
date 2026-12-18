"""Join reconstructed training exposure to compatible archived CE test outcomes."""
from pathlib import Path

import numpy as np
import pandas as pd

root = Path(__file__).resolve().parent
cells = pd.read_csv(root / "source_exposure.csv")
meta = pd.read_parquet(root.parent / "data/roadvehicles/data/final_dataset/composite_manifest.parquet")
labels = meta[["group_id", "y", "class_name", "place", "background_name", "group_role"]].drop_duplicates()
assert len(labels) == 32
cells = cells.merge(labels, left_on="group", right_on="group_id", validate="many_to_one")
regime_size = cells.groupby(["regime", "policy"]).n.transform("sum")
class_mass = cells.groupby(["regime", "policy", "y"]).mass.transform("sum")
cells["within_class_mass"] = cells.mass / class_mass
cells["expected_draws"] = regime_size * cells.mass
cells["expected_unique_fraction"] = cells.unique / cells.n
cells["prob_zero_draws"] = np.exp(regime_size * np.log1p(-cells.mass))
cells["stage"] = "offline frozen pre-training sampler reconstruction"
cells["realized_draws"] = np.nan
cells["realized_unique"] = np.nan
# A group diagnostic belongs to the fixed distribution on a manifest and has no training seed.
# Join only compatible CE methods with predictions verified in check_results.py.
policies = {"Default": "Default", "PerClassCE": "PerClass", "FixedCE": "Fixed"}
outcomes = pd.read_csv(root / "accuracy_by_group_seed.csv")
outcomes = outcomes[outcomes.regime.isin(["Hard", "Moderate"]) & outcomes.method.isin(policies)].copy()
outcomes["policy"] = outcomes.method.map(policies)
outcomes["test_correct"] = np.rint(outcomes.acc * outcomes.test_n / 100).astype(int)
outcomes = outcomes.rename(columns={"acc": "test_acc_percent"})
joined = cells.merge(outcomes, on=["regime", "policy", "group"], how="left", validate="one_to_many")
joined.to_csv(root / "exposure_and_ce_outcomes.csv", index=False)
print(f"{len(cells)} distinct group distributions, {len(joined)} distribution/outcome rows")
