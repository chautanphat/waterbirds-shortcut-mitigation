"""Freeze a 140-image reference-composition pilot using validation metadata only."""
from pathlib import Path

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "revision_roadvehicles/proposed_validation_split.csv"


def main():
    meta = pd.read_csv(SOURCE)
    ref = meta.loc[meta.ot_reference].sort_values("img_id")
    assert len(ref) == 420 and ref.groupby("group_id").size().eq(30).all()
    assert set(ref.component).isdisjoint(meta.loc[meta.pool == "selection", "component"])
    groups = sorted(ref.group_id.unique())
    by_class = {y: [g for g in groups if g // 8 == y] for y in range(4)}
    assert [len(gs) for gs in by_class.values()] == [3, 3, 3, 5]
    records = []
    for rotation in range(15):
        rng = np.random.default_rng(72400 + rotation)
        for cls, cell_ids in by_class.items():
            missing = cell_ids[rotation % len(cell_ids)]
            kept = [g for g in cell_ids if g != missing]
            base, remainder = divmod(10 * len(cell_ids), len(kept))
            extra = set(rng.permutation(kept)[:remainder])
            for group in cell_ids:
                ids = rng.permutation(ref.loc[ref.group_id == group, "img_id"].to_numpy())
                narrow = base + int(group in extra) if group != missing else 0
                for arm, selected in [
                    ("broad", ids[:10]), ("restricted", ids[:narrow]),
                    ("broad_redraw", ids[10:20]),
                ]:
                    records.extend((rotation, arm, cls, group, img) for img in selected)
    result = pd.DataFrame(records, columns=["rotation", "arm", "class", "group_id", "img_id"])
    assert not result.duplicated(["rotation", "arm", "img_id"]).any()
    sets = result.groupby(["rotation", "arm"])
    assert sets.size().eq(140).all()
    assert sets.group_id.nunique().unstack().eq(
        {"broad": 14, "broad_redraw": 14, "restricted": 10}
    ).all().all()
    assert (result.groupby(["rotation", "arm", "class"]).size().unstack().to_numpy()
            == [30, 30, 30, 50]).all()
    result.to_csv(HERE / "reference_pilot_ids.csv", index=False)
    print(f"{len(sets)} verified reference sets of 140 images; 15 matched rotations.")


if __name__ == "__main__":
    main()
