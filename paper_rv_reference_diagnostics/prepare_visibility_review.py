"""Prepare a local blinded review of every aligned/conflicting rendering in the paired cohort."""
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data/roadvehicles/data/final_dataset"


def main():
    m = pd.read_parquet(DATA / "composite_manifest.parquet")
    t = m.loc[(m.split == "test") & m.group_role.isin(["bias_aligned", "bias_conflicting"])]
    valid = t.groupby("foreground_instance_id").group_role.nunique()
    cohort = t.loc[t.foreground_instance_id.isin(valid[valid == 2].index)].copy()
    assert cohort.foreground_instance_id.nunique() == 391
    rng = np.random.default_rng(83091)
    order = rng.permutation(len(cohort))
    cohort = cohort.sort_values("img_id").iloc[order].reset_index(drop=True)
    cohort["review_id"] = [f"V{i:04d}" for i in range(1, len(cohort) + 1)]
    ratings = cohort[["review_id"]].copy()
    for name in ["visible_vehicle_class", "visibility", "secondary_object_or_rendering_issue", "comment"]:
        ratings[name] = ""
    guide = """RoadVehicles review of visible vehicle targets

Work independently. Use one fresh copy of ratings.csv per rater.
Inspect the JPEG named for each review_id. Record the vehicle depicted by the
pasted foreground: car, motorcycle, truck, bicycle, other, or unclear.
Record visibility as clear, partial, or unidentifiable. If you cannot
separate the pasted foreground from a scene object, record unclear.
Briefly describe any secondary vehicle, prominent person, clipping or other
rendering issue. Do not infer the class from the scene. Leave test predictions,
source filenames, and the coordinator key closed until both ratings are locked.
This local review copy contains research images; redistribution is unresolved.
"""
    with ZipFile(HERE / "visibility_review_local.zip", "w", compression=ZIP_STORED) as z:
        z.writestr("INSTRUCTIONS.txt", guide)
        z.writestr("ratings.csv", ratings.to_csv(index=False))
        for item in cohort.itertuples():
            z.write(DATA / item.img_filename, f"images/{item.review_id}.jpg")
    key = ["review_id", "img_id", "foreground_instance_id", "class_name", "group_role"]
    cohort[key].to_csv(HERE / "visibility_coordinator_key.csv", index=False)
    print(f"{len(cohort)} blinded renderings; {len(valid[valid == 2])} eligible foregrounds.")


if __name__ == "__main__":
    main()
