"""Export a portable test recipe and the six original ERM prediction files."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import zipfile

import pandas as pd


def sha(data):
    return hashlib.sha256(data).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("repo", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.archive) as archive:
        directory = "data/final_dataset/"
        provenance = archive.read(directory + "composite_manifest.parquet")
        table = pd.read_parquet(io.BytesIO(provenance)).query("split == 'test'").sort_values("img_id")
        fields = ["img_id", "img_filename", "y", "place", "group_id", "class_name", "background_name",
                  "output_sha256", "candidate_id", "foreground_instance_id", "foreground_source_image_id",
                  "background_source_id", "seed", "placement_anchor", "scale", "LAB_strength",
                  "alpha_parameters", "shadow_parameters"]
        recipe = table[fields].copy()
        qc = pd.read_csv(archive.open("reports/foreground_qc_report.csv"), dtype={"source_image_id":str})
        recipe = recipe.merge(qc[["foreground_instance_id", "annotation_id", "crop_coords_json", "pad_frac",
                                  "source_image_path", "decision"]], on="foreground_instance_id", validate="many_to_one")
        if len(recipe) != 2880 or not recipe.decision.eq("accepted").all():
            raise ValueError("Foreground QC records do not cover the accepted test sources")
        recipe["foreground_member"] = recipe.pop("source_image_path").map(lambda p: p.split("/data/extracted/foregrounds/")[1])
        recipe = recipe.drop(columns="decision")
        log = [json.loads(line) for line in archive.open("data/work/vlm_audit/audit_log.jsonl")]
        decisions = {(r["candidate_id"], r["output_sha256"]):r["decision"] for r in log}
        recipe["archived_qa_decision"] = [decisions[(r.candidate_id, r.output_sha256)] for r in recipe.itertuples()]
        recipe.to_csv(args.output / "test_manifest.csv", index=False, lineterminator="\n")
        integrity = json.loads(archive.read("reports/archive_integrity.json"))
        origins = {}
        for kind in ("foreground", "background"):
            a = integrity[kind + "_archive"]
            origins[kind] = {key:a[key] for key in ("size_bytes","sha256")}
        renderer_cfg = archive.read("configs/pipeline.yaml")
        (args.output / "production_pipeline.yaml").write_bytes(renderer_cfg)
        hashes = {"archived_composite_manifest.parquet":sha(provenance), "production_pipeline.yaml":sha(renderer_cfg)}
    # Ground truth comes from the frozen recipe. Keep only IDs and predictions in the example.
    labels = {int(r.img_id):(int(r.y),int(r.group_id)) for r in recipe.itertuples()}
    for tag,folder in [("moderate","results/dual_chi2/matrix_c_moderate"),
                       ("hard","results/matrix_c_hard/exact_matrix_c_300ep")]:
        dest = args.output / "predictions" / tag
        dest.mkdir(parents=True, exist_ok=True)
        for seed in (1,2,3):
            src = Path(folder) / f"erm_s{seed}" / "test_predictions.csv"
            blob = (args.repo / src).read_bytes()
            hashes[src.as_posix()] = sha(blob)
            preds = list(csv.DictReader(io.StringIO(blob.decode("utf-8-sig"))))
            if len(preds) != len(labels) or {int(r["img_id"]):(int(r["y_true"]),int(r["group_id"])) for r in preds} != labels:
                raise ValueError(f"IDs or ground truth differ from manifest in {src}")
            with (dest / f"seed{seed}.csv").open("w", encoding="utf-8", newline="") as f:
                out = csv.writer(f,lineterminator="\n")
                out.writerow(["img_id","y_pred"])
                out.writerows((r["img_id"],r["y_pred"]) for r in preds)
    (args.output / "origins.json").write_text(json.dumps({"raw_archives":origins,"input_sha256":hashes},indent=2)+"\n",encoding="utf-8")


if __name__ == "__main__":
    main()
