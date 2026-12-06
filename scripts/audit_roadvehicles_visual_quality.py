"""Read-only pixel audit with reproducible, stratified visual review samples."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import time
from zipfile import ZipFile

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageOps

ARCHIVE = None
ARCHIVE_MEMBERS = {}


def configure_archive(path):
    global ARCHIVE, ARCHIVE_MEMBERS
    if path:
        ARCHIVE = ZipFile(path)
        ARCHIVE_MEMBERS = {
            name.split("final_dataset/", 1)[1]: name
            for name in ARCHIVE.namelist()
            if "final_dataset/" in name and not name.endswith("/")
        }


def image_bytes(root, filename):
    if ARCHIVE is not None and filename in ARCHIVE_MEMBERS:
        return ARCHIVE.read(ARCHIVE_MEMBERS[filename])
    return (root / filename).read_bytes()


def inspect_image(item):
    root, row = item
    result = {"img_id": int(row["img_id"]), "img_filename": row["img_filename"],
              "split": int(row["split"]), "y": int(row["y"]),
              "place": int(row["place"]), "group_id": int(row["y"])*8+int(row["place"])}
    path = root / row["img_filename"]
    if not path.is_file() and row["img_filename"] not in ARCHIVE_MEMBERS:
        return dict(result, status="missing", reasons="missing_local_file")
    try:
        raw = image_bytes(root, row["img_filename"])
        with Image.open(io.BytesIO(raw)) as im:
            im.verify()
        with Image.open(io.BytesIO(raw)) as im:
            im.load()
            rgb = np.asarray(im.convert("RGB"))
        h, w = rgb.shape[:2]
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        reasons = []
        hard = []
        if (w, h) != (256, 256):
            hard.append("unexpected_dimensions")
        std = float(gray.std())
        if gray.max() - int(gray.min()) <= 3:
            hard.append("near_constant_image")
        dark = float((gray <= 8).mean())
        bright = float((gray >= 247).mean())
        if dark >= .98:
            hard.append("almost_entirely_black")
        if bright >= .98:
            hard.append("almost_entirely_white")
        if dark >= .6:
            reasons.append("mostly_dark")
        if bright >= .6:
            reasons.append("mostly_bright")
        lap = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        if lap < 30:
            reasons.append("low_global_detail")
        fg_lap = fg_std = fg_short = np.nan
        if pd.notna(row.get("placement_anchor")):
            ax, ay = json.loads(row["placement_anchor"])
            fw = int(round(float(row["norm_bbox_w"])*w))
            fh = int(round(float(row["norm_bbox_h"])*h))
            left, top = int(ax)-fw//2, int(ay)-fh
            crop = gray[max(0, top):min(h, top+fh), max(0, left):min(w, left+fw)]
            fg_short = min(fw, fh)
            if crop.size:
                fg_lap = float(cv2.Laplacian(crop, cv2.CV_64F).var())
                fg_std = float(crop.std())
                if fg_lap < 30:
                    reasons.append("low_detail_in_foreground_bbox")
                if fg_std < 15:
                    reasons.append("low_contrast_in_foreground_bbox")
            if fg_short < 28:
                reasons.append("thin_foreground_bbox")
            if float(row["mask_area_frac"]) < .015:
                reasons.append("small_foreground_mask")
        sha = hashlib.sha256(raw).hexdigest()
        if row.get("output_sha256") and sha != row["output_sha256"]:
            hard.append("manifest_hash_mismatch")
        return dict(result, status="failed" if hard else "review" if reasons else "readable",
                    reasons="|".join(hard + reasons), width=w, height=h, bytes=len(raw),
                    sha256=sha, luminance_std=std, dark_fraction=dark, bright_fraction=bright,
                    laplacian_variance=lap, foreground_bbox_laplacian=fg_lap,
                    foreground_bbox_std=fg_std, foreground_bbox_short_side=fg_short)
    except Exception as exc:
        return dict(result, status="failed", reasons="decode_error",
                    error=f"{type(exc).__name__}: {exc}")


def contact_sheets(rows, root, out, prefix, label):
    files = []
    records = rows.to_dict("records")
    for start in range(0, len(records), 24):
        batch = records[start:start+24]
        sheet = Image.new("RGB", (6*224, 40+4*252), "white")
        draw = ImageDraw.Draw(sheet)
        draw.text((8, 8), label, fill="black")
        for i, row in enumerate(batch):
            x, y = (i % 6)*224, 40+(i//6)*252
            try:
                with Image.open(io.BytesIO(image_bytes(root, row["img_filename"]))) as im:
                    thumb = ImageOps.contain(im.convert("RGB"), (220, 220))
                sheet.paste(thumb, (x+(224-thumb.width)//2, y))
            except Exception:
                draw.text((x+8, y+8), "UNREADABLE", fill="red")
            draw.text((x+3, y+222),
                      f"id={row['img_id']} g={row['group_id']} split={row['split']}", fill="black")
            draw.text((x+3, y+235), row.get("reasons", "")[:32], fill="black")
        name = f"{prefix}_{start//24+1:02d}.jpg"
        sheet.save(out/name, quality=95)
        files.append(name)
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--archive", type=Path)
    args = parser.parse_args()
    configure_archive(args.archive)
    start = time.perf_counter()
    root = args.dataset.resolve()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    metadata = pd.read_csv(root/"metadata.csv")
    manifest = pd.read_parquet(root/"composite_manifest.parquet")
    columns = ["img_id", "placement_anchor", "norm_bbox_w", "norm_bbox_h",
               "mask_area_frac", "output_sha256", "foreground_instance_id"]
    joined = metadata.merge(manifest[columns], on="img_id", how="left", validate="one_to_one")
    cv2.setNumThreads(1)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(inspect_image, ((root, r) for r in joined.to_dict("records"))))
    audit = pd.DataFrame(results)
    audit.to_csv(out/"image_audit.csv", index=False)
    present = audit[audit.status != "missing"]
    available = present[present.status != "failed"]
    # Fixed random seed and equal counts per available split and group.
    sample = available.groupby(["split", "group_id"], group_keys=False).sample(n=2, random_state=42)
    sample = sample.sort_values(["group_id", "split", "img_id"])
    sample.to_csv(out/"random_review_sample.csv", index=False)
    flagged = present[present.status.isin(["failed", "review"])]
    flagged.to_csv(out/"flagged_images.csv", index=False)
    audit.groupby(["split", "group_id", "status"]).size().rename("count").reset_index().to_csv(
        out/"counts_by_split_group.csv", index=False)
    sheets = contact_sheets(sample, root, out, "random", "Random sample - 2 images per split/group - seed 42")
    sheets += contact_sheets(flagged.head(240), root, out, "flagged",
                             "Pixel heuristic flags - human review required")
    worst = available.nsmallest(48, "foreground_bbox_laplacian")
    sheets += contact_sheets(worst, root, out, "lowest_detail", "Lowest foreground bbox detail - not confirmed defects")
    reason_counts = audit.reasons.str.split("|").explode()
    summary = dict(dataset_root=str(root), archive=str(args.archive.resolve()) if args.archive else None,
                   expected_rows=len(audit), status_counts=audit.status.value_counts().to_dict(),
                   scanned_files=len(present), random_review_images=len(sample),
                   reason_counts=reason_counts[reason_counts != ""].value_counts().to_dict(),
                   split_counts=audit.groupby(["split", "status"]).size().unstack(fill_value=0).to_dict("index"),
                   duplicate_decoded_file_hashes=int(present.sha256.dropna().duplicated().sum()),
                   elapsed_seconds=round(time.perf_counter()-start, 2), contact_sheets=sheets,
                   thresholds={"global_laplacian_below":30,"bbox_laplacian_below":30,
                               "bbox_std_below":15,"bbox_short_side_below":28,"mask_area_below":.015},
                   limitations=["Pixel thresholds select candidates for human review.",
                                "Bounding-box metrics include background pixels.",
                                "Missing local files are unscanned, not visually defective.",
                                "No semantic model or external image service was used."])
    (out/"summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
