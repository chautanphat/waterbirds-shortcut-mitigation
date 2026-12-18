"""Extract CPU features and screen three sampler policies without classifier training."""
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from PIL import Image
import torch
from torchvision import models, transforms

from spawrious_inventory import EVIDENCE, IMAGES

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "baselines" / "poter"))
from ot_reweight import compute_global_auto_ess_weights, compute_ot_potentials

MIN_ESS = 0.15
MIN_OCCUPANCY_RATIO = 0.90
MIN_VALIDATION_PER_GROUP = 20


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def extract_features(frame, checkpoint):
    model = models.resnet50(weights=None)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    model.fc = torch.nn.Identity()
    model = model.to(memory_format=torch.channels_last).eval()
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])
    batches = []
    with torch.inference_mode():
        for start in range(0, len(frame), 32):
            pixels = []
            for relative in frame.image_path.iloc[start:start + 32]:
                with Image.open(IMAGES / relative) as image:
                    pixels.append(transform(image.convert("RGB")))
            batch = torch.stack(pixels).contiguous(memory_format=torch.channels_last)
            batches.append(model(batch).numpy())
            if start % 256 == 0:
                print(f"ResNet-50: {min(start + 32, len(frame))}/{len(frame)} images", flush=True)
    return np.concatenate(batches)


def cell_metrics(train, probabilities, class_mass):
    data = train[["group", "y", "breed", "scene", "conflict"]].copy()
    data["p"] = probabilities
    data["occupancy"] = -np.expm1(len(train) * np.log1p(-probabilities))
    cells = data.groupby(["group", "y", "breed", "scene", "conflict"], as_index=False).agg(
        mass=("p", "sum"), n=("p", "size"), occupancy=("occupancy", "sum")
    )
    count = train.y.value_counts()
    cells["enrichment"] = cells.mass / class_mass / (cells.n / cells.y.map(count))
    return cells.set_index("group")


def screen(train, scores, checkpoint_per_group):
    labels = train.y.to_numpy()
    counts = np.bincount(labels)
    class_mass = 1 / len(counts)
    ceiling = 1 / np.sum(class_mass**2 / counts)
    weights = {}
    rows = []
    by_cell = []
    for arm, target, fixed in (
        ("nominal", 0.43, None),
        ("matched", 0.43 * ceiling / len(train), None),
        ("T1", 0.43, 1.0),
    ):
        w, diag = compute_global_auto_ess_weights(scores, labels, target, 20.0, fixed_temperature=fixed)
        p = w / w.sum()
        p_by_class = np.bincount(labels, weights=p)
        np.testing.assert_allclose(p_by_class, class_mass, rtol=0, atol=1e-12)
        ey = class_mass**2 / (counts * np.bincount(labels, weights=p**2))
        cells = cell_metrics(train, p, class_mass)
        if arm == "nominal":
            nominal_occupancy = cells.occupancy
        cells["occupancy_ratio_nominal"] = cells.occupancy / nominal_occupancy
        conflict = cells[cells.conflict]
        ess = 1 / np.dot(p, p)
        residual = None if fixed is not None else abs(ess / len(train) - target)
        feasible = fixed is not None or (diag["target_reached"] and residual < 1e-5)
        minimum_occupancy = float(conflict.occupancy_ratio_nominal.min())
        rows.append(dict(
            arm=arm, T=diag["shared_temp_mad"], ess_over_n=ess / len(train),
            ess_over_ceiling=ess / ceiling, min_class_ess=float(ey.min()),
            max_class_ess=float(ey.max()), per_class_ess=ey.tolist(),
            target_feasible=bool(feasible) if fixed is None else None, residual=residual,
            d1_pass=bool(feasible and ey.min() >= MIN_ESS),
            d2_pass=bool(minimum_occupancy >= MIN_OCCUPANCY_RATIO),
            conflict_mass=float(conflict.mass.sum()), min_conflict_enrichment=float(conflict.enrichment.min()),
            min_conflict_occupancy_ratio=minimum_occupancy, expected_images=float(cells.occupancy.sum()),
        ))
        weights[arm] = p
        by_cell.append(cells.assign(arm=arm))
    eligible = [row for row in rows if row["d1_pass"] and row["d2_pass"]]
    assert rows[1]["target_feasible"], "Matched fallback requires a feasible target"
    preference = {"matched": 2, "nominal": 1, "T1": 0}
    if eligible:
        choice = max(eligible, key=lambda row: (
            row["min_conflict_enrichment"], row["min_conflict_occupancy_ratio"], preference[row["arm"]]
        ))["arm"]
    else:
        choice = "matched"
    pairs = []
    for arm in ("nominal", "T1"):
        diff = weights[arm] - weights["matched"]
        pairs.append(dict(arm=arm, baseline="matched", image_tv=float(np.abs(diff).sum() / 2),
                          group_tv=float(np.abs(np.bincount(train.group, weights=diff)).sum() / 2),
                          conflict_mass_gap=float(diff[train.conflict].sum())))
    low_resolution = checkpoint_per_group < MIN_VALIDATION_PER_GROUP
    separation = any(
        row["arm"] == choice and (row["image_tv"] >= 0.05 or row["group_tv"] >= 0.01
                                  or abs(row["conflict_mass_gap"]) >= 0.01)
        for row in pairs
    )
    result = dict(ess_ceiling=ceiling, selection_images_per_group=checkpoint_per_group,
                  WGA_resolution=1 / checkpoint_per_group, D3_low_resolution=low_resolution,
                  D1_D2_choice=choice, fallback=not eligible,
                  full_choice=choice if low_resolution else None,
                  run_nine_fits_for_incremental_selection=bool(low_resolution and eligible and separation),
                  predicted_vs_matched=("higher WGA" if choice != "matched" else "same policy")
                  if low_resolution else None,
                  metrics=rows, comparisons=pairs)
    probs = train[["archive_member", "y", "group"]].assign(ot_score=scores, **weights)
    return result, probs, pd.concat(by_cell).reset_index()


def main():
    torch.set_num_threads(8)
    manifest_path = EVIDENCE / "manifest.csv"
    manifest = pd.read_csv(manifest_path)
    receipt = json.loads((EVIDENCE / "inventory_receipt.json").read_text(encoding="utf-8"))
    assert digest(manifest_path) == receipt["manifest_sha256"]
    eligible_images = manifest[manifest.split.isin(["train", "ot_reference"])].reset_index(drop=True)
    checkpoint = Path(torch.hub.get_dir()) / "checkpoints/resnet50-0676ba61.pth"
    checkpoint_hash = digest(checkpoint)
    assert checkpoint_hash.startswith("0676ba61")
    for row in eligible_images.itertuples():
        assert digest(IMAGES / row.image_path) == row.sha256
    features = extract_features(eligible_images, checkpoint)
    train_mask = eligible_images.split.eq("train").to_numpy()
    scores = compute_ot_potentials(features[train_mask], eligible_images.y[train_mask],
                                   features[~train_mask], eligible_images.y[~train_mask], device="cpu")
    assert np.isfinite(scores).all()
    train = eligible_images[train_mask].reset_index(drop=True)
    checkpoint_counts = manifest[manifest.split.eq("checkpoint")].groupby("group").size()
    assert len(checkpoint_counts) == 16
    result, probs, groups = screen(train, scores, int(checkpoint_counts.min()))
    result["manifest_sha256"] = digest(manifest_path)
    result["checkpoint_sha256"] = checkpoint_hash
    result["screening_protocol_sha256"] = digest(EVIDENCE / "SCREENING_PROTOCOL.md")
    probs.to_csv(EVIDENCE / "sampling_probabilities.csv", index=False)
    groups.to_csv(EVIDENCE / "group_diagnostics.csv", index=False)
    result["probabilities_sha256"] = digest(EVIDENCE / "sampling_probabilities.csv")
    result["utc_recorded"] = datetime.now(timezone.utc).isoformat()
    (EVIDENCE / "decision.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
