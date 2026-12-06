"""Deep Feature Reweighting (DFR^Val; Kirichenko et al., ICLR 2023) on RoadVehicles 4x8.

Evaluates standard zero-leakage DFR^Val on frozen 2,048-D ResNet-50 features from
the three 300-epoch ERM checkpoints (seeds 1, 2, 3), for both:
  1) last_training.pt (epoch 299) -- exact Kirichenko et al. protocol (no early stopping)
  2) best_validation.pt           -- DFR applied on top of Val-WGA-selected ERM checkpoints

Hyperparameter selection (penalty and C) is performed strictly on a stratified
50/50 split of the group-balanced validation set (30 images/group fit, 30 images/group
tune) by 32-group validation WGA, without touching the held-out test set.
"""

import csv
import hashlib
import json
import statistics
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data" / "roadvehicles" / "data" / "final_dataset"
ERM_ROOT = REPO_ROOT / "results" / "erm_roadvehicles" / "RoadVehicles"
OUT_ROOT = REPO_ROOT / "results" / "dfr_roadvehicles"

CLASSES = ["car", "motorcycle", "truck", "bicycle"]
BACKGROUNDS = [
    "highway",
    "parking_lot",
    "downtown",
    "bridge",
    "construction_site",
    "desert_road",
    "park",
    "forest_path",
]
NUM_GROUPS = 32
SEEDS = [1, 2, 3]
C_GRID = [1.0, 0.7, 0.3, 0.1, 0.07, 0.03, 0.01, 0.003, 0.001]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def group_label(gid: int) -> str:
    y, b = divmod(int(gid), 8)
    return f"g{gid} ({CLASSES[y]}/{BACKGROUNDS[b]})"


class RVDataset(Dataset):
    def __init__(self, df: pd.DataFrame, data_dir: Path):
        self.df = df.reset_index(drop=True)
        self.data_dir = data_dir
        self.tf = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.CenterCrop((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img = Image.open(self.data_dir / row["img_filename"]).convert("RGB")
        x = self.tf(img)
        y = int(row["y"])
        g = int(row["y"]) * 8 + int(row["place"])
        img_id = int(row["img_id"])
        return x, y, g, img_id


def compute_group_metrics(y_true: np.ndarray, y_pred: np.ndarray, g: np.ndarray):
    overall = float((y_true == y_pred).mean() * 100.0)
    per_group = []
    for gid in range(NUM_GROUPS):
        mask = g == gid
        per_group.append(float((y_true[mask] == y_pred[mask]).mean() * 100.0))
    worst_g = int(np.argmin(per_group))
    return overall, per_group[worst_g], worst_g, per_group


@torch.no_grad()
def extract_features_and_baseline(ckpt_path: Path, val_loader, test_loader, device):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    epoch = int(ckpt["epoch"])

    model = models.resnet50(weights=None)
    model.fc = torch.nn.Linear(model.fc.in_features, 4)
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()

    fc_layer = model.fc
    backbone = torch.nn.Sequential(*list(model.children())[:-1])

    def run_loader(loader):
        feats, ys, gs, ids, base_preds = [], [], [], [], []
        for x, y, g, img_id in loader:
            x = x.to(device, non_blocking=True)
            f = backbone(x).flatten(1)
            logits = fc_layer(f)
            pred = logits.argmax(dim=1)
            feats.append(f.cpu().numpy())
            ys.append(y.numpy())
            gs.append(g.numpy())
            ids.append(img_id.numpy())
            base_preds.append(pred.cpu().numpy())
        return (
            np.concatenate(feats, axis=0),
            np.concatenate(ys, axis=0),
            np.concatenate(gs, axis=0),
            np.concatenate(ids, axis=0),
            np.concatenate(base_preds, axis=0),
        )

    x_val, y_val, g_val, id_val, p_val = run_loader(val_loader)
    x_test, y_test, g_test, id_test, p_test = run_loader(test_loader)

    val_avg, val_wga, val_wg, _ = compute_group_metrics(y_val, p_val, g_val)
    test_avg, test_wga, test_wg, test_per_group = compute_group_metrics(y_test, p_test, g_test)
    baseline = {
        "epoch": epoch,
        "val_avg_percent": round(val_avg, 4),
        "val_wga_percent": round(val_wga, 4),
        "val_worst_group": group_label(val_wg),
        "test_avg_percent": round(test_avg, 4),
        "test_wga_percent": round(test_wga, 4),
        "test_worst_group": group_label(test_wg),
        "per_group_test_acc_percent": [round(v, 4) for v in test_per_group],
    }
    return (x_val, y_val, g_val, id_val), (x_test, y_test, g_test, id_test), baseline


def stratified_half_split(g: np.ndarray, split_seed: int):
    rng = np.random.default_rng(split_seed)
    fit_idx, tune_idx = [], []
    for gid in range(NUM_GROUPS):
        idx = np.where(g == gid)[0]
        perm = rng.permutation(idx)
        half = len(perm) // 2
        fit_idx.append(perm[:half])
        tune_idx.append(perm[half:])
    return np.concatenate(fit_idx), np.concatenate(tune_idx)


def fit_logreg(x_tr, y_tr, penalty: str, c_val: float, random_state: int):
    if penalty == "l2":
        clf = LogisticRegression(
            penalty="l2",
            C=c_val,
            solver="lbfgs",
            max_iter=2000,
            random_state=random_state,
        )
    elif penalty == "l1":
        clf = LogisticRegression(
            penalty="l1",
            C=c_val,
            solver="liblinear",
            max_iter=1000,
            random_state=random_state,
        )
    else:
        raise ValueError(f"Unsupported penalty: {penalty}")
    clf.fit(x_tr, y_tr)
    return clf


def run_dfr_val(x_val, y_val, g_val, x_test, y_test, g_test, seed: int):
    """Standard zero-leakage DFR^Val (Kirichenko et al., ICLR 2023)."""
    fit_idx, tune_idx = stratified_half_split(g_val, split_seed=1000 + seed)

    scaler_half = StandardScaler()
    x_fit_s = scaler_half.fit_transform(x_val[fit_idx])
    y_fit = y_val[fit_idx]
    x_tune_s = scaler_half.transform(x_val[tune_idx])
    y_tune = y_val[tune_idx]
    g_tune = g_val[tune_idx]
    x_test_half_s = scaler_half.transform(x_test)

    tuning_log = []
    best_by_penalty = {}
    overall_best = None

    for penalty in ["l2", "l1"]:
        best_p = None
        for c_val in C_GRID:
            clf = fit_logreg(x_fit_s, y_fit, penalty=penalty, c_val=c_val, random_state=seed)
            pred_tune = clf.predict(x_tune_s)
            tune_avg, tune_wga, tune_wg, _ = compute_group_metrics(y_tune, pred_tune, g_tune)
            rec = {
                "penalty": penalty,
                "C": c_val,
                "val_tune_avg_percent": round(tune_avg, 4),
                "val_tune_wga_percent": round(tune_wga, 4),
                "val_tune_worst_group": group_label(tune_wg),
                "clf_half": clf,
            }
            tuning_log.append({k: v for k, v in rec.items() if k != "clf_half"})
            key = (tune_wga, tune_avg)
            if best_p is None or key > (best_p["val_tune_wga_percent"], best_p["val_tune_avg_percent"]):
                best_p = rec
            if overall_best is None or key > (overall_best["val_tune_wga_percent"], overall_best["val_tune_avg_percent"]):
                overall_best = rec
        best_by_penalty[penalty] = best_p

    # Evaluate both half-only (strict 960-sample fit) and full-val refit (Kirichenko et al. standard 1,920-sample refit)
    def finalize(best_rec):
        penalty = best_rec["penalty"]
        c_val = best_rec["C"]

        # Half-val control
        clf_half = best_rec["clf_half"]
        p_test_half = clf_half.predict(x_test_half_s)
        half_avg, half_wga, half_wg, _ = compute_group_metrics(y_test, p_test_half, g_test)

        # Full balanced val refit (exact Kirichenko et al. DFR^Val; RoadVehicles val is already 60/group x 32)
        scaler_full = StandardScaler()
        x_val_full_s = scaler_full.fit_transform(x_val)
        x_test_full_s = scaler_full.transform(x_test)
        clf_full = fit_logreg(x_val_full_s, y_val, penalty=penalty, c_val=c_val, random_state=seed)
        probs_test = clf_full.predict_proba(x_test_full_s)
        preds_test = probs_test.argmax(axis=1)
        confs_test = probs_test.max(axis=1)

        test_avg, test_wga, test_wg, test_per_group = compute_group_metrics(y_test, preds_test, g_test)
        cm = [[0] * 4 for _ in range(4)]
        for yt, yp in zip(y_test, preds_test):
            cm[int(yt)][int(yp)] += 1
        per_class_recall = {CLASSES[c]: round(100.0 * cm[c][c] / sum(cm[c]), 2) for c in range(4)}

        summary = {
            "selected_penalty": penalty,
            "selected_C": c_val,
            "val_tune_n": int(len(tune_idx)),
            "val_tune_avg_percent": best_rec["val_tune_avg_percent"],
            "val_tune_wga_percent": best_rec["val_tune_wga_percent"],
            "val_tune_worst_group": best_rec["val_tune_worst_group"],
            "half_fit_test_avg_percent": round(half_avg, 4),
            "half_fit_test_wga_percent": round(half_wga, 4),
            "half_fit_test_worst_group": group_label(half_wg),
            "test_n": int(len(y_test)),
            "test_overall_acc_percent": round(test_avg, 4),
            "test_wga_32group_percent": round(test_wga, 4),
            "test_worst_group": group_label(test_wg),
            "confusion_matrix": cm,
            "classes": CLASSES,
            "per_class_recall_percent": per_class_recall,
            "per_group_test_acc_percent": [round(v, 4) for v in test_per_group],
        }
        return summary, preds_test, confs_test

    best_l2_res, l2_preds, l2_confs = finalize(best_by_penalty["l2"])
    best_l1_res, l1_preds, l1_confs = finalize(best_by_penalty["l1"])
    primary_res, primary_preds, primary_confs = (
        (best_l2_res, l2_preds, l2_confs)
        if overall_best["penalty"] == "l2"
        else (best_l1_res, l1_preds, l1_confs)
    )
    return {
        "primary": primary_res,
        "l2_only": best_l2_res,
        "l1_only": best_l1_res,
        "tuning_grid": tuning_log,
    }, primary_preds, primary_confs


def plot_3seed_heatmap(rows: list, role_grid: np.ndarray, title: str, out_png: Path):
    mats = [np.array([r[f"test_g{g}_acc_percent"] for g in range(NUM_GROUPS)]).reshape(4, 8) for r in rows]
    stack = np.stack(mats, axis=0)
    mean_m = stack.mean(axis=0)
    sd_m = stack.std(axis=0, ddof=1)

    fig, ax = plt.subplots(figsize=(11.5, 4.8), dpi=180)
    im = ax.imshow(mean_m, cmap="RdYlGn", vmin=65, vmax=100, aspect="auto")
    cbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cbar.set_label("Test Accuracy (%)")

    ax.set_xticks(range(8))
    ax.set_xticklabels([b.replace("_", "\n") for b in BACKGROUNDS], fontsize=9)
    ax.set_yticks(range(4))
    ax.set_yticklabels(CLASSES, fontsize=10, fontweight="bold")
    ax.set_title(title, fontsize=12, fontweight="bold", pad=12)

    for r in range(4):
        for c in range(8):
            val = mean_m[r, c]
            sd = sd_m[r, c]
            role = role_grid[r, c]
            color = "black" if 76 <= val <= 96 else "white"
            ax.text(c, r, f"{val:.1f}±{sd:.1f}\n[{role}]", ha="center", va="center", fontsize=8.2, color=color, fontweight="bold")

    fig.tight_layout()
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved heatmap: {out_png}")


def main():
    t0 = time.time()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running DFR^Val on RoadVehicles (device={device})")

    meta_path = DATA_DIR / "metadata.csv"
    local_sha = sha256_file(meta_path)
    meta_df = pd.read_csv(meta_path)
    val_df = meta_df[meta_df["split"] == 1].reset_index(drop=True)
    test_df = meta_df[meta_df["split"] == 2].reset_index(drop=True)

    val_loader = DataLoader(RVDataset(val_df, DATA_DIR), batch_size=128, shuffle=False, num_workers=0)
    test_loader = DataLoader(RVDataset(test_df, DATA_DIR), batch_size=128, shuffle=False, num_workers=0)

    # Matrix C roles from train counts
    tr = meta_df[meta_df["split"] == 0]
    counts = tr.groupby(["y", "place"]).size().unstack().to_numpy()
    role_grid = np.empty((4, 8), dtype=object)
    for r in range(4):
        for c in range(8):
            if counts[r, c] == 72:
                role_grid[r, c] = "C"
            elif counts[r, c] >= 288:
                role_grid[r, c] = "A"
            else:
                role_grid[r, c] = "N"

    audit = {"metadata_sha256": local_sha, "variants": {}}
    summary_rows = []

    for variant_key, ckpt_name, label in [
        ("dfr_last", "last_training.pt", "DFR^Val (from ERM epoch 299)"),
        ("dfr_bestval", "best_validation.pt", "DFR^Val (from ERM best_validation)"),
    ]:
        print(f"\n================ {label} ================")
        variant_runs = []
        variant_csv_rows = []

        for seed in SEEDS:
            run_dir = ERM_ROOT / f"ERM_RV_ep300_seed{seed}"
            cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
            assert cfg["metadata_sha256"] == local_sha, f"Metadata SHA mismatch for seed {seed}"

            (x_val, y_val, g_val, id_val), (x_test, y_test, g_test, id_test), baseline = extract_features_and_baseline(
                run_dir / ckpt_name, val_loader, test_loader, device
            )
            dfr_res, preds_test, confs_test = run_dfr_val(
                x_val, y_val, g_val, x_test, y_test, g_test, seed=seed
            )

            prim = dfr_res["primary"]
            print(
                f"  Seed {seed} (ep={baseline['epoch']}): "
                f"ERM test={baseline['test_avg_percent']:.2f}% / WGA={baseline['test_wga_percent']:.2f}%  -->  "
                f"DFR ({prim['selected_penalty']}, C={prim['selected_C']}) "
                f"val_tune_WGA={prim['val_tune_wga_percent']:.2f}% | "
                f"test_avg={prim['test_overall_acc_percent']:.2f}%, test_WGA={prim['test_wga_32group_percent']:.2f}% ({prim['test_worst_group']}) "
                f"[half-only WGA={prim['half_fit_test_wga_percent']:.2f}%]"
            )

            # Save per-seed eval JSON & predictions CSV
            eval_payload = {
                "variant": variant_key,
                "source_erm_run": run_dir.name,
                "source_checkpoint": ckpt_name,
                "checkpoint_epoch": baseline["epoch"],
                "seed": seed,
                "metadata_sha256_matches_local": True,
                "erm_baseline": baseline,
                **prim,
                "l2_only_test_avg_percent": dfr_res["l2_only"]["test_overall_acc_percent"],
                "l2_only_test_wga_percent": dfr_res["l2_only"]["test_wga_32group_percent"],
                "l1_only_test_avg_percent": dfr_res["l1_only"]["test_overall_acc_percent"],
                "l1_only_test_wga_percent": dfr_res["l1_only"]["test_wga_32group_percent"],
            }
            (OUT_ROOT / f"test_eval_{variant_key}_seed{seed}.json").write_text(
                json.dumps(eval_payload, indent=2), encoding="utf-8"
            )
            with (OUT_ROOT / f"test_predictions_{variant_key}_seed{seed}.csv").open("w", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh)
                w.writerow(["img_id", "y_true", "y_pred", "group_id", "correct", "confidence"])
                for img_id, yt, yp, gid, cf in zip(id_test, y_test, preds_test, g_test, confs_test):
                    w.writerow([int(img_id), int(yt), int(yp), int(gid), int(yt == yp), f"{float(cf):.6f}"])

            row = {
                "run_name": f"{variant_key.upper()}_RV_seed{seed}",
                "method": variant_key,
                "seed": seed,
                "epochs_completed": 300,
                "best_epoch_zero_based": baseline["epoch"],
                "val_avg_percent": prim["val_tune_avg_percent"],
                "val_wga_percent": prim["val_tune_wga_percent"],
                "val_worst_group": prim["val_tune_worst_group"],
                "test_avg_percent": prim["test_overall_acc_percent"],
                "test_wga_percent": prim["test_wga_32group_percent"],
                "test_worst_group": prim["test_worst_group"],
                "run_directory": str(run_dir),
            }
            for g in range(NUM_GROUPS):
                row[f"test_g{g}_acc_percent"] = prim["per_group_test_acc_percent"][g]
            summary_rows.append(row)
            variant_csv_rows.append(row)
            variant_runs.append({"seed": seed, "erm_baseline": baseline, **dfr_res})

        # Aggregate stats + Matrix C breakdown
        avgs = [r["test_avg_percent"] for r in variant_csv_rows]
        wgas = [r["test_wga_percent"] for r in variant_csv_rows]
        half_wgas = [r["primary"]["half_fit_test_wga_percent"] for r in variant_runs]
        half_avgs = [r["primary"]["half_fit_test_avg_percent"] for r in variant_runs]
        l2_wgas = [r["l2_only"]["test_wga_32group_percent"] for r in variant_runs]
        l1_wgas = [r["l1_only"]["test_wga_32group_percent"] for r in variant_runs]

        print(f"\n  >>> Aggregate [{label}] (n=3):")
        print(f"      Test Avg (full-val refit): {statistics.mean(avgs):.2f}% ± {statistics.stdev(avgs):.2f}%")
        print(f"      Test WGA (full-val refit): {statistics.mean(wgas):.2f}% ± {statistics.stdev(wgas):.2f}%")
        print(f"      Test Avg (half-val only) : {statistics.mean(half_avgs):.2f}% ± {statistics.stdev(half_avgs):.2f}%")
        print(f"      Test WGA (half-val only) : {statistics.mean(half_wgas):.2f}% ± {statistics.stdev(half_wgas):.2f}%")
        print(f"      [L2-only Test WGA: {statistics.mean(l2_wgas):.2f}% ± {statistics.stdev(l2_wgas):.2f}% | L1-only Test WGA: {statistics.mean(l1_wgas):.2f}% ± {statistics.stdev(l1_wgas):.2f}%]")

        role_summary = {}
        for role_code, role_name in [("A", "Bias-aligned [A]"), ("N", "Neutral [N]"), ("C", "Bias-conflicting [C]")]:
            gids = [r * 8 + c for r in range(4) for c in range(8) if role_grid[r, c] == role_code]
            seed_means = [statistics.mean(row[f"test_g{g}_acc_percent"] for g in gids) for row in variant_csv_rows]
            role_summary[role_code] = {
                "mean": round(statistics.mean(seed_means), 2),
                "sd": round(statistics.stdev(seed_means), 2),
                "per_seed": [round(v, 2) for v in seed_means],
            }
            print(f"      {role_name:22s}: {statistics.mean(seed_means):.2f}% ± {statistics.stdev(seed_means):.2f}%")

        audit["variants"][variant_key] = {
            "label": label,
            "checkpoint": ckpt_name,
            "aggregate": {
                "test_avg_mean": round(statistics.mean(avgs), 2),
                "test_avg_sd": round(statistics.stdev(avgs), 2),
                "test_wga_mean": round(statistics.mean(wgas), 2),
                "test_wga_sd": round(statistics.stdev(wgas), 2),
                "half_fit_test_avg_mean": round(statistics.mean(half_avgs), 2),
                "half_fit_test_wga_mean": round(statistics.mean(half_wgas), 2),
                "roles": role_summary,
            },
            "runs": variant_runs,
        }

        plot_3seed_heatmap(
            variant_csv_rows,
            role_grid,
            f"{label} on RoadVehicles (Seeds 1, 2, 3 Mean ± SD Test Accuracy)",
            OUT_ROOT / f"{variant_key}_4x8_heatmap_seeds123.png",
        )

    out_csv = OUT_ROOT / "summary_roadvehicles.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)
    (OUT_ROOT / "dfr_detailed_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(f"\nSaved summary: {out_csv}")
    print(f"Saved audit:   {OUT_ROOT / 'dfr_detailed_audit.json'}")
    print(f"Total elapsed: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
