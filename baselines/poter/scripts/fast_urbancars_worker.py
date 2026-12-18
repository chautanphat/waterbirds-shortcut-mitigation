"""Fast FP16 worker for UrbanCars (CVPR 2023, 2x2x2 = 8 multi-shortcut groups).

Strict zero-leakage protocol (Advisor Point #3):
  - Official train split (~8,000 images): ZERO training group labels used (only y in {0: urban, 1: country}).
  - Official val split (~500 balanced images, 8 groups): deterministically partitioned 50/50 per group
    into strictly disjoint `val_ref` (OT reference for POTER / Auto-ESS / Dual-chi2) and `val_select`
    (checkpoint selection by 8-group WGA, tie-break Avg).
  - Official test split (~500 balanced images, 8 groups): untouched until final 1-shot evaluation.

Reuses the exact verified shift-invariant float64 `chi2_fast_dro_loss`, `compute_auto_ess_weights`,
`compute_global_auto_ess_weights`, and ResNet-50 FP16 AMP recipe from Matrix C-Hard / Moderate.
"""

import argparse
import csv
import hashlib
import io
import json
import os
import pathlib
import re
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision
from PIL import Image
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
SCRIPTS_DIR = pathlib.Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from fast_matrix_c_hard_worker import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    build_tensor_train_transform,
    chi2_fast_dro_loss,
    make_resnet50,
    normalize_u8_batch,
    set_seed,
    sha256_file,
)
from ot_reweight import (
    compute_auto_ess_weights,
    compute_global_auto_ess_weights,
    compute_ot_potentials,
    compute_sample_weights,
)

# 8 groups: group_id = y * 4 + bg * 2 + co
# y  : 0 = urban car, 1 = country car
# bg : 0 = urban bg,  1 = country bg
# co : 0 = urban co_occur_obj, 1 = country co_occur_obj
CLASS_NAMES = ("urban", "country")
GROUP_NAMES = (
    "g0 (urban_car/urban_bg/urban_co [AA])",
    "g1 (urban_car/urban_bg/country_co [AC])",
    "g2 (urban_car/country_bg/urban_co [CA])",
    "g3 (urban_car/country_bg/country_co [CC])",
    "g4 (country_car/urban_bg/urban_co [CC])",
    "g5 (country_car/urban_bg/country_co [CA])",
    "g6 (country_car/country_bg/urban_co [AC])",
    "g7 (country_car/country_bg/country_co [AA])",
)
# Role codes: AA=aligned, AC=co-obj conflict, CA=bg conflict, CC=double conflict
GROUP_ROLES = ("AA", "AC", "CA", "CC", "CC", "CA", "AC", "AA")
CONFLICTING_GROUPS = {1, 2, 3, 4, 5, 6}

_DIR_PATTERN = re.compile(
    r"obj-(urban|country)_bg-(urban|country)_co_occur_obj-(urban|country)",
    re.IGNORECASE,
)


def parse_group_from_path(rel_path: str):
    """Parse (y, bg, co, group_id) from official Whac-A-Mole UrbanCars folder/file naming."""
    m = _DIR_PATTERN.search(rel_path.replace("\\", "/"))
    if not m:
        return None
    y = 0 if m.group(1).lower() == "urban" else 1
    bg = 0 if m.group(2).lower() == "urban" else 1
    co = 0 if m.group(3).lower() == "urban" else 1
    return y, bg, co, y * 4 + bg * 2 + co


def resolve_urbancars_root(root_dir: pathlib.Path) -> pathlib.Path:
    """Locate directory containing train/, val/, test/ splits of UrbanCars."""
    root = pathlib.Path(root_dir)
    candidates = [
        root,
        root / "bg-0.95_co_occur_obj-0.95",
        root / "urbancars" / "bg-0.95_co_occur_obj-0.95",
        root / "urbancars",
    ]
    for c in candidates:
        if all((c / s).is_dir() for s in ("train", "val", "test")):
            return c
    for dirpath, dirnames, _ in os.walk(root, followlinks=True):
        if {"train", "val", "test"}.issubset(set(dirnames)):
            return pathlib.Path(dirpath)
    raise FileNotFoundError(
        f"Could not find UrbanCars train/val/test directories under {root}."
    )


def build_or_load_manifest(uc_root: pathlib.Path, out_csv: pathlib.Path, split_seed: int = 0) -> pd.DataFrame:
    """Index official UrbanCars train/val/test and lock disjoint 50/50 Val-Ref / Val-Select split."""
    if out_csv.is_file():
        df = pd.read_csv(out_csv)
        return df

    uc_root = resolve_urbancars_root(uc_root)
    rows = []
    for split_name in ("train", "val", "test"):
        split_dir = uc_root / split_name
        img_files = sorted(
            p for p in split_dir.rglob("*")
            if p.is_file()
            and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
            and "mask" not in p.name.lower()
        )
        for p in img_files:
            rel = p.relative_to(uc_root).as_posix()
            parsed = parse_group_from_path(rel)
            if parsed is None:
                continue
            y, bg, co, gid = parsed
            rows.append({
                "rel_path": rel,
                "orig_split": split_name,
                "y": y,
                "bg": bg,
                "co": co,
                "group_id": gid,
                "role": GROUP_ROLES[gid],
            })

    if not rows:
        raise RuntimeError(
            f"No valid UrbanCars images matching obj-*_bg-*_co_occur_obj-* found under {uc_root}!"
        )

    df = pd.DataFrame(rows).sort_values(["orig_split", "group_id", "rel_path"]).reset_index(drop=True)
    df["img_id"] = np.arange(len(df), dtype=np.int64)

    # Strictly verify all 8 groups exist in every split
    for sp in ("train", "val", "test"):
        present = set(df.loc[df["orig_split"] == sp, "group_id"].unique().tolist())
        missing = sorted(set(range(8)) - present)
        if missing:
            raise RuntimeError(f"UrbanCars split '{sp}' is missing groups: {missing}")

    # Deterministic 50/50 per-group partition of official `val` -> `val_ref` vs `val_select`
    rng = np.random.default_rng(split_seed)
    protocol_split = df["orig_split"].to_numpy().copy()
    for gid in range(8):
        idxs = df.index[(df["orig_split"] == "val") & (df["group_id"] == gid)].to_numpy()
        perm = rng.permutation(idxs)
        n_ref = len(perm) // 2
        if n_ref < 1 or (len(perm) - n_ref) < 1:
            raise RuntimeError(f"Val group {gid} has too few samples ({len(perm)}) for 50/50 split!")
        protocol_split[perm[:n_ref]] = "val_ref"
        protocol_split[perm[n_ref:]] = "val_select"

    df["split_name"] = protocol_split

    # Hard zero-leakage assertions
    ref_set = set(df.loc[df["split_name"] == "val_ref", "rel_path"])
    sel_set = set(df.loc[df["split_name"] == "val_select", "rel_path"])
    tst_set = set(df.loc[df["split_name"] == "test", "rel_path"])
    tr_set = set(df.loc[df["split_name"] == "train", "rel_path"])
    assert ref_set.isdisjoint(sel_set), "LEAKAGE: val_ref overlaps val_select!"
    assert ref_set.isdisjoint(tst_set), "LEAKAGE: val_ref overlaps test!"
    assert sel_set.isdisjoint(tst_set), "LEAKAGE: val_select overlaps test!"
    assert tr_set.isdisjoint(tst_set), "LEAKAGE: train overlaps test!"

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False, lineterminator="\n")
    return df


def _decode_rgb_256(fp: pathlib.Path) -> np.ndarray:
    with Image.open(fp) as im:
        img = im.convert("RGB")
        if img.size != (256, 256):
            img = img.resize((256, 256), Image.BILINEAR)
        return np.asarray(img, dtype=np.uint8)


class RamTensorDataset(Dataset):
    def __init__(self, imgs_u8: torch.Tensor, ys: np.ndarray, gs: np.ndarray, img_ids: np.ndarray, tfm=None):
        self.imgs = imgs_u8
        self.ys = ys
        self.gs = gs
        self.img_ids = img_ids
        self.tfm = tfm

    def __len__(self):
        return len(self.ys)

    def __getitem__(self, idx):
        x = self.imgs[idx]
        if self.tfm is not None:
            x = self.tfm(x)
        elif x.shape[1] != 224 or x.shape[2] != 224:
            x = x[:, 16:240, 16:240]
        return x, int(self.ys[idx]), int(self.gs[idx])


def load_ram_splits(uc_root: pathlib.Path, df: pd.DataFrame):
    splits = {}
    for sp in ("train", "val_ref", "val_select", "test"):
        sub = df[df["split_name"] == sp].reset_index(drop=True)
        n = len(sub)
        crop_eval = (sp != "train")
        side = 224 if crop_eval else 256
        arr = np.empty((n, 3, side, side), dtype=np.uint8)
        for i, rel in enumerate(sub["rel_path"]):
            hwc = _decode_rgb_256(uc_root / rel)
            if crop_eval:
                hwc = hwc[16:240, 16:240, :]
            arr[i] = np.transpose(hwc, (2, 0, 1))
        splits[sp] = (
            torch.from_numpy(arr),
            sub["y"].to_numpy(np.int64),
            sub["group_id"].to_numpy(np.int64),
            sub["img_id"].to_numpy(np.int64),
        )
    return splits


@torch.inference_mode()
def extract_urbancars_feature_cache(
    uc_root: pathlib.Path,
    manifest_csv: pathlib.Path,
    cache_path: pathlib.Path,
    ref_mode: str = "conflicting",
    batch_size: int = 128,
    device: torch.device = None,
):
    """Extract frozen IMAGENET1K_V1 ResNet-50 features for train and Val-Ref."""
    if cache_path.is_file():
        return cache_path
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    df = pd.read_csv(manifest_csv)
    uc_root = resolve_urbancars_root(uc_root)

    try:
        backbone = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V1)
    except AttributeError:
        backbone = torchvision.models.resnet50(pretrained=True)
    backbone.fc = nn.Identity()
    backbone = backbone.to(device).eval()

    mean_gpu = torch.tensor(IMAGENET_MEAN, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    std_gpu = torch.tensor(IMAGENET_STD, device=device, dtype=torch.float32).view(1, 3, 1, 1)

    def _encode_subset(sub_df: pd.DataFrame):
        n = len(sub_df)
        arr = np.empty((n, 3, 224, 224), dtype=np.uint8)
        for i, rel in enumerate(sub_df["rel_path"]):
            hwc = _decode_rgb_256(uc_root / rel)[16:240, 16:240, :]
            arr[i] = np.transpose(hwc, (2, 0, 1))
        feats = []
        for s in range(0, n, batch_size):
            xb = torch.from_numpy(arr[s:s + batch_size]).to(device, non_blocking=True)
            xb = normalize_u8_batch(xb, mean_gpu, std_gpu)
            fb = backbone(xb).float().cpu().numpy()
            feats.append(fb)
        return np.concatenate(feats, axis=0), sub_df["y"].to_numpy(np.int64), sub_df["group_id"].to_numpy(np.int64)

    tr_df = df[df["split_name"] == "train"].reset_index(drop=True)
    if ref_mode == "conflicting":
        ref_df = df[(df["split_name"] == "val_ref") & (df["group_id"].isin(CONFLICTING_GROUPS))].reset_index(drop=True)
    elif ref_mode == "balanced":
        ref_df = df[df["split_name"] == "val_ref"].reset_index(drop=True)
    else:
        raise ValueError(f"Unknown ref_mode: {ref_mode}")

    X_train, y_train, g_train = _encode_subset(tr_df)
    X_val, y_val, g_val = _encode_subset(ref_df)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "dataset": "UrbanCars",
            "ref_mode": ref_mode,
            "manifest_sha256": sha256_file(manifest_csv),
            "X_train": X_train,
            "y_train": y_train,
            "g_train": g_train,
            "X_val": X_val,
            "y_val": y_val,
            "g_val": g_val,
        },
        cache_path,
    )
    del backbone
    torch.cuda.empty_cache()
    return cache_path


@torch.inference_mode()
def evaluate_split(model, loader, device: torch.device, mean: torch.Tensor, std: torch.Tensor, use_amp: bool = True):
    model.eval()
    ys, gs, preds, confs = [], [], [], []
    with torch.amp.autocast("cuda", enabled=use_amp and device.type == "cuda"):
        for x, y, g in loader:
            x = normalize_u8_batch(x.to(device, non_blocking=True), mean, std)
            logits = model(x).float()
            probs = torch.softmax(logits, dim=1)
            conf, pred = probs.max(dim=1)
            ys.append(y.numpy())
            gs.append(g.numpy())
            preds.append(pred.cpu().numpy())
            confs.append(conf.cpu().numpy())
    y = np.concatenate(ys)
    g = np.concatenate(gs)
    p = np.concatenate(preds)
    c = np.concatenate(confs)
    per_group = []
    for gid in range(8):
        mask = g == gid
        if not np.any(mask):
            raise RuntimeError(f"Empty UrbanCars group {gid} during evaluation!")
        per_group.append(100.0 * float((p[mask] == y[mask]).mean()))
    overall = 100.0 * float((p == y).mean())
    wg = int(np.argmin(per_group))
    id_acc = float(np.mean([per_group[0], per_group[7]]))
    co_acc = float(np.mean([per_group[1], per_group[6]]))
    bg_acc = float(np.mean([per_group[2], per_group[5]]))
    both_acc = float(np.mean([per_group[3], per_group[4]]))
    return {
        "n": int(len(y)),
        "y": y,
        "g": g,
        "pred": p,
        "conf": c,
        "overall": overall,
        "wga": float(per_group[wg]),
        "worst_group_id": wg,
        "worst_group": GROUP_NAMES[wg],
        "per_group": per_group,
        "id_acc": id_acc,
        "bg_only_acc": bg_acc,
        "co_only_acc": co_acc,
        "bg_and_co_acc": both_acc,
        "bg_gap_pp": bg_acc - id_acc,
        "co_gap_pp": co_acc - id_acc,
        "bg_and_co_gap_pp": both_acc - id_acc,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=["erm", "groupdro", "poter"], required=True)
    parser.add_argument("--uc-dir", type=pathlib.Path, required=True, help="UrbanCars root dir")
    parser.add_argument("--manifest", type=pathlib.Path, required=True, help="Locked split manifest CSV")
    parser.add_argument("--run-dir", type=pathlib.Path, required=True)
    parser.add_argument("--cache", type=pathlib.Path, default=None, help="Feature cache (.pt) required for poter")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=1.0)
    parser.add_argument("--f-power", type=float, default=0.1)
    parser.add_argument("--auto-ess-tau", type=float, default=None)
    parser.add_argument("--global-auto-ess-tau", type=float, default=None)
    parser.add_argument("--clip-cap", type=float, default=20.0)
    parser.add_argument("--reg-scale", type=float, default=0.03)
    parser.add_argument("--robust-step-size", type=float, default=0.01)
    parser.add_argument("--fast-dro-rho", type=float, default=0.0)
    parser.add_argument("--eval-every", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--no-amp", action="store_true", default=False)
    parser.add_argument("--no-augment", action="store_true", default=False)
    parser.add_argument("--max-hours", type=float, default=10.8)
    args = parser.parse_args()

    if args.method == "poter" and args.cache is None:
        parser.error("--cache is required for --method poter")

    args.run_dir.mkdir(parents=True, exist_ok=True)
    done_marker = args.run_dir / "test_eval.json"
    if done_marker.is_file():
        print(f"SKIP {args.run_dir.name}: already completed ({done_marker})", flush=True)
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = (not args.no_amp) and (device.type == "cuda")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    set_seed(args.seed)

    t0 = time.monotonic()
    uc_root = resolve_urbancars_root(args.uc_dir)
    df = build_or_load_manifest(uc_root, args.manifest)
    manifest_sha = sha256_file(args.manifest)
    splits = load_ram_splits(uc_root, df)
    train_tfm = build_tensor_train_transform(not args.no_augment)

    tr_ds = RamTensorDataset(*splits["train"], tfm=train_tfm)
    val_ds = RamTensorDataset(*splits["val_select"], tfm=None)
    test_ds = RamTensorDataset(*splits["test"], tfm=None)
    mean_gpu = torch.tensor(IMAGENET_MEAN, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    std_gpu = torch.tensor(IMAGENET_STD, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    print(
        f"Loaded UrbanCars in RAM ({len(tr_ds)} train / {len(val_ds)} val_select / {len(test_ds)} test) "
        f"in {time.monotonic() - t0:.1f}s.",
        flush=True,
    )

    y_tr = splits["train"][1]
    g_tr = splits["train"][2]

    sampler = None
    ot_summary = None
    if args.method == "groupdro":
        counts = np.bincount(g_tr, minlength=8).astype(np.float64)
        sample_w = 1.0 / np.maximum(counts[g_tr], 1.0)
        sampler = WeightedRandomSampler(torch.DoubleTensor(sample_w), len(g_tr), replacement=True)
    elif args.method == "poter":
        cache = torch.load(args.cache, map_location="cpu", weights_only=False)
        assert np.array_equal(np.asarray(cache["y_train"]), y_tr), "Feature cache y_train mismatch!"
        f_star = compute_ot_potentials(
            cache["X_train"], cache["y_train"], cache["X_val"], cache["y_val"],
            reg_scale=args.reg_scale, device=str(device),
        )
        if args.auto_ess_tau is not None:
            w, auto_diag = compute_auto_ess_weights(
                f_star, cache["y_train"], target_ess_ratio=args.auto_ess_tau, clip_cap=args.clip_cap
            )
            ot_mode = "auto_ess_l1"
        elif args.global_auto_ess_tau is not None:
            w, auto_diag = compute_global_auto_ess_weights(
                f_star, cache["y_train"], target_ess_ratio=args.global_auto_ess_tau, clip_cap=args.clip_cap
            )
            ot_mode = "global_auto_ess"
        else:
            w = compute_sample_weights(f_star, cache["y_train"], f_power=args.f_power, clip_cap=args.clip_cap)
            auto_diag = None
            ot_mode = "fixed_alpha"
        roles_tr = np.array([GROUP_ROLES[int(g)] for g in g_tr])
        ess = float((w.sum() ** 2) / (w ** 2).sum())
        ot_summary = {
            "mode": ot_mode,
            "f_power": args.f_power if ot_mode == "fixed_alpha" else None,
            "auto_ess_tau": args.auto_ess_tau,
            "global_auto_ess_tau": args.global_auto_ess_tau,
            "clip_cap": args.clip_cap,
            "reg_scale": args.reg_scale,
            "mean_AA": round(float(w[roles_tr == "AA"].mean()), 4),
            "mean_AC_coobj": round(float(w[roles_tr == "AC"].mean()), 4),
            "mean_CA_bg": round(float(w[roles_tr == "CA"].mean()), 4),
            "mean_CC_both": round(float(w[roles_tr == "CC"].mean()), 4),
            "ratio_CC_over_AA": round(float(w[roles_tr == "CC"].mean() / max(w[roles_tr == "AA"].mean(), 1e-12)), 3),
            "max_w": round(float(w.max()), 3),
            "ess": round(ess, 1),
            "ess_pct": round(100.0 * ess / len(w), 2),
            "auto_ess_details": auto_diag,
        }
        print(f"[POTER] {ot_summary}", flush=True)
        sampler = WeightedRandomSampler(torch.DoubleTensor(w), len(w), replacement=True)

    nw = args.num_workers if os.name != "nt" else 0
    tr_loader = DataLoader(
        tr_ds, batch_size=args.batch_size,
        shuffle=(sampler is None), sampler=sampler,
        num_workers=nw, pin_memory=(device.type == "cuda"),
        persistent_workers=(nw > 0),
    )
    val_loader = DataLoader(
        val_ds, batch_size=256, shuffle=False,
        num_workers=nw, pin_memory=(device.type == "cuda"),
        persistent_workers=(nw > 0),
    )
    test_loader = DataLoader(
        test_ds, batch_size=256, shuffle=False,
        num_workers=nw, pin_memory=(device.type == "cuda"),
    )

    model = make_resnet50(device, num_classes=2)
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    criterion = nn.CrossEntropyLoss(reduction="none")
    adv_probs = torch.ones(8, device=device) / 8.0

    cfg = {
        "dataset": "UrbanCars",
        "method": args.method,
        "seed": args.seed,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "f_power": (None if (args.auto_ess_tau is not None or args.global_auto_ess_tau is not None) else args.f_power) if args.method == "poter" else None,
        "auto_ess_tau": args.auto_ess_tau if args.method == "poter" else None,
        "global_auto_ess_tau": args.global_auto_ess_tau if args.method == "poter" else None,
        "clip_cap": args.clip_cap if args.method == "poter" else None,
        "reg_scale": args.reg_scale if args.method == "poter" else None,
        "robust_step_size": args.robust_step_size if args.method == "groupdro" else None,
        "fast_dro_rho": args.fast_dro_rho if args.fast_dro_rho > 0.0 else None,
        "amp_fp16": use_amp,
        "augment_data": not args.no_augment,
        "manifest_sha256": manifest_sha,
        "cache_sha256": sha256_file(args.cache) if args.cache else None,
        "ot_summary": ot_summary,
    }
    (args.run_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    val_csv_path = args.run_dir / "val.csv"
    val_fields = ["epoch", "train_loss", "dro_active_frac", "dro_batch_ess_pct", "val_avg", "val_wga", "val_worst_group"] + [f"val_g{g}" for g in range(8)]
    val_rows = []
    best_val_wga = -1.0
    best_val_avg = -1.0
    best_epoch = -1

    print(
        f"Training {args.method.upper()} on UrbanCars (seed={args.seed}, ep={args.epochs}, lr={args.lr}, wd={args.weight_decay}, "
        f"auto_tau={args.auto_ess_tau}, glob_tau={args.global_auto_ess_tau}, f_power={args.f_power}, rho={args.fast_dro_rho}, amp={use_amp}) -> {args.run_dir.name}",
        flush=True,
    )

    ep_times = []
    for epoch in range(args.epochs):
        ep_t0 = time.monotonic()
        model.train()
        loss_sum, act_sum, bess_sum, n_batches = 0.0, 0.0, 0.0, 0
        for x, y, g in tr_loader:
            x = normalize_u8_batch(x.to(device, non_blocking=True), mean_gpu, std_gpu)
            y = y.to(device, non_blocking=True)
            g = g.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(x)
            per_sample = criterion(logits.float(), y)
            if args.method == "groupdro":
                g_map = (g[:, None] == torch.arange(8, device=device)[None, :]).float()
                g_cnt = g_map.sum(dim=0)
                g_loss = (per_sample[:, None] * g_map).sum(dim=0) / torch.clamp(g_cnt, min=1.0)
                with torch.no_grad():
                    adv_probs = adv_probs * torch.exp(args.robust_step_size * g_loss.detach())
                    adv_probs = adv_probs / adv_probs.sum()
                loss = (g_loss * adv_probs).sum()
                act_f, bess_r = 1.0, 1.0
            elif args.fast_dro_rho > 0.0:
                loss, act_f, bess_r = chi2_fast_dro_loss(per_sample, rho=args.fast_dro_rho)
            else:
                loss = per_sample.mean()
                act_f, bess_r = 1.0, 1.0
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            loss_sum += float(loss.item())
            act_sum += float(act_f)
            bess_sum += float(bess_r)
            n_batches += 1

        mean_loss = loss_sum / max(1, n_batches)
        mean_act = act_sum / max(1, n_batches)
        mean_bess_pct = 100.0 * bess_sum / max(1, n_batches)
        if (epoch % args.eval_every == 0) or (epoch == args.epochs - 1):
            vres = evaluate_split(model, val_loader, device, mean_gpu, std_gpu, use_amp=use_amp)
            row = {
                "epoch": epoch,
                "train_loss": round(mean_loss, 5),
                "dro_active_frac": round(mean_act, 4),
                "dro_batch_ess_pct": round(mean_bess_pct, 2),
                "val_avg": round(vres["overall"], 4),
                "val_wga": round(vres["wga"], 4),
                "val_worst_group": vres["worst_group"],
            }
            for g_i in range(8):
                row[f"val_g{g_i}"] = round(vres["per_group"][g_i], 4)
            val_rows.append(row)

            if (vres["wga"] > best_val_wga + 1e-6) or (
                abs(vres["wga"] - best_val_wga) <= 1e-6 and vres["overall"] > best_val_avg
            ):
                best_val_wga = vres["wga"]
                best_val_avg = vres["overall"]
                best_epoch = epoch
                torch.save(
                    {
                        "model": model.state_dict(),
                        "epoch": epoch,
                        "val_wga": best_val_wga,
                        "val_avg": best_val_avg,
                        "config": cfg,
                    },
                    args.run_dir / "best_validation.pt",
                )

            if epoch % max(1, args.epochs // 10) == 0 or epoch == args.epochs - 1:
                print(
                    f"Summary epoch {epoch:3d}/{args.epochs-1} | loss={mean_loss:.4f} | "
                    f"val_avg={vres['overall']:.2f}% | val_WGA={vres['wga']:.2f}% | best={best_val_wga:.2f}%@ep{best_epoch}",
                    flush=True,
                )

        ep_times.append(time.monotonic() - ep_t0)
        if (time.monotonic() - t0) / 3600.0 >= args.max_hours:
            print(f"Session budget reached at epoch {epoch}; stopping cleanly.", flush=True)
            break

    with val_csv_path.open("w", newline="", encoding="utf-8") as fh:
        w_csv = csv.DictWriter(fh, fieldnames=val_fields)
        w_csv.writeheader()
        w_csv.writerows(val_rows)

    last_test = evaluate_split(model, test_loader, device, mean_gpu, std_gpu, use_amp=use_amp)
    best_ckpt = torch.load(args.run_dir / "best_validation.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(best_ckpt["model"])
    best_test = evaluate_split(model, test_loader, device, mean_gpu, std_gpu, use_amp=use_amp)
    best_val = evaluate_split(model, val_loader, device, mean_gpu, std_gpu, use_amp=use_amp)

    pd.DataFrame({
        "img_id": splits["test"][3],
        "y_true": best_test["y"],
        "y_pred": best_test["pred"],
        "group_id": best_test["g"],
        "correct": (best_test["y"] == best_test["pred"]).astype(int),
        "confidence": np.round(best_test["conf"], 6),
    }).to_csv(args.run_dir / "test_predictions.csv", index=False)

    result = {
        "run_name": args.run_dir.name,
        "dataset": "UrbanCars",
        "method": args.method,
        "seed": args.seed,
        "f_power": cfg["f_power"],
        "auto_ess_tau": cfg["auto_ess_tau"],
        "global_auto_ess_tau": cfg["global_auto_ess_tau"],
        "fast_dro_rho": cfg["fast_dro_rho"],
        "epochs_completed": epoch + 1,
        "best_epoch": best_epoch,
        "val_avg_percent": round(best_val["overall"], 4),
        "val_wga_percent": round(best_val["wga"], 4),
        "val_worst_group": best_val["worst_group"],
        "test_avg_percent": round(best_test["overall"], 4),
        "test_wga_percent": round(best_test["wga"], 4),
        "test_worst_group": best_test["worst_group"],
        "id_acc_percent": round(best_test["id_acc"], 4),
        "bg_only_acc_percent": round(best_test["bg_only_acc"], 4),
        "co_only_acc_percent": round(best_test["co_only_acc"], 4),
        "bg_and_co_acc_percent": round(best_test["bg_and_co_acc"], 4),
        "bg_gap_pp": round(best_test["bg_gap_pp"], 4),
        "co_gap_pp": round(best_test["co_gap_pp"], 4),
        "bg_and_co_gap_pp": round(best_test["bg_and_co_gap_pp"], 4),
        "last_epoch_test_avg_percent": round(last_test["overall"], 4),
        "last_epoch_test_wga_percent": round(last_test["wga"], 4),
        "per_group_test_acc_percent": [round(x, 4) for x in best_test["per_group"]],
        "ot_summary": ot_summary,
        "manifest_sha256": manifest_sha,
        "runtime_minutes": round((time.monotonic() - t0) / 60.0, 2),
        "mean_epoch_seconds": round(float(np.mean(ep_times)), 2),
    }
    done_marker.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(
        f"DONE {args.run_dir.name} ({result['runtime_minutes']:.1f} min) | Best Ep {best_epoch} | "
        f"Val WGA={best_val['wga']:.2f}% | Test Avg={best_test['overall']:.2f}% | Test WGA={best_test['wga']:.2f}% | "
        f"ID={best_test['id_acc']:.2f}% BG_Gap={best_test['bg_gap_pp']:+.2f} Co_Gap={best_test['co_gap_pp']:+.2f} Both_Gap={best_test['bg_and_co_gap_pp']:+.2f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
