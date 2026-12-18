"""Fast FP16 worker for SpuCoSun (4x4 = 16 groups, K=4 classes x M=4 spurious foregrounds)
and SpuCoAnimals (4x2 = 8 groups) via the official `spuco` package (BigML-CS-UCLA/SpuCo).

Strict zero-leakage protocol (Advisor Point #3):
  - Official `train` split: ZERO training group labels used (only class y in {0..K-1}).
  - Official `val` split: deterministically partitioned 50/50 per group (y, spurious) into
    strictly disjoint `val_ref` (conflicting groups -> OT reference D_ref) and `val_select`
    (all G groups -> checkpoint selection by G-group WGA, tie-break Avg).
  - Official `test` split: untouched until final 1-shot evaluation on best_validation.pt.

Reuses the exact verified shift-invariant float64 `chi2_fast_dro_loss`, `compute_auto_ess_weights`,
`compute_global_auto_ess_weights`, and ResNet-50 FP16 AMP recipe.
"""

import argparse
import csv
import hashlib
import inspect
import io
import json
import os
import pathlib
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


def _resolve_spuco_class(variant: str):
    """Resolve the SpuCoSun / SpuCoAnimals dataset class across `spuco` package versions."""
    import spuco.datasets as sd

    v = variant.lower().strip()
    if v in ("sun_hard", "spucosun_hard", "hard"):
        candidates = ["SpuCoSunHard", "SpuCoSun", "SpuCoSUN"]
        diff_arg = "hard"
    elif v in ("sun_easy", "spucosun_easy", "easy"):
        candidates = ["SpuCoSunEasy", "SpuCoSun", "SpuCoSUN"]
        diff_arg = "easy"
    elif v in ("animals", "spucoanimals"):
        candidates = ["SpuCoAnimals"]
        diff_arg = None
    else:
        raise ValueError(f"Unsupported SpuCo variant: {variant}")

    for cname in candidates:
        cls = getattr(sd, cname, None)
        if cls is not None:
            return cls, diff_arg

    # Case-insensitive fallback scan of spuco.datasets
    avail = [name for name in dir(sd) if "spuco" in name.lower()]
    for name in avail:
        low = name.lower()
        if "sun" in v and "sun" in low:
            return getattr(sd, name), diff_arg
        if "animal" in v and "animal" in low:
            return getattr(sd, name), diff_arg

    raise ImportError(
        f"Could not find dataset class for variant={variant!r} in spuco.datasets. "
        f"Available SpuCo classes: {avail}. Try: pip install git+https://github.com/BigML-CS-UCLA/SpuCo.git"
    )


def _instantiate_spuco_split(cls, root_dir: pathlib.Path, split: str, diff_arg=None):
    """Instantiate a SpuCo dataset split cleanly across signature variants."""
    sig = inspect.signature(cls.__init__)
    params = sig.parameters
    kwargs = {}
    if "root" in params:
        kwargs["root"] = str(root_dir)
    if "split" in params:
        kwargs["split"] = split
    if "download" in params:
        kwargs["download"] = True
    if "transform" in params:
        kwargs["transform"] = None
    if "verbose" in params:
        kwargs["verbose"] = True
    if diff_arg is not None:
        for k in ("difficulty", "variant", "version", "mode"):
            if k in params:
                kwargs[k] = diff_arg
                break
    ds = cls(**kwargs)
    if hasattr(ds, "initialize") and callable(ds.initialize):
        # Some SpuCo classes require calling initialize() after __init__
        if not getattr(ds, "group_partition", None):
            ds.initialize()
    return ds


def _extract_img_paths_or_materialize(ds, split_name: str, cache_img_dir: pathlib.Path):
    """Return list of disk image paths corresponding 1-to-1 with indices 0..len(ds)-1."""
    # Try common SpuCo attributes holding file paths
    for attr in ("img_files", "image_paths", "filenames", "filepaths"):
        val = getattr(ds, attr, None)
        if val is not None and len(val) == len(ds):
            return [str(pathlib.Path(p).resolve()) for p in val]
    data_obj = getattr(ds, "data", None)
    if data_obj is not None:
        for attr in ("img_files", "image_paths", "filenames", "X"):
            val = getattr(data_obj, attr, None)
            if val is not None and len(val) == len(ds) and isinstance(val[0], (str, os.PathLike)):
                return [str(pathlib.Path(p).resolve()) for p in val]
        if isinstance(data_obj, (list, tuple)) and len(data_obj) == len(ds) and isinstance(data_obj[0], (str, os.PathLike)):
            return [str(pathlib.Path(p).resolve()) for p in data_obj]

    # Fallback: materialize PIL/tensor items once to JPEG cache on disk
    out_dir = cache_img_dir / split_name
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for i in range(len(ds)):
        fp = out_dir / f"{i:06d}.jpg"
        if not fp.is_file():
            item = ds[i]
            img = item[0] if isinstance(item, (tuple, list)) else item
            if isinstance(img, torch.Tensor):
                arr = img.detach().cpu().numpy()
                if arr.ndim == 3 and arr.shape[0] in (1, 3):
                    arr = np.transpose(arr, (1, 2, 0))
                if arr.max() <= 1.5:
                    arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
                else:
                    arr = np.clip(arr, 0, 255).astype(np.uint8)
                img = Image.fromarray(arr)
            elif not isinstance(img, Image.Image):
                img = Image.fromarray(np.asarray(img, dtype=np.uint8))
            img = img.convert("RGB")
            if img.size != (256, 256):
                img = img.resize((256, 256), Image.BILINEAR)
            img.save(fp, quality=95)
        paths.append(str(fp.resolve()))
    return paths


def _extract_labels_and_spurious(ds):
    """Extract integer class labels y and spurious labels s aligned with indices 0..len(ds)-1."""
    n = len(ds)
    y = None
    for attr in ("labels", "targets", "y_array"):
        v = getattr(ds, attr, None)
        if v is not None and len(v) == n:
            y = np.asarray(v, dtype=np.int64)
            break
    if y is None and hasattr(ds, "data") and hasattr(ds.data, "labels"):
        y = np.asarray(ds.data.labels, dtype=np.int64)

    s = None
    for attr in ("spurious", "spurious_labels", "places", "confounder_array"):
        v = getattr(ds, attr, None)
        if v is not None and len(v) == n:
            s = np.asarray(v, dtype=np.int64)
            break

    # Fallback: reconstruct y and s directly from ds.group_partition {(y, s): [indices]}
    gp = getattr(ds, "group_partition", None)
    if (y is None or s is None) and isinstance(gp, dict) and gp:
        y_rec = np.full(n, -1, dtype=np.int64)
        s_rec = np.full(n, -1, dtype=np.int64)
        for (cls_id, spu_id), idxs in gp.items():
            for idx in idxs:
                y_rec[int(idx)] = int(cls_id)
                s_rec[int(idx)] = int(spu_id)
        if y is None:
            y = y_rec
        if s is None:
            s = s_rec

    if y is None or s is None or (y < 0).any() or (s < 0).any():
        raise RuntimeError("Failed to extract complete (y, spurious) labels from SpuCo dataset.")
    return y, s


def build_or_load_spuco_manifest(
    variant: str,
    data_root: pathlib.Path,
    out_csv: pathlib.Path,
    split_seed: int = 0,
) -> pd.DataFrame:
    """Download/index official SpuCo split and lock deterministic 50/50 Val-Ref / Val-Select split."""
    if out_csv.is_file():
        return pd.read_csv(out_csv)

    cls, diff_arg = _resolve_spuco_class(variant)
    cache_img_dir = data_root / f"materialized_{variant}"
    rows = []
    for sp in ("train", "val", "test"):
        ds = _instantiate_spuco_split(cls, data_root, split=sp, diff_arg=diff_arg)
        paths = _extract_img_paths_or_materialize(ds, sp, cache_img_dir)
        ys, ss = _extract_labels_and_spurious(ds)
        for i in range(len(ds)):
            rows.append({
                "img_path": paths[i],
                "orig_split": sp,
                "y": int(ys[i]),
                "spurious": int(ss[i]),
            })

    df = pd.DataFrame(rows)
    return finalize_spuco_manifest(df, out_csv, split_seed=split_seed)


def finalize_spuco_manifest(df: pd.DataFrame, out_csv: pathlib.Path, split_seed: int = 0) -> pd.DataFrame:
    """Assign canonical group_id, detect [A]/[C] roles from train majority, and lock 50/50 Val split."""
    # Map (y, spurious) pairs present in train/val/test to contiguous group_id 0..G-1
    pairs = sorted({(int(r.y), int(r.spurious)) for r in df.itertuples(index=False)})
    pair_to_gid = {pair: gid for gid, pair in enumerate(pairs)}
    df = df.copy()
    df["group_id"] = [pair_to_gid[(int(y), int(s))] for y, s in zip(df["y"], df["spurious"])]
    df = df.sort_values(["orig_split", "group_id", "img_path"]).reset_index(drop=True)
    df["img_id"] = np.arange(len(df), dtype=np.int64)

    # Identify majority (bias-aligned [A]) group per class strictly from TRAIN counts
    tr_sub = df[df["orig_split"] == "train"]
    aligned_gids = set()
    for cls_id, grp in tr_sub.groupby("y"):
        top_gid = int(grp["group_id"].value_counts().idxmax())
        aligned_gids.add(top_gid)
    df["role"] = ["A" if int(g) in aligned_gids else "C" for g in df["group_id"]]

    # Verify every group exists in val and test
    n_groups = len(pairs)
    for sp in ("train", "val", "test"):
        present = set(df.loc[df["orig_split"] == sp, "group_id"].unique().tolist())
        missing = sorted(set(range(n_groups)) - present)
        if missing:
            raise RuntimeError(f"SpuCo split '{sp}' missing group_ids: {missing}")

    # Deterministic 50/50 per-group partition of official `val` -> `val_ref` vs `val_select`
    rng = np.random.default_rng(split_seed)
    protocol_split = df["orig_split"].to_numpy().copy()
    for gid in range(n_groups):
        idxs = df.index[(df["orig_split"] == "val") & (df["group_id"] == gid)].to_numpy()
        perm = rng.permutation(idxs)
        n_ref = len(perm) // 2
        if n_ref < 1 or (len(perm) - n_ref) < 1:
            raise RuntimeError(f"Val group {gid} has too few samples ({len(perm)}) for 50/50 split!")
        protocol_split[perm[:n_ref]] = "val_ref"
        protocol_split[perm[n_ref:]] = "val_select"
    df["split_name"] = protocol_split

    # Hard zero-leakage assertions
    ref_set = set(df.loc[df["split_name"] == "val_ref", "img_path"])
    sel_set = set(df.loc[df["split_name"] == "val_select", "img_path"])
    tst_set = set(df.loc[df["split_name"] == "test", "img_path"])
    tr_set = set(df.loc[df["split_name"] == "train", "img_path"])
    assert ref_set.isdisjoint(sel_set), "LEAKAGE: val_ref overlaps val_select!"
    assert ref_set.isdisjoint(tst_set), "LEAKAGE: val_ref overlaps test!"
    assert sel_set.isdisjoint(tst_set), "LEAKAGE: val_select overlaps test!"
    assert tr_set.isdisjoint(tst_set), "LEAKAGE: train overlaps test!"

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False, lineterminator="\n")
    return df


def _decode_rgb_256_path(fp: str) -> np.ndarray:
    with Image.open(fp) as im:
        img = im.convert("RGB")
        if img.size != (256, 256):
            img = img.resize((256, 256), Image.BILINEAR)
        return np.asarray(img, dtype=np.uint8)


def _decode_rgb_256_bytes(raw: bytes) -> np.ndarray:
    with Image.open(io.BytesIO(raw)) as im:
        img = im.convert("RGB")
        if img.size != (256, 256):
            img = img.resize((256, 256), Image.BILINEAR)
        return np.asarray(img, dtype=np.uint8)


class AdaptiveRamDataset(Dataset):
    """Stores decoded uint8 tensors in RAM for <=20k images, or compressed bytes in RAM for >20k images."""

    def __init__(self, paths, ys, gs, img_ids, is_train: bool, tfm=None, ram_tensor_limit: int = 20000):
        self.ys = np.asarray(ys, dtype=np.int64)
        self.gs = np.asarray(gs, dtype=np.int64)
        self.img_ids = np.asarray(img_ids, dtype=np.int64)
        self.is_train = is_train
        self.tfm = tfm
        self.mode = "tensor" if len(paths) <= ram_tensor_limit else "bytes"
        if self.mode == "tensor":
            side = 256 if is_train else 224
            arr = np.empty((len(paths), 3, side, side), dtype=np.uint8)
            for i, p in enumerate(paths):
                hwc = _decode_rgb_256_path(p)
                if not is_train:
                    hwc = hwc[16:240, 16:240, :]
                arr[i] = np.transpose(hwc, (2, 0, 1))
            self.imgs = torch.from_numpy(arr)
            self.raw_bytes = None
        else:
            self.imgs = None
            self.raw_bytes = [pathlib.Path(p).read_bytes() for p in paths]

    def __len__(self):
        return len(self.ys)

    def __getitem__(self, idx):
        if self.mode == "tensor":
            x = self.imgs[idx]
        else:
            hwc = _decode_rgb_256_bytes(self.raw_bytes[idx])
            if not self.is_train:
                hwc = hwc[16:240, 16:240, :]
            x = torch.from_numpy(np.transpose(hwc, (2, 0, 1)).copy())
        if self.tfm is not None:
            x = self.tfm(x)
        elif x.shape[1] != 224 or x.shape[2] != 224:
            x = x[:, 16:240, 16:240]
        return x, int(self.ys[idx]), int(self.gs[idx])


@torch.inference_mode()
def extract_spuco_feature_cache(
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
    try:
        backbone = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V1)
    except AttributeError:
        backbone = torchvision.models.resnet50(pretrained=True)
    backbone.fc = nn.Identity()
    backbone = backbone.to(device).eval()

    mean_gpu = torch.tensor(IMAGENET_MEAN, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    std_gpu = torch.tensor(IMAGENET_STD, device=device, dtype=torch.float32).view(1, 3, 1, 1)

    def _encode_subset(sub_df: pd.DataFrame):
        paths = sub_df["img_path"].tolist()
        ds_eval = AdaptiveRamDataset(
            paths, sub_df["y"].to_numpy(), sub_df["group_id"].to_numpy(), sub_df["img_id"].to_numpy(),
            is_train=False, tfm=None, ram_tensor_limit=8000,
        )
        nw = 2 if os.name != "nt" else 0
        loader = DataLoader(ds_eval, batch_size=batch_size, shuffle=False, num_workers=nw, pin_memory=(device.type == "cuda"))
        feats = []
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            for xb, _, _ in loader:
                xb = normalize_u8_batch(xb.to(device, non_blocking=True), mean_gpu, std_gpu)
                feats.append(backbone(xb).float().cpu().numpy())
        return np.concatenate(feats, axis=0), sub_df["y"].to_numpy(np.int64), sub_df["group_id"].to_numpy(np.int64)

    tr_df = df[df["split_name"] == "train"].reset_index(drop=True)
    if ref_mode == "conflicting":
        ref_df = df[(df["split_name"] == "val_ref") & (df["role"] == "C")].reset_index(drop=True)
    elif ref_mode == "balanced":
        ref_df = df[df["split_name"] == "val_ref"].reset_index(drop=True)
    else:
        raise ValueError(f"Unknown ref_mode: {ref_mode}")

    X_train, y_train, g_train = _encode_subset(tr_df)
    X_val, y_val, g_val = _encode_subset(ref_df)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "dataset": "SpuCo",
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
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return cache_path


@torch.inference_mode()
def evaluate_split(model, loader, n_groups: int, role_by_g: dict, device: torch.device, mean: torch.Tensor, std: torch.Tensor, use_amp: bool = True):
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
    for gid in range(n_groups):
        mask = g == gid
        if not np.any(mask):
            raise RuntimeError(f"Empty group {gid} during evaluation!")
        per_group.append(100.0 * float((p[mask] == y[mask]).mean()))
    overall = 100.0 * float((p == y).mean())
    wg = int(np.argmin(per_group))
    mean_a = float(np.mean([per_group[i] for i in range(n_groups) if role_by_g[i] == "A"]))
    mean_c = float(np.mean([per_group[i] for i in range(n_groups) if role_by_g[i] == "C"]))
    return {
        "n": int(len(y)),
        "y": y,
        "g": g,
        "pred": p,
        "conf": c,
        "overall": overall,
        "wga": float(per_group[wg]),
        "worst_group_id": wg,
        "per_group": per_group,
        "aligned_mean": mean_a,
        "conflicting_mean": mean_c,
        "shortcut_gap_A_minus_C_pp": mean_a - mean_c,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=["erm", "groupdro", "poter"], required=True)
    parser.add_argument("--manifest", type=pathlib.Path, required=True)
    parser.add_argument("--run-dir", type=pathlib.Path, required=True)
    parser.add_argument("--cache", type=pathlib.Path, default=None)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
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
    df = pd.read_csv(args.manifest)
    manifest_sha = sha256_file(args.manifest)
    n_classes = int(df["y"].nunique())
    n_groups = int(df["group_id"].nunique())
    role_by_g = df.groupby("group_id")["role"].first().to_dict()
    pair_by_g = {
        int(gid): f"g{int(gid)} (y={int(r['y'])}, s={int(r['spurious'])}, [{r['role']}])"
        for gid, r in df.groupby("group_id")[["y", "spurious", "role"]].first().iterrows()
    }

    train_tfm = build_tensor_train_transform(not args.no_augment)
    tr_df = df[df["split_name"] == "train"].reset_index(drop=True)
    val_df = df[df["split_name"] == "val_select"].reset_index(drop=True)
    tst_df = df[df["split_name"] == "test"].reset_index(drop=True)

    tr_ds = AdaptiveRamDataset(tr_df["img_path"].tolist(), tr_df["y"].to_numpy(), tr_df["group_id"].to_numpy(), tr_df["img_id"].to_numpy(), is_train=True, tfm=train_tfm)
    val_ds = AdaptiveRamDataset(val_df["img_path"].tolist(), val_df["y"].to_numpy(), val_df["group_id"].to_numpy(), val_df["img_id"].to_numpy(), is_train=False, tfm=None)
    tst_ds = AdaptiveRamDataset(tst_df["img_path"].tolist(), tst_df["y"].to_numpy(), tst_df["group_id"].to_numpy(), tst_df["img_id"].to_numpy(), is_train=False, tfm=None)
    mean_gpu = torch.tensor(IMAGENET_MEAN, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    std_gpu = torch.tensor(IMAGENET_STD, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    print(
        f"Loaded SpuCo ({n_classes} cls, {n_groups} grps; mode={tr_ds.mode}): "
        f"{len(tr_ds)} train / {len(val_ds)} val_select / {len(tst_ds)} test in {time.monotonic()-t0:.1f}s.",
        flush=True,
    )

    y_tr = tr_df["y"].to_numpy(np.int64)
    g_tr = tr_df["group_id"].to_numpy(np.int64)
    roles_tr = tr_df["role"].to_numpy()

    sampler = None
    ot_summary = None
    if args.method == "groupdro":
        counts = np.bincount(g_tr, minlength=n_groups).astype(np.float64)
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
        ess = float((w.sum() ** 2) / (w ** 2).sum())
        m_a = float(w[roles_tr == "A"].mean())
        m_c = float(w[roles_tr == "C"].mean())
        ot_summary = {
            "mode": ot_mode,
            "f_power": args.f_power if ot_mode == "fixed_alpha" else None,
            "auto_ess_tau": args.auto_ess_tau,
            "global_auto_ess_tau": args.global_auto_ess_tau,
            "clip_cap": args.clip_cap,
            "reg_scale": args.reg_scale,
            "mean_A": round(m_a, 4),
            "mean_C": round(m_c, 4),
            "ratio_C_over_A": round(m_c / max(m_a, 1e-12), 3),
            "max_w": round(float(w.max()), 3),
            "ess": round(ess, 1),
            "ess_pct": round(100.0 * ess / len(w), 2),
            "auto_ess_details": auto_diag,
        }
        print(f"[POTER] {ot_summary}", flush=True)
        sampler = WeightedRandomSampler(torch.DoubleTensor(w), len(w), replacement=True)

    nw = args.num_workers if os.name != "nt" else 0
    tr_loader = DataLoader(tr_ds, batch_size=args.batch_size, shuffle=(sampler is None), sampler=sampler, num_workers=nw, pin_memory=(device.type == "cuda"), persistent_workers=(nw > 0))
    val_loader = DataLoader(val_ds, batch_size=256, shuffle=False, num_workers=nw, pin_memory=(device.type == "cuda"), persistent_workers=(nw > 0))
    tst_loader = DataLoader(tst_ds, batch_size=256, shuffle=False, num_workers=nw, pin_memory=(device.type == "cuda"))

    model = make_resnet50(device, num_classes=n_classes)
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    criterion = nn.CrossEntropyLoss(reduction="none")
    adv_probs = torch.ones(n_groups, device=device) / float(n_groups)

    cfg = {
        "dataset": "SpuCoSun",
        "n_classes": n_classes,
        "n_groups": n_groups,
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
    val_fields = ["epoch", "train_loss", "dro_active_frac", "dro_batch_ess_pct", "val_avg", "val_wga", "val_worst_group"] + [f"val_g{g}" for g in range(n_groups)]
    val_rows = []
    best_val_wga, best_val_avg, best_epoch = -1.0, -1.0, -1

    print(
        f"Training {args.method.upper()} on SpuCoSun (seed={args.seed}, ep={args.epochs}, lr={args.lr}, wd={args.weight_decay}, "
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
                g_map = (g[:, None] == torch.arange(n_groups, device=device)[None, :]).float()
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
            vres = evaluate_split(model, val_loader, n_groups, role_by_g, device, mean_gpu, std_gpu, use_amp=use_amp)
            row = {
                "epoch": epoch,
                "train_loss": round(mean_loss, 5),
                "dro_active_frac": round(mean_act, 4),
                "dro_batch_ess_pct": round(mean_bess_pct, 2),
                "val_avg": round(vres["overall"], 4),
                "val_wga": round(vres["wga"], 4),
                "val_worst_group": pair_by_g[vres["worst_group_id"]],
            }
            for gi in range(n_groups):
                row[f"val_g{gi}"] = round(vres["per_group"][gi], 4)
            val_rows.append(row)

            if (vres["wga"] > best_val_wga + 1e-6) or (
                abs(vres["wga"] - best_val_wga) <= 1e-6 and vres["overall"] > best_val_avg
            ):
                best_val_wga = vres["wga"]
                best_val_avg = vres["overall"]
                best_epoch = epoch
                torch.save(
                    {"model": model.state_dict(), "epoch": epoch, "val_wga": best_val_wga, "val_avg": best_val_avg, "config": cfg},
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

    last_test = evaluate_split(model, tst_loader, n_groups, role_by_g, device, mean_gpu, std_gpu, use_amp=use_amp)
    best_ckpt = torch.load(args.run_dir / "best_validation.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(best_ckpt["model"])
    best_test = evaluate_split(model, tst_loader, n_groups, role_by_g, device, mean_gpu, std_gpu, use_amp=use_amp)
    best_val = evaluate_split(model, val_loader, n_groups, role_by_g, device, mean_gpu, std_gpu, use_amp=use_amp)

    pd.DataFrame({
        "img_id": tst_df["img_id"].to_numpy(),
        "y_true": best_test["y"],
        "y_pred": best_test["pred"],
        "group_id": best_test["g"],
        "correct": (best_test["y"] == best_test["pred"]).astype(int),
        "confidence": np.round(best_test["conf"], 6),
    }).to_csv(args.run_dir / "test_predictions.csv", index=False)

    cm = np.zeros((n_classes, n_classes), dtype=int)
    for yt, yp in zip(best_test["y"], best_test["pred"]):
        cm[int(yt), int(yp)] += 1
    per_class_recall = {f"c{i}": round(100.0 * cm[i, i] / max(1, cm[i].sum()), 2) for i in range(n_classes)}

    result = {
        "run_name": args.run_dir.name,
        "dataset": "SpuCoSun",
        "n_classes": n_classes,
        "n_groups": n_groups,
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
        "val_worst_group": pair_by_g[best_val["worst_group_id"]],
        "test_avg_percent": round(best_test["overall"], 4),
        "test_wga_percent": round(best_test["wga"], 4),
        "test_worst_group": pair_by_g[best_test["worst_group_id"]],
        "aligned_mean_percent": round(best_test["aligned_mean"], 4),
        "conflicting_mean_percent": round(best_test["conflicting_mean"], 4),
        "shortcut_gap_A_minus_C_pp": round(best_test["shortcut_gap_A_minus_C_pp"], 4),
        "per_class_recall_percent": per_class_recall,
        "last_epoch_test_avg_percent": round(last_test["overall"], 4),
        "last_epoch_test_wga_percent": round(last_test["wga"], 4),
        "per_group_test_acc_percent": [round(x, 4) for x in best_test["per_group"]],
        "group_names": pair_by_g,
        "ot_summary": ot_summary,
        "manifest_sha256": manifest_sha,
        "runtime_minutes": round((time.monotonic() - t0) / 60.0, 2),
        "mean_epoch_seconds": round(float(np.mean(ep_times)), 2),
    }
    done_marker.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(
        f"DONE {args.run_dir.name} ({result['runtime_minutes']:.1f} min) | Best Ep {best_epoch} | "
        f"Val WGA={best_val['wga']:.2f}% | Test Avg={best_test['overall']:.2f}% | Test WGA={best_test['wga']:.2f}% "
        f"({pair_by_g[best_test['worst_group_id']]}) | [A]={best_test['aligned_mean']:.2f}% [C]={best_test['conflicting_mean']:.2f}%",
        flush=True,
    )


if __name__ == "__main__":
    main()
