"""Pure-FP16 ResNet-50 Worker for External Multi-Class NICO++95 (FACTS, ICCV 2023) Benchmark.

Implements the official FACTS ICCV 2023 NICO++ 6x6 superclass-context benchmark
(Yenamandra et al., ICCV 2023; 6 superclasses x 6 shared real-world contexts = 36 groups,
controlled 95% spurious correlation, natural strong class imbalance across 36 real-world
NICO++ Track-1 object categories), with strict leakage-free engineering fixes:
  1. Direct verified download of official NICO++ Track-1 archive (`track_1.zip`, 4.80 GB)
     with selective extraction of only the 36 FACTS member classes (saves ~40% disk/time)
     and automatic cleanup of the zip archive.
  2. Fixes two bugs in the original FACTS script (`replace=False` instead of `replace=True`,
     and `sorted()` directory traversal for cross-OS determinism).
  3. Zero-leakage balanced evaluation protocol (identical to RoadVehicles & Waterbirds):
       - Test       : balanced 50 images/group x 36 = 1,800 images (evaluated ONCE on best ckpt)
       - Val-Ref    : balanced 10 images/group (conflicting cells used for POTER Stage-1 OT)
       - Val-Select : balanced 10 images/group (checkpoint selection by Val WGA, disjoint from Val-Ref)
       - Train      : exact 95% shortcut correlation from the remaining disjoint pool
     Hard `assert` verifies 0% path overlap across all 4 splits + SHA-256 manifest lock.
  4. Unified training protocol matching RoadVehicles/Waterbirds & FACTS config:
       ResNet-50 (IMAGENET1K_V1), SGD (lr=1e-5, momentum=0.9, wd=1.0), FP16 AMP,
       shift-invariant FP64 exact Fast-DRO, Per-Class & Global Auto-ESS.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import pathlib
import random
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile

import numpy as np
import pandas as pd
from PIL import Image, ImageFile
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
import torchvision
from torchvision.transforms import v2 as T2

ImageFile.LOAD_TRUNCATED_IMAGES = True

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
POTER_ROOT = SCRIPT_DIR.parent
for p in (str(POTER_ROOT), str(SCRIPT_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from ot_reweight import (  # noqa: E402
    compute_auto_ess_weights,
    compute_global_auto_ess_weights,
    compute_ot_potentials,
    compute_sample_weights,
)
from fast_matrix_c_hard_worker import chi2_fast_dro_loss  # noqa: E402

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
VALID_IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

NICOPP_TRACK1_URL = (
    "https://www.dropbox.com/sh/u2bq2xo8sbax4pr/"
    "AACvgYpfQHfS7u_M3yJwkK-ra/track_1/track_1.zip?dl=1"
)

# Official FACTS ICCV 2023 6 superclasses x 6 shared contexts (36 groups)
SUPER_CLASSES: dict[str, list[str]] = {
    "mammals": [
        "sheep", "wolf", "lion", "fox", "elephant", "kangaroo", "cat", "rabbit",
        "dog", "monkey", "squirrel", "tiger", "giraffe", "horse", "bear", "cow",
    ],
    "birds": ["bird", "owl", "goose", "ostrich"],
    "plants": ["flower", "sunflower", "cactus"],
    "airways": ["hot air balloon", "airplane", "helicopter"],
    "waterways": ["sailboat", "ship", "lifeboat"],
    "landways": ["bicycle", "motorcycle", "train", "bus", "scooter", "truck", "car"],
}

ALIGNED_CONTEXT: dict[str, str] = {
    "mammals": "rock",
    "birds": "grass",
    "plants": "dim",
    "airways": "outdoor",
    "waterways": "water",
    "landways": "autumn",
}

SUPERCLASS_LIST: list[str] = list(SUPER_CLASSES.keys())
CONTEXT_LIST: list[str] = [ALIGNED_CONTEXT[c] for c in SUPERCLASS_LIST]
ALL_MEMBER_CLASSES: set[str] = {m for ms in SUPER_CLASSES.values() for m in ms}
CONTEXT_SET: set[str] = set(CONTEXT_LIST)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_tensor_train_transform(augment: bool):
    if not augment:
        return T2.CenterCrop(224)
    return T2.Compose([
        T2.RandomResizedCrop(224, scale=(0.7, 1.0), ratio=(0.75, 1.3333333333333333), antialias=True),
        T2.RandomHorizontalFlip(p=0.5),
    ])


def normalize_u8_batch(x_u8: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    return x_u8.float().div_(255.0).sub_(mean).div_(std)


def make_resnet50(device: torch.device, num_classes: int) -> nn.Module:
    try:
        model = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V1)
    except AttributeError:
        model = torchvision.models.resnet50(pretrained=True)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model.to(device)


def _find_nicopp_train_dir(search_roots: list[pathlib.Path]) -> pathlib.Path | None:
    """Locate directory containing all 6 NICO++ Track-1 context folders (`rock`, `grass`, ...)."""
    for root in search_roots:
        if not root.exists():
            continue
        # Quick direct checks first
        for cand in (
            root,
            root / "train",
            root / "public_dg_0416" / "train",
            root / "track_1" / "public_dg_0416" / "train",
        ):
            if cand.is_dir() and all((cand / ctx).is_dir() for ctx in CONTEXT_LIST):
                return cand
        # Fallback recursive walk
        for dirpath, dirnames, _ in os.walk(root, followlinks=True):
            if CONTEXT_SET.issubset(set(dirnames)):
                return pathlib.Path(dirpath)
    return None


def _find_nicopp_zip(search_roots: list[pathlib.Path]) -> pathlib.Path | None:
    for root in search_roots:
        if not root.exists():
            continue
        for dirpath, _, filenames in os.walk(root, followlinks=True):
            for fn in filenames:
                low = fn.lower()
                if low == "track_1.zip" or ("nico" in low and low.endswith(".zip")):
                    candidate = pathlib.Path(dirpath) / fn
                    with zipfile.ZipFile(candidate) as arc:
                        if any(len(parts := name.split("/")) >= 3 and parts[-3] in CONTEXT_SET
                               and parts[-2] in ALL_MEMBER_CLASSES for name in arc.namelist()):
                            return candidate
    return None


def ensure_nicopp_track1_extracted(
    data_root: pathlib.Path,
    extra_search_roots: list[pathlib.Path] | None = None,
    delete_downloaded_zip: bool = True,
) -> pathlib.Path:
    """Ensure NICO++ Track-1 images (36 FACTS member classes x 6 contexts) are present on disk."""
    roots = [data_root]
    if extra_search_roots:
        roots.extend(extra_search_roots)
    kaggle_in = pathlib.Path("/kaggle/input")
    if kaggle_in.is_dir():
        roots.append(kaggle_in)

    existing = _find_nicopp_train_dir(roots)
    if existing is not None:
        print(f"Found extracted NICO++ Track-1 dir: {existing}", flush=True)
        return existing

    data_root.mkdir(parents=True, exist_ok=True)
    existing_zip = _find_nicopp_zip(roots)
    downloaded_zip = False
    if existing_zip is not None:
        zip_path = existing_zip
        print(f"Found local NICO++ zip: {zip_path}", flush=True)
    else:
        zip_path = data_root / "track_1.zip"
        downloaded_zip = True
        print(f"Downloading official NICO++ Track-1 (4.80 GB) -> {zip_path} ...", flush=True)
        t_dl = time.monotonic()
        curl_bin = shutil.which("curl")
        if curl_bin:
            subprocess.run(
                [curl_bin, "-fL", "--retry", "5", "--retry-delay", "3", "-o", str(zip_path), NICOPP_TRACK1_URL],
                check=True,
            )
        else:
            urllib.request.urlretrieve(NICOPP_TRACK1_URL, str(zip_path))
        size_gb = zip_path.stat().st_size / (1024 ** 3)
        print(f"Downloaded track_1.zip ({size_gb:.2f} GB) in {(time.monotonic() - t_dl):.1f}s.", flush=True)
        assert size_gb >= 3.0, f"Downloaded track_1.zip unexpectedly small ({size_gb:.3f} GB) — check network/URL!"

    print(f"Selectively extracting 36 FACTS member classes x 6 contexts from {zip_path} ...", flush=True)
    t_ex = time.monotonic()
    extracted_count = 0
    with zipfile.ZipFile(zip_path, "r") as zf:
        members = zf.namelist()
        selected = []
        for m in members:
            if m.endswith("/"):
                continue
            parts = pathlib.PurePosixPath(m).parts
            if len(parts) >= 3 and parts[-3] in CONTEXT_SET and parts[-2] in ALL_MEMBER_CLASSES:
                ext = pathlib.PurePosixPath(m).suffix.lower()
                if ext in VALID_IMG_EXTS:
                    selected.append(m)
        if not selected:
            # Fallback: extract everything if zip uses unexpected nesting
            zf.extractall(data_root)
            extracted_count = len(members)
        else:
            for m in selected:
                zf.extract(m, data_root)
            extracted_count = len(selected)
    print(f"Extracted {extracted_count:,} images in {(time.monotonic() - t_ex):.1f}s.", flush=True)

    if downloaded_zip and delete_downloaded_zip and zip_path.is_file():
        zip_path.unlink()
        print("Removed track_1.zip to preserve Kaggle disk space.", flush=True)

    train_dir = _find_nicopp_train_dir([data_root])
    if train_dir is None:
        raise RuntimeError(f"Could not locate 6 NICO++ context folders after extracting {zip_path} into {data_root}")
    return train_dir


def build_or_load_nicopp_facts_manifest(
    data_root: pathlib.Path,
    out_csv: pathlib.Path,
    corr_strength: float = 0.95,
    samples_in_test: int = 50,
    val_per_group: int = 20,
    split_seed: int = 41,
    extra_search_roots: list[pathlib.Path] | None = None,
) -> pd.DataFrame:
    """Build deterministic, zero-leakage FACTS NICO++95 (6x6=36 groups) split manifest."""
    if out_csv.is_file():
        return pd.read_csv(out_csv)

    train_dir = ensure_nicopp_track1_extracted(data_root, extra_search_roots=extra_search_roots)
    rng = np.random.default_rng(split_seed)

    # 1. Index all real images per (super_class, context) deterministically
    pool: dict[tuple[str, str], list[str]] = {}
    for ctx in CONTEXT_LIST:
        for sc in SUPERCLASS_LIST:
            imgs = []
            for member in sorted(SUPER_CLASSES[sc]):
                mdir = train_dir / ctx / member
                if not mdir.is_dir():
                    raise FileNotFoundError(f"Missing expected NICO++ folder: {mdir}")
                for fn in sorted(os.listdir(mdir)):
                    fp = mdir / fn
                    if fp.is_file() and fp.suffix.lower() in VALID_IMG_EXTS:
                        imgs.append(str(fp.resolve()))
            imgs = sorted(set(imgs))
            if len(imgs) < 8:
                raise RuntimeError(f"Too few images ({len(imgs)}) in ({sc}, {ctx})!")
            pool[(sc, ctx)] = imgs

    # 2. Disjoint Test (balanced 50/grp) & Val (balanced 20/grp -> 10 Val-Ref + 10 Val-Select)
    #    BEFORE constructing the 95%-correlated Train split (guarantees zero leakage & clean Val WGA).
    rows = []
    train_pool: dict[tuple[str, str], list[str]] = {}
    majority_counts: dict[str, int] = {}

    for y_idx, sc in enumerate(SUPERCLASS_LIST):
        for c_idx, ctx in enumerate(CONTEXT_LIST):
            gid = y_idx * len(CONTEXT_LIST) + c_idx
            role = "A" if ctx == ALIGNED_CONTEXT[sc] else "C"
            imgs = np.array(pool[(sc, ctx)], dtype=object)
            perm = rng.permutation(len(imgs))

            # Reserve balanced test first (exact 50 when available)
            n_test = min(samples_in_test, max(6, len(imgs) // 2))
            rem = len(imgs) - n_test
            # Reserve balanced val (exact 20 -> 10 val_ref + 10 val_select when available)
            n_val = min(val_per_group, max(2, rem // 3))
            if n_val % 2 == 1 and n_val > 2:
                n_val -= 1
            n_ref = n_val // 2
            n_sel = n_val - n_ref
            assert n_ref >= 1 and n_sel >= 1, f"Val split too small for ({sc}, {ctx})"

            test_idx = perm[:n_test]
            ref_idx = perm[n_test : n_test + n_ref]
            sel_idx = perm[n_test + n_ref : n_test + n_ref + n_sel]
            tr_idx = perm[n_test + n_ref + n_sel :]
            assert len(tr_idx) >= 2, f"Train pool exhausted for ({sc}, {ctx})"

            for idx_arr, sp_name in ((test_idx, "test"), (ref_idx, "val_ref"), (sel_idx, "val_select")):
                for p in imgs[idx_arr].tolist():
                    rows.append({
                        "img_path": p,
                        "split_name": sp_name,
                        "y": y_idx,
                        "class_name": sc,
                        "spurious": c_idx,
                        "context_name": ctx,
                        "group_id": gid,
                        "role": role,
                    })

            tr_rem = sorted(imgs[tr_idx].tolist())
            train_pool[(sc, ctx)] = tr_rem
            if role == "A":
                majority_counts[ctx] = len(tr_rem)

    # 3. Construct exact FACTS 95%-shortcut Train split (with replace=False fix)
    n_other = len(SUPERCLASS_LIST) - 1
    for y_idx, sc in enumerate(SUPERCLASS_LIST):
        for c_idx, ctx in enumerate(CONTEXT_LIST):
            gid = y_idx * len(CONTEXT_LIST) + c_idx
            role = "A" if ctx == ALIGNED_CONTEXT[sc] else "C"
            cand = train_pool[(sc, ctx)]
            if role == "A":
                chosen = cand
            else:
                target_n = int(round((majority_counts[ctx] * (1.0 - corr_strength)) / float(n_other)))
                target_n = max(2, min(target_n, len(cand)))
                pick = rng.choice(len(cand), size=target_n, replace=False)
                chosen = [cand[int(i)] for i in sorted(pick.tolist())]
            for p in chosen:
                rows.append({
                    "img_path": p,
                    "split_name": "train",
                    "y": y_idx,
                    "class_name": sc,
                    "spurious": c_idx,
                    "context_name": ctx,
                    "group_id": gid,
                    "role": role,
                })

    df = pd.DataFrame(rows)
    df = df.sort_values(["split_name", "group_id", "img_path"]).reset_index(drop=True)
    df["img_id"] = np.arange(len(df), dtype=np.int64)

    # Hard zero-leakage & completeness assertions
    n_groups = len(SUPERCLASS_LIST) * len(CONTEXT_LIST)
    sets = {sp: set(df.loc[df["split_name"] == sp, "img_path"]) for sp in ("train", "val_ref", "val_select", "test")}
    sp_names = list(sets.keys())
    for i in range(len(sp_names)):
        for j in range(i + 1, len(sp_names)):
            assert sets[sp_names[i]].isdisjoint(sets[sp_names[j]]), (
                f"LEAKAGE DETECTED: {sp_names[i]} overlaps {sp_names[j]}!"
            )
    for sp in ("train", "val_ref", "val_select", "test"):
        present = set(df.loc[df["split_name"] == sp, "group_id"].unique().tolist())
        assert len(present) == n_groups, f"Split '{sp}' missing groups: {sorted(set(range(n_groups)) - present)}"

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
    """Stores decoded uint8 tensors in RAM for <=16k images, or raw JPEG bytes in RAM for >16k images."""

    def __init__(self, paths, ys, gs, img_ids, is_train: bool, tfm=None, ram_tensor_limit: int = 16000):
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
def extract_nicopp_feature_cache(
    manifest_csv: pathlib.Path,
    cache_path: pathlib.Path,
    ref_mode: str = "conflicting",
    batch_size: int = 128,
    device: torch.device | None = None,
) -> pathlib.Path:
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
        ds_eval = AdaptiveRamDataset(
            sub_df["img_path"].tolist(),
            sub_df["y"].to_numpy(),
            sub_df["group_id"].to_numpy(),
            sub_df["img_id"].to_numpy(),
            is_train=False,
            tfm=None,
            ram_tensor_limit=8000,
        )
        nw = 2 if os.name != "nt" else 0
        loader = DataLoader(
            ds_eval, batch_size=batch_size, shuffle=False, num_workers=nw, pin_memory=(device.type == "cuda")
        )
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
            "dataset": "NICOpp95_FACTS",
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
def evaluate_split(
    model,
    loader,
    n_groups: int,
    role_by_g: dict,
    device: torch.device,
    mean: torch.Tensor,
    std: torch.Tensor,
    use_amp: bool = True,
):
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
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=1.0)
    parser.add_argument("--f-power", type=float, default=0.1)
    parser.add_argument("--auto-ess-tau", type=float, default=None)
    parser.add_argument("--global-auto-ess-tau", type=float, default=None)
    parser.add_argument("--clip-cap", type=float, default=20.0)
    parser.add_argument("--fixed-temperature", type=float, help="Fixed T in the standardized global ESS sampler")
    parser.add_argument("--validation-only", action="store_true")
    parser.add_argument("--reg-scale", type=float, default=0.03)
    parser.add_argument("--robust-step-size", type=float, default=0.01)
    parser.add_argument("--fast-dro-rho", type=float, default=0.0)
    parser.add_argument("--eval-every", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--no-amp", action="store_true", default=False)
    parser.add_argument("--no-augment", action="store_true", default=False)
    parser.add_argument("--class-balanced", action="store_true", default=False, help="For --method erm: uniform-over-classes (no-OT) sampling 1/(K*n_y)")
    parser.add_argument("--ref-distance-ess-tau", type=float, default=None, help="For --method poter: non-OT cosine distance to per-class Val-Ref centroid + Per-Class Auto-ESS")
    parser.add_argument("--max-hours", type=float, default=10.8)
    parser.add_argument("--resume-key", help="Enable 10-epoch recovery for a locked validation-only POTER protocol")
    args = parser.parse_args()
    if args.resume_key and (args.method != "poter" or not args.validation_only):
        parser.error("--resume-key requires validation-only POTER training")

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
    class_name_by_y = df.groupby("y")["class_name"].first().to_dict()
    pair_by_g = {
        int(gid): f"g{int(gid)} ({r['class_name']}/{r['context_name']}, [{r['role']}])"
        for gid, r in df.groupby("group_id")[["class_name", "context_name", "role"]].first().iterrows()
    }

    train_tfm = build_tensor_train_transform(not args.no_augment)
    tr_df = df[df["split_name"] == "train"].reset_index(drop=True)
    val_df = df[df["split_name"] == "val_select"].reset_index(drop=True)
    tst_df = df[df["split_name"] == "test"].reset_index(drop=True)

    tr_ds = AdaptiveRamDataset(
        tr_df["img_path"].tolist(), tr_df["y"].to_numpy(), tr_df["group_id"].to_numpy(), tr_df["img_id"].to_numpy(),
        is_train=True, tfm=train_tfm,
    )
    val_ds = AdaptiveRamDataset(
        val_df["img_path"].tolist(), val_df["y"].to_numpy(), val_df["group_id"].to_numpy(), val_df["img_id"].to_numpy(),
        is_train=False, tfm=None,
    )
    mean_gpu = torch.tensor(IMAGENET_MEAN, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    std_gpu = torch.tensor(IMAGENET_STD, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    print(
        f"Loaded NICO++95 FACTS ({n_classes} cls, {n_groups} grps; mode={tr_ds.mode}): "
        f"{len(tr_ds)} train / {len(val_ds)} val_select in {time.monotonic()-t0:.1f}s.",
        flush=True,
    )

    y_tr = tr_df["y"].to_numpy(np.int64)
    g_tr = tr_df["group_id"].to_numpy(np.int64)
    roles_tr = tr_df["role"].to_numpy()

    sampler = None
    ot_summary = None
    if args.method == "erm" and args.class_balanced:
        cls_counts = np.bincount(y_tr, minlength=n_classes).astype(np.float64)
        sample_w = 1.0 / np.maximum(cls_counts[y_tr], 1.0)
        sample_w = sample_w / (sample_w.mean() + 1e-12)
        ess = float((sample_w.sum() ** 2) / (sample_w ** 2).sum())
        ot_summary = {
            "mode": "uniform_over_classes_no_ot",
            "ess": round(ess, 1),
            "ess_pct": round(100.0 * ess / len(sample_w), 2),
        }
        print(f"[CLASS-BALANCED NO-OT] {ot_summary}", flush=True)
        sampler = WeightedRandomSampler(torch.DoubleTensor(sample_w), len(y_tr), replacement=True)
    elif args.method == "groupdro":
        counts = np.bincount(g_tr, minlength=n_groups).astype(np.float64)
        sample_w = 1.0 / np.maximum(counts[g_tr], 1.0)
        sampler = WeightedRandomSampler(torch.DoubleTensor(sample_w), len(g_tr), replacement=True)
    elif args.method == "poter":
        cache = torch.load(args.cache, map_location="cpu", weights_only=False)
        assert np.array_equal(np.asarray(cache["y_train"]), y_tr), "Feature cache y_train mismatch!"
        if args.ref_distance_ess_tau is not None:
            # Non-OT control: per-class cosine distance to Val-Ref centroid -> median/MAD -> Auto-ESS
            X_tr_np = np.asarray(cache["X_train"], dtype=np.float64)
            X_val_np = np.asarray(cache["X_val"], dtype=np.float64)
            y_val_np = np.asarray(cache["y_val"]).reshape(-1)
            f_star = np.zeros(len(y_tr), dtype=np.float64)
            for c_id in np.unique(y_tr):
                mt = (y_tr == c_id)
                mv = (y_val_np == c_id)
                Xt = X_tr_np[mt]
                Xt = Xt / np.maximum(np.linalg.norm(Xt, axis=1, keepdims=True), 1e-12)
                Xv = X_val_np[mv]
                Xv = Xv / np.maximum(np.linalg.norm(Xv, axis=1, keepdims=True), 1e-12)
                cent = Xv.mean(axis=0)
                cent = cent / max(float(np.linalg.norm(cent)), 1e-12)
                dist = 1.0 - (Xt @ cent)  # lower distance => closer to conflicting reference
                med = float(np.median(dist))
                mad = float(np.median(np.abs(dist - med)))
                f_star[mt] = (dist - med) / (mad if mad > 1e-12 else 1.0)
            f_star -= f_star.min()
            w, auto_diag = compute_auto_ess_weights(
                f_star, cache["y_train"], target_ess_ratio=args.ref_distance_ess_tau, clip_cap=args.clip_cap
            )
            ot_mode = "ref_distance_auto_ess"
        else:
            if "f_star" in cache:
                if not np.array_equal(cache["img_ids"], tr_df["img_id"].to_numpy()) or cache["manifest_sha256"] != manifest_sha:
                    raise ValueError("Frozen OT scores do not match the training manifest")
                f_star = cache["f_star"]
            else:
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
            elif args.fixed_temperature is not None:
                w, auto_diag = compute_global_auto_ess_weights(
                    f_star, y_tr, clip_cap=args.clip_cap, fixed_temperature=args.fixed_temperature)
                ot_mode = "fixed_global_temperature"
            else:
                w = compute_sample_weights(f_star, cache["y_train"], f_power=args.f_power, clip_cap=args.clip_cap)
                auto_diag = None
                ot_mode = "fixed_alpha"
        from assignment import assigned_weights
        w = assigned_weights(w, cache, tr_df)
        ot_mode = "locked_assignment_" + cache["arm"]
        ess = float((w.sum() ** 2) / (w ** 2).sum())
        m_a = float(w[roles_tr == "A"].mean())
        m_c = float(w[roles_tr == "C"].mean())
        per_cls_ess_pct = {}
        for c_id in range(n_classes):
            wc = w[y_tr == c_id]
            ess_c = float((wc.sum() ** 2) / (wc ** 2).sum())
            per_cls_ess_pct[class_name_by_y[c_id]] = round(100.0 * ess_c / len(wc), 2)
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
            "per_class_ess_pct": per_cls_ess_pct,
            "auto_ess_details": auto_diag,
        }
        print(f"[POTER] {ot_summary}", flush=True)
        sampler = WeightedRandomSampler(torch.DoubleTensor(w), len(w), replacement=True)
        if args.validation_only:
            pd.DataFrame(dict(img_id=tr_df["img_id"], group_id=g_tr, p=w/w.sum())).to_csv(
                args.run_dir / "sampling_probabilities.csv", index=False)

    nw = args.num_workers if os.name != "nt" else 0
    tr_loader = DataLoader(
        tr_ds, batch_size=args.batch_size, shuffle=(sampler is None), sampler=sampler,
        num_workers=nw, pin_memory=(device.type == "cuda"), persistent_workers=(nw > 0),
    )
    val_loader = DataLoader(
        val_ds, batch_size=256, shuffle=False, num_workers=nw,
        pin_memory=(device.type == "cuda"), persistent_workers=(nw > 0),
    )
    model = make_resnet50(device, num_classes=n_classes)
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    criterion = nn.CrossEntropyLoss(reduction="none")
    adv_probs = torch.ones(n_groups, device=device) / float(n_groups)

    cfg = {
        "dataset": "NICOpp95_FACTS",
        "n_classes": n_classes,
        "n_groups": n_groups,
        "method": args.method,
        "seed": args.seed,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "f_power": (None if (args.auto_ess_tau is not None or args.global_auto_ess_tau is not None or args.ref_distance_ess_tau is not None) else args.f_power) if args.method == "poter" else None,
        "auto_ess_tau": args.auto_ess_tau if args.method == "poter" else None,
        "global_auto_ess_tau": args.global_auto_ess_tau if args.method == "poter" else None,
        "ref_distance_ess_tau": args.ref_distance_ess_tau if args.method == "poter" else None,
        "class_balanced": bool(args.class_balanced) if args.method == "erm" else None,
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
    if args.fixed_temperature is not None:
        cfg.update(fixed_temperature=args.fixed_temperature, f_power=None)
    (args.run_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    val_csv_path = args.run_dir / "val.csv"
    val_fields = ["epoch", "train_loss", "dro_active_frac", "dro_batch_ess_pct", "val_avg", "val_wga", "val_worst_group"] + [
        f"val_g{g}" for g in range(n_groups)
    ]
    val_rows = []
    best_val_wga, best_val_avg, best_epoch = -1.0, -1.0, -1

    print(
        f"Training {args.method.upper()} on NICO++95 FACTS (seed={args.seed}, ep={args.epochs}, lr={args.lr}, wd={args.weight_decay}, "
        f"auto_tau={args.auto_ess_tau}, glob_tau={args.global_auto_ess_tau}, f_power={args.f_power}, rho={args.fast_dro_rho}, amp={use_amp}) -> {args.run_dir.name}",
        flush=True,
    )

    ep_times = []
    recovery = None
    start_epoch, prior_elapsed = 0, 0.0
    if args.resume_key:
        from epoch_recovery import EpochRecovery
        recovery = EpochRecovery(args.run_dir, args.resume_key, cfg, model, optimizer, scaler, device)
        restored = recovery.restore()
        if restored:
            start_epoch, val_rows, ep_times, best_epoch, best_val_wga, best_val_avg, prior_elapsed = restored
    epoch = start_epoch - 1
    for epoch in range(start_epoch, args.epochs):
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
        if recovery and ((epoch + 1) % 10 == 0 or epoch + 1 == args.epochs):
            recovery.save(epoch + 1, val_rows, ep_times, prior_elapsed + time.monotonic() - t0)
        if (time.monotonic() - t0) / 3600.0 >= args.max_hours:
            print(f"Session budget reached at epoch {epoch}; stopping cleanly.", flush=True)
            break

    with val_csv_path.open("w", newline="", encoding="utf-8") as fh:
        w_csv = csv.DictWriter(fh, fieldnames=val_fields)
        w_csv.writeheader()
        w_csv.writerows(val_rows)

    if args.validation_only:
        if epoch + 1 != args.epochs:
            raise RuntimeError(f"Incomplete fit at epoch {epoch+1}/{args.epochs}")
        receipt = dict(seed=args.seed, epochs_completed=epoch+1, best_epoch=best_epoch, val_wga=best_val_wga,
                       val_avg=best_val_avg, runtime_minutes=(prior_elapsed + time.monotonic()-t0)/60, config=cfg)
        tmp = args.run_dir / "validation_complete.tmp"
        tmp.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
        tmp.replace(args.run_dir / "validation_complete.json")
        if recovery:
            recovery.path.unlink(missing_ok=True)
        return
    tst_ds = AdaptiveRamDataset(tst_df["img_path"].tolist(), tst_df["y"], tst_df["group_id"], tst_df["img_id"], is_train=False)
    tst_loader = DataLoader(tst_ds, batch_size=256, shuffle=False, num_workers=nw, pin_memory=(device.type == "cuda"))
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
    per_class_recall = {
        class_name_by_y[i]: round(100.0 * cm[i, i] / max(1, cm[i].sum()), 2) for i in range(n_classes)
    }

    result = {
        "run_name": args.run_dir.name,
        "dataset": "NICOpp95_FACTS",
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
