"""Fast FP16 worker for RoadVehicles Matrix C-Hard full benchmark (ERM, GroupDRO, POTER, DFR).

Optimizations vs. legacy 9h FP32 script:
  - FP16 Tensor Core AMP (FP32 master weights + GradScaler) -> ~4-6x faster on Tesla T4
  - Pre-loads all 8,800 JPEGs into RAM (~170 MB) -> zero disk I/O bottleneck
  - Strict Val-only checkpointing during training; evaluates Test ONCE on best_validation.pt
    and once on last_training.pt (zero test peeking + 2x faster epoch eval)
  - Supports exact Matrix C-Moderate parity (lr=1e-5, wd=1.0, 300 epochs -> ~45 min/run on T4)
    OR fast standard profile (lr=1e-3, wd=1e-4, 50 epochs -> ~8 min/run on T4)
"""

import argparse
import csv
import hashlib
import io
import json
import os
import pathlib
import sys
import time
import zipfile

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

from ot_reweight import (
    compute_auto_ess_weights,
    compute_global_auto_ess_weights,
    compute_ot_potentials,
    compute_sample_weights,
)

FOREGROUND_CLASSES = ("car", "motorcycle", "truck", "bicycle")
BACKGROUND_CLASSES = (
    "highway",
    "parking_lot",
    "downtown",
    "bridge",
    "construction_site",
    "desert_road",
    "park",
    "forest_path",
)
ROLES = [
    ["A", "A", "A", "N", "C", "N", "C", "C"],
    ["A", "C", "A", "A", "C", "N", "N", "C"],
    ["A", "C", "N", "A", "A", "N", "C", "C"],
    ["C", "C", "N", "C", "C", "C", "A", "A"],
]
ROLES_FLAT = [r for row in ROLES for r in row]


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_tensor_train_transform(augment: bool):
    # Exact 1-to-1 parity with baselines/poter/data/cub_dataset.py (get_transform_cub, augment_photometric=False)
    # Operates directly on in-RAM uint8 (3, 256, 256) CHW tensors -> ZERO JPEG decode / PIL overhead per epoch!
    if augment:
        return transforms.Compose([
            transforms.RandomResizedCrop(
                (224, 224),
                scale=(0.7, 1.0),
                ratio=(1.0, 1.3333333333333333),
                interpolation=transforms.InterpolationMode.BILINEAR,
                antialias=True,
            ),
            transforms.RandomHorizontalFlip(),
        ])
    return None


class RamTensorDataset(Dataset):
    """Pre-decoded uint8 CHW tensor dataset in RAM (zero disk I/O & zero JPEG decode per epoch)."""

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
            # CenterCrop(224) on 256x256
            x = x[:, 16:240, 16:240]
        return x, int(self.ys[idx]), int(self.gs[idx])


def _decode_rgb_256(raw_bytes: bytes) -> np.ndarray:
    img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    if img.size != (256, 256):
        img = img.resize((256, 256), Image.BILINEAR)
    return np.asarray(img, dtype=np.uint8)


def load_ram_splits(rv_dir: pathlib.Path, zip_path: pathlib.Path = None, names=("train", "val", "test")):
    meta_path = rv_dir / "metadata.csv"
    df = pd.read_csv(meta_path)
    df["group_id"] = df["y"] * 8 + df["place"]
    zf = zipfile.ZipFile(zip_path, "r") if zip_path is not None else None
    zip_prefix = ""
    if zf is not None:
        names = zf.namelist()
        if any(n.startswith("data/final_dataset/images/") for n in names):
            zip_prefix = "data/final_dataset/"
    splits = {}
    try:
        for sid, name in [(0, "train"), (1, "val"), (2, "test")]:
            if name not in names:
                continue
            sub = df[df["split"] == sid].reset_index(drop=True)
            n = len(sub)
            crop_eval = (name != "train")
            side = 224 if crop_eval else 256
            arr = np.empty((n, 3, side, side), dtype=np.uint8)
            for i, fn in enumerate(sub["img_filename"]):
                fp = rv_dir / fn
                raw = fp.read_bytes() if fp.is_file() else zf.read(f"{zip_prefix}{fn}") if zf is not None else None
                if raw is None:
                    raise FileNotFoundError(f"Missing image: {fp}")
                hwc = _decode_rgb_256(raw)
                if crop_eval:
                    hwc = hwc[16:240, 16:240, :]
                arr[i] = np.transpose(hwc, (2, 0, 1))
            splits[name] = (
                torch.from_numpy(arr),
                sub["y"].to_numpy(np.int64),
                sub["group_id"].to_numpy(np.int64),
                sub["img_id"].to_numpy(np.int64),
            )
    finally:
        if zf is not None:
            zf.close()
    return splits, meta_path


def make_resnet50(device: torch.device, num_classes: int = 4):
    torch_home = pathlib.Path(os.environ.get("TORCH_HOME", pathlib.Path.home() / ".cache" / "torch"))
    cached_ckpt = torch_home / "hub" / "checkpoints" / "resnet50-0676ba61.pth"
    if cached_ckpt.is_file():
        try:
            model = torchvision.models.resnet50(weights=None)
        except TypeError:
            model = torchvision.models.resnet50(pretrained=False)
        model.load_state_dict(torch.load(cached_ckpt, map_location="cpu", weights_only=True))
    else:
        try:
            model = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V1)
        except AttributeError:
            model = torchvision.models.resnet50(pretrained=True)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model.to(device)


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def normalize_u8_batch(x_u8: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    return x_u8.float().mul_(1.0 / 255.0).sub_(mean).div_(std)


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
    for gid in range(32):
        mask = g == gid
        if not np.any(mask):
            raise RuntimeError(f"Empty group {gid} during evaluation!")
        per_group.append(100.0 * float((p[mask] == y[mask]).mean()))
    avg = 100.0 * float((p == y).mean())
    wg = int(np.argmin(per_group))
    return {
        "n": int(len(y)),
        "y": y,
        "g": g,
        "pred": p,
        "conf": c,
        "overall": avg,
        "wga": float(per_group[wg]),
        "worst_group_id": wg,
        "worst_group": f"g{wg} ({FOREGROUND_CLASSES[wg // 8]}/{BACKGROUND_CLASSES[wg % 8]})",
        "per_group": per_group,
    }


def role_breakdown(pg):
    out = {}
    for code, name in [("A", "aligned"), ("N", "neutral"), ("C", "conflicting")]:
        out[name] = round(float(np.mean([pg[g] for g in range(32) if ROLES_FLAT[g] == code])), 4)
    return out


def chi2_fast_dro_loss(per_sample_loss: torch.Tensor, rho: float):
    """Exact O(B log B) dual solver for chi^2-DRO (Levy et al., NeurIPS 2020).

    Solves:
        min_{eta in R}  eta + sqrt(1 + 2*rho) * sqrt( (1/B) * sum_i [l_i - eta]_+^2 )
    corresponding to sup_{p in Delta_B, 0.5 * D_{chi^2}(p || u) <= rho} sum_i p_i l_i
    (normalized batch ESS/B >= 1 / (1 + 2*rho)).

    Uses shift-invariant float64 arithmetic for the 1D dual solve to prevent
    catastrophic cancellation on large/near-constant losses, and handles tied
    maxima explicitly when uniform mass over tied maxima fits inside the chi^2 ball.
    """
    if rho <= 0.0:
        return per_sample_loss.mean(), 1.0, 1.0

    B = int(per_sample_loss.numel())
    if B <= 1:
        return per_sample_loss.mean(), 1.0, 1.0

    c = float(np.sqrt(1.0 + 2.0 * float(rho)))
    loss_f64 = per_sample_loss.double()
    if not bool(torch.isfinite(loss_f64).all().item()):
        # Preserve NaN/Inf cleanly so FP16 GradScaler can skip the step without crashing.
        return per_sample_loss.mean(), 0.0, 0.0

    early_mode = None
    q_max = None
    m_max = 0
    with torch.no_grad():
        v_raw, _ = torch.sort(loss_f64.detach(), descending=True)
        v0 = v_raw[0]
        span = float((v0 - v_raw[-1]).item())
        if span <= 1e-12 * max(1.0, abs(float(v0.item()))):
            early_mode = "constant"
        else:
            tol_max = 1e-12 * max(1.0, abs(float(v0.item())))
            max_mask = (v0 - loss_f64.detach()) <= tol_max
            m_max = int(max_mask.sum().item())
            if m_max > 0 and (float(B) / float(m_max) - 1.0) <= 2.0 * float(rho) + 1e-12:
                early_mode = "tied_maxima"
                q_max = max_mask.to(per_sample_loss.dtype) / float(m_max)
            else:
                v = v_raw - v0  # v[0] == 0.0, all v <= 0.0
                ks = torch.arange(1, B + 1, device=v.device, dtype=torch.float64)
                s1 = torch.cumsum(v, dim=0)
                s2 = torch.cumsum(v * v, dim=0)
                mu = s1 / ks
                var = torch.clamp(s2 / ks - mu * mu, min=0.0)
                denom = (c * c) * (ks / float(B)) - 1.0
                valid_k = denom > 1e-12
                z = torch.sqrt(torch.where(valid_k, var / torch.clamp(denom, min=1e-12), torch.zeros_like(var)))
                eta_cand = mu - z
                lower = torch.empty_like(v)
                lower[:-1] = v[1:]
                lower[-1] = -1e300
                in_interval = valid_k & (eta_cand <= v + 1e-9 * max(1.0, span)) & (eta_cand >= lower - 1e-9 * max(1.0, span))
                if torch.any(in_interval):
                    idx = int(torch.nonzero(in_interval, as_tuple=False)[0].item())
                    eta_shift = eta_cand[idx]
                else:
                    cands = eta_cand[valid_k]
                    if cands.numel() == 0:
                        eta_shift = v[-1]
                    else:
                        diffs = torch.relu(v[None, :] - cands[:, None])
                        vals = cands + c * torch.sqrt((diffs * diffs).mean(dim=1))
                        eta_shift = cands[int(torch.argmin(vals).item())]

                eta_star = v0 + eta_shift
                pos = torch.relu(v - eta_shift)
                active_frac = float((pos > 0).double().mean().item())
                w_eff = pos / (pos.sum() + 1e-30)
                batch_ess_ratio = float(1.0 / (float(B) * float((w_eff * w_eff).sum().item()) + 1e-30))

    if early_mode == "constant":
        return per_sample_loss.mean(), 1.0, 1.0
    if early_mode == "tied_maxima":
        frac = float(m_max) / float(B)
        return (q_max * per_sample_loss).sum(), frac, frac

    # Compute exact shift-invariant excess in float64 (preserving autograd to per_sample_loss)
    excess = torch.relu((loss_f64 - v0) - eta_shift)
    mean_sq = (excess * excess).mean()
    if float(mean_sq.detach().item()) <= 0.0:
        return per_sample_loss.mean(), 1.0, 1.0
    loss_out = eta_star + c * torch.sqrt(mean_sq)
    return loss_out.to(per_sample_loss.dtype), active_frac, batch_ess_ratio


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=["erm", "groupdro", "poter"], required=True)
    parser.add_argument("--rv-dir", type=pathlib.Path, required=True, help="Directory with metadata.csv & images/")
    parser.add_argument("--run-dir", type=pathlib.Path, required=True)
    parser.add_argument("--cache", type=pathlib.Path, default=None, help="Feature cache (.pt) required for poter")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=1.0)
    parser.add_argument("--f-power", type=float, default=0.1)
    parser.add_argument("--auto-ess-tau", type=float, default=None, help="If set (e.g. 0.43), enables Level-1 Per-Class Auto-ESS instead of fixed --f-power")
    parser.add_argument("--global-auto-ess-tau", type=float, default=None, help="If set (e.g. 0.43), enables Global Auto-ESS (single shared temperature T_global) for Gate B ablations")
    parser.add_argument("--clip-cap", type=float, default=20.0)
    parser.add_argument("--fixed-temperature", type=float, help="Shared temperature in the global ESS sampler's standardized score units")
    parser.add_argument("--validation-only", action="store_true", help="Retain the validation-selected checkpoint and defer test evaluation")
    parser.add_argument("--reg-scale", type=float, default=0.03)
    parser.add_argument("--robust-step-size", type=float, default=0.01)
    parser.add_argument("--fast-dro-rho", type=float, default=0.0, help="Online chi^2 Fast-DRO radius rho (>0 enables Levy et al. NeurIPS 2020 chi^2-DRO loss)")
    parser.add_argument("--eval-every", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--no-amp", action="store_true", default=False)
    parser.add_argument("--no-augment", action="store_true", default=False)
    parser.add_argument("--class-balanced", action="store_true", default=False, help="For --method erm: use uniform-over-classes (no-OT) WeightedRandomSampler")
    parser.add_argument("--save-sampling-probabilities", action="store_true", help="Export the fixed per-image probabilities for a replacement sampler.")
    parser.add_argument("--zip-path", type=pathlib.Path, default=None, help="Optional zip fallback for missing images")
    parser.add_argument("--max-hours", type=float, default=10.5)
    parser.add_argument("--resume-key", help="Enable 10-epoch recovery for a locked validation-only POTER protocol")
    args = parser.parse_args()
    if args.resume_key and (args.method != "poter" or not args.validation_only):
        parser.error("--resume-key requires validation-only POTER training")
    if args.fixed_temperature is not None and (args.method != "poter" or args.auto_ess_tau is not None or args.global_auto_ess_tau is not None):
        parser.error("Fixed temperature requires POTER without an ESS target")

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
    names = ("train", "val") if args.validation_only else ("train", "val", "test")
    splits, meta_path = load_ram_splits(args.rv_dir, zip_path=args.zip_path, names=names)
    meta_sha = sha256_file(meta_path)
    train_tfm = build_tensor_train_transform(not args.no_augment)

    tr_ds = RamTensorDataset(*splits["train"], tfm=train_tfm)
    val_ds = RamTensorDataset(*splits["val"], tfm=None)
    mean_gpu = torch.tensor(IMAGENET_MEAN, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    std_gpu = torch.tensor(IMAGENET_STD, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    image_count = sum(len(split[1]) for split in splits.values())
    print(f"Pre-decoded {image_count:,} uint8 tensors in RAM in {time.monotonic() - t0:.1f}s.", flush=True)

    g_tr = splits["train"][2]
    y_tr = splits["train"][1]

    sampler = None
    ot_summary = None
    if args.method == "erm" and args.class_balanced:
        cls_counts = np.bincount(y_tr, minlength=4).astype(np.float64)
        sample_w = 1.0 / np.maximum(cls_counts[y_tr], 1.0)
        sampler = WeightedRandomSampler(torch.DoubleTensor(sample_w), len(y_tr), replacement=True)
    elif args.method == "groupdro":
        counts = np.bincount(g_tr, minlength=32).astype(np.float64)
        sample_w = 1.0 / np.maximum(counts[g_tr], 1.0)
        sampler = WeightedRandomSampler(torch.DoubleTensor(sample_w), len(g_tr), replacement=True)
    elif args.method == "poter":
        cache = torch.load(args.cache, map_location="cpu", weights_only=False)
        assert np.array_equal(np.asarray(cache["y_train"]), y_tr), (
            f"Feature cache y_train mismatch vs metadata.csv (len {len(cache['y_train'])} vs {len(y_tr)})!"
        )
        if "train_img_ids" in cache and not np.array_equal(cache["train_img_ids"], splits["train"][3]):
            raise ValueError("Feature cache training image IDs/order differ from metadata.csv")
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
                f_star, cache["y_train"], clip_cap=args.clip_cap, fixed_temperature=args.fixed_temperature,
            )
            ot_mode = "fixed_global_temperature"
        else:
            w = compute_sample_weights(f_star, cache["y_train"], f_power=args.f_power, clip_cap=args.clip_cap)
            auto_diag = None
            ot_mode = "fixed_alpha"
        roles_tr = np.array([ROLES_FLAT[int(g)] for g in g_tr])
        ess = float((w.sum() ** 2) / (w ** 2).sum())
        ot_summary = {
            "mode": ot_mode,
            "f_power": args.f_power if ot_mode == "fixed_alpha" else None,
            "auto_ess_tau": args.auto_ess_tau,
            "global_auto_ess_tau": args.global_auto_ess_tau,
            "clip_cap": args.clip_cap,
            "reg_scale": args.reg_scale,
            "mean_A": round(float(w[roles_tr == "A"].mean()), 4),
            "mean_N": round(float(w[roles_tr == "N"].mean()), 4),
            "mean_C": round(float(w[roles_tr == "C"].mean()), 4),
            "ratio_C_over_A": round(float(w[roles_tr == "C"].mean() / max(w[roles_tr == "A"].mean(), 1e-12)), 3),
            "max_w": round(float(w.max()), 3),
            "ess": round(ess, 1),
            "ess_pct": round(100.0 * ess / len(w), 2),
            "auto_ess_details": auto_diag,
        }
        print(f"[POTER] {ot_summary}", flush=True)
        sampler = WeightedRandomSampler(torch.DoubleTensor(w), len(w), replacement=True)

    if args.save_sampling_probabilities and sampler is not None:
        probabilities = sampler.weights.numpy()
        pd.DataFrame({
            "img_id": splits["train"][3],
            "group_id": g_tr,
            "p": probabilities / probabilities.sum(),
        }).to_csv(args.run_dir / "sampling_probabilities.csv", index=False)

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
    model = make_resnet50(device, num_classes=4)
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    criterion = nn.CrossEntropyLoss(reduction="none")
    adv_probs = torch.ones(32, device=device) / 32.0

    cfg = {
        "dataset": "RoadVehicles_MatrixCHard",
        "method": args.method,
        "seed": args.seed,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "f_power": (None if (args.auto_ess_tau is not None or args.global_auto_ess_tau is not None) else args.f_power) if args.method == "poter" else None,
        "auto_ess_tau": args.auto_ess_tau if args.method == "poter" else None,
        "global_auto_ess_tau": args.global_auto_ess_tau if args.method == "poter" else None,
        "class_balanced": bool(args.class_balanced) if args.method == "erm" else None,
        "clip_cap": args.clip_cap if args.method == "poter" else None,
        "reg_scale": args.reg_scale if args.method == "poter" else None,
        "robust_step_size": args.robust_step_size if args.method == "groupdro" else None,
        "fast_dro_rho": args.fast_dro_rho if args.fast_dro_rho > 0.0 else None,
        "amp_fp16": use_amp,
        "augment_data": not args.no_augment,
        "metadata_sha256": meta_sha,
        "cache_sha256": sha256_file(args.cache) if args.cache else None,
        "ot_summary": ot_summary,
    }
    if args.fixed_temperature is not None:
        cfg.update(fixed_temperature=args.fixed_temperature, f_power=None)
    (args.run_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    val_csv_path = args.run_dir / "val.csv"
    val_fields = ["epoch", "train_loss", "dro_active_frac", "dro_batch_ess_pct", "val_avg", "val_wga", "val_worst_group"] + [f"val_g{g}" for g in range(32)]
    val_rows = []

    best_val_wga = -1.0
    best_val_avg = -1.0
    best_epoch = -1
    best_adv = None

    print(
        f"Training {args.method.upper()} (seed={args.seed}, ep={args.epochs}, lr={args.lr}, wd={args.weight_decay}, "
        f"auto_ess_tau={args.auto_ess_tau}, fast_dro_rho={args.fast_dro_rho}, amp={use_amp}) -> {args.run_dir.name}",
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
        loss_sum = 0.0
        act_sum = 0.0
        bess_sum = 0.0
        n_batches = 0

        for x, y, g in tr_loader:
            x = normalize_u8_batch(x.to(device, non_blocking=True), mean_gpu, std_gpu)
            y = y.to(device, non_blocking=True)
            g = g.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(x)
            per_sample = criterion(logits.float(), y)
            if args.method == "groupdro":
                g_map = (g[:, None] == torch.arange(32, device=device)[None, :]).float()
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
        do_eval = (epoch % args.eval_every == 0) or (epoch == args.epochs - 1)
        if do_eval:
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
            for g in range(32):
                row[f"val_g{g}"] = round(vres["per_group"][g], 4)
            val_rows.append(row)

            # Strict Val-WGA selection (tie-break by Val Avg)
            if (vres["wga"] > best_val_wga + 1e-6) or (
                abs(vres["wga"] - best_val_wga) <= 1e-6 and vres["overall"] > best_val_avg
            ):
                best_val_wga = vres["wga"]
                best_val_avg = vres["overall"]
                best_epoch = epoch
                best_adv = adv_probs.detach().cpu().numpy().tolist() if args.method == "groupdro" else None
                torch.save(
                    {
                        "model": model.state_dict(),
                        "epoch": epoch,
                        "val_wga": best_val_wga,
                        "val_avg": best_val_avg,
                        "adv_probs": best_adv,
                        "config": cfg,
                    },
                    args.run_dir / "best_validation.pt",
                )

            if epoch % max(1, args.epochs // 10) == 0 or epoch == args.epochs - 1:
                print(
                    f"Summary epoch {epoch:3d}/{args.epochs-1} | loss={mean_loss:.4f} | "
                    f"val_avg={vres['overall']:.2f}% | val_WGA={vres['wga']:.2f}% ({vres['worst_group']}) | best={best_val_wga:.2f}%@ep{best_epoch}",
                    flush=True,
                )

        ep_times.append(time.monotonic() - ep_t0)
        if recovery and ((epoch + 1) % 10 == 0 or epoch + 1 == args.epochs):
            recovery.save(epoch + 1, val_rows, ep_times, prior_elapsed + time.monotonic() - t0)
        if (time.monotonic() - t0) / 3600.0 >= args.max_hours:
            print(f"Session budget reached at epoch {epoch}; stopping cleanly.", flush=True)
            break

    # Save val.csv
    with val_csv_path.open("w", newline="", encoding="utf-8") as fh:
        w_csv = csv.DictWriter(fh, fieldnames=val_fields)
        w_csv.writeheader()
        w_csv.writerows(val_rows)

    if args.validation_only:
        if epoch + 1 != args.epochs:
            raise RuntimeError(f"Stopped at {epoch + 1}/{args.epochs} epochs. Rerun the unfinished fit.")
        receipt = dict(seed=args.seed, epochs_completed=epoch + 1, best_epoch=best_epoch,
                       temperature=args.fixed_temperature, val_wga=best_val_wga, val_avg=best_val_avg,
                       metadata_sha256=meta_sha, runtime_minutes=(prior_elapsed + time.monotonic() - t0) / 60)
        temp_path = args.run_dir / "validation_complete.tmp"
        temp_path.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
        temp_path.replace(args.run_dir / "validation_complete.json")
        if recovery:
            recovery.path.unlink(missing_ok=True)
        return

    test_loader = DataLoader(
        RamTensorDataset(*splits["test"], tfm=None), batch_size=256, shuffle=False,
        num_workers=nw, pin_memory=(device.type == "cuda"),
    )
    # Evaluate LAST epoch once on Test
    last_test = evaluate_split(model, test_loader, device, mean_gpu, std_gpu, use_amp=use_amp)
    torch.save(
        {"model": model.state_dict(), "epoch": epoch, "config": cfg},
        args.run_dir / "last_training.pt",
    )

    # Evaluate BEST validation checkpoint ONCE on Test
    best_ckpt = torch.load(args.run_dir / "best_validation.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(best_ckpt["model"])
    best_test = evaluate_split(model, test_loader, device, mean_gpu, std_gpu, use_amp=use_amp)
    best_val = evaluate_split(model, val_loader, device, mean_gpu, std_gpu, use_amp=use_amp)

    # Save test_predictions.csv
    pred_df = pd.DataFrame({
        "img_id": splits["test"][3],
        "y_true": best_test["y"],
        "y_pred": best_test["pred"],
        "group_id": best_test["g"],
        "correct": (best_test["y"] == best_test["pred"]).astype(int),
        "confidence": np.round(best_test["conf"], 6),
    })
    pred_df.to_csv(args.run_dir / "test_predictions.csv", index=False)

    cm = np.zeros((4, 4), dtype=int)
    for yt, yp in zip(best_test["y"], best_test["pred"]):
        cm[int(yt), int(yp)] += 1
    per_class_recall = {FOREGROUND_CLASSES[i]: round(100.0 * cm[i, i] / cm[i].sum(), 2) for i in range(4)}
    rm = role_breakdown(best_test["per_group"])

    result = {
        "run_name": args.run_dir.name,
        "method": args.method,
        "seed": args.seed,
        "f_power": (None if (args.auto_ess_tau is not None or args.global_auto_ess_tau is not None) else args.f_power) if args.method == "poter" else None,
        "auto_ess_tau": args.auto_ess_tau if args.method == "poter" else None,
        "global_auto_ess_tau": args.global_auto_ess_tau if args.method == "poter" else None,
        "class_balanced": bool(args.class_balanced) if args.method == "erm" else None,
        "fast_dro_rho": args.fast_dro_rho if args.fast_dro_rho > 0.0 else None,
        "epochs_completed": epoch + 1,
        "best_epoch": best_epoch,
        "val_avg_percent": round(best_val["overall"], 4),
        "val_wga_percent": round(best_val["wga"], 4),
        "val_worst_group": best_val["worst_group"],
        "test_avg_percent": round(best_test["overall"], 4),
        "test_wga_percent": round(best_test["wga"], 4),
        "test_worst_group": best_test["worst_group"],
        "last_epoch_test_avg_percent": round(last_test["overall"], 4),
        "last_epoch_test_wga_percent": round(last_test["wga"], 4),
        "role_means_percent": rm,
        "shortcut_gap_A_minus_C_pp": round(rm["aligned"] - rm["conflicting"], 4),
        "per_class_recall_percent": per_class_recall,
        "confusion_matrix": cm.tolist(),
        "per_group_test_acc_percent": [round(x, 4) for x in best_test["per_group"]],
        "adv_probs_at_best_val": [round(float(x), 6) for x in best_adv] if best_adv else None,
        "ot_summary": ot_summary,
        "metadata_sha256": meta_sha,
        "runtime_minutes": round((time.monotonic() - t0) / 60.0, 2),
        "mean_epoch_seconds": round(float(np.mean(ep_times)), 2),
    }
    if args.fixed_temperature is not None:
        result.update(fixed_temperature=args.fixed_temperature, f_power=None)
    done_marker.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(
        f"DONE {args.run_dir.name} ({result['runtime_minutes']:.1f} min, {result['mean_epoch_seconds']:.1f}s/ep) | "
        f"Best Ep {best_epoch} | Val WGA={best_val['wga']:.2f}% | "
        f"Test Avg={best_test['overall']:.2f}% | Test WGA={best_test['wga']:.2f}% ({best_test['worst_group']}) | "
        f"[A]={rm['aligned']:.2f}% [N]={rm['neutral']:.2f}% [C]={rm['conflicting']:.2f}%",
        flush=True,
    )


if __name__ == "__main__":
    main()
