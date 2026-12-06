"""Fast FP16 worker for Waterbirds (CUB 2x2 = 4 groups) supporting:
  - Plain ERM / Fast-DRO only (--method erm [--fast-dro-rho R])
  - GroupDRO Oracle (--method groupdro)
  - Vanilla POTER (--method poter --f-power 0.1)
  - Auto-ESS L1 POTER (--method poter --auto-ess-tau 0.43)
  - Dual-chi^2 POTER (--method poter --auto-ess-tau 0.43 --fast-dro-rho 0.50)

Exact 1-to-1 protocol parity with official POTER Waterbirds (Sagawa et al. / POTER):
  - ResNet-50 IMAGENET1K_V1, SGD(lr=1e-5, momentum=0.9, wd=1.0), bs=128, 300 epochs
  - Augmentation: exact get_transform_cub (RandomResizedCrop(224, scale=(0.7,1.0), ratio=(1,4/3)) + HFlip)
  - Strict Val-WGA checkpoint selection (zero test peeking during training)
  - Reports BOTH Adjusted Test Avg (train-group-proportion weighted, Sagawa et al.) & Unadjusted Test Avg
  - Pre-decoded uint8 RAM tensors + FP16 Tensor Core AMP + exact O(B log B) chi^2 Fast-DRO dual solver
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

from ot_reweight import compute_auto_ess_weights, compute_ot_potentials, compute_sample_weights

CLASS_NAMES = ("landbird", "waterbird")
BG_NAMES = ("land", "water")
GROUP_NAMES = ("g0 (landbird/land [A])", "g1 (landbird/water [C])", "g2 (waterbird/land [C])", "g3 (waterbird/water [A])")
GROUP_ROLES = ("A", "C", "C", "A")
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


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


def _decode_rgb_256(path: pathlib.Path) -> np.ndarray:
    with Image.open(path) as im:
        img = im.convert("RGB")
        if img.size != (256, 256):
            img = img.resize((256, 256), Image.BILINEAR)
        return np.asarray(img, dtype=np.uint8)


def load_ram_splits(wb_dir: pathlib.Path):
    meta_path = wb_dir / "metadata.csv"
    df = pd.read_csv(meta_path)
    df["group_id"] = df["y"].astype(np.int64) * 2 + df["place"].astype(np.int64)
    splits = {}
    for sid, name in [(0, "train"), (1, "val"), (2, "test")]:
        sub = df[df["split"] == sid].reset_index(drop=True)
        n = len(sub)
        crop_eval = (name != "train")
        side = 224 if crop_eval else 256
        arr = np.empty((n, 3, side, side), dtype=np.uint8)
        for i, fn in enumerate(sub["img_filename"]):
            hwc = _decode_rgb_256(wb_dir / fn)
            if crop_eval:
                hwc = hwc[16:240, 16:240, :]
            arr[i] = np.transpose(hwc, (2, 0, 1))
        splits[name] = (
            torch.from_numpy(arr),
            sub["y"].to_numpy(np.int64),
            sub["group_id"].to_numpy(np.int64),
            sub["img_id"].to_numpy(np.int64),
        )
    return splits, meta_path


def make_resnet50(device: torch.device, num_classes: int = 2):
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


def normalize_u8_batch(x_u8: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    return x_u8.float().mul_(1.0 / 255.0).sub_(mean).div_(std)


def chi2_fast_dro_loss(per_sample_loss: torch.Tensor, rho: float):
    """Exact O(B log B) dual solver for chi^2-DRO (Levy et al., NeurIPS 2020)."""
    if rho <= 0.0:
        return per_sample_loss.mean(), 1.0, 1.0
    B = int(per_sample_loss.numel())
    if B <= 1:
        return per_sample_loss.mean(), 1.0, 1.0
    c = float(np.sqrt(1.0 + 2.0 * float(rho)))
    with torch.no_grad():
        v, _ = torch.sort(per_sample_loss.detach().float(), descending=True)
        if float((v[0] - v[-1]).item()) < 1e-8:
            eta_star = v[0]
            active_frac = 1.0
            batch_ess_ratio = 1.0
        else:
            ks = torch.arange(1, B + 1, device=v.device, dtype=torch.float32)
            s1 = torch.cumsum(v, dim=0)
            s2 = torch.cumsum(v * v, dim=0)
            mu = s1 / ks
            var = torch.clamp(s2 / ks - mu * mu, min=0.0)
            denom = (c * c) * (ks / float(B)) - 1.0
            valid_k = denom > 1e-9
            z = torch.sqrt(torch.where(valid_k, var / torch.clamp(denom, min=1e-9), torch.zeros_like(var)))
            eta_cand = mu - z
            lower = torch.empty_like(v)
            lower[:-1] = v[1:]
            lower[-1] = -1e30
            in_interval = valid_k & (eta_cand <= v + 1e-6) & (eta_cand >= lower - 1e-6)
            if torch.any(in_interval):
                idx = int(torch.nonzero(in_interval, as_tuple=False)[0].item())
                eta_star = eta_cand[idx]
            else:
                cands = eta_cand[valid_k]
                if cands.numel() == 0:
                    eta_star = v[-1]
                else:
                    diffs = torch.relu(v[None, :] - cands[:, None])
                    vals = cands + c * torch.sqrt((diffs * diffs).mean(dim=1) + 1e-12)
                    eta_star = cands[int(torch.argmin(vals).item())]
            pos = torch.relu(v - eta_star)
            active_frac = float((pos > 0).float().mean().item())
            w_eff = pos / (pos.sum() + 1e-12)
            batch_ess_ratio = float(1.0 / (float(B) * float((w_eff * w_eff).sum().item()) + 1e-12))

    excess = torch.relu(per_sample_loss - eta_star)
    mean_sq = (excess * excess).mean()
    if float(mean_sq.detach().item()) < 1e-14:
        return per_sample_loss.mean(), 1.0, 1.0
    loss = eta_star + c * torch.sqrt(mean_sq + 1e-12)
    return loss, active_frac, batch_ess_ratio


@torch.inference_mode()
def evaluate_split(model, loader, device: torch.device, mean: torch.Tensor, std: torch.Tensor, train_group_props: np.ndarray, use_amp: bool = True):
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
    for gid in range(4):
        mask = g == gid
        if not np.any(mask):
            raise RuntimeError(f"Empty Waterbirds group {gid}!")
        per_group.append(100.0 * float((p[mask] == y[mask]).mean()))
    unadj_avg = 100.0 * float((p == y).mean())
    adj_avg = float(np.sum(train_group_props * np.asarray(per_group)))
    wg = int(np.argmin(per_group))
    return {
        "n": int(len(y)),
        "y": y,
        "g": g,
        "pred": p,
        "conf": c,
        "overall": unadj_avg,
        "adjusted_avg": adj_avg,
        "wga": float(per_group[wg]),
        "worst_group_id": wg,
        "worst_group": GROUP_NAMES[wg],
        "per_group": per_group,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=["erm", "groupdro", "poter"], required=True)
    parser.add_argument("--wb-dir", type=pathlib.Path, required=True, help="Directory with Waterbirds metadata.csv & bird folders")
    parser.add_argument("--run-dir", type=pathlib.Path, required=True)
    parser.add_argument("--cache", type=pathlib.Path, default=None, help="Feature cache (.pt) required for poter")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=1.0)
    parser.add_argument("--f-power", type=float, default=0.1)
    parser.add_argument("--auto-ess-tau", type=float, default=None)
    parser.add_argument("--fast-dro-rho", type=float, default=0.0)
    parser.add_argument("--clip-cap", type=float, default=20.0)
    parser.add_argument("--reg-scale", type=float, default=0.03)
    parser.add_argument("--robust-step-size", type=float, default=0.01)
    parser.add_argument("--eval-every", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--no-amp", action="store_true", default=False)
    parser.add_argument("--no-augment", action="store_true", default=False)
    parser.add_argument("--max-hours", type=float, default=10.5)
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
    splits, meta_path = load_ram_splits(args.wb_dir)
    meta_sha = sha256_file(meta_path)
    train_tfm = build_tensor_train_transform(not args.no_augment)

    tr_ds = RamTensorDataset(*splits["train"], tfm=train_tfm)
    val_ds = RamTensorDataset(*splits["val"], tfm=None)
    test_ds = RamTensorDataset(*splits["test"], tfm=None)
    mean_gpu = torch.tensor(IMAGENET_MEAN, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    std_gpu = torch.tensor(IMAGENET_STD, device=device, dtype=torch.float32).view(1, 3, 1, 1)

    y_tr = splits["train"][1]
    g_tr = splits["train"][2]
    tr_counts = np.bincount(g_tr, minlength=4).astype(np.float64)
    tr_props = tr_counts / tr_counts.sum()
    print(f"Pre-decoded Waterbirds uint8 tensors in RAM in {time.monotonic() - t0:.1f}s (train={len(y_tr)}, val={len(splits['val'][1])}, test={len(splits['test'][1])}).", flush=True)

    sampler = None
    ot_summary = None
    if args.method == "groupdro":
        sample_w = 1.0 / np.maximum(tr_counts[g_tr], 1.0)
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
        else:
            w = compute_sample_weights(f_star, cache["y_train"], f_power=args.f_power, clip_cap=args.clip_cap)
            auto_diag = None
        roles_tr = np.array([GROUP_ROLES[int(g)] for g in g_tr])
        ess = float((w.sum() ** 2) / (w ** 2).sum())
        ot_summary = {
            "mode": "auto_ess_l1" if args.auto_ess_tau is not None else "fixed_alpha",
            "f_power": None if args.auto_ess_tau is not None else args.f_power,
            "auto_ess_tau": args.auto_ess_tau,
            "clip_cap": args.clip_cap,
            "reg_scale": args.reg_scale,
            "mean_A": round(float(w[roles_tr == "A"].mean()), 4),
            "mean_C": round(float(w[roles_tr == "C"].mean()), 4),
            "ratio_C_over_A": round(float(w[roles_tr == "C"].mean() / max(w[roles_tr == "A"].mean(), 1e-12)), 3),
            "per_group_mean_w": [round(float(w[g_tr == gid].mean()), 4) for gid in range(4)],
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
    adv_probs = torch.ones(4, device=device) / 4.0

    cfg = {
        "dataset": "Waterbirds",
        "method": args.method,
        "seed": args.seed,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "f_power": (None if args.auto_ess_tau is not None else args.f_power) if args.method == "poter" else None,
        "auto_ess_tau": args.auto_ess_tau if args.method == "poter" else None,
        "fast_dro_rho": args.fast_dro_rho if args.fast_dro_rho > 0.0 else None,
        "clip_cap": args.clip_cap if args.method == "poter" else None,
        "reg_scale": args.reg_scale if args.method == "poter" else None,
        "amp_fp16": use_amp,
        "augment_data": not args.no_augment,
        "metadata_sha256": meta_sha,
        "cache_sha256": sha256_file(args.cache) if args.cache else None,
        "ot_summary": ot_summary,
    }
    (args.run_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    val_csv_path = args.run_dir / "val.csv"
    val_fields = ["epoch", "train_loss", "dro_active_frac", "dro_batch_ess_pct", "val_avg", "val_adj_avg", "val_wga", "val_worst_group", "val_g0", "val_g1", "val_g2", "val_g3"]
    val_rows = []

    best_val_wga = -1.0
    best_val_adj = -1.0
    best_epoch = -1

    print(
        f"Training {args.method.upper()} on Waterbirds (seed={args.seed}, ep={args.epochs}, lr={args.lr}, wd={args.weight_decay}, "
        f"auto_ess_tau={args.auto_ess_tau}, fast_dro_rho={args.fast_dro_rho}, amp={use_amp}) -> {args.run_dir.name}",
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
                g_map = (g[:, None] == torch.arange(4, device=device)[None, :]).float()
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
            vres = evaluate_split(model, val_loader, device, mean_gpu, std_gpu, tr_props, use_amp=use_amp)
            row = {
                "epoch": epoch,
                "train_loss": round(mean_loss, 5),
                "dro_active_frac": round(mean_act, 4),
                "dro_batch_ess_pct": round(mean_bess_pct, 2),
                "val_avg": round(vres["overall"], 4),
                "val_adj_avg": round(vres["adjusted_avg"], 4),
                "val_wga": round(vres["wga"], 4),
                "val_worst_group": vres["worst_group"],
            }
            for gid in range(4):
                row[f"val_g{gid}"] = round(vres["per_group"][gid], 4)
            val_rows.append(row)

            if (vres["wga"] > best_val_wga + 1e-6) or (
                abs(vres["wga"] - best_val_wga) <= 1e-6 and vres["adjusted_avg"] > best_val_adj
            ):
                best_val_wga = vres["wga"]
                best_val_adj = vres["adjusted_avg"]
                best_epoch = epoch
                torch.save(
                    {"model": model.state_dict(), "epoch": epoch, "val_wga": best_val_wga, "val_adj_avg": best_val_adj, "config": cfg},
                    args.run_dir / "best_validation.pt",
                )

            if epoch % max(1, args.epochs // 10) == 0 or epoch == args.epochs - 1:
                print(
                    f"Summary epoch {epoch:3d}/{args.epochs-1} | loss={mean_loss:.4f} | "
                    f"val_adj={vres['adjusted_avg']:.2f}% | val_WGA={vres['wga']:.2f}% ({vres['worst_group']}) | best={best_val_wga:.2f}%@ep{best_epoch}",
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

    last_test = evaluate_split(model, test_loader, device, mean_gpu, std_gpu, tr_props, use_amp=use_amp)
    torch.save({"model": model.state_dict(), "epoch": epoch, "config": cfg}, args.run_dir / "last_training.pt")

    best_ckpt = torch.load(args.run_dir / "best_validation.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(best_ckpt["model"])
    best_test = evaluate_split(model, test_loader, device, mean_gpu, std_gpu, tr_props, use_amp=use_amp)
    best_val = evaluate_split(model, val_loader, device, mean_gpu, std_gpu, tr_props, use_amp=use_amp)

    pd.DataFrame({
        "img_id": splits["test"][3],
        "y_true": best_test["y"],
        "y_pred": best_test["pred"],
        "group_id": best_test["g"],
        "correct": (best_test["y"] == best_test["pred"]).astype(int),
        "confidence": np.round(best_test["conf"], 6),
    }).to_csv(args.run_dir / "test_predictions.csv", index=False)

    pg = best_test["per_group"]
    aligned_mean = round(0.5 * (pg[0] + pg[3]), 4)
    conflicting_mean = round(0.5 * (pg[1] + pg[2]), 4)
    result = {
        "run_name": args.run_dir.name,
        "dataset": "Waterbirds",
        "method": args.method,
        "seed": args.seed,
        "f_power": (None if args.auto_ess_tau is not None else args.f_power) if args.method == "poter" else None,
        "auto_ess_tau": args.auto_ess_tau if args.method == "poter" else None,
        "fast_dro_rho": args.fast_dro_rho if args.fast_dro_rho > 0.0 else None,
        "epochs_completed": epoch + 1,
        "best_epoch": best_epoch,
        "val_avg_percent": round(best_val["overall"], 4),
        "val_adj_avg_percent": round(best_val["adjusted_avg"], 4),
        "val_wga_percent": round(best_val["wga"], 4),
        "val_worst_group": best_val["worst_group"],
        "test_avg_percent": round(best_test["overall"], 4),
        "test_adj_avg_percent": round(best_test["adjusted_avg"], 4),
        "test_wga_percent": round(best_test["wga"], 4),
        "test_worst_group": best_test["worst_group"],
        "last_epoch_test_adj_avg_percent": round(last_test["adjusted_avg"], 4),
        "last_epoch_test_wga_percent": round(last_test["wga"], 4),
        "aligned_mean_percent": aligned_mean,
        "conflicting_mean_percent": conflicting_mean,
        "shortcut_gap_A_minus_C_pp": round(aligned_mean - conflicting_mean, 4),
        "per_group_test_acc_percent": [round(x, 4) for x in pg],
        "ot_summary": ot_summary,
        "metadata_sha256": meta_sha,
        "runtime_minutes": round((time.monotonic() - t0) / 60.0, 2),
        "mean_epoch_seconds": round(float(np.mean(ep_times)), 2),
    }
    done_marker.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(
        f"DONE {args.run_dir.name} ({result['runtime_minutes']:.1f} min, {result['mean_epoch_seconds']:.1f}s/ep) | "
        f"Best Ep {best_epoch} | Val WGA={best_val['wga']:.2f}% | "
        f"Test Adj={best_test['adjusted_avg']:.2f}% | Test Avg={best_test['overall']:.2f}% | "
        f"Test WGA={best_test['wga']:.2f}% ({best_test['worst_group']}) | g0..3={[round(x,1) for x in pg]}",
        flush=True,
    )


if __name__ == "__main__":
    main()
