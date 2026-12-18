"""Pure-FP16 ResNet-50 Baselines Worker for External Multi-Class NICO++95 (FACTS, 6x6 = 36 groups):
  1. --mode erm_save : Trains ResNet-50 ERM (100 ep, identical to fast_nicopp_facts_worker.py)
                       and saves ep20 (JTT Stage-1 ID ckpt), best_validation.pt, last_training.pt.
  2. --mode dfr_afr  : Runs zero-leakage DFR^Val (L1 LogReg, Kirichenko et al. ICLR 2023)
                       and exact convex L-BFGS AFR (Qiu et al. ICML 2023, both Val-WGA & 0-grp-lbl GLF)
                       fitting ONLY on Val-Ref (360) and selecting hyperparams ONLY on Val-Select (360),
                       for both ERM-last and ERM-best checkpoints.
  3. --mode jtt      : Runs Just Train Twice Stage-2 (Liu et al., ICML 2021) using ep20 ERM error set
                       with upweight factor --jtt-lambda (e.g. 20 or 50), 100 ep, Val-Select WGA ckpt.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import pathlib
import sys
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
POTER_ROOT = SCRIPT_DIR.parent
for _p in (str(POTER_ROOT), str(SCRIPT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from fast_nicopp_facts_worker import (  # noqa: E402
    AdaptiveRamDataset,
    IMAGENET_MEAN,
    IMAGENET_STD,
    build_tensor_train_transform,
    evaluate_split,
    make_resnet50,
    normalize_u8_batch,
    set_seed,
    sha256_file,
)


def _eval_preds_dict(y: np.ndarray, g: np.ndarray, p: np.ndarray, n_groups: int, role_by_g: dict, class_name_by_y: dict, pair_by_g: dict):
    per_group = []
    for gid in range(n_groups):
        m = (g == gid)
        per_group.append(100.0 * float((p[m] == y[m]).mean()))
    overall = 100.0 * float((p == y).mean())
    wg = int(np.argmin(per_group))
    mean_a = float(np.mean([per_group[i] for i in range(n_groups) if role_by_g[i] == "A"]))
    mean_c = float(np.mean([per_group[i] for i in range(n_groups) if role_by_g[i] == "C"]))
    n_classes = len(class_name_by_y)
    cm = np.zeros((n_classes, n_classes), dtype=int)
    for yt, yp in zip(y, p):
        cm[int(yt), int(yp)] += 1
    per_cls_rec = {class_name_by_y[i]: round(100.0 * cm[i, i] / max(1, cm[i].sum()), 2) for i in range(n_classes)}
    min_cls_rec = float(min(per_cls_rec.values()))
    return {
        "overall": round(overall, 4),
        "wga": round(float(per_group[wg]), 4),
        "worst_group_id": wg,
        "worst_group": pair_by_g[wg],
        "per_group": [round(x, 4) for x in per_group],
        "aligned_mean": round(mean_a, 4),
        "conflicting_mean": round(mean_c, 4),
        "shortcut_gap_A_minus_C_pp": round(mean_a - mean_c, 4),
        "per_class_recall_percent": per_cls_rec,
        "min_class_recall_percent": round(min_cls_rec, 2),
        "confusion_matrix": cm.tolist(),
    }


def _load_manifest_splits(manifest_path: pathlib.Path, augment: bool):
    df = pd.read_csv(manifest_path)
    manifest_sha = sha256_file(manifest_path)
    n_classes = int(df["y"].nunique())
    n_groups = int(df["group_id"].nunique())
    role_by_g = df.groupby("group_id")["role"].first().to_dict()
    class_name_by_y = df.groupby("y")["class_name"].first().to_dict()
    pair_by_g = {
        int(gid): f"g{int(gid)} ({r['class_name']}/{r['context_name']}, [{r['role']}])"
        for gid, r in df.groupby("group_id")[["class_name", "context_name", "role"]].first().iterrows()
    }
    splits = {}
    for sp in ("train", "val_ref", "val_select", "test"):
        splits[sp] = df[df["split_name"] == sp].reset_index(drop=True)
    return df, manifest_sha, n_classes, n_groups, role_by_g, class_name_by_y, pair_by_g, splits


def run_erm_or_jtt(args):
    args.run_dir.mkdir(parents=True, exist_ok=True)
    done_marker = args.run_dir / "test_eval.json"
    if done_marker.is_file():
        print(f"SKIP {args.run_dir.name}: already completed", flush=True)
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = (not args.no_amp) and (device.type == "cuda")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    set_seed(args.seed)

    t0 = time.monotonic()
    _, manifest_sha, n_classes, n_groups, role_by_g, class_name_by_y, pair_by_g, splits = _load_manifest_splits(
        args.manifest, not args.no_augment
    )
    tr_df, val_df, tst_df = splits["train"], splits["val_select"], splits["test"]
    train_tfm = build_tensor_train_transform(not args.no_augment)

    tr_ds = AdaptiveRamDataset(tr_df["img_path"].tolist(), tr_df["y"].to_numpy(), tr_df["group_id"].to_numpy(), tr_df["img_id"].to_numpy(), is_train=True, tfm=train_tfm)
    val_ds = AdaptiveRamDataset(val_df["img_path"].tolist(), val_df["y"].to_numpy(), val_df["group_id"].to_numpy(), val_df["img_id"].to_numpy(), is_train=False, tfm=None)
    tst_ds = AdaptiveRamDataset(tst_df["img_path"].tolist(), tst_df["y"].to_numpy(), tst_df["group_id"].to_numpy(), tst_df["img_id"].to_numpy(), is_train=False, tfm=None)
    mean_gpu = torch.tensor(IMAGENET_MEAN, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    std_gpu = torch.tensor(IMAGENET_STD, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    nw = args.num_workers if os.name != "nt" else 0

    sampler = None
    jtt_diag = None
    if args.mode == "jtt":
        assert args.id_ckpt is not None and args.id_ckpt.is_file(), f"Missing --id-ckpt: {args.id_ckpt}"
        # Evaluate Stage-1 identification model on unaugmented train images (zero group labels used!)
        tr_eval_ds = AdaptiveRamDataset(tr_df["img_path"].tolist(), tr_df["y"].to_numpy(), tr_df["group_id"].to_numpy(), tr_df["img_id"].to_numpy(), is_train=False, tfm=None)
        tr_eval_loader = DataLoader(tr_eval_ds, batch_size=256, shuffle=False, num_workers=nw, pin_memory=(device.type == "cuda"))
        id_model = make_resnet50(device, num_classes=n_classes)
        id_ckpt = torch.load(args.id_ckpt, map_location="cpu", weights_only=False)
        id_model.load_state_dict(id_ckpt["model"])
        id_res = evaluate_split(id_model, tr_eval_loader, n_groups, role_by_g, device, mean_gpu, std_gpu, use_amp=use_amp)
        del id_model, tr_eval_ds, tr_eval_loader
        if device.type == "cuda":
            torch.cuda.empty_cache()

        err_mask = (id_res["pred"] != id_res["y"])
        n_err = int(err_mask.sum())
        roles_tr = tr_df["role"].to_numpy()
        n_c = int((roles_tr == "C").sum())
        err_c = int((err_mask & (roles_tr == "C")).sum())
        err_a = int((err_mask & (roles_tr == "A")).sum())
        sample_w = np.where(err_mask, float(args.jtt_lambda), 1.0).astype(np.float64)
        ess = float((sample_w.sum() ** 2) / (sample_w ** 2).sum())
        jtt_diag = {
            "id_ckpt": str(args.id_ckpt),
            "id_epoch": int(id_ckpt.get("epoch", -1)),
            "jtt_lambda": float(args.jtt_lambda),
            "n_train": int(len(err_mask)),
            "n_error_set": n_err,
            "error_set_pct": round(100.0 * n_err / len(err_mask), 2),
            "error_set_conflicting_recall_pct": round(100.0 * err_c / max(1, n_c), 2),
            "error_set_conflicting_precision_pct": round(100.0 * err_c / max(1, n_err), 2),
            "error_set_aligned_count": err_a,
            "error_set_conflicting_count": err_c,
            "ess_pct": round(100.0 * ess / len(sample_w), 2),
        }
        print(f"[JTT Stage-1 Error Set] {jtt_diag}", flush=True)
        sampler = WeightedRandomSampler(torch.DoubleTensor(sample_w), len(sample_w), replacement=True)

    tr_loader = DataLoader(tr_ds, batch_size=args.batch_size, shuffle=(sampler is None), sampler=sampler, num_workers=nw, pin_memory=(device.type == "cuda"), persistent_workers=(nw > 0))
    val_loader = DataLoader(val_ds, batch_size=256, shuffle=False, num_workers=nw, pin_memory=(device.type == "cuda"), persistent_workers=(nw > 0))
    tst_loader = DataLoader(tst_ds, batch_size=256, shuffle=False, num_workers=nw, pin_memory=(device.type == "cuda"))

    model = make_resnet50(device, num_classes=n_classes)
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    criterion = nn.CrossEntropyLoss(reduction="mean")

    cfg = {
        "dataset": "NICOpp95_FACTS",
        "mode": args.mode,
        "seed": args.seed,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "jtt_lambda": args.jtt_lambda if args.mode == "jtt" else None,
        "jtt_id_epoch": args.jtt_id_epoch if args.mode == "erm_save" else None,
        "jtt_diag": jtt_diag,
        "amp_fp16": use_amp,
        "augment_data": not args.no_augment,
        "manifest_sha256": manifest_sha,
    }
    (args.run_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    best_val_wga, best_val_avg, best_epoch = -1.0, -1.0, -1
    val_rows, ep_times = [], []

    for epoch in range(args.epochs):
        ep_t0 = time.monotonic()
        model.train()
        loss_sum, nb = 0.0, 0
        for x, y, _ in tr_loader:
            x = normalize_u8_batch(x.to(device, non_blocking=True), mean_gpu, std_gpu)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(x)
            loss = criterion(logits.float(), y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            loss_sum += float(loss.item())
            nb += 1

        if args.mode == "erm_save" and (epoch + 1) == args.jtt_id_epoch:
            torch.save({"model": model.state_dict(), "epoch": epoch, "config": cfg}, args.run_dir / f"erm_ep{args.jtt_id_epoch}.pt")

        vres = evaluate_split(model, val_loader, n_groups, role_by_g, device, mean_gpu, std_gpu, use_amp=use_amp)
        val_rows.append({"epoch": epoch, "train_loss": round(loss_sum / max(1, nb), 5), "val_avg": round(vres["overall"], 4), "val_wga": round(vres["wga"], 4), "val_worst_group": pair_by_g[vres["worst_group_id"]]})
        if (vres["wga"] > best_val_wga + 1e-6) or (abs(vres["wga"] - best_val_wga) <= 1e-6 and vres["overall"] > best_val_avg):
            best_val_wga, best_val_avg, best_epoch = vres["wga"], vres["overall"], epoch
            torch.save({"model": model.state_dict(), "epoch": epoch, "val_wga": best_val_wga, "val_avg": best_val_avg, "config": cfg}, args.run_dir / "best_validation.pt")
        ep_times.append(time.monotonic() - ep_t0)
        if epoch % 20 == 0 or epoch == args.epochs - 1:
            print(f"[{args.run_dir.name}] ep {epoch:3d}/{args.epochs-1} | loss={loss_sum/max(1,nb):.4f} | val_avg={vres['overall']:.2f}% | val_wga={vres['wga']:.2f}% | best={best_val_wga:.2f}%@ep{best_epoch}", flush=True)
        if (time.monotonic() - t0) / 3600.0 >= args.max_hours:
            break

    with (args.run_dir / "val.csv").open("w", newline="", encoding="utf-8") as fh:
        w_csv = csv.DictWriter(fh, fieldnames=["epoch", "train_loss", "val_avg", "val_wga", "val_worst_group"])
        w_csv.writeheader()
        w_csv.writerows(val_rows)

    torch.save({"model": model.state_dict(), "epoch": epoch, "config": cfg}, args.run_dir / "last_training.pt")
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

    ev = _eval_preds_dict(best_test["y"], best_test["g"], best_test["pred"], n_groups, role_by_g, class_name_by_y, pair_by_g)
    result = {
        "run_name": args.run_dir.name,
        "dataset": "NICOpp95_FACTS",
        "method": args.mode,
        "seed": args.seed,
        "jtt_lambda": args.jtt_lambda if args.mode == "jtt" else None,
        "epochs_completed": epoch + 1,
        "best_epoch": best_epoch,
        "val_avg_percent": round(best_val["overall"], 4),
        "val_wga_percent": round(best_val["wga"], 4),
        "val_worst_group": pair_by_g[best_val["worst_group_id"]],
        "test_avg_percent": ev["overall"],
        "test_wga_percent": ev["wga"],
        "test_worst_group": ev["worst_group"],
        "last_epoch_test_avg_percent": round(last_test["overall"], 4),
        "last_epoch_test_wga_percent": round(last_test["wga"], 4),
        "aligned_mean_percent": ev["aligned_mean"],
        "conflicting_mean_percent": ev["conflicting_mean"],
        "shortcut_gap_A_minus_C_pp": ev["shortcut_gap_A_minus_C_pp"],
        "per_class_recall_percent": ev["per_class_recall_percent"],
        "min_class_recall_percent": ev["min_class_recall_percent"],
        "confusion_matrix": ev["confusion_matrix"],
        "per_group_test_acc_percent": ev["per_group"],
        "jtt_diag": jtt_diag,
        "manifest_sha256": manifest_sha,
        "runtime_minutes": round((time.monotonic() - t0) / 60.0, 2),
        "mean_epoch_seconds": round(float(np.mean(ep_times)), 2),
    }
    done_marker.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"DONE {args.run_dir.name} ({result['runtime_minutes']:.1f}m) | Val WGA={result['val_wga_percent']:.2f}% | Test Avg={result['test_avg_percent']:.2f}% | Test WGA={result['test_wga_percent']:.2f}%", flush=True)


@torch.inference_mode()
def _extract_head_and_features(model: nn.Module, df_sub: pd.DataFrame, device: torch.device, mean_gpu: torch.Tensor, std_gpu: torch.Tensor):
    model.eval()
    ds = AdaptiveRamDataset(df_sub["img_path"].tolist(), df_sub["y"].to_numpy(), df_sub["group_id"].to_numpy(), df_sub["img_id"].to_numpy(), is_train=False, tfm=None)
    loader = DataLoader(ds, batch_size=256, shuffle=False, num_workers=0)
    backbone = nn.Sequential(*list(model.children())[:-1]).to(device).eval()
    feats, ys, gs = [], [], []
    with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
        for x, y, g in loader:
            x = normalize_u8_batch(x.to(device), mean_gpu, std_gpu)
            feats.append(backbone(x).flatten(1).float().cpu().numpy())
            ys.append(y.numpy())
            gs.append(g.numpy())
    X = np.concatenate(feats, axis=0).astype(np.float64)
    W = model.fc.weight.detach().cpu().double().numpy()
    b = model.fc.bias.detach().cpu().double().numpy()
    return X, np.concatenate(ys), np.concatenate(gs), W, b


def fit_afr_lbfgs(X_ref: np.ndarray, y_ref: np.ndarray, W1: np.ndarray, b1: np.ndarray, gamma: float, reg: float):
    """Exact convex Stage-2 AFR (Qiu et al., ICML 2023) solved via float64 L-BFGS."""
    X_t = torch.tensor(X_ref, dtype=torch.float64)
    y_t = torch.tensor(y_ref, dtype=torch.long)
    W0 = torch.tensor(W1, dtype=torch.float64)
    b0 = torch.tensor(b1, dtype=torch.float64)

    with torch.no_grad():
        logits1 = X_t @ W0.t() + b0
        probs1 = F.softmax(logits1, dim=1)
        p_true = probs1[torch.arange(len(y_t)), y_t]
        mu = torch.exp(-float(gamma) * p_true)
        mu = mu / (mu.mean() + 1e-12)

    W = W0.clone().requires_grad_(True)
    b = b0.clone().requires_grad_(True)
    opt = torch.optim.LBFGS([W, b], lr=1.0, max_iter=200, line_search_fn="strong_wolfe", tolerance_grad=1e-9, tolerance_change=1e-11)

    def closure():
        opt.zero_grad()
        logits = X_t @ W.t() + b
        ce = F.cross_entropy(logits, y_t, reduction="none")
        loss = (mu * ce).mean() + float(reg) * (torch.sum((W - W0) ** 2) + torch.sum((b - b0) ** 2))
        loss.backward()
        return loss

    opt.step(closure)
    return W.detach().numpy(), b.detach().numpy()


def run_dfr_and_afr(args):
    """Strict zero-leakage DFR^Val & AFR on NICO++95:
       - Fits ONLY on Val-Ref (360 balanced images)
       - Selects hyperparams ONLY on Val-Select (360 strictly disjoint balanced images)
       - Evaluates ONCE on Test (1,800 images)
    """
    t0 = time.monotonic()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, manifest_sha, n_classes, n_groups, role_by_g, class_name_by_y, pair_by_g, splits = _load_manifest_splits(args.manifest, False)
    ref_df, sel_df, tst_df = splits["val_ref"], splits["val_select"], splits["test"]
    mean_gpu = torch.tensor(IMAGENET_MEAN, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    std_gpu = torch.tensor(IMAGENET_STD, device=device, dtype=torch.float32).view(1, 3, 1, 1)

    for ckpt_tag, ckpt_fname in [("erm_last", "last_training.pt"), ("erm_best", "best_validation.pt")]:
        ckpt_path = args.erm_dir / ckpt_fname
        assert ckpt_path.is_file(), f"Missing ERM checkpoint: {ckpt_path}"
        model = make_resnet50(device, num_classes=n_classes)
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])

        X_ref, y_ref, g_ref, W1, b1 = _extract_head_and_features(model, ref_df, device, mean_gpu, std_gpu)
        X_sel, y_sel, g_sel, _, _ = _extract_head_and_features(model, sel_df, device, mean_gpu, std_gpu)
        X_tst, y_tst, g_tst, _, _ = _extract_head_and_features(model, tst_df, device, mean_gpu, std_gpu)
        del model

        # --- 1. DFR^Val (L1 LogisticRegression fit on Val-Ref 360, tuned on Val-Select 360) ---
        scaler_x = StandardScaler().fit(X_ref)
        Xr_s, Xs_s, Xt_s = scaler_x.transform(X_ref), scaler_x.transform(X_sel), scaler_x.transform(X_tst)
        best_c, best_sel_wga, best_sel_avg, best_clf = None, -1.0, -1.0, None
        for C in (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0):
            clf = LogisticRegression(penalty="l1", C=C, solver="liblinear", max_iter=2000, random_state=args.seed)
            clf.fit(Xr_s, y_ref)
            ps = clf.predict(Xs_s)
            ev_s = _eval_preds_dict(y_sel, g_sel, ps, n_groups, role_by_g, class_name_by_y, pair_by_g)
            if (ev_s["wga"] > best_sel_wga + 1e-6) or (abs(ev_s["wga"] - best_sel_wga) <= 1e-6 and ev_s["overall"] > best_sel_avg):
                best_c, best_sel_wga, best_sel_avg, best_clf = C, ev_s["wga"], ev_s["overall"], clf

        pt_dfr = best_clf.predict(Xt_s)
        probs_dfr = best_clf.predict_proba(Xt_s).max(axis=1)
        ev_dfr = _eval_preds_dict(y_tst, g_tst, pt_dfr, n_groups, role_by_g, class_name_by_y, pair_by_g)
        dfr_dir = args.out_root / f"dfr_val_{ckpt_tag}_s{args.seed}"
        dfr_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"img_id": tst_df["img_id"].to_numpy(), "y_true": y_tst, "y_pred": pt_dfr, "group_id": g_tst, "correct": (y_tst == pt_dfr).astype(int), "confidence": np.round(probs_dfr, 6)}).to_csv(dfr_dir / "test_predictions.csv", index=False)
        dfr_res = {
            "run_name": dfr_dir.name, "dataset": "NICOpp95_FACTS", "method": f"dfr_val_{ckpt_tag}", "seed": args.seed,
            "source_ckpt": str(ckpt_path), "selected_C": best_c, "fit_split": "val_ref (360)", "select_split": "val_select (360)",
            "val_avg_percent": best_sel_avg, "val_wga_percent": best_sel_wga,
            "test_avg_percent": ev_dfr["overall"], "test_wga_percent": ev_dfr["wga"], "test_worst_group": ev_dfr["worst_group"],
            "aligned_mean_percent": ev_dfr["aligned_mean"], "conflicting_mean_percent": ev_dfr["conflicting_mean"],
            "shortcut_gap_A_minus_C_pp": ev_dfr["shortcut_gap_A_minus_C_pp"], "per_class_recall_percent": ev_dfr["per_class_recall_percent"],
            "min_class_recall_percent": ev_dfr["min_class_recall_percent"], "per_group_test_acc_percent": ev_dfr["per_group"],
            "manifest_sha256": manifest_sha, "runtime_minutes": round((time.monotonic() - t0) / 60.0, 2),
        }
        (dfr_dir / "test_eval.json").write_text(json.dumps(dfr_res, indent=2), encoding="utf-8")
        print(f"DONE {dfr_dir.name} (C={best_c}) | Val WGA={best_sel_wga:.2f}% | Test Avg={ev_dfr['overall']:.2f}% | Test WGA={ev_dfr['wga']:.2f}%", flush=True)

        # --- 2. AFR (Exact convex L-BFGS fit on Val-Ref 360, tuned on Val-Select 360: both Val-WGA and GLF 0-grp-lbl) ---
        cand_models = []
        for gamma in (0.0, 1.0, 2.0, 4.0, 6.0, 8.0, 10.0):
            for reg in (0.0, 0.01, 0.1, 1.0, 10.0):
                W_a, b_a = fit_afr_lbfgs(X_ref, y_ref, W1, b1, gamma=gamma, reg=reg)
                logits_s = X_sel @ W_a.T + b_a
                ps = logits_s.argmax(axis=1)
                ev_s = _eval_preds_dict(y_sel, g_sel, ps, n_groups, role_by_g, class_name_by_y, pair_by_g)
                cand_models.append((gamma, reg, W_a, b_a, ev_s))

        for sel_mode, key_fn in [
            ("valwga", lambda item: (item[4]["wga"], item[4]["overall"])),
            ("glf", lambda item: (item[4]["min_class_recall_percent"], item[4]["overall"])),
        ]:
            gamma_b, reg_b, W_b, b_b, ev_sb = max(cand_models, key=key_fn)
            logits_t = X_tst @ W_b.T + b_b
            pt_afr = logits_t.argmax(axis=1)
            conf_afr = F.softmax(torch.tensor(logits_t), dim=1).max(dim=1).values.numpy()
            ev_afr = _eval_preds_dict(y_tst, g_tst, pt_afr, n_groups, role_by_g, class_name_by_y, pair_by_g)
            afr_dir = args.out_root / f"afr_{sel_mode}_{ckpt_tag}_s{args.seed}"
            afr_dir.mkdir(parents=True, exist_ok=True)
            pd.DataFrame({"img_id": tst_df["img_id"].to_numpy(), "y_true": y_tst, "y_pred": pt_afr, "group_id": g_tst, "correct": (y_tst == pt_afr).astype(int), "confidence": np.round(conf_afr, 6)}).to_csv(afr_dir / "test_predictions.csv", index=False)
            afr_res = {
                "run_name": afr_dir.name, "dataset": "NICOpp95_FACTS", "method": f"afr_{sel_mode}_{ckpt_tag}", "seed": args.seed,
                "source_ckpt": str(ckpt_path), "selected_gamma": gamma_b, "selected_reg": reg_b, "selection_mode": sel_mode,
                "val_avg_percent": ev_sb["overall"], "val_wga_percent": ev_sb["wga"], "val_min_class_recall_percent": ev_sb["min_class_recall_percent"],
                "test_avg_percent": ev_afr["overall"], "test_wga_percent": ev_afr["wga"], "test_worst_group": ev_afr["worst_group"],
                "aligned_mean_percent": ev_afr["aligned_mean"], "conflicting_mean_percent": ev_afr["conflicting_mean"],
                "shortcut_gap_A_minus_C_pp": ev_afr["shortcut_gap_A_minus_C_pp"], "per_class_recall_percent": ev_afr["per_class_recall_percent"],
                "min_class_recall_percent": ev_afr["min_class_recall_percent"], "per_group_test_acc_percent": ev_afr["per_group"],
                "manifest_sha256": manifest_sha, "runtime_minutes": round((time.monotonic() - t0) / 60.0, 2),
            }
            (afr_dir / "test_eval.json").write_text(json.dumps(afr_res, indent=2), encoding="utf-8")
            print(f"DONE {afr_dir.name} (g={gamma_b}, l={reg_b}) | Val WGA={ev_sb['wga']:.2f}% | Test Avg={ev_afr['overall']:.2f}% | Test WGA={ev_afr['wga']:.2f}%", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["erm_save", "dfr_afr", "jtt"], required=True)
    parser.add_argument("--manifest", type=pathlib.Path, required=True)
    parser.add_argument("--run-dir", type=pathlib.Path, default=None)
    parser.add_argument("--erm-dir", type=pathlib.Path, default=None, help="Required for --mode dfr_afr")
    parser.add_argument("--out-root", type=pathlib.Path, default=None, help="Required for --mode dfr_afr")
    parser.add_argument("--id-ckpt", type=pathlib.Path, default=None, help="Required for --mode jtt (e.g. erm_ep20.pt)")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--jtt-id-epoch", type=int, default=20)
    parser.add_argument("--jtt-lambda", type=float, default=20.0)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=1.0)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--no-amp", action="store_true", default=False)
    parser.add_argument("--no-augment", action="store_true", default=False)
    parser.add_argument("--max-hours", type=float, default=10.8)
    args = parser.parse_args()

    if args.mode in ("erm_save", "jtt"):
        assert args.run_dir is not None, "--run-dir is required"
        run_erm_or_jtt(args)
    else:
        assert args.erm_dir is not None and args.out_root is not None, "--erm-dir and --out-root are required"
        run_dfr_and_afr(args)


if __name__ == "__main__":
    main()
