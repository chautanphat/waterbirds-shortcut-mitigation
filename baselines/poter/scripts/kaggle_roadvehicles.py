"""Run POTER, ERM, or GroupDRO (Oracle) on RoadVehicles (4x8 = 32 groups) with resumable epoch checkpoints."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
import torchvision

from data.data import prepare_data
from data.roadvehicles_dataset import (
    BACKGROUND_CLASSES,
    FOREGROUND_CLASSES,
    resolve_roadvehicles_dir,
)
from loss import LossComputer
from ot_reweight import compute_ot_potentials, compute_sample_weights
from run_expt import parse_args as upstream_args
from train import run_epoch
from training_checkpoint import load_checkpoint, restore_training, save_checkpoint
from utils import CSVBatchLogger, Logger, log_args, set_seed


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def trim_csv(path, completed_epoch):
    """Discard rows written after the last committed checkpoint, before appending."""
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames
        rows = [row for row in reader if int(row["epoch"]) <= completed_epoch]
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def compute_strict_32group_wga(loss_computer, split_name):
    counts = loss_computer.processed_data_counts.detach().cpu().numpy()
    accs = loss_computer.avg_group_acc.detach().cpu().numpy()
    empty = [int(g) for g, c in enumerate(counts) if c <= 0]
    if empty:
        raise RuntimeError(
            f"{split_name} split is missing groups {empty}; cannot compute 32-group WGA."
        )
    worst_g = int(np.argmin(accs))
    return float(accs[worst_g]), worst_g


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=["poter", "erm", "groupdro"], default="poter")
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--cache", type=Path, default=None,
                        help="Feature cache (.pt) from extract_features.py (required for --method poter).")
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--f-power", type=float, default=0.1)
    parser.add_argument("--clip-cap", type=float, default=20.0)
    parser.add_argument("--reg-scale", type=float, default=0.03)
    parser.add_argument("--robust-step-size", type=float, default=0.01,
                        help="GroupDRO exponentiated-gradient step size eta_q (default: 0.01).")
    parser.add_argument("--generalization-adjustment", type=float, default=0.0,
                        help="GroupDRO generalization adjustment C in C/sqrt(n_g) (default: 0.0).")
    parser.add_argument("--normalize-loss", action="store_true", default=False)
    parser.add_argument("--btl", action="store_true", default=False)
    parser.add_argument("--no-reweight-groups", action="store_true", default=False,
                        help="Disable uniform group sampling in GroupDRO (enabled by default for groupdro).")
    parser.add_argument("--no-augment", action="store_true", default=False)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--max-hours", type=float, default=9.5)
    options = parser.parse_args()

    if min(options.epochs, options.batch_size) < 1 or options.max_hours <= 0:
        parser.error("Epochs, batch size and max hours must be positive")
    if options.method == "poter" and options.cache is None:
        parser.error("--cache is required when --method poter")
    if options.method == "groupdro" and options.robust_step_size <= 0:
        parser.error("--robust-step-size must be positive when --method groupdro")
    if options.method == "groupdro" and options.generalization_adjustment < 0:
        parser.error("--generalization-adjustment must be non-negative when --method groupdro")
    if not torch.cuda.is_available():
        parser.error("CUDA GPU is required. Enable GPU accelerator in Kaggle Settings.")
    torch.cuda.set_device(options.gpu)

    # Reuse upstream argument parsing, transforms, and defaults
    original_argv = sys.argv
    cli = [
        str(ROOT / "run_expt.py"),
        "--dataset", "RoadVehicles",
        "--data_dir", str(options.data_dir),
        "--f_power", str(options.f_power),
        "--clip_cap", str(options.clip_cap),
        "--reg_scale", str(options.reg_scale),
        "--n_epochs", str(options.epochs),
        "--lr", str(options.lr),
        "--weight_decay", str(options.weight_decay),
        "--batch_size", str(options.batch_size),
        "--seed", str(options.seed),
        "--gpu", str(options.gpu),
    ]
    if options.method == "poter":
        cli.extend(["--ot_cache", str(options.cache)])
    if not options.no_augment:
        cli.append("--augment_data")
    sys.argv = cli
    try:
        args = upstream_args()
    finally:
        sys.argv = original_argv

    args.log_dir = str(options.run_dir)
    args.log_every = 50
    if options.method == "groupdro":
        args.robust = True
        args.reweight_groups = not options.no_reweight_groups
        args.robust_step_size = float(options.robust_step_size)
        args.generalization_adjustment = str(float(options.generalization_adjustment))
        args.use_normalized_loss = bool(options.normalize_loss)
        args.btl = bool(options.btl)

    rv_dir = Path(resolve_roadvehicles_dir(options.data_dir / "roadvehicles"))
    metadata = rv_dir / "metadata.csv"

    config = {
        "dataset": "RoadVehicles",
        "method": options.method,
        "seed": options.seed,
        "epochs": options.epochs,
        "batch_size": options.batch_size,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "f_power": args.f_power if options.method == "poter" else None,
        "clip_cap": args.clip_cap if options.method == "poter" else None,
        "reg_scale": args.reg_scale if options.method == "poter" else None,
        "augment_data": not options.no_augment,
        "torch": str(torch.__version__),
        "torchvision": str(torchvision.__version__),
        "numpy": np.__version__,
        "metadata_sha256": digest(metadata),
        "cache_sha256": digest(options.cache) if options.method == "poter" else None,
        "source_sha256": {
            str(path.relative_to(ROOT)): digest(path)
            for path in [
                ROOT / "train.py",
                ROOT / "loss.py",
                ROOT / "ot_reweight.py",
                ROOT / "utils.py",
                ROOT / "run_expt.py",
                ROOT / "scripts/kaggle_roadvehicles.py",
                ROOT / "scripts/training_checkpoint.py",
                *sorted((ROOT / "data").glob("*.py")),
            ]
        },
    }
    if options.method == "groupdro":
        config.update(
            {
                "robust_step_size": args.robust_step_size,
                "generalization_adjustment": float(options.generalization_adjustment),
                "reweight_groups": args.reweight_groups,
                "normalize_loss": args.use_normalized_loss,
                "btl": args.btl,
            }
        )

    options.run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = options.run_dir / "last_training.pt"
    state = load_checkpoint(checkpoint_path, config) if checkpoint_path.exists() else None
    if state is None and (options.run_dir / "log.txt").exists():
        parser.error("This run directory has logs but no checkpoint. Use a new run directory.")

    start_epoch = state["epoch"] + 1 if state else 0
    if state:
        for name in ["train", "val", "test"]:
            trim_csv(options.run_dir / f"{name}.csv", state["epoch"])

    logger = Logger(str(options.run_dir / "log.txt"), mode="a" if state else "w")
    if state is None:
        log_args(args, logger)
    logger.write(f"Method: {options.method.upper()} | Starting at epoch {start_epoch} / {options.epochs}.\n")
    (options.run_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    set_seed(args.seed, strict=False, warn_only=False)
    train_data, val_data, test_data = prepare_data(args, train=True)
    assert train_data.n_classes == 4 and train_data.n_groups == 32

    weights = None
    if options.method == "poter":
        cache = torch.load(options.cache, map_location="cpu", weights_only=False)
        if cache.get("dataset") != "RoadVehicles":
            raise ValueError(f"Expected RoadVehicles feature cache, got {cache.get('dataset')!r}")
        if len(cache["y_train"]) != len(train_data) or not np.array_equal(
            np.asarray(cache["y_train"]), np.asarray(train_data._y_array)
        ):
            raise ValueError("Feature cache does not match the RoadVehicles training dataset")

        potentials = compute_ot_potentials(
            cache["X_train"], cache["y_train"],
            cache["X_val"], cache["y_val"],
            reg_scale=args.reg_scale,
            device=f"cuda:{args.gpu}",
        )
        w_np = compute_sample_weights(
            potentials, cache["y_train"],
            f_power=args.f_power,
            clip_cap=args.clip_cap,
        )
        weights = torch.from_numpy(w_np).float()
        logger.write(
            f"[POTER] Ref shape={np.asarray(cache['X_val']).shape} | "
            f"weights min={weights.min():.4f}, mean={weights.mean():.4f}, max={weights.max():.4f}\n"
        )
        # Optional diagnostic: mean OT weight on bias_aligned vs neutral vs bias_conflicting
        ref_per_group_csv = rv_dir / "ref_per_group.csv"
        if ref_per_group_csv.is_file():
            role_by_g = {}
            with ref_per_group_csv.open(newline="", encoding="utf-8-sig") as fh:
                for row in csv.DictReader(fh):
                    role_by_g[int(row["group_id"])] = row["role"]
            g_train = train_data._group_array.numpy()
            for role in ("bias_conflicting", "neutral", "bias_aligned"):
                mask = np.array([role_by_g.get(int(g)) == role for g in g_train])
                if mask.any():
                    logger.write(
                        f"[POTER]   mean weight ({role}, n={int(mask.sum())}): {w_np[mask].mean():.4f}\n"
                    )
        del cache

    loader_args = {
        "batch_size": args.batch_size,
        "num_workers": options.num_workers,
        "pin_memory": True,
    }
    train_loader = train_data.get_loader(
        train=True, reweight_groups=args.reweight_groups, sample_weights=weights, **loader_args
    )
    val_loader = val_data.get_loader(train=False, reweight_groups=None, **loader_args)
    test_loader = test_data.get_loader(train=False, reweight_groups=None, **loader_args)

    try:
        model = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V1)
    except AttributeError:
        model = torchvision.models.resnet50(pretrained=True)
    model.fc = torch.nn.Linear(model.fc.in_features, train_data.n_classes)
    model = model.cuda()

    criterion = torch.nn.CrossEntropyLoss(reduction="none")
    adj_vec = (
        np.full(train_data.n_groups, float(options.generalization_adjustment), dtype=np.float64)
        if args.robust
        else np.zeros(train_data.n_groups, dtype=np.float64)
    )
    train_loss = LossComputer(
        criterion,
        args.robust,
        train_data,
        alpha=args.alpha,
        gamma=args.gamma,
        adj=adj_vec,
        step_size=args.robust_step_size,
        normalize_loss=args.use_normalized_loss,
        btl=args.btl,
    )
    optimizer = torch.optim.SGD(
        model.parameters(), lr=args.lr, momentum=0.9, weight_decay=args.weight_decay
    )

    best_wga = state["best_wga"] if state else -1.0
    if state:
        restore_training(state, model, optimizer, train_loss)
        del state

    csv_logs = {
        name: CSVBatchLogger(
            str(options.run_dir / f"{name}.csv"),
            train_data.n_groups,
            mode="a" if start_epoch else "w",
        )
        for name in ["train", "val", "test"]
    }

    deadline = time.monotonic() + options.max_hours * 3600
    completed = start_epoch >= options.epochs

    for epoch in range(start_epoch, options.epochs):
        started = time.monotonic()
        logger.write(f"\nEpoch [{epoch}]:\nTraining:\n")
        torch.cuda.reset_peak_memory_stats()
        run_epoch(
            epoch, model, optimizer, train_loader, train_loss, logger,
            csv_logs["train"], args, is_training=True, show_progress=True,
            log_every=args.log_every, sample_importance=None,
        )

        logger.write("\nValidation:\n")
        val_loss = LossComputer(
            criterion, False, val_data, alpha=args.alpha, step_size=args.robust_step_size
        )
        run_epoch(
            epoch, model, optimizer, val_loader, val_loss, logger,
            csv_logs["val"], args, is_training=False,
        )

        test_loss = LossComputer(
            criterion, False, test_data, alpha=args.alpha, step_size=args.robust_step_size
        )
        run_epoch(
            epoch, model, optimizer, test_loader, test_loss, None,
            csv_logs["test"], args, is_training=False,
        )

        val_wga, val_worst_g = compute_strict_32group_wga(val_loss, "val")
        test_wga, test_worst_g = compute_strict_32group_wga(test_loss, "test")
        val_avg = float(val_loss.avg_acc.item())
        test_avg = float(test_loss.avg_acc.item())

        if val_wga > best_wga:
            best_wga = val_wga
            temporary = options.run_dir / "best_validation.pt.tmp"
            best_payload = {
                "model": model.state_dict(),
                "epoch": epoch,
                "val_wga": val_wga,
                "val_avg": val_avg,
                "test_wga_at_best_val": test_wga,
                "test_avg_at_best_val": test_avg,
                "config": config,
            }
            if args.robust:
                best_payload["adv_probs"] = train_loss.adv_probs.detach().cpu().tolist()
            torch.save(best_payload, temporary)
            os.replace(temporary, options.run_dir / "best_validation.pt")

        for csv_logger in csv_logs.values():
            csv_logger.flush()

        elapsed = time.monotonic() - started
        vw_y, vw_b = divmod(val_worst_g, len(BACKGROUND_CLASSES))
        tw_y, tw_b = divmod(test_worst_g, len(BACKGROUND_CLASSES))
        if args.robust:
            adv_np = train_loss.adv_probs.detach().cpu().numpy()
            top_g = int(np.argmax(adv_np))
            tg_y, tg_b = divmod(top_g, len(BACKGROUND_CLASSES))
            logger.write(
                f"[GroupDRO] adv_probs min={adv_np.min():.4f}, max={adv_np.max():.4f} "
                f"(g{top_g}: {FOREGROUND_CLASSES[tg_y]}/{BACKGROUND_CLASSES[tg_b]})\n"
            )
        logger.write(
            f"Summary epoch {epoch}: val_avg={val_avg*100:.2f}%, val_wga={val_wga*100:.2f}% "
            f"(g{val_worst_g}: {FOREGROUND_CLASSES[vw_y]}/{BACKGROUND_CLASSES[vw_b]}) | "
            f"test_avg={test_avg*100:.2f}%, test_wga={test_wga*100:.2f}% "
            f"(g{test_worst_g}: {FOREGROUND_CLASSES[tw_y]}/{BACKGROUND_CLASSES[tw_b]}) | "
            f"best_val_wga={best_wga*100:.2f}%\n"
        )
        logger.write(
            f"Epoch seconds: {elapsed:.1f}; peak allocated VRAM MiB: "
            f"{torch.cuda.max_memory_allocated() / 1024**2:.1f}\n"
        )
        logger.flush()

        save_checkpoint(checkpoint_path, model, optimizer, epoch, config, best_wga, train_loss)
        completed = epoch + 1 >= options.epochs
        if not completed and time.monotonic() + elapsed * 1.5 >= deadline:
            logger.write("Session budget reached. Epoch checkpoint saved; rerun to continue.\n")
            break

    for csv_logger in csv_logs.values():
        csv_logger.close()
    logger.write("\nTraining complete.\n" if completed else "\nTraining paused.\n")
    logger.flush()
    logger.close()


if __name__ == "__main__":
    main()
