"""Select epochs by 32-group validation WGA, then summarize RoadVehicles held-out tests."""

import argparse
import csv
import json
import math
import statistics
from pathlib import Path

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
NUM_GROUPS = 32
GROUP_COLUMNS = [f"avg_acc_group:{g}" for g in range(NUM_GROUPS)]
COUNT_COLUMNS = [f"processed_data_count_group:{g}" for g in range(NUM_GROUPS)]


def group_label(gid):
    y, b = divmod(int(gid), len(BACKGROUND_CLASSES))
    return f"g{gid} ({FOREGROUND_CLASSES[y]}/{BACKGROUND_CLASSES[b]})"


def read_epochs(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        required = {"epoch", "avg_acc", *GROUP_COLUMNS, *COUNT_COLUMNS}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"Missing 32-group evaluation columns in {path}")
        epochs = {}
        for row in reader:
            epoch = int(row["epoch"])
            if epoch in epochs:
                raise ValueError(f"Duplicate epoch {epoch} in {path}")
            group_acc = [float(row[c]) for c in GROUP_COLUMNS]
            group_counts = [int(float(row[c])) for c in COUNT_COLUMNS]
            overall_acc = float(row["avg_acc"])
            if not all(math.isfinite(v) and 0.0 <= v <= 1.0 for v in [overall_acc, *group_acc]):
                raise ValueError(f"Invalid accuracy at epoch {epoch} in {path}")
            if not all(c > 0 for c in group_counts):
                raise ValueError(f"Empty evaluation group at epoch {epoch} in {path}")
            epochs[epoch] = {
                "overall_acc": overall_acc,
                "group_acc": group_acc,
                "group_counts": group_counts,
            }
    return epochs


def summarize_run(run_dir, expected_epochs=None):
    run_dir = Path(run_dir)
    validation = read_epochs(run_dir / "val.csv")
    tests = read_epochs(run_dir / "test.csv")
    if expected_epochs is not None:
        required = set(range(expected_epochs))
        if set(validation) != required or set(tests) != required:
            raise ValueError(f"Expected {expected_epochs} epochs in {run_dir}")
    else:
        if set(validation) != set(tests) or not validation:
            raise ValueError(f"Mismatched or empty val/test CSV epochs in {run_dir}")

    # Strictly select best epoch by 32-group validation WGA (ties -> earliest epoch).
    best_epoch = max(
        sorted(validation),
        key=lambda ep: min(validation[ep]["group_acc"]),
    )
    val_ep = validation[best_epoch]
    test_ep = tests[best_epoch]

    val_worst_g = min(range(NUM_GROUPS), key=lambda g: val_ep["group_acc"][g])
    test_worst_g = min(range(NUM_GROUPS), key=lambda g: test_ep["group_acc"][g])

    cfg_path = run_dir / "config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.is_file() else {}

    result = {
        "run_name": run_dir.name,
        "method": cfg.get("method", "unknown"),
        "seed": cfg.get("seed", -1),
        "epochs_completed": len(validation),
        "best_epoch_zero_based": best_epoch,
        "val_avg_percent": 100.0 * val_ep["overall_acc"],
        "val_wga_percent": 100.0 * val_ep["group_acc"][val_worst_g],
        "val_worst_group": group_label(val_worst_g),
        "test_avg_percent": 100.0 * test_ep["overall_acc"],
        "test_wga_percent": 100.0 * test_ep["group_acc"][test_worst_g],
        "test_worst_group": group_label(test_worst_g),
        "run_directory": str(run_dir),
    }
    for g in range(NUM_GROUPS):
        result[f"test_g{g}_acc_percent"] = 100.0 * test_ep["group_acc"][g]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log_root", type=Path, help="Root results directory (e.g. /kaggle/working/poter-results)")
    parser.add_argument("--method", choices=["all", "poter", "erm", "groupdro"], default="all")
    parser.add_argument("--epochs", type=int, default=None, help="Optional required epoch count")
    parser.add_argument("--allow-incomplete", action="store_true", default=False)
    args = parser.parse_args()

    bucket = args.log_root / "RoadVehicles"
    search_root = bucket if bucket.is_dir() else args.log_root

    rows = []
    for val_csv in sorted(search_root.rglob("val.csv")):
        run_dir = val_csv.parent
        log_path = run_dir / "log.txt"
        log_text = log_path.read_text(encoding="utf-8", errors="replace") if log_path.is_file() else ""
        if not args.allow_incomplete and "Training complete." not in log_text:
            print(f"Skipping unfinished run: {run_dir}")
            continue
        row = summarize_run(run_dir, expected_epochs=args.epochs)
        if args.method != "all" and row["method"] != args.method:
            continue
        rows.append(row)

    if not rows:
        parser.error(f"No matching runs found under {search_root}")

    for row in rows:
        print(
            f"[{row['method'].upper()}] {row['run_name']} (seed={row['seed']}, ep={row['best_epoch_zero_based']}/{row['epochs_completed']}): "
            f"val_avg={row['val_avg_percent']:.2f}%, val_WGA={row['val_wga_percent']:.2f}% ({row['val_worst_group']}) | "
            f"test_avg={row['test_avg_percent']:.2f}%, test_WGA={row['test_wga_percent']:.2f}% ({row['test_worst_group']})"
        )

    methods = sorted({r["method"] for r in rows})
    for m in methods:
        m_rows = [r for r in rows if r["method"] == m]
        print(f"\n=== Aggregate [{m.upper()}] (n={len(m_rows)}) ===")
        for key, label in [
            ("val_wga_percent", "Val WGA (32 groups)"),
            ("test_avg_percent", "Test Average Acc"),
            ("test_wga_percent", "Test WGA (32 groups)"),
        ]:
            vals = [r[key] for r in m_rows]
            sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
            print(f"  {label}: {statistics.mean(vals):.2f}% +/- {sd:.2f}%")

    out_csv = args.log_root / "summary_roadvehicles.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved summary: {out_csv}")


if __name__ == "__main__":
    main()
