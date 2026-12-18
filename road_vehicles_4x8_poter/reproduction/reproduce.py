"""Verify, restore and score the frozen RoadVehicles test set (Python standard library)."""
import argparse
import csv
import hashlib
import json
import statistics
import tempfile
import zipfile
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

HERE = Path(__file__).resolve().parent
MANIFEST_SHA = "be23352fe06b01f3b9f8417a8f970e6dedf80e6b56906db03f8b0675bc24c25f"


def manifest():
    # Normalize checkout line endings before checking the portable UTF-8 reference.
    path = HERE / "test_manifest.csv"
    content = path.read_text(encoding="utf-8")
    if hashlib.sha256(content.encode()).hexdigest() != MANIFEST_SHA:
        raise ValueError("The test manifest differs from the paper reference")
    with path.open(encoding="utf-8", newline="") as src:
        rows = list(csv.DictReader(src))
    counts = Counter(int(r["group_id"]) for r in rows)
    if counts != {g:90 for g in range(32)} or len({r["img_id"] for r in rows}) != 2880:
        raise ValueError("Expected 2,880 distinct image IDs and 90 per group")
    return rows


@contextmanager
def fresh_output(output):
    if output.exists():
        raise ValueError(f"Choose a new output directory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        staging = Path(tmp) / "dataset"
        staging.mkdir()
        yield staging
        if output.exists():
            raise ValueError(f"Output appeared during processing: {output}")
        staging.rename(output)


def check_bytes(data, row):
    if hashlib.sha256(data).hexdigest() != row["output_sha256"]:
        raise ValueError(f"JPEG SHA-256 mismatch: {row['img_filename']} (img_id {row['img_id']})")


def verify(root, rows):
    actual = {p.relative_to(root).as_posix() for p in (root / "images/test").rglob("*") if p.is_file()}
    expected = {r["img_filename"] for r in rows}
    if actual != expected:
        raise ValueError(f"Test inventory differs: {len(expected-actual)} missing, {len(actual-expected)} extra")
    for r in rows:
        check_bytes((root / r["img_filename"]).read_bytes(), r)
    print("PASS: 2,880/2,880 JPEG hashes, 32 groups, 90 images per group.")


def restore(archive, output, rows):
    with zipfile.ZipFile(archive) as src, fresh_output(output) as stage:
        names = Counter(src.namelist())
        prefix = "data/final_dataset/" if "data/final_dataset/"+rows[0]["img_filename"] in names else ""
        for r in rows:
            name = prefix + r["img_filename"]
            if names[name] != 1:
                raise ValueError(f"Expected exactly one archive member: {name}")
            data = src.read(name)
            check_bytes(data, r)
            target = stage / r["img_filename"]
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        verify(stage, rows)


def score(path, rows):
    truth = {int(r["img_id"]):(int(r["y"]),int(r["group_id"])) for r in rows}
    seen = set()
    correct = Counter()
    with path.open(encoding="utf-8-sig",newline="") as src:
        for pred in csv.DictReader(src):
            idx = int(pred["img_id"])
            cls = int(pred["y_pred"])
            if idx not in truth or idx in seen or cls not in range(4):
                raise ValueError(f"{path}: invalid or repeated prediction for {idx}")
            seen.add(idx)
            y,g = truth[idx]
            if ("y_true" in pred and int(pred["y_true"]) != y) or ("group_id" in pred and int(pred["group_id"]) != g):
                raise ValueError(f"{path}: labels differ from the manifest for {idx}")
            correct[g] += int(y == cls)
    if seen != truth.keys():
        raise ValueError(f"{path}: missing {len(truth.keys()-seen)} predictions")
    return sum(correct.values()) * 100 / len(rows), min(correct[g] for g in range(32)) * 100 / 90


def paper_row(rows):
    for regime, expected in [("moderate",("91.02","83.33","1.11")),("hard",("86.53","63.70","2.31"))]:
        metrics = [score(HERE / "predictions" / regime / f"seed{s}.csv", rows) for s in (1,2,3)]
        avgs,wgas = zip(*metrics)
        values = tuple(f"{v:.2f}" for v in (statistics.mean(avgs),statistics.mean(wgas),statistics.stdev(wgas)))
        if values != expected:
            raise ValueError(f"{regime}: recomputed {values}, expected printed table {expected}")
        print(f"ERM {regime}: Avg {values[0]}%, WGA {values[1]} +/- {values[2]}% (sample SD); "
              f"seed WGA {', '.join(f'{v:.2f}' for v in wgas)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action",required=True)
    sub.add_parser("paper-row",help="Recompute the two-regime ERM row using six archived predictions")
    p = sub.add_parser("score",help="Score one prediction CSV with img_id,y_pred")
    p.add_argument("predictions",type=Path)
    p = sub.add_parser("verify",help="Verify an existing dataset root containing images/test/")
    p.add_argument("dataset",type=Path)
    p = sub.add_parser("restore",help="Materialize the original JPEGs from the frozen test or full archive")
    p.add_argument("archive",type=Path)
    p.add_argument("output",type=Path)
    args = parser.parse_args()
    rows = manifest()
    if args.action == "verify":
        verify(args.dataset,rows)
    elif args.action == "restore":
        restore(args.archive,args.output,rows)
    elif args.action == "score":
        avg,wga = score(args.predictions,rows)
        print(f"Avg {avg:.2f}%, WGA {wga:.2f}%")
    else:
        paper_row(rows)


if __name__ == "__main__":
    try:
        main()
    except (OSError, KeyError, ValueError, zipfile.BadZipFile) as exc:
        raise SystemExit(str(exc))
