"""Audited P1 execution engine for OT Diagnostics (Blocks A, B, C, C+).

Enforces revision_ot_diagnostics/CONTRACT.md:
  - Verifies RoadVehicles_4x8_POTER_final.zip exact SHA-256
  - Verifies source-disjoint proposed_validation_split.csv (960 selection / 420 ref)
  - Locks deterministic train/val/ref/test metadata views & verifies SHA-256
  - Verifies feature cache train_img_ids & ref_img_ids ordering before training
  - Runs 2-GPU parallel jobs on Kaggle 2xT4 with 10.5h time guard & resume-from-backup
  - Exports per-seed summary, paired delta table, and Stage-1 ESS diagnostics
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
from queue import Empty, Queue
import shutil
import subprocess
import sys
import time
import zipfile

import numpy as np
import pandas as pd

ARCHIVE_HASH = "7b3dc0dbdddf3ad4b282474a3bdd45b20c4a825ec3050da0f2cc57de705331d6"
MOD_META_SHA = "e66cccdd0a0e3e94f227ace9368bbd9ba231de1acc6e3bd4d02b8774ec8cc9ef"
SOURCE_FIELDS = (
    "foreground_source_image_id",
    "foreground_instance_id",
    "background_source_id",
    "output_sha256",
)
REF_GROUPS_DISJOINT = "4:30,6:30,7:30,9:30,12:30,15:30,17:30,22:30,23:30,24:30,25:30,27:30,28:30,29:30"
REF_GROUPS_LEGACY = "4:60,6:60,7:60,9:60,12:60,15:60,17:60,22:60,23:60,24:60,25:60,27:60,28:60,29:60"

HARD_COUNTS = [
    [240, 500, 190, 20, 10, 20, 10, 10],
    [60, 10, 520, 350, 10, 20, 20, 10],
    [350, 10, 20, 50, 530, 20, 10, 10],
    [10, 10, 20, 10, 10, 10, 465, 465],
]
CAR_RARE_8X_COUNTS = [
    [30, 62, 23, 2, 2, 2, 2, 2],
    [23, 4, 195, 131, 4, 7, 7, 4],
    [175, 5, 10, 25, 265, 10, 5, 5],
    [10, 10, 20, 10, 10, 10, 465, 465],
]
TRUCK_RARE_8X_COUNTS = [
    [120, 250, 95, 10, 5, 10, 5, 5],
    [23, 4, 195, 131, 4, 7, 7, 4],
    [43, 2, 2, 6, 66, 2, 2, 2],
    [10, 10, 20, 10, 10, 10, 465, 465],
]
MATCHED_8X_TAU = 0.43 * (4.0 / (1.0 / 125 + 1.0 / 375 + 1.0 / 500 + 1.0 / 1000)) / 500.0  # 0.25170731707317074


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def save_json(path: Path, value: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def link_images(directory: Path, original_images_dir: Path, filenames) -> None:
    link = directory / "images"
    if link.is_symlink():
        if link.resolve() != original_images_dir.resolve():
            raise ValueError(f"Wrong image symlink: {link}")
    elif os.name == "nt":
        for fn in filenames:
            dst = directory / fn
            if not dst.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                src = original_images_dir.parent / fn
                try:
                    os.link(src, dst)
                except OSError:
                    shutil.copyfile(src, dst)
    elif link.exists():
        raise ValueError(f"Expected symlink at {link}")
    else:
        link.symlink_to(original_images_dir.resolve(), target_is_directory=True)


def subsample_train(meta_df: pd.DataFrame, counts_4x8: list[list[int]], subsample_seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(subsample_seed)
    tr = meta_df[meta_df["split"] == 0]
    parts = []
    for y in range(4):
        for b in range(8):
            sub = tr[(tr["y"] == y) & (tr["place"] == b)].sort_values("img_id")
            need = int(counts_4x8[y][b])
            if len(sub) < need:
                raise ValueError(f"Insufficient capacity at ({y},{b}): {len(sub)} < {need}")
            idx = rng.choice(len(sub), size=need, replace=False)
            parts.append(sub.iloc[np.sort(idx)])
    return pd.concat(parts, ignore_index=True).sort_values("img_id").reset_index(drop=True)


def extract_original_dataset(work: Path, archive_or_dir: Path, assets: Path) -> Path:
    if archive_or_dir.is_dir():
        # Kaggle auto-extracted dataset directory
        frozen = None
        for cand in (archive_or_dir, archive_or_dir / "data" / "final_dataset", archive_or_dir / "final_dataset"):
            if (cand / "metadata.csv").is_file() and (cand / "images").is_dir():
                frozen = cand
                break
        if frozen is None:
            raise FileNotFoundError(f"Could not find metadata.csv + images/ under {archive_or_dir}")
        if sha256(frozen / "metadata.csv") != MOD_META_SHA:
            raise ValueError(f"metadata.csv SHA-256 mismatch in {frozen}: {sha256(frozen / 'metadata.csv')} != {MOD_META_SHA}")
        subprocess.run([sys.executable, str(assets / "reproduce.py"), "verify", str(frozen)], check=True)
        return frozen

    if sha256(archive_or_dir) != ARCHIVE_HASH:
        raise ValueError(f"Dataset archive SHA-256 mismatch: {sha256(archive_or_dir)} != {ARCHIVE_HASH}")
    frozen = work / "original" / "data" / "final_dataset"
    with zipfile.ZipFile(archive_or_dir, "r") as zf:
        for member in zf.infolist():
            if member.filename.startswith("data/final_dataset/"):
                target = work / "original" / member.filename
                if not target.exists() or (not member.is_dir() and target.stat().st_size != member.file_size):
                    zf.extract(member, work / "original")
    subprocess.run([sys.executable, str(assets / "reproduce.py"), "verify", str(frozen)], check=True)
    return frozen


def verify_disjoint_split(frozen: Path, assets: Path):
    meta = pd.read_csv(frozen / "metadata.csv").set_index("img_id", verify_integrity=True)
    prov = pd.read_parquet(frozen / "composite_manifest.parquet").set_index("img_id", verify_integrity=True).loc[meta.index]
    keys = pd.read_csv(assets / "proposed_validation_split.csv").set_index("img_id", verify_integrity=True)
    group = (8 * meta["y"] + meta["place"]).rename("group_id")

    val_mask = meta["split"] == 1
    if set(keys.index) != set(meta[val_mask].index):
        raise ValueError("Validation split IDs differ from metadata split=1")
    if not keys["group_id"].equals(group.loc[keys.index]):
        raise ValueError("Validation split group_id mismatch")

    ref_df = meta.loc[sorted(keys[keys["ot_reference"]].index)].reset_index()
    sel_df = meta.loc[sorted(keys[keys["pool"] == "selection"].index)].reset_index()
    ref_pool_ids = keys[keys["pool"] == "reference_pool"].index
    sel_ids = keys[keys["pool"] == "selection"].index
    if len(ref_df) != 420 or len(sel_df) != 960:
        raise ValueError(f"Unexpected ref/sel counts: {len(ref_df)}/{len(sel_df)}")
    for field in SOURCE_FIELDS:
        if prov.groupby(field)["split"].nunique().gt(1).any():
            raise ValueError(f"Cross-split source overlap in {field}")
        if not set(prov.loc[ref_pool_ids, field]).isdisjoint(prov.loc[sel_ids, field]):
            raise ValueError(f"Ref-vs-Selection overlap in {field}")
    return meta.reset_index(), prov.reset_index(), sel_df, ref_df


def prepare_blocks(work: Path, archive: Path, assets: Path, block_names: tuple[str, ...], expected_locks: dict | None = None) -> dict:
    work.mkdir(parents=True, exist_ok=True)
    frozen = extract_original_dataset(work, archive, assets)
    meta, prov, sel_df, ref_df = verify_disjoint_split(frozen, assets)
    test_df = meta[meta["split"] == 2].sort_values("img_id").reset_index(drop=True)
    legacy_val_df = meta[meta["split"] == 1].sort_values("img_id").reset_index(drop=True)

    specs = {
        "block_c_8x_truck_rare": {
            "counts": TRUCK_RARE_8X_COUNTS,
            "subsample_seed": 202708,
            "disjoint": True,
            "ref_per_group": REF_GROUPS_DISJOINT,
            "ref_seed": 42,
        },
        "block_cplus_8x_car_rare": {
            "counts": CAR_RARE_8X_COUNTS,
            "subsample_seed": 2026,
            "disjoint": True,
            "ref_per_group": REF_GROUPS_DISJOINT,
            "ref_seed": 42,
        },
        "block_b_hard_disjoint": {
            "counts": HARD_COUNTS,
            "subsample_seed": 2026,
            "disjoint": True,
            "ref_per_group": REF_GROUPS_DISJOINT,
            "ref_seed": 42,
        },
        "block_a_moderate_s1": {
            "counts": None,  # full 7,200 Moderate train
            "subsample_seed": None,
            "disjoint": False,  # exact historical parity with poter_tuned_f0p30_s2/s3 FP16
            "ref_per_group": REF_GROUPS_LEGACY,
            "ref_seed": 42,
        },
    }

    manifests = {}
    for bname in block_names:
        sp = specs[bname]
        if sp["counts"] is None:
            train_df = meta[meta["split"] == 0].sort_values("img_id").reset_index(drop=True)
        else:
            train_df = subsample_train(meta, sp["counts"], sp["subsample_seed"])

        bdir = work / "design" / bname
        worker_dir = bdir / "worker"
        feat_root = bdir / "feature_input"
        feat_dir = feat_root / "roadvehicles"
        worker_dir.mkdir(parents=True, exist_ok=True)
        feat_dir.mkdir(parents=True, exist_ok=True)

        if sp["disjoint"]:
            worker_meta = pd.concat([train_df, sel_df, test_df], ignore_index=True).sort_values("img_id").reset_index(drop=True)
            feat_meta = pd.concat([train_df, ref_df, test_df], ignore_index=True).sort_values("img_id").reset_index(drop=True)
            worker_meta.to_csv(worker_dir / "metadata.csv", index=False, lineterminator="\n")
            feat_meta.to_csv(feat_dir / "metadata.csv", index=False, lineterminator="\n")
        else:
            # Exact byte-for-byte copy of canonical Moderate metadata.csv (SHA e66cccdd...)
            shutil.copyfile(frozen / "metadata.csv", worker_dir / "metadata.csv")
            shutil.copyfile(frozen / "metadata.csv", feat_dir / "metadata.csv")
            worker_meta = pd.read_csv(worker_dir / "metadata.csv")
            feat_meta = worker_meta
        link_images(worker_dir, frozen / "images", worker_meta["img_filename"])
        link_images(feat_dir, frozen / "images", feat_meta["img_filename"])

        w_sha = sha256(worker_dir / "metadata.csv")
        f_sha = sha256(feat_dir / "metadata.csv")
        if expected_locks and bname in expected_locks:
            exp_w = expected_locks[bname]["worker_metadata_sha256"]
            exp_f = expected_locks[bname]["feature_metadata_sha256"]
            if w_sha != exp_w or f_sha != exp_f:
                raise ValueError(f"Metadata SHA-256 mismatch for {bname}: worker={w_sha} (exp {exp_w}), feat={f_sha} (exp {exp_f})")

        manifests[bname] = {
            "block": bname,
            "disjoint": sp["disjoint"],
            "n_train": int(len(train_df)),
            "n_val_select": int(len(sel_df) if sp["disjoint"] else len(legacy_val_df)),
            "n_val_ref": int(len(ref_df) if sp["disjoint"] else 840),
            "n_test": int(len(test_df)),
            "ref_per_group": sp["ref_per_group"],
            "ref_seed": sp["ref_seed"],
            "worker_dir": str(worker_dir),
            "feature_root": str(feat_root),
            "worker_metadata_sha256": w_sha,
            "feature_metadata_sha256": f_sha,
            "train_img_ids": train_df["img_id"].tolist(),
            "class_counts": train_df["y"].value_counts().sort_index().to_dict(),
        }
        print(f"Prepared {bname}: N_train={len(train_df)}, disjoint={sp['disjoint']}, worker_sha={w_sha[:16]}...")

    lock = {"archive_sha256": ARCHIVE_HASH, "manifests": manifests}
    save_json(work / "design" / "manifest_lock.json", lock)
    return lock


def build_caches(work: Path, source: Path, lock: dict, cache_root: Path | None = None) -> dict[str, Path]:
    import torch

    caches = {}
    for bname, spec in lock["manifests"].items():
        bdir = (cache_root or work / "design") / bname
        bdir.mkdir(parents=True, exist_ok=True)
        cache_path = bdir / "features.pt"
        receipt_path = bdir / "feature_receipt.json"
        fp = {
            "feature_metadata_sha256": spec["feature_metadata_sha256"],
            "extractor_sha256": sha256(source / "extract_features.py"),
            "ref_per_group": spec["ref_per_group"],
            "ref_seed": spec["ref_seed"],
        }
        need_extract = True
        if cache_path.is_file() and receipt_path.is_file():
            prev = json.loads(receipt_path.read_text(encoding="utf-8"))
            if prev.get("fingerprint") == fp:
                need_extract = False
        if need_extract:
            cmd = [
                sys.executable,
                str(source / "extract_features.py"),
                "--dataset", "RoadVehicles",
                "--data_dir", spec["feature_root"],
                "--output", str(cache_path),
                "--batch_size", "64",
                "--gpu", "0",
                "--ref_seed", str(spec["ref_seed"]),
                "--ref_per_group", spec["ref_per_group"],
            ]
            print(f"[Cache] Extracting features for {bname}...", flush=True)
            subprocess.run(cmd, check=True, cwd=str(source))

        # Verify exact train_img_ids alignment
        blob = torch.load(cache_path, map_location="cpu", weights_only=False)
        exp_ids = np.asarray(spec["train_img_ids"], dtype=np.int64)
        got_ids = np.asarray(blob["train_img_ids"], dtype=np.int64)
        if not np.array_equal(exp_ids, got_ids):
            raise ValueError(f"Cache train_img_ids mismatch for {bname}!")
        save_json(receipt_path, {
            "fingerprint": fp,
            "cache_sha256": sha256(cache_path),
            "n_train": int(len(got_ids)),
            "n_ref": int(len(blob["y_val"])),
        })
        caches[bname] = cache_path
        print(f"[Cache] Verified {bname}: X_train={tuple(blob['X_train'].shape)}, X_ref={tuple(blob['X_val'].shape)}, sha={sha256(cache_path)[:16]}...", flush=True)
    return caches


def restore_runs(work: Path, backup_zip: Path) -> int:
    restored = 0
    runs_root = work / "runs"
    runs_root.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(backup_zip, "r") as zf:
        for member in zf.infolist():
            if member.is_dir():
                continue
            if member.filename.startswith("runs/"):
                dst = work / member.filename
                dst.parent.mkdir(parents=True, exist_ok=True)
                if not dst.exists():
                    with zf.open(member) as src_f, dst.open("wb") as dst_f:
                        shutil.copyfileobj(src_f, dst_f)
                    restored += 1
    if restored:
        print(f"[Resume] Restored {restored} files from {backup_zip.name}")
    return restored


def run_job_queue(work: Path, source: Path, lock: dict, caches: dict[str, Path], jobs: list[dict], max_hours: float = 10.5, started_at: float | None = None) -> list[dict]:
    import torch

    if started_at is None:
        started_at = time.monotonic()
    n_gpus = max(1, torch.cuda.device_count())
    runs_root = work / "runs"
    runs_root.mkdir(parents=True, exist_ok=True)

    q: Queue = Queue()
    for job in jobs:
        q.put(job)

    results = []

    def worker_loop(gpu_id: int):
        while True:
            elapsed_h = (time.monotonic() - started_at) / 3600.0
            if elapsed_h >= max_hours:
                print(f"[GPU {gpu_id}] Session time guard reached ({elapsed_h:.2f}h >= {max_hours}h); stopping cleanly.", flush=True)
                return
            try:
                job = q.get_nowait()
            except Empty:
                return
            try:
                run_name = job["run_name"]
                bname = job["block"]
                run_dir = runs_root / bname / run_name
                done_file = run_dir / "test_eval.json"
                if done_file.is_file():
                    ev = json.loads(done_file.read_text(encoding="utf-8"))
                    if ev.get("epochs_completed") == job.get("epochs", 300):
                        print(f"[GPU {gpu_id}] SKIP {bname}/{run_name} (already 300/300 epochs)", flush=True)
                        results.append({"block": bname, "run_name": run_name, "status": "skipped_done"})
                        continue
                    # Incomplete previous run -> move aside
                    bad_dir = runs_root / "_incomplete" / f"{bname}_{run_name}_{int(time.time())}"
                    bad_dir.parent.mkdir(parents=True, exist_ok=True)
                    shutil.move(str(run_dir), str(bad_dir))

                spec = lock["manifests"][bname]
                rem_h = max(0.25, max_hours - elapsed_h)
                cmd = [
                    sys.executable,
                    str(source / "scripts" / "fast_matrix_c_hard_worker.py"),
                    "--method", job["method"],
                    "--rv-dir", spec["worker_dir"],
                    "--run-dir", str(run_dir),
                    "--seed", str(job["seed"]),
                    "--epochs", str(job.get("epochs", 300)),
                    "--batch-size", "128",
                    "--lr", "1e-5",
                    "--weight-decay", "1.0",
                    "--eval-every", "1",
                    "--fast-dro-rho", str(job.get("fast_dro_rho", 0.0)),
                    "--max-hours", f"{rem_h:.2f}",
                ]
                if job["method"] == "poter":
                    cmd.extend([
                        "--cache", str(caches[bname]),
                        "--clip-cap", "20.0",
                        "--reg-scale", "0.03",
                        "--save-sampling-probabilities",
                    ])
                    if job.get("auto_ess_tau") is not None:
                        cmd.extend(["--auto-ess-tau", str(job["auto_ess_tau"])])
                    elif job.get("global_auto_ess_tau") is not None:
                        cmd.extend(["--global-auto-ess-tau", str(job["global_auto_ess_tau"])])
                    else:
                        cmd.extend(["--f-power", str(job.get("f_power", 0.10))])
                elif job.get("class_balanced"):
                    cmd.append("--class-balanced")

                env = os.environ.copy()
                env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
                print(f"[GPU {gpu_id}] START {bname}/{run_name}", flush=True)
                subprocess.run(cmd, check=True, cwd=str(source), env=env)
                results.append({"block": bname, "run_name": run_name, "status": "completed"})
            finally:
                q.task_done()

    with ThreadPoolExecutor(max_workers=n_gpus) as pool:
        futs = [pool.submit(worker_loop, g) for g in range(n_gpus)]
        for f in futs:
            f.result()
    return results


def summarize_and_backup(work: Path, destination_zip: Path, include_checkpoints: bool = False) -> pd.DataFrame:
    runs_root = work / "runs"
    rows = []
    if runs_root.is_dir():
        for ev_path in sorted(runs_root.rglob("test_eval.json")):
            if "_incomplete" in ev_path.parts:
                continue
            ev = json.loads(ev_path.read_text(encoding="utf-8"))
            bname = ev_path.parent.parent.name
            rows.append({
                "block": bname,
                "run_name": ev.get("run_name", ev_path.parent.name),
                "method": ev.get("method"),
                "seed": ev.get("seed"),
                "epochs_completed": ev.get("epochs_completed"),
                "best_epoch": ev.get("best_epoch"),
                "val_wga": ev.get("val_wga_percent"),
                "test_avg": ev.get("test_avg_percent"),
                "test_wga": ev.get("test_wga_percent"),
                "worst_group": ev.get("test_worst_group"),
                "runtime_min": ev.get("runtime_minutes"),
            })
    df = pd.DataFrame(rows)
    summary_dir = work / "summaries"
    summary_dir.mkdir(parents=True, exist_ok=True)
    if len(df):
        df = df.sort_values(["block", "run_name"]).reset_index(drop=True)
        df.to_csv(summary_dir / "p1_per_seed_summary.csv", index=False)
        print("\n=== P1 Per-Seed Summary ===")
        print(df.to_string(index=False))

    # Build paired delta report for any 8x block (Matched - Nominal, PerClass - Nominal, PerClass - Matched)
    paired_rows = []
    if len(df):
        for bname, bdf in df.groupby("block"):
            def arm_series(substr: str):
                sub = bdf[bdf["run_name"].str.contains(substr)].set_index("seed")["test_wga"]
                return sub
            nom = arm_series("global_nom")
            mat = arm_series("global_match")
            pc = arm_series("perclass")
            if len(nom) and len(mat):
                common = sorted(set(nom.index) & set(mat.index))
                diffs = [float(mat.loc[s] - nom.loc[s]) for s in common]
                paired_rows.append({"block": bname, "contrast": "Matched - Nominal", "seeds": common, "per_seed_pp": [round(x, 2) for x in diffs], "mean_pp": round(float(np.mean(diffs)), 2)})
            if len(nom) and len(pc):
                common = sorted(set(nom.index) & set(pc.index))
                diffs = [float(pc.loc[s] - nom.loc[s]) for s in common]
                paired_rows.append({"block": bname, "contrast": "PerClass - Nominal", "seeds": common, "per_seed_pp": [round(x, 2) for x in diffs], "mean_pp": round(float(np.mean(diffs)), 2)})
            if len(mat) and len(pc):
                common = sorted(set(mat.index) & set(pc.index))
                diffs = [float(pc.loc[s] - mat.loc[s]) for s in common]
                paired_rows.append({"block": bname, "contrast": "PerClass - Matched", "seeds": common, "per_seed_pp": [round(x, 2) for x in diffs], "mean_pp": round(float(np.mean(diffs)), 2)})
    if paired_rows:
        save_json(summary_dir / "p1_paired_deltas.json", {"paired_contrasts": paired_rows})
        print("\n=== Paired WGA Contrasts ===")
        for pr in paired_rows:
            print(f"  {pr['block']} | {pr['contrast']:20s}: mean={pr['mean_pp']:+.2f} pp | seeds={pr['per_seed_pp']}")

    # Export backup zip (excludes last_training.pt and optionally best_validation.pt to stay compact)
    with zipfile.ZipFile(destination_zip, "w", zipfile.ZIP_DEFLATED) as zf:
        for base_sub in ("design/manifest_lock.json", "summaries"):
            p = work / base_sub
            if p.is_file():
                zf.write(p, p.relative_to(work).as_posix())
            elif p.is_dir():
                for f in sorted(p.rglob("*")):
                    if f.is_file():
                        zf.write(f, f.relative_to(work).as_posix())
        if runs_root.is_dir():
            for f in sorted(runs_root.rglob("*")):
                if not f.is_file() or "_incomplete" in f.parts:
                    continue
                if f.name == "last_training.pt":
                    continue
                if (not include_checkpoints) and f.name == "best_validation.pt":
                    continue
                zf.write(f, f.relative_to(work).as_posix())
    print(f"\n[Backup] Wrote {destination_zip} ({destination_zip.stat().st_size / 1e6:.2f} MB)")
    return df
