"""Run the matched RoadVehicles association experiment using the existing POTER worker."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
from queue import Empty, Queue
import re
import shutil
import subprocess
import sys
import time
import zipfile

import numpy as np
import pandas as pd

ARCHIVE_HASH = "7b3dc0dbdddf3ad4b282474a3bdd45b20c4a825ec3050da0f2cc57de705331d6"
A_SINGLE = [[60,214,70,12,12,60,12,60], [60,12,60,214,12,70,12,60],
            [70,12,60,12,214,60,12,60], [60,12,60,12,12,60,214,70]]
A_DUAL = [[36,142,142,60,36,12,12,60], [12,12,60,142,60,142,36,36],
          [142,36,36,12,142,60,60,12], [60,60,12,36,12,36,142,142]]
ASSIGNMENT_B = [1,2,3,4,0,5,7,6]
SEEDS = (1, 2, 3)
EPOCHS = 300
MODES = ("erm", "poter", "uniform_wr")
RUN_NAME = re.compile(r"([AB])_(single|dual)_(erm|poter|uniform_wr)_s([123])")
SOURCE_FIELDS = ("foreground_source_image_id", "foreground_instance_id", "background_source_id", "output_sha256")


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def save_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def link_images(directory, original, filenames):
    link = directory / "images"
    if link.is_symlink():
        if link.resolve() != original.resolve():
            raise ValueError(f"Wrong image directory: {link}")
    elif os.name == "nt":
        # Windows can reserve directory symlinks for Developer Mode or elevated processes.
        for filename in filenames:
            target = directory / filename
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                source = original.parent / filename
                try:
                    os.link(source, target)
                except OSError:
                    shutil.copyfile(source, target)
    elif link.exists():
        raise ValueError(f"Expected a symlink at {link}")
    else:
        link.symlink_to(original.resolve(), target_is_directory=True)


def prepare(work, archive, assets):
    """Verify the original asset, build data views and save an auditable manifest lock."""
    work.mkdir(parents=True, exist_ok=True)
    if sha256(archive) != ARCHIVE_HASH:
        raise ValueError("Dataset ZIP differs from the archived RoadVehicles benchmark release")
    frozen = work / "original" / "data" / "final_dataset"
    with zipfile.ZipFile(archive) as zipped:
        # Archive identity was checked against the exact byte hash above.
        for member in zipped.infolist():
            if member.filename.startswith("data/final_dataset/"):
                target = work / "original" / member.filename
                if not target.exists() or (not member.is_dir() and target.stat().st_size != member.file_size):
                    zipped.extract(member, work / "original")
    subprocess.run([sys.executable, str(assets / "reproduce.py"), "verify", str(frozen)], check=True)
    meta = pd.read_csv(frozen / "metadata.csv").set_index("img_id", verify_integrity=True)
    provenance = pd.read_parquet(frozen / "composite_manifest.parquet").set_index("img_id", verify_integrity=True)
    if set(meta.index) != set(provenance.index):
        raise ValueError("Metadata and provenance IDs differ")
    provenance = provenance.loc[meta.index]
    if not ((meta.y == provenance.y) & (meta.place == provenance.place)
            & (meta.split == provenance.split_id) & (meta.img_filename == provenance.img_filename)).all():
        raise ValueError("Metadata and provenance disagree on group, split or image paths")
    keys = pd.read_csv(assets / "proposed_validation_split.csv").set_index("img_id", verify_integrity=True)
    val_mask = meta.split == 1
    if set(keys.index) != set(meta[val_mask].index):
        raise ValueError("Validation partition IDs differ")
    group = (8 * meta.y + meta.place).rename("group_id")
    if not keys.group_id.equals(group.loc[keys.index]):
        raise ValueError("Validation partition group IDs differ")
    ref = meta.loc[sorted(keys[keys.ot_reference].index)]
    selection = meta.loc[sorted(keys[keys.pool == "selection"].index)]
    test = meta[meta.split == 2].sort_index()
    ref_groups = group.loc[ref.index].value_counts().sort_index()
    if (len(ref) != 420 or len(selection) != 960 or len(ref_groups) != 14
            or not (ref_groups == 30).all() or len(ref.y.unique()) != 4
            or group.loc[selection.index].value_counts().to_dict() != {g: 30 for g in range(32)}
            or group.loc[test.index].value_counts().to_dict() != {g: 90 for g in range(32)}):
        raise ValueError("Unexpected evaluation/OT reference group allocation")
    if not keys.loc[ref.index].pool.eq("reference_pool").all():
        raise ValueError("OT reference is outside the designated pool")
    for field in SOURCE_FIELDS:
        if provenance.groupby(field).split.nunique().gt(1).any():
            raise ValueError(f"Source overlap across original train/val/test: {field}")
        if not set(provenance.loc[ref.index, field]).isdisjoint(provenance.loc[selection.index, field]):
            raise ValueError(f"Source overlap between OT reference and checkpoint selection: {field}")

    original_train = meta[meta.split == 0]
    jobs = {}
    for pair, seed in (("A", 424201), ("B", 424202)):
        rng = np.random.default_rng(seed)
        order = {
            g: rng.permutation(np.sort(original_train.index[group.loc[original_train.index] == g]))
            for g in range(32)
        }
        for topology, original in (("single", A_SINGLE), ("dual", A_DUAL)):
            counts = np.asarray(original)
            if pair == "B":
                counts = counts[:, ASSIGNMENT_B]
            if (not np.all(counts.sum(0) == 250) or not np.all(counts.sum(1) == 500)
                    or counts.min() != 12 or counts.max(0).sum() != 1136):
                raise ValueError("Unexpected matrix marginals, floor or background-only ceiling")
            for g, count in enumerate(counts.flat):
                if count > len(order[g]):
                    raise ValueError(f"Insufficient pool capacity in {pair}/{topology}/{g}")
            train_ids = np.sort(np.concatenate([order[g][:n] for g,n in enumerate(counts.flat)]))
            train = meta.loc[train_ids]
            key = f"{pair}_{topology}"
            folder = work / "design" / key
            worker = folder / "worker"
            feat_root = folder / "feature_input"
            feature = feat_root / "roadvehicles"
            for view, validation in ((worker, selection), (feature, ref)):
                view.mkdir(parents=True, exist_ok=True)
                view_meta = pd.concat([train, validation, test])
                link_images(view, frozen / "images", view_meta.img_filename)
                view_meta.to_csv(view / "metadata.csv", lineterminator="\n")
            membership = provenance.loc[train_ids, ["group_id", *SOURCE_FIELDS]]
            membership.to_csv(folder / "train_sources.csv", lineterminator="\n")
            jobs[key] = {
                "counts": counts.tolist(), "seed": seed, "train_img_ids": train_ids.tolist(),
                "worker_metadata_sha256": sha256(worker / "metadata.csv"),
                "feature_metadata_sha256": sha256(feature / "metadata.csv"),
                "background_ceiling": counts.max(0).sum().item() / 2000,
                "mi_bits": float(np.sum(counts / 2000 * np.log2(counts / 62.5))),
            }
    for pair in ("A", "B"):
        a_ids = set(jobs[f"{pair}_single"]["train_img_ids"])
        b_ids = set(jobs[f"{pair}_dual"]["train_img_ids"])
        common_counts = group.loc[sorted(a_ids & b_ids)].value_counts()
        for g in range(32):
            a = jobs[f"{pair}_single"]["counts"][g//8][g%8]
            b = jobs[f"{pair}_dual"]["counts"][g//8][g%8]
            if common_counts.get(g, 0) != min(a, b):
                raise ValueError("Single/dual image prefixes disagree")
    overlaps = []
    for left, right in (("A_single","A_dual"), ("B_single","B_dual"),
                        ("A_single","B_single"), ("A_dual","B_dual")):
        a = set(jobs[left]["train_img_ids"])
        b = set(jobs[right]["train_img_ids"])
        shared_by_cell = group.loc[sorted(a & b)].value_counts()
        left_rows = provenance.loc[sorted(a), :]
        right_rows = provenance.loc[sorted(b), :]
        for g in range(32):
            row = {"left":left,"right":right,"group_id":g,"shared_images":int(shared_by_cell.get(g,0))}
            for field in SOURCE_FIELDS[:3]:
                row[field] = len(set(left_rows.loc[left_rows.group_id == g, field])
                                 & set(right_rows.loc[right_rows.group_id == g, field]))
            overlaps.append(row)
    pd.DataFrame(overlaps).to_csv(work / "design" / "overlap_by_group.csv", index=False)
    lock = {"archive_sha256": ARCHIVE_HASH, "selection_ids": selection.index.tolist(),
            "reference_ids": ref.index.tolist(), "test_ids": test.index.tolist(),
            "ref_groups": ",".join(f"{g}:{n}" for g,n in ref_groups.items()), "manifests":jobs}
    save_json(work / "design" / "manifest_lock.json", lock)
    return lock


def build_caches(work, source, lock, pairs):
    import torch

    for name, spec in lock["manifests"].items():
        if name[0] not in pairs:
            continue
        folder = work / "design" / name
        feature_root = folder / "feature_input"
        cache, receipt = folder / "features.pt", folder / "feature_receipt.json"
        fingerprint = {
            "metadata_sha256": spec["feature_metadata_sha256"],
            "extractor_sha256": sha256(source / "extract_features.py"),
        }
        previous = load_json(receipt) if receipt.is_file() else None
        if not (cache.is_file() and previous == {**fingerprint, "cache_sha256": sha256(cache)}):
            partial = cache.with_suffix(".partial")
            subprocess.run([
                sys.executable, "-u", str(source / "extract_features.py"), "--dataset", "RoadVehicles",
                "--data_dir", str(feature_root), "--ref_per_group", lock["ref_groups"],
                "--ref_seed", "42", "--output", str(partial), "--batch_size", "64", "--gpu", "0",
            ], cwd=source, check=True)
            partial.replace(cache)
            save_json(receipt, {**fingerprint, "cache_sha256": sha256(cache)})
        data = torch.load(cache, map_location="cpu", weights_only=False)
        if (data["X_train"].shape != (2000, 2048) or data["X_val"].shape != (420, 2048)
                or not np.array_equal(data["train_img_ids"], spec["train_img_ids"])
                or sorted(data["ref_img_ids"].tolist()) != lock["reference_ids"]):
            raise ValueError(f"Cache IDs or feature shape disagree for {name}")
        print(f"{name}: cache validated against ordered train IDs and fixed reference")


def restore_runs(work, backup):
    """Restore only expected run files from a prior notebook backup."""
    if backup is None:
        return
    names = {"config.json", "test_eval.json", "test_predictions.csv", "val.csv", "worker.log",
             "sampling_probabilities.csv", "best_validation.pt", "protocol.json", "environment.json"}
    with zipfile.ZipFile(backup) as src:
        for member in src.namelist():
            parts = member.split("/")
            if len(parts) == 3 and parts[0] == "runs" and RUN_NAME.fullmatch(parts[1]) and parts[2] in names:
                dst = work.joinpath(*parts)
                if not dst.exists():
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    with src.open(member) as incoming, dst.open("wb") as out:
                        shutil.copyfileobj(incoming, out)


def protocol(work, source, lock, name, arm, seed):
    path = work / "design" / name
    result = {
        "manifest": name, "metadata_sha256": lock["manifests"][name]["worker_metadata_sha256"],
        "epochs": EPOCHS, "arm": arm, "seed": seed, "batch_size": 128, "lr": 1e-5,
        "weight_decay": 1, "momentum": 0.9, "amp_fp16": True, "eval_every": 1,
        "worker_sha256": sha256(source / "scripts" / "fast_matrix_c_hard_worker.py"),
    }
    if arm == "poter":
        result["alpha"] = 0.1
        result["cache_sha256"] = load_json(path / "feature_receipt.json")["cache_sha256"]
        result["feature_metadata_sha256"] = lock["manifests"][name]["feature_metadata_sha256"]
        result["extractor_sha256"] = sha256(source / "extract_features.py")
    return result


def is_complete(run, expected=None, worker_hash=None):
    needed = {"test_eval.json", "protocol.json", "test_predictions.csv", "val.csv", "config.json"}
    if "_erm_" not in run.name:
        needed.add("sampling_probabilities.csv")
    if not all((run / name).is_file() for name in needed):
        return False
    try:
        protocol_record = load_json(run / "protocol.json")
        config = load_json(run / "config.json")
        score = load_json(run / "test_eval.json")
    except json.JSONDecodeError:
        return False
    if expected is not None:
        # A newly built cache can have a different file hash in a later session.
        # Verify the old run against its actual cache hash and match the input recipe.
        matched = {**expected}
        if "cache_sha256" in matched:
            matched["cache_sha256"] = protocol_record.get("cache_sha256")
        if protocol_record != matched:
            return False
    match = RUN_NAME.fullmatch(run.name)
    if not match:
        return False
    name, topology, arm, seed = match.groups()
    arm_method = "poter" if arm == "poter" else "erm"
    return (score["epochs_completed"] == EPOCHS
            and protocol_record["manifest"] == f"{name}_{topology}"
            and protocol_record["arm"] == arm and protocol_record["seed"] == int(seed)
            and config["method"] == arm_method and config["seed"] == protocol_record["seed"]
            and config["amp_fp16"] is True and config["fast_dro_rho"] is None
            and config["epochs"] == EPOCHS and config["batch_size"] == 128
            and config["lr"] == 1e-5 and config["weight_decay"] == 1 and config["augment_data"] is True
            and (arm != "poter" or (config["f_power"] == 0.1 and config["clip_cap"] == 20
                                   and config["reg_scale"] == 0.03 and config["cache_sha256"]))
            and bool(config["class_balanced"]) == (arm == "uniform_wr")
            and config["metadata_sha256"] == protocol_record["metadata_sha256"]
            and config["cache_sha256"] == protocol_record.get("cache_sha256")
            and (worker_hash is None or protocol_record["worker_sha256"] == worker_hash))


def run_jobs(work, source, lock, pairs, arms, gpu_count, hour_budget, started_at):
    import torch

    runner = source / "scripts" / "fast_matrix_c_hard_worker.py"
    pending = Queue()
    for seed in SEEDS:
        for name in lock["manifests"]:
            if name[0] in pairs:
                for arm in arms:
                    run = work / "runs" / f"{name}_{arm}_s{seed}"
                    expected = protocol(work, source, lock, name, arm, seed)
                    if not is_complete(run, expected):
                        pending.put((run, expected))
    if pending.empty():
        print("All requested runs are already complete.")
        return
    if gpu_count < 1 or not torch.cuda.is_available():
        raise RuntimeError("Enable a CUDA accelerator. Kaggle GPU T4 x2 is the planned setup.")

    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    gpu_ids = visible.split(",") if visible else list(map(str, range(gpu_count)))

    def gpu_worker(gpu):
        while (time.monotonic() - started_at) / 3600 < hour_budget - 1.4:
            try:
                run, spec = pending.get_nowait()
            except Empty:
                return
            if run.exists():
                old = work / "incomplete" / f"{run.name}_{time.time_ns()}"
                old.parent.mkdir(parents=True, exist_ok=True)
                run.rename(old)
            run.mkdir(parents=True)
            save_json(run / "protocol.json", spec)
            save_json(run / "environment.json", {
                "python": sys.version.split()[0],
                "torch": str(torch.__version__),
                "cuda": torch.version.cuda,
                "gpu": torch.cuda.get_device_name(gpu),
            })
            manifest = work / "design" / spec["manifest"]
            arm = spec["arm"]
            cmd = [
                sys.executable, "-u", str(runner), "--method", "poter" if arm == "poter" else "erm",
                "--rv-dir", str(manifest / "worker"), "--run-dir", str(run), "--seed", str(spec["seed"]),
                "--epochs", str(EPOCHS), "--batch-size", "128", "--lr", "1e-5", "--weight-decay", "1.0",
                "--eval-every", "1", "--fast-dro-rho", "0", "--save-sampling-probabilities",
                "--max-hours", str(max(1.0, hour_budget - (time.monotonic() - started_at)/3600 - 0.25)),
            ]
            if arm == "poter":
                cmd += ["--cache", str(manifest / "features.pt"), "--f-power", "0.10",
                        "--clip-cap", "20", "--reg-scale", "0.03"]
            elif arm == "uniform_wr":
                # Every class has exactly 500 examples, so inverse class size is constant.
                cmd += ["--class-balanced"]
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu_ids[gpu])
            print(f"GPU {gpu}: {run.name}", flush=True)
            with (run / "worker.log").open("w", encoding="utf-8") as log:
                result = subprocess.run(cmd, cwd=source, env=env, stdout=log, stderr=subprocess.STDOUT)
            print(f"{run.name}: {'complete' if result.returncode == 0 and is_complete(run, spec) else 'incomplete; see worker.log'}",
                  flush=True)

    with ThreadPoolExecutor(max_workers=gpu_count) as pool:
        list(pool.map(gpu_worker, range(gpu_count)))
    if not pending.empty():
        print(f"Time budget reached. {pending.qsize()} requested jobs remain for the next session.")


def collect(work, source, lock, pairs=("A", "B")):
    """Recompute metrics on the locked test IDs and emit all available paired contrasts."""
    output = work / "tables"
    output.mkdir(exist_ok=True)
    frozen_meta = pd.read_csv(work / "original" / "data" / "final_dataset" / "metadata.csv")
    truth = frozen_meta[frozen_meta.split == 2].set_index("img_id").sort_index()
    metrics, groups, coverage, inventory = [], [], [], []
    worker_hash = sha256(source / "scripts" / "fast_matrix_c_hard_worker.py")
    for manifest, design in lock["manifests"].items():
        pair, topology = manifest.split("_")
        if pair not in pairs:
            continue
        for arm in MODES:
            for seed in SEEDS:
                run = work / "runs" / f"{manifest}_{arm}_s{seed}"
                keys = {"pair":pair, "topology":topology, "arm":arm, "seed":seed}
                complete = is_complete(run, worker_hash=worker_hash)
                inventory.append({**keys, "state":"complete" if complete else "incomplete" if run.exists() else "pending"})
                if not complete:
                    continue
                audit = load_json(run / "test_eval.json")
                if audit["metadata_sha256"] != design["worker_metadata_sha256"]:
                    raise ValueError(f"Run has the wrong test or training manifest: {run.name}")
                pred = pd.read_csv(run / "test_predictions.csv").set_index("img_id", verify_integrity=True).sort_index()
                if (not pred.index.equals(truth.index) or not pred.y_true.equals(truth.y)
                        or not pred.group_id.equals(truth.y * 8 + truth.place) or not pred.y_pred.isin(range(4)).all()):
                    raise ValueError(f"Test IDs, labels or prediction domain mismatch: {run.name}")
                hit = pred.y_pred.eq(pred.y_true)
                acc = hit.groupby(pred.group_id).mean() * 100
                avg, wga = float(hit.mean() * 100), float(acc.min())
                if (abs(avg-audit["test_avg_percent"]) > 0.001 or abs(wga-audit["test_wga_percent"]) > 0.001):
                    raise ValueError(f"Prediction CSV disagrees with reported metrics: {run.name}")
                metrics.append({**keys, "avg":avg, "wga":wga, "worst4":acc.nsmallest(4).mean(),
                                "worst_groups":",".join(map(str, acc[acc == wga].index)),
                                "best_epoch":audit["best_epoch"], "runtime_min":audit["runtime_minutes"]})
                member = pd.read_csv(work / "design" / manifest / "train_sources.csv").set_index("img_id")
                if arm != "erm":
                    weights = pd.read_csv(run / "sampling_probabilities.csv").set_index("img_id", verify_integrity=True)
                    if (not weights.index.equals(member.index) or not weights.group_id.equals(member.group_id)
                            or not np.isclose(weights.p.sum(), 1) or not weights.p.between(0, 1, inclusive="neither").all()):
                        raise ValueError(f"Invalid sampler weights: {run.name}")
                    if arm == "uniform_wr" and not np.allclose(weights.p, 1 / 2000):
                        raise ValueError(f"Replacement control is not uniform: {run.name}")
                    member = member.join(weights[["p"]])
                for g, value in acc.items():
                    groups.append({**keys, "group_id":g, "test_accuracy":value, "test_n":90})
                    cell = member[member.group_id == g]
                    entry = {**keys, "group_id":g, "train_n":len(cell), "draw_mass":len(cell)/2000,
                             "expected_unique_images":len(cell)}
                    if arm != "erm":
                        entry.update(draw_mass=cell.p.sum(),
                                     expected_unique_images=-np.expm1(2000*np.log1p(-cell.p)).sum())
                    for field in SOURCE_FIELDS[:3]:
                        if arm == "erm":
                            entry[f"expected_unique_{field}"] = cell[field].nunique()
                        else:
                            mass = cell.groupby(field).p.sum()
                            entry[f"expected_unique_{field}"] = -np.expm1(2000*np.log1p(-mass)).sum()
                    coverage.append(entry)
    index = pd.DataFrame(inventory)
    for frame, filename in [(index, "run_inventory"), (metrics, "metrics_by_seed"),
                            (groups, "accuracy_by_group"), (coverage, "expected_coverage_by_group")]:
        pd.DataFrame(frame).to_csv(output / (filename + ".csv"), index=False)
    if metrics:
        table = pd.DataFrame(metrics)
        wide = table.pivot(index=["pair","seed"], columns=["arm","topology"], values="wga")
        contrasts = pd.DataFrame(index=wide.index)
        for arm in MODES:
            if all((arm,t) in wide for t in ("dual", "single")):
                contrasts[f"delta_{arm}"] = wide[arm,"dual"] - wide[arm,"single"]
        for left, right in (("poter","erm"),("uniform_wr","erm"),("poter","uniform_wr")):
            if {f"delta_{left}", f"delta_{right}"} <= set(contrasts):
                contrasts[f"delta_{left}_minus_{right}"] = contrasts[f"delta_{left}"] - contrasts[f"delta_{right}"]
        contrasts.to_csv(output / "paired_wga_by_seed.csv")
        if not contrasts.empty:
            contrasts.groupby(level="pair").agg(["count", "mean", "std"]).to_csv(output / "paired_wga_summary.csv")
        table.groupby(["pair", "topology", "arm"])[["avg", "wga", "worst4"]].agg(
            ["count", "mean", "std"]
        ).to_csv(output / "arm_summary.csv")
    print(index.groupby(["pair","arm","state"]).size().to_string())
    return index


def backup_results(work, destination, include_checkpoints):
    """Export portable results plus manifests. Keep original images and caches separate."""
    files = [p for name in ("runs", "tables", "incomplete") for p in (work / name).glob("**/*") if p.is_file()]
    design = work / "design"
    for pattern in ("*.json", "*.csv", "*/*.csv", "*/*.json", "*/worker/metadata.csv",
                    "*/feature_input/roadvehicles/metadata.csv"):
        files.extend(design.glob(pattern))
    temp = destination.with_suffix(".partial")
    with zipfile.ZipFile(temp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as out:
        for file in sorted(files):
            if file.suffix == ".partial":
                continue
            if file.suffix == ".pt" and (not include_checkpoints or file.name != "best_validation.pt"):
                continue
            out.write(file, file.relative_to(work).as_posix())
    temp.replace(destination)
    print(f"Download or attach in the next session: {destination}")
