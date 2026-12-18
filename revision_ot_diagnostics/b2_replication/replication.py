"""Run one locked B2 replication experiment with one worker per Kaggle T4."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from urllib.parse import urlparse
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd
from scipy.stats import t
import torch
import torchvision

import nico_b2_experiment as e1
from run import cache_for, worker_args


SOURCE = Path(__file__).resolve().parent.parent
STAGES = {"P0": ("B2_P0_ABC_FastDRO", 0.5, ("A", "B", "C")), "P1": ("B2_P1_CE", 0.0, ("A", "B"))}
CONTRASTS = {"P0": (("A", "C"), ("A", "B"), ("B", "C")), "P1": (("A", "B"),)}
SEEDS = tuple(range(41001, 41006))
EPOCHS = 100
FIT_FILES = ("validation_complete.json", "best_validation.pt", "sampling_probabilities.csv", "val.csv")


def fit_args(directory, seed, manifest, cache, key, rho):
    args = worker_args(directory, seed, manifest, cache, key)
    args[args.index("--fast-dro-rho") + 1] = str(rho)
    return args


def gpu_batches(arms):
    jobs = []
    for index, seed in enumerate(SEEDS):
        rotation = index % len(arms)
        jobs.extend((arm, seed) for arm in arms[rotation:] + arms[:rotation])
    return jobs[::2], jobs[1::2]


def read_fit(directory, arm, seed, rho, vectors):
    receipt = json.loads((directory / "validation_complete.json").read_text(encoding="utf-8"))
    config = receipt.pop("config")
    if (
        receipt["epochs_completed"] != EPOCHS
        or config["seed"] != seed
        or config["ot_summary"]["mode"] != f"locked_assignment_{arm}"
        or config["fast_dro_rho"] != (rho or None)
        or not config["amp_fp16"]
    ):
        raise ValueError(f"Incompatible completed fit in {directory}")
    history = pd.read_csv(directory / "val.csv")
    np.testing.assert_array_equal(history.epoch, np.arange(EPOCHS))
    winner = history.sort_values(["val_wga", "val_avg", "epoch"], ascending=[False, False, True]).iloc[0]
    if winner.epoch != receipt["best_epoch"]:
        raise ValueError(f"Validation checkpoint mismatch in {directory}")
    saved = pd.read_csv(directory / "sampling_probabilities.csv", float_precision="round_trip")
    np.testing.assert_array_equal(saved.img_id, vectors["img_ids"])
    np.testing.assert_array_equal(saved.group_id, vectors["group_id"])
    np.testing.assert_allclose(saved.p, vectors["p"], rtol=1e-10, atol=1e-15)
    return dict(arm=arm, **receipt)


def paired_tables(metrics, stage):
    fields = ["test_wga", "worst4", "test_avg"]
    fits = metrics.set_index(["arm", "seed"], verify_integrity=True)
    pair_tables, summaries = [], []
    for left, right in CONTRASTS[stage]:
        pairs = fits.loc[left].loc[list(SEEDS), fields] - fits.loc[right].loc[list(SEEDS), fields]
        summary = pairs.agg(["mean", "std", "median"]).T
        half_width = t.ppf(0.975, len(SEEDS) - 1) * summary["std"] / np.sqrt(len(SEEDS))
        summary["ci95_lo"] = summary["mean"] - half_width
        summary["ci95_hi"] = summary["mean"] + half_width
        pairs = pairs.reset_index()
        summary = summary.rename_axis("metric").reset_index()
        if len(CONTRASTS[stage]) > 1:
            contrast = f"{left}-{right}"
            pairs.insert(0, "contrast", contrast)
            summary.insert(0, "contrast", contrast)
        pair_tables.append(pairs)
        summaries.append(summary)
    return pd.concat(pair_tables, ignore_index=True), pd.concat(summaries, ignore_index=True)


def package_results(destination, output, root):
    with ZipFile(destination.with_suffix(".tmp"), "w", ZIP_DEFLATED) as archive:
        for path in sorted(output.glob("*")):
            if path.is_file():
                archive.write(path, path.name)
        for path in sorted((root / "runs").glob("*/*")):
            if path.is_file() and path.suffix in {".csv", ".json"}:
                archive.write(path, path.relative_to(root).as_posix())
        archive.write(root / "identity.txt", "identity.txt")
        for relative in json.loads((SOURCE / "bundle_hashes.json").read_text(encoding="utf-8")):
            archive.write(SOURCE / relative, f"bundle/{relative}")
        archive.write(SOURCE / "bundle_hashes.json", "bundle/bundle_hashes.json")
    destination.with_suffix(".tmp").replace(destination)


def main(stage, images, *, config=None, prepare=None, report=None):
    from epoch_recovery import recovery_folder

    name, rho, arms = STAGES[stage] if config is None else config
    devices = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    if len(devices) != 2 or any("T4" not in device for device in devices):
        raise RuntimeError(f"Select GPU T4 x2 in Kaggle Settings. Detected: {devices}")

    output = Path("/kaggle/working") / name
    scratch = Path("/kaggle/temp") / name
    output.mkdir(parents=True, exist_ok=True)
    scratch.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(SOURCE / "b2_manifest.csv")
    frame["img_path"] = [str(images / path) for path in frame.img_path]
    missing = next((path for path in frame.img_path if not Path(path).is_file()), None)
    if missing is not None:
        raise FileNotFoundError(missing)
    manifest = scratch / "runtime_manifest.csv"
    frame.to_csv(manifest, index=False, lineterminator="\n")

    root = recovery_folder(scratch, output.parent, Path("/kaggle/input"), name + "_resume")
    bundle_id = e1.worker.sha256_file(SOURCE / "bundle_hashes.json")
    lock = root / "identity.txt"
    weights = torchvision.models.ResNet50_Weights.IMAGENET1K_V1
    weights.get_state_dict(progress=True, check_hash=True)
    pretrained_file = Path(torch.hub.get_dir()) / "checkpoints" / Path(urlparse(weights.url).path).name
    assignment_path, make_cache = SOURCE / "assignments.npz", cache_for
    identity = f"{bundle_id}:{stage}"
    if prepare is not None:
        assignment_path, make_cache = prepare(root, scratch, manifest, output, pretrained_file)
        identity += f":{e1.worker.sha256_file(assignment_path)}"
    key = sha256(identity.encode()).hexdigest()
    if lock.is_file() and lock.read_text().strip() != key:
        raise ValueError(f"Resume data at {root} belongs to a different protocol or weight assignment")
    lock.write_text(key + "\n", encoding="ascii")
    environment = dict(
        stage=stage, fast_dro_rho=rho, bundle_id=bundle_id,
        assignments_sha256=e1.worker.sha256_file(assignment_path),
        pretrained_sha256=e1.worker.sha256_file(pretrained_file), devices=devices,
        torch=str(torch.__version__), torchvision=str(torchvision.__version__),
        cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
        numpy=np.__version__, pandas=pd.__version__, python=sys.version,
    )
    (output / "environment.json").write_text(json.dumps(environment, indent=2), encoding="utf-8")

    def fit(gpu, jobs):
        rows = []
        for arm, seed in jobs:
            directory = root / "runs" / f"{arm}_s{seed}"
            directory.mkdir(parents=True, exist_ok=True)
            vectors = make_cache(arm, seed, manifest)
            if not all((directory / file).is_file() for file in FIT_FILES):
                cache = scratch / f"{arm}_s{seed}.pt"
                torch.save(vectors, cache)
                record = dict(environment, arm=arm, seed=seed, gpu=gpu)
                env_path = directory / "environments.json"
                history = json.loads(env_path.read_text(encoding="utf-8")) if env_path.exists() else []
                env_path.write_text(json.dumps(history + [record], indent=2), encoding="utf-8")
                args = fit_args(directory, seed, manifest, cache, key, rho)
                print(f"{stage}: {arm}_s{seed} on GPU {gpu}", flush=True)
                subprocess.run([sys.executable, "-u", e1.worker.__file__, *args], check=True,
                               env={**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)})
            else:
                print(f"{stage}: using completed {directory.name}", flush=True)
            rows.append(read_fit(directory, arm, seed, rho, vectors))
        return rows

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(fit, gpu, jobs) for gpu, jobs in enumerate(gpu_batches(arms))]
        validation = pd.DataFrame([row for future in futures for row in future.result()])
    validation.sort_values(["seed", "arm"]).to_csv(output / "validation.csv", index=False)
    print(f"{stage}: evaluating {len(validation)} validation-selected checkpoints", flush=True)
    metrics = e1.evaluate_checkpoints(root, manifest, validation, arms, SEEDS)
    if report is None:
        pairs, summary = paired_tables(metrics, stage)
    else:
        metrics, pairs, summary = report(metrics, root, frame, output)
    metrics.to_csv(output / "test_results.csv", index=False)
    pairs.to_csv(output / "paired_results.csv", index=False)
    summary.to_csv(output / "paired_summary.csv", index=False)
    destination = output.parent / f"NICO_{name}_results.zip"
    package_results(destination, output, root)
    print(summary.to_string(index=False), destination, sep="\n", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=STAGES, required=True)
    parser.add_argument("--images", type=Path, required=True)
    args = parser.parse_args()
    main(args.stage, args.images)
