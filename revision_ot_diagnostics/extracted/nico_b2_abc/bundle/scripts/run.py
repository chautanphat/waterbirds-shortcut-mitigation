"""Kaggle entry point for training or recovering the six locked B2 assignment fits."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd
import torch
import torchvision
import nico_b2_experiment as e1

SRC = Path(__file__).resolve().parent.parent
WORK = Path("/kaggle/working/B2_ABC")
SEEDS = (1, 2, 3)
LEGACY_BUNDLE = "a092ce1980d62f966368b607388c65da5de92a3edd5e86f5bc5b3c0c42fa77dd"


def cache_for(arm, seed, manifest):
    with np.load(SRC / "b2_ot_scores.npz") as scores, np.load(SRC / "assignments.npz") as a:
        order = a[f"{arm}{seed}"]
        return dict(f_star=scores["f_star"], y_train=scores["y_train"], img_ids=scores["img_ids"],
                    manifest_sha256=e1.worker.sha256_file(manifest), order=order, arm=arm,
                    group_id=a["group_id"], original_p=a["p"], p=a["p"][order])


def worker_args(run, seed, manifest, cache, key):
    return ["--method", "poter", "--manifest", str(manifest), "--cache", str(cache),
            "--seed", str(seed), "--epochs", "100", "--batch-size", "128", "--lr", "1e-5",
            "--weight-decay", "1", "--clip-cap", "20", "--reg-scale", "0.03",
            "--fast-dro-rho", "0.50", "--global-auto-ess-tau", str(0.43 * e1.CEILING),
            "--validation-only", "--eval-every", "1", "--run-dir", str(run), "--resume-key", key]


def paired_tables(metrics):
    outputs = []
    for left, right in [("A", "C"), ("A", "B"), ("B", "C")]:
        fields = ["test_wga", "worst4", "test_avg"]
        data = metrics.set_index(["arm", "seed"])[fields]
        delta = data.loc[left].loc[list(SEEDS)] - data.loc[right].loc[list(SEEDS)]
        delta["contrast"] = left + "-" + right
        outputs.append(delta.reset_index())
    return pd.concat(outputs, ignore_index=True)


def recovery_key(bundle, lock):
    key = e1.worker.sha256_file(bundle)
    if not lock.exists():
        return key
    saved = lock.read_text().strip()
    if saved == key:
        return key
    # The failed release differs only in the driver and the missing evaluator.
    legacy = json.loads(bundle.read_text())
    legacy["scripts/nico_b2_experiment.py"] = "e95fb7db7e868e08af7be25317b15ce99ba666ccf1ffeb99fa4582f202140bba"
    legacy["scripts/run.py"] = "6354af22a5ec4b759f192d4adfc52406f056414a480ba320f6d8a34153ff67b1"
    original = json.dumps(legacy, indent=2).replace("\n", "\r\n").encode()
    if saved == LEGACY_BUNDLE and sha256(original).hexdigest() == saved:
        return saved
    raise ValueError("Recovery files came from a different B2 assignment bundle")


def main(evaluate_only=False):
    from epoch_recovery import recovery_folder

    evaluator = e1.evaluate_checkpoints
    slots = min(2, torch.cuda.device_count())
    if not slots:
        raise RuntimeError("Enable a Kaggle GPU accelerator to run training.")
    WORK.mkdir(parents=True, exist_ok=True)
    scratch = Path("/kaggle/temp/b2_abc")
    scratch.mkdir(parents=True, exist_ok=True)
    root = recovery_folder(scratch, WORK.parent, Path("/kaggle/input"), WORK.name + "_resume")
    lock = root / "identity.txt"
    key = recovery_key(SRC / "bundle_hashes.json", lock)
    lock.write_text(key)
    jobs = [(arm, seed) for seed in SEEDS for arm in (("C", "B") if seed % 2 else ("B", "C"))]
    pending = []
    for arm, seed in jobs:
        run = root / "runs" / f"{arm}_s{seed}"
        if not all((run / name).is_file() for name in ("validation_complete.json", "best_validation.pt",
                                                       "sampling_probabilities.csv")):
            pending.append(run.name)
    if evaluate_only and pending:
        raise FileNotFoundError(f"Missing saved fits: {', '.join(pending)}. Attach the failed run's full "
                                "B2_ABC_resume directory with its checkpoint files. Evaluation-only mode "
                                "does not start training.")
    frame = pd.read_csv(SRC / "b2_manifest.csv")
    images = e1.worker.ensure_nicopp_track1_extracted(scratch / "images")
    frame["img_path"] = [str(images / p) for p in frame.img_path]
    missing = next((p for p in frame.img_path if not Path(p).is_file()), None)
    if missing:
        raise FileNotFoundError(missing)
    manifest = scratch / "runtime_manifest.csv"
    frame.to_csv(manifest, index=False, lineterminator="\n")
    if pending:
        torchvision.models.ResNet50_Weights.IMAGENET1K_V1.get_state_dict(progress=True)
    environment = dict(torch=str(torch.__version__), torchvision=str(torchvision.__version__),
                       cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                       numpy=np.__version__, pandas=pd.__version__, python=sys.version,
                       devices=[torch.cuda.get_device_name(i) for i in range(slots)],
                       bundle_id=key)
    (WORK / "environment.json").write_text(json.dumps(environment, indent=2))

    def fit(gpu, batch):
        for arm, seed in batch:
            run = root / "runs" / f"{arm}_s{seed}"
            cache = scratch / f"{arm}{seed}.pt"
            values = cache_for(arm, seed, manifest)
            torch.save(values, cache)
            receipt = run / "validation_complete.json"
            if run.name in pending:
                if evaluate_only:
                    raise FileNotFoundError(run)
                args = worker_args(run, seed, manifest, cache, key)
                subprocess.run([sys.executable, "-u", e1.worker.__file__, *args], check=True,
                               env={**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)})
            else:
                print(f"Using completed {run.name}", flush=True)
            row = json.loads(receipt.read_text())
            cfg = row["config"]
            if (row["epochs_completed"] != 100 or cfg["seed"] != seed or
                    cfg["ot_summary"]["mode"] != "locked_assignment_" + arm or
                    not (run / "best_validation.pt").is_file()):
                raise ValueError(f"Incompatible completed fit in {run}")
            saved = pd.read_csv(run / "sampling_probabilities.csv", float_precision="round_trip")
            np.testing.assert_array_equal(saved.img_id, values["img_ids"])
            np.testing.assert_allclose(saved.p, values["p"], rtol=1e-10, atol=1e-15)

    with ThreadPoolExecutor(max_workers=slots) as pool:
        futures = [pool.submit(fit, gpu, jobs[gpu::slots]) for gpu in range(slots)]
        for future in futures:
            future.result()
    rows = []
    for arm, seed in jobs:
        receipt = root / "runs" / f"{arm}_s{seed}" / "validation_complete.json"
        row = json.loads(receipt.read_text())
        row.pop("config")
        rows.append(dict(arm=arm, **row))
    validation = pd.DataFrame(rows)
    validation.to_csv(WORK / "validation.csv", index=False)
    print("Evaluating the six validation-selected checkpoints on the B2 test set.", flush=True)
    new = evaluator(root, manifest, validation, ["B", "C"], SEEDS)
    metrics = pd.concat([pd.read_csv(SRC / "historical_A.csv"), new], ignore_index=True)
    metrics.to_csv(WORK / "test_results.csv", index=False)
    pairs = paired_tables(metrics)
    pairs.to_csv(WORK / "paired_results.csv", index=False)
    summaries = pairs.groupby("contrast")[["test_wga", "worst4", "test_avg"]].agg(["mean", "std"])
    summaries.to_csv(WORK / "paired_summary.csv")
    dest = WORK.parent / "NICO_B2_ABC_results.zip"
    with ZipFile(dest.with_suffix(".tmp"), "w", ZIP_DEFLATED) as z:
        for base, files in [(WORK, WORK.iterdir()), (root, (root / "runs").glob("*/*")),
                            (SRC, SRC.rglob("*"))]:
            for path in files:
                if path.is_file() and path.suffix in {".py", ".csv", ".json", ".md", ".npz"}:
                    z.write(path, ("bundle/" if base == SRC else "") + path.relative_to(base).as_posix())
    dest.with_suffix(".tmp").replace(dest)
    print(summaries, dest, sep="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluate-only", action="store_true")
    main(parser.parse_args().evaluate_only)
