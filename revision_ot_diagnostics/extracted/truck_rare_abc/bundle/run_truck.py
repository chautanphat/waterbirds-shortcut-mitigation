"""Run the locked RoadVehicles assignment experiment with the P1 training worker."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile, ZIP_DEFLATED

import numpy as np
import pandas as pd
import torch
from kaggle_inputs import input_files

SRC = Path(__file__).resolve().parent
WORK = Path("/kaggle/temp/truck_abc")
OUTPUT = Path("/kaggle/working")
INPUT = Path("/kaggle/input")
RUN_FILES = ("config.json", "test_eval.json", "test_predictions.csv", "val.csv", "sampling_probabilities.csv")


def digest(path):
    h = sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def locate_images(source, inputs, view, contract):
    view.mkdir(exist_ok=True, parents=True)
    shutil.copyfile(source / "metadata.csv", view / "metadata.csv")
    hashes = pd.read_csv(source / "image_hashes.csv").set_index("img_filename").output_sha256.to_dict()
    probe = next(iter(hashes))
    link = view / "images"
    def valid(root):
        return all((root / name).is_file() and digest(root / name) == expected for name, expected in hashes.items())
    def use_folder(root):
        if link.is_symlink():
            link.unlink()
        link.symlink_to((root / "images").resolve(), target_is_directory=True)
        print(f"Truck-rare input OK: {len(hashes)} images at {root}", flush=True)
    cache = view.parent / "verified_roadvehicles"
    if cache.exists() and valid(cache):
        use_folder(cache)
        return []
    archives = []
    for kind, path in input_files(inputs, Path(probe).name, {"road_vehicles_4x8_poter", "roadvehicles_4x8_poter_final"}):
        if kind == "archive":
            archives.append(path)
            continue
        root = path.parents[len(Path(probe).parts)-1]
        if root / probe == path and valid(root):
            use_folder(root)
            return []
    for path in archives:
        try:
            with ZipFile(path) as archive:
                names = set(archive.namelist())
                for member in sorted(names):
                    if member != probe and not member.endswith("/"+probe):
                        continue
                    prefix = member[:-len(probe)]
                    if not all(prefix+name in names for name in hashes):
                        continue
                    if prefix in ("", "data/final_dataset/") and digest(path) == contract["archive"]:
                        if link.is_symlink():
                            link.unlink()
                        print(f"Truck-rare input OK: verified original archive at {path}", flush=True)
                        return ["--zip-path", str(path)]
                    with TemporaryDirectory(dir=view.parent) as tmp:
                        stage = Path(tmp) / "dataset"
                        for name, expected in hashes.items():
                            data = archive.read(prefix+name)
                            if sha256(data).hexdigest() != expected:
                                break
                            dest = stage / name
                            dest.parent.mkdir(exist_ok=True, parents=True)
                            dest.write_bytes(data)
                        else:
                            # Keep a verified extraction across notebook cells.
                            if cache.exists():
                                cache = Path(tmp).with_suffix(".verified")
                            stage.rename(cache)
                            use_folder(cache)
                            print(f"Source ZIP: {path}", flush=True)
                            return []
        except BadZipFile:
            continue
    raise FileNotFoundError(f"RoadVehicles needs {len(hashes)} matching images. "
                            f"Expected e.g. {probe}. ZIPs inspected: {archives[:12]}.")


def run_metrics(directory, meta, arm, seed, p):
    cfg = json.loads((directory / "config.json").read_text())
    receipt = json.loads((directory / "test_eval.json").read_text())
    assert cfg["seed"] == receipt["seed"] == seed and receipt["epochs_completed"] == 300
    assert cfg["epochs"] == 300 and cfg["amp_fp16"] and cfg["augment_data"]
    assert (cfg["method"], cfg["batch_size"], cfg["lr"], cfg["weight_decay"], cfg["clip_cap"],
            cfg["reg_scale"], cfg["fast_dro_rho"], cfg["global_auto_ess_tau"]) == (
                "poter", 128, 1e-5, 1., 20., .03, .5, .2517073171)
    assert cfg["ot_summary"]["mode"] == ("global_auto_ess" if arm == "A" else "assignment_" + arm)
    assert cfg["metadata_sha256"] == receipt["metadata_sha256"] == digest(SRC / "metadata.csv")
    history = pd.read_csv(directory / "val.csv")
    np.testing.assert_array_equal(history.epoch, np.arange(300))
    best = history.sort_values(["val_wga", "val_avg", "epoch"], ascending=[False, False, True]).iloc[0]
    assert int(best.epoch) == receipt["best_epoch"]
    tr = meta[meta.split == 0]
    sampling = pd.read_csv(directory / RUN_FILES[-1], float_precision="round_trip")
    np.testing.assert_array_equal(sampling.img_id, tr.img_id)
    np.testing.assert_array_equal(sampling.group_id, tr.y*8 + tr.place)
    np.testing.assert_allclose(sampling.p, p, atol=1e-15, rtol=1e-12)
    test = meta[meta.split == 2].set_index("img_id", verify_integrity=True)
    pred = pd.read_csv(directory / "test_predictions.csv").set_index("img_id", verify_integrity=True)
    assert set(test.index) == set(pred.index) and len(test) == 2880
    pred = pred.loc[test.index]
    np.testing.assert_array_equal(pred.group_id, test.y*8 + test.place)
    np.testing.assert_array_equal(pred.y_true, test.y)
    correct = pred.y_pred == pred.y_true
    np.testing.assert_array_equal(correct.astype(int), pred.correct)
    assert (pred.groupby("group_id").size() == 90).all() and pred.group_id.nunique() == 32
    acc = correct.groupby(pred.group_id).mean()*100
    np.testing.assert_allclose([acc.min(), correct.mean()*100],
                               [receipt["test_wga_percent"], receipt["test_avg_percent"]], atol=.00006)
    return dict(arm=arm, seed=seed, best_epoch=int(best.epoch), test_wga=acc.min(),
                worst4=acc.nsmallest(4).mean(), test_avg=correct.mean()*100,
                worst_groups=",".join(map(str, acc.index[acc == acc.min()])))


def main():
    import torchvision
    slots = min(2, torch.cuda.device_count())
    if not slots:
        raise RuntimeError("Select GPU T4 ×2 in Kaggle settings.")
    WORK.mkdir(exist_ok=True, parents=True)
    contract = json.loads((SRC / "contract.json").read_text())
    key = digest(SRC / "bundle_hashes.json")
    # Accept completed fits from the release with the original input locator.
    # Check every other archived member before allowing the earlier protocol key.
    legacy = json.loads((SRC / "bundle_hashes.json").read_text())
    legacy.pop("kaggle_inputs.py", None)
    legacy["run_truck.py"] = "5d21e32c07f25c0dc1fcf6eb134a8e79d9ada406380a4ed44140f9b3d49dee3f"
    prior_key = "86db6effd5f705234462f7c137d77148e02a101cf5947a9ee91db9d1f2d34238"
    legacy_json = json.dumps(legacy, indent=2)
    allowed = {key}
    if any(sha256(legacy_json.replace("\n", nl).encode()).hexdigest() == prior_key for nl in ("\n", "\r\n")):
        allowed.add(prior_key)
    result = OUTPUT / "TruckRare_ABC"
    result.mkdir(exist_ok=True)
    marker = result / "protocol.sha256"
    if marker.exists() and marker.read_text().strip() not in allowed:
        raise ValueError("Existing output belongs to a different protocol")
    marker.write_text(key)
    prior = [m.parent for m in INPUT.rglob("protocol.sha256") if m.parent.name == result.name
             and m.read_text().strip() in allowed]
    view = WORK / "dataset"
    zip_args = locate_images(SRC, INPUT, view, contract)
    meta = pd.read_csv(view / "metadata.csv")
    env_record = dict(devices=[torch.cuda.get_device_name(i) for i in range(slots)],
                      torch=str(torch.__version__), torchvision=str(torchvision.__version__),
                      cuda=torch.version.cuda, python=sys.version, bundle_sha256=key)
    torchvision.models.ResNet50_Weights.IMAGENET1K_V1.get_state_dict(progress=True)

    def fit(gpu, arm, seed):
        name = f"{arm}_s{seed}"
        cache = SRC / f"{name}.npz"
        with np.load(cache) as vec:
            p = vec["p"]
        target = result / name
        for root in [result, *prior]:
            old = root / name
            if old.is_dir():
                metrics = run_metrics(old, meta, arm, seed, p)
                if root != result:
                    with TemporaryDirectory(dir=result) as tmp:
                        stage = Path(tmp) / name
                        shutil.copytree(old, stage)
                        stage.rename(target)
                print("Reusing", name, flush=True)
                return metrics
        with TemporaryDirectory(dir=WORK) as tmp:
            run = Path(tmp) / name
            cmd = [sys.executable, "-u", str(SRC / "scripts/fast_matrix_c_hard_worker.py"),
                   "--method", "poter", "--rv-dir", str(view), "--run-dir", str(run),
                   "--cache", str(cache), "--seed", str(seed), "--epochs", "300",
                   "--global-auto-ess-tau", "0.2517073171", "--fast-dro-rho", "0.5",
                   "--eval-every", "1", "--save-sampling-probabilities", *zip_args]
            subprocess.run(cmd, check=True, env={**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)})
            metrics = run_metrics(run, meta, arm, seed, p)
            with TemporaryDirectory(dir=result) as temp_result:
                stage = Path(temp_result) / name
                stage.mkdir()
                for filename in RUN_FILES:
                    shutil.copyfile(run / filename, stage / filename)
                (stage / "environment.json").write_text(json.dumps(env_record, indent=2))
                stage.rename(target)
            return metrics

    # Balance allocation to physical devices across paired seeds.
    jobs = [("C", 1), ("B", 1), ("B", 2), ("C", 2), ("C", 3), ("B", 3)]
    def lane(gpu):
        return [fit(gpu, arm, seed) for arm, seed in jobs[gpu::slots]]
    with ThreadPoolExecutor(max_workers=slots) as pool:
        rows = [row for batch in pool.map(lane, range(slots)) for row in batch]
    metrics = pd.concat([pd.read_csv(SRC / "historical_A.csv"), pd.DataFrame(rows)], ignore_index=True)
    metrics.to_csv(result / "test_results.csv", index=False)
    indexed = metrics.set_index(["arm", "seed"])[["test_wga", "worst4", "test_avg"]]
    pairs = pd.concat([(indexed.loc[a] - indexed.loc[b]).assign(contrast=a+"-"+b)
                       for a, b in [("A","C"), ("A","B"), ("B","C")]]).reset_index()
    pairs.to_csv(result / "paired_results.csv", index=False)
    pairs.groupby("contrast")[["test_wga","worst4","test_avg"]].agg(["mean","std"]).to_csv(
        result / "paired_summary.csv")
    dest = OUTPUT / "TruckRare_ABC_results.zip"
    with ZipFile(dest.with_suffix(".tmp"), "w", ZIP_DEFLATED) as z:
        for base, prefix in [(SRC, "bundle/"), (result, "")]:
            for path in sorted(base.rglob("*")):
                if path.is_file() and "__pycache__" not in path.parts:
                    z.write(path, prefix + path.relative_to(base).as_posix())
    dest.with_suffix(".tmp").replace(dest)
    print(pairs, dest, sep="\n")


if __name__ == "__main__":
    if sys.argv[1:] == ["--check-input"]:
        locate_images(SRC, INPUT, WORK / "dataset", json.loads((SRC / "contract.json").read_text()))
    else:
        main()
