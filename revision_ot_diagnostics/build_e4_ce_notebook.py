"""Build the standalone 6-run Block C CE-only (rho=0) ablation Kaggle notebook (E4 / R6)."""
import json
from pathlib import Path

import pandas as pd

from build_p1_notebooks import code, make_bundle, md

ROOT = Path(__file__).resolve().parents[1]
BLOCK = "block_c_8x_truck_rare"
EVIDENCE = ROOT / "revision_ot_diagnostics/evidence"
lock = json.loads((EVIDENCE / "p1_manifest_lock.json").read_text(encoding="utf-8"))["blocks"][BLOCK]
registry = pd.read_csv(EVIDENCE / "p1_verified_summary.csv")
dro_baseline = registry.loc[
    (registry.block == BLOCK) & registry.method.isin(["C1_global_nom_dro", "C2_global_match_dro"]),
    ["method", "seed", "recomp_avg_pct", "recomp_wga_pct", "recomp_worst4_pct", "manifest_sha256"],
].copy()
assert len(dro_baseline) == 6 and (dro_baseline.manifest_sha256 == lock["worker_metadata_sha256"]).all()

ARMS = {
    "nominal_ce": 0.43,
    "matched_ce": 0.2517073171,
}

intro = md("""
# E4 (R6) · Block C truck-rare · Cross-Entropy thuần (`fast_dro_rho = 0.0`)

Thí nghiệm đối chứng tách riêng hiệu ứng hiệu chỉnh ESS khỏi `Fast-DRO (ρ = 0.50)` trên đúng **Clean Block C (`truck`-rare 8×, disjoint 960/420 split)**.

- **6 lượt chạy (300 epochs, FP16, `lr=1e-5`, `wd=1.0`, `clip_cap=20`, `reg_scale=0.03`, `fast_dro_rho=0.0`):**
  - `nominal_ce`: `--global-auto-ess-tau 0.43` × seeds `1, 2, 3` (`E/E_max = 73.5%`)
  - `matched_ce`: `--global-auto-ess-tau 0.2517073171` × seeds `1, 2, 3` (`E/E_max = 43.0%`)
- **Input Kaggle (`Add Input`):** Gắn đúng dataset **RoadVehicles** đã dùng cho Block C và Notebook A (`RoadVehicles_4x8_POTER_final.zip` hoặc thư mục giải nén chứa `metadata.csv`, `composite_manifest.parquet`, `images/`).
- **Settings:** `GPU T4 ×2` (chạy song song 2 GPU, ~2.6–2.8 giờ; cũng tự hỗ trợ 1 GPU nếu cần) + **Internet = ON** (tải weights ImageNet ResNet-50).
- **Phục hồi mỗi 10 epoch:** Lưu tự động vào `/kaggle/working/OTDiag_E4_resume/`.
- **Output cần tải về:** **`/kaggle/working/BlockC_TruckRare_E4_CEonly.zip`** (đủ 6 file `test_predictions.csv`, `test_eval.json`, `paired_contrasts.csv`, và bảng tương tác `2×2` `interaction_2x2.csv` ghép sẵn với Block C Fast-DRO).
""")

setup = code("""
import base64
import io
import json
import os
import shutil
import subprocess
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Empty, Queue

import numpy as np
import pandas as pd
import torch

N_GPUS = torch.cuda.device_count()
if N_GPUS < 1:
    raise RuntimeError("Không thấy GPU. Chọn Settings → Accelerator → GPU T4 ×2 rồi Run All.")
GPUS = [torch.cuda.get_device_name(i) for i in range(N_GPUS)]
WORKERS = min(2, N_GPUS)
print(f"GPUs ({N_GPUS}): {GPUS} | parallel workers: {WORKERS}")

INPUT = Path("/kaggle/input")
OUTPUT = Path("/kaggle/working")
WORK = Path("/kaggle/temp/otdiag_blockc_e4_ceonly_v1")
SOURCE = WORK / "source"
SOURCE.mkdir(exist_ok=True, parents=True)
""" + f"\nBLOCK = {BLOCK!r}\nEXPECTED = {lock!r}\nARMS = {ARMS!r}\nPAYLOAD = {make_bundle()!r}\n" + """
with zipfile.ZipFile(io.BytesIO(base64.b64decode(PAYLOAD))) as bundle:
    bundle.extractall(SOURCE)
sys.path[:0] = [str(SOURCE / "scripts"), str(SOURCE)]
import ot_diagnostics_p1_runner as runner
from epoch_recovery import recovery_folder

RECOVERY = recovery_folder(WORK, OUTPUT, INPUT, "OTDiag_E4_resume")
print("Recovery folder:", RECOVERY)

def locate_input():
    for path in INPUT.rglob("metadata.csv"):
        if (path.parent / "images").is_dir() and (path.parent / "composite_manifest.parquet").is_file():
            if runner.sha256(path) == runner.MOD_META_SHA:
                return path.parent
    for path in INPUT.rglob("*.zip"):
        if path.name.casefold() == "roadvehicles_4x8_poter_final.zip" and runner.sha256(path) == runner.ARCHIVE_HASH:
            return path
    raise FileNotFoundError("Add Input → gắn cùng dataset RoadVehicles_4x8_POTER_final đã dùng cho Block C / Notebook A.")

archive = locate_input()
print("Dữ liệu:", archive)
lock = runner.prepare_blocks(WORK, archive, SOURCE / "assets", (BLOCK,), {BLOCK: EXPECTED})
spec = lock["manifests"][BLOCK]
assert [spec[k] for k in ("n_train", "n_val_ref", "n_val_select", "n_test")] == [2000, 420, 960, 2880]

cache = runner.build_caches(WORK, SOURCE, lock, cache_root=RECOVERY / "cache")[BLOCK]
shutil.copyfile(cache.with_name("feature_receipt.json"), WORK / "design" / BLOCK / "feature_receipt.json")
blob = torch.load(cache, map_location="cpu", weights_only=False)
refs = pd.read_csv(SOURCE / "assets/proposed_validation_split.csv")
ref_ids = refs.loc[refs.ot_reference, "img_id"]
assert np.array_equal(np.sort(blob["ref_img_ids"]), np.sort(ref_ids))
del blob

SEEDS = (1, 2, 3)
RUNS = WORK / "runs"
SUMMARY = WORK / "summaries"
SUMMARY.mkdir(parents=True, exist_ok=True)
jobs = [(arm, seed) for seed in SEEDS for arm in ("nominal_ce", "matched_ce")]
worker_path = SOURCE / "scripts/fast_matrix_c_hard_worker.py"

def run_dir(arm, seed):
    return RUNS / f"{arm}_s{seed}"

protocol = dict(
    stage="E4_CE_only",
    arms=ARMS,
    seeds=list(SEEDS),
    epochs=300,
    block=BLOCK,
    clip=20,
    class_mass=[0.25] * 4,
    rho=0.0,
    split=EXPECTED,
    checkpoint=["val_wga_desc", "val_avg_desc", "epoch_asc"],
    cache_sha256=runner.sha256(cache),
    worker_sha256=runner.sha256(worker_path),
    sampler_sha256=runner.sha256(SOURCE / "ot_reweight.py"),
)
protocol_file = RECOVERY / "protocol.json"
protocol_text = json.dumps(protocol, sort_keys=True, indent=2)
if protocol_file.exists() and protocol_file.read_text() != protocol_text:
    raise RuntimeError("Protocol or feature cache changed in this session. Start a fresh Kaggle session.")
protocol_file.write_text(protocol_text)
(SUMMARY / "protocol.json").write_text(protocol_text)
print("Đã khóa split Block C (disjoint 960/420) & protocol E4 CE-only (rho=0). Số lượt:", len(jobs))
""")

train = code("""
def fit_complete(arm, seed):
    directory = run_dir(arm, seed)
    receipt = directory / "validation_complete.json"
    cfg_path = directory / "config.json"
    if not receipt.is_file() or not cfg_path.is_file():
        return False
    row = json.loads(receipt.read_text())
    cfg = json.loads(cfg_path.read_text())
    return (
        row["epochs_completed"] == 300
        and row["seed"] == seed
        and row["metadata_sha256"] == EXPECTED["worker_metadata_sha256"]
        and cfg.get("fast_dro_rho") is None
        and abs(float(cfg.get("global_auto_ess_tau", -1.0)) - ARMS[arm]) < 1e-9
        and all((directory / name).is_file() for name in ("best_validation.pt", "val.csv", "sampling_probabilities.csv"))
    )

def fit_queue(gpu_id):
    while True:
        try:
            arm, seed = pending.get_nowait()
        except Empty:
            return
        if fit_complete(arm, seed):
            print(f"GPU {gpu_id}: {arm} seed={seed} đã đủ 300 epoch.", flush=True)
            continue
        tau = ARMS[arm]
        cmd = [
            sys.executable, "-u", str(worker_path),
            "--method", "poter",
            "--rv-dir", spec["worker_dir"],
            "--run-dir", str(run_dir(arm, seed)),
            "--cache", str(cache),
            "--seed", str(seed),
            "--epochs", "300",
            "--batch-size", "128",
            "--lr", "1e-5",
            "--weight-decay", "1",
            "--reg-scale", "0.03",
            "--clip-cap", "20",
            "--fast-dro-rho", "0.0",
            "--global-auto-ess-tau", str(tau),
            "--eval-every", "1",
            "--save-sampling-probabilities",
            "--validation-only",
            "--resume-key", runner.sha256(protocol_file),
        ]
        print(f"GPU {gpu_id}: bắt đầu {arm} (global_tau={tau}, rho=0.0), seed={seed}", flush=True)
        subprocess.run(cmd, cwd=SOURCE, env={**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu_id)}, check=True)
        if not fit_complete(arm, seed):
            raise RuntimeError(f"Thiếu artifact hoặc lệch cấu hình sau khi train {arm}, seed={seed}")

pending = Queue()
for job in jobs:
    pending.put(job)
with ThreadPoolExecutor(max_workers=WORKERS) as pool:
    workers = [pool.submit(fit_queue, gpu) for gpu in range(WORKERS)]
    for future in workers:
        future.result()
print("Đã hoàn tất training 6/6 lượt E4 CE-only.")
""")

evaluate = code("""
from torch.utils.data import DataLoader
import fast_matrix_c_hard_worker as worker
from torchvision.models import resnet50

val_rows = []
for arm, seed in jobs:
    row = json.loads((run_dir(arm, seed) / "validation_complete.json").read_text())
    row["arm"] = arm
    row["global_auto_ess_tau"] = ARMS[arm]
    row["fast_dro_rho"] = 0.0
    val_rows.append(row)
val_df = pd.DataFrame(val_rows)
assert len(val_df) == 6 and val_df.epochs_completed.eq(300).all()
val_df.to_csv(SUMMARY / "validation_per_seed.csv", index=False)

device = torch.device("cuda:0")
splits, _ = worker.load_ram_splits(Path(spec["worker_dir"]), names=("test",))
images, ys, gs, ids = splits["test"]
assert len(set(ids)) == 2880 and np.array_equal(np.bincount(gs), [90] * 32)
loader = DataLoader(
    worker.RamTensorDataset(images, ys, gs, ids),
    batch_size=256,
    shuffle=False,
    num_workers=2,
    pin_memory=True,
)
mean = torch.tensor(worker.IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
std = torch.tensor(worker.IMAGENET_STD, device=device).view(1, 3, 1, 1)

test_rows = []
for arm, seed in jobs:
    directory = run_dir(arm, seed)
    checkpoint = torch.load(directory / "best_validation.pt", map_location="cpu", weights_only=False)
    receipt = json.loads((directory / "validation_complete.json").read_text())
    cfg = checkpoint["config"]
    assert cfg["seed"] == seed and cfg["fast_dro_rho"] is None
    assert abs(float(cfg["global_auto_ess_tau"]) - ARMS[arm]) < 1e-9
    assert checkpoint["epoch"] == receipt["best_epoch"]

    model = resnet50(weights=None, num_classes=4).to(device)
    model.load_state_dict(checkpoint["model"])
    result = worker.evaluate_split(model, loader, device, mean, std, use_amp=True)

    pd.DataFrame(
        dict(
            img_id=ids,
            y_true=ys,
            y_pred=result["pred"],
            group_id=gs,
            correct=(ys == result["pred"]).astype(int),
        )
    ).to_csv(directory / "test_predictions.csv", index=False)

    rec = dict(
        arm=arm,
        seed=seed,
        global_auto_ess_tau=ARMS[arm],
        fast_dro_rho=0.0,
        best_epoch=int(receipt["best_epoch"]),
        val_wga=float(receipt["val_wga"]),
        val_avg=float(receipt["val_avg"]),
        test_avg=float(result["overall"]),
        test_wga=float(result["wga"]),
        worst_group=result["worst_group"],
        worst4=float(np.mean(sorted(result["per_group"])[:4])),
    )
    (directory / "test_eval.json").write_text(
        json.dumps(dict(**rec, per_group=result["per_group"]), indent=2),
        encoding="utf-8",
    )
    test_rows.append(rec)
    del model, checkpoint

test_df = pd.DataFrame(test_rows)
test_df.to_csv(SUMMARY / "test_results.csv", index=False)

# Paired contrasts: Matched_CE - Nominal_CE + 2x2 interaction vs locked Block C Fast-DRO
nom_ce = test_df[test_df.arm == "nominal_ce"].set_index("seed").loc[list(SEEDS)]
mat_ce = test_df[test_df.arm == "matched_ce"].set_index("seed").loc[list(SEEDS)]
""" + f"\ndro_baselines = pd.DataFrame({dro_baseline.to_dict('records')!r})\n" + """
nom_dro = dro_baselines[dro_baselines.method == "C1_global_nom_dro"].set_index("seed").loc[list(SEEDS)]
mat_dro = dro_baselines[dro_baselines.method == "C2_global_match_dro"].set_index("seed").loc[list(SEEDS)]

paired_rows = []
for s in SEEDS:
    ce_wga_diff = float(mat_ce.loc[s, "test_wga"] - nom_ce.loc[s, "test_wga"])
    ce_avg_diff = float(mat_ce.loc[s, "test_avg"] - nom_ce.loc[s, "test_avg"])
    ce_w4_diff = float(mat_ce.loc[s, "worst4"] - nom_ce.loc[s, "worst4"])
    dro_wga_diff = float(mat_dro.loc[s, "recomp_wga_pct"] - nom_dro.loc[s, "recomp_wga_pct"])
    dro_avg_diff = float(mat_dro.loc[s, "recomp_avg_pct"] - nom_dro.loc[s, "recomp_avg_pct"])
    paired_rows.append(dict(
        seed=s,
        nominal_ce_wga=float(nom_ce.loc[s, "test_wga"]),
        matched_ce_wga=float(mat_ce.loc[s, "test_wga"]),
        ce_matched_minus_nominal_wga_pp=ce_wga_diff,
        ce_matched_minus_nominal_worst4_pp=ce_w4_diff,
        ce_matched_minus_nominal_avg_pp=ce_avg_diff,
        dro_nominal_wga=float(nom_dro.loc[s, "recomp_wga_pct"]),
        dro_matched_wga=float(mat_dro.loc[s, "recomp_wga_pct"]),
        dro_matched_minus_nominal_wga_pp=dro_wga_diff,
        interaction_dro_minus_ce_wga_pp=dro_wga_diff - ce_wga_diff,
        interaction_dro_minus_ce_avg_pp=dro_avg_diff - ce_avg_diff,
    ))
paired_df = pd.DataFrame(paired_rows)
paired_df.to_csv(SUMMARY / "paired_contrasts.csv", index=False)

interaction_2x2 = pd.DataFrame([
    dict(loss="CE-only (rho=0.0)", arm="Nominal (0.43)",
         mean_wga=nom_ce.test_wga.mean(), sd_wga=nom_ce.test_wga.std(ddof=1),
         mean_worst4=nom_ce.worst4.mean(), mean_avg=nom_ce.test_avg.mean()),
    dict(loss="CE-only (rho=0.0)", arm="Matched (0.2517)",
         mean_wga=mat_ce.test_wga.mean(), sd_wga=mat_ce.test_wga.std(ddof=1),
         mean_worst4=mat_ce.worst4.mean(), mean_avg=mat_ce.test_avg.mean()),
    dict(loss="Fast-DRO (rho=0.50)", arm="Nominal (0.43)",
         mean_wga=nom_dro.recomp_wga_pct.mean(), sd_wga=nom_dro.recomp_wga_pct.std(ddof=1),
         mean_worst4=nom_dro.recomp_worst4_pct.mean(), mean_avg=nom_dro.recomp_avg_pct.mean()),
    dict(loss="Fast-DRO (rho=0.50)", arm="Matched (0.2517)",
         mean_wga=mat_dro.recomp_wga_pct.mean(), sd_wga=mat_dro.recomp_wga_pct.std(ddof=1),
         mean_worst4=mat_dro.recomp_worst4_pct.mean(), mean_avg=mat_dro.recomp_avg_pct.mean()),
])
interaction_2x2.to_csv(SUMMARY / "interaction_2x2.csv", index=False)

destination = OUTPUT / "BlockC_TruckRare_E4_CEonly.zip"
export = [WORK / "design/manifest_lock.json", WORK / "design" / BLOCK / "feature_receipt.json", *SUMMARY.glob("*")]
for arm, seed in jobs:
    export.extend(
        run_dir(arm, seed) / name
        for name in (
            "config.json",
            "val.csv",
            "sampling_probabilities.csv",
            "validation_complete.json",
            "test_eval.json",
            "test_predictions.csv",
        )
    )
with zipfile.ZipFile(destination.with_suffix(".tmp"), "w", zipfile.ZIP_DEFLATED) as bundle:
    for path in sorted(export):
        bundle.write(path, path.relative_to(WORK).as_posix())
destination.with_suffix(".tmp").replace(destination)

print("\\n=== E4 CE-ONLY TEST RESULTS ===")
print(test_df[["arm", "seed", "best_epoch", "test_wga", "worst4", "test_avg", "worst_group"]].to_string(index=False))
print("\\n=== 2x2 INTERACTION TABLE ===")
print(interaction_2x2.to_string(index=False))
print("\\n=== PAIRED CONTRASTS ===")
print(paired_df[["seed", "ce_matched_minus_nominal_wga_pp", "dro_matched_minus_nominal_wga_pp", "interaction_dro_minus_ce_wga_pp"]].to_string(index=False))
print("\\nHoàn thành 6/6. Tải file:", destination)
""")

notebook = dict(
    nbformat=4,
    nbformat_minor=4,
    metadata={
        "kernelspec": dict(name="python3", language="python", display_name="Python 3"),
        "language_info": {"name": "python"},
        "accelerator": "GPU",
        "kaggle": dict(
            isInternetEnabled=True,
            isGpuEnabled=True,
            accelerator="nvidiaTeslaT4",
            language="python",
            sourceType="notebook",
        ),
    },
    cells=[intro, setup, train, evaluate],
)
out = ROOT / "notebooks/OTDiag_E4_BlockC_CEonly_6runs_2xT4.ipynb"
out.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
print("Generated:", out)
