"""Build the standalone nine-fit Block C temperature notebook."""
import json
from pathlib import Path

import pandas as pd

from build_p1_notebooks import code, make_bundle, md

ROOT = Path(__file__).resolve().parents[1]
BLOCK = "block_c_8x_truck_rare"
EVIDENCE = ROOT / "revision_ot_diagnostics/evidence"
lock = json.loads((EVIDENCE / "p1_manifest_lock.json").read_text())["blocks"][BLOCK]
registry = pd.read_csv(EVIDENCE / "p1_verified_summary.csv")
baseline = registry.loc[
    (registry.block == BLOCK) & registry.method.isin(["C1_global_nom_dro", "C2_global_match_dro"]),
    ["method", "seed", "recomp_avg_pct", "recomp_wga_pct", "manifest_sha256"],
]
assert len(baseline) == 6 and (baseline.manifest_sha256 == lock["worker_metadata_sha256"]).all()

intro = md("""
# Block C truck-rare · Chọn temperature trên validation

Checkpoint mỗi 10 epoch được ghi vào **/kaggle/working/OTDiag_A_resume/**. Nếu mở phiên mới, gắn output phiên trước có đầy đủ thư mục này qua **Add Input**, gắn lại dữ liệu rồi **Run All**. Cần lưu output trước khi máy ảo bị thu hồi.

Dùng lại input RoadVehicles của notebook Block C. Nếu mở notebook trống, gắn dataset chứa RoadVehicles_4x8_POTER_final.zip hoặc thư mục đã giải nén. Chọn **Run All**. Notebook yêu cầu **GPU T4 ×2**, bật Internet cho trọng số ImageNet và tự kiểm tra hai GPU trước khi chuẩn bị dữ liệu.

Lưới cố định T = 1, 2, 4 theo đơn vị MAD của điểm OT, mỗi T chạy seed 1, 2, 3 trong 300 epoch. Hai GPU chạy hai lượt độc lập. Split truck-rare gồm 2.000 ảnh train, 420 ảnh tham chiếu OT, 960 ảnh chọn checkpoint và 2.880 ảnh test. Mọi lượt giữ nguyên Fast-DRO ρ=0,50 và tổng xác suất 1/4 cho từng lớp.

Mỗi seed chọn checkpoint theo WGA validation, hòa thì chọn Avg validation cao hơn, tiếp tục hòa giữ epoch sớm hơn. Ba seed dùng chung một T: ưu tiên WGA validation trung bình, sau đó Avg validation trung bình, cuối cùng T nhỏ hơn. Chỉ đánh giá test ba checkpoint của T được chọn. Kết quả và log nằm trong **BlockC_TruckRare_Temperature9.zip** ở Output. Thời gian dự trù khoảng 5 giờ. Bấm lại Run All trong cùng phiên sẽ dùng lại các lượt đã hoàn tất.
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

GPUS = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
if len(GPUS) != 2 or any("T4" not in name.upper() for name in GPUS):
    raise RuntimeError(f"Kaggle đang cấp {GPUS}. Chọn Settings → Accelerator → GPU T4 ×2 rồi Run All.")
print("GPUs:", GPUS)
INPUT = Path("/kaggle/input")
OUTPUT = Path("/kaggle/working")
WORK = Path("/kaggle/temp/otdiag_truckrare_temperature9_v2")
SOURCE = WORK / "source"
SOURCE.mkdir(exist_ok=True, parents=True)
""" + f"\nBLOCK = {BLOCK!r}\nEXPECTED = {lock!r}\nPAYLOAD = {make_bundle()!r}\n" + """
with zipfile.ZipFile(io.BytesIO(base64.b64decode(PAYLOAD))) as bundle:
    bundle.extractall(SOURCE)
sys.path[:0] = [str(SOURCE / "scripts"), str(SOURCE)]
import ot_diagnostics_p1_runner as runner
from epoch_recovery import recovery_folder
RECOVERY = recovery_folder(WORK, OUTPUT, INPUT, "OTDiag_A_resume")
print("Recovery folder:", RECOVERY)

def locate_input():
    for path in INPUT.rglob("metadata.csv"):
        if (path.parent / "images").is_dir() and (path.parent / "composite_manifest.parquet").is_file():
            if runner.sha256(path) == runner.MOD_META_SHA:
                return path.parent
    for path in INPUT.rglob("*.zip"):
        if path.name.casefold() == "roadvehicles_4x8_poter_final.zip" and runner.sha256(path) == runner.ARCHIVE_HASH:
            return path
    raise FileNotFoundError("Add Input → gắn cùng dataset RoadVehicles_4x8_POTER_final đã dùng cho Block C.")

archive = locate_input()
print("Dữ liệu:", archive)
lock = runner.prepare_blocks(WORK, archive, SOURCE / "assets", (BLOCK,), {BLOCK: EXPECTED})
spec = lock["manifests"][BLOCK]
assert [spec[k] for k in ("n_train", "n_val_ref", "n_val_select", "n_test")] == [2000, 420, 960, 2880]
cache = runner.build_caches(WORK, SOURCE, lock, cache_root=RECOVERY / "cache")[BLOCK]
shutil.copyfile(cache.with_name("feature_receipt.json"), WORK/"design"/BLOCK/"feature_receipt.json")
blob = torch.load(cache, map_location="cpu", weights_only=False)
refs = pd.read_csv(SOURCE / "assets/proposed_validation_split.csv")
ref_ids = refs.loc[refs.ot_reference, "img_id"]
assert np.array_equal(np.sort(blob["ref_img_ids"]), np.sort(ref_ids))
del blob
TEMPERATURES = (1, 2, 4)
SEEDS = (1, 2, 3)
RUNS = WORK / "runs"
SUMMARY = WORK / "summaries"
SUMMARY.mkdir(parents=True, exist_ok=True)
jobs = [(t, seed) for seed in SEEDS for t in TEMPERATURES]
worker_path = SOURCE / "scripts/fast_matrix_c_hard_worker.py"
def run_dir(t, seed):
    return RUNS / f"T{t}_s{seed}"

protocol = dict(temperatures=TEMPERATURES, seeds=SEEDS, epochs=300, block=BLOCK,
                clip=20, class_mass=[0.25]*4, rho=0.5, split=EXPECTED,
                selection=["mean_val_wga_desc", "mean_val_avg_desc", "temperature_asc"],
                checkpoint=["val_wga_desc", "val_avg_desc", "epoch_asc"],
                cache_sha256=runner.sha256(cache), worker_sha256=runner.sha256(worker_path),
                sampler_sha256=runner.sha256(SOURCE / "ot_reweight.py"))
protocol_file = RECOVERY / "protocol.json"
protocol_text = json.dumps(protocol, sort_keys=True, indent=2)
if protocol_file.exists() and protocol_file.read_text() != protocol_text:
    raise RuntimeError("Protocol or feature cache changed in this session. Start a fresh Kaggle session.")
protocol_file.write_text(protocol_text)
(SUMMARY / "protocol.json").write_text(protocol_text)
print("Đã khóa split, lưới temperature và quy tắc chọn. Số lượt:", len(jobs))
""")
train = code("""
def fit_complete(t, seed):
    directory = run_dir(t, seed)
    receipt = directory / "validation_complete.json"
    if not receipt.is_file():
        return False
    row = json.loads(receipt.read_text())
    return (row["epochs_completed"] == 300 and row["seed"] == seed and row["temperature"] == t
            and row["metadata_sha256"] == EXPECTED["worker_metadata_sha256"]
            and all((directory / name).is_file() for name in ("best_validation.pt", "val.csv", "sampling_probabilities.csv")))

def fit_queue(gpu_id):
    while True:
        try:
            t, seed = pending.get_nowait()
        except Empty:
            return
        if fit_complete(t, seed):
            print(f"GPU {gpu_id}: T={t} seed={seed} đã đủ 300 epoch.", flush=True)
            continue
        cmd = [sys.executable, "-u", str(worker_path), "--method", "poter",
               "--rv-dir", spec["worker_dir"], "--run-dir", str(run_dir(t, seed)), "--cache", str(cache),
               "--seed", str(seed), "--epochs", "300", "--batch-size", "128", "--lr", "1e-5",
               "--weight-decay", "1", "--reg-scale", "0.03", "--clip-cap", "20",
               "--fast-dro-rho", "0.5", "--fixed-temperature", str(t), "--eval-every", "1",
               "--save-sampling-probabilities", "--validation-only", "--resume-key", runner.sha256(protocol_file)]
        print(f"GPU {gpu_id}: bắt đầu T={t}, seed={seed}", flush=True)
        subprocess.run(cmd, cwd=SOURCE, env={**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu_id)}, check=True)
        if not fit_complete(t, seed):
            raise RuntimeError(f"Thiếu artifact sau khi train T={t}, seed={seed}")

pending = Queue()
for job in jobs:
    pending.put(job)
with ThreadPoolExecutor(max_workers=2) as pool:
    workers = [pool.submit(fit_queue, gpu) for gpu in (0, 1)]
    for future in workers:
        future.result()
""")
selection = code("""
def choose_temperature(rows):
    frame = pd.DataFrame(rows)
    pairs = list(zip(frame.temperature, frame.seed))
    if sorted(pairs) != sorted(jobs) or not frame.epochs_completed.eq(300).all():
        raise ValueError("Cần đủ 9 lượt riêng biệt, mỗi lượt 300 epoch.")
    if not np.isfinite(frame[["val_wga", "val_avg"]].to_numpy()).all():
        raise ValueError("Validation metrics missing")
    # Balanced validation: recover integer counts to avoid float roundoff deciding ties.
    counts = frame.assign(worst_correct=(frame.val_wga * 30 / 100).round().astype(int),
                          total_correct=(frame.val_avg * 960 / 100).round().astype(int))
    ranking = counts.groupby("temperature", as_index=False).agg(
        worst_correct=("worst_correct", "sum"), total_correct=("total_correct", "sum"),
        mean_val_wga=("val_wga", "mean"), mean_val_avg=("val_avg", "mean"))
    ranking = ranking.sort_values(["worst_correct", "total_correct", "temperature"],
                                  ascending=[False, False, True])
    return ranking, int(ranking.iloc[0].temperature)

rows = [json.loads((run_dir(t, s) / "validation_complete.json").read_text()) for t, s in jobs]
ranking, winner = choose_temperature(rows)
pd.DataFrame(rows).to_csv(SUMMARY / "validation_per_seed.csv", index=False)
ranking.to_csv(SUMMARY / "temperature_tuning_summary.csv", index=False)
selection_path = SUMMARY / "selected_temperature.json"
selection_path.write_text(json.dumps({"temperature": winner, "protocol_sha256": runner.sha256(protocol_file),
                                     "validation_table_sha256": runner.sha256(SUMMARY / "validation_per_seed.csv")}, indent=2))
print(ranking.to_string(index=False))
print("Temperature đã khóa trước test:", winner)
""")
test = code("""
from torch.utils.data import DataLoader
import fast_matrix_c_hard_worker as worker
from torchvision.models import resnet50

winner = json.loads(selection_path.read_text())["temperature"]
device = torch.device("cuda:0")
splits, _ = worker.load_ram_splits(Path(spec["worker_dir"]), names=("test",))
images, ys, gs, ids = splits["test"]
assert len(set(ids)) == 2880 and np.array_equal(np.bincount(gs), [90]*32)
loader = DataLoader(worker.RamTensorDataset(images, ys, gs, ids), batch_size=256, shuffle=False,
                    num_workers=2, pin_memory=True)
mean = torch.tensor(worker.IMAGENET_MEAN, device=device).view(1,3,1,1)
std = torch.tensor(worker.IMAGENET_STD, device=device).view(1,3,1,1)
metrics = []
for seed in SEEDS:
    directory = run_dir(winner, seed)
    checkpoint = torch.load(directory / "best_validation.pt", map_location="cpu", weights_only=False)
    receipt = json.loads((directory / "validation_complete.json").read_text())
    assert checkpoint["config"]["fixed_temperature"] == winner and checkpoint["config"]["seed"] == seed
    assert checkpoint["epoch"] == receipt["best_epoch"]
    model = resnet50(weights=None, num_classes=4).to(device)
    model.load_state_dict(checkpoint["model"])
    result = worker.evaluate_split(model, loader, device, mean, std, use_amp=True)
    pd.DataFrame(dict(img_id=ids, y_true=ys, y_pred=result["pred"], group_id=gs,
                      correct=(ys == result["pred"]).astype(int))).to_csv(
                          SUMMARY / f"selected_test_predictions_s{seed}.csv", index=False)
    metrics.append(dict(seed=seed, temperature=winner, best_epoch=receipt["best_epoch"],
                        test_avg=result["overall"], test_wga=result["wga"],
                        worst_group=result["worst_group"], worst4=np.mean(sorted(result["per_group"])[:4])))
    del model, checkpoint
selected = pd.DataFrame(metrics)
selected.to_csv(SUMMARY / "selected_test_results.csv", index=False)
""" + f"\nbaselines = pd.DataFrame({baseline.to_dict('records')!r})\n" + """
paired = baselines.merge(selected, on="seed", validate="many_to_one")
paired["tuned_minus_baseline_wga_pp"] = paired.test_wga - paired.recomp_wga_pct
paired["tuned_minus_baseline_avg_pp"] = paired.test_avg - paired.recomp_avg_pct
paired.to_csv(SUMMARY / "paired_contrasts.csv", index=False)
destination = OUTPUT / "BlockC_TruckRare_Temperature9.zip"
export = [WORK / "design/manifest_lock.json", WORK / "design" / BLOCK / "feature_receipt.json", *SUMMARY.glob("*")]
for t, seed in jobs:
    export.extend(run_dir(t, seed) / name for name in
                  ("config.json", "val.csv", "sampling_probabilities.csv", "validation_complete.json"))
with zipfile.ZipFile(destination.with_suffix(".tmp"), "w", zipfile.ZIP_DEFLATED) as bundle:
    for path in sorted(export):
        bundle.write(path, path.relative_to(WORK).as_posix())
destination.with_suffix(".tmp").replace(destination)
print(selected.to_string(index=False))
print(paired.groupby("method")[["tuned_minus_baseline_wga_pp","tuned_minus_baseline_avg_pp"]].mean())
print("Hoàn thành 9/9. Tải file:", destination)
""")
notebook = dict(nbformat=4, nbformat_minor=4, metadata={
    "kernelspec": dict(name="python3", language="python", display_name="Python 3"),
    "language_info": {"name":"python"}, "accelerator":"GPU",
    "kaggle": dict(isInternetEnabled=True, isGpuEnabled=True, accelerator="nvidiaTeslaT4",
                   language="python", sourceType="notebook"),
}, cells=[intro, setup, train, selection, test])
out = ROOT / "notebooks/OTDiag_BlockC_TruckRare_TuneTemperature_9runs_2xT4.ipynb"
out.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf8")
print(out)

