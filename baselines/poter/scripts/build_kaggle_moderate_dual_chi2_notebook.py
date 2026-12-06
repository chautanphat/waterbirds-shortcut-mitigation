"""Build the final dedicated Dual-GPU (T4 x2) Kaggle notebook for RoadVehicles Matrix C-Moderate
(7,200 train, 53.5% BG ceiling) running frozen Dual-chi^2 POTER (tau=0.43, rho=0.50 — 3 seeds)
+ Auto-ESS L1 only (tau=0.43 — Seed 1) in 2 waves (~5.5-6.0 hours total on T4 x2).

Generates:
  notebooks/dual_chi2_poter_moderate_2gpu_kaggle.ipynb
"""
import ast
import base64
import io
import json
from pathlib import Path
import zipfile

root = Path(__file__).resolve().parents[1]
repo_root = Path(__file__).resolve().parents[3]

files = [
    *root.glob("*.py"),
    *root.joinpath("data").glob("*.py"),
    root / "scripts/fast_matrix_c_hard_worker.py",
]

buffer = io.BytesIO()
with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
    for file in sorted(set(files)):
        archive.write(file, file.relative_to(root).as_posix())
payload = base64.b64encode(buffer.getvalue()).decode("ascii")


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(True)}


def code(text):
    return {
        "cell_type": "code",
        "metadata": {},
        "execution_count": None,
        "outputs": [],
        "source": text.splitlines(True),
    }


def build_notebook():
    cells = [
        md(
            """# Dual-$\\chi^2$ POTER trên RoadVehicles Matrix C-Moderate (7.200 Train) — Phiên Chốt Cuối (Kaggle T4 ×2)

Phiên thực nghiệm **cuối cùng** để hoàn thiện trọn bộ **3 benchmark không khuyết ô nào** cho bài báo Rank B:
- Khóa cứng đúng cặp siêu tham số từ Matrix C-Hard (**`tau = 0.43, rho = 0.50`**, KHÔNG dò lại tham số) trên **Matrix C-Moderate** (`7.200` Train / `1.920` Val / `2.880` Test, `BG ceiling = 53.5%`, `SGD lr=1e-5, wd=1.0, bs=128, 300 epochs`).
- **Lịch chạy 4 runs = 2 lượt song song trên T4 ×2 (~5,5–6,0 giờ tổng):**
  - **Lượt 1 (~2,8 giờ):** `GPU 0` $\\rightarrow$ `dual_chi2_t0p43_r0p50_s1` | `GPU 1` $\\rightarrow$ `dual_chi2_t0p43_r0p50_s2`
  - **Lượt 2 (~2,8 giờ):** `GPU 0` $\\rightarrow$ `dual_chi2_t0p43_r0p50_s3` | `GPU 1` $\\rightarrow$ `auto_ess_only_t0p43_s1` *(ablation M1 đơn lẻ trên Moderate)*

### 3 bước chạy trên Kaggle
1. Chọn **Accelerator: GPU T4 x2**, bật **Internet: ON**.
2. Bấm **+ Add Input** $\\rightarrow$ gắn **Dataset** hoặc **Notebook Output** chứa `RoadVehicles_4x8_POTER_final`.
3. Bấm **Save & Run All**!
"""
        ),
        md("## 1. Khởi tạo môi trường & Giải nén mã nguồn"),
        code(
            f'''import base64, hashlib, io, json, os, pathlib, queue, shutil, subprocess, sys, threading, time, zipfile

IS_KAGGLE = pathlib.Path("/kaggle/working").exists()
POTER_BUNDLE_B64 = "{payload}"

if IS_KAGGLE:
    WORK_ROOT = pathlib.Path("/kaggle/working")
    POTER_ROOT = WORK_ROOT / "poter_repo"
    ORIG_DATA_DIR = WORK_ROOT / "data_orig"
    DATA_DIR = WORK_ROOT / "data_moderate"
    FEATURE_DIR = WORK_ROOT / "features_moderate"
    RESULTS_DIR = WORK_ROOT / "results_dual_chi2_moderate"
    POTER_ROOT.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(base64.b64decode(POTER_BUNDLE_B64)), "r") as zf:
        zf.extractall(POTER_ROOT)
    print(f"Unpacked Dual-chi2 POTER repo -> {{POTER_ROOT}}")
else:
    cwd = pathlib.Path.cwd()
    candidates = [cwd / "baselines" / "poter", cwd.parent / "baselines" / "poter", cwd]
    POTER_ROOT = next((p for p in candidates if (p / "extract_features.py").is_file()), None)
    assert POTER_ROOT is not None
    WORK_ROOT = POTER_ROOT.parents[1] / "outputs" / "dual_chi2_moderate_run"
    ORIG_DATA_DIR = WORK_ROOT / "data_orig"
    DATA_DIR = WORK_ROOT / "data_moderate"
    FEATURE_DIR = WORK_ROOT / "features_moderate"
    RESULTS_DIR = WORK_ROOT / "results_dual_chi2_moderate"

for d in (ORIG_DATA_DIR, DATA_DIR, FEATURE_DIR, RESULTS_DIR):
    d.mkdir(parents=True, exist_ok=True)

os.chdir(POTER_ROOT)
if str(POTER_ROOT) not in sys.path:
    sys.path.insert(0, str(POTER_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch, torchvision, scipy, PIL

print("Environment:", "Kaggle" if IS_KAGGLE else "Local")
print("PyTorch    :", torch.__version__, "| CUDA:", torch.cuda.is_available())
assert torch.cuda.is_available(), "CUDA GPU is required! Enable GPU T4 x2 in Kaggle Settings."

GPU_COUNT = torch.cuda.device_count()
GPU_VRAM_GB = [torch.cuda.get_device_properties(i).total_memory / 1024**3 for i in range(GPU_COUNT)]
MIN_VRAM_GB = min(GPU_VRAM_GB)
for i in range(GPU_COUNT):
    print(f"  cuda:{{i}} -> {{torch.cuda.get_device_name(i)}} ({{GPU_VRAM_GB[i]:.2f}} GB VRAM)")
'''
        ),
        md("## 2. Lịch chạy 4 Runs Matrix C-Moderate (Khóa cứng `tau=0.43, rho=0.50`)"),
        code(
            r"""# Wave 1 (~2.8h): dual_chi2 s1 (GPU0) + dual_chi2 s2 (GPU1)
# Wave 2 (~2.8h): dual_chi2 s3 (GPU0) + auto_ess_only s1 (GPU1)
JOB_LIST = [
    # (prefix, method, seed, auto_ess_tau, fast_dro_rho)
    ("dual_chi2_t0p43_r0p50", "poter", 1, 0.43, 0.50),
    ("dual_chi2_t0p43_r0p50", "poter", 2, 0.43, 0.50),
    ("dual_chi2_t0p43_r0p50", "poter", 3, 0.43, 0.50),
    ("auto_ess_only_t0p43",   "poter", 1, 0.43, 0.00),
]

EPOCHS = 300
LR = 1e-5
WEIGHT_DECAY = 1.0
BATCH_SIZE = 128 if MIN_VRAM_GB >= 12 else 64
EVAL_EVERY = 1
CLIP_CAP = 20.0
REG_SCALE = 0.03
REF_SEED = 0
AUGMENT_DATA = True
USE_AMP = True

MAX_SESSION_HOURS = 11.2
NUM_WORKERS_PER_GPU = 2
THREADS_PER_WORKER = max(1, (os.cpu_count() or 4) // max(GPU_COUNT, 1))
DATASET_ZIP_OR_DIR = None
RESUME_ARCHIVE_OR_DIR = None
INCLUDE_LAST_CKPTS_IN_ZIP = False  # Nhẹ hơn một nửa (~380 MB), vẫn giữ full best_validation.pt!

print(f"Matrix C-Moderate Plan: {len(JOB_LIST)} runs across {GPU_COUNT} GPU(s)")
for pfx, m, s, tau, rho in JOB_LIST:
    print(f"  - {pfx}_s{s}: method={m}, auto_ess_tau={tau}, fast_dro_rho={rho}")
"""
        ),
        md("## 3. Chuẩn bị Dữ liệu RoadVehicles Matrix C-Moderate (7.200 Train / 1.920 Val / 2.880 Test)"),
        code(
            r"""def locate_roadvehicles_source(override=None):
    if override is not None:
        p = pathlib.Path(override)
        assert p.exists(), f"DATASET_ZIP_OR_DIR not found: {p}"
        return p

    prepared = ORIG_DATA_DIR / "roadvehicles"
    for sub in (prepared, prepared / "data" / "final_dataset"):
        if (sub / "metadata.csv").is_file() and (sub / "images").is_dir():
            return sub

    kaggle_input = pathlib.Path("/kaggle/input")
    if kaggle_input.is_dir():
        meta_hits, zip_hits = [], []
        for dirpath, _dirnames, filenames in os.walk(kaggle_input, followlinks=True):
            dp = pathlib.Path(dirpath)
            if "metadata.csv" in filenames and (dp / "images").is_dir():
                meta_hits.append(dp)
            for fn in filenames:
                if fn.lower().endswith(".zip"):
                    zip_hits.append(dp / fn)
        for dp in sorted(meta_hits):
            if (dp / "reference_config.json").is_file() or "road" in str(dp).lower():
                return dp
        if meta_hits:
            return sorted(meta_hits)[0]
        for zf in sorted(zip_hits):
            if "road" in zf.name.lower() or "vehicle" in zf.name.lower():
                return zf
        if zip_hits:
            return sorted(zip_hits)[0]

    for cand in [
        POTER_ROOT.parents[1] / "data" / "roadvehicles" / "data" / "final_dataset",
        POTER_ROOT.parents[1] / "data" / "RoadVehicles_4x8_POTER_final.zip",
    ]:
        if (cand.is_dir() and (cand / "metadata.csv").is_file()) or cand.is_file():
            return cand

    raise FileNotFoundError("Không tìm thấy RoadVehicles_4x8_POTER_final trong /kaggle/input. Hãy bấm '+ Add Input'!")

src = locate_roadvehicles_source(DATASET_ZIP_OR_DIR)
print("Found RoadVehicles source:", src)

orig_rv = ORIG_DATA_DIR / "roadvehicles"
if src.is_file() and src.suffix.lower() == ".zip":
    if not (orig_rv / "data" / "final_dataset" / "metadata.csv").is_file() and not (orig_rv / "metadata.csv").is_file():
        print(f"Extracting {src} -> {orig_rv} ...")
        orig_rv.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(src, "r") as zf:
            members = [m for m in zf.namelist() if m.startswith("data/final_dataset/") or m == "metadata.csv"]
            zf.extractall(orig_rv, members=(members or zf.namelist()))
elif src.is_dir():
    if src.resolve() != orig_rv.resolve() and not (orig_rv / "metadata.csv").is_file() and not (orig_rv / "data" / "final_dataset" / "metadata.csv").is_file():
        if orig_rv.is_symlink():
            orig_rv.unlink()
        try:
            os.symlink(src.resolve(), orig_rv, target_is_directory=True)
        except OSError:
            shutil.copytree(src, orig_rv, dirs_exist_ok=True)

from data.roadvehicles_dataset import resolve_roadvehicles_dir
ORIG_RV_DIR = pathlib.Path(resolve_roadvehicles_dir(orig_rv))
ACTIVE_RV_DIR = DATA_DIR / "roadvehicles"
ACTIVE_RV_DIR.mkdir(parents=True, exist_ok=True)
if not (ACTIVE_RV_DIR / "images").exists():
    try:
        os.symlink((ORIG_RV_DIR / "images").resolve(), ACTIVE_RV_DIR / "images", target_is_directory=True)
    except OSError:
        shutil.copytree(ORIG_RV_DIR / "images", ACTIVE_RV_DIR / "images", dirs_exist_ok=True)
shutil.copy2(ORIG_RV_DIR / "metadata.csv", ACTIVE_RV_DIR / "metadata.csv")
if (ORIG_RV_DIR / "reference_config.json").is_file():
    shutil.copy2(ORIG_RV_DIR / "reference_config.json", ACTIVE_RV_DIR / "reference_config.json")

meta_df = pd.read_csv(ACTIVE_RV_DIR / "metadata.csv")
active_sha = hashlib.sha256((ACTIVE_RV_DIR / "metadata.csv").read_bytes()).hexdigest()
tr_ct = pd.crosstab(meta_df[meta_df["split"] == 0]["y"], meta_df[meta_df["split"] == 0]["place"]).to_numpy()
bg_bayes = 100.0 * tr_ct.max(axis=0).sum() / tr_ct.sum()
print(f"Matrix C-Moderate SHA-256: {active_sha}")
print(f"Split counts: {meta_df['split'].value_counts().sort_index().to_dict()} | BG Bayes ceiling: {bg_bayes:.2f}%")
assert len(meta_df) == 12000 and int((meta_df["split"] == 0).sum()) == 7200

REF_CFG_PATH = ACTIVE_RV_DIR / "reference_config.json"
REF_PER_GROUP_CLI = (
    json.loads(REF_CFG_PATH.read_text(encoding="utf-8"))["poter_ref_per_group_cli_arg"]
    if REF_CFG_PATH.is_file()
    else "0:0,1:0,2:0,3:0,4:60,5:0,6:60,7:60,8:0,9:60,10:0,11:0,12:60,13:0,14:0,15:60,16:0,17:60,18:0,19:0,20:0,21:0,22:60,23:60,24:60,25:60,26:0,27:60,28:60,29:60,30:0,31:0"
)

if RESUME_ARCHIVE_OR_DIR is not None:
    rsrc = pathlib.Path(RESUME_ARCHIVE_OR_DIR)
    if rsrc.is_file() and rsrc.suffix.lower() == ".zip":
        with zipfile.ZipFile(rsrc, "r") as zf:
            zf.extractall(RESULTS_DIR)
    else:
        shutil.copytree(rsrc, RESULTS_DIR, dirs_exist_ok=True)
"""
        ),
        md("## 4. Pre-cache ResNet-50 & Trích xuất Feature Cache (Matrix C-Moderate)"),
        code(
            r"""try:
    _m = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V1)
except AttributeError:
    _m = torchvision.models.resnet50(pretrained=True)
del _m

FEATURE_CACHE = FEATURE_DIR / "roadvehicles_matrix_c_moderate.pt"
if not FEATURE_CACHE.exists():
    t_feat = time.monotonic()
    subprocess.run([
        sys.executable, "-u", "extract_features.py",
        "--dataset", "RoadVehicles", "--data_dir", str(DATA_DIR),
        "--ref_per_group", REF_PER_GROUP_CLI, "--ref_seed", str(REF_SEED),
        "--output", str(FEATURE_CACHE), "--batch_size", "64", "--gpu", "0",
    ], check=True)
    print(f"Feature extraction finished in {(time.monotonic() - t_feat):.1f}s -> {FEATURE_CACHE}")
"""
        ),
        md("## 5. Huấn luyện Song Song T4 ×2 (3 Seeds `Dual-chi2` + Seed 1 `Auto-ESS only`)"),
        code(
            r"""job_queue = queue.Queue()
pending_count = 0
for prefix, method, seed, auto_tau, dro_rho in JOB_LIST:
    run_name = f"{prefix}_s{seed}"
    run_dir = RESULTS_DIR / run_name
    if (run_dir / "test_eval.json").is_file():
        print(f"SKIP (already done): {run_name}")
    else:
        job_queue.put({
            "prefix": prefix, "method": method, "seed": seed,
            "auto_ess_tau": auto_tau, "fast_dro_rho": dro_rho,
            "run_name": run_name, "run_dir": run_dir,
        })
        pending_count += 1

print(f"\nQueued {pending_count}/{len(JOB_LIST)} Moderate runs across {GPU_COUNT} GPU(s)...")

SESSION_T0 = time.monotonic()
print_lock = threading.Lock()
worker_errors = []
completed_jobs = []
WORKER_SCRIPT = POTER_ROOT / "scripts" / "fast_matrix_c_hard_worker.py"

def gpu_worker(gpu_id: int):
    while True:
        try:
            job = job_queue.get_nowait()
        except queue.Empty:
            return
        remaining_h = MAX_SESSION_HOURS - (time.monotonic() - SESSION_T0) / 3600.0
        if remaining_h <= 0.15:
            job_queue.task_done()
            return

        cmd = [
            sys.executable, "-u", str(WORKER_SCRIPT),
            "--method", job["method"],
            "--rv-dir", str(ACTIVE_RV_DIR),
            "--run-dir", str(job["run_dir"]),
            "--cache", str(FEATURE_CACHE),
            "--auto-ess-tau", str(job["auto_ess_tau"]),
            "--clip-cap", str(CLIP_CAP),
            "--reg-scale", str(REG_SCALE),
            "--seed", str(job["seed"]),
            "--epochs", str(EPOCHS),
            "--batch-size", str(BATCH_SIZE),
            "--lr", str(LR),
            "--weight-decay", str(WEIGHT_DECAY),
            "--eval-every", str(EVAL_EVERY),
            "--num-workers", str(NUM_WORKERS_PER_GPU),
            "--max-hours", f"{remaining_h:.2f}",
        ]
        if job["fast_dro_rho"] > 0.0:
            cmd += ["--fast-dro-rho", str(job["fast_dro_rho"])]
        if not USE_AMP:
            cmd.append("--no-amp")
        if not AUGMENT_DATA:
            cmd.append("--no-augment")

        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
        env["OMP_NUM_THREADS"] = str(THREADS_PER_WORKER)
        env["MKL_NUM_THREADS"] = str(THREADS_PER_WORKER)
        env["PYTHONUNBUFFERED"] = "1"

        tag = f"GPU{gpu_id}|{job['run_name']}"
        with print_lock:
            print(f"\n[{tag}] LAUNCH ({remaining_h:.2f}h budget left)", flush=True)

        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env)
        tail = []
        for line in proc.stdout:
            s = line.strip()
            if not s:
                continue
            tail.append(s)
            if len(tail) > 30:
                del tail[0]
            if any(s.startswith(p) for p in ("Training ", "[POTER]", "Summary epoch", "DONE ", "SKIP ", "Session budget")):
                with print_lock:
                    print(f"[{tag}] {s}", flush=True)
        rc = proc.wait()
        if rc != 0:
            with print_lock:
                print(f"[{tag}] FAILED (exit code {rc}). Last lines:", flush=True)
                for l in tail[-15:]:
                    print(f"  {l}", flush=True)
            worker_errors.append((job["run_name"], rc))
        else:
            completed_jobs.append(job["run_name"])
        job_queue.task_done()

threads = [threading.Thread(target=gpu_worker, args=(g,), daemon=False) for g in range(min(GPU_COUNT, max(pending_count, 1)))]
for t in threads:
    t.start()
for t in threads:
    t.join()

print(f"\nFinished in {(time.monotonic() - SESSION_T0)/60.0:.1f} min ({len(completed_jobs)} completed, {len(worker_errors)} failed).")
if worker_errors:
    raise RuntimeError(f"Some jobs failed: {worker_errors}")
"""
        ),
        md("## 6. Bảng Tổng Hợp Matrix C-Moderate & Đối chiếu Toàn Bộ Paper"),
        code(
            r"""rows, by_key = [], {}
for p in sorted(RESULTS_DIR.glob("*/test_eval.json")):
    d = json.loads(p.read_text(encoding="utf-8"))
    mkey = p.parent.name.rsplit("_s", 1)[0]
    by_key.setdefault(mkey, []).append(d)
    pcr = d["per_class_recall_percent"]
    rows.append({
        "Method": mkey, "Seed": d["seed"], "Best Ep": d["best_epoch"],
        "Val WGA": round(d["val_wga_percent"], 2),
        "Test Avg": round(d["test_avg_percent"], 2),
        "Test WGA": round(d["test_wga_percent"], 2),
        "Car/Moto/Truck/Bike": f"{pcr['car']:.1f}/{pcr['motorcycle']:.1f}/{pcr['truck']:.1f}/{pcr['bicycle']:.1f}",
        "[A]/[N]/[C]": f"{d['role_means_percent']['aligned']:.1f}/{d['role_means_percent']['neutral']:.1f}/{d['role_means_percent']['conflicting']:.1f}",
        "Gap [A]-[C]": round(d["shortcut_gap_A_minus_C_pp"], 2),
        "Worst": d["test_worst_group"],
        "Min": d.get("runtime_minutes", 0.0),
    })

pd.DataFrame(rows).to_csv(RESULTS_DIR / "summary_moderate_per_seed.csv", index=False)
print("=== MATRIX C-MODERATE PER-SEED RESULTS ===")
print(pd.DataFrame(rows).to_string(index=False))

def _fmt(v):
    return f"{v[0]:.2f}" if len(v) == 1 else f"{np.mean(v):.2f} +- {np.std(v, ddof=1):.2f}"

agg = {"regime": "matrix_c_moderate", "metadata_sha256": active_sha, "methods": {}}
print("\n=== AGGREGATE TABLE (Matrix C-Moderate) ===")
for mkey in sorted(by_key):
    runs = by_key[mkey]
    avgs = [d["test_avg_percent"] for d in runs]
    wgas = [d["test_wga_percent"] for d in runs]
    mAs = [d["role_means_percent"]["aligned"] for d in runs]
    mNs = [d["role_means_percent"]["neutral"] for d in runs]
    mCs = [d["role_means_percent"]["conflicting"] for d in runs]
    agg["methods"][mkey] = {
        "n_seeds": len(runs),
        "test_avg_mean": round(float(np.mean(avgs)), 4),
        "test_avg_sd": round(float(np.std(avgs, ddof=1)), 4) if len(avgs) > 1 else 0.0,
        "test_wga_mean": round(float(np.mean(wgas)), 4),
        "test_wga_sd": round(float(np.std(wgas, ddof=1)), 4) if len(wgas) > 1 else 0.0,
        "aligned_mean": round(float(np.mean(mAs)), 4),
        "neutral_mean": round(float(np.mean(mNs)), 4),
        "conflicting_mean": round(float(np.mean(mCs)), 4),
        "mean_per_group_test_acc": [round(float(x), 4) for x in np.mean([d["per_group_test_acc_percent"] for d in runs], axis=0)],
    }
    print(f"  {mkey:24s} (N={len(runs)}) | Avg={_fmt(avgs)} | WGA={_fmt(wgas)} | [A]/[N]/[C]={np.mean(mAs):.1f}/{np.mean(mNs):.1f}/{np.mean(mCs):.1f}")

(RESULTS_DIR / "summary_moderate_aggregate.json").write_text(json.dumps(agg, indent=2), encoding="utf-8")
print("\n=== REFERENCE BASELINES ON MATRIX C-MODERATE (3 seeds) ===")
print("  Plain ERM (Val-WGA)     : Avg=90.67 +- 0.63% | WGA=83.70 +- 0.64%")
print("  Vanilla POTER (a=0.10)  : Avg=87.60 +- 0.31% | WGA=72.59 +- 0.64% (ESS=6.8% collapse!)")
print("  Tuned POTER (a=0.30,s1) : Avg=91.63%         | WGA=84.44%")
print("  GroupDRO (Oracle)       : Avg=91.20 +- 0.13% | WGA=84.07 +- 0.64%")
"""
        ),
        md("## 7. Đóng gói Backup Archive (`.zip`)"),
        code(
            r"""archive_path = WORK_ROOT / "dual-chi2-poter-moderate-backup.zip"
with zipfile.ZipFile(archive_path, "w", zipfile.ZIP_DEFLATED) as zf:
    for p in sorted(RESULTS_DIR.rglob("*")):
        if not p.is_file():
            continue
        if (not INCLUDE_LAST_CKPTS_IN_ZIP) and p.name == "last_training.pt":
            continue
        zf.write(p, p.relative_to(RESULTS_DIR).as_posix())
print(f"Archive ready: {archive_path} ({archive_path.stat().st_size / 1e6:.2f} MB)")
"""
        ),
    ]
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10.0"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main():
    nb = build_notebook()
    out_path = repo_root / "notebooks" / "dual_chi2_poter_moderate_2gpu_kaggle.ipynb"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(nb, indent=2, ensure_ascii=False), encoding="utf-8")

    parsed = json.loads(out_path.read_text(encoding="utf-8"))
    code_cells = [c for c in parsed["cells"] if c["cell_type"] == "code"]
    for cell in code_cells:
        ast.parse("".join(cell["source"]))
    with zipfile.ZipFile(io.BytesIO(base64.b64decode(payload)), "r") as zf:
        wk = zf.read("scripts/fast_matrix_c_hard_worker.py").decode("utf-8")
    assert "chi2_fast_dro_loss" in wk
    print(f"Wrote {out_path} ({out_path.stat().st_size / 1024:.1f} KB, {len(code_cells)} code cells verified via AST)")


if __name__ == "__main__":
    main()
