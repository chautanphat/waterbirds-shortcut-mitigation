"""Build easy-to-remember Phase 1-A Moderate Baseline FP16 Dual-GPU Kaggle notebooks:
  1. notebooks/P1A_Moderate_ERM_GroupDRO_FP16_2GPU.ipynb
     -> 6 pure-FP16 runs (~8.4h on T4 x2, 3 runs/GPU): Plain ERM (s1..3) + GroupDRO Oracle (s1..3)
        on canonical Matrix C-Moderate (SHA e66cccdd...cc9ef), exact same worker as Hard & P1-A Dual-chi2.
  2. notebooks/P1A_Moderate_VanillaPOTER_a010_FP16_2GPU.ipynb
     -> 3 pure-FP16 runs (~5.4h on T4 x2, 2 waves): Vanilla POTER (alpha=0.10, s1..3)
        on canonical Matrix C-Moderate, exact same worker as Hard & P1-A Dual-chi2.

Both notebooks bundle the verified FP64 Fast-DRO + Auto-ESS repo, assert canonical Moderate SHA-256,
print direct FP16-vs-FP32 parity deltas against historical FP32 Moderate results, and skip last_training.pt in zips.
"""
import ast
import base64
import io
import json
from pathlib import Path
import zipfile

root = Path(__file__).resolve().parents[1]
repo_root = Path(__file__).resolve().parents[3]
EXPECTED_MOD_SHA = "e66cccdd0a0e3e94f227ace9368bbd9ba231de1acc6e3bd4d02b8774ec8cc9ef"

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


def make_notebook(
    title_md: str,
    job_list_code: str,
    archive_name: str,
    results_subdir: str,
    needs_feature_cache: bool,
):
    feat_cell_code = (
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
        if needs_feature_cache
        else r"""try:
    _m = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V1)
except AttributeError:
    _m = torchvision.models.resnet50(pretrained=True)
del _m
FEATURE_CACHE = None
print("ResNet-50 IMAGENET1K_V1 cached. ERM/GroupDRO do not require OT feature cache.")
"""
    )

    cells = [
        md(title_md),
        md("## 1. Khởi tạo môi trường & Giải nén mã nguồn (Đồng bộ 100% FP16 Worker với Matrix C-Hard)"),
        code(
            f'''import base64, hashlib, io, json, os, pathlib, queue, shutil, subprocess, sys, threading, time, zipfile

IS_KAGGLE = pathlib.Path("/kaggle/working").exists()
POTER_BUNDLE_B64 = "{payload}"
EXPECTED_MOD_SHA = "{EXPECTED_MOD_SHA}"

if IS_KAGGLE:
    WORK_ROOT = pathlib.Path("/kaggle/working")
    POTER_ROOT = WORK_ROOT / "poter_repo"
    ORIG_DATA_DIR = WORK_ROOT / "data_orig"
    DATA_DIR = WORK_ROOT / "data_moderate"
    FEATURE_DIR = WORK_ROOT / "features_moderate"
    RESULTS_DIR = WORK_ROOT / "{results_subdir}"
    POTER_ROOT.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(base64.b64decode(POTER_BUNDLE_B64)), "r") as zf:
        zf.extractall(POTER_ROOT)
    print(f"Unpacked verified POTER repo -> {{POTER_ROOT}}")
else:
    cwd = pathlib.Path.cwd()
    candidates = [cwd / "baselines" / "poter", cwd.parent / "baselines" / "poter", cwd]
    POTER_ROOT = next((p for p in candidates if (p / "extract_features.py").is_file()), None)
    assert POTER_ROOT is not None
    WORK_ROOT = POTER_ROOT.parents[1] / "outputs" / "{results_subdir}"
    ORIG_DATA_DIR = WORK_ROOT / "data_orig"
    DATA_DIR = WORK_ROOT / "data_moderate"
    FEATURE_DIR = WORK_ROOT / "features_moderate"
    RESULTS_DIR = WORK_ROOT / "{results_subdir}"

for d in (ORIG_DATA_DIR, DATA_DIR, FEATURE_DIR, RESULTS_DIR):
    d.mkdir(parents=True, exist_ok=True)

os.chdir(POTER_ROOT)
if str(POTER_ROOT) not in sys.path:
    sys.path.insert(0, str(POTER_ROOT))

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
        md("## 2. Cấu hình Lịch Chạy (Matrix C-Moderate — 100% Thuần FP16)"),
        code(
            job_list_code
            + r"""
EPOCHS = 300
LR = 1e-5
WEIGHT_DECAY = 1.0
BATCH_SIZE = 128 if MIN_VRAM_GB >= 12 else 64
EVAL_EVERY = 1
CLIP_CAP = 20.0
REG_SCALE = 0.03
ROBUST_STEP_SIZE = 0.01
REF_SEED = 0
AUGMENT_DATA = True
USE_AMP = True

MAX_SESSION_HOURS = 11.4
NUM_WORKERS_PER_GPU = 2
THREADS_PER_WORKER = max(1, (os.cpu_count() or 4) // max(GPU_COUNT, 1))
DATASET_ZIP_OR_DIR = None
RESUME_ARCHIVE_OR_DIR = None
INCLUDE_LAST_CKPTS_IN_ZIP = False  # Giữ best_validation.pt + JSON/CSV, bỏ last_training.pt cho nhẹ

print(f"Moderate FP16 Baseline Plan: {len(JOB_LIST)} run(s) across {GPU_COUNT} GPU(s)")
for pfx, m, s, fpow, tau, rho in JOB_LIST:
    print(f"  - {pfx}_s{s}: method={m}, f_power={fpow}, auto_ess_tau={tau}, fast_dro_rho={rho}")
"""
        ),
        md("## 3. Chuẩn bị & Xác minh SHA-256 RoadVehicles Matrix C-Moderate (7.200 Train / 1.920 Val / 2.880 Test)"),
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
print(f"Expected SHA-256         : {EXPECTED_MOD_SHA} | Match={active_sha == EXPECTED_MOD_SHA}")
assert active_sha == EXPECTED_MOD_SHA, f"SHA mismatch! {active_sha} != {EXPECTED_MOD_SHA}"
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
        md("## 4. Pre-cache ResNet-50 & Feature Cache (nếu dùng POTER)"),
        code(feat_cell_code),
        md("## 5. Huấn luyện Song Song T4 ×2"),
        code(
            r"""job_queue = queue.Queue()
pending_count = 0
for prefix, method, seed, f_power, auto_tau, dro_rho in JOB_LIST:
    run_name = f"{prefix}_s{seed}"
    run_dir = RESULTS_DIR / run_name
    if (run_dir / "test_eval.json").is_file():
        print(f"SKIP (already done): {run_name}")
    else:
        job_queue.put({
            "prefix": prefix, "method": method, "seed": seed,
            "f_power": f_power, "auto_ess_tau": auto_tau, "fast_dro_rho": dro_rho,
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
            "--seed", str(job["seed"]),
            "--epochs", str(EPOCHS),
            "--batch-size", str(BATCH_SIZE),
            "--lr", str(LR),
            "--weight-decay", str(WEIGHT_DECAY),
            "--eval-every", str(EVAL_EVERY),
            "--num-workers", str(NUM_WORKERS_PER_GPU),
            "--max-hours", f"{remaining_h:.2f}",
        ]
        if job["method"] == "poter":
            cmd += [
                "--cache", str(FEATURE_CACHE),
                "--clip-cap", str(CLIP_CAP),
                "--reg-scale", str(REG_SCALE),
            ]
            if job["auto_ess_tau"] is not None:
                cmd += ["--auto-ess-tau", str(job["auto_ess_tau"])]
            else:
                cmd += ["--f-power", str(job["f_power"])]
        elif job["method"] == "groupdro":
            cmd += ["--robust-step-size", str(ROBUST_STEP_SIZE)]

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
        md("## 6. Tổng hợp Kết quả, Đối chiếu FP16 vs FP32 & Đóng gói Backup (`.zip`)"),
        code(
            f'''rows, by_key = [], {{}}
for p in sorted(RESULTS_DIR.glob("*/test_eval.json")):
    d = json.loads(p.read_text(encoding="utf-8"))
    mkey = p.parent.name.rsplit("_s", 1)[0]
    by_key.setdefault(mkey, []).append(d)
    pcr = d["per_class_recall_percent"]
    rows.append({{
        "Method": mkey, "Seed": d["seed"], "Best Ep": d["best_epoch"],
        "Val WGA": round(d["val_wga_percent"], 2),
        "Test Avg": round(d["test_avg_percent"], 2),
        "Test WGA": round(d["test_wga_percent"], 2),
        "Car/Moto/Truck/Bike": f"{{pcr['car']:.1f}}/{{pcr['motorcycle']:.1f}}/{{pcr['truck']:.1f}}/{{pcr['bicycle']:.1f}}",
        "[A]/[N]/[C]": f"{{d['role_means_percent']['aligned']:.1f}}/{{d['role_means_percent']['neutral']:.1f}}/{{d['role_means_percent']['conflicting']:.1f}}",
        "Worst": d["test_worst_group"],
        "Min": d.get("runtime_minutes", 0.0),
    }})

pd.DataFrame(rows).to_csv(RESULTS_DIR / "summary_moderate_baselines_per_seed.csv", index=False)
print("=== MATRIX C-MODERATE FP16 BASELINES (PER-SEED) ===")
print(pd.DataFrame(rows).to_string(index=False))

HIST_FP32 = {{
    "erm": (83.70, 90.67),
    "groupdro": (84.07, 91.20),
    "poter_f0p10": (72.59, 87.60),
}}

agg = {{"regime": "matrix_c_moderate_fp16_baselines", "metadata_sha256": active_sha, "methods": {{}}}}
print("\\n=== AGGREGATE & FP16 vs FP32 PARITY ===")
for mkey in sorted(by_key):
    runs = by_key[mkey]
    avgs = [d["test_avg_percent"] for d in runs]
    wgas = [d["test_wga_percent"] for d in runs]
    vwgas = [d["val_wga_percent"] for d in runs]
    wga_m = float(np.mean(wgas))
    avg_m = float(np.mean(avgs))
    wga_sd = float(np.std(wgas, ddof=1)) if len(wgas) > 1 else 0.0
    avg_sd = float(np.std(avgs, ddof=1)) if len(avgs) > 1 else 0.0
    agg["methods"][mkey] = {{
        "n_seeds": len(runs),
        "val_wga_mean": round(float(np.mean(vwgas)), 4),
        "test_avg_mean": round(avg_m, 4),
        "test_avg_sd": round(avg_sd, 4),
        "test_wga_mean": round(wga_m, 4),
        "test_wga_sd": round(wga_sd, 4),
    }}
    line = f"  {{mkey:18s}} (N={{len(runs)}}) | ValWGA={{np.mean(vwgas):.2f}}% | Avg={{avg_m:.2f}}+-{{avg_sd:.2f}}% | WGA={{wga_m:.2f}}+-{{wga_sd:.2f}}%"
    if mkey in HIST_FP32:
        h_wga, h_avg = HIST_FP32[mkey]
        line += f" | vs FP32 old: dWGA={{wga_m - h_wga:+.2f}} pp, dAvg={{avg_m - h_avg:+.2f}} pp"
    print(line)

(RESULTS_DIR / "summary_moderate_baselines_aggregate.json").write_text(json.dumps(agg, indent=2), encoding="utf-8")

archive_path = WORK_ROOT / "{archive_name}"
with zipfile.ZipFile(archive_path, "w", zipfile.ZIP_DEFLATED) as zf:
    for p in sorted(RESULTS_DIR.rglob("*")):
        if not p.is_file():
            continue
        if (not INCLUDE_LAST_CKPTS_IN_ZIP) and p.name == "last_training.pt":
            continue
        zf.write(p, p.relative_to(RESULTS_DIR).as_posix())
print(f"Archive ready: {{archive_path}} ({{archive_path.stat().st_size / 1e6:.2f}} MB)")
'''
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


def write_and_verify(nb, out_path: Path):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(nb, indent=2, ensure_ascii=False), encoding="utf-8")
    parsed = json.loads(out_path.read_text(encoding="utf-8"))
    code_cells = [c for c in parsed["cells"] if c["cell_type"] == "code"]
    for cell in code_cells:
        ast.parse("".join(cell["source"]))
    print(f"Wrote & AST-verified: {out_path.name} ({out_path.stat().st_size/1024:.1f} KB, {len(code_cells)} code cells)")


def main():
    # Notebook 1: ERM (3s) + GroupDRO (3s) pure FP16 on Matrix C-Moderate (~8.4h, 1 session T4 x2)
    nb_erm_gdro = make_notebook(
        title_md="""# P1-A Moderate Baselines (FP16) — ERM (3s) + GroupDRO (3s) (~8.4h T4 ×2)

Đồng bộ **100% thuần FP16** cho `Plain ERM` và `GroupDRO (Oracle)` trên **RoadVehicles Matrix C-Moderate** (`7.200` Train, SHA `e66cccdd...cc9ef`), chạy **6 runs = 3 runs/GPU** vừa trọn **1 phiên Kaggle T4 ×2** (~8.4 giờ):
- Dùng **đúng cùng `fast_matrix_c_hard_worker.py`** (FP16 AMP, RRC+HFlip, tie-break `val_avg`) như `Dual-χ²` / `Tuned POTER` đang chạy và toàn bộ bảng Matrix C-Hard.
- Tự động đối chiếu `FP16 mới` vs `FP32 cũ` (ERM `83.70%`, GroupDRO `84.07%`) ở Cell 6.

### 3 bước chạy trên Kaggle
1. Accelerator: **GPU T4 x2**, **Internet: ON**.
2. **+ Add Input** $\\rightarrow$ gắn dataset `RoadVehicles_4x8_POTER_final`.
3. Bấm **Save & Run All** $\\rightarrow$ tải `P1A-Moderate-ERM-GroupDRO-FP16-backup.zip`.
""",
        job_list_code=r"""# (prefix, method, seed, f_power, auto_ess_tau, fast_dro_rho)
# Interleaved across 2 GPUs (3 runs/GPU = ~8.4h total on T4 x2)
JOB_LIST = [
    ("erm",      "erm",      1, None, None, 0.00),
    ("groupdro", "groupdro", 1, None, None, 0.00),
    ("erm",      "erm",      2, None, None, 0.00),
    ("groupdro", "groupdro", 2, None, None, 0.00),
    ("erm",      "erm",      3, None, None, 0.00),
    ("groupdro", "groupdro", 3, None, None, 0.00),
]
""",
        archive_name="P1A-Moderate-ERM-GroupDRO-FP16-backup.zip",
        results_subdir="results_p1a_mod_erm_groupdro_fp16",
        needs_feature_cache=False,
    )
    write_and_verify(nb_erm_gdro, repo_root / "notebooks" / "P1A_Moderate_ERM_GroupDRO_FP16_2GPU.ipynb")

    # Notebook 2: Vanilla POTER (alpha=0.10) 3 seeds pure FP16 on Matrix C-Moderate (~5.4h T4 x2)
    nb_poter01 = make_notebook(
        title_md="""# P1-A Moderate Vanilla POTER ($\\alpha=0.10$, FP16) — 3 Seeds (~5.4h T4 ×2)

Đồng bộ **100% thuần FP16** cho `Vanilla POTER (α=0.10)` trên **RoadVehicles Matrix C-Moderate** (`7.200` Train, SHA `e66cccdd...cc9ef`), chạy **3 runs** (~5.4 giờ trên T4 ×2):
- Dùng **đúng cùng `fast_matrix_c_hard_worker.py`** như toàn bộ bảng Moderate FP16 và Matrix C-Hard.
- Tự động đối chiếu `FP16 mới` vs `FP32 cũ` (`72.59% WGA / 87.60% Avg`) ở Cell 6.

### 3 bước chạy trên Kaggle
1. Accelerator: **GPU T4 x2**, **Internet: ON**.
2. **+ Add Input** $\\rightarrow$ gắn dataset `RoadVehicles_4x8_POTER_final`.
3. Bấm **Save & Run All** $\\rightarrow$ tải `P1A-Moderate-VanillaPOTER-a010-FP16-backup.zip`.
""",
        job_list_code=r"""# (prefix, method, seed, f_power, auto_ess_tau, fast_dro_rho)
JOB_LIST = [
    ("poter_f0p10", "poter", 1, 0.10, None, 0.00),
    ("poter_f0p10", "poter", 2, 0.10, None, 0.00),
    ("poter_f0p10", "poter", 3, 0.10, None, 0.00),
]
""",
        archive_name="P1A-Moderate-VanillaPOTER-a010-FP16-backup.zip",
        results_subdir="results_p1a_mod_poter_a010_fp16",
        needs_feature_cache=True,
    )
    write_and_verify(nb_poter01, repo_root / "notebooks" / "P1A_Moderate_VanillaPOTER_a010_FP16_2GPU.ipynb")


if __name__ == "__main__":
    main()
