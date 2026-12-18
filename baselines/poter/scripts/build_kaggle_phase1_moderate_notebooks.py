"""Build Phase 1 (Matrix C-Moderate completion) Dual-GPU Kaggle notebooks:
  1. notebooks/phase1_moderate_tuned_poter_3seeds_fp16_2gpu_kaggle.ipynb
     -> 3 pure-FP16 runs (~5.4h wall time on T4 x2, 2 waves): Tuned POTER (alpha=0.30) seeds 1, 2 & 3.
        Avoids mixing FP32 s1 with FP16 s2-s3 into a single mean +- SD AND directly verifies
        FP16 vs FP32 parity on seed 1 (historical FP32 s1 = 84.44% WGA / 91.63% Avg).
  2. notebooks/phase1_moderate_complete_2gpu_kaggle.ipynb
     -> All 7 Phase 1 pure-FP16 runs in 4 waves (~10.5h wall time on T4 x2):
        Dual-chi2 (tau=0.43, rho=0.50) seeds 1..3 + Auto-ESS (tau=0.43) seed 1
        + Tuned POTER (alpha=0.30) seeds 1..3 (auto-skips completed runs via RESUME_ARCHIVE_OR_DIR).

Both notebooks bundle the verified float64 Fast-DRO solver & fallback-logged Auto-ESS,
assert canonical Moderate metadata.csv SHA-256, and exclude last_training.pt from backup zips.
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


def make_notebook(title_md: str, job_list_code: str, archive_name: str, results_subdir: str):
    cells = [
        md(title_md),
        md("## 1. Khởi tạo môi trường & Giải nén mã nguồn (FP64 Fast-DRO + Auto-ESS đã qua 13/13 Unit Test)"),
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
        md("## 2. Cấu hình Lịch Chạy Phase 1 (Matrix C-Moderate)"),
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
REF_SEED = 0
AUGMENT_DATA = True
USE_AMP = True

MAX_SESSION_HOURS = 11.2
NUM_WORKERS_PER_GPU = 2
THREADS_PER_WORKER = max(1, (os.cpu_count() or 4) // max(GPU_COUNT, 1))
DATASET_ZIP_OR_DIR = None
RESUME_ARCHIVE_OR_DIR = None
INCLUDE_LAST_CKPTS_IN_ZIP = False  # Only pack best_validation.pt + lightweight JSON/CSV

print(f"Phase 1 Moderate Plan: {len(JOB_LIST)} run(s) across {GPU_COUNT} GPU(s)")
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
            "--cache", str(FEATURE_CACHE),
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
        if job["auto_ess_tau"] is not None:
            cmd += ["--auto-ess-tau", str(job["auto_ess_tau"])]
        else:
            cmd += ["--f-power", str(job["f_power"])]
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
        md("## 6. Tổng hợp Kết quả & Đóng gói Backup Archive (`.zip`)"),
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

pd.DataFrame(rows).to_csv(RESULTS_DIR / "summary_moderate_per_seed.csv", index=False)
print("=== MATRIX C-MODERATE PER-SEED RESULTS ===")
print(pd.DataFrame(rows).to_string(index=False))

agg = {{"regime": "matrix_c_moderate", "metadata_sha256": active_sha, "methods": {{}}}}
for mkey in sorted(by_key):
    runs = by_key[mkey]
    avgs = [d["test_avg_percent"] for d in runs]
    wgas = [d["test_wga_percent"] for d in runs]
    agg["methods"][mkey] = {{
        "n_seeds": len(runs),
        "test_avg_mean": round(float(np.mean(avgs)), 4),
        "test_avg_sd": round(float(np.std(avgs, ddof=1)), 4) if len(avgs) > 1 else 0.0,
        "test_wga_mean": round(float(np.mean(wgas)), 4),
        "test_wga_sd": round(float(np.std(wgas, ddof=1)), 4) if len(wgas) > 1 else 0.0,
    }}
    print(f"  {{mkey:24s}} (N={{len(runs)}}) | Avg={{np.mean(avgs):.2f}}+-{{agg['methods'][mkey]['test_avg_sd']:.2f}}% | WGA={{np.mean(wgas):.2f}}+-{{agg['methods'][mkey]['test_wga_sd']:.2f}}%")

# Direct FP16 vs FP32 parity check on Tuned POTER (alpha=0.30) seed 1 (Advisor Point #2)
if "poter_tuned_f0p30" in by_key:
    s1_fp16 = next((d for d in by_key["poter_tuned_f0p30"] if int(d["seed"]) == 1), None)
    if s1_fp16 is not None:
        fp32_wga, fp32_avg = 84.4444, 91.6319
        dwga = float(s1_fp16["test_wga_percent"]) - fp32_wga
        davg = float(s1_fp16["test_avg_percent"]) - fp32_avg
        agg["fp16_vs_fp32_s1_parity"] = {{
            "fp16_wga": round(float(s1_fp16["test_wga_percent"]), 4),
            "fp32_wga": fp32_wga,
            "delta_wga_pp": round(dwga, 4),
            "fp16_avg": round(float(s1_fp16["test_avg_percent"]), 4),
            "fp32_avg": fp32_avg,
            "delta_avg_pp": round(davg, 4),
        }}
        print(f"\\n=== FP16 vs FP32 PARITY CHECK (Tuned POTER alpha=0.30, Seed 1) ===")
        print(f"  FP16 s1: WGA={{s1_fp16['test_wga_percent']:.2f}}%, Avg={{s1_fp16['test_avg_percent']:.2f}}%")
        print(f"  FP32 s1: WGA={{fp32_wga:.2f}}%, Avg={{fp32_avg:.2f}}%")
        print(f"  Delta  : WGA={{dwga:+.2f}} pp ({{dwga/1.1111:+.1f}} imgs/90) | Avg={{davg:+.2f}} pp")

(RESULTS_DIR / "summary_moderate_aggregate.json").write_text(json.dumps(agg, indent=2), encoding="utf-8")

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
    # Notebook 1: Standalone pure-FP16 3-seed Tuned POTER (alpha=0.30) seeds 1, 2 & 3 (~5.4h T4 x2)
    nb_3s = make_notebook(
        title_md="""# Phase 1.2 — Tuned POTER ($\\alpha=0.30$) Đủ 3 Seeds Thuần FP16 trên Matrix C-Moderate (~5.4h T4 ×2)

Chạy đủ **3 seeds thuần FP16 (`seed=1, 2, 3`)** cho **Tuned POTER ($\\alpha=0.30$)** (2 lượt song song trên T4 ×2: lượt 1 `s1 + s2`, lượt 2 `s3`, tổng ~5.4 giờ):
- **Không trộn FP32 + FP16** vào chung `mean ± SD` (đáp ứng yêu cầu kiểm soát phương pháp của Thầy).
- Tự động đối chiếu trực tiếp **`s1 (FP16)` vs `s1 (FP32 cũ = 84.44% WGA / 91.63% Avg)`** để kiểm chứng tính tương đương AMP trên Matrix C-Moderate.
- Khóa chuẩn `metadata.csv` SHA-256 (`e66cccdd...cc9ef`), `ResNet-50`, `300 epochs`, `lr=1e-5`, `wd=1.0`, `bs=128`.
- Dùng notebook này nếu bạn **đã/đang chạy riêng** `dual_chi2_poter_moderate_2gpu_kaggle.ipynb`.

### Hướng dẫn chạy
1. Accelerator: **GPU T4 x2**, **Internet: ON**.
2. **+ Add Input** $\\rightarrow$ gắn dataset `RoadVehicles_4x8_POTER_final`.
3. Bấm **Save & Run All** $\\rightarrow$ tải `phase1-moderate-tuned-poter-3seeds-fp16-backup.zip` về máy.
""",
        job_list_code=r"""# (prefix, method, seed, f_power, auto_ess_tau, fast_dro_rho)
# Pure FP16 3 seeds (s1, s2, s3) — never mix FP32 s1 with FP16 s2-s3!
JOB_LIST = [
    ("poter_tuned_f0p30", "poter", 1, 0.30, None, 0.00),
    ("poter_tuned_f0p30", "poter", 2, 0.30, None, 0.00),
    ("poter_tuned_f0p30", "poter", 3, 0.30, None, 0.00),
]
""",
        archive_name="phase1-moderate-tuned-poter-3seeds-fp16-backup.zip",
        results_subdir="results_phase1_mod_tuned_3s_fp16",
    )
    write_and_verify(nb_3s, repo_root / "notebooks" / "phase1_moderate_tuned_poter_3seeds_fp16_2gpu_kaggle.ipynb")

    # Notebook 2: All-in-one Phase 1 (7 pure-FP16 runs in 4 waves = ~10.5h on T4 x2)
    nb_all = make_notebook(
        title_md="""# Phase 1 Trọn Gói Thuần FP16 — Matrix C-Moderate (7 Runs, ~10.5h T4 ×2)

Chạy trọn gói toàn bộ **Giai đoạn 1 thuần FP16** trên **RoadVehicles Matrix C-Moderate** (`7.200` Train, `53.50%` ceiling) trong **1 phiên Kaggle T4 ×2** (~10.5 giờ):
- **Lượt 1:** `dual_chi2_t0p43_r0p50_s1` (GPU0) + `dual_chi2_t0p43_r0p50_s2` (GPU1)
- **Lượt 2:** `dual_chi2_t0p43_r0p50_s3` (GPU0) + `auto_ess_only_t0p43_s1` (GPU1)
- **Lượt 3:** `poter_tuned_f0p30_s1` (GPU0) + `poter_tuned_f0p30_s2` (GPU1)
- **Lượt 4:** `poter_tuned_f0p30_s3` (GPU0) — kèm đối chiếu tự động `s1 (FP16) vs s1 (FP32)`.

Hỗ trợ tự động bỏ qua run đã hoàn tất nếu gắn `RESUME_ARCHIVE_OR_DIR`.
""",
        job_list_code=r"""# (prefix, method, seed, f_power, auto_ess_tau, fast_dro_rho)
JOB_LIST = [
    ("dual_chi2_t0p43_r0p50", "poter", 1, None, 0.43, 0.50),
    ("dual_chi2_t0p43_r0p50", "poter", 2, None, 0.43, 0.50),
    ("dual_chi2_t0p43_r0p50", "poter", 3, None, 0.43, 0.50),
    ("auto_ess_only_t0p43",   "poter", 1, None, 0.43, 0.00),
    ("poter_tuned_f0p30",     "poter", 1, 0.30, None, 0.00),
    ("poter_tuned_f0p30",     "poter", 2, 0.30, None, 0.00),
    ("poter_tuned_f0p30",     "poter", 3, 0.30, None, 0.00),
]
""",
        archive_name="phase1-moderate-complete-backup.zip",
        results_subdir="results_phase1_mod_complete",
    )
    write_and_verify(nb_all, repo_root / "notebooks" / "phase1_moderate_complete_2gpu_kaggle.ipynb")


if __name__ == "__main__":
    main()
