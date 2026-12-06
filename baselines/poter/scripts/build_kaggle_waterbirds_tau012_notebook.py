"""Build the fast 2-wave (~3.6h on T4 x2) Kaggle notebook verifying Dual-chi^2 POTER
on Waterbirds with M-scaled ESS target (tau=0.12 [3 seeds] + tau=0.18 [seed 1], rho=0.50).

Generates:
  notebooks/dual_chi2_poter_waterbirds_tau012_2gpu_kaggle.ipynb

Exact 4-run schedule across 2x T4 (~3.6 hours total = 2 waves x 1.8h):
  Wave 1 (~1.8h): GPU 0 -> dual_chi2_t0p12_r0p50_s1 | GPU 1 -> dual_chi2_t0p18_r0p50_s1
  Wave 2 (~1.8h): GPU 0 -> dual_chi2_t0p12_r0p50_s2 | GPU 1 -> dual_chi2_t0p12_r0p50_s3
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
    root / "scripts/fast_waterbirds_worker.py",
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
            """# Dual-$\\chi^2$ POTER trên Waterbirds — Kiểm chứng Mốc $\\tau$ Theo Định luật $\\text{ESS}_y / M$ (~3.6h trên T4 ×2)

Dựa trên phát hiện định luật tỷ lệ theo số nền $M$ trong mỗi lớp (Waterbirds $M=2$ có trần ESS cân bằng $50/50 = 19.0\\%$, trong khi RoadVehicles $M=8$ cần $\\tau=0.43$), notebook này chạy kiểm chứng nhanh **đúng 4 runs = 2 lượt song song trên T4 ×2 (~3,6 giờ tổng)**:
- **Lượt 1 (~1,8 giờ):**
  - `GPU 0`: **`Dual-chi2 POTER` (`tau = 0.12, rho = 0.50`) — Seed 1** *(giữ đều cả 2 lớp ở 12% ESS, không để `landbird` sập 4.67% như POTER gốc, `[C]/[A] ≈ 8-9x`)*
  - `GPU 1`: **`Dual-chi2 POTER` (`tau = 0.18, rho = 0.50`) — Seed 1** *(đúng mốc ESS Oracle cân bằng `~19%`)*
- **Lượt 2 (~1,8 giờ):**
  - `GPU 0`: **`Dual-chi2 POTER` (`tau = 0.12, rho = 0.50`) — Seed 2**
  - `GPU 1`: **`Dual-chi2 POTER` (`tau = 0.12, rho = 0.50`) — Seed 3**

### 3 bước chạy trên Kaggle
1. Chọn **Accelerator: GPU T4 x2** và bật **Internet: ON**.
2. **KHÔNG cần Add Input** (Cell 3 tự tải Waterbirds chuẩn từ Stanford NLP + xác thực SHA-256).
3. Bấm **Save & Run All**! *(Mục tiêu chốt bài Rank B: Test WGA chạm **`90.0–91.5%+`** và Test Adj > `93%`!)*
"""
        ),
        md("## 1. Khởi tạo môi trường & Giải nén mã nguồn"),
        code(
            f'''import base64, hashlib, io, json, os, pathlib, queue, shutil, subprocess, sys, tarfile, threading, time, urllib.request, zipfile

IS_KAGGLE = pathlib.Path("/kaggle/working").exists()
POTER_BUNDLE_B64 = "{payload}"

if IS_KAGGLE:
    WORK_ROOT = pathlib.Path("/kaggle/working")
    POTER_ROOT = WORK_ROOT / "poter_repo"
    DATA_DIR = WORK_ROOT / "waterbirds_data"
    FEATURE_DIR = WORK_ROOT / "waterbirds_features"
    RESULTS_DIR = WORK_ROOT / "results_wb_tau012"
    POTER_ROOT.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(base64.b64decode(POTER_BUNDLE_B64)), "r") as zf:
        zf.extractall(POTER_ROOT)
    print(f"Unpacked Dual-chi2 Waterbirds repo -> {{POTER_ROOT}}")
else:
    cwd = pathlib.Path.cwd()
    candidates = [cwd / "baselines" / "poter", cwd.parent / "baselines" / "poter", cwd]
    POTER_ROOT = next((p for p in candidates if (p / "extract_features.py").is_file()), None)
    assert POTER_ROOT is not None
    WORK_ROOT = POTER_ROOT.parents[1] / "outputs" / "wb_tau012_run"
    DATA_DIR = WORK_ROOT / "waterbirds_data"
    FEATURE_DIR = WORK_ROOT / "waterbirds_features"
    RESULTS_DIR = WORK_ROOT / "results_wb_tau012"

for d in (DATA_DIR, FEATURE_DIR, RESULTS_DIR):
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
        md("## 2. Lịch chạy 4 Runs Tối ưu (~3.6 giờ trên T4 ×2)"),
        code(
            r"""# Danh sách job theo đúng thứ tự hàng đợi:
#   Wave 1 (~1.8h): tau=0.12 s1 (GPU0) + tau=0.18 s1 (GPU1)
#   Wave 2 (~1.8h): tau=0.12 s2 (GPU0) + tau=0.12 s3 (GPU1)
# (Nếu chỉ muốn test siêu nhanh 1.8h -> comment 2 dòng Wave 2 lại!)
JOB_LIST = [
    # (prefix, seed, auto_ess_tau, fast_dro_rho)
    ("dual_chi2_t0p12_r0p50", 1, 0.12, 0.50),
    ("dual_chi2_t0p18_r0p50", 1, 0.18, 0.50),
    ("dual_chi2_t0p12_r0p50", 2, 0.12, 0.50),
    ("dual_chi2_t0p12_r0p50", 3, 0.12, 0.50),
]

EPOCHS = 300
LR = 1e-5
WEIGHT_DECAY = 1.0
BATCH_SIZE = 128 if MIN_VRAM_GB >= 12 else 64
EVAL_EVERY = 1
CLIP_CAP = 20.0
REG_SCALE = 0.03
REF_PER_GROUP = "0:0,1:466,2:133,3:0"
REF_SEED = 0
AUGMENT_DATA = True
USE_AMP = True

MAX_SESSION_HOURS = 11.2
NUM_WORKERS_PER_GPU = 2
THREADS_PER_WORKER = max(1, (os.cpu_count() or 4) // max(GPU_COUNT, 1))
RESUME_ARCHIVE_OR_DIR = None
INCLUDE_LAST_CKPTS_IN_ZIP = True

print(f"Scheduled {len(JOB_LIST)} Waterbirds runs across {GPU_COUNT} GPU(s) (~{1.8 * ((len(JOB_LIST)+GPU_COUNT-1)//GPU_COUNT):.1f}h):")
for pfx, s, tau, rho in JOB_LIST:
    print(f"  - {pfx}_s{s}: auto_ess_tau={tau}, fast_dro_rho={rho}")
"""
        ),
        md("## 3. Tải Waterbirds chính thức (Stanford NLP) & Xác thực SHA-256"),
        code(
            r"""WB_URL = "https://downloads.cs.stanford.edu/nlp/data/dro/waterbird_complete95_forest2water2.tar.gz"
WB_SHA256 = "56c51b77f7d17283ac97003d973e9107e8af9ceebffcb0c8be14d024f846f951"

archive_path = WORK_ROOT / "waterbird_complete95_forest2water2.tar.gz"
cub_data_dir = DATA_DIR / "cub" / "data"
WB_DIR = cub_data_dir / "waterbird_complete95_forest2water2"
WB_META = WB_DIR / "metadata.csv"

if not WB_META.is_file():
    if not archive_path.is_file():
        print(f"Downloading Waterbirds (~490 MB)...")
        urllib.request.urlretrieve(WB_URL, archive_path)
    sha = hashlib.sha256(archive_path.read_bytes()).hexdigest()
    assert sha == WB_SHA256, f"SHA mismatch: {sha}"
    cub_data_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive_path, "r:gz") as tar:
        for m in tar.getmembers():
            assert (cub_data_dir / m.name).resolve().is_relative_to(cub_data_dir.resolve())
        tar.extractall(cub_data_dir)
    print(f"Extracted Waterbirds -> {WB_DIR}")

wb_df = pd.read_csv(WB_META)
wb_df["group_id"] = wb_df["y"].astype(int) * 2 + wb_df["place"].astype(int)
print("Split counts:", wb_df["split"].value_counts().sort_index().to_dict())

if RESUME_ARCHIVE_OR_DIR is not None:
    rsrc = pathlib.Path(RESUME_ARCHIVE_OR_DIR)
    if rsrc.is_file() and rsrc.suffix.lower() == ".zip":
        with zipfile.ZipFile(rsrc, "r") as zf:
            zf.extractall(RESULTS_DIR)
    else:
        shutil.copytree(rsrc, RESULTS_DIR, dirs_exist_ok=True)
"""
        ),
        md("## 4. Trích xuất Feature & Chẩn đoán Stage-1 (`tau = 0.10..0.43`)"),
        code(
            r"""try:
    _m = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V1)
except AttributeError:
    _m = torchvision.models.resnet50(pretrained=True)
del _m

FEATURE_CACHE = FEATURE_DIR / "waterbirds_standard.pt"
if not FEATURE_CACHE.exists():
    subprocess.run([
        sys.executable, "-u", "extract_features.py",
        "--dataset", "CUB", "--data_dir", str(DATA_DIR),
        "--ref_per_group", REF_PER_GROUP, "--ref_seed", str(REF_SEED),
        "--output", str(FEATURE_CACHE), "--batch_size", "64", "--gpu", "0",
    ], check=True)

from ot_reweight import compute_auto_ess_weights, compute_ot_potentials, compute_sample_weights
cache = torch.load(FEATURE_CACHE, map_location="cpu", weights_only=False)
f_star = compute_ot_potentials(
    cache["X_train"], cache["y_train"], cache["X_val"], cache["y_val"],
    reg_scale=REG_SCALE, device="cuda:0",
)
tr_wb = wb_df[wb_df["split"] == 0].reset_index(drop=True)
g_tr = tr_wb["group_id"].to_numpy()
roles_tr = np.where((g_tr == 0) | (g_tr == 3), "A", "C")

print("\n=== WATERBIRDS STAGE-1 DIAGNOSTICS (tau=0.10..0.43) ===")
for tau in [0.10, 0.12, 0.15, 0.18, 0.25, 0.43]:
    w, diag = compute_auto_ess_weights(f_star, cache["y_train"], target_ess_ratio=tau, clip_cap=CLIP_CAP)
    ca = float(w[roles_tr == "C"].mean() / w[roles_tr == "A"].mean())
    a0, a1 = diag["per_class"][0]["alpha_equiv"], diag["per_class"][1]["alpha_equiv"]
    g_share_1 = float(w[g_tr == 1].sum() / (w[g_tr == 0].sum() + w[g_tr == 1].sum()))
    g_share_2 = float(w[g_tr == 2].sum() / (w[g_tr == 2].sum() + w[g_tr == 3].sum()))
    print(f"  Auto-ESS tau={tau:.2f} | Global ESS={diag['global_ess_pct']:5.2f}% | alpha_eq=[{a0:.3f}, {a1:.3f}] | [C]/[A]={ca:5.2f}x | C-mass=[g1:{100*g_share_1:4.1f}%, g2:{100*g_share_2:4.1f}%]")
del cache
"""
        ),
        md("## 5. Huấn luyện Song Song T4 ×2 (Wave 1: `tau=0.12 & 0.18 s1` → Wave 2: `tau=0.12 s2 & s3`)"),
        code(
            r"""job_queue = queue.Queue()
pending_count = 0
for prefix, seed, auto_tau, dro_rho in JOB_LIST:
    run_name = f"{prefix}_s{seed}"
    run_dir = RESULTS_DIR / run_name
    if (run_dir / "test_eval.json").is_file():
        print(f"SKIP (already done): {run_name}")
    else:
        job_queue.put({
            "prefix": prefix, "seed": seed, "auto_ess_tau": auto_tau,
            "fast_dro_rho": dro_rho, "run_name": run_name, "run_dir": run_dir,
        })
        pending_count += 1

print(f"\nQueued {pending_count}/{len(JOB_LIST)} Waterbirds runs across {GPU_COUNT} GPU(s)...")

SESSION_T0 = time.monotonic()
print_lock = threading.Lock()
worker_errors = []
completed_jobs = []
WORKER_SCRIPT = POTER_ROOT / "scripts" / "fast_waterbirds_worker.py"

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
            "--method", "poter",
            "--wb-dir", str(WB_DIR),
            "--run-dir", str(job["run_dir"]),
            "--cache", str(FEATURE_CACHE),
            "--auto-ess-tau", str(job["auto_ess_tau"]),
            "--fast-dro-rho", str(job["fast_dro_rho"]),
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

print(f"\nFinished in {(time.monotonic() - SESSION_T0)/60.0:.1f} min ({len(completed_jobs)} newly completed, {len(worker_errors)} failed).")
if worker_errors:
    raise RuntimeError(f"Some jobs failed: {worker_errors}")
"""
        ),
        md("## 6. Tổng hợp Kết quả & Đối chiếu Mốc `90–91%` Rank B"),
        code(
            r"""rows = []
by_key = {}
for p in sorted(RESULTS_DIR.glob("*/test_eval.json")):
    d = json.loads(p.read_text(encoding="utf-8"))
    mkey = p.parent.name.rsplit("_s", 1)[0]
    by_key.setdefault(mkey, []).append(d)
    pg = d["per_group_test_acc_percent"]
    rows.append({
        "Method": mkey, "Seed": d["seed"], "Best Ep": d["best_epoch"],
        "Val WGA": round(d["val_wga_percent"], 2),
        "Test Adj": round(d["test_adj_avg_percent"], 2),
        "Test Avg": round(d["test_avg_percent"], 2),
        "Test WGA": round(d["test_wga_percent"], 2),
        "g0 (L/L)": round(pg[0], 1), "g1 (L/W)": round(pg[1], 1),
        "g2 (W/L)": round(pg[2], 1), "g3 (W/W)": round(pg[3], 1),
        "Min": d.get("runtime_minutes", 0.0),
    })

df_ps = pd.DataFrame(rows)
df_ps.to_csv(RESULTS_DIR / "summary_wb_tau012_per_seed.csv", index=False)
print("=== PER-SEED RESULTS ===")
print(df_ps.to_string(index=False))

def _fmt(v):
    return f"{v[0]:.2f}" if len(v) == 1 else f"{np.mean(v):.2f} +- {np.std(v, ddof=1):.2f}"

agg = {}
print("\n=== AGGREGATE TABLE ===")
for mkey in sorted(by_key):
    runs = by_key[mkey]
    adjs = [d["test_adj_avg_percent"] for d in runs]
    avgs = [d["test_avg_percent"] for d in runs]
    wgas = [d["test_wga_percent"] for d in runs]
    pgs = np.mean([d["per_group_test_acc_percent"] for d in runs], axis=0)
    agg[mkey] = {
        "n_seeds": len(runs),
        "test_adj_mean": round(float(np.mean(adjs)), 4),
        "test_avg_mean": round(float(np.mean(avgs)), 4),
        "test_wga_mean": round(float(np.mean(wgas)), 4),
        "test_wga_sd": round(float(np.std(wgas, ddof=1)), 4) if len(wgas) > 1 else 0.0,
        "mean_per_group": [round(float(x), 4) for x in pgs],
    }
    print(f"  {mkey:24s} (N={len(runs)}) | Adj={_fmt(adjs)} | Avg={_fmt(avgs)} | WGA={_fmt(wgas)} | g0..3={[round(x,1) for x in pgs]}")

(RESULTS_DIR / "summary_wb_tau012_aggregate.json").write_text(json.dumps(agg, indent=2), encoding="utf-8")
print("\nReference: Vanilla POTER (paper) = 90.9 +- 0.3% WGA (Adj ~ 92.6%) | GroupDRO ~ 91.4% | ERM ~ 72.6%")
"""
        ),
        md("## 7. Đóng gói Backup `.zip`"),
        code(
            r"""archive_path = WORK_ROOT / "dual-chi2-waterbirds-tau012-backup.zip"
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
    out_path = repo_root / "notebooks" / "dual_chi2_poter_waterbirds_tau012_2gpu_kaggle.ipynb"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(nb, indent=2, ensure_ascii=False), encoding="utf-8")

    parsed = json.loads(out_path.read_text(encoding="utf-8"))
    code_cells = [c for c in parsed["cells"] if c["cell_type"] == "code"]
    for cell in code_cells:
        ast.parse("".join(cell["source"]))
    with zipfile.ZipFile(io.BytesIO(base64.b64decode(payload)), "r") as zf:
        wk = zf.read("scripts/fast_waterbirds_worker.py").decode("utf-8")
    assert "chi2_fast_dro_loss" in wk
    print(f"Wrote {out_path} ({out_path.stat().st_size / 1024:.1f} KB, {len(code_cells)} code cells verified via AST)")


if __name__ == "__main__":
    main()
