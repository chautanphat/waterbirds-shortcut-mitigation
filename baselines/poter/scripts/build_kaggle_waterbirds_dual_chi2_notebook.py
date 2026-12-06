"""Build the Dual-GPU (T4 x2) Kaggle notebook verifying frozen Dual-chi^2 POTER
(Auto-ESS tau=0.43 + Fast-DRO rho=0.50) on Waterbirds (CUB 2x2 = 4 groups)
with ZERO hyperparameter re-tuning and ZERO manual dataset upload.

Generates:
  notebooks/dual_chi2_poter_waterbirds_2gpu_kaggle.ipynb

Default run plan (6 runs = 3 runs/GPU on Kaggle T4 x2 -> ~5.0-5.5 hours total):
  - Branch A (Proposed Frozen): Dual-chi^2 POTER (Auto-ESS tau=0.43 + Fast-DRO rho=0.50), Seeds 1, 2, 3
  - Branch B (Ablation):        Auto-ESS L1 only (tau=0.43, rho=0.0), Seeds 1, 2, 3
  (Exact 1-to-1 Waterbirds parity: SGD lr=1e-5, wd=1.0, bs=128, 300 epochs, FP16 AMP + uint8 RAM tensors)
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
            """# Dual-$\\chi^2$ POTER trên Waterbirds (4 Nhóm) — Kiểm chứng Độ Ổn định Đa Miền (Kaggle T4 ×2)

Notebook kiểm chứng **chống Adaptive Test Overfitting**: giữ **nguyên xi cặp siêu tham số đã chốt từ RoadVehicles Matrix C-Hard** (`tau = 0.43`, `rho = 0.50`, **KHÔNG dò lại tham số**) và chạy trực tiếp trên **Waterbirds ($2 \\times 2 = 4$ nhóm, 95% shortcut)**:
- **Nhánh A (Đề xuất chính, khóa cứng — 3 seeds):** `Dual-chi2 POTER` (`Auto-ESS tau=0.43` + `Fast-DRO rho=0.50`)
- **Nhánh B (Ablation — 3 seeds):** `Auto-ESS L1 only` (`tau=0.43`, không có `Fast-DRO`)
- *(Tùy chọn 1 dòng trong Cell 2: `fastdro_only_r0p50` hoặc `vanilla_poter_f0p1`)*

### Đặc điểm nổi bật
- **KHÔNG cần gắn Dataset Input trên Kaggle!** Cell 3 tự tải Waterbirds chính thức từ Stanford NLP (~490 MB) và xác thực cứng SHA-256 `56c51b77...f951`.
- **Fast FP16 AMP + Pre-decoded `uint8` RAM tensor:** ~100–110 phút/run (300 epochs) $\\rightarrow$ **~5,0–5,5 giờ** cho cả 6 runs trên **GPU T4 ×2** (xong **Seed 1** cho cả 2 nhánh trước chỉ sau ~1,8 giờ!).
- Báo cáo đầy đủ cả **Adjusted Test Avg** (chuẩn Sagawa et al.), **Unadjusted Test Avg**, **Test WGA**, **4 nhóm riêng biệt** và bảng chẩn đoán Stage-1 `Auto-ESS` trên Waterbirds.

### 3 bước chạy trên Kaggle
1. Bật **Accelerator: GPU T4 x2** và **Internet: ON**.
2. **Không cần Add Input** (tự tải Waterbirds).
3. Bấm **Save & Run All**!
"""
        ),
        md("## 1. Khởi tạo môi trường & Giải nén mã nguồn POTER + Dual-$\\chi^2$ Waterbirds"),
        code(
            f'''import base64, hashlib, io, json, os, pathlib, queue, shutil, subprocess, sys, tarfile, threading, time, urllib.request, zipfile

IS_KAGGLE = pathlib.Path("/kaggle/working").exists()
POTER_BUNDLE_B64 = "{payload}"

if IS_KAGGLE:
    WORK_ROOT = pathlib.Path("/kaggle/working")
    POTER_ROOT = WORK_ROOT / "poter_repo"
    DATA_DIR = WORK_ROOT / "waterbirds_data"
    FEATURE_DIR = WORK_ROOT / "waterbirds_features"
    RESULTS_DIR = WORK_ROOT / "results_waterbirds_dual_chi2"
    POTER_ROOT.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(base64.b64decode(POTER_BUNDLE_B64)), "r") as zf:
        zf.extractall(POTER_ROOT)
    print(f"Unpacked Dual-chi2 Waterbirds repo -> {{POTER_ROOT}}")
else:
    cwd = pathlib.Path.cwd()
    candidates = [cwd / "baselines" / "poter", cwd.parent / "baselines" / "poter", cwd]
    POTER_ROOT = next((p for p in candidates if (p / "extract_features.py").is_file()), None)
    assert POTER_ROOT is not None, f"Could not locate baselines/poter from {{cwd}}"
    WORK_ROOT = POTER_ROOT.parents[1] / "outputs" / "waterbirds_dual_chi2_run"
    DATA_DIR = WORK_ROOT / "waterbirds_data"
    FEATURE_DIR = WORK_ROOT / "waterbirds_features"
    RESULTS_DIR = WORK_ROOT / "results_waterbirds_dual_chi2"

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
        md("## 2. Cấu hình Kiểm chứng Waterbirds (Khóa cứng `tau=0.43, rho=0.50`)"),
        code(
            r"""# ─── CẤU HÌNH KIỂM CHỨNG ĐA MIỀN (KHÔNG DÒ LẠI THAM SỐ!) ───────────────────────
SEEDS = [1, 2, 3]   # Đổi thành [1] nếu muốn kiểm tra siêu nhanh Seed 1 trước (~1.8h)

# Mỗi phần tử: (tên_nhánh, method, f_power, auto_ess_tau, fast_dro_rho)
EXPERIMENTS = [
    ("dual_chi2_t0p43_r0p50", "poter", None, 0.43, 0.50),  # Nhánh A (Chính, khóa cứng từ Matrix C-Hard)
    ("auto_ess_only_t0p43",   "poter", None, 0.43, 0.00),  # Nhánh B (Ablation M1 đơn lẻ trên Waterbirds)
    # Tùy chọn thêm nếu cần:
    # ("fastdro_only_r0p50",  "erm",   None, None, 0.50),
    # ("vanilla_poter_f0p1",  "poter", 0.10, None, 0.00),
]

# Official POTER Waterbirds hyperparameters (100% parity with kaggle_waterbirds.py)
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

print(f"Waterbirds Plan : {len(EXPERIMENTS)} branches x {len(SEEDS)} seeds = {len(EXPERIMENTS)*len(SEEDS)} runs")
for name, m, fp, tau, rho in EXPERIMENTS:
    print(f"  - {name:24s}: method={m}, f_power={fp}, auto_ess_tau={tau}, fast_dro_rho={rho}")
print(f"Hyperparameters : epochs={EPOCHS}, lr={LR}, wd={WEIGHT_DECAY}, bs={BATCH_SIZE}, clip_cap={CLIP_CAP}, amp={USE_AMP}")
print(f"Parallel GPUs   : {GPU_COUNT} (threads/worker={THREADS_PER_WORKER})")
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
        print(f"Downloading Waterbirds from {WB_URL} (~490 MB)...")
        t_dl = time.monotonic()
        urllib.request.urlretrieve(WB_URL, archive_path)
        print(f"Downloaded in {time.monotonic() - t_dl:.1f}s.")
    sha = hashlib.sha256(archive_path.read_bytes()).hexdigest()
    assert sha == WB_SHA256, f"Waterbirds archive SHA-256 mismatch: {sha} != {WB_SHA256}"
    print(f"Verified Waterbirds archive SHA-256: {sha}")
    cub_data_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive_path, "r:gz") as tar:
        for m in tar.getmembers():
            assert (cub_data_dir / m.name).resolve().is_relative_to(cub_data_dir.resolve())
        tar.extractall(cub_data_dir)
    print(f"Extracted Waterbirds -> {WB_DIR}")

assert WB_META.is_file(), f"Missing {WB_META}"
wb_df = pd.read_csv(WB_META)
wb_df["group_id"] = wb_df["y"].astype(int) * 2 + wb_df["place"].astype(int)
print("Waterbirds split counts:", wb_df["split"].value_counts().sort_index().to_dict(), "(0=train 4795, 1=val 1199, 2=test 5794)")
print("Train group counts (g0..g3):", wb_df[wb_df["split"] == 0]["group_id"].value_counts().sort_index().to_dict())

if RESUME_ARCHIVE_OR_DIR is not None:
    rsrc = pathlib.Path(RESUME_ARCHIVE_OR_DIR)
    assert rsrc.exists()
    if rsrc.is_file() and rsrc.suffix.lower() == ".zip":
        with zipfile.ZipFile(rsrc, "r") as zf:
            zf.extractall(RESULTS_DIR)
    else:
        shutil.copytree(rsrc, RESULTS_DIR, dirs_exist_ok=True)
    print("Resume restore complete ->", RESULTS_DIR)
"""
        ),
        md("## 4. Trích xuất Feature ResNet-50 & Chẩn đoán Stage-1 `Auto-ESS` trên Waterbirds"),
        code(
            r"""try:
    _m = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V1)
except AttributeError:
    _m = torchvision.models.resnet50(pretrained=True)
del _m

FEATURE_CACHE = FEATURE_DIR / "waterbirds_standard.pt"
if not FEATURE_CACHE.exists():
    t_feat = time.monotonic()
    cmd = [
        sys.executable, "-u", "extract_features.py",
        "--dataset", "CUB",
        "--data_dir", str(DATA_DIR),
        "--ref_per_group", REF_PER_GROUP,
        "--ref_seed", str(REF_SEED),
        "--output", str(FEATURE_CACHE),
        "--batch_size", "64",
        "--gpu", "0",
    ]
    subprocess.run(cmd, check=True)
    print(f"Feature extraction finished in {time.monotonic() - t_feat:.1f}s -> {FEATURE_CACHE}")

# Stage-1 OT Diagnostics: Vanilla alpha=0.10 vs Auto-ESS L1 (tau in {0.25, 0.35, 0.43})
from ot_reweight import compute_auto_ess_weights, compute_ot_potentials, compute_sample_weights
cache = torch.load(FEATURE_CACHE, map_location="cpu", weights_only=False)
f_star = compute_ot_potentials(
    cache["X_train"], cache["y_train"], cache["X_val"], cache["y_val"],
    reg_scale=REG_SCALE, device="cuda:0",
)
tr_wb = wb_df[wb_df["split"] == 0].reset_index(drop=True)
g_tr = tr_wb["group_id"].to_numpy()
y_tr = tr_wb["y"].to_numpy()
roles_tr = np.where((g_tr == 0) | (g_tr == 3), "A", "C")

stage1_diag = {}
print("\n=== WATERBIRDS STAGE-1 OT DIAGNOSTICS (clip_cap=20.0) ===")
for fp in [0.10, 0.30]:
    w = compute_sample_weights(f_star, cache["y_train"], f_power=fp, clip_cap=CLIP_CAP)
    ess = float((w.sum() ** 2) / (w ** 2).sum())
    ca = float(w[roles_tr == "C"].mean() / w[roles_tr == "A"].mean())
    cls_ess = [round(100.0 * float((w[y_tr == c].sum() ** 2) / (w[y_tr == c] ** 2).sum()) / (y_tr == c).sum(), 2) for c in (0, 1)]
    print(f"  Vanilla alpha={fp:.2f} | Global ESS={100*ess/len(w):5.2f}% | Per-class ESS={cls_ess}% | [C]/[A]={ca:5.2f}x | max_w={w.max():5.2f}")
    stage1_diag[f"vanilla_a{fp:.2f}"] = {"ess_pct": round(100*ess/len(w), 2), "per_class_ess_pct": cls_ess, "ratio_C_A": round(ca, 3), "max_w": round(float(w.max()), 3)}

for tau in [0.25, 0.35, 0.43]:
    w, diag = compute_auto_ess_weights(f_star, cache["y_train"], target_ess_ratio=tau, clip_cap=CLIP_CAP)
    ca = float(w[roles_tr == "C"].mean() / w[roles_tr == "A"].mean())
    a0, a1 = diag["per_class"][0]["alpha_equiv"], diag["per_class"][1]["alpha_equiv"]
    t0, t1 = diag["per_class"][0]["temp_mad"], diag["per_class"][1]["temp_mad"]
    print(f"  Auto-ESS tau={tau:.2f}  | Global ESS={diag['global_ess_pct']:5.2f}% | alpha_eq=[{a0:.3f}, {a1:.3f}] | temp_mad=[{t0:.3f}, {t1:.3f}] | [C]/[A]={ca:5.2f}x | max_w={w.max():5.2f}")
    diag["ratio_C_A"] = round(ca, 3)
    stage1_diag[f"auto_ess_t{tau:.2f}"] = diag

(RESULTS_DIR / "waterbirds_stage1_diagnostics.json").write_text(json.dumps(stage1_diag, indent=2), encoding="utf-8")
del cache
"""
        ),
        md("## 5. Huấn luyện Song Song T4 ×2 trên Waterbirds (`Dual-chi2` vs `Auto-ESS only`)"),
        code(
            r"""jobs = []
for seed in SEEDS:
    for prefix, method, f_power, auto_tau, dro_rho in EXPERIMENTS:
        run_name = f"{prefix}_s{seed}"
        jobs.append({
            "prefix": prefix,
            "method": method,
            "f_power": f_power,
            "auto_ess_tau": auto_tau,
            "fast_dro_rho": dro_rho,
            "seed": seed,
            "run_name": run_name,
            "run_dir": RESULTS_DIR / run_name,
        })

job_queue = queue.Queue()
pending_count = 0
for j in jobs:
    if (j["run_dir"] / "test_eval.json").is_file():
        print(f"SKIP (already done): {j['run_name']}")
    else:
        job_queue.put(j)
        pending_count += 1

print(f"\nQueued {pending_count}/{len(jobs)} Waterbirds runs across {GPU_COUNT} GPU(s)...")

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

        elapsed_h = (time.monotonic() - SESSION_T0) / 3600.0
        remaining_h = MAX_SESSION_HOURS - elapsed_h
        if remaining_h <= 0.15:
            with print_lock:
                print(f"[GPU{gpu_id}] Session budget nearly reached ({elapsed_h:.2f}h); skipping {job['run_name']}", flush=True)
            job_queue.task_done()
            return

        cmd = [
            sys.executable, "-u", str(WORKER_SCRIPT),
            "--method", job["method"],
            "--wb-dir", str(WB_DIR),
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
            elif job["f_power"] is not None:
                cmd += ["--f-power", str(job["f_power"])]
        if job["fast_dro_rho"] is not None and job["fast_dro_rho"] > 0.0:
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

        proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, bufsize=1, env=env,
        )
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

num_workers = min(GPU_COUNT, max(pending_count, 1))
threads = [threading.Thread(target=gpu_worker, args=(g,), daemon=False) for g in range(num_workers)]
for t in threads:
    t.start()
for t in threads:
    t.join()

total_min = (time.monotonic() - SESSION_T0) / 60.0
print(f"\nAll Waterbirds workers finished in {total_min:.1f} min ({len(completed_jobs)} newly completed, {len(worker_errors)} failed).")
if worker_errors:
    raise RuntimeError(f"Some jobs failed: {worker_errors}")
"""
        ),
        md("## 6. Tổng hợp Kết quả Waterbirds (`mean ± SD`), Đối chiếu Paper Gốc & Biểu đồ"),
        code(
            r"""per_seed_rows = []
runs_by_key = {}

for p in sorted(RESULTS_DIR.glob("*/test_eval.json")):
    d = json.loads(p.read_text(encoding="utf-8"))
    mkey = p.parent.name.rsplit("_s", 1)[0]
    runs_by_key.setdefault(mkey, []).append(d)
    pg = d["per_group_test_acc_percent"]
    vdf = pd.read_csv(p.parent / "val.csv") if (p.parent / "val.csv").is_file() else None
    bess = round(float(vdf["dro_batch_ess_pct"].mean()), 1) if (vdf is not None and "dro_batch_ess_pct" in vdf.columns) else 100.0
    per_seed_rows.append({
        "Method": mkey,
        "Seed": d["seed"],
        "Best Ep": d["best_epoch"],
        "Val WGA (%)": round(d["val_wga_percent"], 2),
        "Test Adj Avg (%)": round(d["test_adj_avg_percent"], 2),
        "Test Avg (%)": round(d["test_avg_percent"], 2),
        "Test WGA (%)": round(d["test_wga_percent"], 2),
        "g0 (L/L)": round(pg[0], 2),
        "g1 (L/W)": round(pg[1], 2),
        "g2 (W/L)": round(pg[2], 2),
        "g3 (W/W)": round(pg[3], 2),
        "bESS%": bess,
        "Min": d.get("runtime_minutes", 0.0),
    })

per_seed_df = pd.DataFrame(per_seed_rows)
per_seed_df.to_csv(RESULTS_DIR / "summary_waterbirds_per_seed.csv", index=False)
print("=== WATERBIRDS PER-SEED RESULTS ===")
print(per_seed_df.to_string(index=False))

def _fmt(v):
    return f"{v[0]:.2f}" if len(v) == 1 else f"{np.mean(v):.2f} +- {np.std(v, ddof=1):.2f}"

agg_rows = []
agg_json = {"dataset": "Waterbirds", "methods": {}}
for mkey in sorted(runs_by_key):
    runs = runs_by_key[mkey]
    adjs = [d["test_adj_avg_percent"] for d in runs]
    avgs = [d["test_avg_percent"] for d in runs]
    wgas = [d["test_wga_percent"] for d in runs]
    pgs = np.mean([d["per_group_test_acc_percent"] for d in runs], axis=0)
    agg_rows.append({
        "Method": mkey,
        "N": len(runs),
        "Test Adj Avg (%)": _fmt(adjs),
        "Test Avg (%)": _fmt(avgs),
        "Test WGA (%)": _fmt(wgas),
        "g0 / g1 / g2 / g3": " / ".join(f"{x:.1f}" for x in pgs),
    })
    agg_json["methods"][mkey] = {
        "n_seeds": len(runs),
        "test_adj_avg_mean": round(float(np.mean(adjs)), 4),
        "test_adj_avg_sd": round(float(np.std(adjs, ddof=1)), 4) if len(adjs) > 1 else 0.0,
        "test_avg_mean": round(float(np.mean(avgs)), 4),
        "test_wga_mean": round(float(np.mean(wgas)), 4),
        "test_wga_sd": round(float(np.std(wgas, ddof=1)), 4) if len(wgas) > 1 else 0.0,
        "mean_per_group_test_acc": [round(float(x), 4) for x in pgs],
    }

(RESULTS_DIR / "summary_waterbirds_aggregate.json").write_text(json.dumps(agg_json, indent=2), encoding="utf-8")
print("\n=== WATERBIRDS AGGREGATE TABLE ===")
print(pd.DataFrame(agg_rows).to_string(index=False))
print("\n=== REFERENCE BASELINES ON WATERBIRDS ===")
print("  Plain ERM (Sagawa et al.)     : Test WGA ~ 72.6%")
print("  Vanilla POTER (paper, 3s)     : Test WGA = 90.9 +- 0.3%")
print("  Vanilla POTER (our repro, s1) : Test Adj = 92.57% | Test Avg = 92.01% | Test WGA = 91.04%")
print("  GroupDRO (Oracle)             : Test WGA ~ 91.4%")

# Plot 4-group comparison bars
if agg_json["methods"]:
    fig, ax = plt.subplots(figsize=(8.0, 4.2))
    labels = ["g0: Land/Land [A]", "g1: Land/Water [C]", "g2: Water/Land [C]", "g3: Water/Water [A]", "WGA"]
    x = np.arange(len(labels))
    keys = sorted(agg_json["methods"].keys())
    width = 0.7 / max(len(keys), 1)
    for i, k in enumerate(keys):
        vals = list(agg_json["methods"][k]["mean_per_group_test_acc"]) + [agg_json["methods"][k]["test_wga_mean"]]
        bars = ax.bar(x + (i - (len(keys)-1)/2) * width, vals, width, label=k)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width()/2, v + 0.5, f"{v:.1f}", ha="center", va="bottom", fontsize=8)
    ax.axhline(90.9, color="green", linestyle="--", linewidth=1.2, label="POTER paper WGA (90.9%)")
    ax.set_ylim(75, 101)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("Test Accuracy (%)")
    ax.set_title("Waterbirds Verification (Frozen tau=0.43, rho=0.50 — Zero Re-tuning)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "waterbirds_dual_chi2_bars.png", dpi=180)
    plt.close(fig)
"""
        ),
        md("## 7. Đóng gói Backup Archive (`.zip`)"),
        code(
            r"""archive_path = WORK_ROOT / "dual-chi2-poter-waterbirds-backup.zip"
with zipfile.ZipFile(archive_path, "w", zipfile.ZIP_DEFLATED) as zf:
    for p in sorted(RESULTS_DIR.rglob("*")):
        if not p.is_file():
            continue
        if (not INCLUDE_LAST_CKPTS_IN_ZIP) and p.name == "last_training.pt":
            continue
        zf.write(p, p.relative_to(RESULTS_DIR).as_posix())

print(f"Archive ready: {archive_path} ({archive_path.stat().st_size / 1e6:.2f} MB)")
print("Done! Download this .zip from Kaggle Output tab.")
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
    out_path = repo_root / "notebooks" / "dual_chi2_poter_waterbirds_2gpu_kaggle.ipynb"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(nb, indent=2, ensure_ascii=False), encoding="utf-8")

    parsed = json.loads(out_path.read_text(encoding="utf-8"))
    code_cells = [c for c in parsed["cells"] if c["cell_type"] == "code"]
    for cell in code_cells:
        ast.parse("".join(cell["source"]))
    with zipfile.ZipFile(io.BytesIO(base64.b64decode(payload)), "r") as zf:
        bundled = sorted(zf.namelist())
        wk_src = zf.read("scripts/fast_waterbirds_worker.py").decode("utf-8")
        ot_src = zf.read("ot_reweight.py").decode("utf-8")
    assert "chi2_fast_dro_loss" in wk_src
    assert "compute_auto_ess_weights" in ot_src
    print(f"Wrote {out_path} ({out_path.stat().st_size / 1024:.1f} KB, {len(code_cells)} code cells verified via AST)")
    print(f"Embedded {len(bundled)} files (verified fast_waterbirds_worker.py + Auto-ESS + Fast-DRO).")


if __name__ == "__main__":
    main()
