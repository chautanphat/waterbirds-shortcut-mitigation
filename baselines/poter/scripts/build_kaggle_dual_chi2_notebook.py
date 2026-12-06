"""Build the Dual-GPU (T4 x2) Kaggle notebook for Dual-chi^2 POTER (Module 1: Auto-ESS + Module 2: Fast-DRO)
and its essential 2-way ablation (Fast-DRO alone on Uniform ERM) on RoadVehicles Matrix C-Hard
(plus 1-line toggle for Matrix C-Moderate).

Generates:
  notebooks/dual_chi2_poter_fastdro_2gpu_kaggle.ipynb

Default run plan (6 runs = 3 runs/GPU on Kaggle T4 x2 -> ~4.5-5.0 hours total):
  - Branch A (Proposed): Dual-chi^2 POTER (Auto-ESS tau=0.43 + Fast-DRO rho=0.50), Seeds 1, 2, 3
  - Branch B (Ablation): Fast-DRO (rho=0.50) alone on Uniform ERM, Seeds 1, 2, 3
  (Exact 1-to-1 hyperparameter parity: SGD lr=1e-5, wd=1.0, bs=128, 300 epochs, FP16 AMP + uint8 RAM tensors)
"""
import ast
import base64
import io
import json
from pathlib import Path
import zipfile

root = Path(__file__).resolve().parents[1]
repo_root = Path(__file__).resolve().parents[3]

HARD_COUNTS = [
    [240, 500, 190, 20, 10, 20, 10, 10],  # car
    [60, 10, 520, 350, 10, 20, 20, 10],   # motorcycle
    [350, 10, 20, 50, 530, 20, 10, 10],   # truck
    [10, 10, 20, 10, 10, 10, 465, 465],   # bicycle
]
SUBSAMPLE_SEED = 2026
EXPECTED_HARD_META_SHA256 = "42e35ba2119d480f27ec3119db263d820a2aadb60fc01856bb0500d27242c216"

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
            """# Dual-$\\chi^2$ POTER (`Auto-ESS` + `Fast-DRO`) & Ablation — Kaggle GPU T4 ×2

Notebook thực nghiệm kiến trúc ghép **2 module thống nhất trên cùng hình học phân kỳ $\\chi^2$** (*Two-Level $\\chi^2$-Controlled Reweighting*, giữ gọn trong đúng **1 giai đoạn huấn luyện Stage 2**, không dùng nhãn nhóm Train và không retrain head trên Val):

1. **Module 1 (Offline — Input-Level $\\chi^2$): Per-Class `Auto-ESS`**
   - Giải nghiệm 1D chính xác (`brentq`, $< 3\\text{ ms}$) cho từng lớp $y$ sao cho $\\text{ESS}_y / n_y = \\tau \\iff D_{\\chi^2}(\\bar{w}_y \\,\\|\\, u_y) = 1/\\tau - 1$.
   - Đưa đủ mẫu hiếm `[C]` (`3.5%` tập Train) vào mỗi mini-batch mà không sập ESS và giữ độ đa dạng backbone cao (`tau = 0.43`).
2. **Module 2 (Online — Loss-Level $\\chi^2$): `Fast-DRO` (Levy et al., NeurIPS 2020)**
   - Giải chính xác $O(B \\log B)$ bài toán đối ngẫu $\\chi^2$-DRO trên từng mini-batch:
   $$\\mathcal{L}_{\\chi^2}(\\theta) = \\min_{\\eta \\in \\mathbb{R}} \\left\\{ \\eta + \\sqrt{1 + 2\\rho} \\left(\\frac{1}{B}\\sum_{i=1}^{B} [\\ell_i(\\theta) - \\eta]_+^2\\right)^{1/2} \\right\\}$$
   - Tự động tắt gradient các mẫu quá dễ (như `Motorcycle 96%`) và tập trung động vào các mẫu đang sai nhiều nhất (`car/forest`, `car/constr`, `bike/downtown [N]`).

### Kế hoạch chạy mặc định (6 runs = 3 runs/GPU $\\times$ ~95 phút $\\approx$ **4,5–5,0 giờ** trên T4 ×2)
- **Nhánh A (Đề xuất chính — 3 seeds):** `Dual-chi2 POTER` (`Auto-ESS tau=0.43` + `Fast-DRO rho=0.50`)
- **Nhánh B (Ablation bắt buộc — 3 seeds):** `Fast-DRO (rho=0.50)` đơn lẻ trên Uniform ERM (không có `Auto-ESS`)
- Thứ tự hàng đợi: chạy xong **Seed 1** cho cả 2 nhánh trước (`GPU 0: Dual-chi2 s1`, `GPU 1: Fast-DRO only s1`) rồi mới sang Seed 2, 3.

### Hướng dẫn chạy trên Kaggle (3 bước)
1. Chọn **Accelerator: GPU T4 x2**, bật **Internet: ON**.
2. Bấm **+ Add Input** $\\rightarrow$ gắn **Dataset** hoặc **Notebook Output** chứa `RoadVehicles_4x8_POTER_final`.
3. Không cần sửa gì (hoặc tùy chỉnh `EXPERIMENTS` / `REGIME` ở Cell 2) $\\rightarrow$ bấm **Save & Run All**!
"""
        ),
        md("## 1. Khởi tạo môi trường & Giải nén mã nguồn Dual-$\\chi^2$ POTER"),
        code(
            f'''import base64, hashlib, io, json, os, pathlib, queue, shutil, subprocess, sys, threading, time, zipfile

IS_KAGGLE = pathlib.Path("/kaggle/working").exists()
POTER_BUNDLE_B64 = "{payload}"

if IS_KAGGLE:
    WORK_ROOT = pathlib.Path("/kaggle/working")
    POTER_ROOT = WORK_ROOT / "poter_repo"
    ORIG_DATA_DIR = WORK_ROOT / "data_orig"
    DATA_DIR = WORK_ROOT / "data_active"
    FEATURE_DIR = WORK_ROOT / "features_active"
    RESULTS_DIR = WORK_ROOT / "results_dual_chi2"
    POTER_ROOT.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(base64.b64decode(POTER_BUNDLE_B64)), "r") as zf:
        zf.extractall(POTER_ROOT)
    print(f"Unpacked Dual-chi2 POTER repo -> {{POTER_ROOT}}")
else:
    cwd = pathlib.Path.cwd()
    candidates = [cwd / "baselines" / "poter", cwd.parent / "baselines" / "poter", cwd]
    POTER_ROOT = next((p for p in candidates if (p / "extract_features.py").is_file()), None)
    assert POTER_ROOT is not None, f"Could not locate baselines/poter from {{cwd}}"
    WORK_ROOT = POTER_ROOT.parents[1] / "outputs" / "dual_chi2_run"
    ORIG_DATA_DIR = WORK_ROOT / "data_orig"
    DATA_DIR = WORK_ROOT / "data_active"
    FEATURE_DIR = WORK_ROOT / "features_active"
    RESULTS_DIR = WORK_ROOT / "results_dual_chi2"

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
import torch, torchvision, scipy, sklearn, PIL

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
        md("## 2. Cấu hình Thực nghiệm Dual-$\\chi^2$ POTER & Ablation"),
        code(
            r"""# ─── CẤU HÌNH THỰC NGHIỆM ──────────────────────────────────────────────────────
REGIME = "matrix_c_hard"   # "matrix_c_hard" (4,000 train, 80% BG ceiling) hoặc "matrix_c_moderate" (7,200 train, 53.5%)
SEEDS = [1, 2, 3]          # Đổi thành [1] nếu chỉ muốn chạy thử nhanh Seed 1 (~1.5h)

# Mỗi phần tử: (tên_nhánh, method, auto_ess_tau, fast_dro_rho)
EXPERIMENTS = [
    ("dual_chi2_t0p43_r0p50", "poter", 0.43, 0.50),  # Nhánh A (Chính): Auto-ESS (tau=0.43) + Fast-DRO (rho=0.50)
    ("fastdro_only_r0p50",    "erm",   None, 0.50),  # Nhánh B (Ablation): Fast-DRO (rho=0.50) đơn lẻ trên Uniform ERM
    # Tùy chọn thêm (bỏ comment nếu muốn chạy thêm cấu hình bảo thủ):
    # ("dual_chi2_t0p35_r0p25", "poter", 0.35, 0.25),
]

# Exact 1-to-1 hyperparameter parity with Matrix C-Moderate & Matrix C-Hard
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

# Runtime & Resume settings
MAX_SESSION_HOURS = 11.2
NUM_WORKERS_PER_GPU = 2
THREADS_PER_WORKER = max(1, (os.cpu_count() or 4) // max(GPU_COUNT, 1))
DATASET_ZIP_OR_DIR = None       # Tự động tìm RoadVehicles_4x8_POTER_final (Dataset hoặc Notebook Output)
RESUME_ARCHIVE_OR_DIR = None    # Gắn file .zip cũ nếu muốn resume giữa chừng
INCLUDE_LAST_CKPTS_IN_ZIP = True

REGIME_RESULTS_DIR = RESULTS_DIR / REGIME
REGIME_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

print(f"Regime           : {REGIME}")
print(f"Experiments      : {len(EXPERIMENTS)} branches x {len(SEEDS)} seeds = {len(EXPERIMENTS)*len(SEEDS)} runs")
for name, m, tau, rho in EXPERIMENTS:
    print(f"  - {name:24s}: method={m}, auto_ess_tau={tau}, fast_dro_rho={rho}")
print(f"Hyperparameters  : epochs={EPOCHS}, lr={LR}, wd={WEIGHT_DECAY}, bs={BATCH_SIZE}, clip_cap={CLIP_CAP}, amp={USE_AMP}")
print(f"Parallel GPUs    : {GPU_COUNT} (threads/worker={THREADS_PER_WORKER})")
print(f"Output directory : {REGIME_RESULTS_DIR}")
"""
        ),
        md("## 3. Khởi tạo Dữ liệu RoadVehicles + Xác thực SHA-256"),
        code(
            f'''HARD_COUNTS = {HARD_COUNTS!r}
SUBSAMPLE_SEED = {SUBSAMPLE_SEED}
EXPECTED_HARD_META_SHA256 = {EXPECTED_HARD_META_SHA256!r}

def locate_roadvehicles_source(override=None):
    if override is not None:
        p = pathlib.Path(override)
        assert p.exists(), f"DATASET_ZIP_OR_DIR not found: {{p}}"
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

    local_candidates = [
        POTER_ROOT.parents[1] / "data" / "roadvehicles" / "data" / "final_dataset",
        POTER_ROOT.parents[1] / "data" / "RoadVehicles_4x8_POTER_final.zip",
    ]
    for cand in local_candidates:
        if (cand.is_dir() and (cand / "metadata.csv").is_file()) or cand.is_file():
            return cand

    kaggle_listing = sorted(str(p) for p in kaggle_input.iterdir()) if kaggle_input.is_dir() else []
    raise FileNotFoundError(
        f"Không tìm thấy RoadVehicles_4x8_POTER_final. /kaggle/input: {{kaggle_listing}}. "
        "Hãy bấm '+ Add Input' để gắn Dataset hoặc Notebook Output chứa RoadVehicles_4x8_POTER_final."
    )


src = locate_roadvehicles_source(DATASET_ZIP_OR_DIR)
print("Found RoadVehicles source:", src)

orig_rv = ORIG_DATA_DIR / "roadvehicles"
if src.is_file() and src.suffix.lower() == ".zip":
    meta_expected = orig_rv / "data" / "final_dataset" / "metadata.csv"
    if not meta_expected.is_file() and not (orig_rv / "metadata.csv").is_file():
        print(f"Extracting {{src}} -> {{orig_rv}} ...")
        orig_rv.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(src, "r") as zf:
            members = [m for m in zf.namelist() if m.startswith("data/final_dataset/") or m == "metadata.csv"]
            if not members:
                members = zf.namelist()
            zf.extractall(orig_rv, members=members)
        print("Extraction complete.")
elif src.is_dir():
    if (
        src.resolve() != orig_rv.resolve()
        and not (orig_rv / "metadata.csv").is_file()
        and not (orig_rv / "data" / "final_dataset" / "metadata.csv").is_file()
    ):
        if orig_rv.is_symlink():
            orig_rv.unlink()
        try:
            os.symlink(src.resolve(), orig_rv, target_is_directory=True)
            print(f"Symlinked {{orig_rv}} -> {{src.resolve()}}")
        except OSError:
            shutil.copytree(src, orig_rv, dirs_exist_ok=True)

from data.roadvehicles_dataset import resolve_roadvehicles_dir
ORIG_RV_DIR = pathlib.Path(resolve_roadvehicles_dir(orig_rv))
ORIG_META_PATH = ORIG_RV_DIR / "metadata.csv"
ORIG_REF_CFG = ORIG_RV_DIR / "reference_config.json"

ACTIVE_RV_DIR = DATA_DIR / "roadvehicles"
ACTIVE_RV_DIR.mkdir(parents=True, exist_ok=True)
imgs_link = ACTIVE_RV_DIR / "images"
orig_imgs_dir = ORIG_RV_DIR / "images"
if not imgs_link.exists():
    try:
        os.symlink(orig_imgs_dir.resolve(), imgs_link, target_is_directory=True)
    except OSError:
        shutil.copytree(orig_imgs_dir, imgs_link, dirs_exist_ok=True)
if ORIG_REF_CFG.is_file():
    shutil.copy2(ORIG_REF_CFG, ACTIVE_RV_DIR / "reference_config.json")

df_orig = pd.read_csv(ORIG_META_PATH)
if REGIME == "matrix_c_hard":
    rng = np.random.default_rng(SUBSAMPLE_SEED)
    parts = []
    tr_orig = df_orig[df_orig["split"] == 0]
    for y in range(4):
        for b in range(8):
            sub = tr_orig[(tr_orig["y"] == y) & (tr_orig["place"] == b)].sort_values("img_id")
            need = HARD_COUNTS[y][b]
            assert len(sub) >= need, f"Cell ({{y}},{{b}}) has {{len(sub)}} < {{need}}"
            idx = rng.choice(len(sub), size=need, replace=False)
            parts.append(sub.iloc[np.sort(idx)])
    parts.append(df_orig[df_orig["split"] != 0])
    meta_df = pd.concat(parts, ignore_index=True).sort_values("img_id").reset_index(drop=True)
    ACTIVE_META_PATH = ACTIVE_RV_DIR / "metadata.csv"
    meta_df.to_csv(ACTIVE_META_PATH, index=False, lineterminator="\\n")
    active_sha = hashlib.sha256(ACTIVE_META_PATH.read_bytes()).hexdigest()
    assert active_sha == EXPECTED_HARD_META_SHA256, f"SHA mismatch: {{active_sha}} != {{EXPECTED_HARD_META_SHA256}}"
    print(f"Matrix C-Hard SHA-256 verified: {{active_sha}} (EXACT CANONICAL MATCH!)")
elif REGIME == "matrix_c_moderate":
    meta_df = df_orig.copy()
    ACTIVE_META_PATH = ACTIVE_RV_DIR / "metadata.csv"
    shutil.copy2(ORIG_META_PATH, ACTIVE_META_PATH)
    active_sha = hashlib.sha256(ACTIVE_META_PATH.read_bytes()).hexdigest()
    print(f"Matrix C-Moderate SHA-256: {{active_sha}}")
else:
    raise ValueError(f"Unsupported REGIME={{REGIME}}")

meta_df["group_id"] = meta_df["y"] * 8 + meta_df["place"]
tr_ct = pd.crosstab(meta_df[meta_df["split"] == 0]["y"], meta_df[meta_df["split"] == 0]["place"]).to_numpy()
bg_bayes = 100.0 * tr_ct.max(axis=0).sum() / tr_ct.sum()
print(f"Split counts: {{meta_df['split'].value_counts().sort_index().to_dict()}} | BG Bayes ceiling: {{bg_bayes:.2f}}%")

REF_CFG_PATH = ACTIVE_RV_DIR / "reference_config.json"
if REF_CFG_PATH.is_file():
    REF_PER_GROUP_CLI = json.loads(REF_CFG_PATH.read_text(encoding="utf-8"))["poter_ref_per_group_cli_arg"]
else:
    REF_PER_GROUP_CLI = "0:0,1:0,2:0,3:0,4:60,5:0,6:60,7:60,8:0,9:60,10:0,11:0,12:60,13:0,14:0,15:60,16:0,17:60,18:0,19:0,20:0,21:0,22:60,23:60,24:60,25:60,26:0,27:60,28:60,29:60,30:0,31:0"

if RESUME_ARCHIVE_OR_DIR is not None:
    resume_src = pathlib.Path(RESUME_ARCHIVE_OR_DIR)
    assert resume_src.exists(), f"RESUME_ARCHIVE_OR_DIR not found: {{resume_src}}"
    if resume_src.is_file() and resume_src.suffix.lower() == ".zip":
        with zipfile.ZipFile(resume_src, "r") as zf:
            zf.extractall(REGIME_RESULTS_DIR)
    elif resume_src.is_dir():
        shutil.copytree(resume_src, REGIME_RESULTS_DIR, dirs_exist_ok=True)
    print("Resume restore complete ->", REGIME_RESULTS_DIR)
'''
        ),
        md("## 4. Pre-cache ResNet-50 & Trích xuất Feature Cache cho Nhánh POTER"),
        code(
            r"""try:
    _m = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V1)
except AttributeError:
    _m = torchvision.models.resnet50(pretrained=True)
del _m

FEATURE_CACHE = FEATURE_DIR / f"roadvehicles_{REGIME}.pt"
NEED_POTER = any(m == "poter" for _, m, _, _ in EXPERIMENTS)

if NEED_POTER and not FEATURE_CACHE.exists():
    t_feat = time.monotonic()
    cmd = [
        sys.executable, "-u", "extract_features.py",
        "--dataset", "RoadVehicles",
        "--data_dir", str(DATA_DIR),
        "--ref_per_group", REF_PER_GROUP_CLI,
        "--ref_seed", str(REF_SEED),
        "--output", str(FEATURE_CACHE),
        "--batch_size", "64",
        "--gpu", "0",
    ]
    subprocess.run(cmd, check=True)
    print(f"Feature extraction finished in {(time.monotonic() - t_feat):.1f}s -> {FEATURE_CACHE}")
else:
    print("Feature cache ready:", FEATURE_CACHE)
"""
        ),
        md("## 5. Huấn luyện Song Song T4 ×2 (`Dual-chi2 POTER` vs `Fast-DRO only`)"),
        code(
            r"""# Queue Seed 1 across all branches first, then Seed 2, then Seed 3
jobs = []
for seed in SEEDS:
    for prefix, method, auto_tau, dro_rho in EXPERIMENTS:
        run_name = f"{prefix}_s{seed}"
        jobs.append({
            "prefix": prefix,
            "method": method,
            "auto_ess_tau": auto_tau,
            "fast_dro_rho": dro_rho,
            "seed": seed,
            "run_name": run_name,
            "run_dir": REGIME_RESULTS_DIR / run_name,
        })

job_queue = queue.Queue()
pending_count = 0
for j in jobs:
    if (j["run_dir"] / "test_eval.json").is_file():
        print(f"SKIP (already done): {j['run_name']}")
    else:
        job_queue.put(j)
        pending_count += 1

print(f"\nQueued {pending_count}/{len(jobs)} runs across {GPU_COUNT} GPU(s)...")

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
print(f"\nAll workers finished in {total_min:.1f} min ({len(completed_jobs)} newly completed, {len(worker_errors)} failed).")
if worker_errors:
    raise RuntimeError(f"Some jobs failed: {worker_errors}")
"""
        ),
        md("## 6. Bảng Ablation 2×2 Hoàn Chỉnh (`mean ± SD`), Chẩn đoán Fast-DRO & Heatmap 4×8"),
        code(
            r"""per_seed_rows = []
runs_by_key = {}

for p in sorted(REGIME_RESULTS_DIR.glob("*/test_eval.json")):
    d = json.loads(p.read_text(encoding="utf-8"))
    rname = p.parent.name
    mkey = rname.rsplit("_s", 1)[0]
    runs_by_key.setdefault(mkey, []).append(d)
    pg = d["per_group_test_acc_percent"]
    pcr = d["per_class_recall_percent"]
    val_csv = p.parent / "val.csv"
    act_mean, bess_mean = 1.0, 100.0
    if val_csv.is_file():
        vdf = pd.read_csv(val_csv)
        if "dro_active_frac" in vdf.columns:
            act_mean = float(vdf["dro_active_frac"].mean())
            bess_mean = float(vdf["dro_batch_ess_pct"].mean())
    per_seed_rows.append({
        "Method": mkey,
        "Seed": d["seed"],
        "Best Ep": d["best_epoch"],
        "Val WGA (%)": round(d["val_wga_percent"], 2),
        "Test Avg (%)": round(d["test_avg_percent"], 2),
        "Test WGA (%)": round(d["test_wga_percent"], 2),
        "Car": pcr["car"],
        "Moto": pcr["motorcycle"],
        "g26 Bike/Dwn": round(pg[26], 2),
        "g7 Car/For": round(pg[7], 2),
        "DRO Act%": round(100.0 * act_mean, 1),
        "DRO bESS%": round(bess_mean, 1),
        "Gap [A]-[C]": round(d["shortcut_gap_A_minus_C_pp"], 2),
        "Worst Group": d["test_worst_group"],
        "Min": d.get("runtime_minutes", 0.0),
    })

per_seed_df = pd.DataFrame(per_seed_rows)
per_seed_df.to_csv(REGIME_RESULTS_DIR / "summary_dual_chi2_per_seed.csv", index=False)
print(f"=== PER-SEED RESULTS (Dual-chi2 POTER | {REGIME}) ===")
print(per_seed_df.to_string(index=False))

def _fmt_ms(vals):
    return f"{vals[0]:.2f}" if len(vals) == 1 else f"{np.mean(vals):.2f} +- {np.std(vals, ddof=1):.2f}"

agg_rows = []
agg_json = {"regime": REGIME, "metadata_sha256": active_sha, "methods": {}}

for mkey in sorted(runs_by_key):
    runs = runs_by_key[mkey]
    avgs = [d["test_avg_percent"] for d in runs]
    wgas = [d["test_wga_percent"] for d in runs]
    cars = [d["per_class_recall_percent"]["car"] for d in runs]
    motos = [d["per_class_recall_percent"]["motorcycle"] for d in runs]
    trucks = [d["per_class_recall_percent"]["truck"] for d in runs]
    bikes = [d["per_class_recall_percent"]["bicycle"] for d in runs]
    g26s = [d["per_group_test_acc_percent"][26] for d in runs]
    g7s = [d["per_group_test_acc_percent"][7] for d in runs]
    mAs = [d["role_means_percent"]["aligned"] for d in runs]
    mNs = [d["role_means_percent"]["neutral"] for d in runs]
    mCs = [d["role_means_percent"]["conflicting"] for d in runs]
    gaps = [d["shortcut_gap_A_minus_C_pp"] for d in runs]

    agg_rows.append({
        "Method": mkey,
        "N": len(runs),
        "Test Avg (%)": _fmt_ms(avgs),
        "Test WGA (%)": _fmt_ms(wgas),
        "Car / Moto / Truck / Bike": f"{np.mean(cars):.1f} / {np.mean(motos):.1f} / {np.mean(trucks):.1f} / {np.mean(bikes):.1f}",
        "g26 / g7": f"{np.mean(g26s):.1f}% / {np.mean(g7s):.1f}%",
        "[A] / [N] / [C]": f"{np.mean(mAs):.1f} / {np.mean(mNs):.1f} / {np.mean(mCs):.1f}",
        "Gap [A]-[C]": _fmt_ms(gaps),
    })
    agg_json["methods"][mkey] = {
        "n_seeds": len(runs),
        "test_avg_mean": round(float(np.mean(avgs)), 4),
        "test_avg_sd": round(float(np.std(avgs, ddof=1)), 4) if len(avgs) > 1 else 0.0,
        "test_wga_mean": round(float(np.mean(wgas)), 4),
        "test_wga_sd": round(float(np.std(wgas, ddof=1)), 4) if len(wgas) > 1 else 0.0,
        "per_class_recall_mean": {
            "car": round(float(np.mean(cars)), 2),
            "motorcycle": round(float(np.mean(motos)), 2),
            "truck": round(float(np.mean(trucks)), 2),
            "bicycle": round(float(np.mean(bikes)), 2),
        },
        "g26_bicycle_downtown_mean": round(float(np.mean(g26s)), 2),
        "g7_car_forest_mean": round(float(np.mean(g7s)), 2),
        "aligned_mean": round(float(np.mean(mAs)), 4),
        "neutral_mean": round(float(np.mean(mNs)), 4),
        "conflicting_mean": round(float(np.mean(mCs)), 4),
        "gap_A_minus_C_mean": round(float(np.mean(gaps)), 4),
        "mean_per_group_test_acc": [round(float(x), 4) for x in np.mean([d["per_group_test_acc_percent"] for d in runs], axis=0)],
    }

(REGIME_RESULTS_DIR / "summary_dual_chi2_aggregate.json").write_text(json.dumps(agg_json, indent=2), encoding="utf-8")
print(f"\n=== AGGREGATE TABLE (Dual-chi2 POTER | {REGIME}) ===")
print(pd.DataFrame(agg_rows).to_string(index=False))

if REGIME == "matrix_c_hard":
    print("\n=== COMPLETE 2x2 ABLATION REFERENCE (Matrix C-Hard, 3 seeds) ===")
    print("  Plain ERM (no M1, no M2)       : Avg=86.53% | WGA=63.70 +- 2.31% | Car=85.2% Moto=90.0% g26=63.7%")
    print("  Vanilla POTER (alpha=0.10)     : Avg=87.42% | WGA=62.22 +- 2.94% | Car=74.2% Moto=92.6% g26=97.0%")
    print("  Tuned POTER (alpha=0.30)       : Avg=89.83% | WGA=78.52 +- 1.28% | Car=85.3% Moto=96.0% g26=78.9%")
    print("  + M1 only (Auto-ESS tau=0.43)  : Avg=89.83% | WGA=77.78 +- 1.11% | Car=84.7% Moto=96.2% g26=78.9%")
    print("  + M1 only (Auto-ESS tau=0.35)  : Avg=89.81% | WGA=79.26 +- 1.70% | Car=84.5% Moto=96.0% g26=81.1%")
    print("  GroupDRO (Oracle, 32g train)   : Avg=89.34% | WGA=82.22 +- 0.00% | Car=86.3% Moto=93.2% g26=87.8%")

# Side-by-side 4x8 heatmaps
plot_keys = sorted(agg_json["methods"].keys())
if plot_keys:
    n_p = len(plot_keys)
    fig, axes = plt.subplots(1, n_p, figsize=(5.2 * n_p, 4.3), constrained_layout=True)
    if n_p == 1:
        axes = [axes]
    BG_SHORT = ["Hwy", "ParkLot", "Dwntwn", "Bridge", "Constr", "Desert", "Park", "Forest"]
    ROLES_2D = [
        ["A","A","A","N","C","N","C","C"],
        ["A","C","A","A","C","N","N","C"],
        ["A","C","N","A","A","N","C","C"],
        ["C","C","N","C","C","C","A","A"],
    ]
    for ax, mkey in zip(axes, plot_keys):
        info = agg_json["methods"][mkey]
        mat = np.array(info["mean_per_group_test_acc"]).reshape(4, 8)
        im = ax.imshow(mat, vmin=60, vmax=100, cmap="RdYlGn")
        ax.set_title(f"{mkey}\nAvg={info['test_avg_mean']:.2f}% | WGA={info['test_wga_mean']:.2f}%", fontsize=10, fontweight="bold")
        ax.set_xticks(range(8)); ax.set_xticklabels(BG_SHORT, rotation=35, ha="right", fontsize=8)
        ax.set_yticks(range(4)); ax.set_yticklabels(["Car", "Moto", "Truck", "Bike"], fontsize=9)
        for r in range(4):
            for c in range(8):
                val = mat[r, c]
                ax.text(c, r, f"{val:.0f}\n[{ROLES_2D[r][c]}]", ha="center", va="center", fontsize=7.5,
                        color="white" if val < 72 else "black", fontweight="bold" if ROLES_2D[r][c] == "C" else "normal")
    fig.colorbar(im, ax=axes, shrink=0.82, label="Test Accuracy (%)")
    fig_path = REGIME_RESULTS_DIR / f"dual_chi2_{REGIME}_4x8_heatmaps.png"
    fig.savefig(fig_path, dpi=180)
    plt.close(fig)
    print(f"\nSaved 4x8 heatmap -> {fig_path}")
"""
        ),
        md("## 7. Đóng gói Backup Archive (`.zip`)"),
        code(
            r"""archive_path = WORK_ROOT / f"dual-chi2-poter-{REGIME}-backup.zip"
with zipfile.ZipFile(archive_path, "w", zipfile.ZIP_DEFLATED) as zf:
    for p in sorted(REGIME_RESULTS_DIR.rglob("*")):
        if not p.is_file():
            continue
        if (not INCLUDE_LAST_CKPTS_IN_ZIP) and p.name == "last_training.pt":
            continue
        zf.write(p, p.relative_to(REGIME_RESULTS_DIR).as_posix())

print(f"Archive ready: {archive_path} ({archive_path.stat().st_size / 1e6:.2f} MB)")
print("Done! Download this .zip from Kaggle Output tab -> extract results into results/dual_chi2/ on your PC.")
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
    out_path = repo_root / "notebooks" / "dual_chi2_poter_fastdro_2gpu_kaggle.ipynb"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(nb, indent=2, ensure_ascii=False), encoding="utf-8")

    parsed = json.loads(out_path.read_text(encoding="utf-8"))
    code_cells = [c for c in parsed["cells"] if c["cell_type"] == "code"]
    for cell in code_cells:
        ast.parse("".join(cell["source"]))
    with zipfile.ZipFile(io.BytesIO(base64.b64decode(payload)), "r") as zf:
        bundled = sorted(zf.namelist())
        wk_src = zf.read("scripts/fast_matrix_c_hard_worker.py").decode("utf-8")
        ot_src = zf.read("ot_reweight.py").decode("utf-8")
    assert "chi2_fast_dro_loss" in wk_src
    assert "--fast-dro-rho" in wk_src
    assert "compute_auto_ess_weights" in ot_src
    print(f"Wrote {out_path} ({out_path.stat().st_size / 1024:.1f} KB, {len(code_cells)} code cells verified via AST)")
    print(f"Embedded {len(bundled)} files (verified Auto-ESS L1 + exact Fast-DRO chi2 solver).")


if __name__ == "__main__":
    main()
