"""Build the Dual-GPU (T4 x2) Kaggle notebook for Level-1 Per-Class Auto-ESS POTER
on RoadVehicles Matrix C-Hard (and optional 1-line toggle for Matrix C-Moderate).

Generates:
  notebooks/auto_ess_l1_matrix_c_hard_2gpu_kaggle.ipynb

Default run plan (6 runs = 3 runs/GPU on Kaggle T4 x2 -> ~4.5-5.0 hours total):
  - Auto-ESS Level 1 (tau=0.43, chi2=1.326): Seeds 1, 2, 3
  - Auto-ESS Level 1 (tau=0.35, chi2=1.857): Seeds 1, 2, 3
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

# Bundle upgraded POTER code (with compute_auto_ess_weights + --auto-ess-tau worker)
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
            """# POTER + Auto-ESS (Cấp độ 1: Per-Class $\\chi^2$-Calibrated $\\alpha_y$) — Kaggle GPU T4 ×2

Notebook thực nghiệm **Bước 2 (Go/No-Go)** cho module **Auto-ESS Cấp độ 1** (*Adaptive Tempered SMC* + *Importance Weighting $\\chi^2$-bound*):
- Thay vì đóng cứng 1 siêu tham số $\\alpha$ chung cho mọi lớp (vốn gây sập ESS ở $\\alpha=0.10$ và lệch ESS chéo 9–14 pp giữa các lớp ngay cả ở $\\alpha=0.30$), thuật toán tự động tìm nghiệm duy nhất $T_y > 0$ cho **từng lớp $y \\in \\{\\text{car}, \\text{motorcycle}, \\text{truck}, \\text{bicycle}\\}$** sao cho:
$$\\frac{\\text{ESS}_y}{n_y} = \\tau \\iff D_{\\chi^2}(\\bar{w}_y \\,\\|\\, u_y) = \\frac{1}{\\tau} - 1$$
- Chạy song song trên **Kaggle GPU T4 ×2** (FP16 Tensor Core AMP + `uint8` RAM tensor, khớp **100%** hyperparameter Matrix C gốc `lr=1e-5, wd=1.0, bs=128, 300 epochs`, xác thực SHA-256 `42e35ba2...216`):
  - **Auto-ESS L1 (`tau = 0.43`, $D_{\\chi^2} = 1.326$):** Seeds 1, 2, 3
  - **Auto-ESS L1 (`tau = 0.35`, $D_{\\chi^2} = 1.857$):** Seeds 1, 2, 3
- Tổng **6 runs** (3 runs/GPU $\\times$ ~95 phút) $\\rightarrow$ **~4,5–5,0 giờ** gọn trong 1 phiên Kaggle! (Ưu tiên xong **Seed 1** cho cả 2 mức $\\tau$ trước rồi mới sang Seed 2, 3).

### Hướng dẫn chạy trên Kaggle (3 bước)
1. Chọn **Accelerator: GPU T4 x2**, bật **Internet: ON**.
2. Bấm **+ Add Input** $\\rightarrow$ gắn Dataset hoặc Notebook Output chứa **`RoadVehicles_4x8_POTER_final`**.
3. Không cần sửa gì (hoặc đổi `TAUS` / `SEEDS` / `REGIME` ở Cell 2 nếu muốn) $\\rightarrow$ bấm **Save & Run All**!
"""
        ),
        md("## 1. Khởi tạo môi trường & Giải nén mã nguồn POTER + Auto-ESS"),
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
    RESULTS_DIR = WORK_ROOT / "results_auto_ess_l1"
    POTER_ROOT.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(base64.b64decode(POTER_BUNDLE_B64)), "r") as zf:
        zf.extractall(POTER_ROOT)
    print(f"Unpacked POTER + Auto-ESS repo -> {{POTER_ROOT}}")
else:
    cwd = pathlib.Path.cwd()
    candidates = [cwd / "baselines" / "poter", cwd.parent / "baselines" / "poter", cwd]
    POTER_ROOT = next((p for p in candidates if (p / "extract_features.py").is_file()), None)
    assert POTER_ROOT is not None, f"Could not locate baselines/poter from {{cwd}}"
    WORK_ROOT = POTER_ROOT.parents[1] / "outputs" / "auto_ess_l1_run"
    ORIG_DATA_DIR = WORK_ROOT / "data_orig"
    DATA_DIR = WORK_ROOT / "data_active"
    FEATURE_DIR = WORK_ROOT / "features_active"
    RESULTS_DIR = WORK_ROOT / "results_auto_ess_l1"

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
        md("## 2. Cấu hình Thực nghiệm Auto-ESS Cấp độ 1"),
        code(
            r"""# ─── CẤU HÌNH AUTO-ESS CẤP ĐỘ 1 ────────────────────────────────────────────────
REGIME = "matrix_c_hard"   # "matrix_c_hard" (4,000 train, 80% BG ceiling) hoặc "matrix_c_moderate" (7,200 train, 53.5%)
TAUS = [0.43, 0.35]        # Ngưỡng ESS mục tiêu mỗi lớp: 0.43 (mặc định, chi2=1.326) & 0.35 (mạnh hơn cho bike/dwntwn, chi2=1.857)
SEEDS = [1, 2, 3]          # Đủ 3 seeds để so sánh trực tiếp mean +- SD với POTER (alpha=0.30) & GroupDRO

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
DATASET_ZIP_OR_DIR = None       # Tự động tìm RoadVehicles_4x8_POTER_final trong /kaggle/input (Dataset hoặc Notebook Output)
RESUME_ARCHIVE_OR_DIR = None    # Gắn file .zip cũ nếu muốn resume giữa chừng
INCLUDE_LAST_CKPTS_IN_ZIP = True

REGIME_RESULTS_DIR = RESULTS_DIR / REGIME
REGIME_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

print(f"Regime           : {REGIME}")
print(f"Auto-ESS L1 taus : {TAUS} x Seeds {SEEDS} = {len(TAUS) * len(SEEDS)} runs")
print(f"Hyperparameters  : epochs={EPOCHS}, lr={LR}, wd={WEIGHT_DECAY}, bs={BATCH_SIZE}, clip_cap={CLIP_CAP}, amp={USE_AMP}")
print(f"Parallel GPUs    : {GPU_COUNT} (threads/worker={THREADS_PER_WORKER})")
print(f"Output directory : {REGIME_RESULTS_DIR}")
"""
        ),
        md("## 3. Khởi tạo Dữ liệu RoadVehicles (`Matrix C-Hard` / `Moderate`) + Xác thực SHA-256"),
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
        md("## 4. Trích xuất Feature ResNet-50 & Chẩn đoán Stage-1 Auto-ESS (Từng lớp)"),
        code(
            r"""# 1) Pre-cache ImageNet ResNet-50 once in main process
try:
    _m = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V1)
except AttributeError:
    _m = torchvision.models.resnet50(pretrained=True)
del _m

# 2) Extract frozen ResNet-50 features (exact same protocol as vanilla POTER)
FEATURE_CACHE = FEATURE_DIR / f"roadvehicles_{REGIME}.pt"
if not FEATURE_CACHE.exists():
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

# 3) Run Stage-1 Per-Class Auto-ESS diagnostic table
from ot_reweight import compute_auto_ess_weights, compute_ot_potentials
cache = torch.load(FEATURE_CACHE, map_location="cpu", weights_only=False)
f_star = compute_ot_potentials(
    cache["X_train"], cache["y_train"], cache["X_val"], cache["y_val"],
    reg_scale=REG_SCALE, device="cuda:0",
)

CLASSES = ("car", "motorcycle", "truck", "bicycle")
ROLES_FLAT = [
    "A","A","A","N","C","N","C","C",
    "A","C","A","A","C","N","N","C",
    "A","C","N","A","A","N","C","C",
    "C","C","N","C","C","C","A","A",
]
tr_sub = meta_df[meta_df["split"] == 0].reset_index(drop=True)
tr_roles = tr_sub["group_id"].map(lambda g: ROLES_FLAT[int(g)]).to_numpy()
tr_y = tr_sub["y"].to_numpy(np.int64)

stage1_diag = {}
print(f"\n=== STAGE-1 AUTO-ESS L1 DIAGNOSTICS ({REGIME}, clip_cap={CLIP_CAP}) ===")
for tau in sorted(set(TAUS + [0.35, 0.43, 0.50])):
    w, diag = compute_auto_ess_weights(f_star, cache["y_train"], target_ess_ratio=tau, clip_cap=CLIP_CAP)
    gCA = float(w[tr_roles == "C"].mean() / w[tr_roles == "A"].mean())
    gNA = float(w[tr_roles == "N"].mean() / w[tr_roles == "A"].mean())
    diag["global_ratio_C_over_A"] = round(gCA, 3)
    diag["global_ratio_N_over_A"] = round(gNA, 3)
    print(
        f"\n  tau={tau:.2f} (target chi2={diag['target_chi2']:.3f}) | "
        f"Global ESS={diag['global_ess_pct']:.2f}% | [C]/[A]={gCA:.3f}x | [N]/[A]={gNA:.3f}x | "
        f"mean_temp_mad={diag['mean_temp_mad']:.4f} | mean_alpha_equiv={diag['mean_alpha_equiv']:.4f}"
    )
    for c in range(4):
        mc = (tr_y == c)
        cCA = float(w[mc & (tr_roles == "C")].mean() / w[mc & (tr_roles == "A")].mean())
        cNA = float(w[mc & (tr_roles == "N")].mean() / w[mc & (tr_roles == "A")].mean())
        dc = diag["per_class"][c]
        dc["ratio_C_over_A"] = round(cCA, 3)
        dc["ratio_N_over_A"] = round(cNA, 3)
        print(
            f"    {CLASSES[c]:10s} | temp_mad={dc['temp_mad']:.4f} | alpha_eq={dc['alpha_equiv']:.4f} | "
            f"ESS={dc['ess_pct']:5.2f}% | chi2={dc['chi2']:.3f} | [C]/[A]={cCA:.2f}x | [N]/[A]={cNA:.2f}x | max_w={dc['max_w']:.2f}"
        )
    stage1_diag[f"tau_{tau:.2f}"] = diag

(REGIME_RESULTS_DIR / "auto_ess_l1_stage1_diagnostics.json").write_text(json.dumps(stage1_diag, indent=2), encoding="utf-8")
del cache
"""
        ),
        md("## 5. Huấn luyện Song Song T4 ×2: Auto-ESS Cấp độ 1 (3 Seeds × `tau=0.43, 0.35`)"),
        code(
            r"""# Queue Seed 1 across all taus first, then Seed 2, then Seed 3
jobs = []
for seed in SEEDS:
    for tau in TAUS:
        tau_tag = f"{tau:.2f}".replace(".", "p")
        run_name = f"poter_auto_ess_t{tau_tag}_s{seed}"
        jobs.append({
            "tau": tau,
            "tau_key": f"poter_auto_ess_t{tau_tag}",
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

print(f"\nQueued {pending_count}/{len(jobs)} Auto-ESS L1 runs across {GPU_COUNT} GPU(s)...")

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
            "--method", "poter",
            "--rv-dir", str(ACTIVE_RV_DIR),
            "--run-dir", str(job["run_dir"]),
            "--cache", str(FEATURE_CACHE),
            "--auto-ess-tau", str(job["tau"]),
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
print(f"\nAll Auto-ESS L1 workers finished in {total_min:.1f} min ({len(completed_jobs)} newly completed, {len(worker_errors)} failed).")
if worker_errors:
    raise RuntimeError(f"Some jobs failed: {worker_errors}")
"""
        ),
        md("## 6. Đánh giá Go/No-Go: So sánh 1-1 với POTER gốc, GroupDRO & DFR + Heatmap 4×8"),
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
    per_seed_rows.append({
        "Method": mkey,
        "Seed": d["seed"],
        "Best Ep": d["best_epoch"],
        "Val WGA (%)": round(d["val_wga_percent"], 2),
        "Test Avg (%)": round(d["test_avg_percent"], 2),
        "Test WGA (%)": round(d["test_wga_percent"], 2),
        "Car Rec": pcr["car"],
        "Bike/Dwntwn": round(pg[26], 2),
        "[A]": round(d["role_means_percent"]["aligned"], 2),
        "[N]": round(d["role_means_percent"]["neutral"], 2),
        "[C]": round(d["role_means_percent"]["conflicting"], 2),
        "Gap [A]-[C]": round(d["shortcut_gap_A_minus_C_pp"], 2),
        "Worst Group": d["test_worst_group"],
        "Min": d.get("runtime_minutes", 0.0),
    })

per_seed_df = pd.DataFrame(per_seed_rows)
per_seed_df.to_csv(REGIME_RESULTS_DIR / "summary_auto_ess_l1_per_seed.csv", index=False)
print(f"=== PER-SEED RESULTS (Auto-ESS Level 1 | {REGIME}) ===")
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
    mAs = [d["role_means_percent"]["aligned"] for d in runs]
    mNs = [d["role_means_percent"]["neutral"] for d in runs]
    mCs = [d["role_means_percent"]["conflicting"] for d in runs]
    gaps = [d["shortcut_gap_A_minus_C_pp"] for d in runs]

    agg_rows.append({
        "Method": mkey,
        "N": len(runs),
        "Test Avg (%)": _fmt_ms(avgs),
        "Test WGA (%)": _fmt_ms(wgas),
        "Car Rec (%)": _fmt_ms(cars),
        "g26 Bike/Dwn (%)": _fmt_ms(g26s),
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
        "aligned_mean": round(float(np.mean(mAs)), 4),
        "neutral_mean": round(float(np.mean(mNs)), 4),
        "conflicting_mean": round(float(np.mean(mCs)), 4),
        "gap_A_minus_C_mean": round(float(np.mean(gaps)), 4),
        "mean_per_group_test_acc": [round(float(x), 4) for x in np.mean([d["per_group_test_acc_percent"] for d in runs], axis=0)],
    }

(REGIME_RESULTS_DIR / "summary_auto_ess_l1_aggregate.json").write_text(json.dumps(agg_json, indent=2), encoding="utf-8")
print(f"\n=== AGGREGATE TABLE (Auto-ESS Level 1 | {REGIME}) ===")
print(pd.DataFrame(agg_rows).to_string(index=False))

if REGIME == "matrix_c_hard":
    print("\n=== REFERENCE BASELINES ON MATRIX C-HARD (3-seed mean, exact same protocol) ===")
    print("  Plain ERM          : Avg=86.53% | WGA=63.70 +- 2.31% | Car=85.2% | g26=63.7% | [A]/[N]/[C]=91.3/81.3/85.4")
    print("  POTER (alpha=0.10) : Avg=87.42% | WGA=62.22 +- 2.94% | Car=74.2% | g26=97.0% | [A]/[N]/[C]=85.3/86.7/89.4")
    print("  POTER (alpha=0.30) : Avg=89.83% | WGA=78.52 +- 1.28% | Car=85.3% | g26=78.9% | [A]/[N]/[C]=91.0/86.9/90.3")
    print("  GroupDRO (Oracle)  : Avg=89.34% | WGA=82.22 +- 0.00% | Car=86.3% | g26=87.8% | [A]/[N]/[C]=89.5/87.0/90.4")
    print("  DFR^Val (ERM-last) : Avg=90.57% | WGA=82.59 +- 0.64% | Car=86.6% | g26=87.8% | [A]/[N]/[C]=91.3/87.6/91.5")

    print("\n=== GO / NO-GO CHECK vs POTER (alpha=0.30, 78.52% WGA) ===")
    for mkey, info in agg_json["methods"].items():
        dw = info["test_wga_mean"] - 78.5185
        dcar = info["per_class_recall_mean"]["car"] - 85.3
        dg26 = info["g26_bicycle_downtown_mean"] - 78.9
        print(f"  {mkey:24s}: WGA={info['test_wga_mean']:.2f}% ({dw:+.2f} pp vs a=0.30) | Car={info['per_class_recall_mean']['car']:.1f}% ({dcar:+.1f} pp) | g26={info['g26_bicycle_downtown_mean']:.1f}% ({dg26:+.1f} pp)")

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
    fig_path = REGIME_RESULTS_DIR / f"auto_ess_l1_{REGIME}_4x8_heatmaps.png"
    fig.savefig(fig_path, dpi=180)
    plt.close(fig)
    print(f"\nSaved 4x8 heatmap -> {fig_path}")
"""
        ),
        md("## 7. Đóng gói Backup Archive (`.zip`)"),
        code(
            r"""archive_path = WORK_ROOT / f"auto-ess-l1-{REGIME}-backup.zip"
with zipfile.ZipFile(archive_path, "w", zipfile.ZIP_DEFLATED) as zf:
    for p in sorted(REGIME_RESULTS_DIR.rglob("*")):
        if not p.is_file():
            continue
        if (not INCLUDE_LAST_CKPTS_IN_ZIP) and p.name == "last_training.pt":
            continue
        zf.write(p, p.relative_to(REGIME_RESULTS_DIR).as_posix())

print(f"Archive ready: {archive_path} ({archive_path.stat().st_size / 1e6:.2f} MB)")
print("Done! Download this .zip from Kaggle Output tab -> extract into results/auto_ess_l1/ on your PC.")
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
    out_path = repo_root / "notebooks" / "auto_ess_l1_matrix_c_hard_2gpu_kaggle.ipynb"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(nb, indent=2, ensure_ascii=False), encoding="utf-8")

    # Verify JSON + AST of every code cell + embedded zip payload integrity
    parsed = json.loads(out_path.read_text(encoding="utf-8"))
    code_cells = [c for c in parsed["cells"] if c["cell_type"] == "code"]
    for cell in code_cells:
        ast.parse("".join(cell["source"]))
    with zipfile.ZipFile(io.BytesIO(base64.b64decode(payload)), "r") as zf:
        bundled = sorted(zf.namelist())
        ot_src = zf.read("ot_reweight.py").decode("utf-8")
        wk_src = zf.read("scripts/fast_matrix_c_hard_worker.py").decode("utf-8")
    assert "compute_auto_ess_weights" in ot_src
    assert "--auto-ess-tau" in wk_src
    print(f"Wrote {out_path} ({out_path.stat().st_size / 1024:.1f} KB, {len(code_cells)} code cells verified via AST)")
    print(f"Embedded {len(bundled)} files (verified Auto-ESS L1 inside ot_reweight.py & fast_matrix_c_hard_worker.py).")


if __name__ == "__main__":
    main()
