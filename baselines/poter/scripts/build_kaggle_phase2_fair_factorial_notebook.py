"""Build the Phase 2 (Gate B — Critical Fair Factorial + FP64 Solver Control on Matrix C-Hard) Dual-GPU Kaggle notebook:
  notebooks/phase2_hard_fair_factorial_10runs_2gpu_kaggle.ipynb

Runs ALL 10 critical Gate B jobs across 2x Tesla T4 in ONE overnight session (~8.9-9.2h total, 5 runs/GPU):
  - CTRL (1 seed): Dual-chi2 (tau=0.43, rho=0.50) on patched FP64 Fast-DRO [Verifies zero solver drift vs pre-fix 81.11%]
  - A4  (3 seeds): Tuned POTER (alpha=0.30) + Fast-DRO (rho=0.50)         [Isolates necessity of Auto-ESS]
  - A6  (3 seeds): Global Auto-ESS (tau_glob=0.43) + Fast-DRO (rho=0.50)  [Isolates necessity of Per-Class]
  - A8b (3 seeds): Per-Class Auto-ESS (tau=0.35) + Fast-DRO (rho=0.50)    [Tests tau sensitivity w/ Fast-DRO]

Locks exact canonical Matrix C-Hard metadata.csv SHA-256:
  42e35ba2119d480f27ec3119db263d820a2aadb60fc01856bb0500d27242c216
verifies Stage-1 ot_reweight parity against historical Matrix C-Hard logs,
and automatically checks FP64 Control parity + paired 95% t-CIs at completion!
"""
import ast
import base64
import hashlib
import io
import json
from pathlib import Path
import zipfile
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parents[1]
repo_root = Path(__file__).resolve().parents[3]

HARD_COUNTS = [
    [240, 500, 190, 20, 10, 20, 10, 10],
    [60, 10, 520, 350, 10, 20, 20, 10],
    [350, 10, 20, 50, 530, 20, 10, 10],
    [10, 10, 20, 10, 10, 10, 465, 465],
]
EXPECTED_HARD_SHA = "42e35ba2119d480f27ec3119db263d820a2aadb60fc01856bb0500d27242c216"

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
            """# Phase 2 (Gate B) — Fair Factorial Ablation + FP64 Solver Control trên RoadVehicles Matrix C-Hard (10 Runs, ~9h T4 ×2)

Phiên thí nghiệm **sống còn nhất cho bài báo CORE B** — chạy trọn **10 runs (5 runs/GPU) trong 1 đêm trên Kaggle T4 ×2** (~8.9–9.2 giờ tổng, dư ~2.8 giờ đệm):
- **Đối chứng Solver (`CTRL_dual_chi2_t0p43_r0p50_fp64`, seed 1 — chạy đầu tiên):** `Dual-χ² (τ=0.43, ρ=0.50)` trên bản vá `float64` Fast-DRO — *Xác minh thực nghiệm không lệch solver so với bản FP32 cũ (`81.11% WGA`); nếu lệch $\\ge 1.11$ pp sẽ báo hiệu chạy lại thêm `s2–s3`.*
- **Nhánh A4 (`A4_tuned_poter_a0p30_dro_r0p50`, 3 seeds):** `Tuned POTER (α=0.30) + Fast-DRO (ρ=0.50)` — *Kiểm chứng xem Auto-ESS có cần thiết hơn chỉnh tay $\\alpha$ không?*
- **Nhánh A6 (`A6_global_ess_t0p43_dro_r0p50`, 3 seeds):** `Global Auto-ESS (τ_glob=0.43) + Fast-DRO (ρ=0.50)` — *Kiểm chứng xem chia Per-Class có cần thiết hơn Global ESS không?*
- **Nhánh A8b (`A8b_dual_chi2_t0p35_r0p50`, 3 seeds):** `Per-Class Auto-ESS (τ=0.35) + Fast-DRO (ρ=0.50)` — *Kiểm chứng độ nhạy $\\tau$ khi ghép Fast-DRO.*

Khóa tuyệt đối **100% đồng nhất** với 3 seeds `Dual-χ² (τ=0.43, ρ=0.50)` đã chạy (`[81.11, 78.89, 81.11]`, mean `80.37%`):
- Canonical Matrix C-Hard SHA-256: `42e35ba2119d480f27ec3119db263d820a2aadb60fc01856bb0500d27242c216` (`4.000` Train / `1.920` Val / `2.880` Test).
- Đóng gói sẵn bản **shift-invariant FP64 Fast-DRO** (13/13 unit test) + **`compute_global_auto_ess_weights`** + kiểm tra khớp `temp_mad` Stage-1 với log Hard cũ.
- Cuối notebook tự động kiểm tra **FP64 Control Parity**, tính **paired deltas + 95% $t$-CI**, và in ra kết luận **Kịch bản A hay Kịch bản B (Gate 2)**!

### 3 bước chạy trên Kaggle
1. **Accelerator: GPU T4 x2**, **Internet: ON**.
2. **+ Add Input** $\\rightarrow$ gắn dataset `RoadVehicles_4x8_POTER_final`.
3. Bấm **Save & Run All** $\\rightarrow$ sáng mai tải `phase2-hard-fair-factorial-backup.zip` về máy!
"""
        ),
        md("## 1. Khởi tạo môi trường & Giải nén mã nguồn (FP64 Fast-DRO + Global/Per-Class Auto-ESS)"),
        code(
            f'''import base64, hashlib, io, json, math, os, pathlib, queue, shutil, subprocess, sys, threading, time, zipfile

IS_KAGGLE = pathlib.Path("/kaggle/working").exists()
POTER_BUNDLE_B64 = "{payload}"
EXPECTED_HARD_SHA = "{EXPECTED_HARD_SHA}"
HARD_COUNTS = {HARD_COUNTS}
SUBSAMPLE_SEED = 2026

if IS_KAGGLE:
    WORK_ROOT = pathlib.Path("/kaggle/working")
    POTER_ROOT = WORK_ROOT / "poter_repo"
    ORIG_DATA_DIR = WORK_ROOT / "data_orig"
    DATA_DIR = WORK_ROOT / "data_hard"
    FEATURE_DIR = WORK_ROOT / "features_hard"
    RESULTS_DIR = WORK_ROOT / "results_phase2_hard_factorial"
    POTER_ROOT.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(base64.b64decode(POTER_BUNDLE_B64)), "r") as zf:
        zf.extractall(POTER_ROOT)
    print(f"Unpacked verified POTER repo -> {{POTER_ROOT}}")
else:
    cwd = pathlib.Path.cwd()
    candidates = [cwd / "baselines" / "poter", cwd.parent / "baselines" / "poter", cwd]
    POTER_ROOT = next((p for p in candidates if (p / "extract_features.py").is_file()), None)
    assert POTER_ROOT is not None
    WORK_ROOT = POTER_ROOT.parents[1] / "outputs" / "phase2_hard_factorial"
    ORIG_DATA_DIR = WORK_ROOT / "data_orig"
    DATA_DIR = WORK_ROOT / "data_hard"
    FEATURE_DIR = WORK_ROOT / "features_hard"
    RESULTS_DIR = WORK_ROOT / "results_phase2_hard_factorial"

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
        md("## 2. Lịch chạy 10 Runs Cốt Lõi (5 Runs/GPU: CTRL FP64 -> A4 -> A6 -> A8b)"),
        code(
            r"""# Interleaved priority order: FP64 Control Seed 1 runs FIRST alongside A4 s1,
# then A6 & A4 finish before A8b! (10 runs = exactly 5 runs/GPU = ~8.9-9.2h on T4 x2)
# (prefix, ot_mode, seed, f_power, auto_ess_tau, global_auto_ess_tau, fast_dro_rho)
JOB_LIST = [
    # Priority 0: FP64 Solver Control Seed 1 (verifies parity vs historical pre-fix s1 = 81.11%)
    ("CTRL_dual_chi2_t0p43_r0p50_fp64", "per_class_ess",   1, None, 0.43, None, 0.50),
    # Priority 1: A4 (Tuned POTER alpha=0.30 + Fast-DRO rho=0.50) & A6 (Global Auto-ESS tau=0.43 + Fast-DRO rho=0.50)
    ("A4_tuned_poter_a0p30_dro_r0p50",  "fixed_alpha",     1, 0.30, None, None, 0.50),
    ("A6_global_ess_t0p43_dro_r0p50",   "global_auto_ess", 1, None, None, 0.43, 0.50),
    ("A4_tuned_poter_a0p30_dro_r0p50",  "fixed_alpha",     2, 0.30, None, None, 0.50),
    ("A6_global_ess_t0p43_dro_r0p50",   "global_auto_ess", 2, None, None, 0.43, 0.50),
    ("A4_tuned_poter_a0p30_dro_r0p50",  "fixed_alpha",     3, 0.30, None, None, 0.50),
    ("A6_global_ess_t0p43_dro_r0p50",   "global_auto_ess", 3, None, None, 0.43, 0.50),
    # Priority 2: A8b (Per-Class Dual-chi2 tau=0.35 + Fast-DRO rho=0.50)
    ("A8b_dual_chi2_t0p35_r0p50",       "per_class_ess",   1, None, 0.35, None, 0.50),
    ("A8b_dual_chi2_t0p35_r0p50",       "per_class_ess",   2, None, 0.35, None, 0.50),
    ("A8b_dual_chi2_t0p35_r0p50",       "per_class_ess",   3, None, 0.35, None, 0.50),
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

MAX_SESSION_HOURS = 11.4
NUM_WORKERS_PER_GPU = 2
THREADS_PER_WORKER = max(1, (os.cpu_count() or 4) // max(GPU_COUNT, 1))
DATASET_ZIP_OR_DIR = None
RESUME_ARCHIVE_OR_DIR = None
INCLUDE_CKPTS_IN_ZIP = False  # Super lightweight (~5-10 MB) JSON/CSV backup zip! (Set True only if you need .pt weights)

print(f"Phase 2 Gate B Plan: {len(JOB_LIST)} runs across {GPU_COUNT} GPU(s) (5 runs/GPU, ~8.9-9.2h total on T4 x2)")
for pfx, mode, s, fp, pt, gt, rho in JOB_LIST:
    print(f"  - {pfx}_s{s}: mode={mode}, alpha={fp}, per_cls_tau={pt}, glob_tau={gt}, rho={rho}")
"""
        ),
        md("## 3. Tái tạo Chính Xác Matrix C-Hard (Xác minh SHA-256 `42e35ba2119d...2c216`)"),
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

df_orig = pd.read_csv(ORIG_RV_DIR / "metadata.csv")
rng = np.random.default_rng(SUBSAMPLE_SEED)
parts = []
tr = df_orig[df_orig["split"] == 0]
for y in range(4):
    for b in range(8):
        sub = tr[(tr["y"] == y) & (tr["place"] == b)].sort_values("img_id")
        need = HARD_COUNTS[y][b]
        assert len(sub) >= need, f"Cell ({y},{b}) has {len(sub)} < {need}"
        idx = rng.choice(len(sub), size=need, replace=False)
        parts.append(sub.iloc[np.sort(idx)])
parts.append(df_orig[df_orig["split"] != 0])
df_hard = pd.concat(parts, ignore_index=True).sort_values("img_id").reset_index(drop=True)
hard_meta_path = ACTIVE_RV_DIR / "metadata.csv"
df_hard.to_csv(hard_meta_path, index=False, lineterminator="\n")
active_sha = hashlib.sha256(hard_meta_path.read_bytes()).hexdigest()
print(f"Matrix C-Hard SHA-256: {active_sha}")
assert active_sha == EXPECTED_HARD_SHA, f"SHA MISMATCH! {active_sha} != {EXPECTED_HARD_SHA}"
print("SHA-256 VERIFIED 100% IDENTICAL TO PREVIOUS HARD RUNS!")

if (ORIG_RV_DIR / "reference_config.json").is_file():
    shutil.copy2(ORIG_RV_DIR / "reference_config.json", ACTIVE_RV_DIR / "reference_config.json")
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
        md("## 4. Pre-cache ResNet-50 & Trích xuất Feature Cache + Chẩn đoán Stage-1 (Global vs Per-Class ESS)"),
        code(
            r"""try:
    _m = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V1)
except AttributeError:
    _m = torchvision.models.resnet50(pretrained=True)
del _m

FEATURE_CACHE = FEATURE_DIR / "roadvehicles_matrix_c_hard.pt"
if not FEATURE_CACHE.exists():
    t_feat = time.monotonic()
    subprocess.run([
        sys.executable, "-u", "extract_features.py",
        "--dataset", "RoadVehicles", "--data_dir", str(DATA_DIR),
        "--ref_per_group", REF_PER_GROUP_CLI, "--ref_seed", str(REF_SEED),
        "--output", str(FEATURE_CACHE), "--batch_size", "64", "--gpu", "0",
    ], check=True)
    print(f"Feature extraction finished in {(time.monotonic() - t_feat):.1f}s -> {FEATURE_CACHE}")

# Print exact Stage-1 diagnostic comparing Global Auto-ESS vs Per-Class Auto-ESS vs Tuned alpha=0.30!
from ot_reweight import compute_ot_potentials, compute_sample_weights, compute_auto_ess_weights, compute_global_auto_ess_weights
cache_obj = torch.load(FEATURE_CACHE, map_location="cpu", weights_only=False)
t_ot0 = time.perf_counter()
f_star = compute_ot_potentials(cache_obj["X_train"], cache_obj["y_train"], cache_obj["X_val"], cache_obj["y_val"], reg_scale=REG_SCALE, device="cuda:0")
ot_ms = 1000.0 * (time.perf_counter() - t_ot0)
y_arr = np.asarray(cache_obj["y_train"])
w_a30 = compute_sample_weights(f_star, y_arr, f_power=0.30, clip_cap=CLIP_CAP)
w_g43, d_g43 = compute_global_auto_ess_weights(f_star, y_arr, target_ess_ratio=0.43, clip_cap=CLIP_CAP)
w_p43, d_p43 = compute_auto_ess_weights(f_star, y_arr, target_ess_ratio=0.43, clip_cap=CLIP_CAP)
w_p35, d_p35 = compute_auto_ess_weights(f_star, y_arr, target_ess_ratio=0.35, clip_cap=CLIP_CAP)

print(f"\n=== STAGE-1 DIAGNOSTICS (Sinkhorn OT time: {ot_ms:.1f} ms) ===")
print("  Tuned alpha=0.30 : per_cls ESS% =", [round(100.0*(w_a30[y_arr==c].sum()**2)/((w_a30[y_arr==c]**2).sum()*1000), 2) for c in range(4)])
print("  Global Auto-ESS  : glob=", d_g43["global_ess_pct"], "% | per_cls ESS% =", [d_g43["per_class"][c]["ess_pct"] for c in range(4)])
print("  Per-Cls tau=0.43 : glob=", d_p43["global_ess_pct"], "% | per_cls ESS% =", [d_p43["per_class"][c]["ess_pct"] for c in range(4)])
print("  Per-Cls tau=0.35 : glob=", d_p35["global_ess_pct"], "% | per_cls ESS% =", [d_p35["per_class"][c]["ess_pct"] for c in range(4)])
# Verify real-data Stage-1 parity against saved historical Hard diagnostics (Advisor Point #4)
HIST_TMAD_043 = [1.58078, 1.64492, 1.41994, 1.44577]
HIST_TMAD_035 = [1.38279, 1.45642, 1.24858, 1.28590]
cur_tmad_043 = [d_p43["per_class"][c]["temp_mad"] for c in range(4)]
cur_tmad_035 = [d_p35["per_class"][c]["temp_mad"] for c in range(4)]
err_043 = max(abs(a - b) for a, b in zip(cur_tmad_043, HIST_TMAD_043))
err_035 = max(abs(a - b) for a, b in zip(cur_tmad_035, HIST_TMAD_035))
print(f"  Historical Stage-1 temp_mad parity: max_err(tau=0.43)={err_043:.2e}, max_err(tau=0.35)={err_035:.2e}")
(RESULTS_DIR / "stage1_global_vs_perclass_diagnostics.json").write_text(
    json.dumps({"ot_ms": round(ot_ms, 2), "global_043": d_g43, "perclass_043": d_p43, "perclass_035": d_p35, "hist_tmad_err_043": err_043, "hist_tmad_err_035": err_035}, indent=2),
    encoding="utf-8",
)
del cache_obj, f_star
"""
        ),
        md("## 5. Huấn luyện Song Song T4 ×2 (10 Runs = 5 Runs/GPU ≈ ~9h)"),
        code(
            r"""job_queue = queue.Queue()
pending_count = 0
for prefix, ot_mode, seed, fp, pt, gt, rho in JOB_LIST:
    run_name = f"{prefix}_s{seed}"
    run_dir = RESULTS_DIR / run_name
    if (run_dir / "test_eval.json").is_file():
        print(f"SKIP (already done): {run_name}")
    else:
        job_queue.put({
            "prefix": prefix, "ot_mode": ot_mode, "seed": seed,
            "f_power": fp, "auto_ess_tau": pt, "global_auto_ess_tau": gt, "fast_dro_rho": rho,
            "run_name": run_name, "run_dir": run_dir,
        })
        pending_count += 1

print(f"\nQueued {pending_count}/{len(JOB_LIST)} Phase-2 runs across {GPU_COUNT} GPU(s)...")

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
            "--method", "poter",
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
        elif job["global_auto_ess_tau"] is not None:
            cmd += ["--global-auto-ess-tau", str(job["global_auto_ess_tau"])]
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
        md("## 6. Tổng hợp Gate 2 (Paired Deltas, 95% CI & Kết luận Kịch bản A vs B) + Đóng gói `.zip`"),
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
        "Worst": d["test_worst_group"],
        "Min": round(d.get("runtime_minutes", 0.0), 1),
    })

pd.DataFrame(rows).to_csv(RESULTS_DIR / "summary_phase2_per_seed.csv", index=False)
print("=== PHASE 2 (GATE B) PER-SEED RESULTS ===")
print(pd.DataFrame(rows).to_string(index=False))

# Reference existing Per-Class Dual-chi2 (tau=0.43, rho=0.50) seeds [1, 2, 3]:
DUAL_043_WGAS = np.array([81.1111, 78.8889, 81.1111])
T_CRIT_DF2 = 4.30265273

agg = {"regime": "matrix_c_hard_phase2_gate_b", "metadata_sha256": active_sha, "methods": {}, "paired_vs_dual043": {}, "fp64_control_check": {}}

# 0. FP64 Solver Control Parity Check (Advisor Point #1)
if "CTRL_dual_chi2_t0p43_r0p50_fp64" in by_key:
    ctrl = by_key["CTRL_dual_chi2_t0p43_r0p50_fp64"][0]
    d_wga = float(ctrl["test_wga_percent"]) - 81.1111
    d_avg = float(ctrl["test_avg_percent"]) - 90.3125
    need_rerun = abs(d_wga) >= 1.11
    agg["fp64_control_check"] = {
        "fp64_s1_wga": round(float(ctrl["test_wga_percent"]), 4),
        "prefix_fp32_s1_wga": 81.1111,
        "delta_wga_pp": round(d_wga, 4),
        "fp64_s1_avg": round(float(ctrl["test_avg_percent"]), 4),
        "rerun_s23_required": need_rerun,
    }
    print("\n=== ADVISOR POINT #1: FP64 SOLVER CONTROL CHECK (Dual-chi2 tau=0.43, s1) ===")
    print(f"  Patched FP64 s1: WGA={ctrl['test_wga_percent']:.2f}% | Avg={ctrl['test_avg_percent']:.2f}% | Best Ep={ctrl['best_epoch']}")
    print(f"  Pre-fix FP32 s1: WGA=81.11% | Delta WGA = {d_wga:+.2f} pp ({d_wga/1.1111:+.1f} imgs/90)")
    print("  >>> VERDICT:", "WARNING: DRIFT >= 1.11 pp -> MUST RERUN Dual-chi2 (tau=0.43) s2 & s3 ON FP64 SOLVER!" if need_rerun else "SOLVER PARITY CONFIRMED (< 1.11 pp drift) — Safe to compare directly with 80.37%!")

print("\n=== GATE 2 AGGREGATE & PAIRED ANALYSIS (vs Per-Class Dual tau=0.43: 80.37 +- 1.28%) ===")
for mkey in sorted(by_key):
    runs = sorted(by_key[mkey], key=lambda x: x["seed"])
    avgs = np.array([d["test_avg_percent"] for d in runs])
    wgas = np.array([d["test_wga_percent"] for d in runs])
    sd_w = float(np.std(wgas, ddof=1)) if len(wgas) > 1 else 0.0
    sd_a = float(np.std(avgs, ddof=1)) if len(avgs) > 1 else 0.0
    agg["methods"][mkey] = {
        "n_seeds": len(runs),
        "test_avg_mean": round(float(avgs.mean()), 4), "test_avg_sd": round(sd_a, 4),
        "test_wga_mean": round(float(wgas.mean()), 4), "test_wga_sd": round(sd_w, 4),
        "wga_seeds": [round(float(x), 4) for x in wgas],
    }
    line = f"  {mkey:34s} (N={len(runs)}) | Avg={avgs.mean():.2f}+-{sd_a:.2f}% | WGA={wgas.mean():.2f}+-{sd_w:.2f}%"
    if len(wgas) == 3:
        diff = DUAL_043_WGAS - wgas
        dm = float(diff.mean())
        se = float(np.std(diff, ddof=1)) / math.sqrt(3)
        ci = [round(dm - T_CRIT_DF2 * se, 2), round(dm + T_CRIT_DF2 * se, 2)]
        agg["paired_vs_dual043"][mkey] = {"dual043_minus_method": [round(float(x), 2) for x in diff], "mean_pp": round(dm, 2), "ci95": ci}
        line += f" | Dual043 - {mkey.split('_')[0]} = {dm:+.2f} pp (95% CI {ci})"
    print(line)

(RESULTS_DIR / "summary_phase2_aggregate.json").write_text(json.dumps(agg, indent=2), encoding="utf-8")

archive_path = WORK_ROOT / "phase2-hard-fair-factorial-backup.zip"
with zipfile.ZipFile(archive_path, "w", zipfile.ZIP_DEFLATED) as zf:
    for p in sorted(RESULTS_DIR.rglob("*")):
        if not p.is_file():
            continue
        if (not INCLUDE_CKPTS_IN_ZIP) and p.suffix in (".pt", ".pth"):
            continue
        zf.write(p, p.relative_to(RESULTS_DIR).as_posix())
print(f"\nArchive ready: {archive_path} ({archive_path.stat().st_size / 1e6:.2f} MB)")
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
    out_path = repo_root / "notebooks" / "phase2_hard_fair_factorial_10runs_2gpu_kaggle.ipynb"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(nb, indent=2, ensure_ascii=False), encoding="utf-8")

    parsed = json.loads(out_path.read_text(encoding="utf-8"))
    code_cells = [c for c in parsed["cells"] if c["cell_type"] == "code"]
    for cell in code_cells:
        ast.parse("".join(cell["source"]))
    with zipfile.ZipFile(io.BytesIO(base64.b64decode(payload)), "r") as zf:
        ot_src = zf.read("ot_reweight.py").decode("utf-8")
        wk_src = zf.read("scripts/fast_matrix_c_hard_worker.py").decode("utf-8")
    assert "compute_global_auto_ess_weights" in ot_src
    assert "--global-auto-ess-tau" in wk_src
    print(f"Wrote & AST-verified: {out_path} ({out_path.stat().st_size / 1024:.1f} KB, {len(code_cells)} code cells)")


if __name__ == "__main__":
    main()
