"""Build the upgraded all-in-one fast FP16 Dual-GPU (T4 x2) Kaggle benchmark notebook
for RoadVehicles Matrix C-Hard (80% Background-Only Bayes Ceiling, 4,000 Train / 1,920 Val / 2,880 Test).

Generates:
  notebooks/matrix_c_hard_full_benchmark_2gpu_kaggle.ipynb

Runs the COMPLETE Matrix C benchmark suite for 1-to-1 paper comparison:
  1. Plain ERM (Seeds 1-3)
  2. DFR^Val from ERM-last & ERM-best (Seeds 1-3, Kirichenko et al. zero-leakage protocol)
  3. POTER alpha=0.1 (Seeds 1-3)
  4. POTER alpha=0.3 (Seeds 1-3)
  5. GroupDRO Train-Group Oracle (Seeds 1-3)

Includes two clean 1-line PROFILE presets:
  - "exact_matrix_c_300ep" (default): 100% hyperparameter parity with Matrix C-Moderate
      (lr=1e-5, wd=1.0, bs=128, 300 epochs, eval_every=1) -> ~4.0-4.5h total on T4 x2 (FP16)
  - "fast_standard_50ep": fast standard SGD stress test
      (lr=1e-3, wd=1e-4, bs=128, 50 epochs, eval_every=1) -> ~45 min total on T4 x2 (FP16)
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
    [240, 500, 190, 20, 10, 20, 10, 10],  # car
    [60, 10, 520, 350, 10, 20, 20, 10],   # motorcycle
    [350, 10, 20, 50, 530, 20, 10, 10],   # truck
    [10, 10, 20, 10, 10, 10, 465, 465],   # bicycle
]
SUBSAMPLE_SEED = 2026

# Compute deterministic canonical SHA-256 on local RoadVehicles metadata.csv
local_meta = repo_root / "data" / "roadvehicles" / "data" / "final_dataset" / "metadata.csv"
expected_hard_sha = "42e35ba2119d480f27ec3119db263d820a2aadb60fc01856bb0500d27242c216"
if local_meta.is_file():
    df_orig = pd.read_csv(local_meta)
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
    buf_csv = io.BytesIO()
    df_hard.to_csv(buf_csv, index=False, lineterminator="\n")
    computed_sha = hashlib.sha256(buf_csv.getvalue()).hexdigest()
    assert computed_sha == expected_hard_sha, f"SHA mismatch: {computed_sha} != {expected_hard_sha}"
    print(f"Verified canonical Matrix C-Hard metadata.csv SHA-256: {computed_sha} (rows={len(df_hard)})")

# Bundle POTER code + fast FP16 worker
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
            """# RoadVehicles Matrix C-Hard — Full Benchmark Suite (Fast FP16, Dual-GPU T4 ×2)

Notebook nâng cấp **all-in-one** chạy trọn bộ các phương pháp giống hệt **Matrix C gốc (Table 1)** trên cấu hình tương quan mạnh **Matrix C-Hard** (4.000 ảnh Train = 93% `[A]` / 3.5% `[N]` / 3.5% `[C]`, chỉ 10 ảnh/ô `[C]`, **Background-only Bayes ceiling = 80.00%** so với 53.50% ở Matrix C gốc; giữ nguyên **100% tập Val 1.920 & Test 2.880** cân bằng 32 nhóm — KHÔNG render lại ảnh):

| # | Phương pháp | Loại giám sát nhóm | Tự động chạy |
|---|---|---|---|
| 1 | **Plain ERM** | Không cần nhãn nhóm Train | Seeds 1–3 (Song song T4 ×2) |
| 2 | **$\text{DFR}^{\text{Val}}$ (ERM-last & ERM-best)** | Nhãn nhóm Val cân bằng (Kirichenko et al.) | Tự động từ checkpoint ERM (~2 phút) |
| 3 | **POTER ($\alpha = 0.1$)** | Không cần nhãn nhóm Train (chỉ 840 ảnh Ref) | Seeds 1–3 (Song song T4 ×2) |
| 4 | **POTER ($\alpha = 0.3$)** | Không cần nhãn nhóm Train (chỉ 840 ảnh Ref) | Seeds 1–3 (Song song T4 ×2) |
| 5 | **GroupDRO (Oracle)** | Cần đầy đủ nhãn 32 nhóm trên Train | Seeds 1–3 (Song song T4 ×2) |

### Nâng cấp tốc độ (nhanh hơn ~8–10× so với bản FP32 cũ)
- **FP16 Tensor Core AMP + `cudnn.benchmark`** (trọng số master & GroupDRO loss giữ chính xác FP32, forward/backward dùng Tensor Cores của T4).
- **Pre-decode toàn bộ 8.800 ảnh 256×256 thành `uint8` Tensor trong RAM (~1.5 GB/worker) + chuẩn hóa trực tiếp trên GPU** — triệt tiêu **100%** đọc đĩa và giải mã JPEG trên CPU trong suốt 300 epochs!
- **Strict Val-only checkpointing** — chỉ đánh giá trên Val trong lúc train (~0.5 giây/epoch); Test chỉ chạy **1 lần duy nhất** trên `best_validation.pt` và `last_training.pt` (zero test peeking + nhanh hơn 2× bước eval).
- **Work-queue động trên 2 GPU + Tự động Resume** — hoàn thành Seed 1 đủ cả 4 phương pháp trước rồi mới sang Seed 2, 3; tự bỏ qua run đã có `test_eval.json`.

### 2 Chế độ chạy (đổi 1 dòng `PROFILE` ở Cell 2)
1. **`PROFILE = "exact_matrix_c_300ep"` (Mặc định — Khuyên dùng cho bài báo):** Giữ nguyên 100% hyperparameter của Matrix C gốc (`lr=1e-5, wd=1.0, bs=128, 300 epochs, eval_every=1`). Toàn bộ 12 runs + DFR trên **T4 ×2** chỉ mất **~4,0–4,5 giờ** (gọn trong 1 phiên Kaggle 12h!).
2. **`PROFILE = "fast_standard_50ep"` (Chạy siêu nhanh / Stress test):** SGD chuẩn (`lr=1e-3, wd=1e-4, bs=128, 50 epochs, eval_every=1`, đồng nhất cho cả 4 phương pháp). Toàn bộ 12 runs + DFR trên **T4 ×2** chỉ mất **~45 phút**!

### Hướng dẫn chạy trên Kaggle (3 bước)
1. Chọn **Accelerator: GPU T4 x2**, bật **Internet: ON**.
2. Bấm **+ Add Input** → gắn dataset **`RoadVehicles_4x8_POTER_final`**.
3. Không cần sửa gì (hoặc đổi `PROFILE` / `SEEDS` ở Cell 2 nếu muốn) → bấm **Save & Run All**!
"""
        ),
        md("## 1. Khởi tạo môi trường & Giải nén mã nguồn POTER Fast FP16"),
        code(
            f'''import base64, hashlib, io, json, os, pathlib, queue, shutil, subprocess, sys, threading, time, zipfile

IS_KAGGLE = pathlib.Path("/kaggle/working").exists()
POTER_BUNDLE_B64 = "{payload}"

if IS_KAGGLE:
    WORK_ROOT = pathlib.Path("/kaggle/working")
    POTER_ROOT = WORK_ROOT / "poter_repo"
    ORIG_DATA_DIR = WORK_ROOT / "data_orig"
    DATA_DIR = WORK_ROOT / "data_hard"
    FEATURE_DIR = WORK_ROOT / "features_hard"
    RESULTS_DIR = WORK_ROOT / "results_matrix_c_hard"
    POTER_ROOT.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(base64.b64decode(POTER_BUNDLE_B64)), "r") as zf:
        zf.extractall(POTER_ROOT)
    print(f"Unpacked POTER Fast FP16 repo -> {{POTER_ROOT}}")
else:
    cwd = pathlib.Path.cwd()
    candidates = [cwd / "baselines" / "poter", cwd.parent / "baselines" / "poter", cwd]
    POTER_ROOT = next((p for p in candidates if (p / "extract_features.py").is_file()), None)
    assert POTER_ROOT is not None, f"Could not locate baselines/poter from {{cwd}}"
    WORK_ROOT = POTER_ROOT.parents[1] / "outputs" / "matrix_c_hard_full_benchmark"
    ORIG_DATA_DIR = WORK_ROOT / "data_orig"
    DATA_DIR = WORK_ROOT / "data_hard"
    FEATURE_DIR = WORK_ROOT / "features_hard"
    RESULTS_DIR = WORK_ROOT / "results_matrix_c_hard"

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
        md("## 2. Cấu hình Benchmark (`PROFILE`, `SEEDS`, `METHODS`)"),
        code(
            r"""# ─── CHỌN CẤU HÌNH CHẠY ───────────────────────────────────────────────────────
PROFILE = "exact_matrix_c_300ep"  # "exact_matrix_c_300ep" (chuẩn bài báo, ~4-4.5h) hoặc "fast_standard_50ep" (~45 phút)
SEEDS = [1, 2, 3]                 # Đổi thành [1] nếu chỉ muốn test nhanh 1 seed trước
METHODS = ["erm", "groupdro", "poter_0.1", "poter_0.3"]  # DFR^Val tự chạy ở Cell 6 trên mọi ERM seed!

PROFILES = {
    "exact_matrix_c_300ep": dict(
        epochs=300,
        lr=1e-5,
        weight_decay=1.0,
        batch_size=128 if MIN_VRAM_GB >= 12 else 64,
        eval_every=1,
        desc="100% hyperparameter parity with Matrix C-Moderate (lr=1e-5, wd=1.0, 300 epochs)",
    ),
    "fast_standard_50ep": dict(
        epochs=50,
        lr=1e-3,
        weight_decay=1e-4,
        batch_size=128 if MIN_VRAM_GB >= 12 else 64,
        eval_every=1,
        desc="Fast standard SGD stress test (lr=1e-3, wd=1e-4, 50 epochs, identical across all methods)",
    ),
}
assert PROFILE in PROFILES, f"Unknown PROFILE={PROFILE}; choose from {list(PROFILES)}"
CFG = PROFILES[PROFILE]

# Shared POTER & GroupDRO hyperparameters (exact Matrix C parity)
CLIP_CAP = 20.0
REG_SCALE = 0.03
REF_SEED = 0
ROBUST_STEP_SIZE = 0.01
AUGMENT_DATA = True
USE_AMP = True

# Runtime & Resume settings
MAX_SESSION_HOURS = 11.2
NUM_WORKERS_PER_GPU = 2
THREADS_PER_WORKER = max(1, (os.cpu_count() or 4) // max(GPU_COUNT, 1))
DATASET_ZIP_OR_DIR = None       # Tự động tìm RoadVehicles_4x8_POTER_final trong /kaggle/input
RESUME_ARCHIVE_OR_DIR = None    # Gắn file .zip cũ nếu muốn resume giữa chừng
INCLUDE_LAST_CKPTS_IN_ZIP = True

PROFILE_RESULTS_DIR = RESULTS_DIR / PROFILE
PROFILE_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

print(f"Selected PROFILE : {PROFILE}")
print(f"Description      : {CFG['desc']}")
print(f"Hyperparameters  : epochs={CFG['epochs']}, lr={CFG['lr']}, wd={CFG['weight_decay']}, bs={CFG['batch_size']}, amp={USE_AMP}")
print(f"Methods x Seeds  : {METHODS} x {SEEDS} = {len(METHODS) * len(SEEDS)} GPU runs (+ automated DFR^Val)")
print(f"Parallel GPUs    : {GPU_COUNT} (threads/worker={THREADS_PER_WORKER})")
print(f"Output directory : {PROFILE_RESULTS_DIR}")
"""
        ),
        md("## 3. Khởi tạo tập con Matrix C-Hard (Deterministic + Xác thực SHA-256)"),
        code(
            f'''HARD_COUNTS = {HARD_COUNTS!r}
SUBSAMPLE_SEED = {SUBSAMPLE_SEED}
EXPECTED_HARD_META_SHA256 = {expected_hard_sha!r}

def locate_roadvehicles_source(override=None):
    if override is not None:
        p = pathlib.Path(override)
        assert p.exists(), f"DATASET_ZIP_OR_DIR not found: {{p}}"
        return p

    prepared = ORIG_DATA_DIR / "roadvehicles"
    for sub in (prepared, prepared / "data" / "final_dataset"):
        if (sub / "metadata.csv").is_file():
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
        POTER_ROOT.parents[1] / "road_vehicles_4x8_poter" / "data" / "final_dataset",
    ]
    for cand in local_candidates:
        if (cand.is_dir() and (cand / "metadata.csv").is_file()) or cand.is_file():
            return cand

    kaggle_listing = sorted(str(p) for p in kaggle_input.iterdir()) if kaggle_input.is_dir() else []
    raise FileNotFoundError(
        f"Không tìm thấy RoadVehicles_4x8_POTER_final. /kaggle/input: {{kaggle_listing}}. "
        "Hãy bấm '+ Add Input' để gắn dataset RoadVehicles_4x8_POTER_final."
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

# Build deterministic Matrix C-Hard view (ZERO image duplication via symlink)
HARD_RV_DIR = DATA_DIR / "roadvehicles"
HARD_RV_DIR.mkdir(parents=True, exist_ok=True)
hard_imgs_link = HARD_RV_DIR / "images"
orig_imgs_dir = ORIG_RV_DIR / "images"
if not hard_imgs_link.exists():
    try:
        os.symlink(orig_imgs_dir.resolve(), hard_imgs_link, target_is_directory=True)
    except OSError:
        shutil.copytree(orig_imgs_dir, hard_imgs_link, dirs_exist_ok=True)
if ORIG_REF_CFG.is_file():
    shutil.copy2(ORIG_REF_CFG, HARD_RV_DIR / "reference_config.json")

df_orig = pd.read_csv(ORIG_META_PATH)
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

HARD_META_PATH = HARD_RV_DIR / "metadata.csv"
meta_df.to_csv(HARD_META_PATH, index=False, lineterminator="\\n")
hard_sha = hashlib.sha256(HARD_META_PATH.read_bytes()).hexdigest()
assert hard_sha == EXPECTED_HARD_META_SHA256, f"SHA mismatch: {{hard_sha}} != {{EXPECTED_HARD_META_SHA256}}"

meta_df["group_id"] = meta_df["y"] * 8 + meta_df["place"]
tr_ct = pd.crosstab(meta_df[meta_df["split"] == 0]["y"], meta_df[meta_df["split"] == 0]["place"]).to_numpy()
bg_bayes = 100.0 * tr_ct.max(axis=0).sum() / tr_ct.sum()

print(f"Matrix C-Hard dir   : {{HARD_RV_DIR}}")
print(f"Metadata SHA-256    : {{hard_sha}} (EXACT CANONICAL MATCH!)")
print(f"Split counts        : {{meta_df['split'].value_counts().sort_index().to_dict()}} (0=train 4000, 1=val 1920, 2=test 2880)")
print(f"Background-only Bayes ceiling: {{bg_bayes:.2f}}% (vs 53.50% in Matrix C-Moderate)")
assert len(meta_df) == 8800 and meta_df["group_id"].nunique() == 32

REF_CFG_PATH = HARD_RV_DIR / "reference_config.json"
if REF_CFG_PATH.is_file():
    ref_cfg = json.loads(REF_CFG_PATH.read_text(encoding="utf-8"))
    REF_PER_GROUP_CLI = ref_cfg["poter_ref_per_group_cli_arg"]
else:
    REF_PER_GROUP_CLI = "0:0,1:0,2:0,3:0,4:60,5:0,6:60,7:60,8:0,9:60,10:0,11:0,12:60,13:0,14:0,15:60,16:0,17:60,18:0,19:0,20:0,21:0,22:60,23:60,24:60,25:60,26:0,27:60,28:60,29:60,30:0,31:0"

if RESUME_ARCHIVE_OR_DIR is not None:
    resume_src = pathlib.Path(RESUME_ARCHIVE_OR_DIR)
    assert resume_src.exists(), f"RESUME_ARCHIVE_OR_DIR not found: {{resume_src}}"
    if resume_src.is_file() and resume_src.suffix.lower() == ".zip":
        with zipfile.ZipFile(resume_src, "r") as zf:
            zf.extractall(PROFILE_RESULTS_DIR)
    elif resume_src.is_dir():
        shutil.copytree(resume_src, PROFILE_RESULTS_DIR, dirs_exist_ok=True)
    print("Resume restore complete ->", PROFILE_RESULTS_DIR)
'''
        ),
        md("## 4. Pre-cache ResNet-50, Trích xuất Feature POTER & Kiểm tra Trọng số OT"),
        code(
            r"""# 1) Pre-download ImageNet ResNet-50 once in main process (avoids 2-GPU download race)
try:
    _m = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V1)
except AttributeError:
    _m = torchvision.models.resnet50(pretrained=True)
del _m
print("ResNet-50 ImageNet weights cached successfully.")

# 2) Extract frozen ResNet-50 features for Matrix C-Hard (4,000 train + 840 conflicting Val reference)
FEATURE_CACHE = FEATURE_DIR / "roadvehicles_matrix_c_hard.pt"
NEED_POTER = any(m.startswith("poter") for m in METHODS)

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

if NEED_POTER and FEATURE_CACHE.exists():
    from ot_reweight import compute_ot_potentials, compute_sample_weights
    cache = torch.load(FEATURE_CACHE, map_location="cpu", weights_only=False)
    f_star = compute_ot_potentials(
        cache["X_train"], cache["y_train"], cache["X_val"], cache["y_val"],
        reg_scale=REG_SCALE, device="cuda:0",
    )
    ROLES_FLAT = [
        "A","A","A","N","C","N","C","C",
        "A","C","A","A","C","N","N","C",
        "A","C","N","A","A","N","C","C",
        "C","C","N","C","C","C","A","A",
    ]
    train_roles = meta_df[meta_df["split"] == 0].reset_index(drop=True)["group_id"].map(lambda g: ROLES_FLAT[int(g)]).to_numpy()
    ot_diag = []
    print("\n=== Matrix C-Hard OT Weight Diagnostics (clip_cap=20.0) ===")
    for fp in [0.05, 0.1, 0.2, 0.3, 0.5]:
        w = compute_sample_weights(f_star, cache["y_train"], f_power=fp, clip_cap=CLIP_CAP)
        mA = float(w[train_roles == "A"].mean())
        mN = float(w[train_roles == "N"].mean())
        mC = float(w[train_roles == "C"].mean())
        ess = float((w.sum() ** 2) / (w ** 2).sum())
        ot_diag.append({
            "f_power": fp, "mean_A": round(mA, 4), "mean_N": round(mN, 4), "mean_C": round(mC, 4),
            "ratio_C_over_A": round(mC / max(mA, 1e-12), 3),
            "max_w": round(float(w.max()), 3), "ess": round(ess, 1), "ess_pct": round(100.0 * ess / len(w), 2),
        })
        print(
            f"  alpha={fp:4.2f}: [A]={mA:.3f} | [N]={mN:.3f} | [C]={mC:.3f} | "
            f"[C]/[A]={mC/max(mA,1e-12):5.2f}x | max_w={w.max():5.2f} | ESS={ess:6.1f}/{len(w)} ({100*ess/len(w):.1f}%)"
        )
    (PROFILE_RESULTS_DIR / "ot_matrix_c_hard_diagnostics.json").write_text(json.dumps(ot_diag, indent=2), encoding="utf-8")
    del cache
"""
        ),
        md("## 5. Huấn luyện Song Song T4 ×2 (ERM, GroupDRO, POTER α=0.1, POTER α=0.3 × Seeds 1–3)"),
        code(
            r"""# Build ordered work queue: finish Seed 1 across all methods first, then Seed 2, then Seed 3!
jobs = []
for seed in SEEDS:
    for m_spec in METHODS:
        if m_spec == "erm":
            method, f_power, run_name = "erm", None, f"erm_s{seed}"
        elif m_spec == "groupdro":
            method, f_power, run_name = "groupdro", None, f"groupdro_s{seed}"
        elif m_spec.startswith("poter_"):
            fp = float(m_spec.split("_", 1)[1])
            fp_tag = str(fp).replace(".", "p")
            method, f_power, run_name = "poter", fp, f"poter_f{fp_tag}_s{seed}"
        else:
            raise ValueError(f"Unsupported method spec: {m_spec}")
        jobs.append({
            "method_key": m_spec,
            "method": method,
            "f_power": f_power,
            "seed": seed,
            "run_name": run_name,
            "run_dir": PROFILE_RESULTS_DIR / run_name,
        })

job_queue = queue.Queue()
pending_count = 0
for j in jobs:
    if (j["run_dir"] / "test_eval.json").is_file():
        print(f"SKIP (already done): {j['run_name']}")
    else:
        job_queue.put(j)
        pending_count += 1

print(f"\nQueued {pending_count}/{len(jobs)} jobs across {GPU_COUNT} GPU(s)...")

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
            "--rv-dir", str(HARD_RV_DIR),
            "--run-dir", str(job["run_dir"]),
            "--seed", str(job["seed"]),
            "--epochs", str(CFG["epochs"]),
            "--batch-size", str(CFG["batch_size"]),
            "--lr", str(CFG["lr"]),
            "--weight-decay", str(CFG["weight_decay"]),
            "--eval-every", str(CFG["eval_every"]),
            "--num-workers", str(NUM_WORKERS_PER_GPU),
            "--max-hours", f"{remaining_h:.2f}",
        ]
        if job["method"] == "poter":
            cmd += [
                "--cache", str(FEATURE_CACHE),
                "--f-power", str(job["f_power"]),
                "--clip-cap", str(CLIP_CAP),
                "--reg-scale", str(REG_SCALE),
            ]
        elif job["method"] == "groupdro":
            cmd += ["--robust-step-size", str(ROBUST_STEP_SIZE)]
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
print(f"\nAll GPU workers finished in {total_min:.1f} min ({len(completed_jobs)} newly completed, {len(worker_errors)} failed).")
if worker_errors:
    raise RuntimeError(f"Some jobs failed: {worker_errors}")
"""
        ),
        md("## 6. Đánh giá tự động $\\text{DFR}^{\\text{Val}}$ (Zero-Leakage, trên cả ERM-last & ERM-best)"),
        code(
            r"""# Exact Kirichenko et al. (ICLR 2023) DFR^Val protocol matching scripts/run_dfr_roadvehicles.py:
#   - Freeze 2,048-D ResNet-50 features from each ERM seed (both last_training.pt and best_validation.pt)
#   - Stratified 50/50 split of balanced Val (30/group fit, 30/group tune) -> select (penalty, C) by 32-group Val WGA
#   - Refit logistic regression on full balanced Val (1,920) -> evaluate ONCE on Test (2,880)
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

DFR_C_GRID = [1.0, 0.7, 0.3, 0.1, 0.07, 0.03, 0.01, 0.003, 0.001]
CLASSES = ("car", "motorcycle", "truck", "bicycle")
BACKGROUNDS = ("highway", "parking_lot", "downtown", "bridge", "construction_site", "desert_road", "park", "forest_path")
ROLES_FLAT = [
    "A","A","A","N","C","N","C","C",
    "A","C","A","A","C","N","N","C",
    "A","C","N","A","A","N","C","C",
    "C","C","N","C","C","C","A","A",
]

class _EvalDS(Dataset):
    def __init__(self, df, root_dir):
        self.df = df.reset_index(drop=True)
        self.root_dir = root_dir
        self.tf = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.CenterCrop((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
    def __len__(self):
        return len(self.df)
    def __getitem__(self, i):
        r = self.df.iloc[i]
        img = PIL.Image.open(self.root_dir / r["img_filename"]).convert("RGB")
        return self.tf(img), int(r["y"]), int(r["y"]) * 8 + int(r["place"]), int(r["img_id"])

def _dfr_metrics(y_true, y_pred, g):
    overall = 100.0 * float((y_true == y_pred).mean())
    pg = [100.0 * float((y_true[g == gid] == y_pred[g == gid]).mean()) for gid in range(32)]
    wg = int(np.argmin(pg))
    return overall, pg[wg], wg, pg

def _fit_lr(x_tr, y_tr, penalty, c_val, seed):
    if penalty == "l2":
        clf = LogisticRegression(penalty="l2", C=c_val, solver="lbfgs", max_iter=2000, random_state=seed)
    else:
        clf = LogisticRegression(penalty="l1", C=c_val, solver="liblinear", max_iter=1000, random_state=seed)
    clf.fit(x_tr, y_tr)
    return clf

@torch.inference_mode()
def _extract_backbone_feats(ckpt_path, val_loader, test_loader, device):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = torchvision.models.resnet50(weights=None)
    model.fc = torch.nn.Linear(model.fc.in_features, 4)
    model.load_state_dict(ckpt["model"])
    backbone = torch.nn.Sequential(*list(model.children())[:-1]).to(device).eval()

    def _run(loader):
        fs, ys, gs, ids = [], [], [], []
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            for x, y, g, iid in loader:
                f = backbone(x.to(device, non_blocking=True)).flatten(1).float().cpu().numpy()
                fs.append(f); ys.append(y.numpy()); gs.append(g.numpy()); ids.append(iid.numpy())
        return np.concatenate(fs), np.concatenate(ys), np.concatenate(gs), np.concatenate(ids)

    return _run(val_loader), _run(test_loader), int(ckpt.get("epoch", -1))

dfr_device = torch.device("cuda:0")
val_df_dfr = meta_df[meta_df["split"] == 1].reset_index(drop=True)
test_df_dfr = meta_df[meta_df["split"] == 2].reset_index(drop=True)
val_loader_dfr = DataLoader(_EvalDS(val_df_dfr, HARD_RV_DIR), batch_size=256, shuffle=False, num_workers=2, pin_memory=True)
test_loader_dfr = DataLoader(_EvalDS(test_df_dfr, HARD_RV_DIR), batch_size=256, shuffle=False, num_workers=2, pin_memory=True)

for ckpt_tag, ckpt_file in [("dfr_val_erm_last", "last_training.pt"), ("dfr_val_erm_best", "best_validation.pt")]:
    for seed in SEEDS:
        erm_ckpt = PROFILE_RESULTS_DIR / f"erm_s{seed}" / ckpt_file
        if not erm_ckpt.is_file():
            continue
        out_dir = PROFILE_RESULTS_DIR / f"{ckpt_tag}_s{seed}"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_json = out_dir / "test_eval.json"
        if out_json.is_file():
            print(f"SKIP DFR (already done): {out_dir.name}")
            continue

        t_dfr = time.monotonic()
        (xv, yv, gv, idv), (xt, yt, gt, idt), src_ep = _extract_backbone_feats(erm_ckpt, val_loader_dfr, test_loader_dfr, dfr_device)

        # Stratified 50/50 Val split (zero test leakage)
        rng_s = np.random.default_rng(1000 + seed)
        fit_idx, tune_idx = [], []
        for gid in range(32):
            idx = rng_s.permutation(np.where(gv == gid)[0])
            fit_idx.append(idx[: len(idx) // 2])
            tune_idx.append(idx[len(idx) // 2 :])
        fit_idx, tune_idx = np.concatenate(fit_idx), np.concatenate(tune_idx)

        sc_half = StandardScaler()
        x_fit_s = sc_half.fit_transform(xv[fit_idx])
        x_tune_s = sc_half.transform(xv[tune_idx])
        best_hp, best_key = None, (-1.0, -1.0)
        for penalty in ("l2", "l1"):
            for c_val in DFR_C_GRID:
                clf = _fit_lr(x_fit_s, yv[fit_idx], penalty, c_val, seed)
                t_avg, t_wga, _, _ = _dfr_metrics(yv[tune_idx], clf.predict(x_tune_s), gv[tune_idx])
                if (t_wga, t_avg) > best_key:
                    best_key = (t_wga, t_avg)
                    best_hp = (penalty, c_val, t_avg, t_wga)

        penalty, c_val, tune_avg, tune_wga = best_hp
        sc_full = StandardScaler()
        clf_full = _fit_lr(sc_full.fit_transform(xv), yv, penalty, c_val, seed)
        probs = clf_full.predict_proba(sc_full.transform(xt))
        preds = probs.argmax(axis=1)
        confs = probs.max(axis=1)
        test_avg, test_wga, test_wg, test_pg = _dfr_metrics(yt, preds, gt)

        rm = {
            name: round(float(np.mean([test_pg[g] for g in range(32) if ROLES_FLAT[g] == code])), 4)
            for code, name in [("A", "aligned"), ("N", "neutral"), ("C", "conflicting")]
        }
        res = {
            "run_name": out_dir.name,
            "method": ckpt_tag,
            "seed": seed,
            "source_erm_checkpoint": str(erm_ckpt.name),
            "source_erm_epoch": src_ep,
            "selected_penalty": penalty,
            "selected_C": c_val,
            "val_avg_percent": round(tune_avg, 4),
            "val_wga_percent": round(tune_wga, 4),
            "test_avg_percent": round(test_avg, 4),
            "test_wga_percent": round(test_wga, 4),
            "test_worst_group": f"g{test_wg} ({CLASSES[test_wg // 8]}/{BACKGROUNDS[test_wg % 8]})",
            "role_means_percent": rm,
            "shortcut_gap_A_minus_C_pp": round(rm["aligned"] - rm["conflicting"], 4),
            "per_group_test_acc_percent": [round(x, 4) for x in test_pg],
            "metadata_sha256": hard_sha,
            "runtime_minutes": round((time.monotonic() - t_dfr) / 60.0, 2),
        }
        out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")
        pd.DataFrame({
            "img_id": idt, "y_true": yt, "y_pred": preds, "group_id": gt,
            "correct": (yt == preds).astype(int), "confidence": np.round(confs, 6),
        }).to_csv(out_dir / "test_predictions.csv", index=False)
        print(
            f"DONE {out_dir.name} ({penalty}, C={c_val}) | Val-Tune WGA={tune_wga:.2f}% | "
            f"Test Avg={test_avg:.2f}% | Test WGA={test_wga:.2f}% ({res['test_worst_group']}) | "
            f"[A]={rm['aligned']:.2f}% [C]={rm['conflicting']:.2f}%"
        )
"""
        ),
        md("## 7. Bảng Tổng Hợp 3-Seed (`mean ± SD`), So Sánh với Matrix C Gốc & Heatmap 4×8"),
        code(
            r"""METHOD_ORDER = [
    ("erm", "Plain ERM"),
    ("dfr_val_erm_last", "DFR^Val (ERM-last)"),
    ("dfr_val_erm_best", "DFR^Val (ERM-best)"),
    ("poter_f0p1", "POTER (alpha=0.1)"),
    ("poter_f0p3", "POTER (alpha=0.3)"),
    ("groupdro", "GroupDRO (Oracle)"),
]

per_seed_rows = []
method_runs = {k: [] for k, _ in METHOD_ORDER}

for p in sorted(PROFILE_RESULTS_DIR.glob("*/test_eval.json")):
    d = json.loads(p.read_text(encoding="utf-8"))
    rname = p.parent.name
    mkey = rname.rsplit("_s", 1)[0]
    if mkey not in method_runs:
        method_runs[mkey] = []
    method_runs[mkey].append(d)
    per_seed_rows.append({
        "Method": mkey,
        "Seed": d["seed"],
        "Best Ep": d.get("best_epoch", d.get("source_erm_epoch", "")),
        "Val WGA (%)": round(d["val_wga_percent"], 2),
        "Test Avg (%)": round(d["test_avg_percent"], 2),
        "Test WGA (%)": round(d["test_wga_percent"], 2),
        "[A] (%)": round(d["role_means_percent"]["aligned"], 2),
        "[N] (%)": round(d["role_means_percent"]["neutral"], 2),
        "[C] (%)": round(d["role_means_percent"]["conflicting"], 2),
        "Gap [A]-[C]": round(d["shortcut_gap_A_minus_C_pp"], 2),
        "Worst Test Group": d["test_worst_group"],
        "Min": d.get("runtime_minutes", 0.0),
    })

per_seed_df = pd.DataFrame(per_seed_rows)
per_seed_df.to_csv(PROFILE_RESULTS_DIR / "summary_matrix_c_hard_per_seed.csv", index=False)
print("=== PER-SEED RESULTS (Matrix C-Hard |", PROFILE, ") ===")
print(per_seed_df.to_string(index=False))

def _fmt_ms(vals):
    if len(vals) == 1:
        return f"{vals[0]:.2f}"
    return f"{np.mean(vals):.2f} +- {np.std(vals, ddof=1):.2f}"

erm_mean_wga = float(np.mean([d["test_wga_percent"] for d in method_runs["erm"]])) if method_runs["erm"] else None
agg_rows = []
agg_json = {"profile": PROFILE, "hyperparameters": CFG, "metadata_sha256": hard_sha, "methods": {}}

for mkey, label in METHOD_ORDER:
    runs = method_runs.get(mkey, [])
    if not runs:
        continue
    avgs = [d["test_avg_percent"] for d in runs]
    wgas = [d["test_wga_percent"] for d in runs]
    mAs = [d["role_means_percent"]["aligned"] for d in runs]
    mNs = [d["role_means_percent"]["neutral"] for d in runs]
    mCs = [d["role_means_percent"]["conflicting"] for d in runs]
    gaps = [d["shortcut_gap_A_minus_C_pp"] for d in runs]
    delta = (float(np.mean(wgas)) - erm_mean_wga) if erm_mean_wga is not None else 0.0
    agg_rows.append({
        "Method": label,
        "N": len(runs),
        "Test Avg (%)": _fmt_ms(avgs),
        "Test WGA (%)": _fmt_ms(wgas),
        "Delta WGA vs ERM": f"{delta:+.2f} pp" if mkey != "erm" else "--",
        "[A] (%)": _fmt_ms(mAs),
        "[N] (%)": _fmt_ms(mNs),
        "[C] (%)": _fmt_ms(mCs),
        "Gap [A]-[C]": _fmt_ms(gaps),
    })
    agg_json["methods"][mkey] = {
        "label": label,
        "n_seeds": len(runs),
        "test_avg_mean": round(float(np.mean(avgs)), 4),
        "test_avg_sd": round(float(np.std(avgs, ddof=1)), 4) if len(avgs) > 1 else 0.0,
        "test_wga_mean": round(float(np.mean(wgas)), 4),
        "test_wga_sd": round(float(np.std(wgas, ddof=1)), 4) if len(wgas) > 1 else 0.0,
        "delta_wga_vs_erm_pp": round(delta, 4),
        "aligned_mean": round(float(np.mean(mAs)), 4),
        "neutral_mean": round(float(np.mean(mNs)), 4),
        "conflicting_mean": round(float(np.mean(mCs)), 4),
        "gap_A_minus_C_mean": round(float(np.mean(gaps)), 4),
        "mean_per_group_test_acc": [round(float(x), 4) for x in np.mean([d["per_group_test_acc_percent"] for d in runs], axis=0)],
    }

(PROFILE_RESULTS_DIR / "summary_matrix_c_hard_aggregate.json").write_text(json.dumps(agg_json, indent=2), encoding="utf-8")
agg_df = pd.DataFrame(agg_rows)
print("\n=== AGGREGATE BENCHMARK TABLE (Matrix C-Hard |", PROFILE, ") ===")
print(agg_df.to_string(index=False))

print("\n=== REFERENCE: Matrix C-Moderate (Paper Table 1, 3-seed mean, 53.5% BG Ceiling) ===")
print("  Plain ERM          : Test Avg=90.02% | Test WGA=77.78% | [A]=91.61% [C]=89.07% | Gap=+2.54 pp")
print("  DFR^Val (ERM-last) : Test Avg=91.47% | Test WGA=82.59% | [A]=91.67% [C]=91.59% | Gap=+0.08 pp (+4.81 pp WGA)")
print("  POTER (alpha=0.1)  : Test Avg=90.30% | Test WGA=82.96% | [A]=89.11% [C]=91.51% | Gap=-2.40 pp (+5.18 pp WGA)")
print("  GroupDRO (Oracle)  : Test Avg=91.32% | Test WGA=81.85% | [A]=90.96% [C]=92.22% | Gap=-1.26 pp (+4.07 pp WGA)")

# Side-by-side 4x8 Test Accuracy Heatmaps (seed-averaged)
plot_items = [(k, lbl) for k, lbl in METHOD_ORDER if method_runs.get(k)]
if plot_items:
    n_p = len(plot_items)
    fig, axes = plt.subplots(1, n_p, figsize=(4.5 * n_p, 4.2), constrained_layout=True)
    if n_p == 1:
        axes = [axes]
    BG_SHORT = ["Hwy", "ParkLot", "Dwntwn", "Bridge", "Constr", "Desert", "Park", "Forest"]
    ROLES_2D = [
        ["A","A","A","N","C","N","C","C"],
        ["A","C","A","A","C","N","N","C"],
        ["A","C","N","A","A","N","C","C"],
        ["C","C","N","C","C","C","A","A"],
    ]
    for ax, (mkey, lbl) in zip(axes, plot_items):
        mat = np.array(agg_json["methods"][mkey]["mean_per_group_test_acc"]).reshape(4, 8)
        im = ax.imshow(mat, vmin=55, vmax=100, cmap="RdYlGn")
        ax.set_title(f"{lbl}\nAvg={agg_json['methods'][mkey]['test_avg_mean']:.1f}% | WGA={agg_json['methods'][mkey]['test_wga_mean']:.1f}%", fontsize=10, fontweight="bold")
        ax.set_xticks(range(8)); ax.set_xticklabels(BG_SHORT, rotation=35, ha="right", fontsize=8)
        ax.set_yticks(range(4)); ax.set_yticklabels(["Car", "Moto", "Truck", "Bike"], fontsize=9)
        for r in range(4):
            for c in range(8):
                val = mat[r, c]
                ax.text(c, r, f"{val:.0f}\n[{ROLES_2D[r][c]}]", ha="center", va="center", fontsize=7,
                        color="white" if val < 70 else "black", fontweight="bold" if ROLES_2D[r][c] == "C" else "normal")
    fig.colorbar(im, ax=axes, shrink=0.82, label="Test Accuracy (%)")
    fig_path = PROFILE_RESULTS_DIR / "matrix_c_hard_4x8_heatmaps.png"
    fig.savefig(fig_path, dpi=180)
    plt.close(fig)
    print(f"\nSaved 4x8 comparison heatmap -> {fig_path}")
"""
        ),
        md("## 8. Đóng gói Backup Archive (`.zip`) để tải về máy / đẩy vào bài báo"),
        code(
            r"""archive_path = WORK_ROOT / f"matrix-c-hard-full-benchmark-{PROFILE}-backup.zip"
with zipfile.ZipFile(archive_path, "w", zipfile.ZIP_DEFLATED) as zf:
    for p in sorted(PROFILE_RESULTS_DIR.rglob("*")):
        if not p.is_file():
            continue
        if (not INCLUDE_LAST_CKPTS_IN_ZIP) and p.name == "last_training.pt":
            continue
        zf.write(p, p.relative_to(PROFILE_RESULTS_DIR).as_posix())

print(f"Archive ready: {archive_path} ({archive_path.stat().st_size / 1e6:.2f} MB)")
print("Done! Download this .zip from Kaggle Output tab -> extract into results/matrix_c_hard/ on your PC.")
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
    out_path = repo_root / "notebooks" / "matrix_c_hard_full_benchmark_2gpu_kaggle.ipynb"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(nb, indent=2, ensure_ascii=False), encoding="utf-8")

    # Verify JSON + AST of every code cell + embedded zip payload integrity
    parsed = json.loads(out_path.read_text(encoding="utf-8"))
    code_cells = [c for c in parsed["cells"] if c["cell_type"] == "code"]
    for idx, cell in enumerate(code_cells):
        ast.parse("".join(cell["source"]))
    with zipfile.ZipFile(io.BytesIO(base64.b64decode(payload)), "r") as zf:
        bundled = sorted(zf.namelist())
    assert "scripts/fast_matrix_c_hard_worker.py" in bundled
    assert "extract_features.py" in bundled
    assert "ot_reweight.py" in bundled
    print(f"Wrote {out_path} ({out_path.stat().st_size / 1024:.1f} KB, {len(code_cells)} code cells verified via AST)")
    print(f"Embedded {len(bundled)} files in POTER payload (including fast_matrix_c_hard_worker.py).")


if __name__ == "__main__":
    main()
