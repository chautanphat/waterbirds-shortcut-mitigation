"""Package the local POTER source (with RoadVehicles 4x8 support) into a ready-to-run Kaggle/Local notebook."""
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
    root / "scripts/kaggle_roadvehicles.py",
    root / "scripts/summarize_roadvehicles.py",
    root / "scripts/training_checkpoint.py",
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


cells = [
    md(
        """# POTER on RoadVehicles 4×8 (32 Groups) — Training & Evaluation Notebook

Notebook này chạy được trên **cả Kaggle lẫn máy local (Jupyter / VS Code)**:
- **Trên Kaggle:** Chọn Accelerator **GPU T4 x2** (hoặc P100), bật **Internet ON**, và Add Input là dataset chứa `RoadVehicles_4x8_POTER_final.zip` (hoặc thư mục đã giải nén).
- **Trên máy local:** Đặt file `RoadVehicles_4x8_POTER_final.zip` ở Desktop (hoặc chỉ định `DATASET_ZIP_OR_DIR` ở Cell 2) và chạy lần lượt các cell.

### Quy trình thực hiện
1. Tự động giải nén source code POTER (khi chạy trên Kaggle) và kiểm tra GPU.
2. Tự động tìm bộ dữ liệu **RoadVehicles 4×8** (`metadata.csv` + `reference_config.json` với **840 ảnh `ref`** thuộc 14 nhóm `bias_conflicting` trích từ `val`).
3. Trích xuất feature ResNet-50 (ImageNet pretrained) cho `train` (7.200 ảnh) và `ref` (840 ảnh), đồng thời kiểm tra phân bố trọng số Optimal Transport (OT).
4. Chạy **probe 2 epoch** để đo tốc độ & VRAM.
5. Huấn luyện **POTER** (có checkpoint resume từng epoch, chọn `best_validation.pt` theo **32-group Validation WGA**).
6. (Tùy chọn) Huấn luyện **ERM** cùng cấu hình để so sánh công bằng với POTER.
7. Tổng hợp kết quả Test Average Accuracy, **Test 32-group WGA**, và vẽ heatmap độ chính xác 4×8 theo từng nhóm.
"""
    ),
    code(
        '''import base64, io, json, os, pathlib, shutil, subprocess, sys, zipfile

IS_KAGGLE = pathlib.Path("/kaggle/working").exists()

if IS_KAGGLE:
    WORK_ROOT = pathlib.Path("/kaggle/working")
    POTER_ROOT = WORK_ROOT / "POTER"
    POTER_ROOT.mkdir(parents=True, exist_ok=True)
    payload = "'''
        + payload
        + '''"
    with zipfile.ZipFile(io.BytesIO(base64.b64decode(payload))) as z:
        z.extractall(POTER_ROOT)
    DATA_DIR = WORK_ROOT / "poter-data"
    FEATURE_DIR = WORK_ROOT / "poter-features"
    RESULTS_DIR = WORK_ROOT / "poter-results"
else:
    # Local execution inside the POTER repository
    cwd = pathlib.Path.cwd().resolve()
    candidates = [
        cwd / "baselines" / "poter",
        cwd.parent / "baselines" / "poter",
        cwd,
    ]
    POTER_ROOT = next((p for p in candidates if (p / "extract_features.py").is_file()), None)
    assert POTER_ROOT is not None, f"Could not locate baselines/poter from {cwd}"
    REPO_ROOT = POTER_ROOT.parents[1]
    WORK_ROOT = REPO_ROOT / "outputs" / "poter_roadvehicles_run"
    DATA_DIR = WORK_ROOT / "data"
    FEATURE_DIR = WORK_ROOT / "features"
    RESULTS_DIR = WORK_ROOT / "results"

for d in (DATA_DIR, FEATURE_DIR, RESULTS_DIR):
    d.mkdir(parents=True, exist_ok=True)

os.chdir(POTER_ROOT)
if str(POTER_ROOT) not in sys.path:
    sys.path.insert(0, str(POTER_ROOT))

import numpy as np
import pandas as pd
import torch, torchvision, scipy, sklearn, tqdm, PIL

print("Environment:", "Kaggle" if IS_KAGGLE else "Local")
print("POTER_ROOT :", POTER_ROOT)
print("WORK_ROOT  :", WORK_ROOT)
print("PyTorch    :", torch.__version__, "| CUDA available:", torch.cuda.is_available())
assert torch.cuda.is_available(), "CUDA GPU is required! Enable GPU in Kaggle Settings or install CUDA PyTorch."
VRAM_GB = torch.cuda.get_device_properties(0).total_memory / 1024**3
print(f"GPU        : {torch.cuda.get_device_name(0)} ({VRAM_GB:.2f} GB VRAM)")
'''
    ),
    md(
        """## 1. Cấu hình thực nghiệm (chỉnh tại đây)

- Mặc định chọn `EPOCHS = 50, LR = 1e-4, WEIGHT_DECAY = 1e-2` (hội tụ nhanh và sạch trên 7.200 ảnh RoadVehicles).
- Nếu muốn chạy đúng preset giống Waterbirds (`300 epochs, lr=1e-5, wd=1.0`), chỉ cần đổi 3 biến tương ứng bên dưới.
- `BATCH_SIZE` tự động đặt `128` trên GPU >= 12 GB (Kaggle T4/P100) và `64` trên GPU 6–8 GB (ví dụ RTX 4050 Laptop).
"""
    ),
    code(
        """# === EXPERIMENT CONFIGURATION ===
SEEDS = [1]                      # Đổi thành [1, 2, 3] để chạy đủ 3 seed
EPOCHS = 50                      # Gợi ý: 50 (nhanh), 100 (kỹ), hoặc 300 (preset Waterbirds)
BATCH_SIZE = 128 if VRAM_GB >= 12 else 64
LR = 1e-4                        # Preset Waterbirds: 1e-5
WEIGHT_DECAY = 1e-2              # Preset Waterbirds: 1.0
AUGMENT_DATA = True              # RandomResizedCrop(224) + ColorJitter + HorizontalFlip

# POTER Optimal Transport hyperparameters (giống cấu hình Waterbirds chuẩn)
F_POWER = 0.1
CLIP_CAP = 20.0
REG_SCALE = 0.03

# So sánh công bằng với plain ERM (cùng backbone, seed, lr, wd, augmentation)
RUN_ERM_BASELINE = True

# Session time budget (giờ) cho checkpoint tự động dừng an toàn trước khi hết quota Kaggle
MAX_HOURS_PER_RUN = 9.5
GPU_ID = 0

# Tùy chọn: chỉ định thủ công đường dẫn tới RoadVehicles_4x8_POTER_final.zip hoặc thư mục chứa metadata.csv
# Để None để notebook tự động tìm trong /kaggle/input/ hoặc Desktop / workspace.
DATASET_ZIP_OR_DIR = None

print(
    f"Config: seeds={SEEDS}, epochs={EPOCHS}, batch_size={BATCH_SIZE}, "
    f"lr={LR}, wd={WEIGHT_DECAY}, augment={AUGMENT_DATA}, "
    f"OT=(f_power={F_POWER}, clip_cap={CLIP_CAP}, reg_scale={REG_SCALE})"
)
"""
    ),
    md(
        """## 2. Nạp bộ dữ liệu RoadVehicles 4×8 & kiểm tra tập `ref`

Cell này tự động tìm:
- Thư mục đã giải nén sẵn (ví dụ `/kaggle/input/<dataset>/data/final_dataset/metadata.csv`), hoặc
- File nén `RoadVehicles_4x8_POTER_final.zip` (trên `/kaggle/input/` hoặc Desktop).

Sau đó kiểm tra đủ **12.000 ảnh**, **32 nhóm**, và đọc trực tiếp cấu hình tập `ref` từ `reference_config.json`.
"""
    ),
    code(
        """def locate_roadvehicles_source(override=None):
    if override is not None:
        p = pathlib.Path(override)
        assert p.exists(), f"DATASET_ZIP_OR_DIR not found: {p}"
        return p

    # 1. Check if already prepared in DATA_DIR/roadvehicles
    prepared = DATA_DIR / "roadvehicles"
    for sub in (prepared, prepared / "data" / "final_dataset"):
        if (sub / "metadata.csv").is_file():
            return sub

    # 2. Search Kaggle input directories (followlinks=True handles symlinked Kaggle mounts)
    kaggle_input = pathlib.Path("/kaggle/input")
    if kaggle_input.is_dir():
        meta_hits = []
        zip_hits = []
        for dirpath, _dirnames, filenames in os.walk(kaggle_input, followlinks=True):
            dp = pathlib.Path(dirpath)
            if "metadata.csv" in filenames:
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

    # 3. Search local workspace & Desktop
    local_candidates = [
        pathlib.Path.cwd() / "road_vehicles_4x8_poter" / "data" / "final_dataset",
        POTER_ROOT.parents[1] / "road_vehicles_4x8_poter" / "data" / "final_dataset",
        POTER_ROOT.parents[2] / "RoadVehicles_4x8_POTER_final.zip",
        pathlib.Path.home() / "Desktop" / "RoadVehicles_4x8_POTER_final.zip",
    ]
    for cand in local_candidates:
        if cand.is_dir() and (cand / "metadata.csv").is_file():
            return cand
        if cand.is_file():
            return cand

    kaggle_listing = sorted(str(p) for p in kaggle_input.iterdir()) if kaggle_input.is_dir() else []
    raise FileNotFoundError(
        "Không tìm thấy RoadVehicles_4x8_POTER_final.zip hoặc metadata.csv. "
        f"/kaggle/input hiện có: {kaggle_listing}. "
        "Hãy bấm '+ Add Input' để thêm dataset RoadVehicles vào Kaggle hoặc gán đường dẫn vào DATASET_ZIP_OR_DIR ở Cell 2."
    )


src = locate_roadvehicles_source(DATASET_ZIP_OR_DIR)
print("Found RoadVehicles source:", src)

rv_target = DATA_DIR / "roadvehicles"
if src.is_file() and src.suffix.lower() == ".zip":
    meta_expected = rv_target / "data" / "final_dataset" / "metadata.csv"
    if not meta_expected.is_file() and not (rv_target / "metadata.csv").is_file():
        print(f"Extracting {src} -> {rv_target} ...")
        rv_target.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(src, "r") as zf:
            members = [m for m in zf.namelist() if m.startswith("data/final_dataset/") or m == "metadata.csv"]
            if not members:
                members = zf.namelist()
            zf.extractall(rv_target, members=members)
        print("Extraction complete.")
elif src.is_dir():
    if src.resolve() != rv_target.resolve() and not (rv_target / "metadata.csv").is_file() and not (rv_target / "data" / "final_dataset" / "metadata.csv").is_file():
        if rv_target.exists() or rv_target.is_symlink():
            if rv_target.is_symlink():
                rv_target.unlink()
        try:
            os.symlink(src.resolve(), rv_target, target_is_directory=True)
            print(f"Symlinked {rv_target} -> {src.resolve()}")
        except OSError:
            print(f"Symlink unavailable; copying {src} -> {rv_target} ...")
            shutil.copytree(src, rv_target, dirs_exist_ok=True)

from data.roadvehicles_dataset import resolve_roadvehicles_dir
RV_DIR = pathlib.Path(resolve_roadvehicles_dir(rv_target))
META_PATH = RV_DIR / "metadata.csv"
REF_CFG_PATH = RV_DIR / "reference_config.json"

meta_df = pd.read_csv(META_PATH)
meta_df["group_id"] = meta_df["y"] * 8 + meta_df["place"]
print(f"Dataset dir : {RV_DIR}")
print(f"Total images: {len(meta_df)} | Splits: {meta_df['split'].value_counts().sort_index().to_dict()} (0=train, 1=val, 2=test)")
print(f"Unique classes: {sorted(meta_df['y'].unique().tolist())} | Unique groups: {meta_df['group_id'].nunique()}")

assert len(meta_df) == 12000, f"Expected 12000 rows, got {len(meta_df)}"
assert meta_df["group_id"].nunique() == 32, "Missing groups!"

if REF_CFG_PATH.is_file():
    ref_cfg = json.loads(REF_CFG_PATH.read_text(encoding="utf-8"))
    REF_PER_GROUP_CLI = ref_cfg["poter_ref_per_group_cli_arg"]
    print(f"Reference config loaded: mode={ref_cfg.get('protocol_mode')}, total_ref={ref_cfg.get('total_reference_count')}")
    print(f"  Class counts : {ref_cfg.get('class_counts')}")
    print(f"  Selected gids: {ref_cfg.get('selected_group_ids')}")
else:
    REF_PER_GROUP_CLI = "0:0,1:0,2:0,3:0,4:60,5:0,6:60,7:60,8:0,9:60,10:0,11:0,12:60,13:0,14:0,15:60,16:0,17:60,18:0,19:0,20:0,21:0,22:60,23:60,24:60,25:60,26:0,27:60,28:60,29:60,30:0,31:0"
    print("Using default 14-group bias_conflicting ref_per_group.")
print("CLI --ref_per_group:", REF_PER_GROUP_CLI)
"""
    ),
    md(
        """## 3. Trích xuất Feature ResNet-50 & Kiểm tra Trọng số OT của POTER

- Dùng `ResNet-50` pretrained ImageNet trích đặc trưng 2048 chiều cho **7.200 ảnh train** và **840 ảnh ref** (rút từ `val` theo `reference_config.json`).
- Sau đó chạy thử Sinkhorn OT để xem trọng số trung bình mà POTER gán cho nhóm `bias_conflicting` vs `neutral` vs `bias_aligned` (nếu POTER hoạt động đúng, nhóm `bias_conflicting` sẽ có trọng số cao hơn hẳn `bias_aligned`).
"""
    ),
    code(
        """FEATURE_CACHE = FEATURE_DIR / "roadvehicles_standard.pt"

if not FEATURE_CACHE.exists():
    cmd = [
        sys.executable, "extract_features.py",
        "--dataset", "RoadVehicles",
        "--data_dir", str(DATA_DIR),
        "--ref_per_group", REF_PER_GROUP_CLI,
        "--ref_seed", "0",
        "--output", str(FEATURE_CACHE),
        "--batch_size", "32",
        "--gpu", str(GPU_ID),
    ]
    print("Running:", " ".join(cmd))
    subprocess.run(cmd, check=True)
else:
    print("Using existing feature cache:", FEATURE_CACHE)

# Diagnostic: verify cache & inspect OT sample weights by group role
from ot_reweight import compute_ot_potentials, compute_sample_weights

cache = torch.load(FEATURE_CACHE, map_location="cpu", weights_only=False)
print("Cache shapes -> X_train:", cache["X_train"].shape, "| X_ref:", cache["X_val"].shape)
f_star = compute_ot_potentials(
    cache["X_train"], cache["y_train"],
    cache["X_val"], cache["y_val"],
    reg_scale=REG_SCALE,
    device=f"cuda:{GPU_ID}",
)
w_ot = compute_sample_weights(f_star, cache["y_train"], f_power=F_POWER, clip_cap=CLIP_CAP)
print(f"OT sample weights -> min={w_ot.min():.4f}, mean={w_ot.mean():.4f}, max={w_ot.max():.4f}")

rpg_csv = RV_DIR / "ref_per_group.csv"
if rpg_csv.is_file():
    rpg_df = pd.read_csv(rpg_csv)
    role_map = dict(zip(rpg_df["group_id"], rpg_df["role"]))
    train_meta = meta_df[meta_df["split"] == 0].reset_index(drop=True)
    train_roles = train_meta["group_id"].map(role_map)
    for role in ("bias_conflicting", "neutral", "bias_aligned"):
        m = (train_roles == role).to_numpy()
        if m.any():
            print(f"  Mean OT weight [{role:16s}] (n={m.sum():4d}): {w_ot[m].mean():.4f}")
del cache
"""
    ),
    md(
        """## 4. Probe Run nhanh (2 epochs)
Kiểm tra tốc độ mỗi epoch, peak VRAM, và xác nhận đủ 32 nhóm trên val/test trước khi chạy full training.
"""
    ),
    code(
        r"""probe_dir = RESULTS_DIR / "probe_poter_2ep"
if not (probe_dir / "log.txt").exists():
    cmd = [
        sys.executable, "scripts/kaggle_roadvehicles.py",
        "--method", "poter",
        "--data-dir", str(DATA_DIR),
        "--cache", str(FEATURE_CACHE),
        "--run-dir", str(probe_dir),
        "--seed", "1",
        "--epochs", "2",
        "--batch-size", str(BATCH_SIZE),
        "--lr", str(LR),
        "--weight-decay", str(WEIGHT_DECAY),
        "--f-power", str(F_POWER),
        "--clip-cap", str(CLIP_CAP),
        "--reg-scale", str(REG_SCALE),
        "--gpu", str(GPU_ID),
        "--max-hours", "1.0",
    ]
    if not AUGMENT_DATA:
        cmd.append("--no-augment")
    subprocess.run(cmd, check=True)
else:
    print("Probe already completed:", probe_dir)

print("\n--- Last 12 lines of probe log ---")
print("\n".join((probe_dir / "log.txt").read_text(encoding="utf-8").splitlines()[-12:]))
"""
    ),
    md(
        """## 5. Huấn luyện POTER trên RoadVehicles 4×8 (có Resume tự động)
Mỗi epoch lưu `last_training.pt` (resume nếu session ngắt) và `best_validation.pt` (chọn **duy nhất theo 32-group Validation WGA**).
"""
    ),
    code(
        r"""for seed in SEEDS:
    run_dir = RESULTS_DIR / "RoadVehicles" / f"POTER_RV_f{F_POWER}_cap{CLIP_CAP}_ep{EPOCHS}_seed{seed}"
    cmd = [
        sys.executable, "scripts/kaggle_roadvehicles.py",
        "--method", "poter",
        "--data-dir", str(DATA_DIR),
        "--cache", str(FEATURE_CACHE),
        "--run-dir", str(run_dir),
        "--seed", str(seed),
        "--epochs", str(EPOCHS),
        "--batch-size", str(BATCH_SIZE),
        "--lr", str(LR),
        "--weight-decay", str(WEIGHT_DECAY),
        "--f-power", str(F_POWER),
        "--clip-cap", str(CLIP_CAP),
        "--reg-scale", str(REG_SCALE),
        "--gpu", str(GPU_ID),
        "--max-hours", str(MAX_HOURS_PER_RUN),
    ]
    if not AUGMENT_DATA:
        cmd.append("--no-augment")
    print(f"\n=== Running POTER (seed={seed}) -> {run_dir} ===")
    subprocess.run(cmd, check=True)
"""
    ),
    md(
        """## 6. Huấn luyện ERM Baseline (tùy chọn — so sánh công bằng với POTER)
Chạy khi `RUN_ERM_BASELINE = True`: giữ nguyên toàn bộ backbone, seed, lr, weight decay, batch size, augmentation và số epoch, chỉ bỏ OT reweighting.
"""
    ),
    code(
        r"""if RUN_ERM_BASELINE:
    for seed in SEEDS:
        run_dir = RESULTS_DIR / "RoadVehicles" / f"ERM_RV_ep{EPOCHS}_seed{seed}"
        cmd = [
            sys.executable, "scripts/kaggle_roadvehicles.py",
            "--method", "erm",
            "--data-dir", str(DATA_DIR),
            "--run-dir", str(run_dir),
            "--seed", str(seed),
            "--epochs", str(EPOCHS),
            "--batch-size", str(BATCH_SIZE),
            "--lr", str(LR),
            "--weight-decay", str(WEIGHT_DECAY),
            "--gpu", str(GPU_ID),
            "--max-hours", str(MAX_HOURS_PER_RUN),
        ]
        if not AUGMENT_DATA:
            cmd.append("--no-augment")
        print(f"\n=== Running ERM (seed={seed}) -> {run_dir} ===")
        subprocess.run(cmd, check=True)
else:
    print("Skipping ERM baseline (RUN_ERM_BASELINE = False).")
"""
    ),
    md(
        """## 7. Tổng hợp kết quả 32-Group & Vẽ Heatmap 4×8 (POTER vs ERM)
Chọn epoch tốt nhất dựa trên **32-group Validation WGA** rồi báo cáo Test Average Accuracy và **Test 32-group WGA** tại đúng epoch đó.
"""
    ),
    code(
        r"""subprocess.run(
    [sys.executable, "scripts/summarize_roadvehicles.py", str(RESULTS_DIR)],
    check=True,
)

summary_csv = RESULTS_DIR / "summary_roadvehicles.csv"
summary_df = pd.read_csv(summary_csv)
display_cols = [
    "method", "seed", "best_epoch_zero_based",
    "val_avg_percent", "val_wga_percent",
    "test_avg_percent", "test_wga_percent", "test_worst_group",
]
print("\n=== Summary Table ===")
print(summary_df[display_cols].to_string(index=False))

# Plot 4x8 group accuracy heatmap (Test split at best validation WGA epoch)
import matplotlib.pyplot as plt
from data.roadvehicles_dataset import FOREGROUND_CLASSES, BACKGROUND_CLASSES

methods_avail = [m for m in ("erm", "poter") if (summary_df["method"] == m).any()]
if methods_avail:
    fig, axes = plt.subplots(1, len(methods_avail), figsize=(9 * len(methods_avail), 4.5), squeeze=False)
    for ax, method in zip(axes[0], methods_avail):
        sub = summary_df[summary_df["method"] == method]
        mat = np.zeros((4, 8), dtype=float)
        for g in range(32):
            y, b = divmod(g, 8)
            mat[y, b] = sub[f"test_g{g}_acc_percent"].mean()
        im = ax.imshow(mat, vmin=0, vmax=100, cmap="RdYlGn")
        ax.set_xticks(range(8))
        ax.set_xticklabels(BACKGROUND_CLASSES, rotation=30, ha="right")
        ax.set_yticks(range(4))
        ax.set_yticklabels(FOREGROUND_CLASSES)
        ax.set_title(
            f"{method.upper()} Test Accuracy (%) — 4×8 Groups\n"
            f"Avg={sub['test_avg_percent'].mean():.2f}% | WGA={sub['test_wga_percent'].mean():.2f}%"
        )
        for y in range(4):
            for b in range(8):
                ax.text(b, y, f"{mat[y, b]:.1f}", ha="center", va="center", color="black", fontsize=9)
    fig.colorbar(im, ax=axes[0].tolist(), shrink=0.8, label="Accuracy (%)")
    plt.tight_layout()
    heatmap_path = RESULTS_DIR / "roadvehicles_4x8_heatmap.png"
    plt.savefig(heatmap_path, dpi=150, bbox_inches="tight")
    plt.show()
    print("Saved heatmap:", heatmap_path)
"""
    ),
    md(
        """## 8. Đóng gói Backup Checkpoint & Kết quả (dùng trước khi tắt Kaggle session)
Tải file zip này từ mục Output trên Kaggle. Ở session mới, giải nén lại vào `/kaggle/working/poter-results` để resume tiếp nếu cần.
"""
    ),
    code(
        """backup_base = WORK_ROOT / "poter-roadvehicles-results-backup"
backup_zip = shutil.make_archive(str(backup_base), "zip", RESULTS_DIR)
print("Download / archive ready:", backup_zip)
"""
    ),
]

notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {"name": "python", "version": "3.10"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

output = repo_root / "notebooks/poter_roadvehicles_kaggle.ipynb"
output.parent.mkdir(parents=True, exist_ok=True)
output.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
print("Built notebook at:", output)
