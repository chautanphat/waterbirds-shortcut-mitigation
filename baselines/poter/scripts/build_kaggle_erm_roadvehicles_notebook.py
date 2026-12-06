"""Package the local POTER codebase into a dedicated, fair-comparison ERM Kaggle/Local notebook for RoadVehicles."""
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
        """# Plain ERM Baseline on RoadVehicles (32 Groups) — Fair Comparison with POTER

Notebook này chạy **Plain ERM** với **cấu hình y hệt 100%** lượt chạy POTER Seed 1 (`ResNet-50` ImageNet pretrained, `300 epochs`, `lr=1e-5`, `weight_decay=1.0`, `batch_size=128`, `augment_data=True`, `seed=1`), chỉ **bỏ phần OT reweighting** để so sánh công bằng tuyệt đối với POTER.

### Hướng dẫn chạy trên Kaggle
1. Chọn Accelerator: **GPU T4 x2** (hoặc P100) và bật **Internet: ON**.
2. Bấm **+ Add Input** để gắn dataset **RoadVehicles** (`RoadVehicles_4x8_POTER_final`).
3. Không cần sửa tham số gì thêm — bấm **Save & Run All** (~9,0 – 9,2 giờ cho đủ 300 epoch, có checkpoint từng epoch và in log live từng epoch).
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
    RESULTS_DIR = WORK_ROOT / "erm-results"
else:
    cwd = pathlib.Path.cwd().resolve()
    candidates = [
        cwd / "baselines" / "poter",
        cwd.parent / "baselines" / "poter",
        cwd,
    ]
    POTER_ROOT = next((p for p in candidates if (p / "extract_features.py").is_file()), None)
    assert POTER_ROOT is not None, f"Could not locate baselines/poter from {cwd}"
    REPO_ROOT = POTER_ROOT.parents[1]
    WORK_ROOT = REPO_ROOT / "outputs" / "erm_roadvehicles_run"
    DATA_DIR = WORK_ROOT / "data"
    RESULTS_DIR = WORK_ROOT / "results"

for d in (DATA_DIR, RESULTS_DIR):
    d.mkdir(parents=True, exist_ok=True)

os.chdir(POTER_ROOT)
if str(POTER_ROOT) not in sys.path:
    sys.path.insert(0, str(POTER_ROOT))

import numpy as np
import pandas as pd
import torch, torchvision, PIL

print("Environment:", "Kaggle" if IS_KAGGLE else "Local")
print("POTER_ROOT :", POTER_ROOT)
print("RESULTS_DIR:", RESULTS_DIR)
print("PyTorch    :", torch.__version__, "| CUDA:", torch.cuda.is_available())
assert torch.cuda.is_available(), "CUDA GPU is required! Enable GPU in Kaggle Settings."
VRAM_GB = torch.cuda.get_device_properties(0).total_memory / 1024**3
print(f"GPU        : {torch.cuda.get_device_name(0)} ({VRAM_GB:.2f} GB VRAM)")
'''
    ),
    md(
        """## 1. Cấu hình ERM (khớp 100% POTER Seed 1)
Toàn bộ hyperparameter đã khớp sẵn với lượt chạy POTER Seed 1 (`epochs=300, lr=1e-5, wd=1.0, batch_size=128, seed=1`).
"""
    ),
    code(
        r"""# === FAIR COMPARISON ERM CONFIGURATION (MATCHED TO POTER SEED 1) ===
SEEDS = [1]
EPOCHS = 300
BATCH_SIZE = 128 if VRAM_GB >= 12 else 64
LR = 1e-5
WEIGHT_DECAY = 1.0
AUGMENT_DATA = True
MAX_HOURS_PER_RUN = 10.0
GPU_ID = 0

# Để None để notebook tự quét /kaggle/input/ (hỗ trợ cả symlink lẫn file zip)
DATASET_ZIP_OR_DIR = None

print(
    f"ERM Config: seeds={SEEDS}, epochs={EPOCHS}, batch_size={BATCH_SIZE}, "
    f"lr={LR}, wd={WEIGHT_DECAY}, augment={AUGMENT_DATA}"
)
"""
    ),
    md(
        """## 2. Tự động tìm và kiểm tra bộ dữ liệu RoadVehicles (12.000 ảnh, 32 nhóm)"""
    ),
    code(
        r"""def locate_roadvehicles_source(override=None):
    if override is not None:
        p = pathlib.Path(override)
        assert p.exists(), f"DATASET_ZIP_OR_DIR not found: {p}"
        return p

    prepared = DATA_DIR / "roadvehicles"
    for sub in (prepared, prepared / "data" / "final_dataset"):
        if (sub / "metadata.csv").is_file():
            return sub

    kaggle_input = pathlib.Path("/kaggle/input")
    if kaggle_input.is_dir():
        meta_hits, zip_hits = [], []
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
        f"Không tìm thấy RoadVehicles dataset. /kaggle/input hiện có: {kaggle_listing}. "
        "Hãy bấm '+ Add Input' để thêm RoadVehicles hoặc gán DATASET_ZIP_OR_DIR ở Cell 2."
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
        if rv_target.is_symlink():
            rv_target.unlink()
        try:
            os.symlink(src.resolve(), rv_target, target_is_directory=True)
            print(f"Symlinked {rv_target} -> {src.resolve()}")
        except OSError:
            shutil.copytree(src, rv_target, dirs_exist_ok=True)

from data.roadvehicles_dataset import resolve_roadvehicles_dir
RV_DIR = pathlib.Path(resolve_roadvehicles_dir(rv_target))
meta_df = pd.read_csv(RV_DIR / "metadata.csv")
meta_df["group_id"] = meta_df["y"] * 8 + meta_df["place"]
print(f"Dataset dir : {RV_DIR}")
print(f"Total images: {len(meta_df)} | Splits: {meta_df['split'].value_counts().sort_index().to_dict()}")
assert len(meta_df) == 12000 and meta_df["group_id"].nunique() == 32
"""
    ),
    md(
        """## 3. Huấn luyện Plain ERM (300 epochs, in log live từng epoch, có Resume)
Chỉ in các dòng tổng kết (`Summary epoch ...`, `Epoch seconds ...`) trực tiếp ra khung Logs của Kaggle để bạn theo dõi tiến độ theo thời gian thực; toàn bộ chi tiết 32 nhóm vẫn được ghi đầy đủ vào `log.txt`, `val.csv`, `test.csv`.
"""
    ),
    code(
        r"""env = os.environ.copy()
env["PYTHONUNBUFFERED"] = "1"

for seed in SEEDS:
    run_dir = RESULTS_DIR / "RoadVehicles" / f"ERM_RV_ep{EPOCHS}_seed{seed}"
    cmd = [
        sys.executable, "-u", "scripts/kaggle_roadvehicles.py",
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

    print(f"=== Running ERM (seed={seed}) -> {run_dir} ===", flush=True)
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env=env,
    )
    for line in proc.stdout:
        stripped = line.strip()
        if any(
            stripped.startswith(prefix)
            for prefix in ("Method:", "Summary epoch", "Epoch seconds:", "Training ", "Session budget")
        ):
            print(stripped, flush=True)
    ret = proc.wait()
    if ret != 0:
        tail = (run_dir / "log.txt").read_text(encoding="utf-8", errors="replace").splitlines()[-30:] if (run_dir / "log.txt").is_file() else []
        print("\n".join(tail), flush=True)
        raise RuntimeError(f"ERM run failed with exit code {ret}")
"""
    ),
    md(
        """## 4. Tổng hợp kết quả 32-Group & Vẽ Heatmap 4×8 (ERM)
Chọn epoch tốt nhất dựa thuần trên **32-group Validation WGA**, in độ chính xác theo vai trò nhóm (`bias_aligned` / `neutral` / `bias_conflicting`) và vẽ heatmap 4×8 sạch (không bị đè colorbar).
"""
    ),
    code(
        r"""subprocess.run(
    [sys.executable, "scripts/summarize_roadvehicles.py", str(RESULTS_DIR), "--allow-incomplete"],
    check=True,
)

summary_csv = RESULTS_DIR / "summary_roadvehicles.csv"
summary_df = pd.read_csv(summary_csv)
display_cols = [
    "method", "seed", "epochs_completed", "best_epoch_zero_based",
    "val_avg_percent", "val_wga_percent",
    "test_avg_percent", "test_wga_percent", "test_worst_group",
]
print("\n=== ERM Summary Table ===")
print(summary_df[display_cols].to_string(index=False))

# Breakdown by group role (Bias-aligned / Neutral / Bias-conflicting)
ROLES = [
    ["A","A","A","N","C","N","C","C"],
    ["A","C","A","A","C","N","N","C"],
    ["A","C","N","A","A","N","C","C"],
    ["C","C","N","C","C","C","A","A"],
]
row0 = summary_df.iloc[0]
mat = np.array([[row0[f"test_g{y*8+b}_acc_percent"] for b in range(8)] for y in range(4)])
print("\n=== ERM Test Accuracy by Group Role ===")
for code_r, label_r in [("A", "Bias-aligned (11)"), ("N", "Neutral (7)"), ("C", "Bias-conflicting (14)")]:
    vals = [mat[y, b] for y in range(4) for b in range(8) if ROLES[y][b] == code_r]
    print(f"  {label_r:22s}: mean={np.mean(vals):.2f}%, min={np.min(vals):.2f}%, max={np.max(vals):.2f}%")

import matplotlib.pyplot as plt
from data.roadvehicles_dataset import FOREGROUND_CLASSES, BACKGROUND_CLASSES

fig, ax = plt.subplots(figsize=(10.5, 4.6))
im = ax.imshow(mat, vmin=0, vmax=100, cmap="RdYlGn", aspect="auto")
ax.set_xticks(range(8))
ax.set_xticklabels(BACKGROUND_CLASSES, rotation=25, ha="right")
ax.set_yticks(range(4))
ax.set_yticklabels(FOREGROUND_CLASSES)
ax.set_title(
    f"ERM Test Accuracy (%) — 4×8 Groups (Best Val Epoch {int(row0['best_epoch_zero_based'])})\n"
    f"Test Avg={row0['test_avg_percent']:.2f}% | Test 32-group WGA={row0['test_wga_percent']:.2f}%"
)
for y in range(4):
    for b in range(8):
        ax.text(b, y, f"{mat[y, b]:.1f}\n[{ROLES[y][b]}]", ha="center", va="center", color="black", fontsize=8.5, fontweight="bold")
cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
cbar.set_label("Accuracy (%)")
plt.tight_layout()
heatmap_path = RESULTS_DIR / "erm_roadvehicles_4x8_heatmap.png"
plt.savefig(heatmap_path, dpi=180, bbox_inches="tight")
plt.show()
print("Saved heatmap:", heatmap_path)
"""
    ),
    md(
        """## 5. Đóng gói Backup Checkpoint & Kết quả ERM"""
    ),
    code(
        r"""backup_base = WORK_ROOT / "erm-roadvehicles-results-backup"
backup_zip = shutil.make_archive(str(backup_base), "zip", RESULTS_DIR)
print("Download this archive from Output:", backup_zip)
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

output = repo_root / "notebooks/erm_roadvehicles_kaggle.ipynb"
output.parent.mkdir(parents=True, exist_ok=True)
output.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
print("Built ERM notebook at:", output)
