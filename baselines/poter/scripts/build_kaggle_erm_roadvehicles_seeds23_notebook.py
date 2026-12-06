"""Package the local POTER codebase into a dual-GPU (T4 x2) Kaggle/Local notebook
for running Plain ERM Seeds 2 & 3 in parallel on RoadVehicles 4x8 (32 Groups).
"""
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
        """# Plain ERM Baseline on RoadVehicles 4×8 (32 Groups) — Seeds 2 & 3 (Dual-GPU T4 ×2)

Notebook này chạy **Plain ERM** cho **Seed 2 & Seed 3** với cấu hình **khớp 100% với ERM Seed 1 và POTER Seeds 1–3** (`ResNet-50` ImageNet pretrained, `300 epochs`, `lr=1e-5`, `weight_decay=1.0`, `batch_size=128`, `augment_data=True`), chỉ bỏ phần OT reweighting.

- **Chạy song song 2 seed trên 1 session `GPU T4 x2`:** giữ nguyên `SEEDS = [2, 3]` → `GPU 0` chạy Seed 2, `GPU 1` chạy Seed 3 cùng lúc (~9,3–10,0 giờ tổng).
- **Chạy riêng từng seed trên 2 session tách rời:** sửa Cell 1 thành `SEEDS = [2]` ở notebook thứ nhất và `SEEDS = [3]` ở notebook thứ hai (~9,2 giờ mỗi bản).

### Hướng dẫn chạy trên Kaggle
1. Chọn Accelerator: **GPU T4 x2** (hoặc P100 nếu chạy riêng 1 seed) và bật **Internet: ON**.
2. Bấm **+ Add Input** để gắn dataset **RoadVehicles** (`RoadVehicles_4x8_POTER_final`).
3. Bấm **Save & Run All**.
"""
    ),
    code(
        '''import base64, io, json, os, pathlib, shutil, subprocess, sys, threading, time, zipfile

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
    WORK_ROOT = REPO_ROOT / "outputs" / "erm_roadvehicles_seeds23_run"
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
print("WORK_ROOT  :", WORK_ROOT)
print("RESULTS_DIR:", RESULTS_DIR)
print("PyTorch    :", torch.__version__, "| CUDA:", torch.cuda.is_available())
assert torch.cuda.is_available(), "CUDA GPU is required! Enable GPU in Kaggle Settings."

GPU_COUNT = torch.cuda.device_count()
GPU_VRAM_GB = [torch.cuda.get_device_properties(i).total_memory / 1024**3 for i in range(GPU_COUNT)]
MIN_VRAM_GB = min(GPU_VRAM_GB)
print(f"Detected {GPU_COUNT} GPU(s):")
for i in range(GPU_COUNT):
    print(f"  cuda:{i} -> {torch.cuda.get_device_name(i)} ({GPU_VRAM_GB[i]:.2f} GB VRAM)")
'''
    ),
    md(
        """## 1. Cấu hình ERM Seeds 2 & 3 (khớp 100% ERM Seed 1 & POTER)

- Mặc định `SEEDS = [2, 3]` chạy song song trên 2 T4 (`GPU 0 → Seed 2`, `GPU 1 → Seed 3`).
- Nếu muốn chạy tách thành 2 session riêng lẻ giống POTER, chỉ cần đổi thành `SEEDS = [2]` hoặc `SEEDS = [3]`.
"""
    ),
    code(
        r"""# === FAIR COMPARISON ERM CONFIGURATION (EXACT PARITY WITH ERM SEED 1 & POTER) ===
SEEDS = [2, 3]                   # Đổi thành [2] hoặc [3] nếu muốn chạy tách từng seed
EPOCHS = 300
BATCH_SIZE = 128 if MIN_VRAM_GB >= 12 else 64
LR = 1e-5
WEIGHT_DECAY = 1.0
AUGMENT_DATA = True

# Dual-GPU guard & session time budget (Kaggle hard limit = 12h)
REQUIRE_TWO_GPUS = True
MAX_HOURS_PER_RUN = 10.8
THREADS_PER_WORKER = 2           # Chia đều 4 vCPU trên Kaggle T4 x2

# Tùy chọn: chỉ định đường dẫn dataset hoặc backup zip cũ để resume
DATASET_ZIP_OR_DIR = None
RESUME_ARCHIVE_OR_DIR = None

if len(SEEDS) > 1 and GPU_COUNT < 2:
    msg = (
        f"SEEDS={SEEDS} cần chạy song song trên 2 GPU (GPU T4 x2), nhưng hiện chỉ có {GPU_COUNT} GPU. "
        "Hãy chọn Accelerator = 'GPU T4 x2' trong Kaggle Settings (hoặc đổi SEEDS = [2] để chạy 1 seed)."
    )
    if REQUIRE_TWO_GPUS:
        raise RuntimeError(msg)
    print("WARNING:", msg)

assert len(SEEDS) <= max(GPU_COUNT, 1) or not REQUIRE_TWO_GPUS, (
    f"Notebook này tối ưu cho tối đa {GPU_COUNT} seed chạy song song cùng lúc (nhận được SEEDS={SEEDS})."
)

SEED_GPU_PLAN = [(seed, idx % GPU_COUNT) for idx, seed in enumerate(SEEDS)]
print(
    f"ERM Config: seeds={SEEDS}, epochs={EPOCHS}, batch_size={BATCH_SIZE}, "
    f"lr={LR}, wd={WEIGHT_DECAY}, augment={AUGMENT_DATA}"
)
print("GPU Assignment:", ", ".join(f"seed {s} -> T4 GPU {g}" for s, g in SEED_GPU_PLAN))
"""
    ),
    md(
        """## 2. Tự động tìm Dataset RoadVehicles, khôi phục Resume (nếu có) & tải sẵn trọng số ResNet-50

- Tải trước `ResNet-50` ImageNet trên **CPU** (0 MiB VRAM GPU) để cả 2 worker không bị xung đột ghi file cache khi chạy song song.
"""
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
        "Hãy bấm '+ Add Input' để thêm RoadVehicles hoặc gán DATASET_ZIP_OR_DIR ở Cell 1."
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
    if (
        src.resolve() != rv_target.resolve()
        and not (rv_target / "metadata.csv").is_file()
        and not (rv_target / "data" / "final_dataset" / "metadata.csv").is_file()
    ):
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

# Optional: restore previous checkpoints if RESUME_ARCHIVE_OR_DIR is provided
if RESUME_ARCHIVE_OR_DIR is not None:
    resume_src = pathlib.Path(RESUME_ARCHIVE_OR_DIR)
    assert resume_src.exists(), f"RESUME_ARCHIVE_OR_DIR not found: {resume_src}"
    if resume_src.is_file() and resume_src.suffix.lower() == ".zip":
        print(f"Restoring checkpoints from archive {resume_src} -> {RESULTS_DIR} ...")
        with zipfile.ZipFile(resume_src, "r") as zf:
            zf.extractall(RESULTS_DIR)
    elif resume_src.is_dir():
        print(f"Restoring checkpoints from directory {resume_src} -> {RESULTS_DIR} ...")
        shutil.copytree(resume_src, RESULTS_DIR, dirs_exist_ok=True)
    print("Resume restore complete.")

# Pre-download & cache ResNet-50 ImageNet weights on CPU (0 GPU VRAM) to avoid parallel download race
print("Pre-warming ResNet-50 ImageNet weights cache (CPU)...", flush=True)
try:
    _ = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V1)
except AttributeError:
    _ = torchvision.models.resnet50(pretrained=True)
del _
print("ResNet-50 weights cached successfully.", flush=True)
"""
    ),
    md(
        """## 3. Huấn luyện Plain ERM (300 epochs, song song trên 2 GPU T4, in log live, có Resume)

- Mỗi seed chạy trong 1 subprocess độc lập với `CUDA_VISIBLE_DEVICES=<gpu_id>` và `--gpu 0` để cô lập hoàn toàn VRAM và RNG.
- Chỉ in các dòng tổng kết (`Summary epoch ...`, `Epoch seconds ...`) gắn nhãn `[T4-0 | seed=2]` / `[T4-1 | seed=3]` ra khung Logs của Kaggle; toàn bộ chi tiết 32 nhóm được lưu đầy đủ vào `log.txt`, `train.csv`, `val.csv`, `test.csv`, `best_validation.pt`, `last_training.pt`.
"""
    ),
    code(
        r"""print_lock = threading.Lock()
LOG_PREFIXES = (
    "Method:",
    "Summary epoch",
    "Epoch seconds:",
    "Training ",
    "Session budget",
)


def make_worker_cmd_and_env(seed, gpu_id):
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
        "--gpu", "0",  # Each worker sees only its assigned GPU via CUDA_VISIBLE_DEVICES
        "--max-hours", str(MAX_HOURS_PER_RUN),
    ]
    if not AUGMENT_DATA:
        cmd.append("--no-augment")

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    env["OMP_NUM_THREADS"] = str(THREADS_PER_WORKER)
    env["MKL_NUM_THREADS"] = str(THREADS_PER_WORKER)
    env["OPENBLAS_NUM_THREADS"] = str(THREADS_PER_WORKER)
    env["NUMEXPR_NUM_THREADS"] = str(THREADS_PER_WORKER)
    return run_dir, cmd, env


def stream_worker_output(tag, proc, tail_buf):
    for line in proc.stdout:
        stripped = line.strip()
        if not stripped:
            continue
        tail_buf.append(stripped)
        if len(tail_buf) > 40:
            del tail_buf[0]
        if any(stripped.startswith(prefix) for prefix in LOG_PREFIXES):
            with print_lock:
                print(f"[{tag}] {stripped}", flush=True)


t0 = time.monotonic()
workers = []

for seed, gpu_id in SEED_GPU_PLAN:
    run_dir, cmd, env = make_worker_cmd_and_env(seed, gpu_id)
    tag = f"T4-{gpu_id} | seed={seed}"
    with print_lock:
        print(f"=== Launching ERM [{tag}] -> {run_dir} ===", flush=True)
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env=env,
    )
    tail_buf = []
    thread = threading.Thread(
        target=stream_worker_output,
        args=(tag, proc, tail_buf),
        daemon=True,
    )
    thread.start()
    workers.append({
        "seed": seed,
        "gpu_id": gpu_id,
        "tag": tag,
        "run_dir": run_dir,
        "proc": proc,
        "thread": thread,
        "tail_buf": tail_buf,
    })

failed = []
for w in workers:
    ret = w["proc"].wait()
    w["thread"].join()
    w["ret"] = ret
    status = "OK" if ret == 0 else f"FAILED (exit={ret})"
    with print_lock:
        print(f"=== Finished [{w['tag']}]: {status} ===", flush=True)
    if ret != 0:
        failed.append(w)

elapsed_h = (time.monotonic() - t0) / 3600.0
print(f"\nTotal wall-clock time: {elapsed_h:.2f} hours", flush=True)

if failed:
    for w in failed:
        print(f"\n--- Error tail for [{w['tag']}] ({w['run_dir']}) ---", flush=True)
        log_file = w["run_dir"] / "log.txt"
        if log_file.is_file():
            print("\n".join(log_file.read_text(encoding="utf-8", errors="replace").splitlines()[-30:]), flush=True)
        elif w["tail_buf"]:
            print("\n".join(w["tail_buf"][-30:]), flush=True)
    raise RuntimeError(
        "ERM run(s) failed: " + ", ".join(f"seed={w['seed']} (exit={w['ret']})" for w in failed)
    )
"""
    ),
    md(
        """## 4. Tổng hợp kết quả 32-Group & Vẽ Heatmap 4×8 (ERM)
Chọn epoch tốt nhất dựa thuần trên **32-group Validation WGA**, in độ chính xác theo vai trò nhóm (`Bias-aligned` / `Neutral` / `Bias-conflicting`) và vẽ heatmap 4×8.
"""
    ),
    code(
        r"""subprocess.run(
    [sys.executable, "scripts/summarize_roadvehicles.py", str(RESULTS_DIR), "--allow-incomplete"],
    check=True,
)

summary_csv = RESULTS_DIR / "summary_roadvehicles.csv"
summary_df = pd.read_csv(summary_csv).sort_values("seed").reset_index(drop=True)
display_cols = [
    "method", "seed", "epochs_completed", "best_epoch_zero_based",
    "val_avg_percent", "val_wga_percent",
    "test_avg_percent", "test_wga_percent", "test_worst_group",
]
print("\n=== ERM Summary Table ===")
print(summary_df[display_cols].to_string(index=False))

ROLES = [
    ["A", "A", "A", "N", "C", "N", "C", "C"],
    ["A", "C", "A", "A", "C", "N", "N", "C"],
    ["A", "C", "N", "A", "A", "N", "C", "C"],
    ["C", "C", "N", "C", "C", "C", "A", "A"],
]

for _, row in summary_df.iterrows():
    mat = np.array([[row[f"test_g{y*8+b}_acc_percent"] for b in range(8)] for y in range(4)])
    print(f"\n=== ERM Seed {int(row['seed'])} Test Accuracy by Group Role (Best Val Epoch {int(row['best_epoch_zero_based'])}) ===")
    for code_r, label_r in [("A", "Bias-aligned (11)"), ("N", "Neutral (7)"), ("C", "Bias-conflicting (14)")]:
        vals = [mat[y, b] for y in range(4) for b in range(8) if ROLES[y][b] == code_r]
        print(f"  {label_r:22s}: mean={np.mean(vals):.2f}%, min={np.min(vals):.2f}%, max={np.max(vals):.2f}%")

import matplotlib.pyplot as plt
from data.roadvehicles_dataset import FOREGROUND_CLASSES, BACKGROUND_CLASSES

panels = []
for _, row in summary_df.iterrows():
    mat = np.array([[row[f"test_g{y*8+b}_acc_percent"] for b in range(8)] for y in range(4)])
    panels.append((
        f"ERM Seed {int(row['seed'])} (Best Val Ep {int(row['best_epoch_zero_based'])})\n"
        f"Test Avg={row['test_avg_percent']:.2f}% | WGA={row['test_wga_percent']:.2f}%",
        mat,
    ))
if len(summary_df) > 1:
    mean_mat = np.mean([m for _, m in panels], axis=0)
    panels.append((
        f"ERM Mean ({len(summary_df)} Seeds)\n"
        f"Test Avg={summary_df['test_avg_percent'].mean():.2f}% | WGA={summary_df['test_wga_percent'].mean():.2f}%",
        mean_mat,
    ))

fig, axes = plt.subplots(
    1, len(panels), figsize=(8.8 * len(panels), 4.6), squeeze=False, constrained_layout=True
)
for ax, (title, mat) in zip(axes[0], panels):
    im = ax.imshow(mat, vmin=0, vmax=100, cmap="RdYlGn", aspect="auto")
    ax.set_xticks(range(8))
    ax.set_xticklabels(BACKGROUND_CLASSES, rotation=25, ha="right")
    ax.set_yticks(range(4))
    ax.set_yticklabels(FOREGROUND_CLASSES)
    ax.set_title(title)
    for y in range(4):
        for b in range(8):
            ax.text(
                b, y, f"{mat[y, b]:.1f}\n[{ROLES[y][b]}]",
                ha="center", va="center", color="black", fontsize=8.5, fontweight="bold",
            )
cbar = fig.colorbar(im, ax=axes[0].tolist(), fraction=0.015, pad=0.015)
cbar.set_label("Accuracy (%)")
seed_tag = "".join(str(s) for s in SEEDS)
heatmap_path = RESULTS_DIR / f"erm_roadvehicles_seeds{seed_tag}_4x8_heatmap.png"
plt.savefig(heatmap_path, dpi=180, bbox_inches="tight")
plt.show()
print("Saved heatmap:", heatmap_path)
"""
    ),
    md(
        """## 5. Đóng gói Backup Checkpoint & Kết quả ERM
Tải file `.zip` này từ mục **Output** trên Kaggle về máy để lưu checkpoint (`best_validation.pt`, `last_training.pt` — dùng được luôn cho bước **DFR** trên máy local!), log CSV và tổng hợp chung 3 seeds.
"""
    ),
    code(
        r"""seed_tag = f"seed{SEEDS[0]}" if len(SEEDS) == 1 else "seeds" + "".join(str(s) for s in SEEDS)
backup_base = WORK_ROOT / f"erm-roadvehicles-{seed_tag}-results-backup"
backup_zip = shutil.make_archive(str(backup_base), "zip", RESULTS_DIR)
size_mb = pathlib.Path(backup_zip).stat().st_size / (1024 * 1024)
print(f"Download this archive from Output: {backup_zip} ({size_mb:.1f} MB)")
rv_runs_dir = RESULTS_DIR / "RoadVehicles"
if rv_runs_dir.is_dir():
    print("Included runs:", sorted(p.name for p in rv_runs_dir.iterdir() if p.is_dir()))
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
        "kaggle": {
            "isInternetEnabled": True,
            "isGpuEnabled": True,
            "accelerator": "nvidiaTeslaT4",
        },
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

output = repo_root / "notebooks/erm_roadvehicles_seeds23_2gpu_kaggle.ipynb"
output.parent.mkdir(parents=True, exist_ok=True)
output.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
print("Built dual-GPU ERM seeds 2 & 3 notebook at:", output)
