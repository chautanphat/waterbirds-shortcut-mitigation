"""Build two dual-GPU (T4 x2) Kaggle notebooks for the Matrix C-Hard experiment
on RoadVehicles 4x8 (32 Groups) — ZERO extra image rendering, subsampled
deterministically from RoadVehicles_4x8_POTER_final (4,000 train / 1,920 val / 2,880 test).

Generates:
  1. notebooks/matrix_c_hard_erm_groupdro_2gpu_kaggle.ipynb
       GPU 0: Plain ERM (seed=1, 300 ep, ~5.5-6.0h)
       GPU 1: GroupDRO Oracle (seed=1, 300 ep, ~5.5-6.0h)
  2. notebooks/matrix_c_hard_poter_2gpu_kaggle.ipynb
       GPU 0: POTER alpha=0.1 (seed=1, 300 ep, ~5.5-6.0h)
       GPU 1: POTER alpha=0.3 (seed=1, 300 ep, ~5.5-6.0h)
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

# Compute deterministic expected SHA-256 on local RoadVehicles metadata.csv
local_meta = repo_root / "data" / "roadvehicles" / "data" / "final_dataset" / "metadata.csv"
expected_hard_sha = None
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
    expected_hard_sha = hashlib.sha256(buf_csv.getvalue()).hexdigest()
    print(f"Computed Matrix C-Hard metadata.csv SHA-256: {expected_hard_sha} (rows={len(df_hard)})")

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


DATA_PREP_CELL = f'''HARD_COUNTS = {HARD_COUNTS!r}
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
        POTER_ROOT.parents[1] / "data" / "roadvehicles" / "data" / "final_dataset",
        POTER_ROOT.parents[1] / "road_vehicles_4x8_poter" / "data" / "final_dataset",
        POTER_ROOT.parents[2] / "RoadVehicles_4x8_POTER_final.zip",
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

# Build deterministic Matrix C-Hard view (ZERO image duplication — symlink images/)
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

meta_df["group_id"] = meta_df["y"] * 8 + meta_df["place"]
tr_ct = pd.crosstab(meta_df[meta_df["split"] == 0]["y"], meta_df[meta_df["split"] == 0]["place"]).to_numpy()
bg_bayes = 100.0 * tr_ct.max(axis=0).sum() / tr_ct.sum()

print(f"Matrix C-Hard dir   : {{HARD_RV_DIR}}")
print(f"Metadata SHA-256    : {{hard_sha}}")
if EXPECTED_HARD_META_SHA256 is not None:
    assert hard_sha == EXPECTED_HARD_META_SHA256, f"SHA mismatch: {{hard_sha}} != {{EXPECTED_HARD_META_SHA256}}"
    print("SHA-256 verification: EXACT MATCH with canonical Matrix C-Hard spec!")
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
            zf.extractall(RESULTS_DIR)
    elif resume_src.is_dir():
        shutil.copytree(resume_src, RESULTS_DIR, dirs_exist_ok=True)
    print("Resume restore complete.")
'''


def build_erm_groupdro_notebook():
    cells = [
        md(
            """# RoadVehicles Matrix C-Hard (80% Background Ceiling) — ERM vs. GroupDRO (Dual-GPU T4 ×2)

Notebook này kiểm nghiệm **Matrix C-Hard** (tương quan mạnh, **4.000 ảnh Train** = 93% `[A]` / 3.5% `[N]` / 3.5% `[C]` — chỉ 10 ảnh/ô `[C]`, **Background-only Bayes ceiling = 80.00%** so với 53.50% ở Matrix C gốc), giữ nguyên **100% tập Val (1.920) & Test (2.880)** cân bằng 32 nhóm (KHÔNG render lại ảnh):
- **GPU 0 (`T4-0`):** `Plain ERM` (`seed = 1`, `300 epochs`)
- **GPU 1 (`T4-1`):** `GroupDRO (Train-Group Oracle)` (`seed = 1`, `300 epochs`, `step = 0.01`, `reweight_groups = True`)

Thời gian chạy dự kiến: **~5,5–6,0 giờ** (rất an toàn trong giới hạn 12 giờ Kaggle).

### Hướng dẫn chạy trên Kaggle
1. Chọn Accelerator: **GPU T4 x2**, bật **Internet: ON**.
2. Bấm **+ Add Input** gắn dataset **`RoadVehicles_4x8_POTER_final`**.
3. Không cần sửa gì — bấm **Save & Run All**!
"""
        ),
        code(
            f'''import base64, hashlib, io, json, os, pathlib, shutil, subprocess, sys, threading, time, zipfile

IS_KAGGLE = pathlib.Path("/kaggle/working").exists()

if IS_KAGGLE:
    WORK_ROOT = pathlib.Path("/kaggle/working")
    POTER_ROOT = WORK_ROOT / "POTER"
    POTER_ROOT.mkdir(parents=True, exist_ok=True)
    payload = "{payload}"
    with zipfile.ZipFile(io.BytesIO(base64.b64decode(payload))) as z:
        z.extractall(POTER_ROOT)
    ORIG_DATA_DIR = WORK_ROOT / "poter-data-orig"
    DATA_DIR = WORK_ROOT / "poter-data-hard"
    RESULTS_DIR = WORK_ROOT / "matrix-c-hard-erm-groupdro-results"
else:
    cwd = pathlib.Path.cwd().resolve()
    candidates = [cwd / "baselines" / "poter", cwd.parent / "baselines" / "poter", cwd]
    POTER_ROOT = next((p for p in candidates if (p / "extract_features.py").is_file()), None)
    assert POTER_ROOT is not None, f"Could not locate baselines/poter from {{cwd}}"
    WORK_ROOT = POTER_ROOT.parents[1] / "outputs" / "matrix_c_hard_erm_gd_run"
    ORIG_DATA_DIR = WORK_ROOT / "data_orig"
    DATA_DIR = WORK_ROOT / "data_hard"
    RESULTS_DIR = WORK_ROOT / "results"

for d in (ORIG_DATA_DIR, DATA_DIR, RESULTS_DIR):
    d.mkdir(parents=True, exist_ok=True)

os.chdir(POTER_ROOT)
if str(POTER_ROOT) not in sys.path:
    sys.path.insert(0, str(POTER_ROOT))

import numpy as np
import pandas as pd
import torch, torchvision, scipy, sklearn, tqdm, PIL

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
        md("## 1. Cấu hình Matrix C-Hard (`ERM` trên GPU 0 vs `GroupDRO` trên GPU 1)"),
        code(
            r"""SEED = 1                         # Đổi sang 2 hoặc 3 nếu muốn chạy thêm seed sau pilot!
EPOCHS = 300
BATCH_SIZE = 128 if MIN_VRAM_GB >= 12 else 64
LR = 1e-5
WEIGHT_DECAY = 1.0
AUGMENT_DATA = True
ROBUST_STEP_SIZE = 0.01
GENERALIZATION_ADJUSTMENT = 0.0

REQUIRE_TWO_GPUS = True
MAX_HOURS_PER_RUN = 10.8
THREADS_PER_WORKER = max(1, (os.cpu_count() or 4) // 2)

DATASET_ZIP_OR_DIR = None
RESUME_ARCHIVE_OR_DIR = None

if GPU_COUNT < 2 and REQUIRE_TWO_GPUS:
    raise RuntimeError(f"Cần 2 GPU (GPU T4 x2) để chạy song song ERM + GroupDRO, hiện chỉ có {GPU_COUNT} GPU.")

print(f"Matrix C-Hard Config: seed={SEED}, epochs={EPOCHS}, bs={BATCH_SIZE}, lr={LR}, wd={WEIGHT_DECAY}")
"""
        ),
        md("## 2. Khởi tạo tập con Matrix C-Hard (4.000 Train / 1.920 Val / 2.880 Test, khớp SHA-256)"),
        code(DATA_PREP_CELL),
        md("## 3. Huấn luyện Song Song ERM (GPU 0) & GroupDRO Oracle (GPU 1) — 300 Epochs"),
        code(
            r"""# Pre-warm ResNet-50 weights on CPU to avoid parallel download race
try:
    _ = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V1)
except AttributeError:
    _ = torchvision.models.resnet50(pretrained=True)
del _

print_lock = threading.Lock()
LOG_PREFIXES = ("Method:", "[GroupDRO]", "[ERM]", "Summary epoch", "Epoch seconds:", "Training ", "Session budget")

JOBS = [
    ("erm", 0, RESULTS_DIR / "RoadVehicles" / f"ERM_RVHard_ep{EPOCHS}_seed{SEED}"),
    ("groupdro", 1, RESULTS_DIR / "RoadVehicles" / f"GroupDRO_RVHard_step{ROBUST_STEP_SIZE:g}_ep{EPOCHS}_seed{SEED}"),
]

def stream_worker_output(tag, proc, tail_buf):
    for line in proc.stdout:
        s = line.strip()
        if not s:
            continue
        tail_buf.append(s)
        if len(tail_buf) > 40:
            del tail_buf[0]
        if any(s.startswith(p) for p in LOG_PREFIXES):
            with print_lock:
                print(f"[{tag}] {s}", flush=True)

t0 = time.monotonic()
workers = []
for method, gpu_id, run_dir in JOBS:
    cmd = [
        sys.executable, "-u", "scripts/kaggle_roadvehicles.py",
        "--method", method,
        "--data-dir", str(DATA_DIR),
        "--run-dir", str(run_dir),
        "--seed", str(SEED),
        "--epochs", str(EPOCHS),
        "--batch-size", str(BATCH_SIZE),
        "--lr", str(LR),
        "--weight-decay", str(WEIGHT_DECAY),
        "--gpu", "0",
        "--max-hours", str(MAX_HOURS_PER_RUN),
    ]
    if method == "groupdro":
        cmd += ["--robust-step-size", str(ROBUST_STEP_SIZE), "--generalization-adjustment", str(GENERALIZATION_ADJUSTMENT)]
    if not AUGMENT_DATA:
        cmd.append("--no-augment")

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    env["OMP_NUM_THREADS"] = str(THREADS_PER_WORKER)
    env["MKL_NUM_THREADS"] = str(THREADS_PER_WORKER)
    env["OPENBLAS_NUM_THREADS"] = str(THREADS_PER_WORKER)
    env["NUMEXPR_NUM_THREADS"] = str(THREADS_PER_WORKER)

    tag = f"T4-{gpu_id} | {method.upper()} | seed={SEED}"
    print(f"=== Launching [{tag}] -> {run_dir} ===", flush=True)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env)
    tail = []
    th = threading.Thread(target=stream_worker_output, args=(tag, proc, tail), daemon=True)
    th.start()
    workers.append({"tag": tag, "method": method, "run_dir": run_dir, "proc": proc, "thread": th, "tail": tail})

failed = []
for w in workers:
    ret = w["proc"].wait()
    w["thread"].join()
    print(f"=== Finished [{w['tag']}]: {'OK' if ret == 0 else f'FAILED ({ret})'} ===", flush=True)
    if ret != 0:
        failed.append(w)

print(f"\nTotal parallel wall-clock time: {(time.monotonic() - t0)/3600:.2f} hours", flush=True)
if failed:
    for w in failed:
        print(f"\n--- Error tail [{w['tag']}] ---")
        print("\n".join(w["tail"][-30:]))
    raise RuntimeError("Matrix C-Hard ERM/GroupDRO run failed.")
"""
        ),
        md("## 4. So sánh Trực Tiếp ERM vs. GroupDRO trên Matrix C-Hard & Vẽ Heatmap 4×8"),
        code(
            r"""subprocess.run([sys.executable, "scripts/summarize_roadvehicles.py", str(RESULTS_DIR), "--allow-incomplete"], check=True)
summary_df = pd.read_csv(RESULTS_DIR / "summary_roadvehicles.csv").sort_values("method").reset_index(drop=True)
cols = ["method", "run_name", "seed", "epochs_completed", "best_epoch_zero_based", "val_avg_percent", "val_wga_percent", "test_avg_percent", "test_wga_percent", "test_worst_group"]
print("\n=== MATRIX C-HARD: ERM vs. GROUPDRO SUMMARY ===")
print(summary_df[cols].to_string(index=False))

if len(summary_df) == 2:
    erm_w = float(summary_df[summary_df["method"] == "erm"]["test_wga_percent"].iloc[0])
    gd_w = float(summary_df[summary_df["method"] == "groupdro"]["test_wga_percent"].iloc[0])
    print(f"\n>>> WGA GAP (GroupDRO - ERM) on Matrix C-Hard = {gd_w - erm_w:+.2f} pp (GroupDRO={gd_w:.2f}% vs ERM={erm_w:.2f}%) <<<")

ROLES = [
    ["A", "A", "A", "N", "C", "N", "C", "C"],
    ["A", "C", "A", "A", "C", "N", "N", "C"],
    ["A", "C", "N", "A", "A", "N", "C", "C"],
    ["C", "C", "N", "C", "C", "C", "A", "A"],
]
for _, row in summary_df.iterrows():
    mat = np.array([[row[f"test_g{y*8+b}_acc_percent"] for b in range(8)] for y in range(4)])
    vA = np.mean([mat[y, b] for y in range(4) for b in range(8) if ROLES[y][b] == "A"])
    vN = np.mean([mat[y, b] for y in range(4) for b in range(8) if ROLES[y][b] == "N"])
    vC = np.mean([mat[y, b] for y in range(4) for b in range(8) if ROLES[y][b] == "C"])
    print(f"\n{row['method'].upper()} (Ep {int(row['best_epoch_zero_based'])}): [A]={vA:.2f}% | [N]={vN:.2f}% | [C]={vC:.2f}% | [A]-[C]={vA-vC:+.2f} pp")

import matplotlib.pyplot as plt
from data.roadvehicles_dataset import FOREGROUND_CLASSES, BACKGROUND_CLASSES

fig, axes = plt.subplots(1, len(summary_df), figsize=(8.8 * len(summary_df), 4.6), squeeze=False, constrained_layout=True)
for ax, (_, row) in zip(axes[0], summary_df.iterrows()):
    mat = np.array([[row[f"test_g{y*8+b}_acc_percent"] for b in range(8)] for y in range(4)])
    im = ax.imshow(mat, vmin=30, vmax=100, cmap="RdYlGn", aspect="auto")
    ax.set_xticks(range(8))
    ax.set_xticklabels(BACKGROUND_CLASSES, rotation=25, ha="right")
    ax.set_yticks(range(4))
    ax.set_yticklabels(FOREGROUND_CLASSES)
    ax.set_title(f"{row['method'].upper()} on Matrix C-Hard (Ep {int(row['best_epoch_zero_based'])})\nTest Avg={row['test_avg_percent']:.2f}% | WGA={row['test_wga_percent']:.2f}%")
    for y in range(4):
        for b in range(8):
            ax.text(b, y, f"{mat[y, b]:.1f}\n[{ROLES[y][b]}]", ha="center", va="center", color="black", fontsize=8.5, fontweight="bold")
fig.colorbar(im, ax=axes[0].tolist(), fraction=0.015, pad=0.015).set_label("Accuracy (%)")
hpath = RESULTS_DIR / f"matrix_c_hard_erm_groupdro_seed{SEED}_4x8_heatmap.png"
plt.savefig(hpath, dpi=180, bbox_inches="tight")
plt.show()
"""
        ),
        md("## 5. Đóng gói Backup Kết quả Matrix C-Hard (ERM & GroupDRO)"),
        code(
            r"""backup_base = WORK_ROOT / f"matrix-c-hard-erm-groupdro-seed{SEED}-backup"
backup_zip = shutil.make_archive(str(backup_base), "zip", RESULTS_DIR)
print(f"Download from Output: {backup_zip} ({pathlib.Path(backup_zip).stat().st_size / (1024*1024):.1f} MB)")
"""
        ),
    ]
    return save_and_verify(cells, "matrix_c_hard_erm_groupdro_2gpu_kaggle.ipynb")


def build_poter_notebook():
    cells = [
        md(
            """# RoadVehicles Matrix C-Hard (80% Background Ceiling) — POTER $\\alpha \\in \\{0.1, 0.3\\}$ (Dual-GPU T4 ×2)

Notebook này chạy **POTER** trên **đúng tập Matrix C-Hard 4.000 ảnh** (khớp bit-for-bit SHA-256 với notebook ERM/GroupDRO, dùng chung tập Val 1.920 / Test 2.880 / Val Ref 840):
- **GPU 0 (`T4-0`):** `POTER (α = 0.1)` (`seed = 1`, `300 epochs`)
- **GPU 1 (`T4-1`):** `POTER (α = 0.3)` (`seed = 1`, `300 epochs`)

Thời gian chạy dự kiến: **~5,5–6,0 giờ** trong 1 phiên Kaggle T4 ×2.

### Hướng dẫn chạy trên Kaggle
1. Chọn Accelerator: **GPU T4 x2**, bật **Internet: ON**.
2. Bấm **+ Add Input** gắn dataset **`RoadVehicles_4x8_POTER_final`**.
3. Không cần sửa gì — bấm **Save & Run All**!
"""
        ),
        code(
            f'''import base64, hashlib, io, json, os, pathlib, shutil, subprocess, sys, threading, time, zipfile

IS_KAGGLE = pathlib.Path("/kaggle/working").exists()

if IS_KAGGLE:
    WORK_ROOT = pathlib.Path("/kaggle/working")
    POTER_ROOT = WORK_ROOT / "POTER"
    POTER_ROOT.mkdir(parents=True, exist_ok=True)
    payload = "{payload}"
    with zipfile.ZipFile(io.BytesIO(base64.b64decode(payload))) as z:
        z.extractall(POTER_ROOT)
    ORIG_DATA_DIR = WORK_ROOT / "poter-data-orig"
    DATA_DIR = WORK_ROOT / "poter-data-hard"
    FEATURE_DIR = WORK_ROOT / "poter-features-hard"
    RESULTS_DIR = WORK_ROOT / "matrix-c-hard-poter-results"
else:
    cwd = pathlib.Path.cwd().resolve()
    candidates = [cwd / "baselines" / "poter", cwd.parent / "baselines" / "poter", cwd]
    POTER_ROOT = next((p for p in candidates if (p / "extract_features.py").is_file()), None)
    assert POTER_ROOT is not None, f"Could not locate baselines/poter from {{cwd}}"
    WORK_ROOT = POTER_ROOT.parents[1] / "outputs" / "matrix_c_hard_poter_run"
    ORIG_DATA_DIR = WORK_ROOT / "data_orig"
    DATA_DIR = WORK_ROOT / "data_hard"
    FEATURE_DIR = WORK_ROOT / "features_hard"
    RESULTS_DIR = WORK_ROOT / "results"

for d in (ORIG_DATA_DIR, DATA_DIR, FEATURE_DIR, RESULTS_DIR):
    d.mkdir(parents=True, exist_ok=True)

os.chdir(POTER_ROOT)
if str(POTER_ROOT) not in sys.path:
    sys.path.insert(0, str(POTER_ROOT))

import numpy as np
import pandas as pd
import torch, torchvision, scipy, sklearn, tqdm, PIL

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
        md("## 1. Cấu hình POTER trên Matrix C-Hard (`alpha = 0.1` trên GPU 0 vs `alpha = 0.3` trên GPU 1)"),
        code(
            r"""F_POWERS = [0.1, 0.3]
SEED = 1
EPOCHS = 300
BATCH_SIZE = 128 if MIN_VRAM_GB >= 12 else 64
LR = 1e-5
WEIGHT_DECAY = 1.0
AUGMENT_DATA = True
CLIP_CAP = 20.0
REG_SCALE = 0.03
REF_SEED = 0

REQUIRE_TWO_GPUS = True
MAX_HOURS_PER_RUN = 10.8
THREADS_PER_WORKER = max(1, (os.cpu_count() or 4) // max(len(F_POWERS), 1))

DATASET_ZIP_OR_DIR = None
RESUME_ARCHIVE_OR_DIR = None

if len(F_POWERS) > 1 and GPU_COUNT < 2 and REQUIRE_TWO_GPUS:
    raise RuntimeError(f"Cần 2 GPU (GPU T4 x2) để chạy song song {F_POWERS}, hiện chỉ có {GPU_COUNT} GPU.")

ABLATION_GPU_PLAN = [(fp, idx % GPU_COUNT) for idx, fp in enumerate(F_POWERS)]
print(f"Matrix C-Hard POTER Config: f_powers={F_POWERS}, seed={SEED}, epochs={EPOCHS}, bs={BATCH_SIZE}, lr={LR}, wd={WEIGHT_DECAY}")
"""
        ),
        md("## 2. Khởi tạo tập con Matrix C-Hard (khớp 100% SHA-256 với ERM/GroupDRO)"),
        code(DATA_PREP_CELL),
        md("## 3. Trích xuất Feature ResNet-50 cho Matrix C-Hard & Kiểm tra Trọng số OT"),
        code(
            r"""FEATURE_CACHE = FEATURE_DIR / "roadvehicles_matrix_c_hard.pt"
if not FEATURE_CACHE.exists():
    cmd = [
        sys.executable, "-u", "extract_features.py",
        "--dataset", "RoadVehicles",
        "--data_dir", str(DATA_DIR),
        "--ref_per_group", REF_PER_GROUP_CLI,
        "--ref_seed", str(REF_SEED),
        "--output", str(FEATURE_CACHE),
        "--batch_size", "32",
        "--gpu", "0",
    ]
    subprocess.run(cmd, check=True)

try:
    _ = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V1)
except AttributeError:
    _ = torchvision.models.resnet50(pretrained=True)
del _

from ot_reweight import compute_ot_potentials, compute_sample_weights
cache = torch.load(FEATURE_CACHE, map_location="cpu", weights_only=False)
f_star = compute_ot_potentials(cache["X_train"], cache["y_train"], cache["X_val"], cache["y_val"], reg_scale=REG_SCALE, device="cpu")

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
    mA, mN, mC = float(w[train_roles == "A"].mean()), float(w[train_roles == "N"].mean()), float(w[train_roles == "C"].mean())
    ess = float((w.sum() ** 2) / (w ** 2).sum())
    ot_diag.append({"f_power": fp, "mean_A": round(mA, 4), "mean_N": round(mN, 4), "mean_C": round(mC, 4), "ratio_C_over_A": round(mC/max(mA,1e-12), 3), "max_w": round(float(w.max()), 3), "ess": round(ess, 1), "ess_pct": round(100*ess/len(w), 2)})
    print(f"  alpha={fp:4.2f}: [A]={mA:.3f} | [N]={mN:.3f} | [C]={mC:.3f} | [C]/[A]={mC/max(mA,1e-12):5.2f}x | max_w={w.max():5.2f} | ESS={ess:6.1f}/{len(w)} ({100*ess/len(w):.1f}%)")
(RESULTS_DIR / "ot_matrix_c_hard_diagnostics.json").write_text(json.dumps(ot_diag, indent=2), encoding="utf-8")
del cache
"""
        ),
        md("## 4. Huấn luyện Song Song POTER (`alpha=0.1` trên GPU 0 & `alpha=0.3` trên GPU 1)"),
        code(
            r"""print_lock = threading.Lock()
LOG_PREFIXES = ("Method:", "[POTER]", "Summary epoch", "Epoch seconds:", "Training ", "Session budget")

def stream_worker_output(tag, proc, tail_buf):
    for line in proc.stdout:
        s = line.strip()
        if not s:
            continue
        tail_buf.append(s)
        if len(tail_buf) > 40:
            del tail_buf[0]
        if any(s.startswith(p) for p in LOG_PREFIXES):
            with print_lock:
                print(f"[{tag}] {s}", flush=True)

t0 = time.monotonic()
workers = []
for fp, gpu_id in ABLATION_GPU_PLAN:
    run_dir = RESULTS_DIR / "RoadVehicles" / f"POTER_RVHard_f{fp}_cap{CLIP_CAP}_ep{EPOCHS}_seed{SEED}"
    cmd = [
        sys.executable, "-u", "scripts/kaggle_roadvehicles.py",
        "--method", "poter",
        "--data-dir", str(DATA_DIR),
        "--cache", str(FEATURE_CACHE),
        "--run-dir", str(run_dir),
        "--seed", str(SEED),
        "--epochs", str(EPOCHS),
        "--batch-size", str(BATCH_SIZE),
        "--lr", str(LR),
        "--weight-decay", str(WEIGHT_DECAY),
        "--f-power", str(fp),
        "--clip-cap", str(CLIP_CAP),
        "--reg-scale", str(REG_SCALE),
        "--gpu", "0",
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

    tag = f"T4-{gpu_id} | POTER a={fp} | seed={SEED}"
    print(f"=== Launching [{tag}] -> {run_dir} ===", flush=True)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env)
    tail = []
    th = threading.Thread(target=stream_worker_output, args=(tag, proc, tail), daemon=True)
    th.start()
    workers.append({"tag": tag, "fp": fp, "run_dir": run_dir, "proc": proc, "thread": th, "tail": tail})

failed = []
for w in workers:
    ret = w["proc"].wait()
    w["thread"].join()
    print(f"=== Finished [{w['tag']}]: {'OK' if ret == 0 else f'FAILED ({ret})'} ===", flush=True)
    if ret != 0:
        failed.append(w)

print(f"\nTotal parallel wall-clock time: {(time.monotonic() - t0)/3600:.2f} hours", flush=True)
if failed:
    for w in failed:
        print("\n".join(w["tail"][-30:]))
    raise RuntimeError("Matrix C-Hard POTER run failed.")
"""
        ),
        md("## 5. Tổng hợp Kết quả POTER trên Matrix C-Hard & Đóng gói Backup"),
        code(
            r"""subprocess.run([sys.executable, "scripts/summarize_roadvehicles.py", str(RESULTS_DIR), "--allow-incomplete"], check=True)
summary_df = pd.read_csv(RESULTS_DIR / "summary_roadvehicles.csv").sort_values("run_name").reset_index(drop=True)
cols = ["run_name", "seed", "epochs_completed", "best_epoch_zero_based", "val_avg_percent", "val_wga_percent", "test_avg_percent", "test_wga_percent", "test_worst_group"]
print("\n=== MATRIX C-HARD: POTER SUMMARY ===")
print(summary_df[cols].to_string(index=False))

ROLES = [
    ["A", "A", "A", "N", "C", "N", "C", "C"],
    ["A", "C", "A", "A", "C", "N", "N", "C"],
    ["A", "C", "N", "A", "A", "N", "C", "C"],
    ["C", "C", "N", "C", "C", "C", "A", "A"],
]
for _, row in summary_df.iterrows():
    mat = np.array([[row[f"test_g{y*8+b}_acc_percent"] for b in range(8)] for y in range(4)])
    vA = np.mean([mat[y, b] for y in range(4) for b in range(8) if ROLES[y][b] == "A"])
    vN = np.mean([mat[y, b] for y in range(4) for b in range(8) if ROLES[y][b] == "N"])
    vC = np.mean([mat[y, b] for y in range(4) for b in range(8) if ROLES[y][b] == "C"])
    print(f"\n{row['run_name']} (Ep {int(row['best_epoch_zero_based'])}): [A]={vA:.2f}% | [N]={vN:.2f}% | [C]={vC:.2f}% | Bias Inv ([C]-[A])={vC-vA:+.2f} pp")

fp_tag = "_".join(str(fp).replace(".", "p") for fp in F_POWERS)
backup_base = WORK_ROOT / f"matrix-c-hard-poter-f{fp_tag}-seed{SEED}-backup"
backup_zip = shutil.make_archive(str(backup_base), "zip", RESULTS_DIR)
print(f"\nDownload from Output: {backup_zip} ({pathlib.Path(backup_zip).stat().st_size / (1024*1024):.1f} MB)")
"""
        ),
    ]
    return save_and_verify(cells, "matrix_c_hard_poter_2gpu_kaggle.ipynb")


def save_and_verify(cells, out_name):
    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10"},
            "kaggle": {"isInternetEnabled": True, "isGpuEnabled": True, "accelerator": "nvidiaTeslaT4"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    out = repo_root / "notebooks" / out_name
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    loaded = json.loads(out.read_text(encoding="utf-8"))
    for cell in loaded["cells"]:
        if cell["cell_type"] == "code":
            ast.parse("".join(cell["source"]))
    print(f"Built & AST-verified: {out} ({len(loaded['cells'])} cells)")
    return out


if __name__ == "__main__":
    build_erm_groupdro_notebook()
    build_poter_notebook()
