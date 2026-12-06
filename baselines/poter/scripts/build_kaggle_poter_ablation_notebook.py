"""Package the local POTER codebase into a dual-GPU (T4 x2) Kaggle/Local notebook
for running the POTER OT sharpness ablation (alpha in {0.05, 0.3}, seed 1) in parallel
on RoadVehicles 4x8 (32 Groups) with 100% exact parity to alpha=0.1.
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
        """# POTER Sharpness Ablation on RoadVehicles 4×8 — $\\alpha \\in \\{0.05, 0.3\\}$ (Dual-GPU T4 ×2 Parallel)

Notebook này chạy **ablation độ sắc OT** (`f_power` $\\alpha \\in \\{0.05, 0.3\\}$, `seed=1`) song song trên **2 GPU Tesla T4** trong **1 Kaggle session** (~9,3–10,0 giờ tổng) để ghép với kết quả $\\alpha = 0.1$ đã có, tạo bộ sweep hoàn chỉnh $\\alpha \\in \\{0.05, 0.1, 0.3\\}$ nhằm giải thích cơ chế **Bias Inversion** trong bài báo:
- **GPU 0 (`T4-0`):** `POTER` với **`f_power = 0.05`** (nhiệt độ sắc hơn → trọng số `[C]/[A]` gắt hơn → kiểm chứng Bias Inversion mạnh hơn).
- **GPU 1 (`T4-1`):** `POTER` với **`f_power = 0.3`** (nhiệt độ dịu hơn → giảm bỏ đói nhóm `[A]` → kiểm chứng giảm Bias Inversion & tăng Test WGA).

Toàn bộ source code, feature cache, seed và hyperparameter được khóa **khớp 100% FP32 với POTER $\\alpha = 0.1$ Seed 1** (`ResNet-50` ImageNet pretrained, `300 epochs`, `lr=1e-5`, `weight_decay=1.0`, `batch_size=128`, `augment_data=True`, `clip_cap=20.0`, `reg_scale=0.03`, `ref_seed=0`, `seed=1`).

### Hướng dẫn chạy trên Kaggle
1. Chọn Accelerator: **GPU T4 x2** (bắt buộc để chạy song song 2 giá trị $\\alpha$) và bật **Internet: ON**.
2. Bấm **+ Add Input** để gắn dataset **RoadVehicles** (`RoadVehicles_4x8_POTER_final`).
3. Không cần sửa tham số gì — bấm **Save & Run All**.
   - Nếu session bị dừng sớm, gắn file backup `.zip` cũ vào Input hoặc gán `RESUME_ARCHIVE_OR_DIR` ở Cell 1 để tự động resume từng epoch.
"""
    ),
    code(
        '''import base64, hashlib, io, json, os, pathlib, shutil, subprocess, sys, threading, time, zipfile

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
    RESULTS_DIR = WORK_ROOT / "poter-ablation-results"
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
    WORK_ROOT = REPO_ROOT / "outputs" / "poter_roadvehicles_ablation_run"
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
print("RESULTS_DIR:", RESULTS_DIR)
print("PyTorch    :", torch.__version__, "| CUDA:", torch.cuda.is_available())
assert torch.cuda.is_available(), "CUDA GPU is required! Enable GPU T4 x2 in Kaggle Settings."

GPU_COUNT = torch.cuda.device_count()
GPU_VRAM_GB = [torch.cuda.get_device_properties(i).total_memory / 1024**3 for i in range(GPU_COUNT)]
MIN_VRAM_GB = min(GPU_VRAM_GB)
print(f"Detected {GPU_COUNT} GPU(s):")
for i in range(GPU_COUNT):
    print(f"  cuda:{i} -> {torch.cuda.get_device_name(i)} ({GPU_VRAM_GB[i]:.2f} GB VRAM)")
'''
    ),
    md(
        """## 1. Cấu hình POTER Sharpness Ablation (`f_power` $\\in \\{0.05, 0.3\\}$, khớp 100% cấu hình $\\alpha = 0.1$)

- Mặc định `F_POWERS = [0.05, 0.3]` tự động gán **`f_power=0.05` → GPU 0** và **`f_power=0.3` → GPU 1** chạy song song trên cùng `SEED = 1` và `CLIP_CAP = 20.0`.
- Nếu muốn mở rộng thêm $\\alpha = 0.5$ ở lượt chạy sau, chỉ cần đổi `F_POWERS = [0.5]` (tự chạy trên 1 GPU).
"""
    ),
    code(
        r"""# === POTER SHARPNESS ABLATION CONFIGURATION (EXACT PARITY WITH ALPHA=0.1 SEED 1) ===
F_POWERS = [0.05, 0.3]           # Chạy song song: 0.05 -> GPU 0, 0.3 -> GPU 1 (đã có 0.1!)
SEED = 1                         # Cố định Seed 1 để so sánh 1-1 với POTER alpha=0.1 Seed 1
EPOCHS = 300
BATCH_SIZE = 128 if MIN_VRAM_GB >= 12 else 64
LR = 1e-5
WEIGHT_DECAY = 1.0
AUGMENT_DATA = True

# Các tham số OT khác giữ nguyên y hệt run chính alpha=0.1
CLIP_CAP = 20.0
REG_SCALE = 0.03
REF_SEED = 0

# Dual-GPU guard & session time budget (Kaggle hard limit = 12h)
REQUIRE_TWO_GPUS = True
MAX_HOURS_PER_RUN = 10.8
THREADS_PER_WORKER = max(1, (os.cpu_count() or 4) // max(len(F_POWERS), 1))

# Tùy chọn: chỉ định đường dẫn RoadVehicles dataset hoặc backup zip để resume
DATASET_ZIP_OR_DIR = None
RESUME_ARCHIVE_OR_DIR = None

if len(F_POWERS) > 1 and GPU_COUNT < 2:
    msg = (
        f"F_POWERS={F_POWERS} cần chạy song song trên 2 GPU (GPU T4 x2), nhưng hiện chỉ có {GPU_COUNT} GPU. "
        "Hãy chọn Accelerator = 'GPU T4 x2' trong Kaggle Settings (hoặc đổi F_POWERS = [0.3] để chạy 1 cấu hình)."
    )
    if REQUIRE_TWO_GPUS:
        raise RuntimeError(msg)
    print("WARNING:", msg)

assert len(F_POWERS) <= max(GPU_COUNT, 1) or not REQUIRE_TWO_GPUS, (
    f"Notebook này tối ưu cho tối đa {GPU_COUNT} cấu hình chạy song song cùng lúc (nhận được F_POWERS={F_POWERS})."
)

ABLATION_GPU_PLAN = [(fp, idx % GPU_COUNT) for idx, fp in enumerate(F_POWERS)]
print(
    f"POTER Ablation Config: f_powers={F_POWERS}, seed={SEED}, epochs={EPOCHS}, "
    f"batch_size={BATCH_SIZE}, lr={LR}, wd={WEIGHT_DECAY}, augment={AUGMENT_DATA}, "
    f"clip_cap={CLIP_CAP}, reg_scale={REG_SCALE}, ref_seed={REF_SEED}"
)
print("GPU Assignment:", ", ".join(f"alpha={fp} -> GPU {g}" for fp, g in ABLATION_GPU_PLAN))
"""
    ),
    md(
        """## 2. Nạp bộ dữ liệu RoadVehicles 4×8, kiểm tra tập `ref` & khôi phục checkpoint (nếu Resume)"""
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
        POTER_ROOT.parents[1] / "data" / "roadvehicles" / "data" / "final_dataset",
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
        "Hãy bấm '+ Add Input' để thêm dataset RoadVehicles vào Kaggle hoặc gán đường dẫn vào DATASET_ZIP_OR_DIR ở Cell 1."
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
assert len(meta_df) == 12000 and meta_df["group_id"].nunique() == 32

if REF_CFG_PATH.is_file():
    ref_cfg = json.loads(REF_CFG_PATH.read_text(encoding="utf-8"))
    REF_PER_GROUP_CLI = ref_cfg["poter_ref_per_group_cli_arg"]
    print(f"Reference config loaded: mode={ref_cfg.get('protocol_mode')}, total_ref={ref_cfg.get('total_reference_count')}")
else:
    REF_PER_GROUP_CLI = "0:0,1:0,2:0,3:0,4:60,5:0,6:60,7:60,8:0,9:60,10:0,11:0,12:60,13:0,14:0,15:60,16:0,17:60,18:0,19:0,20:0,21:0,22:60,23:60,24:60,25:60,26:0,27:60,28:60,29:60,30:0,31:0"
    print("Using default 14-group bias_conflicting ref_per_group.")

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
"""
    ),
    md(
        """## 3. Trích xuất Feature ResNet-50 (dùng chung) & Đối chiếu Phân phối Trọng số OT theo $\\alpha \\in \\{0.05, 0.1, 0.3\\}$

- Trích `roadvehicles_standard.pt` đúng **1 lần duy nhất** (khớp SHA-256 `4aafee2144f9...` với POTER $\\alpha=0.1$).
- In bảng so sánh trọng số OT (`mean [C]`, `mean [N]`, `mean [A]`, tỷ lệ `[C]/[A]`, `max weight`, `ESS`) cho cả 3 mức $\\alpha \\in \\{0.05, 0.1, 0.3\\}$ trước khi chạy training.
"""
    ),
    code(
        r"""FEATURE_CACHE = FEATURE_DIR / "roadvehicles_standard.pt"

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
    print("Running:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
else:
    print("Using existing feature cache:", FEATURE_CACHE)

# Pre-warm ResNet-50 ImageNet weights on CPU (0 GPU VRAM)
try:
    _ = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V1)
except AttributeError:
    _ = torchvision.models.resnet50(pretrained=True)
del _

h = hashlib.sha256()
with FEATURE_CACHE.open("rb") as fh:
    for chunk in iter(lambda: fh.read(4 * 1024 * 1024), b""):
        h.update(chunk)
print("Feature cache SHA-256:", h.hexdigest())

# CPU-only OT weight diagnostics across alpha in {0.05, 0.1, 0.3, 0.5}
from ot_reweight import compute_ot_potentials, compute_sample_weights

cache = torch.load(FEATURE_CACHE, map_location="cpu", weights_only=False)
f_star = compute_ot_potentials(
    cache["X_train"], cache["y_train"],
    cache["X_val"], cache["y_val"],
    reg_scale=REG_SCALE,
    device="cpu",
)

train_meta = meta_df[meta_df["split"] == 0].reset_index(drop=True)
ROLES_FLAT = [
    "A","A","A","N","C","N","C","C",
    "A","C","A","A","C","N","N","C",
    "A","C","N","A","A","N","C","C",
    "C","C","N","C","C","C","A","A",
]
train_roles = train_meta["group_id"].map(lambda g: ROLES_FLAT[int(g)]).to_numpy()

ot_diag_rows = []
print("\n=== OT Weight Distribution Across Sharpness alpha (clip_cap=20.0) ===")
for fp in sorted(set([0.05, 0.1, 0.3, 0.5, *F_POWERS])):
    w = compute_sample_weights(f_star, cache["y_train"], f_power=fp, clip_cap=CLIP_CAP)
    mA = float(w[train_roles == "A"].mean())
    mN = float(w[train_roles == "N"].mean())
    mC = float(w[train_roles == "C"].mean())
    ess = float((w.sum() ** 2) / (w ** 2).sum())
    ratio = mC / max(mA, 1e-12)
    ot_diag_rows.append({
        "f_power": fp, "clip_cap": CLIP_CAP,
        "mean_A": round(mA, 4), "mean_N": round(mN, 4), "mean_C": round(mC, 4),
        "ratio_C_over_A": round(ratio, 3),
        "min_w": round(float(w.min()), 5), "max_w": round(float(w.max()), 3),
        "effective_sample_size": round(ess, 1),
        "ess_fraction_percent": round(100.0 * ess / len(w), 2),
    })
    print(
        f"  alpha={fp:4.2f}: [A]={mA:.3f} | [N]={mN:.3f} | [C]={mC:.3f} | "
        f"[C]/[A]={ratio:5.2f}x | max_w={w.max():5.2f} | ESS={ess:6.1f}/{len(w)} ({100*ess/len(w):.1f}%)"
    )

(RESULTS_DIR / "ot_sharpness_weight_diagnostics.json").write_text(
    json.dumps(ot_diag_rows, indent=2), encoding="utf-8"
)
del cache
"""
    ),
    md(
        """## 4. Huấn luyện Song Song POTER Ablation (`alpha=0.05` & `alpha=0.3`, 300 epochs, FP32)

- Mỗi mức $\\alpha$ chạy trong **1 subprocess độc lập** trên GPU riêng (`GPU 0 ↔ alpha=0.05`, `GPU 1 ↔ alpha=0.3`), khóa cùng `SEED = 1`.
- Toàn bộ log live gắn nhãn `[T4-0 | alpha=0.05]` / `[T4-1 | alpha=0.3]`, lưu đầy đủ `best_validation.pt`, `last_training.pt`, `train.csv`, `val.csv`, `test.csv`, `config.json`, `log.txt`.
"""
    ),
    code(
        r"""print_lock = threading.Lock()
LOG_PREFIXES = (
    "Method:",
    "[POTER]",
    "Summary epoch",
    "Epoch seconds:",
    "Training ",
    "Session budget",
)


def make_worker_cmd_and_env(f_power, gpu_id):
    run_dir = RESULTS_DIR / "RoadVehicles" / f"POTER_RV_f{f_power}_cap{CLIP_CAP}_ep{EPOCHS}_seed{SEED}"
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
        "--f-power", str(f_power),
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

for fp, gpu_id in ABLATION_GPU_PLAN:
    run_dir, cmd, env = make_worker_cmd_and_env(fp, gpu_id)
    tag = f"T4-{gpu_id} | alpha={fp}"
    with print_lock:
        print(f"=== Launching POTER Ablation [{tag}] -> {run_dir} ===", flush=True)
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
        "f_power": fp,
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
print(f"\nTotal parallel wall-clock time: {elapsed_h:.2f} hours", flush=True)

if failed:
    for w in failed:
        print(f"\n--- Error tail for [{w['tag']}] ({w['run_dir']}) ---", flush=True)
        log_file = w["run_dir"] / "log.txt"
        if log_file.is_file():
            print("\n".join(log_file.read_text(encoding="utf-8", errors="replace").splitlines()[-30:]), flush=True)
        elif w["tail_buf"]:
            print("\n".join(w["tail_buf"][-30:]), flush=True)
    raise RuntimeError(
        "POTER ablation run(s) failed: " + ", ".join(f"alpha={w['f_power']} (exit={w['ret']})" for w in failed)
    )
"""
    ),
    md(
        """## 5. Tổng hợp Bảng Ablation & Phân tích Bias Inversion (`[C] - [A]`) theo $\\alpha$"""
    ),
    code(
        r"""subprocess.run(
    [sys.executable, "scripts/summarize_roadvehicles.py", str(RESULTS_DIR), "--allow-incomplete"],
    check=True,
)

summary_csv = RESULTS_DIR / "summary_roadvehicles.csv"
summary_df = pd.read_csv(summary_csv).sort_values("run_name").reset_index(drop=True)
display_cols = [
    "run_name", "seed", "epochs_completed", "best_epoch_zero_based",
    "val_avg_percent", "val_wga_percent",
    "test_avg_percent", "test_wga_percent", "test_worst_group",
]
print("\n=== POTER Sharpness Ablation Summary ===")
print(summary_df[display_cols].to_string(index=False))

ROLES = [
    ["A", "A", "A", "N", "C", "N", "C", "C"],
    ["A", "C", "A", "A", "C", "N", "N", "C"],
    ["A", "C", "N", "A", "A", "N", "C", "C"],
    ["C", "C", "N", "C", "C", "C", "A", "A"],
]

for _, row in summary_df.iterrows():
    mat = np.array([[row[f"test_g{y*8+b}_acc_percent"] for b in range(8)] for y in range(4)])
    vals_A = [mat[y, b] for y in range(4) for b in range(8) if ROLES[y][b] == "A"]
    vals_N = [mat[y, b] for y in range(4) for b in range(8) if ROLES[y][b] == "N"]
    vals_C = [mat[y, b] for y in range(4) for b in range(8) if ROLES[y][b] == "C"]
    inv = np.mean(vals_C) - np.mean(vals_A)
    print(f"\n=== {row['run_name']} (Best Val Ep {int(row['best_epoch_zero_based'])}) ===")
    print(f"  [A] Bias-aligned     (11): {np.mean(vals_A):.2f}% (min={np.min(vals_A):.2f}%, max={np.max(vals_A):.2f}%)")
    print(f"  [N] Neutral           (7): {np.mean(vals_N):.2f}% (min={np.min(vals_N):.2f}%, max={np.max(vals_N):.2f}%)")
    print(f"  [C] Bias-conflicting (14): {np.mean(vals_C):.2f}% (min={np.min(vals_C):.2f}%, max={np.max(vals_C):.2f}%)")
    print(f"  Bias Inversion ([C]-[A]) : {inv:+.2f} pp")

import matplotlib.pyplot as plt
from data.roadvehicles_dataset import FOREGROUND_CLASSES, BACKGROUND_CLASSES

panels = []
for _, row in summary_df.iterrows():
    mat = np.array([[row[f"test_g{y*8+b}_acc_percent"] for b in range(8)] for y in range(4)])
    panels.append((
        f"{row['run_name']} (Best Val Ep {int(row['best_epoch_zero_based'])})\n"
        f"Test Avg={row['test_avg_percent']:.2f}% | WGA={row['test_wga_percent']:.2f}%",
        mat,
    ))

fig, axes = plt.subplots(
    1, len(panels), figsize=(8.8 * len(panels), 4.6), squeeze=False, constrained_layout=True
)
for ax, (title, mat) in zip(axes[0], panels):
    im = ax.imshow(mat, vmin=50, vmax=100, cmap="RdYlGn", aspect="auto")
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
heatmap_path = RESULTS_DIR / "poter_roadvehicles_ablation_4x8_heatmap.png"
plt.savefig(heatmap_path, dpi=180, bbox_inches="tight")
plt.show()
print("Saved heatmap:", heatmap_path)
"""
    ),
    md(
        """## 6. Đóng gói Backup Checkpoint & Kết quả POTER Ablation
Tải file `.zip` này từ mục **Output** trên Kaggle về máy để ghép vào bảng ablation $\\alpha \\in \\{0.05, 0.1, 0.3\\}$ trong bài báo.
"""
    ),
    code(
        r"""fp_tag = "_".join(str(fp).replace(".", "p") for fp in F_POWERS)
backup_base = WORK_ROOT / f"poter-roadvehicles-ablation-f{fp_tag}-seed{SEED}-backup"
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

output = repo_root / "notebooks/poter_roadvehicles_ablation_alpha_2gpu_kaggle.ipynb"
output.parent.mkdir(parents=True, exist_ok=True)
output.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
print("Built dual-GPU POTER sharpness ablation notebook at:", output)
