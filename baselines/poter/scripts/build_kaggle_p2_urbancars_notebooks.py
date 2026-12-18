"""Build Phase 2 (External Benchmark — UrbanCars CVPR 2023) Dual-GPU Kaggle notebooks:
  1. notebooks/P2_UrbanCars_Part1_ERM_POTER_FP16_2GPU.ipynb
     -> 6 pure-FP16 runs (~8.1h on T4 x2): ERM (s1..3) + Vanilla POTER (alpha=0.10, s1..3).
  2. notebooks/P2_UrbanCars_Part2_AutoESS_DualChi2_FP16_2GPU.ipynb
     -> 6 pure-FP16 runs (~8.3h on T4 x2): Auto-ESS Only (prospective tau_pred, s1..3)
        + Dual-chi2 POTER (prospective tau_pred, rho=0.50, s1..3).
  3. notebooks/P2_UrbanCars_Part3_Gate2RunnerUp_FP16_2GPU.ipynb
     -> 3 pure-FP16 runs (~5.4h on T4 x2, run after Gate 2): Gate 2 strongest competitor
        (switch GATE2_RUNNERUP = "A4" or "A6", s1..3), with optional Tuned POTER (alpha=0.30) CE.

All 3 notebooks enforce Advisor Point #3:
  - Zero training group labels
  - Deterministic disjoint 50/50 per-group partition of official `val` -> `Val-Ref` vs `Val-Select`
  - Locked split manifest SHA-256 identical across Part 1 / Part 2 / Part 3
  - 0% test leakage (official `test` evaluated ONCE on best_validation.pt)
  - Prospective tau_pred = min(0.50, 60 * M / min_y n_y) computed automatically from train counts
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
    root / "scripts/fast_matrix_c_hard_worker.py",
    root / "scripts/fast_urbancars_worker.py",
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


def make_urbancars_notebook(
    title_md: str,
    job_config_code: str,
    archive_name: str,
    results_subdir: str,
):
    cells = [
        md(title_md),
        md("## 1. Khởi tạo môi trường & Giải nén mã nguồn (FP64 Fast-DRO + Auto-ESS + UrbanCars Worker)"),
        code(
            f'''import base64, hashlib, io, json, os, pathlib, queue, shutil, subprocess, sys, tarfile, threading, time, zipfile

IS_KAGGLE = pathlib.Path("/kaggle/working").exists()
POTER_BUNDLE_B64 = "{payload}"

if IS_KAGGLE:
    WORK_ROOT = pathlib.Path("/kaggle/working")
    POTER_ROOT = WORK_ROOT / "poter_repo"
    DATA_ROOT = WORK_ROOT / "urbancars_data"
    FEATURE_DIR = WORK_ROOT / "features_urbancars"
    RESULTS_DIR = WORK_ROOT / "{results_subdir}"
    POTER_ROOT.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(base64.b64decode(POTER_BUNDLE_B64)), "r") as zf:
        zf.extractall(POTER_ROOT)
    print(f"Unpacked verified POTER + UrbanCars repo -> {{POTER_ROOT}}")
else:
    cwd = pathlib.Path.cwd()
    candidates = [cwd / "baselines" / "poter", cwd.parent / "baselines" / "poter", cwd]
    POTER_ROOT = next((p for p in candidates if (p / "extract_features.py").is_file()), None)
    assert POTER_ROOT is not None
    WORK_ROOT = POTER_ROOT.parents[1] / "outputs" / "{results_subdir}"
    DATA_ROOT = WORK_ROOT / "urbancars_data"
    FEATURE_DIR = WORK_ROOT / "features_urbancars"
    RESULTS_DIR = WORK_ROOT / "{results_subdir}"

for d in (DATA_ROOT, FEATURE_DIR, RESULTS_DIR):
    d.mkdir(parents=True, exist_ok=True)

os.chdir(POTER_ROOT)
if str(POTER_ROOT) not in sys.path:
    sys.path.insert(0, str(POTER_ROOT))
if str(POTER_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(POTER_ROOT / "scripts"))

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
        md("## 2. Chuẩn bị UrbanCars & Tách đôi sạch 50/50 `Val-Ref` / `Val-Select` (0% Test Leakage)"),
        code(
            r"""from fast_urbancars_worker import (
    GROUP_NAMES,
    build_or_load_manifest,
    extract_urbancars_feature_cache,
    resolve_urbancars_root,
    sha256_file,
)

DATASET_ZIP_OR_DIR = None   # Để None để tự tìm trong /kaggle/input/
RESUME_ARCHIVE_OR_DIR = None
SPLIT_SEED = 0              # Khóa cứng seed tách 50/50 Val-Ref vs Val-Select trên cả Part 1, 2, 3!
REF_MODE = "conflicting"    # Chuẩn POTER: dùng 6 nhóm [AC]/[CA]/[CC] trong Val-Ref làm Reference OT

def locate_urbancars_source(override=None):
    if override is not None:
        p = pathlib.Path(override)
        assert p.exists(), f"DATASET_ZIP_OR_DIR not found: {p}"
        return p

    # Check already extracted dir
    try:
        return resolve_urbancars_root(DATA_ROOT)
    except FileNotFoundError:
        pass

    kaggle_input = pathlib.Path("/kaggle/input")
    if kaggle_input.is_dir():
        dir_hits, arch_hits = [], []
        for dirpath, dirnames, filenames in os.walk(kaggle_input, followlinks=True):
            dp = pathlib.Path(dirpath)
            if {"train", "val", "test"}.issubset(set(dirnames)):
                if any("obj-urban" in p.name.lower() for p in (dp / "train").iterdir()):
                    dir_hits.append(dp)
            for fn in filenames:
                low = fn.lower()
                if ("urban" in low or "car" in low) and (low.endswith(".zip") or low.endswith(".tar.gz") or low.endswith(".tgz") or low.endswith(".tar")):
                    arch_hits.append(dp / fn)
        if dir_hits:
            for d in sorted(dir_hits):
                if "0.95" in str(d):
                    return d
            return sorted(dir_hits)[0]
        if arch_hits:
            return sorted(arch_hits)[0]

    for cand in [
        POTER_ROOT.parents[1] / "data" / "urbancars",
        POTER_ROOT.parents[1] / "data" / "urbancars.zip",
    ]:
        if cand.exists():
            return cand

    raise FileNotFoundError(
        "Không tìm thấy dataset UrbanCars trong /kaggle/input!\n"
        "Cách gắn:\n"
        "  1) Bấm '+ Add Input' trên Kaggle -> tìm dataset UrbanCars (hoặc upload urbancars.zip sinh từ facebookresearch/Whac-A-Mole).\n"
        "  2) Cấu trúc chuẩn: bg-0.95_co_occur_obj-0.95/{train,val,test}/obj-*_bg-*_co_occur_obj-*/*.jpg"
    )

src = locate_urbancars_source(DATASET_ZIP_OR_DIR)
print("Found UrbanCars source:", src)

if src.is_file():
    extracted_dir = DATA_ROOT / "extracted"
    if not extracted_dir.exists():
        print(f"Extracting {src} -> {extracted_dir} ...")
        extracted_dir.mkdir(parents=True, exist_ok=True)
        low = src.name.lower()
        if low.endswith(".zip"):
            with zipfile.ZipFile(src, "r") as zf:
                zf.extractall(extracted_dir)
        else:
            with tarfile.open(src, "r:*") as tf:
                tf.extractall(extracted_dir)
    UC_ROOT = resolve_urbancars_root(extracted_dir)
else:
    UC_ROOT = resolve_urbancars_root(src)

MANIFEST_CSV = RESULTS_DIR / "urbancars_split_manifest.csv"
manifest_df = build_or_load_manifest(UC_ROOT, MANIFEST_CSV, split_seed=SPLIT_SEED)
MANIFEST_SHA = sha256_file(MANIFEST_CSV)

print(f"\nUrbanCars Root         : {UC_ROOT}")
print(f"Locked Split SHA-256   : {MANIFEST_SHA}")
print("Split counts           :", manifest_df["split_name"].value_counts().to_dict())
tr_counts = manifest_df[manifest_df["split_name"] == "train"]["y"].value_counts().sort_index().to_dict()
min_n_y = int(min(tr_counts.values()))
M_ENVS = 4  # 2 backgrounds x 2 co-occurring objects
TAU_PRED = round(min(0.50, (60.0 * M_ENVS) / float(min_n_y)), 4)
print(f"Train per-class counts : {tr_counts} | M={M_ENVS} -> Prospective tau_pred = {TAU_PRED}")
print("\nPer-group counts (train / val_ref / val_select / test):")
ct = pd.crosstab(manifest_df["group_id"], manifest_df["split_name"])[["train", "val_ref", "val_select", "test"]]
ct.index = [GROUP_NAMES[i] for i in ct.index]
print(ct.to_string())

if RESUME_ARCHIVE_OR_DIR is not None:
    rsrc = pathlib.Path(RESUME_ARCHIVE_OR_DIR)
    if rsrc.is_file() and rsrc.suffix.lower() == ".zip":
        with zipfile.ZipFile(rsrc, "r") as zf:
            zf.extractall(RESULTS_DIR)
    else:
        shutil.copytree(rsrc, RESULTS_DIR, dirs_exist_ok=True)
"""
        ),
        md("## 3. Cấu hình Lịch Chạy (UrbanCars — 100% Thuần FP16 + FP64 Fast-DRO)"),
        code(
            job_config_code
            + r"""
EPOCHS = 300
LR = 1e-5
WEIGHT_DECAY = 1.0
BATCH_SIZE = 128 if MIN_VRAM_GB >= 12 else 64
EVAL_EVERY = 1
CLIP_CAP = 20.0
REG_SCALE = 0.03
ROBUST_STEP_SIZE = 0.01
AUGMENT_DATA = True
USE_AMP = True

MAX_SESSION_HOURS = 11.4
NUM_WORKERS_PER_GPU = 2
THREADS_PER_WORKER = max(1, (os.cpu_count() or 4) // max(GPU_COUNT, 1))
INCLUDE_CKPTS_IN_ZIP = False  # Siêu nhẹ (~5-15 MB) JSON/CSV/predictions; đặt True nếu cần lưu .pt

print(f"\nUrbanCars Plan ({len(JOB_LIST)} runs across {GPU_COUNT} GPU(s), prospective tau_pred={TAU_PRED}):")
for pfx, method, s, fpow, ptau, gtau, rho in JOB_LIST:
    print(f"  - {pfx}_s{s}: method={method}, alpha={fpow}, per_cls_tau={ptau}, glob_tau={gtau}, rho={rho}")
"""
        ),
        md("## 4. Pre-cache ResNet-50, Trích xuất Feature Cache (`Val-Ref`) & Chẩn đoán Stage-1"),
        code(
            r"""try:
    _m = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V1)
except AttributeError:
    _m = torchvision.models.resnet50(pretrained=True)
del _m

NEEDS_CACHE = any(j[1] == "poter" for j in JOB_LIST)
FEATURE_CACHE = FEATURE_DIR / f"urbancars_ref_{REF_MODE}.pt"
if NEEDS_CACHE:
    t_f = time.monotonic()
    extract_urbancars_feature_cache(
        UC_ROOT, MANIFEST_CSV, FEATURE_CACHE, ref_mode=REF_MODE, batch_size=128
    )
    print(f"UrbanCars Feature Cache ready in {(time.monotonic() - t_f):.1f}s -> {FEATURE_CACHE}")

    from ot_reweight import (
        compute_auto_ess_weights,
        compute_global_auto_ess_weights,
        compute_ot_potentials,
        compute_sample_weights,
    )
    cache_obj = torch.load(FEATURE_CACHE, map_location="cpu", weights_only=False)
    f_star = compute_ot_potentials(
        cache_obj["X_train"], cache_obj["y_train"], cache_obj["X_val"], cache_obj["y_val"],
        reg_scale=REG_SCALE, device="cuda:0",
    )
    y_arr = np.asarray(cache_obj["y_train"])
    g_arr = np.asarray(cache_obj["g_train"])
    w_a10 = compute_sample_weights(f_star, y_arr, f_power=0.10, clip_cap=CLIP_CAP)
    w_p, d_p = compute_auto_ess_weights(f_star, y_arr, target_ess_ratio=TAU_PRED, clip_cap=CLIP_CAP)
    w_g, d_g = compute_global_auto_ess_weights(f_star, y_arr, target_ess_ratio=TAU_PRED, clip_cap=CLIP_CAP)
    print("\n=== URBANCARS STAGE-1 DIAGNOSTICS ===")
    for label, w in [("Vanilla alpha=0.10", w_a10), (f"Per-Class Auto-ESS (tau={TAU_PRED})", w_p), (f"Global Auto-ESS (tau={TAU_PRED})", w_g)]:
        ess_pct = 100.0 * (w.sum() ** 2) / ((w ** 2).sum() * len(w))
        m_aa = float(w[np.isin(g_arr, [0, 7])].mean())
        m_cc = float(w[np.isin(g_arr, [3, 4])].mean())
        print(f"  {label:34s} | Global ESS={ess_pct:5.2f}% | mean[AA]={m_aa:.3f} | mean[CC]={m_cc:.3f} | CC/AA={m_cc/max(m_aa,1e-12):.2f}x")
    (RESULTS_DIR / "urbancars_stage1_diagnostics.json").write_text(
        json.dumps({"tau_pred": TAU_PRED, "manifest_sha256": MANIFEST_SHA, "per_class": d_p, "global": d_g}, indent=2),
        encoding="utf-8",
    )
    del cache_obj, f_star
else:
    print("No POTER jobs in this notebook; skipping feature cache.")
"""
        ),
        md("## 5. Huấn luyện Song Song T4 ×2"),
        code(
            r"""job_queue = queue.Queue()
pending_count = 0
for prefix, method, seed, f_power, p_tau, g_tau, dro_rho in JOB_LIST:
    run_name = f"{prefix}_s{seed}"
    run_dir = RESULTS_DIR / run_name
    if (run_dir / "test_eval.json").is_file():
        print(f"SKIP (already done): {run_name}")
    else:
        job_queue.put({
            "prefix": prefix, "method": method, "seed": seed,
            "f_power": f_power, "auto_ess_tau": p_tau, "global_auto_ess_tau": g_tau,
            "fast_dro_rho": dro_rho, "run_name": run_name, "run_dir": run_dir,
        })
        pending_count += 1

print(f"\nQueued {pending_count}/{len(JOB_LIST)} UrbanCars runs across {GPU_COUNT} GPU(s)...")

SESSION_T0 = time.monotonic()
print_lock = threading.Lock()
worker_errors = []
completed_jobs = []
WORKER_SCRIPT = POTER_ROOT / "scripts" / "fast_urbancars_worker.py"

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
            "--method", job["method"],
            "--uc-dir", str(UC_ROOT),
            "--manifest", str(MANIFEST_CSV),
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
            elif job["global_auto_ess_tau"] is not None:
                cmd += ["--global-auto-ess-tau", str(job["global_auto_ess_tau"])]
            else:
                cmd += ["--f-power", str(job["f_power"])]
        elif job["method"] == "groupdro":
            cmd += ["--robust-step-size", str(ROBUST_STEP_SIZE)]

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
        md("## 6. Tổng hợp Bảng UrbanCars (8-Group WGA + Official BG/CoObj/Both Gaps) & Backup `.zip`"),
        code(
            f'''rows, by_key = [], {{}}
for p in sorted(RESULTS_DIR.glob("*/test_eval.json")):
    d = json.loads(p.read_text(encoding="utf-8"))
    mkey = p.parent.name.rsplit("_s", 1)[0]
    by_key.setdefault(mkey, []).append(d)
    rows.append({{
        "Method": mkey, "Seed": d["seed"], "Best Ep": d["best_epoch"],
        "Val WGA": round(d["val_wga_percent"], 2),
        "Test Avg": round(d["test_avg_percent"], 2),
        "Test WGA": round(d["test_wga_percent"], 2),
        "ID Acc": round(d["id_acc_percent"], 2),
        "BG Gap": round(d["bg_gap_pp"], 2),
        "CoObj Gap": round(d["co_gap_pp"], 2),
        "Both Gap": round(d["bg_and_co_gap_pp"], 2),
        "Worst": d["test_worst_group"],
        "Min": d.get("runtime_minutes", 0.0),
    }})

pd.DataFrame(rows).to_csv(RESULTS_DIR / "summary_urbancars_per_seed.csv", index=False)
print("=== URBANCARS PER-SEED RESULTS ===")
print(pd.DataFrame(rows).to_string(index=False))

agg = {{"dataset": "UrbanCars", "manifest_sha256": MANIFEST_SHA, "tau_pred": TAU_PRED, "methods": {{}}}}
print("\\n=== URBANCARS AGGREGATE (Mean +- SD) ===")
for mkey in sorted(by_key):
    runs = by_key[mkey]
    def _ms(k):
        v = [float(r[k]) for r in runs]
        return round(float(np.mean(v)), 4), (round(float(np.std(v, ddof=1)), 4) if len(v) > 1 else 0.0)
    wga_m, wga_s = _ms("test_wga_percent")
    avg_m, avg_s = _ms("test_avg_percent")
    id_m, _ = _ms("id_acc_percent")
    bg_m, _ = _ms("bg_gap_pp")
    co_m, _ = _ms("co_gap_pp")
    bo_m, _ = _ms("bg_and_co_gap_pp")
    agg["methods"][mkey] = {{
        "n_seeds": len(runs),
        "test_avg_mean": avg_m, "test_avg_sd": avg_s,
        "test_wga_mean": wga_m, "test_wga_sd": wga_s,
        "id_acc_mean": id_m, "bg_gap_mean": bg_m, "co_gap_mean": co_m, "bg_and_co_gap_mean": bo_m,
    }}
    print(f"  {{mkey:28s}} (N={{len(runs)}}) | Avg={{avg_m:.2f}}+-{{avg_s:.2f}}% | WGA={{wga_m:.2f}}+-{{wga_s:.2f}}% | BG={{bg_m:+.2f}} Co={{co_m:+.2f}} Both={{bo_m:+.2f}}")

(RESULTS_DIR / "summary_urbancars_aggregate.json").write_text(json.dumps(agg, indent=2), encoding="utf-8")

archive_path = WORK_ROOT / "{archive_name}"
with zipfile.ZipFile(archive_path, "w", zipfile.ZIP_DEFLATED) as zf:
    for p in sorted(RESULTS_DIR.rglob("*")):
        if not p.is_file():
            continue
        if (not INCLUDE_CKPTS_IN_ZIP) and p.suffix in (".pt", ".pth"):
            continue
        zf.write(p, p.relative_to(RESULTS_DIR).as_posix())
print(f"Archive ready: {{archive_path}} ({{archive_path.stat().st_size / 1e6:.2f}} MB)")
'''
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


def write_and_verify(nb, out_path: Path):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(nb, indent=2, ensure_ascii=False), encoding="utf-8")
    parsed = json.loads(out_path.read_text(encoding="utf-8"))
    code_cells = [c for c in parsed["cells"] if c["cell_type"] == "code"]
    for cell in code_cells:
        ast.parse("".join(cell["source"]))
    print(f"Wrote & AST-verified: {out_path.name} ({out_path.stat().st_size/1024:.1f} KB, {len(code_cells)} code cells)")


def main():
    # Part 1: ERM (3s) + Vanilla POTER (alpha=0.10, 3s) — 6 runs (~8.1h T4 x2)
    nb1 = make_urbancars_notebook(
        title_md="""# P2 UrbanCars (Part 1/3) — ERM (3s) + Vanilla POTER α=0.10 (3s) (~8.1h T4 ×2)

Benchmark ngoài **UrbanCars** (CVPR 2023, `8` nhóm đa-shortcut: `bg_ratio=0.95`, `co_occur_obj_ratio=0.95`) — **Part 1 (6 runs = 3 runs/GPU, chạy ĐỘC LẬP & SONG SONG được ngay):**
- `erm` (s1, s2, s3)
- `poter_a0p10` (default $\\alpha=0.10$, s1, s2, s3)
- Tách cố định 50/50 theo nhóm từ official `val` (`SPLIT_SEED=0`) thành **`Val-Ref`** và **`Val-Select`** hoàn toàn tách rời (0% Test Leakage).

### 3 bước chạy trên Kaggle
1. Accelerator: **GPU T4 x2**, **Internet: ON**.
2. **+ Add Input** $\\rightarrow$ gắn dataset `UrbanCars` (`bg-0.95_co_occur_obj-0.95/{train,val,test}/obj-*`).
3. Bấm **Save & Run All** $\\rightarrow$ tải `P2-UrbanCars-Part1-ERM-POTER-backup.zip`.
""",
        job_config_code=r"""# (prefix, method, seed, f_power, auto_ess_tau, global_auto_ess_tau, fast_dro_rho)
JOB_LIST = [
    ("erm",         "erm",   1, None, None, None, 0.00),
    ("poter_a0p10", "poter", 1, 0.10, None, None, 0.00),
    ("erm",         "erm",   2, None, None, None, 0.00),
    ("poter_a0p10", "poter", 2, 0.10, None, None, 0.00),
    ("erm",         "erm",   3, None, None, None, 0.00),
    ("poter_a0p10", "poter", 3, 0.10, None, None, 0.00),
]
""",
        archive_name="P2-UrbanCars-Part1-ERM-POTER-backup.zip",
        results_subdir="results_p2_urbancars_part1",
    )
    write_and_verify(nb1, repo_root / "notebooks" / "P2_UrbanCars_Part1_ERM_POTER_FP16_2GPU.ipynb")

    # Part 2: Auto-ESS Only (prospective tau_pred, 3s) + Dual-chi2 POTER (prospective tau_pred, rho=0.50, 3s) — 6 runs (~8.3h)
    nb2 = make_urbancars_notebook(
        title_md="""# P2 UrbanCars (Part 2/3) — Auto-ESS (3s) + Dual-$\\chi^2$ POTER (3s) (~8.3h T4 ×2)

Benchmark ngoài **UrbanCars** (CVPR 2023, `8` nhóm đa-shortcut) — **Part 2 (6 runs = 3 runs/GPU, chạy SONG SONG được ngay với Part 1):**
- Tự động tính prospective $\\tau_{\\text{pred}} = \\min(0.50,\\; 60 M / \\min_y n_y)$ từ tập train (`0.06` trên 4.000 ảnh/lớp, **0% dò tay**).
- `auto_ess_only` (`tau=TAU_PRED`, s1, s2, s3)
- `dual_chi2` (`tau=TAU_PRED, rho=0.50`, bản vá FP64 Fast-DRO, s1, s2, s3)
- Khóa cứng cùng `SPLIT_SEED=0` $\\rightarrow$ SHA-256 của `Val-Ref` / `Val-Select` khớp 100% Part 1 & Part 3.

### 3 bước chạy trên Kaggle
1. Accelerator: **GPU T4 x2**, **Internet: ON**.
2. **+ Add Input** $\\rightarrow$ gắn dataset `UrbanCars`.
3. Bấm **Save & Run All** $\\rightarrow$ tải `P2-UrbanCars-Part2-AutoESS-DualChi2-backup.zip`.
""",
        job_config_code=r"""# (prefix, method, seed, f_power, auto_ess_tau, global_auto_ess_tau, fast_dro_rho)
JOB_LIST = [
    ("auto_ess_prospective",  "poter", 1, None, TAU_PRED, None, 0.00),
    ("dual_chi2_prospective", "poter", 1, None, TAU_PRED, None, 0.50),
    ("auto_ess_prospective",  "poter", 2, None, TAU_PRED, None, 0.00),
    ("dual_chi2_prospective", "poter", 2, None, TAU_PRED, None, 0.50),
    ("auto_ess_prospective",  "poter", 3, None, TAU_PRED, None, 0.00),
    ("dual_chi2_prospective", "poter", 3, None, TAU_PRED, None, 0.50),
]
""",
        archive_name="P2-UrbanCars-Part2-AutoESS-DualChi2-backup.zip",
        results_subdir="results_p2_urbancars_part2",
    )
    write_and_verify(nb2, repo_root / "notebooks" / "P2_UrbanCars_Part2_AutoESS_DualChi2_FP16_2GPU.ipynb")

    # Part 3: Gate 2 Strongest Competitor (A4 or A6) x 3 seeds (~5.4h, run after Gate 2)
    nb3 = make_urbancars_notebook(
        title_md="""# P2 UrbanCars (Part 3/3) — Đối thủ Mạnh nhất Gate 2 (`A4` hoặc `A6`) × 3 Seeds (~5.4h T4 ×2)

Chạy **sau khi xong Phase 2 (Gate 2)** theo đúng yêu cầu Mục #3c của Thầy: mang nhánh đối thủ mạnh nhất từ Gate 2 (`A4` hoặc `A6`) sang chạy song song trên **UrbanCars** (cùng `SPLIT_SEED=0` & SHA-256 khớp 100% Part 1 & Part 2).

### Chỉ cần đổi đúng 1 dòng ở Cell 3 trước khi chạy:
- Đặt `GATE2_RUNNERUP = "A4"` *(nếu A4: Tuned POTER α=0.30 + Fast-DRO thắng A6 ở Gate 2)*
- Hoặc `GATE2_RUNNERUP = "A6"` *(nếu A6: Global Auto-ESS + Fast-DRO thắng A4 ở Gate 2)*
- *(Tùy chọn)* Đặt `ALSO_RUN_TUNED_POTER_CE = True` nếu muốn chạy thêm `Tuned POTER α=0.30` không Fast-DRO (thành 6 runs ~8.1h).
""",
        job_config_code=r"""# === CHỌN ĐỐI THỦ MẠNH NHẤT TỪ GATE 2 ===
GATE2_RUNNERUP = "A4"            # Đổi thành "A4" hoặc "A6" sau khi xem kết quả Gate 2
ALSO_RUN_TUNED_POTER_CE = False  # Đặt True nếu muốn chạy thêm Tuned POTER alpha=0.30 (không Fast-DRO)

# (prefix, method, seed, f_power, auto_ess_tau, global_auto_ess_tau, fast_dro_rho)
if GATE2_RUNNERUP == "A4":
    JOB_LIST = [
        ("runnerup_A4_tuned_a0p30_dro", "poter", s, 0.30, None, None, 0.50)
        for s in (1, 2, 3)
    ]
elif GATE2_RUNNERUP == "A6":
    JOB_LIST = [
        ("runnerup_A6_global_ess_dro", "poter", s, None, None, TAU_PRED, 0.50)
        for s in (1, 2, 3)
    ]
else:
    raise ValueError(f"GATE2_RUNNERUP must be 'A4' or 'A6', got {GATE2_RUNNERUP!r}")

if ALSO_RUN_TUNED_POTER_CE:
    JOB_LIST += [("poter_tuned_a0p30", "poter", s, 0.30, None, None, 0.00) for s in (1, 2, 3)]
""",
        archive_name="P2-UrbanCars-Part3-Gate2RunnerUp-backup.zip",
        results_subdir="results_p2_urbancars_part3",
    )
    write_and_verify(nb3, repo_root / "notebooks" / "P2_UrbanCars_Part3_Gate2RunnerUp_FP16_2GPU.ipynb")


if __name__ == "__main__":
    main()
