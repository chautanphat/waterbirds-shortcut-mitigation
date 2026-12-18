"""Build Phase 3 External Multi-Class (NICO++95 — FACTS ICCV 2023, 6x6 = 36 groups) Dual-GPU Kaggle notebooks:
  1. notebooks/P2_NICOpp95_Part1_ERM_POTER_FP16_2GPU.ipynb
     -> 6 pure-FP16 runs (~2.5h on T4 x2): ERM (s1..3) + Vanilla POTER (alpha=0.10, s1..3).
  2. notebooks/P2_NICOpp95_Part2_AutoESS_DualChi2_FP16_2GPU.ipynb
     -> 6 pure-FP16 runs (~2.5h on T4 x2): Auto-ESS Only (prospective tau_pred, s1..3)
        + Dual-chi2 POTER (prospective tau_pred, rho=0.50, s1..3).
  3. notebooks/P2_NICOpp95_Part3_Factorial_Oracle_FP16_2GPU.ipynb
     -> 9 pure-FP16 runs (~3.5-4.5h on T4 x2): Gate 2 Winner A4 (Tuned POTER alpha=0.30 + Fast-DRO, s1..3)
        + A6 (Global Auto-ESS + Fast-DRO, s1..3 — key imbalanced-class contrast!) + GroupDRO Oracle (s1..3).

All 3 notebooks:
  - Auto-download official NICO++ Track-1 (`track_1.zip`, 4.80 GB, Dropbox verified HTTP 200 OK)
    with selective extraction of only the 36 FACTS member classes (saves ~40% disk/time) and zip cleanup.
  - Enforce zero training group labels for POTER/Auto-ESS/Dual-chi2, 0% test leakage,
    balanced Test (50/group = 1,800) + disjoint balanced Val-Ref (10/group) & Val-Select (10/group).
  - Lock identical SHA-256 split manifest across Part 1 / Part 2 / Part 3 (`SPLIT_SEED=41`).
  - Match FACTS ICCV 2023 & RoadVehicles/Waterbirds optimizer hyperparameters (`ResNet-50`, SGD `lr=1e-5`, `wd=1.0`).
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
    root / "scripts/fast_nicopp_facts_worker.py",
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


def make_nicopp95_notebook(
    title_md: str,
    job_config_code: str,
    archive_name: str,
    results_subdir: str,
):
    cells = [
        md(title_md),
        md("## 1. Khởi tạo môi trường & Giải nén mã nguồn (FP64 Fast-DRO + Auto-ESS + NICO++95 Worker)"),
        code(
            f'''import base64, hashlib, io, json, os, pathlib, queue, shutil, subprocess, sys, threading, time, zipfile

IS_KAGGLE = pathlib.Path("/kaggle/working").exists()
POTER_BUNDLE_B64 = "{payload}"

if IS_KAGGLE:
    WORK_ROOT = pathlib.Path("/kaggle/working")
    POTER_ROOT = WORK_ROOT / "poter_repo"
    DATA_ROOT = WORK_ROOT / "nicopp_data"
    FEATURE_DIR = WORK_ROOT / "features_nicopp95"
    RESULTS_DIR = WORK_ROOT / "{results_subdir}"
    POTER_ROOT.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(base64.b64decode(POTER_BUNDLE_B64)), "r") as zf:
        zf.extractall(POTER_ROOT)
    print(f"Unpacked verified POTER + NICO++95 repo -> {{POTER_ROOT}}")
else:
    cwd = pathlib.Path.cwd()
    candidates = [cwd / "baselines" / "poter", cwd.parent / "baselines" / "poter", cwd]
    POTER_ROOT = next((p for p in candidates if (p / "extract_features.py").is_file()), None)
    assert POTER_ROOT is not None
    WORK_ROOT = POTER_ROOT.parents[1] / "outputs" / "{results_subdir}"
    DATA_ROOT = WORK_ROOT / "nicopp_data"
    FEATURE_DIR = WORK_ROOT / "features_nicopp95"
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
        md("## 2. Tải NICO++ Track-1 (4.80 GB) & Tạo Split Chuẩn FACTS ICCV 2023 `NICO++95` (6×6 = 36 Nhóm, 0% Leakage)"),
        code(
            r"""from fast_nicopp_facts_worker import (
    CONTEXT_LIST,
    SUPERCLASS_LIST,
    build_or_load_nicopp_facts_manifest,
    extract_nicopp_feature_cache,
    sha256_file,
)

# Khóa cứng cấu hình chia tách giống hệt nhau trên cả Part 1, Part 2 và Part 3!
CORR_STRENGTH = 0.95       # FACTS ICCV 2023 NICO++95
SAMPLES_IN_TEST = 50       # Balanced 50 ảnh/nhóm x 36 = 1,800 test
VAL_PER_GROUP = 20         # Balanced 20 ảnh/nhóm -> 10 Val-Ref (OT) + 10 Val-Select (chọn ckpt)
SPLIT_SEED = 41            # Chuẩn seed FACTS ICCV 2023
REF_MODE = "conflicting"   # Chuẩn POTER: chỉ dùng nhóm [C] trong Val-Ref làm Reference OT
RESUME_ARCHIVE_OR_DIR = None

MANIFEST_CSV = RESULTS_DIR / "nicopp95_facts_split_manifest.csv"
t_dl = time.monotonic()
manifest_df = build_or_load_nicopp_facts_manifest(
    data_root=DATA_ROOT,
    out_csv=MANIFEST_CSV,
    corr_strength=CORR_STRENGTH,
    samples_in_test=SAMPLES_IN_TEST,
    val_per_group=VAL_PER_GROUP,
    split_seed=SPLIT_SEED,
)
MANIFEST_SHA = sha256_file(MANIFEST_CSV)

n_classes = int(manifest_df["y"].nunique())
n_contexts = int(manifest_df["spurious"].nunique())
n_groups = int(manifest_df["group_id"].nunique())
tr_df_meta = manifest_df[manifest_df["split_name"] == "train"]
tr_counts = tr_df_meta["y"].value_counts().sort_index().to_dict()
tr_named_counts = {SUPERCLASS_LIST[k]: int(v) for k, v in tr_counts.items()}
min_n_y = int(min(tr_counts.values()))
max_n_y = int(max(tr_counts.values()))
tr_ct = pd.crosstab(tr_df_meta["y"], tr_df_meta["spurious"]).to_numpy()
bg_bayes = 100.0 * float(tr_ct.max(axis=0).sum()) / float(tr_ct.sum())
TAU_PRED = round(min(0.50, (60.0 * float(n_contexts)) / float(min_n_y)), 4)

print(f"\nNICO++95 (FACTS ICCV 2023) ready in {(time.monotonic() - t_dl):.1f}s")
print(f"Structure              : K={n_classes} superclasses x M={n_contexts} contexts = {n_groups} groups")
print(f"Locked Split SHA-256   : {MANIFEST_SHA}")
print(f"Split counts           : {manifest_df['split_name'].value_counts().to_dict()}")
print(f"Train BG Bayes ceiling : {bg_bayes:.2f}%")
print(f"Train per-class counts : {tr_named_counts} (imbalance ratio {max_n_y/min_n_y:.2f}x)")
print(f"Prospective tau_pred   : min(0.50, 60*{n_contexts}/{min_n_y}) = {TAU_PRED}")
print("\nTrain 6x6 Matrix (Superclass x Context):")
ct_tr_named = pd.crosstab(tr_df_meta["class_name"], tr_df_meta["context_name"]).reindex(index=SUPERCLASS_LIST, columns=CONTEXT_LIST)
print(ct_tr_named.to_string())

if RESUME_ARCHIVE_OR_DIR is not None:
    rsrc = pathlib.Path(RESUME_ARCHIVE_OR_DIR)
    if rsrc.is_file() and rsrc.suffix.lower() == ".zip":
        with zipfile.ZipFile(rsrc, "r") as zf:
            zf.extractall(RESULTS_DIR)
    else:
        shutil.copytree(rsrc, RESULTS_DIR, dirs_exist_ok=True)
"""
        ),
        md("## 3. Cấu hình Lịch Chạy (`NICO++95` — 100% Thuần FP16 + FP64 Fast-DRO)"),
        code(
            job_config_code
            + r"""
# Khớp chuẩn FACTS ICCV 2023 & RoadVehicles/Waterbirds (SGD lr=1e-5, wd=1.0, ResNet-50)
EPOCHS = 100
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
INCLUDE_CKPTS_IN_ZIP = False  # Siêu nhẹ (~5-15 MB) JSON/CSV/predictions

print(f"\nNICO++95 Plan ({len(JOB_LIST)} runs across {GPU_COUNT} GPU(s), epochs={EPOCHS}, lr={LR}, wd={WEIGHT_DECAY}, tau_pred={TAU_PRED}):")
for pfx, method, s, fpow, ptau, gtau, rho in JOB_LIST:
    print(f"  - {pfx}_s{s}: method={method}, alpha={fpow}, per_cls_tau={ptau}, glob_tau={gtau}, rho={rho}")
"""
        ),
        md("## 4. Pre-cache ResNet-50, Trích xuất Feature Cache (`Val-Ref`) & Chẩn đoán Stage-1 (Bất đối xứng lớp thật)"),
        code(
            r"""try:
    _m = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V1)
except AttributeError:
    _m = torchvision.models.resnet50(pretrained=True)
del _m

NEEDS_CACHE = any(j[1] == "poter" for j in JOB_LIST)
FEATURE_CACHE = FEATURE_DIR / f"nicopp95_ref_{REF_MODE}.pt"
if NEEDS_CACHE:
    t_f = time.monotonic()
    extract_nicopp_feature_cache(MANIFEST_CSV, FEATURE_CACHE, ref_mode=REF_MODE, batch_size=128)
    print(f"NICO++95 Feature Cache ready in {(time.monotonic() - t_f):.1f}s -> {FEATURE_CACHE}")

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
    roles_arr = manifest_df[manifest_df["split_name"] == "train"]["role"].to_numpy()
    w_a10 = compute_sample_weights(f_star, y_arr, f_power=0.10, clip_cap=CLIP_CAP)
    w_a30 = compute_sample_weights(f_star, y_arr, f_power=0.30, clip_cap=CLIP_CAP)
    w_p, d_p = compute_auto_ess_weights(f_star, y_arr, target_ess_ratio=TAU_PRED, clip_cap=CLIP_CAP)
    w_g, d_g = compute_global_auto_ess_weights(f_star, y_arr, target_ess_ratio=TAU_PRED, clip_cap=CLIP_CAP)

    print("\n=== NICO++95 STAGE-1 DIAGNOSTICS (6 Imbalanced Superclasses x 6 Contexts) ===")
    diag_summary = {}
    for label, w in [
        ("Vanilla alpha=0.10", w_a10),
        ("Tuned alpha=0.30", w_a30),
        (f"Per-Class Auto-ESS (tau={TAU_PRED})", w_p),
        (f"Global Auto-ESS (tau={TAU_PRED})", w_g),
    ]:
        ess_pct = 100.0 * (w.sum() ** 2) / ((w ** 2).sum() * len(w))
        m_a = float(w[roles_arr == "A"].mean())
        m_c = float(w[roles_arr == "C"].mean())
        per_cls_ess = {}
        for cid, cname in enumerate(SUPERCLASS_LIST):
            wc = w[y_arr == cid]
            ec = 100.0 * (wc.sum() ** 2) / ((wc ** 2).sum() * len(wc))
            per_cls_ess[cname] = round(float(ec), 1)
        min_proxy = min(
            ((w[y_arr == cid].sum() ** 2) / (w[y_arr == cid] ** 2).sum()) / float(n_contexts)
            for cid in range(n_classes)
        )
        print(f"  {label:36s} | GlobESS={ess_pct:5.2f}% | MinProxy(ESS_y/6)={min_proxy:5.1f} | C/A={m_c/max(m_a,1e-12):.2f}x | PerCls%={per_cls_ess}")
        diag_summary[label] = {
            "global_ess_pct": round(float(ess_pct), 2),
            "min_proxy_ess_over_M": round(float(min_proxy), 2),
            "ratio_C_over_A": round(float(m_c / max(m_a, 1e-12)), 3),
            "per_class_ess_pct": per_cls_ess,
        }
    (RESULTS_DIR / "nicopp95_stage1_diagnostics.json").write_text(
        json.dumps({
            "dataset": "NICOpp95_FACTS",
            "corr_strength": CORR_STRENGTH,
            "bg_bayes_ceiling": round(bg_bayes, 4),
            "tau_pred": TAU_PRED,
            "manifest_sha256": MANIFEST_SHA,
            "train_per_class_counts": tr_named_counts,
            "summary": diag_summary,
            "per_class_details": d_p,
            "global_details": d_g,
        }, indent=2),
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

print(f"\nQueued {pending_count}/{len(JOB_LIST)} NICO++95 runs across {GPU_COUNT} GPU(s)...")

SESSION_T0 = time.monotonic()
print_lock = threading.Lock()
worker_errors = []
completed_jobs = []
WORKER_SCRIPT = POTER_ROOT / "scripts" / "fast_nicopp_facts_worker.py"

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
            if any(s.startswith(p) for p in ("Loaded ", "Training ", "[POTER]", "Summary epoch", "DONE ", "SKIP ", "Session budget")):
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
        md("## 6. Tổng hợp Kết quả `NICO++95` (36-Group WGA + [A]/[C] Gap) & Backup `.zip`"),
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
        "[A]": round(d["aligned_mean_percent"], 2),
        "[C]": round(d["conflicting_mean_percent"], 2),
        "Gap A-C": round(d["shortcut_gap_A_minus_C_pp"], 2),
        "Worst": d["test_worst_group"],
        "Min": d.get("runtime_minutes", 0.0),
    }})

pd.DataFrame(rows).to_csv(RESULTS_DIR / "summary_nicopp95_per_seed.csv", index=False)
print("=== NICO++95 (FACTS ICCV 2023) PER-SEED RESULTS ===")
print(pd.DataFrame(rows).to_string(index=False))

agg = {{"dataset": "NICOpp95_FACTS", "manifest_sha256": MANIFEST_SHA, "tau_pred": TAU_PRED, "methods": {{}}}}
print("\\n=== NICO++95 AGGREGATE (Mean +- SD) ===")
for mkey in sorted(by_key):
    runs = by_key[mkey]
    def _ms(k):
        v = [float(r[k]) for r in runs]
        return round(float(np.mean(v)), 4), (round(float(np.std(v, ddof=1)), 4) if len(v) > 1 else 0.0)
    wga_m, wga_s = _ms("test_wga_percent")
    avg_m, avg_s = _ms("test_avg_percent")
    vw_m, _ = _ms("val_wga_percent")
    gap_m, _ = _ms("shortcut_gap_A_minus_C_pp")
    agg["methods"][mkey] = {{
        "n_seeds": len(runs),
        "val_wga_mean": vw_m,
        "test_avg_mean": avg_m, "test_avg_sd": avg_s,
        "test_wga_mean": wga_m, "test_wga_sd": wga_s,
        "gap_A_minus_C_mean": gap_m,
    }}
    print(f"  {{mkey:28s}} (N={{len(runs)}}) | ValWGA={{vw_m:.2f}}% | Avg={{avg_m:.2f}}+-{{avg_s:.2f}}% | WGA={{wga_m:.2f}}+-{{wga_s:.2f}}% | Gap={{gap_m:+.2f}}")

(RESULTS_DIR / "summary_nicopp95_aggregate.json").write_text(json.dumps(agg, indent=2), encoding="utf-8")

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
    out_path.write_text(json.dumps(nb, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    parsed = json.loads(out_path.read_text(encoding="utf-8"))
    code_cells = [c for c in parsed["cells"] if c["cell_type"] == "code"]
    for cell in code_cells:
        ast.parse("".join(cell["source"]))
    print(f"Wrote & AST-verified: {out_path.name} ({out_path.stat().st_size/1024:.1f} KB, {len(code_cells)} code cells)")


def main():
    # Part 1: ERM (3s) + Vanilla POTER (alpha=0.10, 3s) — 6 runs (~2.5h T4 x2)
    nb1 = make_nicopp95_notebook(
        title_md="""# P2 NICO++95 FACTS 6×6 (Part 1/3) — ERM (3s) + Vanilla POTER α=0.10 (3s) (~2.5h T4 ×2)

Benchmark ngoài đa-lớp ảnh chụp thật **NICO++95 (FACTS, ICCV 2023)** (**$K=6$ superclasses × $M=6$ shared contexts = 36 nhóm**, controlled 95% shortcut, mất cân bằng lớp tự nhiên) — **Part 1 (6 runs = 3 runs/GPU, tự tải `track_1.zip` 4.80 GB từ Dropbox chính thức!):**
- `erm` (s1, s2, s3)
- `poter_a0p10` (default $\\alpha=0.10$, s1, s2, s3)
- Tự tách sạch không trùng lặp: Balanced Test (`50`/nhóm = 1,800) + Balanced `Val-Ref` (`10`/nhóm) + Balanced `Val-Select` (`10`/nhóm) + Train 95% (`SPLIT_SEED=41`).

### 2 bước chạy trên Kaggle
1. Bật **Accelerator: GPU T4 x2** và **Internet: ON** *(không cần Add Input)*.
2. Bấm **Save & Run All** $\\rightarrow$ tải `P2-NICOpp95-Part1-ERM-POTER-backup.zip`.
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
        archive_name="P2-NICOpp95-Part1-ERM-POTER-backup.zip",
        results_subdir="results_p2_nicopp95_part1",
    )
    write_and_verify(nb1, repo_root / "notebooks" / "P2_NICOpp95_Part1_ERM_POTER_FP16_2GPU.ipynb")

    # Part 2: Auto-ESS Only (prospective tau_pred, 3s) + Dual-chi2 POTER (prospective tau_pred, rho=0.50, 3s)
    nb2 = make_nicopp95_notebook(
        title_md="""# P2 NICO++95 FACTS 6×6 (Part 2/3) — Auto-ESS (3s) + Dual-$\\chi^2$ POTER (3s) (~2.5h T4 ×2)

Benchmark ngoài đa-lớp ảnh chụp thật **NICO++95 (FACTS, ICCV 2023)** ($6\\times 6 = 36$ nhóm) — **Part 2 (6 runs = 3 runs/GPU, chạy SONG SONG NGAY với Part 1 & Part 3!):**
- Tự động tính prospective $\\tau_{\\text{pred}} = \\min(0.50,\\; 60 M / \\min_y n_y)$ từ tập train (**0% dò tay**).
- `auto_ess_prospective` (`tau=TAU_PRED`, s1, s2, s3)
- `dual_chi2_prospective` (`tau=TAU_PRED, rho=0.50`, bản vá FP64 Fast-DRO, s1, s2, s3)
- Khóa cứng cùng `SPLIT_SEED=41` $\\rightarrow$ SHA-256 của split khớp 100% Part 1 & Part 3.

### 2 bước chạy trên Kaggle
1. Bật **Accelerator: GPU T4 x2** và **Internet: ON**.
2. Bấm **Save & Run All** $\\rightarrow$ tải `P2-NICOpp95-Part2-AutoESS-DualChi2-backup.zip`.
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
        archive_name="P2-NICOpp95-Part2-AutoESS-DualChi2-backup.zip",
        results_subdir="results_p2_nicopp95_part2",
    )
    write_and_verify(nb2, repo_root / "notebooks" / "P2_NICOpp95_Part2_AutoESS_DualChi2_FP16_2GPU.ipynb")

    # Part 3: A4 (Tuned POTER a=0.30 + Fast-DRO, 3s) + A6 (Global Auto-ESS + Fast-DRO, 3s) + GroupDRO Oracle (3s)
    nb3 = make_nicopp95_notebook(
        title_md="""# P2 NICO++95 FACTS 6×6 (Part 3/3) — Factorial (`A4`, `A6`) + GroupDRO Oracle (9 runs, ~3.5–4.5h T4 ×2)

Benchmark ngoài đa-lớp ảnh chụp thật **NICO++95 (FACTS, ICCV 2023)** ($6\\times 6 = 36$ nhóm, mất cân bằng lớp tự nhiên) — **Part 3 (9 runs, chạy SONG SONG NGAY với Part 1 & Part 2!):**
- **`A4_tuned_a0p30_dro`** (Gate 2 Winner: Tuned POTER $\\alpha=0.30$ + Fast-DRO $\\rho=0.50$, s1..3)
- **`A6_global_ess_dro`** (Global Auto-ESS $\\tau=\\tau_{\\text{pred}}$ + Fast-DRO $\\rho=0.50$, s1..3 — **đối chứng mấu chốt với Per-Class Dual-$\\chi^2$ trên dữ liệu mất cân bằng lớp thật!**)
- **`groupdro_oracle`** (GroupDRO 36-group Train Oracle, s1..3)
- Khóa cứng cùng `SPLIT_SEED=41` $\\rightarrow$ SHA-256 của split khớp 100% Part 1 & Part 2.

### 2 bước chạy trên Kaggle
1. Bật **Accelerator: GPU T4 x2** và **Internet: ON**.
2. Bấm **Save & Run All** $\\rightarrow$ tải `P2-NICOpp95-Part3-Factorial-Oracle-backup.zip`.
""",
        job_config_code=r"""# (prefix, method, seed, f_power, auto_ess_tau, global_auto_ess_tau, fast_dro_rho)
JOB_LIST = [
    ("A4_tuned_a0p30_dro", "poter",    1, 0.30, None, None,     0.50),
    ("A6_global_ess_dro",  "poter",    1, None, None, TAU_PRED, 0.50),
    ("groupdro_oracle",    "groupdro", 1, None, None, None,     0.00),
    ("A4_tuned_a0p30_dro", "poter",    2, 0.30, None, None,     0.50),
    ("A6_global_ess_dro",  "poter",    2, None, None, TAU_PRED, 0.50),
    ("groupdro_oracle",    "groupdro", 2, None, None, None,     0.00),
    ("A4_tuned_a0p30_dro", "poter",    3, 0.30, None, None,     0.50),
    ("A6_global_ess_dro",  "poter",    3, None, None, TAU_PRED, 0.50),
    ("groupdro_oracle",    "groupdro", 3, None, None, None,     0.00),
]
""",
        archive_name="P2-NICOpp95-Part3-Factorial-Oracle-backup.zip",
        results_subdir="results_p2_nicopp95_part3",
    )
    write_and_verify(nb3, repo_root / "notebooks" / "P2_NICOpp95_Part3_Factorial_Oracle_FP16_2GPU.ipynb")


if __name__ == "__main__":
    main()
