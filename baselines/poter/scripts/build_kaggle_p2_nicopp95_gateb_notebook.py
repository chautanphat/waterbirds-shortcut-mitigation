"""Build Gate B1 NICO++95 Discriminating Controls Dual-GPU Kaggle Notebook:
  notebooks/P2_NICOpp95_GateB1_Controls_FP16_2GPU.ipynb
  -> 12 pure-FP16 + guarded-FP64-Fast-DRO runs (~6.5h on Kaggle T4 x2 = 1 session):
     1. B1_1_clsbal_ce          : Uniform-over-classes (no OT) + CE (s1..3)
     2. B1_2_clsbal_dro         : Uniform-over-classes (no OT) + Fast-DRO rho=0.50 (s1..3) [Primary OT-necessity test]
     3. B1_3_erm_dro            : Uniform-over-samples (ERM) + Fast-DRO rho=0.50 (s1..3)   [Standalone Fast-DRO]
     4. B1_4_global_matched_dro : Global Auto-ESS (matched realized GlobESS=Per-Class ~36.39%) + Fast-DRO (s1..3)
  Enforces identical NICO++95 FACTS split manifest SHA-256 (3c98c364...dc0b1), SPLIT_SEED=41.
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

buf = io.BytesIO()
with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as arc:
    for f in sorted(set(files)):
        arc.write(f, f.relative_to(root).as_posix())
payload = base64.b64encode(buf.getvalue()).decode("ascii")


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": text.splitlines(True)}


def main():
    cells = [
        md("""# Gate B1 — NICO++95 (6×6) Missing Factorial & Matched-ESS Controls (12 runs, ~6.5h T4 ×2)

Resolves CORE-B P0 controls **R02** (OT necessity vs. uniform class-mass balancing) and **R01** (Global Auto-ESS matched to Per-Class Auto-ESS's exact realized Global ESS `36.39%`) on the locked NICO++95 split (`SHA-256 3c98c364...dc0b1`, `SPLIT_SEED=41`):
1. `B1_1_clsbal_ce` (s1..3): Uniform-over-classes (no OT) + CE
2. `B1_2_clsbal_dro` (s1..3): Uniform-over-classes (no OT) + Fast-DRO ($\rho=0.50$)
3. `B1_3_erm_dro` (s1..3): Uniform-over-samples + Fast-DRO ($\rho=0.50$)
4. `B1_4_global_matched_dro` (s1..3): Global Auto-ESS matched to Per-Class realized Global ESS + Fast-DRO ($\rho=0.50$)

### Instructions
1. Enable **Accelerator: GPU T4 x2** and **Internet: ON**.
2. Click **Save & Run All** -> download `P2-NICOpp95-GateB1-Controls-backup.zip`.
"""),
        code(f'''import base64, io, json, os, pathlib, queue, shutil, subprocess, sys, threading, time, zipfile

IS_KAGGLE = pathlib.Path("/kaggle/working").exists()
POTER_BUNDLE_B64 = "{payload}"

if IS_KAGGLE:
    WORK_ROOT = pathlib.Path("/kaggle/working")
    POTER_ROOT = WORK_ROOT / "poter_repo"
    DATA_ROOT = WORK_ROOT / "nicopp_data"
    FEATURE_DIR = WORK_ROOT / "features_nicopp95"
    RESULTS_DIR = WORK_ROOT / "results_p2_nicopp95_gateb1"
    POTER_ROOT.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(base64.b64decode(POTER_BUNDLE_B64)), "r") as zf:
        zf.extractall(POTER_ROOT)
else:
    cwd = pathlib.Path.cwd()
    POTER_ROOT = next(p for p in (cwd / "baselines/poter", cwd.parent / "baselines/poter", cwd) if (p / "extract_features.py").is_file())
    WORK_ROOT = POTER_ROOT.parents[1] / "outputs" / "results_p2_nicopp95_gateb1"
    DATA_ROOT, FEATURE_DIR, RESULTS_DIR = WORK_ROOT / "nicopp_data", WORK_ROOT / "features_nicopp95", WORK_ROOT / "results_p2_nicopp95_gateb1"

for d in (DATA_ROOT, FEATURE_DIR, RESULTS_DIR):
    d.mkdir(parents=True, exist_ok=True)
os.chdir(POTER_ROOT)
for p in (str(POTER_ROOT), str(POTER_ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np, pandas as pd, torch, torchvision
assert torch.cuda.is_available(), "Enable GPU T4 x2!"
GPU_COUNT = torch.cuda.device_count()
print(f"Ready: PyTorch {{torch.__version__}} | GPUs={{GPU_COUNT}}")
'''),
        code(r'''from fast_nicopp_facts_worker import (
    SUPERCLASS_LIST, build_or_load_nicopp_facts_manifest, extract_nicopp_feature_cache, sha256_file
)
from ot_reweight import compute_auto_ess_weights, compute_global_auto_ess_weights, compute_ot_potentials

EXPECTED_SHA = "3c98c364fc076a58f5aa80d0f5be45cae2dd8f521b9a3e54e1532e5fe01dc0b1"
MANIFEST_CSV = RESULTS_DIR / "nicopp95_facts_split_manifest.csv"
manifest_df = build_or_load_nicopp_facts_manifest(
    data_root=DATA_ROOT, out_csv=MANIFEST_CSV, corr_strength=0.95, samples_in_test=50, val_per_group=20, split_seed=41
)
MANIFEST_SHA = sha256_file(MANIFEST_CSV)
print("Manifest SHA-256:", MANIFEST_SHA)
assert MANIFEST_SHA == EXPECTED_SHA, f"Manifest SHA mismatch: {MANIFEST_SHA} != {EXPECTED_SHA}"

tr_df = manifest_df[manifest_df["split_name"] == "train"]
min_n_y = int(tr_df["y"].value_counts().min())
TAU_PRED = round(min(0.50, (60.0 * 6.0) / float(min_n_y)), 4)

FEATURE_CACHE = FEATURE_DIR / "nicopp95_ref_conflicting.pt"
extract_nicopp_feature_cache(MANIFEST_CSV, FEATURE_CACHE, ref_mode="conflicting", batch_size=128)
cache_obj = torch.load(FEATURE_CACHE, map_location="cpu", weights_only=False)
f_star = compute_ot_potentials(cache_obj["X_train"], cache_obj["y_train"], cache_obj["X_val"], cache_obj["y_val"], reg_scale=0.03, device="cuda:0")
w_pc, d_pc = compute_auto_ess_weights(f_star, cache_obj["y_train"], target_ess_ratio=TAU_PRED, clip_cap=20.0)
MATCHED_GLOB_ESS = round(float(d_pc["global_ess_pct"]) / 100.0, 4)
w_gm, d_gm = compute_global_auto_ess_weights(f_star, cache_obj["y_train"], target_ess_ratio=MATCHED_GLOB_ESS, clip_cap=20.0)
print(f"Per-Class tau_pred={TAU_PRED} -> realized Global ESS = {d_pc['global_ess_pct']:.2f}%")
print(f"Matched Global Auto-ESS target={MATCHED_GLOB_ESS} -> realized Global ESS = {d_gm['global_ess_pct']:.2f}%, shared_T={d_gm['shared_temp_mad']}")
(RESULTS_DIR / "gateb1_matched_ess_diagnostics.json").write_text(
    json.dumps({"tau_pred": TAU_PRED, "matched_glob_ess": MATCHED_GLOB_ESS, "per_class": d_pc, "global_matched": d_gm}, indent=2),
    encoding="utf-8",
)
del cache_obj, f_star
'''),
        code(r'''# (prefix, method, seed, class_balanced, global_auto_ess_tau, fast_dro_rho)
JOB_LIST = [
    ("B1_2_clsbal_dro",         "erm",   1, True,  None,             0.50),
    ("B1_4_global_matched_dro", "poter", 1, False, MATCHED_GLOB_ESS, 0.50),
    ("B1_1_clsbal_ce",          "erm",   1, True,  None,             0.00),
    ("B1_3_erm_dro",            "erm",   1, False, None,             0.50),
    ("B1_2_clsbal_dro",         "erm",   2, True,  None,             0.50),
    ("B1_4_global_matched_dro", "poter", 2, False, MATCHED_GLOB_ESS, 0.50),
    ("B1_1_clsbal_ce",          "erm",   2, True,  None,             0.00),
    ("B1_3_erm_dro",            "erm",   2, False, None,             0.50),
    ("B1_2_clsbal_dro",         "erm",   3, True,  None,             0.50),
    ("B1_4_global_matched_dro", "poter", 3, False, MATCHED_GLOB_ESS, 0.50),
    ("B1_1_clsbal_ce",          "erm",   3, True,  None,             0.00),
    ("B1_3_erm_dro",            "erm",   3, False, None,             0.50),
]

EPOCHS, LR, WEIGHT_DECAY, BATCH_SIZE, MAX_SESSION_HOURS = 100, 1e-5, 1.0, 128, 11.4
job_queue = queue.Queue()
for pfx, method, seed, cls_bal, g_tau, rho in JOB_LIST:
    run_name = f"{pfx}_s{seed}"
    run_dir = RESULTS_DIR / run_name
    if (run_dir / "test_eval.json").is_file():
        print("SKIP:", run_name)
    else:
        job_queue.put(dict(prefix=pfx, method=method, seed=seed, cls_bal=cls_bal, g_tau=g_tau, rho=rho, run_name=run_name, run_dir=run_dir))

SESSION_T0 = time.monotonic()
worker_errors = []
WORKER_SCRIPT = POTER_ROOT / "scripts" / "fast_nicopp_facts_worker.py"

def gpu_worker(gpu_id: int):
    while True:
        try:
            job = job_queue.get_nowait()
        except queue.Empty:
            return
        rem_h = MAX_SESSION_HOURS - (time.monotonic() - SESSION_T0) / 3600.0
        if rem_h <= 0.15:
            job_queue.task_done()
            return
        cmd = [
            sys.executable, "-u", str(WORKER_SCRIPT),
            "--method", job["method"], "--manifest", str(MANIFEST_CSV), "--run-dir", str(job["run_dir"]),
            "--seed", str(job["seed"]), "--epochs", str(EPOCHS), "--batch-size", str(BATCH_SIZE),
            "--lr", str(LR), "--weight-decay", str(WEIGHT_DECAY), "--eval-every", "1",
            "--num-workers", "2", "--max-hours", f"{rem_h:.2f}",
        ]
        if job["cls_bal"]:
            cmd.append("--class-balanced")
        if job["method"] == "poter":
            cmd += ["--cache", str(FEATURE_CACHE), "--clip-cap", "20.0", "--reg-scale", "0.03", "--global-auto-ess-tau", str(job["g_tau"])]
        if job["rho"] > 0.0:
            cmd += ["--fast-dro-rho", str(job["rho"])]
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
        print(f"[GPU {gpu_id}] START {job['run_name']}", flush=True)
        res = subprocess.run(cmd, env=env)
        if res.returncode != 0:
            worker_errors.append((job["run_name"], res.returncode))
        job_queue.task_done()

threads = [threading.Thread(target=gpu_worker, args=(g,), daemon=True) for g in range(GPU_COUNT)]
for t in threads:
    t.start()
for t in threads:
    t.join()
assert not worker_errors, f"Failed runs: {worker_errors}"
'''),
        code(r'''# Aggregate & zip lightweight results (excluding .pt checkpoints)
rows = []
for d in sorted(RESULTS_DIR.iterdir()):
    f = d / "test_eval.json"
    if f.is_file():
        r = json.loads(f.read_text(encoding="utf-8"))
        rows.append(dict(run_name=r["run_name"], prefix=r["run_name"].rsplit("_s", 1)[0], seed=r["seed"],
                         val_wga=r["val_wga_percent"], test_avg=r["test_avg_percent"], test_wga=r["test_wga_percent"],
                         worst_group=r["test_worst_group"], runtime_min=r["runtime_minutes"]))
df_res = pd.DataFrame(rows)
df_res.to_csv(RESULTS_DIR / "summary_gateb1_per_seed.csv", index=False)
print(df_res.groupby("prefix")[["val_wga", "test_avg", "test_wga"]].agg(["count", "mean", "std"]).round(2).to_string())

zip_out = WORK_ROOT / "P2-NICOpp95-GateB1-Controls-backup.zip"
with zipfile.ZipFile(zip_out, "w", zipfile.ZIP_DEFLATED) as zf:
    for p in sorted(RESULTS_DIR.rglob("*")):
        if p.is_file() and p.suffix not in (".pt", ".pth"):
            zf.write(p, p.relative_to(RESULTS_DIR))
print(f"Saved archive -> {zip_out} ({zip_out.stat().st_size/1024:.1f} KB)")
'''),
    ]
    nb = {"nbformat": 4, "nbformat_minor": 5, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python", "version": "3.10.12"}}, "cells": cells}
    out_path = repo_root / "notebooks" / "P2_NICOpp95_GateB1_Controls_FP16_2GPU.ipynb"
    out_path.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    for c in cells:
        if c["cell_type"] == "code":
            ast.parse("".join(c["source"]))
    print(f"Wrote & AST-verified: {out_path} ({out_path.stat().st_size/1024:.1f} KB)")


if __name__ == "__main__":
    main()
