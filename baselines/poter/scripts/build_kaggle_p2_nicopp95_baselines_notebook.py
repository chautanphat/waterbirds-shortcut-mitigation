"""Build NICO++95 External Baselines (JTT + DFR^Val + AFR) Dual-GPU Kaggle Notebook:
  notebooks/P2_NICOpp95_Baselines_JTT_DFR_AFR_FP16_2GPU.ipynb
  -> Runs on locked NICO++95 split (SHA-256 3c98c364...dc0b1, SPLIT_SEED=41):
     1. Phase A: ERM (3 seeds, saving ep20 ID ckpt + best_validation.pt + last_training.pt) (~1.6h T4x2)
     2. Phase B: Zero-leakage DFR^Val (L1, last & best) + AFR (Val-WGA & GLF, last & best)
                 fitting ONLY on Val-Ref (360) and selecting hyperparams ONLY on Val-Select (360) (~3 min)
     3. Phase C: JTT Stage-2 (lambda=20 and lambda=50, 3 seeds each = 6 runs; pick best lambda by Val-Select WGA) (~3.2h T4x2)
  Total: ~5.0 hours on Kaggle T4 x2 (1 single session!).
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
    root / "scripts/fast_nicopp_baselines_worker.py",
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
        md("""# NICO++95 External Baselines — `JTT` (ICML 2021) + `DFR^Val` (ICLR 2023) + `AFR` (ICML 2023) (~5.0h T4 ×2)

Hoàn thiện **R3 (mục 5)** trên đúng split NICO++95 đã khóa (`SHA-256 3c98c364...dc0b1`, `SPLIT_SEED=41`, 0% test leakage):
- **Phase A (3 runs, ~1.6h T4×2):** `ERM` (seeds 1–3, lưu `erm_ep20.pt`, `best_validation.pt`, `last_training.pt`).
- **Phase B (~3 phút):** `DFR^Val` ($L_1$) & `AFR` (cả `Val-WGA` và `GLF` 0 nhãn nhóm) trên cả `ERM-last` và `ERM-best` — **chỉ fit trên `Val-Ref` (360 ảnh)** và **chỉ chọn siêu tham số trên `Val-Select` (360 ảnh tách rời)**.
- **Phase C (6 runs, ~3.2h T4×2):** `JTT` Stage-2 từ tập lỗi `erm_ep20.pt` với $\\lambda_{\\text{up}} \\in \\{20, 50\\}$ (3 seeds mỗi mức; tự động chọn $\\lambda$ tốt hơn theo `Val-Select` WGA).

### 2 bước chạy trên Kaggle
1. Bật **Accelerator: GPU T4 x2** và **Internet: ON** *(không cần Add Input)*.
2. Bấm **Save & Run All** $\\rightarrow$ tải `P2-NICOpp95-Baselines-JTT-DFR-AFR-backup.zip`.
"""),
        code(f'''import base64, io, json, os, pathlib, queue, subprocess, sys, threading, time, zipfile

IS_KAGGLE = pathlib.Path("/kaggle/working").exists()
POTER_BUNDLE_B64 = "{payload}"

if IS_KAGGLE:
    WORK_ROOT = pathlib.Path("/kaggle/working")
    POTER_ROOT = WORK_ROOT / "poter_repo"
    DATA_ROOT = WORK_ROOT / "nicopp_data"
    RESULTS_DIR = WORK_ROOT / "results_p2_nicopp95_baselines"
    POTER_ROOT.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(base64.b64decode(POTER_BUNDLE_B64)), "r") as zf:
        zf.extractall(POTER_ROOT)
else:
    cwd = pathlib.Path.cwd()
    POTER_ROOT = next(p for p in (cwd / "baselines/poter", cwd.parent / "baselines/poter", cwd) if (p / "extract_features.py").is_file())
    WORK_ROOT = POTER_ROOT.parents[1] / "outputs" / "results_p2_nicopp95_baselines"
    DATA_ROOT, RESULTS_DIR = WORK_ROOT / "nicopp_data", WORK_ROOT / "results_p2_nicopp95_baselines"

for d in (DATA_ROOT, RESULTS_DIR):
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
        code(r'''from fast_nicopp_facts_worker import build_or_load_nicopp_facts_manifest, sha256_file

EXPECTED_SHA = "3c98c364fc076a58f5aa80d0f5be45cae2dd8f521b9a3e54e1532e5fe01dc0b1"
MANIFEST_CSV = RESULTS_DIR / "nicopp95_facts_split_manifest.csv"
manifest_df = build_or_load_nicopp_facts_manifest(
    data_root=DATA_ROOT, out_csv=MANIFEST_CSV, corr_strength=0.95, samples_in_test=50, val_per_group=20, split_seed=41
)
MANIFEST_SHA = sha256_file(MANIFEST_CSV)
print("Manifest SHA-256:", MANIFEST_SHA)
assert MANIFEST_SHA == EXPECTED_SHA, f"SHA mismatch: {MANIFEST_SHA} != {EXPECTED_SHA}"

# Pre-cache ImageNet ResNet-50 weights once before spawning parallel workers
_m = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V1)
del _m
'''),
        code(r'''# Phase A: Train ERM (3 seeds) saving ep20 + best_validation.pt + last_training.pt (~1.6h on T4x2)
WORKER = POTER_ROOT / "scripts" / "fast_nicopp_baselines_worker.py"
SESSION_T0 = time.monotonic()
MAX_H = 11.4

def run_parallel_cmds(cmd_list):
    q = queue.Queue()
    for name, cmd in cmd_list:
        q.put((name, cmd))
    errs = []
    def worker(gpu_id):
        while True:
            try:
                name, cmd = q.get_nowait()
            except queue.Empty:
                return
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
            print(f"[GPU {gpu_id}] START {name}", flush=True)
            res = subprocess.run(cmd, env=env)
            if res.returncode != 0:
                errs.append((name, res.returncode))
            q.task_done()
    ts = [threading.Thread(target=worker, args=(g,), daemon=True) for g in range(GPU_COUNT)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert not errs, f"Failed jobs: {errs}"

erm_cmds = []
for s in (1, 2, 3):
    rdir = RESULTS_DIR / f"erm_base_s{s}"
    if not (rdir / "test_eval.json").is_file() or not (rdir / "erm_ep20.pt").is_file():
        erm_cmds.append((f"erm_base_s{s}", [
            sys.executable, "-u", str(WORKER), "--mode", "erm_save",
            "--manifest", str(MANIFEST_CSV), "--run-dir", str(rdir),
            "--seed", str(s), "--epochs", "100", "--jtt-id-epoch", "20",
            "--batch-size", "128", "--lr", "1e-5", "--weight-decay", "1.0", "--num-workers", "2",
        ]))
run_parallel_cmds(erm_cmds)

# Phase B: DFR^Val & AFR on all 3 ERM seeds (~3 min total, GPU 0)
for s in (1, 2, 3):
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "0"
    subprocess.run([
        sys.executable, "-u", str(WORKER), "--mode", "dfr_afr",
        "--manifest", str(MANIFEST_CSV),
        "--erm-dir", str(RESULTS_DIR / f"erm_base_s{s}"),
        "--out-root", str(RESULTS_DIR), "--seed", str(s),
    ], env=env, check=True)
'''),
        code(r'''# Phase C: JTT Stage-2 (lambda=20 and lambda=50, 3 seeds each = 6 runs, ~3.2h on T4x2)
jtt_cmds = []
for s in (1, 2, 3):
    id_ckpt = RESULTS_DIR / f"erm_base_s{s}" / "erm_ep20.pt"
    for lam in (20, 50):
        name = f"jtt_lam{lam}_s{s}"
        rdir = RESULTS_DIR / name
        if not (rdir / "test_eval.json").is_file():
            rem_h = max(0.5, MAX_H - (time.monotonic() - SESSION_T0) / 3600.0)
            jtt_cmds.append((name, [
                sys.executable, "-u", str(WORKER), "--mode", "jtt",
                "--manifest", str(MANIFEST_CSV), "--run-dir", str(rdir),
                "--id-ckpt", str(id_ckpt), "--jtt-lambda", str(lam),
                "--seed", str(s), "--epochs", "100", "--batch-size", "128",
                "--lr", "1e-5", "--weight-decay", "1.0", "--num-workers", "2",
                "--max-hours", f"{rem_h:.2f}",
            ]))
run_parallel_cmds(jtt_cmds)
'''),
        code(r'''# Summarize all baselines & pack lightweight zip (no .pt files)
rows = []
for d in sorted(RESULTS_DIR.iterdir()):
    f = d / "test_eval.json"
    if f.is_file():
        r = json.loads(f.read_text(encoding="utf-8"))
        rows.append(dict(
            run_name=r["run_name"], prefix=r["run_name"].rsplit("_s", 1)[0], seed=r["seed"],
            val_wga=r["val_wga_percent"], test_avg=r["test_avg_percent"], test_wga=r["test_wga_percent"],
            min_cls_rec=r.get("min_class_recall_percent"), worst_group=r["test_worst_group"],
        ))
df_res = pd.DataFrame(rows)
df_res.to_csv(RESULTS_DIR / "summary_nicopp95_baselines_per_seed.csv", index=False)
print(df_res.groupby("prefix")[["val_wga", "test_avg", "test_wga"]].agg(["count", "mean", "std"]).round(2).to_string())

zip_out = WORK_ROOT / "P2-NICOpp95-Baselines-JTT-DFR-AFR-backup.zip"
with zipfile.ZipFile(zip_out, "w", zipfile.ZIP_DEFLATED) as zf:
    for p in sorted(RESULTS_DIR.rglob("*")):
        if p.is_file() and p.suffix not in (".pt", ".pth"):
            zf.write(p, p.relative_to(RESULTS_DIR))
print(f"Saved archive -> {zip_out} ({zip_out.stat().st_size/1024:.1f} KB)")
'''),
    ]
    nb = {"nbformat": 4, "nbformat_minor": 5, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python", "version": "3.10.12"}}, "cells": cells}
    out_path = repo_root / "notebooks" / "P2_NICOpp95_Baselines_JTT_DFR_AFR_FP16_2GPU.ipynb"
    out_path.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    for c in cells:
        if c["cell_type"] == "code":
            ast.parse("".join(c["source"]))
    print(f"Wrote & AST-verified: {out_path.name} ({out_path.stat().st_size/1024:.1f} KB)")


if __name__ == "__main__":
    main()
