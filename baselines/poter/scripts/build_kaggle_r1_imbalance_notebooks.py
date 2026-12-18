"""Build R1 Controlled Class-Imbalance Sweep Kaggle T4x2 Notebooks (1x, 2x, 4x, 8x) on RoadVehicles:
  - notebooks/R1_Imbalance_1x_FP16_2GPU.ipynb (15 runs, ~6.0h T4x2)
  - notebooks/R1_Imbalance_2x_FP16_2GPU.ipynb (18 runs, ~7.2h T4x2)
  - notebooks/R1_Imbalance_4x_FP16_2GPU.ipynb (18 runs, ~7.2h T4x2)
  - notebooks/R1_Imbalance_8x_FP16_2GPU.ipynb (18 runs, ~7.2h T4x2)

Strict R1 controlled design (zero image duplication, zero train/val/test leakage):
  - Fixed total training size N = 2,000 across ALL four imbalance ratios (identical 300-ep step budget!)
  - Fixed within-class Hard shortcut proportions (80% within-class alignment; min cell >= 2)
  - Car (hardest class) shrinks 500 -> 333 -> 220 -> 125 while Bicycle grows 500 -> 667 -> 880 -> 1,000
  - Identical balanced Val (1,920), Ref (840 [C]), Test (2,880)
  - Compares ERM, Class-Balanced Fast-DRO (no OT), Tuned POTER a=0.30 + Fast-DRO,
    Global Auto-ESS (nominal tau=0.43) + Fast-DRO, Global Auto-ESS (matched realized Global ESS) + Fast-DRO,
    and Per-Class Auto-ESS (tau=0.43) + Fast-DRO (Dual-chi2), all with guarded FP64 Fast-DRO (rho=0.50).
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

# Pack freshly patched POTER core + fast_matrix_c_hard_worker.py
files = [
    *root.glob("*.py"),
    *root.joinpath("data").glob("*.py"),
    root / "scripts/fast_matrix_c_hard_worker.py",
]
buf = io.BytesIO()
with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as arc:
    for f in sorted(set(files)):
        arc.write(f, f.relative_to(root).as_posix())
payload = base64.b64encode(buf.getvalue()).decode("ascii")

# Pre-compute exact deterministic SHA-256 hashes from canonical Moderate metadata.csv
SUBSAMPLE_SEED = 2026
REGIMES = {
    "1x": {
        "totals": [500, 500, 500, 500],
        "counts": [
            [120, 250, 95, 10, 5, 10, 5, 5],
            [30, 5, 260, 175, 5, 10, 10, 5],
            [175, 5, 10, 25, 265, 10, 5, 5],
            [5, 5, 10, 5, 5, 5, 233, 232],
        ],
        "bg_ceil": 80.00,
        "include_global_match_separate": False,  # At 1x, nominal == matched (43.00%)
    },
    "2x": {
        "totals": [333, 444, 556, 667],
        "counts": [
            [80, 167, 63, 7, 3, 7, 3, 3],
            [27, 5, 231, 155, 4, 9, 9, 4],
            [195, 6, 11, 28, 295, 11, 5, 5],
            [7, 7, 13, 7, 7, 6, 310, 310],
        ],
        "bg_ceil": 83.70,
        "include_global_match_separate": True,
    },
    "4x": {
        "totals": [220, 360, 540, 880],
        "counts": [
            [53, 110, 42, 5, 2, 4, 2, 2],
            [21, 4, 187, 126, 4, 7, 7, 4],
            [189, 6, 11, 27, 286, 11, 5, 5],
            [9, 9, 17, 9, 9, 9, 409, 409],
        ],
        "bg_ceil": 86.35,
        "include_global_match_separate": True,
    },
    "8x": {
        "totals": [125, 375, 500, 1000],
        "counts": [
            [30, 62, 23, 2, 2, 2, 2, 2],
            [23, 4, 195, 131, 4, 7, 7, 4],
            [175, 5, 10, 25, 265, 10, 5, 5],
            [10, 10, 20, 10, 10, 10, 465, 465],
        ],
        "bg_ceil": 88.40,
        "include_global_match_separate": True,
    },
}

meta_orig = pd.read_csv(repo_root / "data/roadvehicles/data/final_dataset/metadata.csv")
for tag, cfg in REGIMES.items():
    rng = np.random.default_rng(SUBSAMPLE_SEED)
    tr = meta_orig[meta_orig["split"] == 0]
    parts = []
    for y in range(4):
        for b in range(8):
            sub = tr[(tr["y"] == y) & (tr["place"] == b)].sort_values("img_id")
            need = cfg["counts"][y][b]
            assert len(sub) >= need, f"{tag} ({y},{b}): {len(sub)} < {need}"
            idx = rng.choice(len(sub), size=need, replace=False)
            parts.append(sub.iloc[np.sort(idx)])
    parts.append(meta_orig[meta_orig["split"] != 0])
    df_sub = pd.concat(parts, ignore_index=True).sort_values("img_id").reset_index(drop=True)
    b_io = io.BytesIO()
    df_sub.to_csv(b_io, index=False, lineterminator="\n")
    cfg["expected_sha"] = hashlib.sha256(b_io.getvalue()).hexdigest()
    print(f"Verified {tag} (N=2000, totals={cfg['totals']}, BG_ceil={cfg['bg_ceil']:.2f}%): SHA-256 = {cfg['expected_sha']}")


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": text.splitlines(True)}


def build_ratio_notebook(tag: str, cfg: dict):
    totals = cfg["totals"]
    counts = cfg["counts"]
    expected_sha = cfg["expected_sha"]
    bg_ceil = cfg["bg_ceil"]
    has_sep_match = cfg["include_global_match_separate"]
    n_methods = 6 if has_sep_match else 5
    n_runs = n_methods * 3
    est_h = round(n_runs * 24.0 / 60.0, 1)

    job_lines = [
        "# (prefix, method, seed, class_balanced, f_power, auto_ess_tau, global_auto_ess_tau, fast_dro_rho)",
        "# Interleaved across seeds 1 -> 2 -> 3 (priority: Per-Class vs Matched Global vs Class-Balanced DRO first)",
        "JOB_LIST = [",
    ]
    for s in (1, 2, 3):
        job_lines.append(f'    ("M6_perclass_dual",    "poter", {s}, False, None, 0.43, None,             0.50),')
        if has_sep_match:
            job_lines.append(f'    ("M5_global_match_dro", "poter", {s}, False, None, None, MATCHED_GLOB_ESS, 0.50),')
        job_lines.append(f'    ("M2_clsbal_dro",       "erm",   {s}, True,  None, None, None,             0.50),')
        job_lines.append(f'    ("M3_tuned_a030_dro",   "poter", {s}, False, 0.30, None, None,             0.50),')
        job_lines.append(f'    ("M4_global_nom_dro",   "poter", {s}, False, None, None, 0.43,             0.50),')
        job_lines.append(f'    ("M1_erm",              "erm",   {s}, False, None, None, None,             0.00),')
    job_lines.append("]")
    job_code = "\n".join(job_lines)

    m5_line = (
        "- `M5_global_match_dro`: Global Auto-ESS (**khớp đúng Global ESS thực đạt của Per-Class**) + Fast-DRO ($\\rho=0.50$)"
        if has_sep_match
        else "- *(Ở mức `1x`, Global danh nghĩa và Global khớp ESS trùng nhau `43.00%`)*"
    )
    cells = [
        md(f"""# R1 Controlled Class-Imbalance Sweep — RoadVehicles `{tag}` (`N = 2,000` Fixed, {n_runs} runs, ~{est_h}h T4 ×2)

Thí nghiệm kiểm soát lệch lớp **R1** cho CORE B: giữ cố định **tổng `N = 2,000` ảnh Train** (cùng bước train, 0 trùng lặp ảnh, cùng Val `1,920` / Ref `840` / Test `2,880`), tỷ lệ lớp `car / moto / truck / bike = {totals}` (**`{tag}`**, BG Bayes ceiling `{bg_ceil:.2f}%`, SHA-256 `{expected_sha[:16]}...`):
- `M1_erm`: Plain ERM (natural sampling, CE)
- `M2_clsbal_dro`: Class-Balanced Fast-DRO (không OT, $\\rho=0.50$)
- `M3_tuned_a030_dro`: Tuned POTER ($\\alpha=0.30$) + Fast-DRO ($\\rho=0.50$)
- `M4_global_nom_dro`: Global Auto-ESS (danh nghĩa $\\tau=0.43$) + Fast-DRO ($\\rho=0.50$)
{m5_line}
- `M6_perclass_dual`: **Per-Class Auto-ESS ($\\tau=0.43$) + Fast-DRO ($\\rho=0.50$)** (`Dual-χ²`)

### 3 bước chạy trên Kaggle
1. Bật **Accelerator: GPU T4 x2**, **Internet: ON**.
2. **+ Add Input** $\\rightarrow$ gắn dataset `RoadVehicles_4x8_POTER_final`.
3. Bấm **Save & Run All** $\\rightarrow$ tải `R1-Imbalance-{tag}-backup.zip`.
"""),
        code(f'''import base64, hashlib, io, json, math, os, pathlib, queue, shutil, subprocess, sys, threading, time, zipfile

IS_KAGGLE = pathlib.Path("/kaggle/working").exists()
POTER_BUNDLE_B64 = "{payload}"
IMBALANCE_TAG = "{tag}"
COUNTS_4X8 = {counts}
EXPECTED_SHA = "{expected_sha}"
SUBSAMPLE_SEED = {SUBSAMPLE_SEED}

if IS_KAGGLE:
    WORK_ROOT = pathlib.Path("/kaggle/working")
    POTER_ROOT = WORK_ROOT / "poter_repo"
    ORIG_DATA_DIR = WORK_ROOT / "data_orig"
    DATA_DIR = WORK_ROOT / f"data_imb_{{IMBALANCE_TAG}}"
    FEATURE_DIR = WORK_ROOT / f"features_imb_{{IMBALANCE_TAG}}"
    RESULTS_DIR = WORK_ROOT / f"results_r1_imbalance_{{IMBALANCE_TAG}}"
    POTER_ROOT.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(base64.b64decode(POTER_BUNDLE_B64)), "r") as zf:
        zf.extractall(POTER_ROOT)
else:
    cwd = pathlib.Path.cwd()
    POTER_ROOT = next(p for p in (cwd / "baselines/poter", cwd.parent / "baselines/poter", cwd) if (p / "extract_features.py").is_file())
    WORK_ROOT = POTER_ROOT.parents[1] / "outputs" / f"r1_imbalance_{{IMBALANCE_TAG}}"
    ORIG_DATA_DIR = WORK_ROOT / "data_orig"
    DATA_DIR = WORK_ROOT / f"data_imb_{{IMBALANCE_TAG}}"
    FEATURE_DIR = WORK_ROOT / f"features_imb_{{IMBALANCE_TAG}}"
    RESULTS_DIR = WORK_ROOT / f"results_r1_imbalance_{{IMBALANCE_TAG}}"

for d in (ORIG_DATA_DIR, DATA_DIR, FEATURE_DIR, RESULTS_DIR):
    d.mkdir(parents=True, exist_ok=True)
os.chdir(POTER_ROOT)
for p in (str(POTER_ROOT), str(POTER_ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np, pandas as pd, torch, torchvision
assert torch.cuda.is_available(), "Enable GPU T4 x2!"
GPU_COUNT = torch.cuda.device_count()
print(f"Ready R1 {{IMBALANCE_TAG}}: PyTorch {{torch.__version__}} | GPUs={{GPU_COUNT}}")
'''),
        code(r'''# Locate RoadVehicles_4x8_POTER_final and build locked deterministic imbalance split (N=2,000)
def locate_rv():
    ki = pathlib.Path("/kaggle/input")
    if ki.is_dir():
        meta_hits, zip_hits = [], []
        for dp, _, fns in os.walk(ki, followlinks=True):
            p = pathlib.Path(dp)
            if "metadata.csv" in fns and (p / "images").is_dir():
                meta_hits.append(p)
            for fn in fns:
                if fn.lower().endswith(".zip"):
                    zip_hits.append(p / fn)
        for p in sorted(meta_hits):
            if (p / "reference_config.json").is_file() or "road" in str(p).lower():
                return p
        if meta_hits:
            return sorted(meta_hits)[0]
        for z in sorted(zip_hits):
            if "road" in z.name.lower() or "vehicle" in z.name.lower():
                return z
        if zip_hits:
            return sorted(zip_hits)[0]
    for cand in [
        POTER_ROOT.parents[1] / "data/roadvehicles/data/final_dataset",
        POTER_ROOT.parents[1] / "data/RoadVehicles_4x8_POTER_final.zip",
    ]:
        if (cand.is_dir() and (cand / "metadata.csv").is_file()) or cand.is_file():
            return cand
    raise FileNotFoundError("Attach RoadVehicles_4x8_POTER_final via '+ Add Input'!")

src = locate_rv()
print("Found RoadVehicles source:", src)
orig_rv = ORIG_DATA_DIR / "roadvehicles"
if src.is_file() and src.suffix.lower() == ".zip":
    if not (orig_rv / "data/final_dataset/metadata.csv").is_file() and not (orig_rv / "metadata.csv").is_file():
        orig_rv.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(src, "r") as zf:
            members = [m for m in zf.namelist() if m.startswith("data/final_dataset/") or m == "metadata.csv"]
            zf.extractall(orig_rv, members=(members or zf.namelist()))
elif src.is_dir():
    if src.resolve() != orig_rv.resolve() and not (orig_rv / "metadata.csv").is_file() and not (orig_rv / "data/final_dataset/metadata.csv").is_file():
        try:
            os.symlink(src.resolve(), orig_rv, target_is_directory=True)
        except OSError:
            shutil.copytree(src, orig_rv, dirs_exist_ok=True)

from data.roadvehicles_dataset import resolve_roadvehicles_dir
ORIG_RV_DIR = pathlib.Path(resolve_roadvehicles_dir(orig_rv))
ACTIVE_RV_DIR = DATA_DIR / "roadvehicles"
ACTIVE_RV_DIR.mkdir(parents=True, exist_ok=True)
if not (ACTIVE_RV_DIR / "images").exists():
    try:
        os.symlink((ORIG_RV_DIR / "images").resolve(), ACTIVE_RV_DIR / "images", target_is_directory=True)
    except OSError:
        shutil.copytree(ORIG_RV_DIR / "images", ACTIVE_RV_DIR / "images", dirs_exist_ok=True)

df_orig = pd.read_csv(ORIG_RV_DIR / "metadata.csv")
rng = np.random.default_rng(SUBSAMPLE_SEED)
tr = df_orig[df_orig["split"] == 0]
parts = []
for y in range(4):
    for b in range(8):
        sub = tr[(tr["y"] == y) & (tr["place"] == b)].sort_values("img_id")
        need = COUNTS_4X8[y][b]
        idx = rng.choice(len(sub), size=need, replace=False)
        parts.append(sub.iloc[np.sort(idx)])
parts.append(df_orig[df_orig["split"] != 0])
df_imb = pd.concat(parts, ignore_index=True).sort_values("img_id").reset_index(drop=True)
meta_path = ACTIVE_RV_DIR / "metadata.csv"
df_imb.to_csv(meta_path, index=False, lineterminator="\n")
active_sha = hashlib.sha256(meta_path.read_bytes()).hexdigest()
print(f"R1 {IMBALANCE_TAG} SHA-256: {active_sha}")
assert active_sha == EXPECTED_SHA, f"SHA mismatch: {active_sha} != {EXPECTED_SHA}"

if (ORIG_RV_DIR / "reference_config.json").is_file():
    shutil.copy2(ORIG_RV_DIR / "reference_config.json", ACTIVE_RV_DIR / "reference_config.json")
REF_CFG_PATH = ACTIVE_RV_DIR / "reference_config.json"
REF_PER_GROUP_CLI = (
    json.loads(REF_CFG_PATH.read_text(encoding="utf-8"))["poter_ref_per_group_cli_arg"]
    if REF_CFG_PATH.is_file()
    else "0:0,1:0,2:0,3:0,4:60,5:0,6:60,7:60,8:0,9:60,10:0,11:0,12:60,13:0,14:0,15:60,16:0,17:60,18:0,19:0,20:0,21:0,22:60,23:60,24:60,25:60,26:0,27:60,28:60,29:60,30:0,31:0"
)
'''),
        code(r'''# Extract frozen ResNet-50 features + compute exact matched Global ESS & offline group diagnostics (R1/R4)
FEATURE_CACHE = FEATURE_DIR / f"rv_imb_{IMBALANCE_TAG}.pt"
if not FEATURE_CACHE.exists():
    subprocess.run([
        sys.executable, "-u", "extract_features.py",
        "--dataset", "RoadVehicles", "--data_dir", str(DATA_DIR),
        "--ref_per_group", REF_PER_GROUP_CLI, "--ref_seed", "42",
        "--output", str(FEATURE_CACHE), "--batch_size", "64", "--gpu", "0",
    ], check=True)

from ot_reweight import compute_ot_potentials, compute_sample_weights, compute_auto_ess_weights, compute_global_auto_ess_weights
cache_obj = torch.load(FEATURE_CACHE, map_location="cpu", weights_only=False)
f_star = compute_ot_potentials(cache_obj["X_train"], cache_obj["y_train"], cache_obj["X_val"], cache_obj["y_val"], reg_scale=0.03, device="cuda:0")
y_arr = np.asarray(cache_obj["y_train"])
tr_meta = df_imb[df_imb["split"] == 0].reset_index(drop=True)
g_arr = tr_meta["y"].to_numpy() * 8 + tr_meta["place"].to_numpy()

w_pc, d_pc = compute_auto_ess_weights(f_star, y_arr, target_ess_ratio=0.43, clip_cap=20.0)
MATCHED_GLOB_ESS = round(float(d_pc["global_ess_pct"]) / 100.0, 4)
w_gm, d_gm = compute_global_auto_ess_weights(f_star, y_arr, target_ess_ratio=MATCHED_GLOB_ESS, clip_cap=20.0)
w_gn, d_gn = compute_global_auto_ess_weights(f_star, y_arr, target_ess_ratio=0.43, clip_cap=20.0)
w_a30 = compute_sample_weights(f_star, y_arr, f_power=0.30, clip_cap=20.0)

print(f"\n=== R1 {IMBALANCE_TAG} STAGE-1 DIAGNOSTICS (N={len(y_arr)}) ===")
print(f"  Per-Class (tau=0.43)      : GlobESS={d_pc['global_ess_pct']:5.2f}% | per_cls={[d_pc['per_class'][c]['ess_pct'] for c in range(4)]}")
print(f"  Global Matched ({MATCHED_GLOB_ESS:.4f}) : GlobESS={d_gm['global_ess_pct']:5.2f}% | per_cls={[d_gm['per_class'][c]['ess_pct'] for c in range(4)]} | T={d_gm['shared_temp_mad']}")
print(f"  Global Nominal (0.4300)   : GlobESS={d_gn['global_ess_pct']:5.2f}% | per_cls={[d_gn['per_class'][c]['ess_pct'] for c in range(4)]} | T={d_gn['shared_temp_mad']}")
a30_pc = [round(100.0 * (w_a30[y_arr==c].sum()**2) / ((w_a30[y_arr==c]**2).sum() * (y_arr==c).sum()), 2) for c in range(4)]
print(f"  Tuned alpha=0.30          : GlobESS={100.0*(w_a30.sum()**2)/((w_a30**2).sum()*len(w_a30)):5.2f}% | per_cls={a30_pc}")

# Save full per-group offline coverage CSV (R1 + R4)
cov_rows = []
N = len(y_arr)
for mname, w in [("PerClass_t0.43", w_pc), ("GlobalMatched", w_gm), ("GlobalNom_t0.43", w_gn), ("Tuned_a0.30", w_a30)]:
    s_glob = w / w.sum()
    for y in range(4):
        my = (y_arr == y)
        wy = w[my]
        ess_y = float((wy.sum()**2) / (wy**2).sum())
        for b in range(8):
            gid = y * 8 + b
            mg = (g_arr == gid)
            ag = w[mg] / wy.sum()
            qg = float(ag.sum())
            ess_g = float((qg**2) / (ag**2).sum()) if qg > 0 else 0.0
            sg = s_glob[mg]
            exp_dist = float(np.sum(1.0 - (1.0 - sg)**N))
            cov_rows.append(dict(imbalance=IMBALANCE_TAG, method=mname, y=y, b=b, group_id=gid, n_y=int(my.sum()), n_g=int(mg.sum()),
                                 q_g=round(qg, 6), ess_g=round(ess_g, 3), ess_y=round(ess_y, 2), tau_y=round(ess_y/my.sum(), 4),
                                 exp_distinct_epoch=round(exp_dist, 3)))
pd.DataFrame(cov_rows).to_csv(RESULTS_DIR / f"group_coverage_stage1_{IMBALANCE_TAG}.csv", index=False)
(RESULTS_DIR / f"stage1_imbalance_{IMBALANCE_TAG}_diagnostics.json").write_text(
    json.dumps({"imbalance": IMBALANCE_TAG, "sha256": active_sha, "counts_4x8": COUNTS_4X8, "matched_glob_ess": MATCHED_GLOB_ESS,
                "per_class": d_pc, "global_matched": d_gm, "global_nominal": d_gn}, indent=2),
    encoding="utf-8",
)
del cache_obj, f_star
'''),
        code(job_code + r'''

EPOCHS, LR, WEIGHT_DECAY, BATCH_SIZE, MAX_SESSION_HOURS = 300, 1e-5, 1.0, 128, 11.4
job_queue = queue.Queue()
for pfx, method, seed, cls_bal, fpow, ptau, gtau, rho in JOB_LIST:
    run_name = f"{pfx}_s{seed}"
    run_dir = RESULTS_DIR / run_name
    if (run_dir / "test_eval.json").is_file():
        print("SKIP:", run_name)
    else:
        job_queue.put(dict(prefix=pfx, method=method, seed=seed, cls_bal=cls_bal, fpow=fpow, ptau=ptau, gtau=gtau, rho=rho, run_name=run_name, run_dir=run_dir))

SESSION_T0 = time.monotonic()
worker_errors = []
WORKER_SCRIPT = POTER_ROOT / "scripts" / "fast_matrix_c_hard_worker.py"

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
            "--method", job["method"], "--rv-dir", str(ACTIVE_RV_DIR), "--run-dir", str(job["run_dir"]),
            "--seed", str(job["seed"]), "--epochs", str(EPOCHS), "--batch-size", str(BATCH_SIZE),
            "--lr", str(LR), "--weight-decay", str(WEIGHT_DECAY), "--eval-every", "1",
            "--num-workers", "2", "--max-hours", f"{rem_h:.2f}",
        ]
        if job["cls_bal"]:
            cmd.append("--class-balanced")
        if job["method"] == "poter":
            cmd += ["--cache", str(FEATURE_CACHE), "--clip-cap", "20.0", "--reg-scale", "0.03"]
            if job["ptau"] is not None:
                cmd += ["--auto-ess-tau", str(job["ptau"])]
            elif job["gtau"] is not None:
                cmd += ["--global-auto-ess-tau", str(job["gtau"])]
            else:
                cmd += ["--f-power", str(job["fpow"])]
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
        code(r'''# Aggregate all R1 required metrics (WGA, Avg, min_class_recall, 4-class recall vector, paired contrasts) & zip
rows = []
for d in sorted(RESULTS_DIR.iterdir()):
    f = d / "test_eval.json"
    if f.is_file():
        r = json.loads(f.read_text(encoding="utf-8"))
        rec = r["per_class_recall_percent"]
        min_rec = min(rec.values())
        rows.append(dict(
            imbalance=IMBALANCE_TAG, run_name=r["run_name"], prefix=r["run_name"].rsplit("_s", 1)[0], seed=r["seed"],
            best_epoch=r["best_epoch"], val_wga=r["val_wga_percent"], test_avg=r["test_avg_percent"],
            test_wga=r["test_wga_percent"], min_class_recall=round(min_rec, 2),
            rec_car=rec["car"], rec_moto=rec["motorcycle"], rec_truck=rec["truck"], rec_bike=rec["bicycle"],
            worst_group=r["test_worst_group"], runtime_min=r["runtime_minutes"],
        ))
df_res = pd.DataFrame(rows)
df_res.to_csv(RESULTS_DIR / f"summary_r1_{IMBALANCE_TAG}_per_seed.csv", index=False)
print(df_res.groupby("prefix")[["test_wga", "test_avg", "min_class_recall", "rec_car"]].agg(["count", "mean", "std"]).round(2).to_string())

zip_out = WORK_ROOT / f"R1-Imbalance-{IMBALANCE_TAG}-backup.zip"
with zipfile.ZipFile(zip_out, "w", zipfile.ZIP_DEFLATED) as zf:
    for p in sorted(RESULTS_DIR.rglob("*")):
        if p.is_file() and p.suffix not in (".pt", ".pth"):
            zf.write(p, p.relative_to(RESULTS_DIR))
print(f"Saved archive -> {zip_out} ({zip_out.stat().st_size/1024:.1f} KB)")
'''),
    ]
    nb = {"nbformat": 4, "nbformat_minor": 5, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python", "version": "3.10.12"}}, "cells": cells}
    out_path = repo_root / "notebooks" / f"R1_Imbalance_{tag}_FP16_2GPU.ipynb"
    out_path.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    for c in cells:
        if c["cell_type"] == "code":
            ast.parse("".join(c["source"]))
    print(f"Wrote & AST-verified: {out_path.name} ({out_path.stat().st_size/1024:.1f} KB)")


def main():
    for tag, cfg in REGIMES.items():
        build_ratio_notebook(tag, cfg)


if __name__ == "__main__":
    main()
