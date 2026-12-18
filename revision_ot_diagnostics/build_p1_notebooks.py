"""Freeze P1 manifest SHA-256 locks and build 3 AST-verified Kaggle 2xT4 notebooks.

Outputs:
  - revision_ot_diagnostics/evidence/p1_manifest_lock.json
  - notebooks/OTDiag_P1_BlockC_8x_TruckRare_Disjoint_2GPU.ipynb         (9 runs, ~5.0h)
  - notebooks/OTDiag_P1_BlockA_ModS1_and_BlockCplus_8x_CarRare_2GPU.ipynb (10 runs, ~6.5h)
  - notebooks/OTDiag_P1_BlockB_Hard_Disjoint_2GPU.ipynb               (12 runs, ~11h w/ resume)
"""
from __future__ import annotations

import ast
import base64
import hashlib
import io
import json
from pathlib import Path
import sys
import zipfile

import numpy as np
import pandas as pd

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent
POTER_DIR = REPO_ROOT / "baselines" / "poter"
NOTEBOOKS_DIR = REPO_ROOT / "notebooks"
DATA_RV = REPO_ROOT / "data" / "roadvehicles" / "data" / "final_dataset"
REV_RV = REPO_ROOT / "revision_roadvehicles"

sys.path.insert(0, str(THIS_DIR))
import ot_diagnostics_p1_runner as runner


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip().splitlines(keepends=True)}


def code(text: str) -> dict:
    src = text.strip()
    # AST-verify every generated code cell
    ast.parse(src)
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": src.splitlines(keepends=True)}


def compute_frozen_locks() -> dict:
    meta = pd.read_csv(DATA_RV / "metadata.csv").set_index("img_id", verify_integrity=True)
    keys = pd.read_csv(REV_RV / "proposed_validation_split.csv").set_index("img_id", verify_integrity=True)
    sel_df = meta.loc[sorted(keys[keys["pool"] == "selection"].index)].reset_index()
    ref_df = meta.loc[sorted(keys[keys["ot_reference"]].index)].reset_index()
    test_df = meta[meta["split"] == 2].sort_index().reset_index()
    legacy_val_df = meta[meta["split"] == 1].sort_index().reset_index()
    meta_reset = meta.reset_index()

    block_defs = {
        "block_c_8x_truck_rare": (runner.TRUCK_RARE_8X_COUNTS, 202708, True),
        "block_cplus_8x_car_rare": (runner.CAR_RARE_8X_COUNTS, 2026, True),
        "block_b_hard_disjoint": (runner.HARD_COUNTS, 2026, True),
        "block_a_moderate_s1": (None, None, False),
    }

    locks = {}
    for bname, (counts, seed, disjoint) in block_defs.items():
        if counts is None:
            train_df = meta_reset[meta_reset["split"] == 0].sort_values("img_id").reset_index(drop=True)
        else:
            train_df = runner.subsample_train(meta_reset, counts, seed)

        if disjoint:
            w_df = pd.concat([train_df, sel_df, test_df], ignore_index=True).sort_values("img_id").reset_index(drop=True)
            f_df = pd.concat([train_df, ref_df, test_df], ignore_index=True).sort_values("img_id").reset_index(drop=True)
            wb = io.BytesIO()
            w_df.to_csv(wb, index=False, lineterminator="\n")
            w_sha = hashlib.sha256(wb.getvalue()).hexdigest()
            fb = io.BytesIO()
            f_df.to_csv(fb, index=False, lineterminator="\n")
            f_sha = hashlib.sha256(fb.getvalue()).hexdigest()
        else:
            raw_bytes = (DATA_RV / "metadata.csv").read_bytes()
            w_sha = hashlib.sha256(raw_bytes).hexdigest()
            f_sha = w_sha
            assert w_sha == runner.MOD_META_SHA, f"Moderate SHA mismatch: {w_sha}"

        locks[bname] = {
            "disjoint": disjoint,
            "subsample_seed": seed,
            "n_train": int(len(train_df)),
            "class_counts": {str(int(k)): int(v) for k, v in train_df["y"].value_counts().sort_index().items()},
            "worker_metadata_sha256": w_sha,
            "feature_metadata_sha256": f_sha,
        }
        print(f"Frozen {bname}: N={len(train_df)}, disjoint={disjoint}, worker_sha={w_sha[:16]}..., feat_sha={f_sha[:16]}...")

    out_lock = THIS_DIR / "evidence" / "p1_manifest_lock.json"
    out_lock.write_text(json.dumps({
        "archive_sha256": runner.ARCHIVE_HASH,
        "matched_8x_tau": runner.MATCHED_8X_TAU,
        "blocks": locks,
    }, indent=2) + "\n", encoding="utf-8")
    return locks


def make_bundle() -> str:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as arc:
        paths = [
            *POTER_DIR.glob("*.py"),
            *POTER_DIR.joinpath("data").glob("*.py"),
            POTER_DIR / "scripts" / "fast_matrix_c_hard_worker.py",
        ]
        for p in sorted(set(paths)):
            arc.write(p, p.relative_to(POTER_DIR).as_posix())
        arc.write(THIS_DIR / "ot_diagnostics_p1_runner.py", "scripts/ot_diagnostics_p1_runner.py")
        repro = REPO_ROOT / "road_vehicles_4x8_poter" / "reproduction"
        for fn in ("reproduce.py", "test_manifest.csv"):
            arc.write(repro / fn, f"assets/{fn}")
        arc.write(REV_RV / "proposed_validation_split.csv", "assets/proposed_validation_split.csv")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def build_notebook(
    filename: str,
    title_md: str,
    session_tag: str,
    backup_zip_name: str,
    block_names: tuple[str, ...],
    jobs: list[dict],
    locks: dict,
    payload: str,
):
    sub_locks = {b: locks[b] for b in block_names}
    setup_cell = code(f"""
import base64
import io
import json
from pathlib import Path
import sys
import time
import zipfile

SESSION_TAG = {session_tag!r}
BACKUP_NAME = {backup_zip_name!r}
BLOCK_NAMES = {block_names!r}
EXPECTED_LOCKS = json.loads({json.dumps(sub_locks)!r})
JOBS = json.loads({json.dumps(jobs)!r})
PAYLOAD = {payload!r}

WORK = Path("/kaggle/working") / f"otdiag_{{SESSION_TAG}}"
if not WORK.parent.is_dir():
    raise RuntimeError("Open this notebook in Kaggle and select Accelerator: GPU T4 x2.")
import torch
if torch.cuda.device_count() < 1:
    raise RuntimeError("Enable GPU T4 x2 before running this notebook.")
print(f"PyTorch {{torch.__version__}} | CUDA {{torch.version.cuda}} | GPUs={{torch.cuda.device_count()}}")

SOURCE = WORK / "source"
SOURCE.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(io.BytesIO(base64.b64decode(PAYLOAD)), "r") as zf:
    zf.extractall(SOURCE)

for p in (str(SOURCE), str(SOURCE / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

import ot_diagnostics_p1_runner as runner

def find_attached(name):
    return sorted(p for p in Path("/kaggle/input").rglob("*") if p.name.casefold() == name.casefold() and p.is_file())

def locate_roadvehicles_input():
    archives = find_attached("RoadVehicles_4x8_POTER_final.zip")
    if archives:
        return next((p for p in archives if runner.sha256(p) == runner.ARCHIVE_HASH), archives[0])
    # Fallback: Kaggle auto-extracted dataset directory
    for p in sorted(Path("/kaggle/input").rglob("metadata.csv")):
        d = p.parent
        if (d / "images").is_dir() and (d / "composite_manifest.parquet").is_file():
            if runner.sha256(p) == runner.MOD_META_SHA:
                return d
    raise FileNotFoundError("Attach RoadVehicles_4x8_POTER_final (ZIP or extracted Kaggle dataset) via '+ Add Input'.")

STARTED_AT = time.monotonic()
archive = locate_roadvehicles_input()
print("Using RoadVehicles source:", archive)

destination = WORK.parent / BACKUP_NAME
for prev_bak in find_attached(BACKUP_NAME):
    runner.restore_runs(WORK, prev_bak)

lock = runner.prepare_blocks(WORK, archive, SOURCE / "assets", BLOCK_NAMES, expected_locks=EXPECTED_LOCKS)
print(f"Ready {{SESSION_TAG}}: {{len(JOBS)}} planned runs across {{BLOCK_NAMES}}")
""")

    run_cell = code("""
failure = None
try:
    caches = runner.build_caches(WORK, SOURCE, lock)
    runner.run_job_queue(WORK, SOURCE, lock, caches, JOBS, max_hours=10.5, started_at=STARTED_AT)
except Exception as exc:
    failure = exc
finally:
    df = runner.summarize_and_backup(WORK, destination, include_checkpoints=False)
    done = int((df["epochs_completed"] == 300).sum()) if len(df) else 0
    print(f"Completed: {done}/{len(JOBS)} runs (300/300 epochs). Backup: {destination}")
    if done < len(JOBS):
        print("If session timed out, attach the exported backup ZIP via Add Input and click Run All to resume.")

if failure is not None:
    raise failure
""")

    cells = [
        md(title_md),
        setup_cell,
        run_cell,
    ]
    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
            "language_info": {"name": "python"},
            "accelerator": "GPU",
        },
        "nbformat": 4,
        "nbformat_minor": 4,
    }
    out_path = NOTEBOOKS_DIR / filename
    out_path.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    # Re-parse written JSON & AST-verify every code cell
    loaded = json.loads(out_path.read_text(encoding="utf-8"))
    for ci, cell in enumerate(loaded["cells"]):
        if cell["cell_type"] == "code":
            ast.parse("".join(cell["source"]))
    print(f"Built & AST-verified: {out_path.relative_to(REPO_ROOT)} ({len(jobs)} runs)")


def main():
    locks = compute_frozen_locks()
    payload = make_bundle()
    m_tau = round(runner.MATCHED_8X_TAU, 10)

    # 1) Notebook 1: Block C (Priority #1 — 9 runs, ~5.0h)
    jobs_c = []
    for s in (1, 2, 3):
        jobs_c.extend([
            {"block": "block_c_8x_truck_rare", "run_name": f"C1_global_nom_dro_s{s}",   "method": "poter", "seed": s, "global_auto_ess_tau": 0.43,  "fast_dro_rho": 0.50, "epochs": 300},
            {"block": "block_c_8x_truck_rare", "run_name": f"C2_global_match_dro_s{s}", "method": "poter", "seed": s, "global_auto_ess_tau": m_tau, "fast_dro_rho": 0.50, "epochs": 300},
            {"block": "block_c_8x_truck_rare", "run_name": f"C3_perclass_dual_s{s}",    "method": "poter", "seed": s, "auto_ess_tau": 0.43,         "fast_dro_rho": 0.50, "epochs": 300},
        ])
    build_notebook(
        filename="OTDiag_P1_BlockC_8x_TruckRare_Disjoint_2GPU.ipynb",
        title_md=f"""# OT Diagnostics P1 — Block C: Independent `8×` Confirmation (`truck` rare, Disjoint Split, 9 runs, ~5.0h 2×T4)

**Ưu tiên chạy #1 theo `revision_ot_diagnostics/CONTRACT.md`:**
- **Manifest độc lập:** $N=2{{,}}000$, phân bổ `car=500, motorcycle=375, truck=125, bicycle=1000` (`subsample_seed=202708`, `min_slack=62`, `BG ceiling=85.20%`, chọn thuần theo dung lượng pool — 0 peeking WGA).
- **Split sạch tách rời nguồn:** `960` Val-Select (`30`/nhóm) / `420` Val-Ref (`30`/nhóm ở 14 ô conflicting) / `2,880` Test (`0` trùng nguồn FG/BG).
- **3 nhánh ghép cặp × 3 seeds (cùng điểm OT, cùng $q_y=1/4$, cùng FP64 Fast-DRO $\\rho=0.50$):**
  - `C1_global_nom_dro`: Global Auto-ESS danh nghĩa ($\\tau=0.43$) + Fast-DRO
  - `C2_global_match_dro`: Global Auto-ESS hiệu chỉnh trung bình điều hòa ($\\tau_{{\\text{{glob}}}}={m_tau:.7f}$) + Fast-DRO
  - `C3_perclass_dual`: Per-Class Auto-ESS ($\\tau=0.43$) + Fast-DRO
- Tự động lưu `sampling_probabilities.csv`, bảng tóm tắt per-seed và bảng chênh lệch ghép cặp `Matched − Nominal` vào `OTDiag-P1-BlockC-TruckRare-backup.zip`.

### 3 bước chạy trên Kaggle
1. Bật **Accelerator: GPU T4 x2**, **Internet: ON**.
2. **+ Add Input** $\\rightarrow$ gắn dataset chứa `RoadVehicles_4x8_POTER_final.zip`.
3. Bấm **Save & Run All** $\\rightarrow$ tải `OTDiag-P1-BlockC-TruckRare-backup.zip`.
""",
        session_tag="block_c",
        backup_zip_name="OTDiag-P1-BlockC-TruckRare-backup.zip",
        block_names=("block_c_8x_truck_rare",),
        jobs=jobs_c,
        locks=locks,
        payload=payload,
    )

    # 2) Notebook 2: Block A (1 run Moderate CE-only s1 FP16) + Block C+ (9 runs 8x Car-Rare Disjoint) = 10 runs, ~6.5h
    jobs_a_cp = [
        # Start longest single run (Block A Moderate, ~3.2h on GPU0) first so GPU1 processes Block C+ concurrently!
        {"block": "block_a_moderate_s1", "run_name": "poter_tuned_f0p30_s1", "method": "poter", "seed": 1, "f_power": 0.30, "fast_dro_rho": 0.0, "epochs": 300},
    ]
    for s in (1, 2, 3):
        jobs_a_cp.extend([
            {"block": "block_cplus_8x_car_rare", "run_name": f"CP1_global_nom_dro_s{s}",   "method": "poter", "seed": s, "global_auto_ess_tau": 0.43,  "fast_dro_rho": 0.50, "epochs": 300},
            {"block": "block_cplus_8x_car_rare", "run_name": f"CP2_global_match_dro_s{s}", "method": "poter", "seed": s, "global_auto_ess_tau": m_tau, "fast_dro_rho": 0.50, "epochs": 300},
            {"block": "block_cplus_8x_car_rare", "run_name": f"CP3_perclass_dual_s{s}",    "method": "poter", "seed": s, "auto_ess_tau": 0.43,         "fast_dro_rho": 0.50, "epochs": 300},
        ])
    build_notebook(
        filename="OTDiag_P1_BlockA_ModS1_and_BlockCplus_8x_CarRare_2GPU.ipynb",
        title_md=f"""# OT Diagnostics P1 — Block A (`Moderate s1 FP16`) + Block C+ (`8× Car-Rare Disjoint`, 10 runs, ~6.5h 2×T4)

**Ưu tiên chạy #2 theo `revision_ot_diagnostics/CONTRACT.md`:**
1. **Block A (1 run, ~3.2h trên GPU 0 — đã xác minh đúng config repo):** `RV Moderate` ($N=7{{,}}200$, `metadata_sha256=e66cccdd...`), chạy bù `poter_tuned_f0p30_s1` (**FP16, CE-only `fast_dro_rho=0`**, khớp tuyệt đối với `poter_tuned_f0p30_s2/s3` hiện có để chấm dứt trộn FP32/FP16).
2. **Block C+ (9 runs, chạy song song trên GPU 1 rồi cả 2 GPU):** Đúng 2.000 ảnh train của `8×` gốc (`car=125, motorcycle=375, truck=500, bicycle=1000`, `subsample_seed=2026`) ghép với **split sạch tách rời nguồn 960/420** (`CP1_global_nom_dro`, `CP2_global_match_dro`, `CP3_perclass_dual` × `s1–s3`).

### 3 bước chạy trên Kaggle
1. Bật **Accelerator: GPU T4 x2**, **Internet: ON**.
2. **+ Add Input** $\\rightarrow$ gắn dataset chứa `RoadVehicles_4x8_POTER_final.zip`.
3. Bấm **Save & Run All** $\\rightarrow$ tải `OTDiag-P1-BlockA-BlockCplus-backup.zip`.
""",
        session_tag="block_a_cplus",
        backup_zip_name="OTDiag-P1-BlockA-BlockCplus-backup.zip",
        block_names=("block_a_moderate_s1", "block_cplus_8x_car_rare"),
        jobs=jobs_a_cp,
        locks=locks,
        payload=payload,
    )

    # 3) Notebook 3: Block B (12 runs Hard Disjoint, ~11h with 10.5h time-guard & 1-click resume)
    jobs_b = []
    for s in (1, 2, 3):
        jobs_b.extend([
            {"block": "block_b_hard_disjoint", "run_name": f"B1_erm_s{s}",            "method": "erm",   "seed": s, "fast_dro_rho": 0.0,  "epochs": 300},
            {"block": "block_b_hard_disjoint", "run_name": f"B2_poter_a010_s{s}",     "method": "poter", "seed": s, "f_power": 0.10, "fast_dro_rho": 0.0, "epochs": 300},
            {"block": "block_b_hard_disjoint", "run_name": f"B3_global_ess_dro_s{s}", "method": "poter", "seed": s, "global_auto_ess_tau": 0.43, "fast_dro_rho": 0.50, "epochs": 300},
            {"block": "block_b_hard_disjoint", "run_name": f"B4_perclass_dual_s{s}",  "method": "poter", "seed": s, "auto_ess_tau": 0.43,        "fast_dro_rho": 0.50, "epochs": 300},
        ])
    build_notebook(
        filename="OTDiag_P1_BlockB_Hard_Disjoint_2GPU.ipynb",
        title_md="""# OT Diagnostics P1 — Block B: RoadVehicles Hard Disjoint Validation Audit (12 runs, ~11h 2×T4 w/ Auto-Resume)

**Ưu tiên chạy #3 theo `revision_ot_diagnostics/CONTRACT.md`:**
- **Dữ liệu:** Đúng 4.000 ảnh train của `Matrix C-Hard` (`subsample_seed=2026`, cân bằng 1.000 ảnh/lớp), tách sạch khỏi validation lịch sử bằng **disjoint split `960` Val-Select / `420` Val-Ref / `2,880` Test** (`0` trùng nguồn FG/BG).
- **4 nhánh predeclared × 3 seeds = 12 runs:**
  - `B1_erm`: Plain ERM (CE)
  - `B2_poter_a010`: Default POTER ($\\alpha=0.10$, CE)
  - `B3_global_ess_dro`: Global Auto-ESS ($\\tau=0.43$, bằng cả nominal lẫn matched vì Hard cân bằng lớp) + FP64 Fast-DRO ($\\rho=0.50$)
  - `B4_perclass_dual`: Per-Class Auto-ESS ($\\tau=0.43$) + FP64 Fast-DRO ($\\rho=0.50$)
- **An toàn phiên 12h:** Có giới hạn `10.5h` tự dừng sạch và đóng gói `OTDiag-P1-BlockB-Hard-Disjoint-backup.zip`. Nếu chưa đủ 12/12 runs, chỉ cần gắn lại file backup đó vào **+ Add Input** rồi bấm **Run All** để chạy tiếp đúng các run còn thiếu.

### 3 bước chạy trên Kaggle
1. Bật **Accelerator: GPU T4 x2**, **Internet: ON**.
2. **+ Add Input** $\\rightarrow$ gắn dataset chứa `RoadVehicles_4x8_POTER_final.zip`.
3. Bấm **Save & Run All** $\\rightarrow$ tải `OTDiag-P1-BlockB-Hard-Disjoint-backup.zip`.
""",
        session_tag="block_b_hard",
        backup_zip_name="OTDiag-P1-BlockB-Hard-Disjoint-backup.zip",
        block_names=("block_b_hard_disjoint",),
        jobs=jobs_b,
        locks=locks,
        payload=payload,
    )


if __name__ == "__main__":
    main()
