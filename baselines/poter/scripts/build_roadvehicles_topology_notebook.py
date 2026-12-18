"""Build one self-contained Kaggle notebook per RoadVehicles assignment."""
import base64
import io
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[3]
POTER = ROOT / "baselines" / "poter"
NOTEBOOKS = ROOT / "notebooks"


def code(source):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": source.strip().splitlines(keepends=True)}


def markdown(source):
    return {"cell_type": "markdown", "metadata": {}, "source": source.strip().splitlines(keepends=True)}


def make_bundle():
    payload = io.BytesIO()
    with zipfile.ZipFile(payload, "w", zipfile.ZIP_DEFLATED) as archive:
        paths = [*POTER.glob("*.py"), *POTER.joinpath("data").glob("*.py"),
                 POTER / "scripts" / "fast_matrix_c_hard_worker.py",
                 POTER / "scripts" / "roadvehicles_topology.py"]
        for path in sorted(paths):
            archive.write(path, path.relative_to(POTER).as_posix())
        reproduction = ROOT / "road_vehicles_4x8_poter" / "reproduction"
        for filename in ("reproduce.py", "test_manifest.csv"):
            archive.write(reproduction / filename, f"assets/{filename}")
        archive.write(ROOT / "revision_roadvehicles" / "proposed_validation_split.csv",
                      "assets/proposed_validation_split.csv")
    return base64.b64encode(payload.getvalue()).decode("ascii")


def build_notebook(pair, bundle_payload):
    setup = code("""
import base64
import io
from pathlib import Path
import sys
import time
import zipfile

WORK = Path("/kaggle/working") / f"roadvehicles_topology_{PAIR}"
if not WORK.parent.is_dir():
    raise RuntimeError("Open this notebook in Kaggle and select GPU T4 x2.")
import torch
if torch.cuda.device_count() != 2:
    raise RuntimeError("Select GPU T4 x2 before running this notebook.")
SOURCE = WORK / "source"
SOURCE.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(io.BytesIO(base64.b64decode(PAYLOAD)), "r") as bundle:
    bundle.extractall(SOURCE)
sys.path.insert(0, str(SOURCE / "scripts"))
import roadvehicles_topology as experiment

def attached_zips(filename):
    return sorted(path for path in Path("/kaggle/input").rglob("*")
                  if path.name.casefold() == filename.casefold() and path.is_file())

STARTED_AT = time.monotonic()
archive_name = "RoadVehicles_4x8_POTER_final.zip"
archives = attached_zips(archive_name)
if not archives:
    raise FileNotFoundError(f"Attach {archive_name} using Add Input, then run the notebook again.")
archive = archives[0]
if len(archives) > 1:
    archive = next((p for p in archives if experiment.sha256(p) == experiment.ARCHIVE_HASH), None)
    if archive is None:
        raise ValueError(f"None of the attached copies of {archive_name} matches the frozen release.")
destination = WORK.parent / f"RoadVehicles-Topology-{PAIR}-backup.zip"
for backup in attached_zips(destination.name):
    experiment.restore_runs(WORK, backup)
lock = experiment.prepare(WORK, archive, SOURCE / "assets")
arms = experiment.MODES
print(f"Assignment {PAIR}. 2 topologies x {len(arms)} methods x 3 seeds = 18 runs.")
""")
    setup["source"][0:0] = ["PAIR = " + repr(pair) + "\n", "PAYLOAD = " + repr(bundle_payload) + "\n"]
    cells = [
        markdown(f"""
# RoadVehicles · Cặp {pair} · 18 lượt

1. Import notebook vào Kaggle, chọn **GPU T4 ×2**, bật **Internet** để tải trọng số ResNet-50.
2. Trong **Add Input**, gắn bộ dữ liệu chứa đúng file **RoadVehicles_4x8_POTER_final.zip**.
3. Chọn **Save & Run All**. Khi xong, tải **RoadVehicles-Topology-{pair}-backup.zip** ở Output.

Notebook chạy ba phương pháp **ERM, POTER α=0.10 và uniform có hoàn lại** trên hai phân bổ single/dual,
với ba seed và 300 epoch mỗi lượt. Mã train, split validation và manifest test đã nhúng sẵn.
A và B dùng chung dataset và chạy độc lập. Dự trù khoảng 9 giờ train trên 2×T4 cho mỗi cặp,
cộng thời gian dựng cache và xuất backup.

Nếu phiên hết giờ, gắn lại backup của **cặp {pair}** vào Add Input rồi bấm Run All.
Notebook nhận lại các lượt hoàn chỉnh theo tên file backup và chạy tiếp các lượt còn thiếu.
"""),
        setup,
        markdown("""
Check **manifest_lock.json** for the four actual training sets, evaluation IDs, metadata hashes and matching statistics.
Validation risk is controlled by using a source-disjoint reference and selection split.
All four count matrices match the group floor, row and column totals, and background-only Bayes accuracy.
Single and dual allocations differ in mutual information, so interpret the result as a contrast of the tested allocations.
"""),
        code("""
failure = None
try:
    print("PyTorch", torch.__version__, "| CUDA", torch.version.cuda,
          "| GPUs", [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
    experiment.build_caches(WORK, SOURCE, lock, (PAIR,))
    experiment.run_jobs(WORK, SOURCE, lock, (PAIR,), arms, 2, 10.5, STARTED_AT)
    inventory = experiment.collect(WORK, SOURCE, lock, pairs=(PAIR,))
    done = int(inventory.state.eq("complete").sum())
    print(f"Assignment {PAIR}: {done}/18 complete.")
    if done != 18:
        print("Attach the exported backup to this same notebook for a continuation session.")
except Exception as exc:
    failure = exc
finally:
    experiment.backup_results(WORK, destination, include_checkpoints=True)

if failure:
    raise failure
"""),
        markdown("""
Download the backup ZIP from Output. It contains training manifests, logs, predictions, best checkpoints,
and tables reporting paired WGA contrasts and all groups. The primary contrast is
**(dual − single) for POTER minus (dual − single) for ERM**, computed within assignment and seed.
When available, the analogous contrasts against uniform replacement appear in the same table.
The run inventory identifies incomplete jobs, which can be rerun with the same manifest.
""")
    ]
    notebook = {
        "cells": cells,
        "metadata": {"kernelspec": {"name":"python3","display_name":"Python 3","language":"python"},
                     "language_info":{"name":"python"}, "accelerator":"GPU"},
        "nbformat": 4, "nbformat_minor": 4,
    }
    output = NOTEBOOKS / f"RoadVehicles_Topology_{pair}_2GPU.ipynb"
    output.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(output)


def main():
    payload = make_bundle()
    for pair in ("A", "B"):
        build_notebook(pair, payload)


if __name__ == "__main__":
    main()
