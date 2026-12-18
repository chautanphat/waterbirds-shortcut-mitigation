"""Freeze truck-rare A/B/C and build the standalone Kaggle notebook on CPU."""
import ast
import base64
import io
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
REV = HERE.parent
ROOT = REV.parent
sys.path.insert(0, str(REV))
from b2_assignment.prepare import sha, vector_audit

BLOCK = "block_c_8x_truck_rare"
ARCHIVE = REV / "p1_runs/block_c_bundle"
DATA = ROOT / "data/roadvehicles/data/final_dataset"
OUT = REV / "evidence/truck_assignment"
DEST = ROOT / "notebooks/OTDiag_TruckRare_ABC_6runs.ipynb"


def archived_worker(src):
    nb = json.loads(next((ROOT / "notebooks").glob("OTDiag_P1_BlockC*")).read_text("utf8"))
    tree = ast.parse("".join(nb["cells"][1]["source"]))
    encoded, = [ast.literal_eval(stmt.value) for stmt in tree.body if isinstance(stmt, ast.Assign)
                and isinstance(stmt.targets[0], ast.Name) and stmt.targets[0].id == "PAYLOAD"]
    worker_name = "scripts/fast_matrix_c_hard_worker.py"
    with ZipFile(io.BytesIO(base64.b64decode(encoded))) as bundle:
        for name in (worker_name, "ot_reweight.py"):
            bundle.extract(name, src)
        split = pd.read_csv(io.BytesIO(bundle.read("assets/proposed_validation_split.csv")))
    path = src / worker_name
    original_hash = sha(path.read_bytes())
    code = path.read_text("utf8")
    start = code.index('        cache = torch.load(args.cache,')
    stop = code.index('        roles_tr = ', start)
    injection = '''        with np.load(args.cache, allow_pickle=False) as frozen:
            np.testing.assert_array_equal(frozen["img_ids"], splits["train"][3])
            np.testing.assert_array_equal(frozen["y_train"], y_tr)
            np.testing.assert_array_equal(frozen["group_id"], g_tr)
            w = frozen["p"] * len(y_tr)
            ot_mode = "assignment_" + str(frozen["arm"])
            auto_diag = None
'''
    path.write_text(code[:start] + injection + code[stop:], encoding="utf8")
    shutil.copyfile(HERE / "run_truck.py", src / "run_truck.py")
    shutil.copyfile(REV / "kaggle_inputs.py", src / "kaggle_inputs.py")
    return nb["metadata"], split, original_hash


def cpu_sampler(src, meta, worker):
    class Verified(Exception):
        pass

    def no_pixels(*args, **kwargs):
        splits = {}
        for i, name in enumerate(("train","val","test")):
            frame = meta[meta.split == i]
            splits[name] = (None, frame.y.to_numpy(), (frame.y*8+frame.place).to_numpy(), frame.img_id.to_numpy())
        return splits, src / "metadata.csv"

    for arm, seed in [("A", 1)] + [(arm, seed) for arm in ("B","C") for seed in (1,2,3)]:
        cache = src / f"{arm}_s{seed}.npz"
        with np.load(cache) as saved:
            p = saved["p"]
        def inspect(dataset, **kwargs):
            sampler = torch.utils.data.DataLoader(dataset, **kwargs).sampler
            assert isinstance(sampler, torch.utils.data.WeightedRandomSampler) and sampler.replacement
            assert len(dataset) == len(list(sampler)) == 2000
            w = sampler.weights.numpy()
            np.testing.assert_allclose(w/w.sum(), p, rtol=1e-12, atol=1e-15)
            raise Verified
        with TemporaryDirectory() as tmp:
            argv = ["worker","--rv-dir",str(src),"--run-dir",tmp,"--method","poter","--cache",str(cache),
                    "--seed",str(seed),"--save-sampling-probabilities","--global-auto-ess-tau","0.2517073171",
                    "--fast-dro-rho","0.5"]
            with patch.object(sys, "argv", argv), patch.object(worker, "load_ram_splits", no_pixels), \
                    patch.object(worker, "DataLoader", inspect), patch.object(torch.cuda,"is_available",return_value=False):
                try:
                    worker.main()
                except Verified:
                    continue
                raise RuntimeError("Missing CPU sampler check")


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory() as tmp:
        src = Path(tmp)
        nb_meta, split, worker_hash = archived_worker(src)
        sys.path[:0] = [str(src), str(src / "scripts")]
        import run_truck
        import fast_matrix_c_hard_worker as worker
        lock = json.loads((ARCHIVE / "design/manifest_lock.json").read_text())
        block = lock["manifests"][BLOCK]
        orig = pd.read_csv(DATA / "metadata.csv").set_index("img_id", verify_integrity=True)
        tr = orig.loc[block["train_img_ids"]]
        te = orig[orig.split == 2]
        selection = orig.loc[split.query("pool == 'selection'").img_id]
        ref = orig.loc[split[split.ot_reference].img_id]
        assert set(selection.index).isdisjoint(ref.index)
        assert list(map(len, [tr, selection, ref, te])) == [2000,960,420,2880]
        def manifest(validation):
            return pd.concat([tr, validation, te]).sort_index().reset_index().to_csv(
                index=False, lineterminator="\n").encode()
        train_meta = manifest(selection)
        assert sha(train_meta) == block["worker_metadata_sha256"]
        assert sha(manifest(ref)) == block["feature_metadata_sha256"]
        (src / "metadata.csv").write_bytes(train_meta)
        meta = pd.read_csv(src / "metadata.csv")
        graph = pd.read_parquet(DATA / "composite_manifest.parquet").set_index("img_id", verify_integrity=True)
        image_files = meta[["img_id","img_filename"]].join(graph.output_sha256, on="img_id")
        assert image_files.output_sha256.notna().all()
        image_files.to_csv(src / "image_hashes.csv", index=False)
        hist = ARCHIVE / "runs" / BLOCK
        train = meta[meta.split == 0].copy()
        train["group_id"] = train.y * 8 + train.place
        train["role"] = [worker.ROLES_FLAT[g] for g in train.group_id]
        p = pd.read_csv(hist / "C2_global_match_dro_s1/sampling_probabilities.csv",
                        float_precision="round_trip").p.to_numpy()
        rows = []
        for seed in (1,2,3):
            run = hist / f"C2_global_match_dro_s{seed}"
            rows.append(run_truck.run_metrics(run, meta, "A", seed, p))
            target = src / "historical" / f"A_s{seed}"
            target.mkdir(parents=True)
            for name in run_truck.RUN_FILES:
                shutil.copyfile(run / name, target / name)
        pd.DataFrame(rows).to_csv(src / "historical_A.csv", index=False)
        vector_audit(src, train, p, n_train=2000, n_classes=4, rng_key=2026120902, target_tolerance=1e-8)
        with np.load(src / "assignments.npz") as vectors:
            for arm, seed in [("A",1)] + [(arm,s) for arm in ("B","C") for s in (1,2,3)]:
                v = p if arm == "A" else p[vectors[f"{arm}{seed}"]]
                np.savez_compressed(src / f"{arm}_s{seed}.npz", p=v, arm=arm, y_train=train.y,
                                    group_id=train.group_id, img_ids=train.img_id)
        contract = dict(block=BLOCK, original_worker=worker_hash, metadata=sha(train_meta),
                        full_metadata=run_truck.digest(DATA / "metadata.csv"), archive=lock["archive_sha256"],
                        reference_metadata=block["feature_metadata_sha256"], epochs=300, seeds=[1,2,3],
                        primary="A-C paired per-seed test WGA", secondary=["A-B","B-C","Worst-4","overall"],
                        checkpoint="maximum validation WGA, then overall, then earliest",
                        assignment="Fixed final probabilities. B within group, C within class. PCG64 "
                        "SeedSequence([2026120902, 1 for B or 2 for C, seed]), sorted strata.",
                        interpretation="Prediction A-C positive. A-B direction open. Scope limited to these fits.")
        (src / "contract.json").write_text(json.dumps(contract, indent=2))
        cpu_sampler(src, meta, worker)
        members = sorted(p.relative_to(src).as_posix() for p in src.rglob("*")
                         if p.is_file() and "__pycache__" not in p.parts)
        hashes = {name: run_truck.digest(src / name) for name in members}
        (src / "bundle_hashes.json").write_text(json.dumps(hashes, indent=2))
        buf = io.BytesIO()
        with ZipFile(buf, "w", ZIP_DEFLATED) as z:
            for name in [*members, "bundle_hashes.json"]:
                z.write(src / name, name)
        payload = buf.getvalue()
        setup = f"""import base64, hashlib, io, json, pathlib, subprocess, sys, zipfile
src = pathlib.Path('/kaggle/temp/truck_abc_source')
src.mkdir(parents=True, exist_ok=True)
payload = base64.b64decode('{base64.b64encode(payload).decode()}')
assert hashlib.sha256(payload).hexdigest() == '{sha(payload)}'
with zipfile.ZipFile(io.BytesIO(payload)) as archive:
    archive.extractall(src)
for name, expected in json.loads((src/'bundle_hashes.json').read_text()).items():
    assert hashlib.sha256((src/name).read_bytes()).hexdigest() == expected, name
"""
        setup += (HERE / "check_input.py").read_text("utf8") + """
sys.path.insert(0, str(src))
import run_truck as job
contract = json.loads((src/'contract.json').read_text())
view = job.WORK/'dataset'
try:
    job.locate_images(src, job.INPUT, view, contract)
except FileNotFoundError:
    match_loose_images(job.INPUT, view.parent/'verified_roadvehicles',
                       job.pd.read_csv(src/'image_hashes.csv'), job.digest)
    job.locate_images(src, job.INPUT, view, contract)
"""
        intro = """# RoadVehicles truck-rare · 6 lượt A/B/C

Giữ input RoadVehicles của Block C đã gắn. Cell đầu tự tìm dưới /kaggle/input, kể cả sources/road_vehicles_4x8_poter, và in đường dẫn khi hiện Truck-rare input OK. Có thể chạy riêng cell này trên CPU. Chọn T4 ×2, bật Internet để lấy trọng số ImageNet rồi Run All.

B xáo trọng số giữa các ảnh trong cùng nhóm, C xáo trong lớp. Mỗi nhánh chạy seed 1, 2, 3, mỗi seed 300 epoch. Giả thuyết chính là WGA của A cao hơn C. Chiều A–B còn mở. Báo chênh lệch ghép cặp của cả ba seed và Worst-4.

Kết quả cuối ở /kaggle/working/TruckRare_ABC_results.zip. Nếu ngắt phiên, lưu output rồi gắn lại thư mục TruckRare_ABC cùng input ảnh. Notebook dùng lại lượt hoàn tất và chạy lại từ đầu lượt đang dở."""
        cells = [dict(cell_type="markdown", metadata={}, source=intro.splitlines(True)),
                 dict(cell_type="code",metadata={},outputs=[],execution_count=None,source=setup.splitlines(True)),
                 dict(cell_type="code",metadata={},outputs=[],execution_count=None,
                      source=["subprocess.run([sys.executable, '-u', str(src/'run_truck.py')], check=True)"])]
        ast.parse(setup)
        DEST.write_text(json.dumps(dict(nbformat=4, nbformat_minor=4, metadata=nb_meta, cells=cells),
                                   ensure_ascii=False, indent=1), encoding="utf8")
        for name in ("historical_A.csv","cpu_allocation.csv","contract.json","bundle_hashes.json"):
            shutil.copyfile(src / name, OUT / name)
        print("PASS: locked train/reference/validation/test, 3 historical A fits, 6 B/C vectors, 7 CPU sampler checks")
        print(DEST)


if __name__ == "__main__":
    main()
