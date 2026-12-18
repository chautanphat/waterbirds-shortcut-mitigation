"""Rebuild and audit the B2 ABC notebook on CPU using the archived E1 notebook payload."""
import ast
import base64
import hashlib
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
E1 = HERE.parent / "extracted/nico_b2_e1"
OUT = HERE.parent / "evidence/b2_assignment"
SEEDS = (1, 2, 3)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read_csv(path):
    return pd.read_csv(path, float_precision="round_trip")


def source_bundle(folder):
    nb = json.loads(next((ROOT / "notebooks").glob("OTDiag_E1_NICO_B2*.ipynb")).read_text("utf8"))
    cell = ast.parse("".join(nb["cells"][1]["source"]))
    encoded, = [node.value for node in ast.walk(cell) if isinstance(node, ast.Constant)
                and isinstance(node.value, str) and len(node.value) > 10000]
    with ZipFile(io.BytesIO(base64.b64decode(encoded))) as archive:
        archive.extractall(folder)
    protocol = json.loads((E1 / "b2_protocol.json").read_text())
    worker = folder / "scripts/fast_nicopp_facts_worker.py"
    assert sha(worker.read_bytes()) == protocol["worker_sha256"]
    assert (folder / "b2_manifest.csv").read_bytes() == (E1 / "b2_manifest.csv").read_bytes()
    assert sha((folder / "b2_manifest.csv").read_bytes()) == protocol["design"]["b2_manifest_sha256"]
    scores = (E1 / "b2_ot_scores.npz").read_bytes()
    assert sha(scores) == protocol["scores_sha256"]
    (folder / "b2_ot_scores.npz").write_bytes(scores)
    source = worker.read_text(encoding="utf8")
    anchor = '        ess = float((w.sum() ** 2) / (w ** 2).sum())'
    assert source.count(anchor) == 1
    source = source.replace(anchor, '        from assignment import assigned_weights\n'
                            '        w = assigned_weights(w, cache, tr_df)\n'
                            '        ot_mode = "locked_assignment_" + cache["arm"]\n' + anchor)
    worker.write_text(source, encoding="utf8")
    # The historical E1 notebook evaluated inline. Include the evaluator used by the B2 driver.
    experiment = folder / "scripts/nico_b2_experiment.py"
    archived_source = experiment.read_text(encoding="utf8")
    current_source = (HERE.parent / experiment.name).read_text(encoding="utf8")
    if not any(isinstance(node, ast.FunctionDef) and node.name == "evaluate_checkpoints"
               for node in ast.parse(archived_source).body):
        evaluator, = (node for node in ast.parse(current_source).body
                      if isinstance(node, ast.FunctionDef) and node.name == "evaluate_checkpoints")
        experiment.write_text(archived_source + "\n\n" + ast.get_source_segment(current_source, evaluator)
                              + "\n", encoding="utf8")
    for name in ("run.py", "assignment.py"):
        (folder / "scripts" / name).write_bytes((HERE / name).read_bytes())
    (folder / "contract.md").write_bytes((HERE / "contract.md").read_bytes())
    (folder / "e1_protocol.json").write_bytes((E1 / "b2_protocol.json").read_bytes())
    return nb["metadata"]


def historical(folder, frame):
    test = frame[frame.split_name == "test"].set_index("img_id", verify_integrity=True)
    train = frame[frame.split_name == "train"]
    rows = []
    configs = []
    for seed in SEEDS:
        run = E1 / "runs" / f"matched_s{seed}"
        receipt = json.loads((run / "validation_complete.json").read_text())
        cfg = json.loads((run / "config.json").read_text())
        assert cfg == receipt["config"] and cfg["seed"] == seed and receipt["epochs_completed"] == 100
        expected = dict(epochs=100, batch_size=128, lr=1e-5, weight_decay=1, fast_dro_rho=.5,
                        global_auto_ess_tau=.43*16/30, method="poter", augment_data=True,
                        amp_fp16=True, reg_scale=.03, clip_cap=20)
        for field, value in expected.items():
            if isinstance(value, float):
                np.testing.assert_allclose(cfg[field], value, atol=1e-15, rtol=0)
            else:
                assert cfg[field] == value
        configs.append({k: v for k, v in cfg.items() if k != "seed"})
        history = read_csv(run / "val.csv")
        np.testing.assert_array_equal(history.epoch, np.arange(100))
        winner = history.sort_values(["val_wga", "val_avg", "epoch"], ascending=[False, False, True]).iloc[0]
        assert winner.epoch == receipt["best_epoch"]
        predictions = read_csv(run / "test_predictions.csv").set_index("img_id", verify_integrity=True)
        assert set(predictions.index) == set(test.index) and len(test) == 1800
        predictions = predictions.loc[test.index]
        np.testing.assert_array_equal(predictions.y_true, test.y)
        np.testing.assert_array_equal(predictions.group_id, test.group_id)
        correct = predictions.y_true == predictions.y_pred
        np.testing.assert_array_equal(correct, predictions.correct)
        per_group = correct.groupby(test.group_id).mean() * 100
        assert len(per_group) == 36 and (test.group_id.value_counts() == 50).all()
        metrics = dict(arm="A", seed=seed, best_epoch=int(winner.epoch), test_avg=100*correct.mean(),
                       test_wga=per_group.min(), worst4=per_group.nsmallest(4).mean(),
                       worst_group=per_group.idxmin())
        archived = read_csv(E1 / "test_results.csv").query("arm == 'matched' and seed == @seed").iloc[0]
        for field in ("best_epoch", "test_avg", "test_wga", "worst4", "worst_group"):
            np.testing.assert_allclose(metrics[field], archived[field], atol=1e-10)
        p = read_csv(run / "sampling_probabilities.csv")
        np.testing.assert_array_equal(p.img_id, train.img_id)
        np.testing.assert_array_equal(p.group_id, train.group_id)
        if seed == 1:
            original = p.p.to_numpy()
        np.testing.assert_array_equal(p.p, original)
        rows.append(dict(**metrics, runtime_minutes=receipt["runtime_minutes"]))
        target = folder / "historical" / f"A_s{seed}"
        target.mkdir(parents=True)
        for name in ("config.json", "test_predictions.csv", "val.csv", "validation_complete.json"):
            (target / name).write_bytes((run / name).read_bytes())
    assert configs[0] == configs[1] == configs[2]
    pd.DataFrame(rows).to_csv(folder / "historical_A.csv", index=False)
    return original


def vector_audit(folder, train, p, *, n_train=5400, n_classes=6, rng_key=20261209,
                 target_tolerance=1e-9):
    n = len(p)
    y, g = train.y.to_numpy(), train.group_id.to_numpy()
    conflict = train.role.to_numpy() == "C"
    assert len(np.unique(train.img_id)) == n == n_train and np.isfinite(p).all() and min(p) >= 0
    q = np.bincount(y, weights=p)
    np.testing.assert_allclose(q, np.full(n_classes, 1/n_classes), atol=1e-12, rtol=0)
    ceiling = 1 / sum(q*q / np.bincount(y))
    original_ess = 1 / (p @ p)
    np.testing.assert_allclose(original_ess / ceiling, .43, atol=target_tolerance, rtol=0)
    original_groups = np.bincount(g, weights=p)
    vectors = dict(p=p, img_ids=train.img_id.to_numpy(), group_id=g, y_train=y)
    rows = []
    for arm, seed in [("A", 0)] + [(arm, seed) for arm in ("B", "C") for seed in SEEDS]:
        order = np.arange(n)
        strata = g if arm == "B" else y
        if arm != "A":
            rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(
                [rng_key, {"B": 1, "C": 2}[arm], seed])))
            for label in np.unique(strata):
                idx = np.flatnonzero(strata == label)
                order[idx] = rng.permutation(idx)
            vectors[f"{arm}{seed}"] = order
        v = p[order]
        for label in np.unique(strata):
            mask = strata == label
            np.testing.assert_array_equal(np.sort(v[mask]), np.sort(p[mask]))
        occupancy = -np.expm1(n * np.log1p(-v))
        groups = np.bincount(g, weights=v)
        within = between = 0.
        for label in np.unique(y):
            mask = y == label
            ids, inverse, counts = np.unique(g[mask], return_inverse=True, return_counts=True)
            r, rg = v[mask]/q[label], groups[ids]/q[label]
            pi = counts / mask.sum()
            between += q[label] * np.sum((rg-pi)**2/pi)
            within += q[label] * mask.sum() * np.sum((r-rg[inverse]/counts[inverse])**2)
        expected = -np.expm1(n*np.log1p(-p))
        np.testing.assert_allclose(occupancy.sum(), expected.sum(), atol=1e-10, rtol=0)
        if arm == "B":
            np.testing.assert_allclose(np.bincount(g, weights=occupancy), np.bincount(g, weights=expected),
                                       atol=1e-10, rtol=0)
            np.testing.assert_allclose(groups, original_groups, atol=1e-12, rtol=0)
            np.testing.assert_allclose([between, within], [rows[0]["between"], rows[0]["within"]], atol=1e-12)
        ess = 1/(v @ v)
        np.testing.assert_allclose(ess, original_ess, atol=1e-10, rtol=0)
        rows.append(dict(arm=arm, seed=seed or "all", ess=ess, relative_ess=ess/ceiling,
                         expected_images=occupancy.sum(), conflict_mass_pct=100*v[conflict].sum(),
                         group_tv_pp=50*np.abs(groups-original_groups).sum(), image_tv_pp=50*np.abs(v-p).sum(),
                         fraction_changed=np.mean(v != p), changed_mass=v[v != p].sum(),
                         between=between, within=within, cref=1/(1+between+within),
                         vector_sha256=sha(v.astype("<f8").tobytes())))
    np.savez_compressed(folder / "assignments.npz", **vectors)
    pd.DataFrame(rows).to_csv(folder / "cpu_allocation.csv", index=False)


def sampler_test(folder):
    # Exercise the archived worker through construction of the real training DataLoader.
    sys.path[:0] = [str(folder / "scripts"), str(folder)]
    import run as runner
    worker = runner.e1.worker
    assert callable(runner.e1.evaluate_checkpoints)

    class Checked(Exception):
        pass

    class ImageFreeDataset:
        mode = "audit"
        def __init__(self, paths, *args, **kwargs):
            self.count = len(paths)
        def __len__(self):
            return self.count

    manifest = folder / "b2_manifest.csv"
    with TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for arm, seed in [(a, s) for a in ("B", "C") for s in SEEDS] + [("A", 1)]:
            values = runner.cache_for("B" if arm == "A" else arm, seed, manifest)
            if arm == "A":
                values.update(order=np.arange(5400), p=values["original_p"], arm="A")
            cache = tmp / "scores.pt"
            torch.save(values, cache)
            def inspect(dataset, **kwargs):
                loader = torch.utils.data.DataLoader(dataset, **kwargs)
                sampler = loader.sampler
                assert isinstance(sampler, torch.utils.data.WeightedRandomSampler)
                assert sampler.replacement and sampler.num_samples == len(dataset) == 5400
                actual = sampler.weights.numpy()
                np.testing.assert_allclose(actual/actual.sum(), values["p"], atol=1e-15, rtol=1e-10)
                assert len(list(iter(sampler))) == 5400
                raise Checked
            args = runner.worker_args(tmp / f"{arm}{seed}", seed, manifest, cache, "cpu-audit")
            with patch.object(sys, "argv", ["worker", *args]), patch.object(worker, "DataLoader", inspect), \
                    patch.object(worker, "AdaptiveRamDataset", ImageFreeDataset), \
                    patch.object(torch.cuda, "is_available", return_value=False):
                try:
                    worker.main()
                except Checked:
                    continue
                raise RuntimeError("Worker did not reach its training DataLoader")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        metadata = source_bundle(folder)
        frame = read_csv(folder / "b2_manifest.csv")
        p = historical(folder, frame)
        vector_audit(folder, frame[frame.split_name == "train"], p)
        sampler_test(folder)
        hashes = {f.relative_to(folder).as_posix(): sha(f.read_bytes()) for f in sorted(folder.rglob("*"))
                  if f.is_file() and "__pycache__" not in f.parts}
        (folder / "bundle_hashes.json").write_text(json.dumps(hashes, indent=2), encoding="utf8")
        archive = io.BytesIO()
        with ZipFile(archive, "w", ZIP_DEFLATED) as z:
            for name in [*hashes, "bundle_hashes.json"]:
                z.write(folder / name, name)
        payload = archive.getvalue()
        for name in ("assignments.npz", "historical_A.csv", "cpu_allocation.csv", "bundle_hashes.json"):
            (OUT / name).write_bytes((folder / name).read_bytes())
        title = """# POTER trên NICO++ B2 · 6 lượt huấn luyện

Gắn dataset ảnh NICO++ Track-1 hoặc ZIP chứa ảnh. Cell đầu kiểm tra đủ 7.920 đường dẫn B2 và có thể chạy trên CPU. Khi hiện **B2 input OK**, chọn T4 ×2, bật Internet nếu cần tải trọng số ImageNet và bấm **Run All**. Để phục hồi sau khi ngắt phiên, gắn output chứa `B2_ABC_resume` cùng input ảnh.

**Dự đoán trước khi chạy.** Giả thuyết chính là A (POTER gốc) có WGA trung bình cao hơn C (xáo trong lớp). C giảm xác suất lấy mẫu nhóm xung đột từ 24,46% xuống 17,62% ở cùng ESS. Kết quả phụ A–B kiểm tra việc chọn ảnh bên trong nhóm, nơi B giữ nguyên xác suất của từng nhóm. Chiều và độ lớn của A–B còn mở.

Mốc A theo seed 1/2/3 là **62 / 60 / 62% WGA**. Đọc A–C theo từng cặp seed, sau đó xem Worst-4. Chênh lệch trung bình dương nhưng đổi dấu giữa các seed là bằng chứng yếu hơn. Báo cả trường hợp C thắng hoặc kết quả chưa rõ.

Kết thúc sáu lượt, tải `/kaggle/working/NICO_B2_ABC_results.zip`. Bảng cuối hiển thị chênh lệch bằng điểm phần trăm."""
        bootstrap = f"""import base64, hashlib, io, json, pathlib, subprocess, sys, zipfile
src = pathlib.Path('/kaggle/temp/b2_abc_source')
src.mkdir(parents=True, exist_ok=True)
payload = base64.b64decode('{base64.b64encode(payload).decode()}')
assert hashlib.sha256(payload).hexdigest() == '{sha(payload)}'
with zipfile.ZipFile(io.BytesIO(payload)) as bundle:
    bundle.extractall(src)
for name, expected in json.loads((src/'bundle_hashes.json').read_text()).items():
    assert hashlib.sha256((src/name).read_bytes()).hexdigest() == expected, name
"""
        helper = (HERE.parent / "kaggle_inputs.py").read_text("utf8")
        bootstrap += (HERE / "check_input.py").read_text("utf8").replace(
            "from kaggle_inputs import input_files", helper) + """
import csv
with (src/'b2_manifest.csv').open(newline='') as manifest:
    paths = [row['img_path'] for row in csv.DictReader(manifest)]
root = prepare_input(pathlib.Path('/kaggle/input'), pathlib.Path('/kaggle/temp/b2_abc/images'), paths)
print(f'B2 input OK: {len(paths)} images at {root.resolve()}', flush=True)
"""
        train = "subprocess.run([sys.executable, '-u', str(src/'scripts/run.py')], check=True)"
        ast.parse(bootstrap)
        preview = """import pandas as pd
from IPython.display import display
results_dir = pathlib.Path('/kaggle/working/B2_ABC')
display(pd.read_csv(results_dir/'test_results.csv')[['arm','seed','test_wga','worst4','test_avg']].sort_values(['arm','seed']))
display(pd.read_csv(results_dir/'paired_results.csv')[['contrast','seed','test_wga','worst4','test_avg']].round(2))
"""
        ast.parse(preview)
        cells = [dict(cell_type="markdown", metadata={}, source=title.splitlines(True)),
                 dict(cell_type="code", metadata={}, outputs=[], execution_count=None,
                      source=bootstrap.splitlines(True)),
                 dict(cell_type="code", metadata={}, outputs=[], execution_count=None,
                      source=[train]),
                 dict(cell_type="code", metadata={}, outputs=[], execution_count=None,
                      source=preview.splitlines(True))]
        dest = ROOT / "notebooks/OTDiag_B2_ABC_6runs.ipynb"
        dest.write_text(json.dumps(dict(nbformat=4, nbformat_minor=4, metadata=metadata, cells=cells),
                                   indent=1, ensure_ascii=False), encoding="utf8")
        print("PASS: historical A x3; six permutations; seven sampler checks;", dest)

        recovery_title = """# Khôi phục kết quả NICO++ B2 từ checkpoint

Gắn input ảnh Track1 đã chạy thành công và output của phiên cũ có thư mục `B2_ABC_resume` với sáu checkpoint `best_validation.pt`. Chọn GPU rồi Run All. Notebook chỉ chạy inference trên test, ghép kết quả với A và xuất `/kaggle/working/NICO_B2_ABC_results.zip`. Nếu Kaggle chỉ còn log thì thiếu trọng số mô hình để chấm lại."""
        recover = [dict(cells[0], source=recovery_title.splitlines(True)), cells[1],
                   dict(cells[2], source=[train.replace("], check=True)", ", '--evaluate-only'], check=True)")]),
                   cells[3]]
        for cell in recover[1:]:
            ast.parse("".join(cell["source"]))
        dest = ROOT / "notebooks/OTDiag_B2_ABC_recover_results.ipynb"
        dest.write_text(json.dumps(dict(nbformat=4, nbformat_minor=4, metadata=metadata, cells=recover),
                                   indent=1, ensure_ascii=False), encoding="utf8")


if __name__ == "__main__":
    main()
