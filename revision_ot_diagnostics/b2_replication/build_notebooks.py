"""Build two self-contained Kaggle notebooks from the verified B2 evidence."""
import argparse
import ast
import base64
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
DIAGNOSTICS = HERE.parent
NOTEBOOKS = DIAGNOSTICS.parent / "notebooks"
RELEASE = DIAGNOSTICS / "incoming_zips/NICO_B2_ABC_results.zip"
SEEDS = tuple(range(41001, 41006))
FILES = (
    "b2_manifest.csv", "b2_ot_scores.npz", "e1_protocol.json", "epoch_recovery.py", "ot_reweight.py",
    "scripts/assignment.py", "scripts/fast_matrix_c_hard_worker.py", "scripts/fast_nicopp_facts_worker.py",
    "scripts/nico_b2_experiment.py", "scripts/run.py",
)
STAGES = {
    "P0": ("FastDRO", "Fast-DRO (rho = 0,50)", "A có WGA cao hơn C qua các seed mới không?"),
    "P1": ("CE", "cross-entropy thường (rho = 0)", "Hiệu ứng A–B có xuất hiện khi bỏ Fast-DRO không?"),
}


def locked_assignments(manifest, historical, stage):
    frame = pd.read_csv(BytesIO(manifest))
    assert len(frame) == 7920 and frame.img_id.is_unique and frame.img_path.is_unique
    train = frame.loc[frame.split_name == "train"]
    with np.load(BytesIO(historical), allow_pickle=False) as saved:
        vectors = {field: saved[field] for field in ("p", "img_ids", "group_id", "y_train")}
    np.testing.assert_array_equal(vectors["img_ids"], train.img_id)
    np.testing.assert_array_equal(vectors["group_id"], train.group_id)
    np.testing.assert_array_equal(vectors["y_train"], train.y)
    p = vectors["p"]
    assert len(p) == 5400 and np.isfinite(p).all() and min(p) >= 0
    class_mass = np.bincount(vectors["y_train"], weights=p)
    np.testing.assert_allclose(class_mass, np.full(6, 1 / 6), atol=1e-12, rtol=0)
    ceiling = 1 / np.sum(class_mass**2 / np.bincount(vectors["y_train"]))
    ess = 1 / (p @ p)
    np.testing.assert_allclose(ess / ceiling, 0.43, atol=1e-9, rtol=0)
    g = vectors["group_id"]
    identity = np.arange(len(p))
    group_strata = [np.flatnonzero(g == label) for label in np.unique(g)]
    y = vectors["y_train"]
    class_strata = [np.flatnonzero(y == label) for label in np.unique(y)]
    group_mass = np.bincount(g, weights=p)
    expected = np.bincount(g, weights=-np.expm1(len(p) * np.log1p(-p)))
    rows = []
    for seed in SEEDS:
        orders = {"A": identity}
        controls = [("B", group_strata, [20261210, seed])]
        if stage == "P0":
            controls.append(("C", class_strata, [20261210, seed, 2]))
        for arm, strata, rng_parts in controls:
            order = identity.copy()
            rng = np.random.default_rng(np.random.SeedSequence(rng_parts))
            for indices in strata:
                order[indices] = rng.permutation(indices)
            np.testing.assert_array_equal(np.sort(order), identity)
            np.testing.assert_array_equal(y[order], y)
            orders[arm] = order

        for arm, order in orders.items():
            probabilities = p[order]
            mass_by_group = np.bincount(g, weights=probabilities)
            coverage = np.bincount(g, weights=-np.expm1(len(p) * np.log1p(-probabilities)))
            np.testing.assert_allclose(1 / (probabilities @ probabilities), ess, atol=1e-10, rtol=0)
            np.testing.assert_allclose(np.bincount(y, weights=probabilities), class_mass, atol=1e-12, rtol=0)
            np.testing.assert_allclose(coverage.sum(), expected.sum(), atol=1e-10, rtol=0)
            if arm == "B":
                np.testing.assert_array_equal(g[order], g)
                np.testing.assert_allclose(mass_by_group, group_mass, atol=1e-12, rtol=0)
                np.testing.assert_allclose(coverage, expected, atol=1e-10, rtol=0)
            vectors[f"{arm}{seed}"] = order
            rows.append(dict(
                arm=arm, seed=seed, ess=ess, relative_ess=ess / ceiling, expected_images=expected.sum(),
                fraction_changed=(probabilities != p).mean(),
                group_tv_pp=50 * np.abs(mass_by_group - group_mass).sum(),
                vector_sha256=sha256(probabilities.astype("<f8").tobytes()).hexdigest(),
            ))
    target = BytesIO()
    np.savez_compressed(target, **vectors)
    return target.getvalue(), pd.DataFrame(rows).to_csv(index=False).encode()


def make_bundle(stage):
    with ZipFile(RELEASE) as source:
        known = json.loads(source.read("bundle/bundle_hashes.json"))
        frozen = {name: source.read(f"bundle/{name}") for name in (*FILES, "assignments.npz")}
    for name, contents in frozen.items():
        if sha256(contents).hexdigest() != known[name]:
            raise ValueError(f"Archived B2 bundle hash mismatch: {name}")
    assignments, audit = locked_assignments(frozen["b2_manifest.csv"], frozen["assignments.npz"], stage)
    # The archived worker's assignment hook consumes the original locked vector
    # and the seeded permutation. Bypass the solver in these replication fits.
    name = "scripts/fast_nicopp_facts_worker.py"
    worker = frozen[name].decode().replace("\r\n", "\n")
    anchor = '        if args.ref_distance_ess_tau is not None:\n'
    if worker.count(anchor) != 1:
        raise ValueError("Archived worker no longer has the expected sampler branch")
    worker = worker.replace(
        anchor, '        if "original_p" in cache:\n'
                '            w = cache["original_p"] * len(y_tr)\n'
                '            auto_diag = None\n'
                '        elif args.ref_distance_ess_tau is not None:\n',
    )
    ast.parse(worker)
    protocol = dict(dataset="NICO++ B2", stage=stage, seeds=SEEDS, permutation_rng_key=20261210)
    if stage == "P0":
        protocol.update(
            arms={"A": "original", "B": "within_group", "C": "within_class"},
            permutation_seed_parts={"B": [20261210, "seed"], "C": [20261210, "seed", 2]},
            loss="fast_dro_rho_0.50", primary_contrast="A-C test WGA",
            secondary_contrast="A-B test WGA", exploratory_contrast="B-C test WGA",
            test_policy="evaluate after all 15 validation-selected fits",
        )
    else:
        protocol.update(
            arms={"A": "original", "B": "within_group"},
            permutation_seed_parts={"B": [20261210, "seed"]},
            loss="mean_cross_entropy", primary_contrast="A-B test WGA",
            test_policy="evaluate after all 10 validation-selected fits",
        )
    frozen.update({
        name: worker.encode(), "assignments.npz": assignments, "cpu_allocation.csv": audit,
        "scripts/replication.py": (HERE / "replication.py").read_bytes(),
        "scripts/check_input.py": (DIAGNOSTICS / "b2_assignment/check_input.py").read_bytes(),
        "scripts/kaggle_inputs.py": (DIAGNOSTICS / "kaggle_inputs.py").read_bytes(),
        "replication_protocol.json": (json.dumps(protocol, indent=2) + "\n").encode(),
    })
    frozen["bundle_hashes.json"] = json.dumps(
        {name: sha256(data).hexdigest() for name, data in sorted(frozen.items())}, indent=2,
    ).encode()
    target = BytesIO()
    with ZipFile(target, "w", ZIP_DEFLATED) as archive:
        for name, contents in sorted(frozen.items()):
            archive.writestr(ZipInfo(name), contents, compress_type=ZIP_DEFLATED)
    return target.getvalue()


def write_notebook(stage, payload):
    suffix, loss, question = STAGES[stage]
    filename_tag = f"B2_{stage}_{suffix}"
    tag = "B2_P0_ABC_FastDRO" if stage == "P0" else filename_tag
    jobs = "15 lượt mới, 5 bộ A/B/C" if stage == "P0" else "10 lượt mới, 5 cặp A/B"
    timing = "5–6 giờ" if stage == "P0" else "3 giờ 10–3 giờ 50 phút"
    comparisons = (
        "C hoán vị trong từng lớp. A–C là đối chiếu chính, A–B là đối chiếu phụ và B–C là thăm dò."
        if stage == "P0" else "A–B là đối chiếu chính."
    )
    title = f"""# NICO++ B2 · {stage} · {loss}

**{jobs}, seed 41001–41005.** {question}
A dùng vector Global Matched gốc, B hoán vị trong từng nhóm lớp–bối cảnh.
{comparisons}
P0 và P1 dùng cùng vector A/B cho từng seed. Mỗi notebook chạy độc lập.

1. Gắn **Track1** đã dùng cho B2 hoặc ZIP **NICO_B2_7920_images.zip** qua Add Input.
2. Chọn accelerator **GPU T4 x2** và bật Internet để tải trọng số ResNet-50 ImageNet-1K V1 nếu chưa có cache.
3. **Run All**. Cell đầu phải báo **B2 input OK: 7920 images**. Cell huấn luyện dùng một GPU cho mỗi tiến trình. Dự trù khoảng **{timing} train** từ log B2, cộng khởi tạo, chấm và xuất kết quả.

Tải **/kaggle/working/NICO_{tag}_results.zip** khi hoàn tất. Để tiếp tục sau gián đoạn, lưu và gắn lại output có thư mục **{tag}_resume** cùng input ảnh. Notebook dùng lại lượt hoàn tất và tiếp tục lượt đang dở từ checkpoint đã lưu.
"""
    bootstrap = f"""import base64, csv, hashlib, io, json, pathlib, subprocess, sys, zipfile

src = pathlib.Path('/kaggle/temp/{tag}_source')
src.mkdir(parents=True, exist_ok=True)
payload = base64.b64decode('{base64.b64encode(payload).decode()}')
assert hashlib.sha256(payload).hexdigest() == '{sha256(payload).hexdigest()}'
with zipfile.ZipFile(io.BytesIO(payload)) as archive:
    archive.extractall(src)
for name, expected in json.loads((src / 'bundle_hashes.json').read_text()).items():
    assert hashlib.sha256((src / name).read_bytes()).hexdigest() == expected, name

sys.path.insert(0, str(src / 'scripts'))
from check_input import prepare_input
with (src / 'b2_manifest.csv').open(newline='') as manifest:
    paths = [row['img_path'] for row in csv.DictReader(manifest)]
images = prepare_input(pathlib.Path('/kaggle/input'), pathlib.Path('/kaggle/temp/b2_replication_images'), paths)
print(f'B2 input OK: {{len(paths)}} images at {{images.resolve()}}', flush=True)
"""
    train = f"""subprocess.run(
    [sys.executable, '-u', str(src / 'scripts/replication.py'), '--stage', '{stage}', '--images', str(images)],
    check=True,
)
"""
    preview = f"""import pandas as pd
from IPython.display import display

results = pathlib.Path('/kaggle/working/{tag}')
display(pd.read_csv(results / 'test_results.csv').sort_values(['seed', 'arm']).round(3))
print('Chênh lệch ghép cặp theo seed, điểm phần trăm')
display(pd.read_csv(results / 'paired_results.csv').round(3))
display(pd.read_csv(results / 'paired_summary.csv').round(3))
"""
    cells = [dict(cell_type="markdown", metadata={}, source=title.splitlines(True))]
    for code in (bootstrap, train, preview):
        ast.parse(code)
        cells.append(dict(cell_type="code", metadata={}, execution_count=None, outputs=[],
                          source=code.splitlines(True)))
    metadata = json.loads((NOTEBOOKS / "OTDiag_B2_ABC_6runs.ipynb").read_text(encoding="utf-8"))["metadata"]
    path = NOTEBOOKS / f"OTDiag_{filename_tag}_2xT4.ipynb"
    path.write_text(json.dumps(dict(nbformat=4, nbformat_minor=4, metadata=metadata, cells=cells),
                               indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=STAGES, help="Only rebuild this notebook")
    args = parser.parse_args()
    for stage in (args.stage,) if args.stage else STAGES:
        write_notebook(stage, make_bundle(stage))
