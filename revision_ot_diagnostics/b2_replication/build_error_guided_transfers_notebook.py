"""Build a self-contained Kaggle notebook for the locked B2 autumn/water experiment."""
import ast
import base64
from hashlib import sha256
from io import BytesIO
import json
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np
import pandas as pd

from build_notebooks import DIAGNOSTICS, HERE, NOTEBOOKS, make_bundle
from error_guided_transfers import ARMS, CONTEXT_METRICS, CONTEXTS, METRICS, NAME, PRIMARY, SEEDS


EVIDENCE = DIAGNOSTICS / "evidence/b2_replication/p0_p1_comparison"
DONORS = {"autumn": (8682, 8683), "water": (8670, 8669)}
TARGETS = {"autumn": (8675, 8679), "water": (8662, 8661)}
CONTROL_POOLS = {"autumn": (8674, 8677, 8684, 8678), "water": (8665, 8663, 8664, 8671)}
RANDOM_KEY = 20261213
DRAW_TRANSFER = 2
NEAREST = 3


def locked_transfers(files):
    with np.load(BytesIO(files["assignments.npz"]), allow_pickle=False) as data:
        locked = {key: data[key] for key in ("p", "img_ids", "group_id", "y_train")}
    frame = pd.read_csv(BytesIO(files["b2_manifest.csv"])).query("split_name == 'train'").reset_index(drop=True)
    np.testing.assert_array_equal(frame.img_id, locked["img_ids"])
    np.testing.assert_array_equal(frame.group_id, locked["group_id"])
    evidence = pd.read_csv(EVIDENCE / "airways_autumn_water_checkpoint_scoring.csv").set_index("img_id")
    index_by_id = pd.Series(frame.index, index=frame.img_id)
    p = locked["p"]
    n = len(p)
    amount = DRAW_TRANSFER / n
    group_mass = np.bincount(frame.group_id, weights=p)

    for context in CONTEXTS:
        ids = [*DONORS[context], *TARGETS[context], *CONTROL_POOLS[context]]
        if len(set(ids)) != len(ids) or 8676 in ids:
            raise ValueError(f"Overlapping or excluded image in {context}")
        rows = index_by_id.loc[ids]
        if not (frame.loc[rows, "class_name"].eq("airways") & frame.loc[rows, "context_name"].eq(context)).all():
            raise ValueError(f"Incorrect group assignment for {context}")
        np.testing.assert_allclose(n * p[rows], evidence.loc[ids, "expected_draws_per_epoch"], atol=1e-10)
        if not (evidence.loc[list(DONORS[context]), "wrong_seeds"].eq(0).all()
                and evidence.loc[list(TARGETS[context]), "wrong_seeds"].eq(5).all()
                and (n * p[index_by_id.loc[list(TARGETS[context])]] < 1).all()
                and evidence.loc[list(CONTROL_POOLS[context]), "bottom_half_sampling"].all()):
            raise ValueError(f"The locked candidate choices do not match the CPU audit for {context}")

    audit = []
    for seed in SEEDS:
        rng = np.random.default_rng(np.random.SeedSequence([RANDOM_KEY, seed]))
        for arm in ARMS:
            q = p.copy()
            fit_rows = []
            for context in CONTEXTS:
                available = list(CONTROL_POOLS[context])
                for donor, target in zip(DONORS[context], TARGETS[context]):
                    i, j = index_by_id.loc[[donor, target]]
                    recipient = target
                    if arm == ARMS[1]:
                        nearest = sorted(available, key=lambda v: (abs(np.log(p[index_by_id[v]] / p[j])), v))[:NEAREST]
                        recipient = int(rng.choice(nearest))
                        available.remove(recipient)
                        j = index_by_id[recipient]
                    q[i] -= amount
                    q[j] += amount
                    fit_rows.append(dict(arm=arm, seed=seed, context=context, donor_img_id=donor,
                                         recipient_img_id=recipient, matched_target_img_id=target,
                                         donor_draws_before=n*p[i], donor_draws_after=n*q[i],
                                         recipient_draws_before=n*p[j], recipient_draws_after=n*q[j],
                                         transferred_draws_per_epoch=DRAW_TRANSFER))
            if not np.isfinite(q).all() or np.any(q <= 0) or np.count_nonzero(q != p) != 8:
                raise ValueError(f"Invalid weight transfer for {arm}, seed {seed}")
            np.testing.assert_allclose(np.bincount(frame.group_id, weights=q), group_mass, rtol=0.0, atol=1e-12)
            locked[f"{arm}_{seed}"] = q
            audit.extend(dict(row, global_ess=1/(q @ q)) for row in fit_rows)
    output = BytesIO()
    np.savez_compressed(output, **locked)
    return output.getvalue(), pd.DataFrame(audit).to_csv(index=False).encode()


def audited_baselines():
    runs = pd.read_csv(EVIDENCE / "run_metrics.csv").query("arm == 'A'").copy()
    groups = pd.read_csv(EVIDENCE / "group_metrics.csv").query("arm == 'A' and class_name == 'airways'")
    groups = groups.pivot(index=["stage", "seed"], columns="context_name", values="test_accuracy")
    context = groups.loc[:, list(CONTEXTS)].set_axis(CONTEXT_METRICS, axis=1)
    context[PRIMARY] = context.mean(axis=1)
    runs = runs.merge(context.reset_index(), on=["stage", "seed"], validate="one_to_one")
    if set(zip(runs.stage, runs.seed)) != {(stage, seed) for stage in ("P0", "P1") for seed in SEEDS}:
        raise ValueError("Original sampler baselines missing or use different seeds")
    runs["arm"] = runs.stage.map({"P0": "original_fast_dro", "P1": "original_mean_ce"})
    runs = runs.rename(columns={"wga": "test_wga", "overall": "test_avg"})
    return runs[["arm", "seed", *METRICS]].to_csv(index=False).encode()


def bundle():
    with ZipFile(BytesIO(make_bundle("P1"))) as archive:
        files = {n: archive.read(n) for n in archive.namelist() if n not in ("bundle_hashes.json", "cpu_allocation.csv")}
    files["assignments.npz"], files["transfer_plan.csv"] = locked_transfers(files)
    files["scripts/error_guided_transfers.py"] = (HERE / "error_guided_transfers.py").read_bytes()
    files["audited_baselines.csv"] = audited_baselines()
    files["replication_protocol.json"] = (json.dumps(dict(
        dataset="NICO++ B2", class_name="airways", contexts=CONTEXTS, seeds=SEEDS, arms=ARMS,
        donors=DONORS, targets=TARGETS, control_pools=CONTROL_POOLS, excluded_image=8676,
        draws_transferred_per_recipient=DRAW_TRANSFER, nearest_control_count=NEAREST, random_key=RANDOM_KEY,
        loss="mean_cross_entropy", primary_metric=PRIMARY, confirmatory=False,
        test_policy="evaluate after ten validation-selected fits", historical_baseline_fits=10,
    ), indent=2) + "\n").encode()
    # Adapt the archived assignment hook only inside this bundle. The worker still
    # normalizes sampler weights and uses the same training and evaluation code.
    path = "scripts/assignment.py"
    original = files[path].decode()
    anchor = "def assigned_weights(weights, cache, frame):\n"
    original = original.replace("\r\n", "\n")
    if original.count(anchor) != 1:
        raise ValueError("Unexpected B2 assignment hook")
    hook = """    if cache.get('fixed_probability_transfer'):
        np.testing.assert_array_equal(cache['img_ids'], frame.img_id)
        np.testing.assert_array_equal(cache['group_id'], frame.group_id)
        p = cache['original_p']
        q = cache['p']
        np.testing.assert_allclose(weights / weights.sum(), p, rtol=1e-10, atol=1e-15)
        if q.shape != p.shape or not np.isfinite(q).all() or (q <= 0).any():
            raise ValueError('Invalid sampler probability transfer')
        np.testing.assert_allclose(np.bincount(cache['group_id'], weights=q),
                                   np.bincount(cache['group_id'], weights=p), rtol=0, atol=1e-12)
        return q * len(q)
"""
    assignment = original.replace(anchor, anchor + hook)
    ast.parse(assignment)
    files[path] = assignment.encode()
    files["bundle_hashes.json"] = json.dumps({n: sha256(data).hexdigest() for n, data in files.items()}, indent=2).encode()
    output = BytesIO()
    with ZipFile(output, "w", ZIP_DEFLATED) as archive:
        for n, data in sorted(files.items()):
            archive.writestr(ZipInfo(n), data, compress_type=ZIP_DEFLATED)
    return output.getvalue()


def main():
    base = json.loads((NOTEBOOKS / "OTDiag_B2_P1_CE_2xT4.ipynb").read_text(encoding="utf-8"))
    original = "".join(base["cells"][1]["source"])
    start, marker, rest = original.partition("payload = base64.b64decode(")
    if not marker or not rest.startswith("'") or not rest.splitlines()[1].startswith("assert hashlib.sha256(payload)"):
        raise ValueError("Unexpected B2 input bootstrap")
    tail = rest.split("\n", 2)[2]
    data = bundle()
    bootstrap = (start.replace("B2_P1_CE_source", f"{NAME}_source")
                 + f"payload = base64.b64decode('{base64.b64encode(data).decode()}')\n"
                 + f"assert hashlib.sha256(payload).hexdigest() == '{sha256(data).hexdigest()}'\n" + tail)
    train = """subprocess.run(
    [sys.executable, '-u', str(src / 'scripts/error_guided_transfers.py'), '--images', str(images)],
    check=True,
)
"""
    preview = f"""import pandas as pd
from IPython.display import display

results = pathlib.Path('/kaggle/working/{NAME}')
names = {{'repeated_errors': 'Chuyển theo lỗi lặp lại + cross-entropy lấy trung bình',
         'matched_random': 'Chuyển ngẫu nhiên cùng mức + cross-entropy lấy trung bình',
         'original_mean_ce': 'POTER giữ nguyên + cross-entropy lấy trung bình',
         'original_fast_dro': 'POTER giữ nguyên + Fast-DRO'}}
fits = pd.read_csv(results / 'comparison_all_fits.csv')
fits['arm'] = fits.arm.map(names)
display(fits.groupby('arm')[{METRICS!r}].mean().round(3))
paired = pd.read_csv(results / 'paired_summary.csv')
for column in ['left', 'right']:
    paired[column] = paired[column].map(names)
display(paired.round(3))
"""
    intro = f"""# NICO++ B2 · Chuyển trọng số sang ảnh airways hay bị nhận nhầm

**10 lượt train mới** với hai cách chọn ảnh nhận, mỗi cách dùng năm seed ghép cặp `41001–41005`. Cả hai dùng ResNet-50 ImageNet-1K V1, **cross-entropy lấy trung bình** và 100 epoch.

| Nhóm | Ảnh nhường | Ảnh nhận theo lỗi lặp lại |
|---|---|---|
| `airways/autumn` | `8682`, `8683` | `8675`, `8679` |
| `airways/water` | `8670`, `8669` | `8662`, `8661` |

Mỗi cặp chuyển xác suất tương đương **2 lượt rút kỳ vọng mỗi epoch** (2/5.400). Ảnh `8676` giữ nguyên trọng số. Nhánh **chuyển ngẫu nhiên cùng mức** dùng cùng ảnh nhường. Với mỗi ảnh nhận theo lỗi lặp lại, nhánh này chọn một ảnh khác trong ba ứng viên còn lại gần nhất về log xác suất rút gốc, trong danh sách ảnh đã rà của cùng nhóm. Mỗi ảnh chỉ nhận một lần trong một lượt. Tổng xác suất lấy mẫu từng nhóm giữ nguyên. ESS được tính và ghi cho từng lượt, có thể thay đổi nhẹ.

1. Gắn ảnh **Track1** như đợt B2 trước hoặc `NICO_B2_7920_images.zip`. Danh sách chuyển đã khóa sẵn và hai mốc cũ đã đóng gói. Input chạy chỉ cần ảnh, trọng số ImageNet-1K V1 tải qua Internet nếu chưa có cache.
2. Chọn **GPU T4 ×2** rồi **Run All**. Cell đầu xác nhận thấy đủ **7.920 ảnh**. Dự trù **3 giờ 10 phút–4 giờ** cho 10 lượt trên hai T4, dựa trên log **35–44 phút/lượt** và năm lượt mỗi GPU. Thời gian chờ cấp máy hoặc giải nén ảnh tùy phiên.
3. Tải **`/kaggle/working/NICO_{NAME}_results.zip`**. Để tiếp tục sau gián đoạn, gắn lại output có thư mục `{NAME}_resume` cùng input ảnh.

Đọc trước chênh lệch ghép theo seed giữa hai cách chuyển trên **accuracy trung bình của `airways/autumn` và `airways/water`**. Hai nhóm đã được chọn qua chẩn đoán trước đó, nên đây là phép thử thăm dò trên B2. Báo riêng từng nhóm, sáu nhóm `airways` và độ chính xác nhóm thấp nhất trên 36 nhóm. Checkpoint vẫn chọn theo validation. ZIP chứa `transfer_plan.csv`, `comparison_all_fits.csv`, `paired_results.csv`, `paired_summary.csv` và dự đoán của từng lượt mới.
"""
    cells = [dict(cell_type="markdown", metadata={}, source=intro.splitlines(True))]
    for code in (bootstrap, train, preview):
        ast.parse(code)
        cells.append(dict(cell_type="code", metadata={}, execution_count=None, outputs=[], source=code.splitlines(True)))
    notebook = dict(nbformat=4, nbformat_minor=4, metadata=base["metadata"], cells=cells)
    path = NOTEBOOKS / "OTDiag_B2_POTER_airways_transfers_CE_2xT4.ipynb"
    path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(path)


if __name__ == "__main__":
    main()
