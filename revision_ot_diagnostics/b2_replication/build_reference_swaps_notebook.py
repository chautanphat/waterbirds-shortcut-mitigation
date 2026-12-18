"""Embed the reference-scored sampler experiment and audited comparators in a Kaggle notebook."""
import ast
import base64
from hashlib import sha256
from io import BytesIO
import json
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import pandas as pd

from build_notebooks import DIAGNOSTICS, HERE, NOTEBOOKS, make_bundle
from reference_swaps import NAME, SEEDS, SWAPS


def audited_baselines():
    evidence = DIAGNOSTICS / "evidence/b2_replication/p0_p1_comparison"
    runs = pd.read_csv(evidence / "run_metrics.csv").query("arm == 'A'").copy()
    group = pd.read_csv(evidence / "group_metrics.csv").query(
        "arm == 'A' and class_name == 'airways' and context_name == 'outdoor'")
    runs = runs.merge(group[["stage", "seed", "test_accuracy"]], on=["stage", "seed"], validate="one_to_one")
    if len(runs) != 10 or runs.groupby("stage").seed.nunique().to_dict() != {"P0": 5, "P1": 5}:
        raise ValueError("Expected ten audited original-sampler comparators")
    runs["arm"] = runs.stage.map({"P0": "original_fast_dro", "P1": "original_mean_ce"})
    runs = runs.rename(columns={"wga": "test_wga", "overall": "test_avg", "test_accuracy": "airways_outdoor_accuracy"})
    return runs[["arm", "seed", "test_wga", "worst4", "test_avg", "airways_accuracy",
                 "airways_outdoor_accuracy"]].to_csv(index=False).encode()


def bundle():
    with ZipFile(BytesIO(make_bundle("P1"))) as base:
        files = {name: base.read(name) for name in base.namelist() if name != "bundle_hashes.json"}
    files["scripts/reference_swaps.py"] = (HERE / "reference_swaps.py").read_bytes()
    files["audited_baselines.csv"] = audited_baselines()
    files["replication_protocol.json"] = (json.dumps(dict(
        dataset="NICO++ B2", treatment_group="airways/outdoor", seeds=SEEDS,
        arms={"reference_score": "fixed reference margin weight swap", "matched_random": "matched random weight swap"},
        swaps_per_fit=SWAPS, loss="mean_cross_entropy", reference_split="val_ref conflicting groups only",
        primary_metric="mean accuracy across the six airways groups",
        secondary_metric="minimum accuracy across all 36 groups",
        test_policy="evaluate after ten validation-selected fits", historical_baseline_fits=10,
    ), indent=2) + "\n").encode()
    files["bundle_hashes.json"] = json.dumps({name: sha256(data).hexdigest() for name, data in files.items()},
                                             indent=2).encode()
    destination = BytesIO()
    with ZipFile(destination, "w", ZIP_DEFLATED) as archive:
        for name, data in sorted(files.items()):
            archive.writestr(ZipInfo(name), data, compress_type=ZIP_DEFLATED)
    return destination.getvalue()


def main():
    base = json.loads((NOTEBOOKS / "OTDiag_B2_P1_CE_2xT4.ipynb").read_text(encoding="utf-8"))
    old = "".join(base["cells"][1]["source"])
    start, marker, rest = old.partition("payload = base64.b64decode(")
    if not marker or not rest.startswith("'") or "assert hashlib.sha256(payload)" not in rest:
        raise ValueError("Unexpected B2 image bootstrap")
    _, tail = rest.split("\n", 1)
    _, tail = tail.split("\n", 1)
    payload = bundle()
    bootstrap = (start.replace("B2_P1_CE_source", f"{NAME}_source")
                 + f"payload = base64.b64decode('{base64.b64encode(payload).decode()}')\n"
                 + f"assert hashlib.sha256(payload).hexdigest() == '{sha256(payload).hexdigest()}'\n" + tail)
    train = """subprocess.run(
    [sys.executable, '-u', str(src / 'scripts/reference_swaps.py'), '--images', str(images)],
    check=True,
)
"""
    preview = f"""import pandas as pd
from IPython.display import display

results = pathlib.Path('/kaggle/working/{NAME}')
names = {{'reference_score': 'Chuyển theo điểm tham chiếu + cross-entropy lấy trung bình',
         'matched_random': 'Chuyển ngẫu nhiên có ghép xác suất + cross-entropy lấy trung bình',
         'original_mean_ce': 'POTER giữ nguyên trọng số + cross-entropy lấy trung bình',
         'original_fast_dro': 'POTER giữ nguyên trọng số + Fast-DRO'}}
fits = pd.read_csv(results / 'comparison_all_fits.csv')
fits['arm'] = fits.arm.map(names)
display(fits.groupby('arm')[['airways_accuracy','airways_outdoor_accuracy','test_wga','worst4','test_avg']].mean().round(3))
paired = pd.read_csv(results / 'paired_summary.csv')
for column in ['left', 'right']:
    paired[column] = paired[column].map(names)
display(paired.round(3))
"""
    intro = f"""# NICO++ B2 · Chuyển trọng số POTER theo điểm tham chiếu và ngẫu nhiên

**10 lượt train mới**, gồm hai cách chuyển trọng số × năm seed `41001–41005`. Cả hai train 100 epoch từ ResNet-50 ImageNet-1K V1 bằng **cross-entropy lấy trung bình**. Các mốc POTER giữ nguyên trọng số với hai cách gộp loss đã có sẵn trong notebook dưới dạng bảng kết quả từng seed.

- **Chuyển theo điểm tham chiếu.** Hoán đổi trọng số của {SWAPS} cặp ảnh trong `airways/outdoor`. Ảnh cho trọng số thuộc 20% ảnh được POTER rút nhiều nhất và có điểm tham chiếu thấp trong nhóm này. Ảnh nhận có điểm tham chiếu cao trong 80% còn lại. Điểm là cosine trung bình với năm láng giềng `val_ref` gần nhất cùng lớp trừ đi điểm cao nhất của một lớp khác. Dùng đặc trưng ResNet-50 cố định, chỉ đọc ảnh của nhóm train mục tiêu và 300 ảnh tham chiếu thuộc các nhóm xung đột.
- **Chuyển ngẫu nhiên có ghép xác suất lấy mẫu.** Dùng cùng ảnh cho. Với mỗi ảnh nhận của cách theo tham chiếu, bốc một ảnh khác trong năm ứng viên có xác suất POTER gốc gần nhất và cùng dải xác suất (20% thấp nhất hoặc 60% giữa). Mỗi ảnh nhận chỉ dùng một lần trong mỗi lượt. Cả hai cách giữ nguyên tổng xác suất theo nhóm, tập trọng số và ESS.

1. Gắn **ảnh Track1** đã dùng cho NICO++ B2 hoặc ZIP **NICO_B2_7920_images.zip**. Hai mốc cũ đã được đóng gói nên không cần gắn checkpoint cũ.
2. Chọn **GPU T4 ×2** và bật Internet nếu phiên chưa có trọng số ImageNet-1K V1. Chạy cell đầu để xác nhận thấy đủ **7.920 ảnh**, rồi Run All để chạy toàn bộ.
3. Dự trù **3 giờ 25 phút–4 giờ** cho 10 lượt train, mỗi GPU nhận 5 lượt. Mốc từ log B2 cũ là **39–45 phút/lượt**. Trích embedding một lần cho **617 ảnh** trước train, dự kiến thêm vài phút. Nếu Kaggle phải giải nén ảnh hoặc tải trọng số, thời gian chuẩn bị được cộng riêng.

Tải **`/kaggle/working/NICO_{NAME}_results.zip`** khi hoàn tất. ZIP có danh sách ảnh hoán đổi, xác suất lấy mẫu, kết quả từng seed và chênh lệch ghép cặp. Chỉ số chính là trung bình accuracy của sáu nhóm `airways`. Chỉ số phụ là độ chính xác nhóm thấp nhất trên đủ 36 nhóm. Để tiếp tục khi gián đoạn, gắn lại output có **`{NAME}_resume`** cùng input ảnh.
"""
    cells = [dict(cell_type="markdown", metadata={}, source=intro.splitlines(True))]
    for source in (bootstrap, train, preview):
        ast.parse(source)
        cells.append(dict(cell_type="code", metadata={}, execution_count=None, outputs=[], source=source.splitlines(True)))
    notebook = dict(nbformat=4, nbformat_minor=4, metadata=base["metadata"], cells=cells)
    path = NOTEBOOKS / "OTDiag_B2_POTER_reference_swaps_CE_2xT4.ipynb"
    path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(path)


if __name__ == "__main__":
    main()
