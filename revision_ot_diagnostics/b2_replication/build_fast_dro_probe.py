"""Build a Kaggle inference-only notebook for the B2 Fast-DRO replay."""
import ast
from hashlib import sha256
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
NOTEBOOKS = HERE.parents[1] / "notebooks"
SOURCE = HERE / "fast_dro_probe.py"
ORIGINAL = NOTEBOOKS / "OTDiag_B2_P0_FastDRO_2xT4.ipynb"


def main():
    current = json.loads(ORIGINAL.read_text(encoding="utf-8"))
    bootstrap = "".join(current["cells"][1]["source"]).replace(
        "B2_P0_ABC_FastDRO_source", "B2_FastDRO_image_probe_source",
    )
    start, marker, image_check = bootstrap.partition("with (src / 'b2_manifest.csv').open")
    if not marker:
        raise ValueError("P0 notebook no longer has the expected image bootstrap")
    payload = SOURCE.read_bytes()
    bootstrap = start + f"""
(src / 'scripts/fast_dro_probe.py').write_bytes({payload!r})
assert hashlib.sha256((src / 'scripts/fast_dro_probe.py').read_bytes()).hexdigest() == '{sha256(payload).hexdigest()}'
output = pathlib.Path('/kaggle/working/B2_FastDRO_image_probe')
command = [sys.executable, '-u', str(src / 'scripts/fast_dro_probe.py'),
           '--checkpoints', '/kaggle/input', '--output', str(output), '--stages', *STAGES]
subprocess.run(command + ['--check-only'], check=True)

""" + marker + image_check
    run = """import shutil

subprocess.run(command + ['--images', str(images)], check=True)
print(shutil.make_archive(str(output), 'zip', root_dir=output))
"""
    intro = """# NICO++ B2 · Replay trọng số Fast-DRO theo ảnh airways/outdoor

Mục tiêu là đo xem Fast-DRO ưu tiên **ảnh POTER ít rút** hay **ảnh POTER đã rút thường xuyên** trong nhóm `airways/outdoor`. Với mỗi seed, cả hai mô hình đã train bằng cross-entropy lấy trung bình cùng chấm ba bộ batch giống lần replay chéo trước. `batch_A` rút ảnh theo **trọng số POTER giữ nguyên**, `batch_B` rút theo **trọng số POTER hoán vị trong từng nhóm**, và `common` rút đều các ảnh trong từng nhóm. Các bộ batch có cùng số ảnh của từng nhóm lớp–bối cảnh. Cột `arm` chỉ mô hình đã train bằng trọng số giữ nguyên (`A`) hay trọng số hoán vị (`B`).

Gắn lại ảnh **Track1** và output resume **huấn luyện bằng cross-entropy lấy trung bình** (`B2_P1_CE_resume`) với 10 checkpoint cũ. Mỗi lượt chứa **best_validation.pt**, **config.json**, **validation_complete.json** và **sampling_probabilities.csv**. Gói ZIP kết quả replay chỉ chứa báo cáo.

Chọn **GPU T4 ×2** rồi Run All. Dòng **Replay devices: cuda:0=5, cuda:1=5 checkpoints** xác nhận chia đủ 10 checkpoint cho hai GPU. Mỗi checkpoint chạy một lượt inference qua ảnh train, rồi dùng lại loss để tính Fast-DRO trên 128 batch ở mỗi bộ. Mô hình giữ nguyên trong suốt replay.

Kết quả nằm trong **`/kaggle/working/B2_FastDRO_image_probe.zip`**. Đọc `batch_A` trước để xem tín hiệu trên batch được rút theo POTER giữ nguyên trọng số. So hai mô hình trên cùng `panel` và `seed` khi cần giữ nguyên ảnh.

- `airways_outdoor_sampling_bands.csv` tóm tắt ba nhóm ảnh theo xác suất rút POTER gốc. `high` và `low` lấy 20% ở mỗi đầu, làm tròn lên, `middle` là phần còn lại. Ảnh đồng xác suất được xếp theo ID. Cách chia giữ nguyên ở mọi seed, mô hình và bộ batch. `mean_draw_multiplier` tính trung bình theo lượt rút. `mean_image_multiplier` tính trung bình theo ảnh đã xuất hiện, mỗi ảnh có trọng số như nhau.
- `airways_outdoor_images.csv` có một dòng cho từng ảnh ở mỗi checkpoint và bộ batch, gồm xác suất POTER gốc, xác suất của bộ batch, số lượt rút và hệ số Fast-DRO trung bình. Ảnh không xuất hiện vẫn có dòng, với số lượt rút bằng 0 và hệ số để trống.
- `airways_outdoor_draws.csv` ghi từng lượt ảnh xuất hiện, kể cả ảnh được rút lặp, với loss cross-entropy, trọng số Fast-DRO trong batch và `loss_multiplier`. Hệ số **2×** nghĩa là lượt ảnh đó nhận gấp đôi hệ số khi lấy trung bình đều.

Các bảng tổng hợp theo nhóm và bảng mô phỏng cap từ replay chéo vẫn nằm trong ZIP để đối chiếu.
"""
    cells = [dict(cell_type="markdown", metadata={}, source=intro.splitlines(keepends=True))]
    for code in ('STAGES = ["P1"]\n', bootstrap, run):
        ast.parse(code)
        cells.append(dict(cell_type="code", metadata={}, execution_count=None,
                          outputs=[], source=code.splitlines(keepends=True)))
    current["cells"] = cells
    path = NOTEBOOKS / "OTDiag_B2_FastDRO_loss_probe.ipynb"
    path.write_text(json.dumps(current, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(path)


if __name__ == "__main__":
    main()
