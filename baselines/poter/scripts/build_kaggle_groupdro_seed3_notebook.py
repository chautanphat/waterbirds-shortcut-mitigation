"""Build a zero-edit single-GPU Kaggle notebook specifically for GroupDRO Seed 3
on RoadVehicles 4x8 (100% parity with GroupDRO Seeds 1 & 2, ERM, and POTER).
"""
import json
from pathlib import Path
import subprocess
import sys

script_dir = Path(__file__).resolve().parent
repo_root = script_dir.parents[2]

# Ensure the base GroupDRO notebook is freshly built from current codebase
subprocess.run([sys.executable, str(script_dir / "build_kaggle_groupdro_roadvehicles_notebook.py")], check=True)

base_nb_path = repo_root / "notebooks/groupdro_roadvehicles_2gpu_kaggle.ipynb"
out_nb_path = repo_root / "notebooks/groupdro_roadvehicles_seed3_kaggle.ipynb"

nb = json.loads(base_nb_path.read_text(encoding="utf-8"))

# Update title & Cell 1 defaults cleanly for Seed 3 (zero-edit ready on P100 or T4)
for cell in nb["cells"]:
    src = "".join(cell["source"])
    if cell["cell_type"] == "markdown" and src.startswith("# GroupDRO"):
        src = src.replace(
            "# GroupDRO (Train-Group Oracle) on RoadVehicles 4×8 (32 Groups) — Dual-GPU T4 ×2 / Single-GPU",
            "# GroupDRO (Train-Group Oracle) on RoadVehicles 4×8 — Seed 3 (Single-GPU P100 / T4)",
        ).replace(
            "- **Chạy song song 2 seed trên 1 session `GPU T4 x2` (Mặc định):** giữ nguyên `SEEDS = [1, 2]` → `GPU 0` chạy Seed 1, `GPU 1` chạy Seed 2 cùng lúc (~9,3–10,0 giờ tổng), khớp trực tiếp với bảng 2-seed của POTER.\n- **Chạy thêm Seed 3 (hoặc chạy 1 seed trên `P100` / `T4` đơn):** sửa duy nhất dòng `SEEDS = [3]` ở Cell 1 (~9,0 giờ). Notebook tự động chuyển sang chế độ 1 GPU.",
            "- Notebook này đã cấu hình sẵn **`SEEDS = [3]`** (khớp 100% với GroupDRO Seeds 1 & 2, ERM Seeds 1–3, POTER Seeds 1–3) để hoàn tất trọn bộ **3 seeds GroupDRO**.\n- Khuyến nghị chọn **GPU P100** (~6,0–7,0 giờ) hoặc **GPU T4 x2 / T4** (~8,8–9,2 giờ), bật **Internet: ON**, gắn dataset `RoadVehicles_4x8_POTER_final`, rồi bấm **Save & Run All** (không cần sửa gì thêm).",
        )
        cell["source"] = src.splitlines(True)
    elif cell["cell_type"] == "code" and "SEEDS = [1, 2]" in src:
        src = src.replace(
            "SEEDS = [1, 2]                   # Đổi thành [3] (hoặc [1], [2]) nếu chạy 1 seed",
            "SEEDS = [3]                      # Đã khóa sẵn Seed 3 để hoàn tất bộ 3 seeds GroupDRO",
        )
        cell["source"] = src.splitlines(True)

out_nb_path.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print("Built GroupDRO Seed 3 Kaggle notebook at:", out_nb_path)
