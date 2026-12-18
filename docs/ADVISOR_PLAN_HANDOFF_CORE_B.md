# Handoff Kế hoạch Thực nghiệm `Dual-$\chi^2$ POTER` — Bản Sửa đổi v2 (Đã Khắc phục Dứt điểm 4 Lỗi Kỹ thuật của Thầy)

> **Trạng thái:** Đã hoàn tất kiểm định số học (Mục #1 & #4), đã sửa & AST-verify lại toàn bộ notebook Kaggle Chặng 1 & Chặng 2 (Mục #1 & #2), và đã viết rõ giao thức `Train / Val / Reference / Test` sạch cho Chặng 3 (Mục #3). **Chờ Thầy duyệt v2 để bấm chạy Kaggle.**  
> **Mã nguồn & bản thảo:** Nhánh [`method/dual-chi2-poter`](https://github.com/chautanphat/waterbirds-shortcut-mitigation/tree/method/dual-chi2-poter) · Bằng chứng kiểm định: [`results/dual_chi2/advisor_preflight_checks.json`](../results/dual_chi2/advisor_preflight_checks.json).

---

## 1. Báo cáo Khắc phục Chi tiết 4 Yêu cầu Bắt buộc của Thầy

### Mục #1 — Đo độ lệch $\eta^*$ (`float32` cũ vs `float64` mới) & Bổ sung Seed Đối chứng FP64 vào Chặng 2
1. **Kết quả đo định lượng trên 1.200 mini-batch thực tế (`ρ = 0.50, B = 128`, 200 batch/chế độ, lưu tại `advisor_preflight_checks.json`):**

| Chế độ huấn luyện ResNet-50 (200 batches/chế độ) | $\max |\Delta \eta^*|$ | $\max |\Delta \mathcal{L}|$ | $\max \|q_{\text{old}} - q_{\text{new}}\|_1$ | $\max |\Delta \text{active\_frac}|$ |
|---|---:|---:|---:|---:|
| Early (`ep 0–30`, loss `0.8–2.0`) | `4.73e-07` | `4.77e-07` | `3.43e-07` | `0.00` |
| Mid (`ep 60–150`, loss `0.1–1.2`) | `4.74e-08` | `1.19e-07` | `1.45e-07` | `0.00` |
| **Late typical (`ep 200–300`, 85% easy `~1e-3`, 15% hard)** | **`2.75e-08`** | **`5.96e-08`** | **`1.37e-07`** | **`0.00`** |
| **Late saturated (`ep 290`, 95% easy `~1e-5`, 5% hard)** | **`1.28e-08`** | **`2.98e-08`** | **`1.35e-07`** | **`0.00`** |
| Late ultra-small (all loss `1e-5..1e-3`) | `3.02e-08` | `2.36e-09` | `6.77e-05` | `0.00` |
| Degenerate tied-max (`64` phần tử bằng nhau) | `8.94e-08` | `0.00e+00` | `5.96e-08` | `0.00` |

*Giải thích ngắn:* Lỗi triệt tiêu `s2/k - mu^2` của bản `float32` cũ chỉ bùng phát khi toàn bộ loss nằm quanh hằng số rất lớn (như ca stress test tổng hợp `1000 ± 1e-3`), còn trên cross-entropy thực (`[1e-5, 2.0]`) thì $\max |\Delta \eta^*| < 5 \times 10^{-7}$ ở mọi giai đoạn.

2. **Bổ sung bắt buộc vào Notebook Chặng 2 (`notebooks/phase2_hard_fair_factorial_10runs_2gpu_kaggle.ipynb`):**
   - Đã nâng lịch chạy từ 9 $\rightarrow$ **10 runs (đúng 5 runs/GPU $\approx$ 8.9–9.2 giờ, vẫn vừa trọn 1 phiên Kaggle 12h)**, trong đó chạy **đầu tiên (Priority 0)** run đối chứng **`CTRL_dual_chi2_t0p43_r0p50_fp64_s1`** trên bản vá `float64`.
   - Cell 6 tự động so sánh `CTRL s1 (FP64)` với `s1 cũ (81.11% WGA)`: **nếu $|\Delta\text{WGA}| \ge 1.11$ pp ($\ge 1$ ảnh/90), bắt buộc chạy lại thêm `s2, s3` của `Dual-χ² (τ=0.43)` trên bản vá `float64`** (~3.5h) trước khi kết luận Gate 2.

---

### Mục #2 — Xóa hoàn toàn việc trộn FP32 + FP16 ở Matrix C-Moderate (Chặng 1)
- **Đã bỏ hẳn** kế hoạch gộp `Tuned POTER s1 (FP32)` với `s2–s3 (FP16)`.
- Đã cập nhật notebook [`notebooks/phase1_moderate_tuned_poter_3seeds_fp16_2gpu_kaggle.ipynb`](../notebooks/phase1_moderate_tuned_poter_3seeds_fp16_2gpu_kaggle.ipynb) (và bản trọn gói 7 runs [`phase1_moderate_complete_2gpu_kaggle.ipynb`](../notebooks/phase1_moderate_complete_2gpu_kaggle.ipynb)) để chạy **đủ 3 seeds thuần FP16 (`s1, s2, s3`)** (~5.4h cho 3 runs trên T4×2).
- Đã cập nhật [`scripts/ingest_phase1_moderate_results.py`](../scripts/ingest_phase1_moderate_results.py):
  1. Tính `Tuned POTER (α=0.30)` `Mean ± SD` **100% từ 3 seeds thuần FP16 (`s1, s2, s3`)**, tuyệt đối không gộp `s1 (FP32)`.
  2. Tự động in dòng kiểm chứng riêng **`s1 (FP16)` vs `s1 (FP32 cũ = 84.44% WGA / 91.63% Avg)`** (báo rõ $\Delta$ theo pp và số ảnh/90) để làm bằng chứng định lượng rằng AMP không gây thiên lệch trên bảng Moderate.

---

### Mục #3 — Giao thức `Train / Val / Reference / Test` Sạch cho Chặng 3 & Mang Đối thủ Gate 2 Sang

#### (a) Lý do LOẠI `Spawrious M2M Hard` sau khi rà soát giao thức (đúng như cảnh báo của Thầy)
Kiểm tra cấu trúc chính thức của **Spawrious M2M Hard** (Lynch et al., 2023) cho thấy **2 xung đột không thể vá sạch**:
1. **Là bài toán OOD *Zero-Minority* (không phải Subpopulation Shift):** Tập nền ở `Train` và tập nền ở `Test` tách rời nhau (*disjoint backgrounds*), tức mọi ô nghịch pha `[C]` ở Test có **0 mẫu trong Train**. Các phương pháp reweighting mẫu Train (`POTER`, `Auto-ESS`, `Fast-DRO`) về nguyên lý không thể nâng trọng số nhóm không tồn tại trong Train.
2. **Không có tập `Val` chuẩn chứa `[C]`:** Trích Reference từ Test gây **Test Leakage**; trích từ Train vừa không có `[C]` vừa vi phạm *"zero training group labels"*.

#### (b) Đề xuất Benchmark Ngoài Thay thế có `Train / Val / Test` Chuẩn (Xin Thầy chọn 1 trong 2)

| Tiêu chí | **Phương án A (Khuyến nghị #1): `UrbanCars` (CVPR 2023)** | **Phương án B: `MetaShift` Cat-vs-Dog (ICLR 2022 / SubpopBench)** |
|---|---|---|
| **Cấu trúc nhóm** | **8 nhóm (`2` lớp × `2` nền × `2` vật thể đi kèm = đa shortcut)** | 4 nhóm (`2` lớp × `2` ngữ cảnh ảnh thực Visual Genome) |
| **Độ lệch & `[C]` trong Train** | `bg_ratio=0.95`, `co_occur=0.95` $\Rightarrow$ nhóm `[C]` kép chỉ `~0.25%` (`~20` ảnh/8.000) — **có thật trong Train**, cực nhạy lỗi sập ESS của POTER! | Nhóm thiểu số `[C]` có thật trong Train (~`3.000` ảnh), ảnh thực 100% không ghép nền. |
| **`Train` split** | Official `train` (`8.000` ảnh) — **0 nhãn nhóm khi huấn luyện** (chỉ dùng nhãn lớp $y$). | Official `train` (`~1.700–3.000` ảnh) — **0 nhãn nhóm khi huấn luyện**. |
| **`Val-Ref` & `Val-Select` (Tách đôi từ Official `val`, khóa SHA-256)** | Tách cố định 50/50 theo từng nhóm từ **official `val`** (`500` ảnh cân bằng 8 nhóm): **`50%` làm Reference $\mathcal{D}_{\text{ref}}$** cho POTER / Dual-$\chi^2$ (chỉ dùng nhóm `[C]` hoặc cân bằng), **`50%` còn lại tách rời 100% làm `Val-Select`** để chọn checkpoint/siêu tham số. | Tách cố định 50/50 theo nhóm từ **official `val`** của SubpopBench: `50%` làm `Val-Ref`, `50%` tách rời làm `Val-Select`. |
| **`Test` split** | Official `test` (`500` ảnh cân bằng) — **100% bất khả xâm phạm (0% Test Leakage)**. | Official `test` (`~524–576` ảnh cân bằng) — **100% bất khả xâm phạm**. |
| **Tuyên bố giám sát trung thực** | *"Zero training group labels; group labels used solely on the held-out official validation split, which is strictly partitioned into disjoint `Val-Ref` (for OT reference) and `Val-Select` (for checkpoint selection)."* | Tương tự — hoàn toàn khớp giao thức chuẩn của RoadVehicles và không vi phạm giả thiết nào. |

#### (c) Bắt buộc mang Đối thủ Mạnh nhất từ Gate 2 sang Chặng 3 (5 nhánh × 3 seeds = 15 runs)
Sau khi Gate 2 kết thúc, nhánh đối chứng mạnh nhất (`A4: Tuned POTER + Fast-DRO` **HOẶC** `A6: Global Auto-ESS + Fast-DRO`) sẽ được **bắt buộc mang sang chạy song song trên benchmark ngoài**:
1. `Plain ERM` (3 seeds)
2. `POTER (Default α=0.10 / Val-tuned α)` (3 seeds)
3. **`Đối thủ mạnh nhất từ Gate 2` (`A4` hoặc `A6`)** (3 seeds)
4. `Auto-ESS Only (M1, prospective τ)` (3 seeds)
5. `Dual-χ² POTER (M1+M2, prospective τ)` (3 seeds)

---

### Mục #4 — Xác nhận `ot_reweight.py` Khớp Tuyệt đối 100% sau Refactor
1. **Unit test so sánh trực tiếp `compute_auto_ess_weights` bản mới vs bản gốc trước refactor (4.000 mẫu, 4 phân phối lệch khác nhau, lưu tại `advisor_preflight_checks.json`):**
   - `tau = 0.12`: **`max |w_new - w_orig| = 0.00e+00`**, `L1 = 0.00e+00` (**PASS**)
   - `tau = 0.35`: **`max |w_new - w_orig| = 0.00e+00`**, `L1 = 0.00e+00` (**PASS**)
   - `tau = 0.43`: **`max |w_new - w_orig| = 0.00e+00`**, `L1 = 0.00e+00` (**PASS**)
2. **Xác nhận thêm ngay trên dữ liệu thật Matrix C-Hard trong Cell 4 Notebook Chặng 2:** Cell 4 sẽ tự động đối chiếu trực tiếp `temp_mad` 4 lớp vừa tính ra với log thật cũ (`results/auto_ess_l1/matrix_c_hard/auto_ess_l1_stage1_diagnostics.json`: `tau=0.43 -> [1.58078, 1.64492, 1.41994, 1.44577]`, `tau=0.35 -> [1.38279, 1.45642, 1.24858, 1.28590]`) trước khi bắt đầu huấn luyện.

---

## 2. Tóm tắt Lịch chạy Thực nghiệm v2 (Tổng 28 Runs Mới ≈ 3–3.5 Phiên Kaggle T4×2, Đã Vá Đủ 4 Lỗi)

| Chặng | Danh sách chạy & Notebook đã AST-verify | Số runs & Thời gian (T4×2) | Điều kiện qua Cổng (`STOP & CHECK`) |
|---|---|---:|---|
| **Chặng 1 (P1-A)** | - `Dual-χ² (τ=0.43, ρ=0.50)` (3 seeds FP16) + `Auto-ESS` (s1) *(đang chạy)*<br>- `Tuned POTER (α=0.30)` **đủ 3 seeds thuần FP16 (`s1, s2, s3`)** (`phase1_moderate_tuned_poter_3seeds_fp16_2gpu_kaggle.ipynb`) | **3 runs mới**<br>(~5.4h) | **Gate 1:** SHA-256 chuẩn Moderate, 3/3 seeds thuần FP16 (0 trộn FP32), báo rõ đối chiếu `s1 (FP16) vs s1 (FP32)`. |
| **Chặng 2 (P1-B)** | **`phase2_hard_fair_factorial_10runs_2gpu_kaggle.ipynb`:**<br>- **`CTRL` (s1):** `Dual-χ² (τ=0.43, ρ=0.50)` bản vá FP64 *(chạy đầu tiên)*<br>- **`A4` (3s):** `Tuned POTER (α=0.30) + Fast-DRO`<br>- **`A6` (3s):** `Global Auto-ESS (τ=0.43) + Fast-DRO`<br>- **`A8b` (3s):** `Per-Class Dual-χ² (τ=0.35, ρ=0.50)` | **10 runs**<br>(**1 phiên ~9.0h**, 5 runs/GPU) | **Gate 2:**<br>1. Kiểm tra `CTRL FP64 s1` vs `81.11%` (nếu lệch $\ge 1.11$ pp $\rightarrow$ chạy lại `s2, s3` trước khi chốt).<br>2. Chốt Kịch bản A vs B và **chọn đối thủ mạnh nhất (`A4` hoặc `A6`)** mang sang Chặng 3. |
| **Chặng 3 (P2)** | **Benchmark Ngoài (`UrbanCars` 8 nhóm — hoặc `MetaShift`):**<br>`ERM`, `POTER`, **`Đối thủ Gate 2 (A4/A6)`**, `Auto-ESS (M1)`, `Dual-χ² (M1+M2)` × 3 seeds (tách đôi `Val-Ref` / `Val-Select` sạch từ official `val`, 0% Test Leakage) | **15 runs**<br>(~1.5–2 phiên) | **Gate 3:** Xác minh tính tổng quát ngoài RoadVehicles & thu hẹp tuyên ngôn đúng theo số liệu thực tế. |

---

## 3. Xin Thầy Chốt Nhanh Để Bấm Chạy (3 Điểm)

1. **Duyệt mở khóa Kaggle cho Chặng 1 (3 seeds thuần FP16) & Chặng 2 (10 runs kèm `CTRL FP64 s1`)** sau khi đã hoàn tất đủ 4 mục kiểm tra trên?
2. **Chọn benchmark ngoài cho Chặng 3:** Thầy chốt **Phương án A (`UrbanCars` — 8 nhóm đa-shortcut, official `train/val/test`, khuyến nghị #1)** hay **Phương án B (`MetaShift` Cat-vs-Dog — 4 nhóm ảnh thực Visual Genome)**?
3. **Hội nghị mục tiêu:** Thầy ưu tiên nộp **ICIAP 2027** (CORE B, 12 trang LNCS, hạn 11/02/2027) hay **ECML-PKDD 2027** (CORE A / CCF B, ~16 trang LNCS)?
