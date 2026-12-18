# CONTRACT: OT Diagnostics Execution & Manuscript Standard

> **Trạng thái:** **BINDING CONTRACT (Hiệu lực bắt buộc từ 07/12/2026)**  
> **Vị trí chuẩn:** `revision_ot_diagnostics/CONTRACT.md`  
> **Tiêu đề làm việc:** *Too Sharp, Too Flat: Diagnosing Optimal Transport Reweighting under Class Imbalance*  
> **Hội nghị mục tiêu:** CORE B chắc tay / mở rộng cạnh tranh CORE A (một bài chẩn đoán thực nghiệm tập trung — **không** phải bài đề xuất SOTA mới hay bài Dataset/Benchmark độc lập).  
> **Hợp nhất & đối chiếu từ:** `OT_DIAGNOSTICS_CORE_B_HANDOFF.md` + kiểm tra thực tế trên repo (`paper_ot_diagnostics/`, `results/dual_chi2/`, `revision_roadvehicles/`, `Desktop/R1-Imbalance-8x-backup.zip`).

---

## 1. Sứ mệnh, Phạm vi & Điều khoản Cấm (Non-Goals)

### 1.1. Sứ mệnh
Xây dựng một bài báo chẩn đoán thực nghiệm chặt chẽ, tự kiểm chứng và tái lập được 100%, giải thích **hai thái cực thất bại đối lập của trọng số Optimal Transport (OT)** trong bài toán phân loại đa lớp có tương quan giả ($K \times M$):
1. **Too Sharp (Quá cô đặc):** Chuyển ngưỡng sắc mặc định ($\alpha=0.10$) từ nhị phân sang đa lớp gây sập ngân sách hiệu dụng theo môi trường ($\mathrm{ESS}_y/M$), sụt độ phủ nguồn và bỏ đói cả nhóm phổ biến.
2. **Too Flat (Quá phẳng dưới lệch lớp nặng):** Khi áp dụng lấy mẫu cân bằng lớp ($q_y = 1/K$) trên các lớp mất cân bằng mạnh (`8×`), việc đặt mục tiêu **global relative ESS** ngây thơ ($\tau=0.43$) bị đại số ESS ép làm phẳng within-class ESS lên sát đồng đều ($71.7\%\text{--}77.1\%$), làm mất tương phản OT và tụt WGA.

- **Case study:** POTER (và biến thể hiệu chỉnh Auto-ESS + Fast-DRO).
- **Dữ liệu:** RoadVehicles (testbed có kiểm soát), NICO++95 (bối cảnh ảnh thật bên ngoài), Waterbirds (mốc tham chiếu nhị phân khi đã kiểm chứng).
- **Source exposure:** Đưa vào làm **bằng chứng cơ chế phụ trợ** (secondary evidence), không mở rộng thành bài nhân quả sampling độc lập.
- **Can thiệp sửa lệch:** Xem `Per-Class Auto-ESS (+ Fast-DRO)` và `Harmonic-Matched Global Auto-ESS (+ Fast-DRO)` là **corrective interventions**, không bán như phát minh SOTA mới. **Bảo toàn tuyệt đối mọi kết quả âm / hòa / trade-off.**

### 1.2. Câu hỏi nghiên cứu khóa cứng
- **Câu hỏi chính (Primary Question):** Khi giữ cố định điểm số OT, khối lượng lớp $q_y$, hàm loss Fast-DRO ($\rho=0.50$) và toàn bộ giao thức huấn luyện, việc **hiệu chỉnh mục tiêu global ESS theo cấu trúc kích thước lớp** có khôi phục được độ tương phản trọng số trong lớp và WGA bị mất dưới mất cân bằng lớp nghiêm trọng hay không?
- **Các câu hỏi phụ (Secondary Questions):**
  - **RQ1:** Trọng số OT quá cô đặc liên hệ thế nào tới mức giảm độ phơi nhiễm ảnh/nguồn độc lập và trade-off giữa các nhóm?
  - **RQ2:** Mất cân bằng kích thước lớp $n_y$ và ràng buộc khối lượng lớp $q_y$ chi phối quá trình hiệu chỉnh ESS như thế nào?
  - **RQ3:** Biện pháp hiệu chỉnh có giữ được hiệu lực trên một manifest độc lập với lớp thiểu số khác và split validation tách rời nguồn hay không, và còn lại những giới hạn/trade-off nào?

### 1.3. Điều khoản CẤM (Hard Non-Goals — Không được tự ý mở rộng)
1. **KHÔNG** chạy 24–36 lượt đối chứng topology của `paper_roadvehicles`.
2. **KHÔNG** mở thêm UrbanCars, MetaShift hay benchmark ngoài mới chỉ để "kéo WGA".
3. **KHÔNG** thiết kế solver DRO mới, không làm nhánh chống nhiễu nhãn (*label noise* được khai báo rõ là **out of scope**).
4. **KHÔNG** viết theo khung "New SOTA method", "Standalone dataset/benchmark paper" hay "Independent causal sampling paper".
5. **KHÔNG** tuyên bố "group-label-free learning" khi bất kỳ nhánh nào dùng nhãn nhóm ở validation (reference hoặc checkpoint selection).

---

## 2. Nguyên tắc Liêm chính & Hai Điều chỉnh Bắt buộc theo Repo thật

### 2.1. Hai điều chỉnh kỹ thuật đã xác minh trên Repo (Ưu tiên cao hơn mọi tài liệu cũ)
1. **Sửa cấu hình Block A (Moderate s1 FP16):**  
   Trong repo hiện tại (`results/dual_chi2/matrix_c_moderate/` và `paper_ot_diagnostics/sections/06_experiments.tex`), arm đang thiếu seed 1 thuần FP16 là **`Tuned POTER (α=0.30)` dùng Cross-Entropy (`--fast-dro-rho 0`)**, KHÔNG phải `+ Fast-DRO`. Block A bắt buộc chạy đúng cấu hình CE-only khớp tuyệt đối với seeds 2–3 FP16 hiện có.
2. **Tách bạch nghiêm ngặt Legacy Overlap vs. Clean Disjoint Validation Split:**  
   Các bảng lịch sử trên RoadVehicles Hard, Moderate và sweep `1×–8×` dùng 840 ảnh reference nằm chồng trong 1.920 ảnh validation. **Mọi lượt chạy mới trên RoadVehicles trong P1 và P2 bắt buộc dùng split tách rời nguồn đã kiểm định (`revision_roadvehicles/proposed_validation_split.csv`: 960 Val-Select / 420 Val-Ref).** Tuyệt đối không dán nhãn kết quả cũ là "sạch" theo kiểu suy diễn; luôn giữ bản thảo gốc ở `v0_current_evidence` trước khi cập nhật.

### 2.2. Luật Liêm chính Khoa học Bất di bất dịch
- Không bịa số liệu, không tự ý thay thế/xóa run lỗi, không chọn seed/manifest/lớp thiểu số/siêu tham số dựa trên kết quả tập Test.
- Mọi con số xuất hiện trong bài báo cuối cùng phải truy vết được 1-1 về `run_id`, tệp artifact thực và script sinh số liệu nằm trong `revision_ot_diagnostics/`.
- Không bao giờ coi `p > 0.05` trên 3 seeds là "chứng minh tương đương". Luôn báo cáo đủ từng seed, Mean $\pm$ Sample SD (`ddof=1`), và chênh lệch ghép cặp theo từng seed.

---

## 3. Giai đoạn P0 — Kiểm toán & Tái lập trước khi chạy GPU (BẮT BUỘC, 0 runs GPU)

> **Cổng chặn (Hard Gate):** Không được chạy bất kỳ job GPU nào trong P1 cho đến khi toàn bộ P0 hoàn tất và lưu đầy đủ artifact dưới `revision_ot_diagnostics/evidence/`.

### 3.1. Tiếp nhận & Kiểm kê Artifact (`Artifact Intake`)
1. Nạp trọn vẹn `Desktop/R1-Imbalance-8x-backup.zip` (18 runs) vào `results/dual_chi2/r1_imbalance/8x/` và kiểm tra khớp 100% giữa `test_predictions.csv`, `test_eval.json`, và `summary_r1_8x_per_seed.csv`.
2. Kiểm kê, khử trùng lặp toàn bộ các run hiện có (Waterbirds, NICO++95, RoadVehicles Moderate/Hard, Factorial Controls, Sweep `1×–8×`, GroupDRO, DFR, AFR) mà **không ghi đè bản gốc**.
3. Với mỗi run duy nhất, ghi đủ: `dataset`, `manifest_sha256`, `split_hashes`, `seed`, `backbone/init`, `method`, `optimizer/lr/epochs/batch_size`, `precision`, `ref_policy`, `val_select_policy`, `group_annotation_budget`, `dro_rho`, `dro_dtype`, `temperature/target`, `checkpoint_rule`, `git_commit`, `artifact_paths`, `status` (kể cả run lỗi/thiếu).
4. **Đầu ra bắt buộc của P0:**
   - `revision_ot_diagnostics/evidence/run_registry.csv`
   - `revision_ot_diagnostics/evidence/claim_evidence.csv`
   - `revision_ot_diagnostics/evidence/split_audit.json`
   - `revision_ot_diagnostics/evidence/metrics_by_seed.csv`
   - `revision_ot_diagnostics/evidence/weight_diagnostics.parquet`
   - `revision_ot_diagnostics/evidence/group_metrics.csv`
   - `revision_ot_diagnostics/evidence/source_occupancy.csv`
   - `revision_ot_diagnostics/evidence/reproduction_report.md`

### 3.2. Kiểm toán Toán học, Bộ giải & Độ phủ Nguồn (`Math + Sampler Audit`)
Với xác suất huấn luyện chuẩn hóa $p_i$, khối lượng lớp $q_y = \sum_{i:y} p_i > 0$, xác suất điều kiện $r_i = p_i / q_y$, kích thước lớp $n_y > 0$:
- $E_y = 1 / \sum_{i:y} r_i^2$, $e_y = E_y / n_y$, $E = 1 / \sum_i p_i^2$.
- **Đẳng thức chính xác:** $1/E = \sum_y q_y^2 / E_y$. Khi $q_y = 1/K$ và $e_y = \tau$:
  $$\frac{E}{N} = \frac{\tau K^2}{N \sum_y n_y^{-1}} = \tau \cdot \frac{\mathrm{HM}(n)}{\mathrm{AM}(n)}.$$
- **Trần khả thi:** $E_{\max} = 1 / \sum_y (q_y^2 / n_y)$, và tổng quát $E_{\text{target}}/N = \tau / (N \sum_y q_y^2 / n_y)$. Kiểm tra $q_y$ thực tế của mọi sampler; nếu vượt $E_{\max}$ phải **ghi nhận infeasible**, không im lặng cắt ngưỡng.
- **Tách bạch $\chi^2$:** Tính Pearson $\chi^2(r_y \,\|\, u_y) = n_y \sum r_i^2 - 1 = 1/e_y - 1$; tuyệt đối không gộp chung khái niệm với bán kính $\rho$ của loss $\chi^2$-DRO.
- **Độ phủ nguồn (Source Occupancy):** Với epoch $M$ lượt bốc độc lập có hoàn lại, tính bằng `log1p/expm1` ổn định số học:
  $$U_g = \sum_{i \in g} \left[1 - (1 - p_i)^M\right], \qquad P_{g,s} = \sum_{i \in g,\, s(i)=s} p_i, \qquad U_{g,\text{src}} = \sum_s \left[1 - (1 - P_{g,s})^M\right],$$
  tách riêng nguồn **foreground** và **background**, phân biệt rõ *expected* vs *realized* exposure và *within-epoch* vs *across-epoch*.
- **Unit test bắt buộc (trong `revision_ot_diagnostics/tests/`):** uniform, one-hot limit, non-uniform $q_y$, equal/unequal $n_y$, target feasibility/infeasibility, tied scores, float64 identity (dung sai tổng xác suất $\le 10^{-8}$, sai số tương đối nghiệm khả thi $\le 10^{-3}$), occupancy bounds và kiểm tra Monte Carlo.

### 3.3. Kiểm toán Split & Thống kê Suy luận
- Xác minh không trùng lặp Train / Val-Ref / Val-Select / Test theo cả 4 khóa (`img_id`, `foreground_source_image_id`, `foreground_instance_id`, `background_source_id`) trên `proposed_validation_split.csv`.
- Tính lại `WGA` mỗi seed là $\min_g \mathrm{Acc}_s(g)$ (không lấy min của bảng đã trung bình qua seed).
- Mọi kiểm định $t$-test ghép cặp ($n=3, df=2$) chỉ được ghi là **exploratory**; bootstrap theo source phải mô tả rõ cấu trúc gom cụm chéo FG/BG, không coi ảnh ghép cùng nguồn là i.i.d.

---

## 4. Giai đoạn P1 — Ma trận Huấn luyện Bắt buộc (22 runs lõi + 9 runs parity khuyến nghị)

> **Quy tắc bất biến:** Giữ nguyên ResNet-50 ImageNet (`IMAGENET1K_V1`), SGD (`lr=1e-5`, `momentum=0.9`, `wd=1.0`, `batch=128`, `epochs=300`, FP16), augmentation, DRO $\rho=0.50$ (shift-invariant FP64) và quy tắc chọn checkpoint (Max Val WGA, hòa chọn Val Avg) trong cùng từng block ghép cặp. Khóa toàn bộ manifest SHA-256 trước khi chạy.

### 4.1. Thứ tự thực thi ưu tiên (Chạy Block C trước!)

| Thứ tự | Block | Thiết lập & Điều kiện khóa | Các nhánh × Seeds | Số runs | 2×T4 wall-clock (ước lượng thực tế) |
|---:|---|---|---|---:|---:|
| **1** | **Block C** *(Ưu tiên #1 — Giá trị khoa học cao nhất)* | **`RV 8×` độc lập ($N=2{,}000$)**, xoay lớp thiểu số sang lớp khác (`motorcycle` hoặc `truck`, chọn trước theo dung lượng pool, **cấm chọn theo WGA**), dùng **disjoint split 960/420**, 300 epochs. | `Global Nominal (τ=0.43) + DRO`; `Global Matched (τ_glob=25.17%) + DRO`; `Per-Class (τ=0.43) + DRO` × `s1–s3` | **9** | **~5.0–5.5h** |
| **2** | **Block C+** *(Khuyến nghị mạnh)* | **`RV 8×` gốc (`car` hiếm, $N=2{,}000$)** chạy lại trên **disjoint split 960/420**, 300 epochs. | `Global Nominal (τ=0.43) + DRO`; `Global Matched (τ_glob=25.17%) + DRO`; `Per-Class (τ=0.43) + DRO` × `s1–s3` | **9** | **~5.0–5.5h** |
| **3** | **Block A** | **`RV Moderate` ($N=7{,}200$)**, bù seed 1 FP16 còn thiếu, 300 epochs. | `Tuned POTER (α=0.30, CE-only, rho=0)` × `s1` *(đã xác minh khớp s2–s3 FP16)* | **1** | **~3.2h** *(1 GPU)* |
| **4** | **Block B** | **`RV Hard` ($N=4{,}000$)** trên **disjoint split 960/420**, 300 epochs. | `ERM`; `POTER (α=0.10)`; `Global Auto-ESS (khai báo trước target) + DRO`; `Per-Class (τ=0.43) + DRO` × `s1–s3` | **12** | **~11.5–12.5h** |
| | **Tổng P1 lõi (A+B+C)** | | | **22** | **~19.5–21h** *(~2 phiên)* |
| | **Tổng P1 đầy đủ (A+B+C+C+)** | | | **31** | **~24.5–26.5h** *(~2.5 phiên)* |

### 4.2. Tiêu chí nghiệm thu & Quy tắc xử lý kết quả âm cho Block C
- **Chỉ số tương phản chính:** $\Delta\mathrm{WGA}(\text{Matched} - \text{Nominal})$ theo từng seed ghép cặp, đi kèm bảng achieved class/global ESS và group mass.
- **Chỉ số phụ:** $\text{Per-Class} - \text{Nominal}$, $\text{Per-Class} - \text{Matched}$, Test Avg, độ phủ nguồn và biến động từng ô.
- **Tiêu chí xác nhận mô tả (không phải chứng minh thống kê):** $\text{mean}(\Delta) > 0$ và ít nhất $2/3$ seeds ghép cặp dương kèm chênh lệch ESS đã xác minh; xác nhận thực tế mạnh nếu $\text{mean}(\Delta) \ge +3$\,pp.
- **Quy tắc khi kết quả không thuận lợi:** Giữ nguyên kết quả, phân tích lại mass/ESS/cấu trúc ô, thu hẹp luận điểm thành *"lệch hiệu chỉnh phụ thuộc thiết lập với tác động hỗn hợp"*. **CẤM** thay seed hay bốc lại manifest vì kết quả không đẹp.

---

## 5. Giai đoạn P2 — Hạng mục Nâng trần lên Strong CORE B / CORE A (Chạy có điều kiện sau P1)

Chỉ kích hoạt theo đúng thứ tự ROI sau khi P1 hoàn tất và kết quả cơ chế đã rõ:

| Ưu tiên | Nghiên cứu mở rộng | Số runs | 2×T4 wall-clock | Điều kiện kích hoạt & Quy tắc |
|---:|---|---:|---:|---|
| **#1** | **NICO++95 Backbone thứ 2** (`ConvNeXt-Tiny` hoặc `ViT-B/16`): 4 arm (`POTER α=0.10`, `CB + DRO`, `Global Nominal + DRO`, `Per-Class [hoặc Global Matched] + DRO`) × 3 seeds trên split disjoint sẵn (360/360/1.800). | **12** | **~12–14h** *(1.5 phiên)* | **ROI cao nhất để lên CORE A.** Khóa target và rule chọn trước khi chạy. Không tuyên bố tổng quát hóa đa kiến trúc nếu chưa chạy. |
| **#2** | **Artifact Sanity Probe trên RV Hard:** `Foreground-only` vs `Background-only` (3 seeds mỗi loại) + rà soát nhanh bằng mắt. | **6** | **~5–6h** *(0.5 phiên)* | Kích hoạt nếu cần bằng chứng định lượng phản hồi nghi ngờ *"artifact ghép ảnh"*. Không biến thành bài Dataset đầy đủ. |
| **#3** | **Fixed-Group-Mass Coverage Pilot** trên RV Hard (khóa $q_g$, đổi độ tập trung trong nhóm, 2 phân phối × 3 seeds). | **6** | **~5.4h** *(0.5 phiên)* | Chỉ chạy nếu muốn đẩy phần *source exposure* từ phụ trợ lên thành điểm nhấn mạnh hơn. |

---

## 6. Hợp đồng Bản thảo, Hình vẽ & Rào chắn Tuyên ngôn (P3)

### 6.1. Cấu trúc Bản thảo Chuẩn (7 Mục + Phụ lục)
1. **Introduction:** Chẩn đoán *Too Sharp vs. Too Flat*, lệch hiệu chỉnh ESS dưới lệch lớp, can thiệp sửa lệch; phân biệt rõ đẳng thức ESS có sẵn với đóng góp thực nghiệm.
2. **Related Work:** POTER, GroupDRO, AFR/DFR, Adaptive ESS (SMC / stratified sampling / tempered weights), các nghiên cứu chẩn đoán fine-tuning; kiểm tra kỹ tài liệu gốc trước khi phát biểu tính mới.
3. **Setup:** Định nghĩa lớp/nhóm, $q_y$ và $r_i$, bảng **Annotation & Supervision Budget** công khai cho từng phương pháp, giao thức Val-Ref/Val-Select/Test, code/pseudocode khớp thực tế repo.
4. **Mathematical Analysis:** Phân rã ESS tổng quát $1/E = \sum q_y^2/E_y$, dạng cân bằng lớp $\mathrm{HM}/\mathrm{AM}$, trần khả thi $E_{\max}$, quan hệ với Pearson $\chi^2$, và giới hạn (bằng global ESS không suy ra bằng class ESS hay bằng trọng số từng ảnh).
5. **Results:** Bảng sweep `1×–8×` đầy đủ, tương phản trong cùng manifest, xác nhận độc lập **Block C** (và **Block C+**), Hard/Moderate sạch (**Block A–B**), bối cảnh ảnh thật NICO++95, Waterbirds và Factorial controls (tách rõ cải thiện gộp *bundled* khỏi cải thiện riêng của hiệu chỉnh ESS).
6. **Source & Group Exposure Audit:** Expected vs realized coverage, group mass, FG/BG occupancy, phân rã **32 ô (17 tăng / 15 giảm)** với comparator đã kiểm chứng, và đối chiếu ca `g4` tại `8×` (coverage tăng nhưng WGA giảm).
7. **Limitations & Practical Recommendations:** Giới hạn 1 họ OT, kiến trúc, khan hiếm dữ liệu cực đoan ($n_g=2$), ảnh ghép nhân tạo, 3 seeds, khác manifest giữa các tỷ lệ, overlap lịch sử, **không đánh giá label noise**, giới hạn split NICO++95.

### 6.2. Yêu cầu Bắt buộc cho Hình & Bảng (100% sinh bằng script từ CSV đã audit)
- **Fig 1 (Too Sharp vs. Too Flat):** Trực quan hóa song song within-class ESS, global target, trần khả thi $E_{\max}$ và kích thước lớp $n_y$ tại `8×`. **Cấm** vẽ đường cong chữ U bịa đặt nối các manifest khác nhau.
- **Fig 2 (Paired Dot Plot `1×–8×` & Block C):** Chấm ghép cặp từng seed (`Nominal` / `Matched` / `Per-Class`) tách riêng theo từng manifest. **Cấm** vẽ đường cong "phase transition" liên tục xuyên qua các manifest bốc mẫu độc lập.
- **Fig 3 (All 32 Groups Audit):** Hiển thị đủ cả 32 nhóm trên Hard (group mass, FG/BG occupancy, biến động accuracy, ghi rõ comparator và mẫu số) + hộp đối chiếu `g4` tại `8×`.
- **Tables 1–4:** Table 1 (Sweep `1×–8×` Mean $\pm$ SD); Table 2 (Tương phản ghép cặp `8×` + Avg); Table 3 (NICO++95 / Waterbirds / Hard / Moderate có cột Supervision Budget); Table 4 (Kết quả sạch Block A/B/C/C+ và P2 nếu có).

### 6.3. Bảng Rào chắn Tuyên ngôn (Claim Guardrails — Bắt buộc tuân thủ tuyệt đối)

| CẤM viết (Avoid) | BẮT BUỘC thay bằng (Replace with) |
|---|---|
| *"Novel harmonic-mean law"* | *"An exact consequence of ESS decomposition under fixed class mass, applied to OT calibration."* |
| *"Phase transition occurs at 8×"* | *"A marked WGA degradation was observed in the tested 8× manifest(s)."* |
| *"Global Matched equals Per-Class"* | *"Similar observed means; three seeds do not establish equivalence."* |
| *"ESS / coverage causally explains WGA"* | *"Target intervention changes ESS and WGA; coverage observations do not establish mediation."* |
| *"Group-label-free"* (mập mờ) | *"Zero training group labels where verified; disclose all validation reference/selection group labels."* |
| *"Best method"* / *"Solves label noise"* | *"A corrective intervention for the studied imbalance setting; label noise is outside scope."* |
| *"All runs verified"* (khi còn số cũ) | *"Audited run registry with exact artifacts; legacy overlapping runs explicitly labeled."* |

---

## 7. Cổng Nghiệm thu Cuối cùng (Stop / Go Checklist trước khi nộp)

Bài báo **chỉ được phép chốt nộp** khi thỏa mãn toàn bộ 7 điều kiện sau:
1. **P0 hoàn tất 100%:** Toàn bộ bảng/số liệu trong bài ánh xạ được về `run_registry.csv` và tái tạo được bằng script.
2. **P1 hoàn tất hợp lệ:** Không còn rò rỉ Val-Ref/Val-Select trong các kết quả dùng làm bằng chứng chính; Block A sửa đúng FP16 CE-only; Block B và Block C hoàn thành đủ 300 epochs.
3. **Báo cáo trung thực Block C:** Dù kết quả xác nhận dương, yếu hay âm, đều báo cáo đầy đủ từng seed và cập nhật luận điểm tương ứng.
4. **Khai báo giới hạn minh bạch:** Đã nêu đầy đủ chất lượng/artifact ảnh ghép, phạm vi clean-label, và nguồn dữ liệu/quyền sử dụng.
5. **Kiểm tra trùng lặp & tài liệu tham khảo:** Đã rà soát kỹ tài liệu về ESS dưới stratified sampling / tempered weights và kiểm tra chính xác mọi mục `.bib`.
6. **Bản gốc được bảo toàn:** `paper_ot_diagnostics/` ban đầu được lưu trữ thành `v0_current_evidence` trước khi cập nhật bản mới.
7. **Không phát sinh phạm vi ngoài hợp đồng:** Mọi run bổ sung ngoài P1/P2 chỉ được mở nếu phục vụ một câu hỏi phản biện cụ thể đã chốt trước.
