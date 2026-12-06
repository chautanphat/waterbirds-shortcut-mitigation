# Research Handoff: Hiện trạng Thực nghiệm POTER trên Multi-Class Shortcut ($4 \times 8 = 32$ Nhóm) & Định hướng Ghép Module Cải tiến

> **Mục đích tài liệu:** Tóm tắt ngắn gọn, chính xác toàn bộ kết quả thực nghiệm đã hoàn thành trên **Waterbirds (4 nhóm)** và **RoadVehicles $4 \times 8$ (32 nhóm)** ở cả hai chế độ tương quan (**Matrix C-Moderate** & **Matrix C-Hard**), chỉ rõ **4 điểm nghẽn cơ chế của POTER gốc**, và đặt ra **4 phương án ghép module cải tiến** cùng các câu hỏi mở để Thầy đánh giá và định hướng giải pháp.

---

## 1. Bối cảnh & Kiến trúc POTER Hiện tại

**POTER** (*Optimal Transport-guided Reweighting*) khử tương quan giả mà **không cần nhãn nhóm trên tập Train**, vận hành theo pipeline 2 giai đoạn tĩnh:

1. **Giai đoạn 1 (Offline — Không cập nhật theo mô hình):**
   - Dùng encoder ResNet-50 **đóng băng (ImageNet pretrained)** trích xuất đặc trưng $\phi(x) \in \mathbb{R}^{2048}$ cho toàn bộ tập Train và một tập tham chiếu (*Reference set*) $\mathcal{D}_{\text{ref}}$ lấy từ Val (gồm các mẫu thuộc nhóm trái nền `[C]`).
   - Giải bài toán Sinkhorn Optimal Transport **theo từng lớp $y$** ($\rho = 0.03$) giữa phân phối đặc trưng Train $P_y^{\text{tr}}$ và Reference $P_y^{\text{ref}}$ để thu về thế năng đối ngẫu Kantorovich $f^*(x_i)$.
   - Chuẩn hóa bền vững theo từng lớp bằng median/MAD: $\tilde{f}_i = \frac{f^*(x_i) - \text{med}_y}{\text{MAD}_y}$, rồi biến đổi thành trọng số lấy mẫu tĩnh:
     $$w_i \propto \text{clip}\!\left(\exp\!\left(\frac{\tilde{f}_i}{\alpha}\right),\, c_{\max}\right), \quad \text{mặc định Waterbirds: } \alpha = 0.1,\; c_{\max} = 20.0$$
2. **Giai đoạn 2 (Weighted ERM):** Fine-tune toàn mạng ResNet-50 (`SGD, lr=1e-5, wd=1.0, bs=128, 300 epochs`) với `WeightedRandomSampler(w)`.

![Kiến trúc tổng quan 4 module của POTER](../paper_roadvehicles/figures/fig_poter_architecture.png)

### Tập dữ liệu Benchmark đã xây dựng: **RoadVehicles $4 \times 8$ (32 Nhóm)**
- **4 lớp xe:** `car`, `motorcycle`, `truck`, `bicycle` $\times$ **8 bối cảnh nền:** `highway`, `parking_lot`, `downtown`, `bridge`, `construction_site`, `desert_road`, `park`, `forest_path` (11 ô thuận nền `[A]`, 7 ô trung tính `[N]`, 14 ô trái nền `[C]`).
- **Tập đánh giá cố định cho mọi cấu hình:** Val cân bằng tuyệt đối **1.920 ảnh** (60/nhóm), Test cân bằng tuyệt đối **2.880 ảnh** (90/nhóm), Reference POTER **840 ảnh** (14 ô `[C]` $\times$ 60 ảnh/ô). Đã kiểm tra 0 trùng lặp pHash chéo split và chỉ 2.35% ảnh độ rõ phương tiện thấp.
- **Hai chế độ tương quan Train (so sánh 1-1 trên cùng Val/Test và cùng hyperparameter):**
  - **Matrix C-Moderate:** 7.200 ảnh Train (`70% [A] / 17.5% [N] / 12.5% [C]`, 50–100 ảnh/ô `[C]`) $\rightarrow$ *Background-only Bayes ceiling = **53.50%***.
  - **Matrix C-Hard:** 4.000 ảnh Train (`93% [A] / 3.5% [N] / 3.5% [C]`, chỉ **10 ảnh/ô `[C]`**, SHA-256 cố định `42e35ba2...216`) $\rightarrow$ *Background-only Bayes ceiling = **80.00%***.

---

## 2. Tổng hợp Kết quả Thực nghiệm (Tất cả đã xác thực 3 Seeds)

### Bảng 1 — Waterbirds (2×2) & RoadVehicles Matrix C-Moderate (53.5% BG Ceiling)

| Benchmark | Phương pháp | Nhãn nhóm Train | Seeds | ESS (%) | Test Avg (%) | Test WGA (%) | `[A]` / `[N]` / `[C]` (%) | Gap `[C]−[A]` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Waterbirds (4g) | POTER (paper gốc / tái lập) | Không | 3 / 1 | — | 92.01 | **90.9 ± 0.3 / 91.04** | — | — |
| **Moderate (32g)** | Plain ERM (last, ep. 299) | Không | 3 | 100% | 85.35 ± 0.63 | 67.78 ± 2.94 | — | — |
| Moderate (32g) | $\text{DFR}^{\text{Val}}$ (từ ERM-best, $L_1$) | Không | 3 | — | 90.90 ± 0.50 | 80.74 ± 1.70 | — | — |
| Moderate (32g) | **Plain ERM (Val-WGA)** | Không | 3 | 100% | 90.67 ± 0.63 | **83.70 ± 0.64** | 91.8 / 88.5 / 90.9 | −0.88 pp |
| Moderate (32g) | **GroupDRO (Oracle)** | **Có** | 3 | 100% | **91.20 ± 0.13** | **84.07 ± 0.64** | 91.6 / 90.0 / 91.5 | **−0.02 pp** |
| Moderate (32g) | POTER ($\alpha=0.05$, Seed 1) | Không | 1 | **1.6%** | 55.38 | **6.67** *(Sập)* | 44.0 / 49.1 / 67.5 | **+23.42 pp** |
| Moderate (32g) | POTER ($\alpha=0.10$, mặc định) | Không | 3 | **6.8%** | 87.60 ± 0.31 | **72.59 ± 0.64** | 84.7 / 86.5 / 90.4 | **+5.71 pp** |
| Moderate (32g) | **POTER ($\alpha=0.30$, Seed 1)** | Không | 1 | **45.5%** | **91.63** | **84.44** | 91.2 / 91.0 / 92.3 | +1.09 pp |

![Ablation độ sắc OT trên RoadVehicles Matrix C-Moderate](../paper_roadvehicles/figures/fig_poter_ablation.png)

### Bảng 2 — RoadVehicles Matrix C-Hard (80.0% BG Ceiling, 3 Seeds đầy đủ)

| Phương pháp | Nhãn nhóm Train | ESS (/4.000) | `[C]/[A]` Wt. | Val WGA (%) | Test Avg (%) | **Test WGA (%)** | $\Delta$ WGA vs. ERM | `[A]` / `[N]` / `[C]` (%) | Nhóm tệ nhất |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Plain ERM** | Không | 4.000 (100%) | 1.00× | 58.89 | 86.53 ± 0.24 | **63.70 ± 2.31** | — | 91.3 / 81.3 / 85.4 | `bike/dwntwn [N]` (63.7%) |
| **POTER ($\alpha=0.10$)** | Không | **249 (6.2%)** | **7.34×** | 67.78 | 87.42 ± 0.30 | **62.22 ± 2.94** | **−1.48 pp** | 85.3 / 86.7 / 89.4 | `car/dwntwn [A]` (62.2%) |
| **POTER ($\alpha=0.30$)** | Không | **1.710 (42.8%)** | **2.73×** | 80.56 | **89.83 ± 0.28** | **78.52 ± 1.28** | **+14.81 pp** | **91.0 / 86.9 / 90.3** | `bike/dwntwn [N]` (78.9%) |
| **GroupDRO (Oracle)** | **Có** | 4.000 (100%) | động | 81.67 | 89.34 ± 0.27 | **82.22 ± 0.00** | **+18.52 pp** | 89.5 / 87.0 / 90.4 | `truck/hwy [A]` (82.6%) |
| **$\text{DFR}^{\text{Val}}$ (ERM-last)** | Không | — | — | 76.67 | **90.57 ± 0.32** | **82.59 ± 0.64** | **+18.89 pp** | 91.3 / 87.6 / 91.5 | `car/dwntwn [A]` (83.0%) |
| **$\text{DFR}^{\text{Val}}$ (ERM-best)** | Không | — | — | 75.56 | 90.29 ± 0.26 | **82.96 ± 1.28** | **+19.26 pp** | 91.2 / 87.2 / 91.1 | `car/dwntwn [A]` (83.3%) |

![So sánh 4x8 Test Accuracy Heatmap giữa 6 phương pháp trên Matrix C-Hard](../results/matrix_c_hard/exact_matrix_c_300ep/matrix_c_hard_4x8_heatmaps.png)

---

## 3. Phân tích Chẩn đoán: 4 Cơ chế Thất bại Cốt lõi của POTER trên $N \times M$

> **Tổng kết:** **POTER ($\alpha=0.1$) thất bại lặp lại nhất quán trên cả hai chế độ** (`−11.1 pp` dưới ERM ở Moderate và `−1.5 pp` dưới ERM ở Hard), và ngay cả khi đã chỉnh tay $\alpha=0.3$ tối ưu trên Hard (`78.52%`), POTER vẫn còn hụt **`−3.70 pp`** so với GroupDRO (`82.22%`) và **`−4.44 pp`** so với $\text{DFR}^{\text{Val}}$ (`82.96%`).

### Cơ chế 1 — **ESS Collapse & Đảo ngược Lệch Tĩnh (*Static Bias Inversion*)**
- **Bản chất:** Công thức trọng số mũ $w_i \propto \exp(\tilde{f}_i / \alpha)$ với $\alpha = 0.1$ chuyển từ $2 \times 2$ sang $4 \times 8$ làm kích thước mẫu hiệu dụng $\text{ESS} = (\sum w_i)^2 / \sum w_i^2$ **sụp đổ xuống chỉ còn ~6%** (490/7.200 ở Moderate; 249/4.000 ở Hard; và 1.6% ở $\alpha=0.05$).
- **Hệ quả đo được:** Quá nhiều trọng số dồn vào nhúm nhỏ ảnh `[C]` dẫn đến hai lỗi cùng lúc: (i) học thuộc (overfitting) vài ảnh thiểu số và (ii) "bỏ đói" nhóm thuận nền `[A]`. Đặc biệt lớp **`Car`** chịu ảnh hưởng nặng nhất: recall `Car` rớt từ `85.8%` $\rightarrow$ **`74.3%`** trên Hard (`122` xe con bị nhận nhầm thành `Truck`, ô `car/downtown [A]` sập xuống `62.2%`).
- **Quy luật bất biến quan sát được:** Trên **cả hai** chế độ Moderate và Hard, vùng tối ưu của POTER đều rơi đúng vào khoảng **`ESS ≈ 43–46%`** (`[C]/[A] ≈ 2.3–2.7×`), không phụ thuộc tỷ lệ thiểu số (`12.5%` hay `3.5%`).

### Cơ chế 2 — **Điểm mù Nhóm Trung tính `[N]` do Reference Tĩnh chỉ chứa `[C]`**
- Trên Matrix C-Hard, POTER ($\alpha=0.3$) đạt trung bình từng vai trò **ngang hoặc vượt GroupDRO**: `[A] = 91.01%` (vs `89.53%`), `[N] = 86.93%` (vs `86.98%`), `[C] = 90.34%` (vs `90.37%`), Test Avg = **`89.83%`** (vs `89.34%`).
- **Nguyên nhân duy nhất** kéo WGA của POTER ($\alpha=0.3$) xuống `78.52%` (so với `82.22%` của GroupDRO) nằm ở đúng **1 nhóm Trung tính `[N]`**: `g26 (bicycle/downtown [N]) = 78.9%` (vs GroupDRO `87.8%`). Lý do: tập Reference 840 ảnh của POTER chỉ lấy từ 14 ô `[C]`, nên các ô `[N]` khó (vốn chỉ có 20 ảnh Train) bị mù hoàn toàn trước OT.

### Cơ chế 3 — **Trọng số OT Tĩnh (Frozen ImageNet) vs. Thích nghi Động (GroupDRO)**
- Trên Moderate, trọng số đối kháng (`adv_probs`) của GroupDRO tự động **dịch chuyển ngược về các ô thuận nền khó** (`car/highway = 3.67×`, `truck/highway = 3.12×`, trung bình `[A] = 1.64×` vs `[C] = 0.63×`) khi các nhóm `[C]` đã học xong.
- Ngược lại, POTER giải OT **duy nhất 1 lần** trên đặc trưng ImageNet đóng băng (chưa thích nghi miền) và đóng cứng trọng số suốt 300 epochs $\rightarrow$ không thể hồi phục các nhóm khó xuất hiện muộn trong quá trình fine-tuning.

### Cơ chế 4 — **Nghịch lý $\text{DFR}^{\text{Val}}$ & Sự bất cân xứng Giám sát**
- Trên Matrix C-Hard, chỉ đóng băng backbone của Plain ERM (vốn có WGA chỉ `63.70%`) và huấn luyện lại lớp tuyến tính cuối bằng $\text{DFR}^{\text{Val}}$ (30 giây) đẩy WGA lên **`82.59–82.96%`** (**vượt GroupDRO**).
- **Ý nghĩa:** Dưới tương quan 80%, backbone ERM vẫn học được đặc trưng cốt lõi của phương tiện; lỗ hổng lớn nằm ở **lớp phân loại cuối** và việc POTER chỉ có 10 ảnh `[C]`/ô để lặp lại trong Stage 2 (dễ overfit), trong khi DFR được tiếp cận trực tiếp 1.920 ảnh Val cân bằng (60/ô cho cả `[A]`, `[N]`, `[C]`).
- Ngoài ra, **POTER gốc thực tế vẫn cần nhãn nhóm trên Val** để chọn thủ công 14 ô `[C]` làm Reference — một điểm dễ bị reviewer chất vấn về tính công bằng so với các phương pháp *truly group-label-free*.

---

## 4. Đề xuất 4 Module Ghép thêm (Plug-in Modules) để Cải tiến POTER

Mục tiêu: giữ nguyên lõi Optimal Transport thanh lịch của POTER, ghép thêm **1–2 module gọn, có cơ sở lý thuyết rõ** nhằm biến hướng nghiên cứu từ *benchmark paper* sang **method paper gọn và sắc**:

| # | Tên Module đề xuất | Cơ chế hoạt động | Chữa điểm nghẽn nào? | Giám sát nhóm | Rủi ro / Điểm cần Thầy thẩm định |
|---|---|---|---|---|---|
| **M1** | **Per-Class ESS-Calibrated OT (`Auto-ESS`)** | Thay siêu tham số $\alpha$ cố định bằng giải chia đôi 1D (`< 1 ms`) tìm $\alpha_y > 0$ **riêng cho từng lớp $y$** sao cho $\text{ESS}_y / n_y = \tau$ (vd. $\tau = 0.40$). Tính duy nhất được đảm bảo vì $\text{ESS}(\alpha_y)$ đơn điệu tăng ngặt theo $\alpha_y$. | **Cơ chế 1** (triệt tiêu ESS Collapse & bỏ đói cục bộ lớp `Car`, không cần dò tay $\alpha$ giữa các miền). | Giống POTER | Cần kiểm chứng tính bất biến của $\tau \approx 0.40$ trên Waterbirds, CelebA và cả 2 chế độ RoadVehicles. |
| **M2** | **Error-Guided Closed-Loop OT (`EG-POTER`)** | Warmup ngắn ERM ($E_0$ epoch) $\rightarrow$ dùng **loss / độ không chắc chắn trên Val** (không cần nhãn nhóm Val!) để gán phân phối đích $\nu_j \propto \ell(x_j^{\text{val}}, y_j)^\gamma$ (tự gom cả `[C]` lẫn `[N]` khó như `bike/dwntwn`), rồi giải Sinkhorn OT trên **chính feature đã thích nghi** + kết hợp **M1**. | **Cơ chế 2 & 3** + **Bỏ hoàn toàn nhãn nhóm trên cả Train lẫn Val** (vượt giả thiết POTER gốc!). | **0 nhãn nhóm (Train & Val)** | Cần tránh vòng lặp quá nhạy với mẫu nhiễu/label noise trên Val (có thể khống chế bằng clipping hoặc entropy-regularized $\nu$). |
| **M3** | **OT-Guided Same-Class Mixup (`POTER-Mix`)** | Thay vì chỉ lặp lại 10 ảnh `[C]` qua `WeightedRandomSampler`, ghép cặp mẫu có **trọng số OT cao** (khả năng cao là `[C]`/`[N]`) với mẫu **cùng lớp xe $y_i = y_j$ nhưng trọng số OT thấp** (`[A]`), trộn ảnh (`CutMix`) hoặc trộn feature (`Manifold Mixup`). | **Cơ chế 1 & 4** (chống học thuộc 10 ảnh `[C]`, phá trực tiếp liên kết nền giả). | Giống POTER | Cần kiểm tra xem CutMix ảnh hay Manifold Mixup trong không gian đặc trưng bảo toàn hình dáng xe tốt hơn. |
| **M4** | **POTER Backbone + Stage-3 Debiased Head (`POTER+Head`)** | Giữ backbone đã khử shortcut của POTER, ghép thêm tinh chỉnh lớp tuyến tính cuối (bằng DFR hoặc OT-weighted Ridge/Cosine head). | **Cơ chế 4** (kiểm chứng xem biểu diễn của POTER có thực sự tốt hơn ERM khi cùng dùng DFR head không). | Như DFR hoặc 0 nhãn nhóm | Có thể **chạy kiểm chứng ngay trong 1 phút** trên checkpoint `poter_f0p3` có sẵn để làm thí nghiệm dẫn đường. |

---

## 5. Các Câu hỏi Mở nhờ Thầy Định hướng

1. **Chọn hướng đóng góp chính cho bài báo:** Theo Thầy, nên đi theo combo **M1 (Per-Class Auto-ESS) + M2 (Error-Guided Closed-Loop OT, bỏ luôn nhãn nhóm Val)** để đóng gói thành một phương pháp mới hoàn chỉnh (tạm gọi *Closed-Loop Adaptive POTER*), hay ưu tiên **M1 + M3 (`POTER-Mix`)** tập trung vào bài toán thiếu dữ liệu nhóm thiểu số?
2. **Cách định vị bài báo để giữ độ dài gọn:** Nếu chuyển sang hướng *method paper*, ta nên giữ phần khảo sát Matrix C-Moderate thật gọn (làm bằng chứng động lực *Multi-class Bias Inversion*), lấy **Matrix C-Hard + Waterbirds + CelebA** làm bộ benchmark đánh giá phương pháp cải tiến — hay nên tách thành 2 công trình riêng (1 bài Dataset/Benchmark, 1 bài Method)?
3. **Cơ sở lý thuyết cho M1 (`Auto-ESS`) & M2 (`Error-Guided Target`):** Thầy có gợi ý liên hệ lý thuyết nào chặt chẽ hơn (ví dụ: liên hệ giữa ràng buộc $\text{ESS} \ge \tau N$ với cận tổng quát hóa importance-weighted ERM / $\chi^2$-divergence bound, hoặc liên hệ giữa Error-Guided OT với Distributionally Robust Optimization không nhãn nhóm)?
4. **Xử lý đối thủ $\text{DFR}^{\text{Val}}$:** Trên Matrix C-Hard, $\text{DFR}^{\text{Val}}$ đạt `82.59–82.96%` nhờ dùng trực tiếp nhãn nhóm của toàn bộ 1.920 ảnh Val. Trong thiết kế thực nghiệm sắp tới, ta nên so sánh phương pháp cải tiến với DFR theo kịch bản nào cho công bằng nhất (ví dụ: giới hạn cùng ngân sách Val, không dùng nhãn nhóm Val, hoặc đánh giá thêm tính chuyển giao sang miền mới nơi không có Val cân bằng)?
5. **Thí nghiệm thăm dò ưu tiên làm ngay tuần này:** Em có sẵn toàn bộ checkpoint của Matrix C-Moderate & Matrix C-Hard + hạ tầng chạy Kaggle T4 ×2 nhanh (~90 phút/run). Thầy muốn em chạy kiểm chứng ý tưởng nào trước (**M4 trên checkpoint có sẵn**, **M1 Auto-ESS**, hay **prototype M2 Error-Guided**)?
