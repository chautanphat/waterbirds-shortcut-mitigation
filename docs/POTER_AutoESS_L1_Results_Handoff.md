# Research Handoff: Kết quả Auto-ESS Cấp độ 1 (Stage 1 & Stage 2) & Khung Brainstorming Cấp độ 2

> **Mục tiêu tài liệu:** Tổng hợp toàn bộ bằng chứng thực nghiệm đã hoàn tất cho **Auto-ESS Cấp độ 1** (3 seeds trên **RoadVehicles Matrix C-Hard**, cùng hyperparameter `SGD lr=1e-5, wd=1.0, bs=128, 300 epochs`, SHA-256 `42e35ba2...216`), phân tích nguyên nhân còn hụt `−2.96 pp` so với GroupDRO Oracle (`82.22%`), và mở khung **Brainstorming 4 phương án Cấp độ 2** để chọn kiến trúc cải tiến tiếp theo.

---

## 1. Tóm tắt Quyết định Go/No-Go (Executive Summary)

- **Auto-ESS Cấp độ 1 ($\tau = 0.35$, $D_{\chi^2} = 1.857$) — PASS tiêu chí cốt lõi:**
  - Đạt **`79.26 ± 1.70%` Test WGA** (Seed 3 lên **`81.11%`**) và **`89.81 ± 0.21%` Test Avg** (cao hơn GroupDRO Oracle `89.34%`).
  - Vượt **`+17.04 pp`** so với POTER mặc định ($\alpha=0.10$, `62.22%`), **`+15.56 pp`** so với Plain ERM (`63.70%`), và **vượt `+0.74 pp` so với POTER ($\alpha=0.30$) chỉnh tay (`78.52%`)** — hoàn toàn **không cần dò tay $\alpha$** và khóa chặt mọi lớp trên cùng mặt cầu $D_{\chi^2} = 1.857$.
- **$\tau = 0.43$ ($D_{\chi^2} = 1.326$) — Hơi mềm trên Matrix C-Hard:**
  - Đạt **`77.78 ± 1.11%` Test WGA** (`−1.48 pp` dưới $\tau=0.35$, `−0.74 pp` dưới $\alpha=0.30$) vì mean $\alpha_{\text{equiv}} = 0.335$ nới nhẹ hơn vùng tối ưu `0.30`.
- **Khoảng trống còn lại cần giải ở Cấp độ 2:** Còn hụt **`−2.96 pp`** so với **GroupDRO Oracle (`82.22%`)** và **`−3.33 / −3.70 pp`** so với **$\text{DFR}^{\text{Val}}$ (`82.59 / 82.96%`)**.

---

## 2. Kết quả Định lượng Đầy đủ

### 2.1. Chẩn đoán Stage 1: Xác nhận Bỏ đói Cục bộ & Hiệu chuẩn $\chi^2$ Từng lớp

| Chế độ & Phương pháp | `Car` ESS% | `Moto` ESS% | `Truck` ESS% | `Bike` ESS% | Mean $\alpha_{\text{equiv}}$ | `Bike [N]/[A]` (`g26`) |
|---|---:|---:|---:|---:|---:|---:|
| Moderate — Vanilla $\alpha=0.10$ | **4.96%** *(sập nhất)* | 7.65% | 5.63% | 9.44% | 0.100 | `2.91×` |
| Moderate — Vanilla $\alpha=0.30$ | **39.55%** *(lệch 14 pp)* | 49.25% | 42.78% | 53.52% | 0.300 | `1.63×` |
| Hard — Vanilla $\alpha=0.10$ | **5.27%** *(sập nhất)* | 5.42% | 7.32% | 7.13% | 0.100 | `11.39×` |
| Hard — Vanilla $\alpha=0.30$ | 40.46% | **37.92%** | 47.36% | 46.47% | 0.300 | `3.06×` |
| **Hard — Auto-ESS L1 ($\tau=0.43$)** | **43.00%** | **43.00%** | **43.00%** | **43.00%** | **0.3355** | **`3.23×`** |
| **Hard — Auto-ESS L1 ($\tau=0.35$)** | **35.00%** | **35.00%** | **35.00%** | **35.00%** | **0.2960** | **`3.68×`** |

*(Tính đơn điệu ngặt của $\text{ESS}(\alpha_y)$ được xác nhận 100% trên cả 8 phân phối lớp Moderate & Hard; nghiệm `brentq` khóa chính xác $D_{\chi^2} = 1/\tau - 1$ tới 4 chữ số thập phân trong `< 3 ms`.)*

### 2.2. Kết quả Stage 2 trên Matrix C-Hard (3 Seeds, `mean ± SD`)

| Phương pháp | Train Grp | Test Avg (%) | **Test WGA (%)** | $\Delta$ vs. ERM | $\Delta$ vs. $\alpha=0.30$ | `Car` / `Moto` / `Truck` / `Bike` (%) | `g26 (bike/dwn)` | `g7 (car/for)` | Gap `[A]−[C]` |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|
| Plain ERM | Không | 86.53 ± 0.24 | 63.70 ± 2.31 | — | −14.81 pp | 85.2 / 90.0 / 86.3 / 84.6 | 63.7% | 83.7% | +5.94 pp |
| POTER ($\alpha=0.10$) | Không | 87.42 ± 0.30 | 62.22 ± 2.94 | −1.48 pp | −16.30 pp | **74.2** / 92.6 / 91.4 / 91.4 | 97.0% | 74.8% | −4.12 pp |
| POTER ($\alpha=0.30$) | Không | 89.83 ± 0.28 | 78.52 ± 1.28 | +14.81 pp | — | 85.3 / 96.0 / 88.6 / 89.4 | 78.9% | 81.9% | +0.67 pp |
| **Auto-ESS L1 ($\tau=0.43$)** | Không | **89.83 ± 0.22** | 77.78 ± 1.11 | +14.07 pp | −0.74 pp | 84.7 / 96.2 / 88.9 / 89.5 | 78.9% | 80.0% | +0.79 pp |
| **Auto-ESS L1 ($\tau=0.35$)** | Không | **89.81 ± 0.21** | **79.26 ± 1.70** | **+15.56 pp** | **+0.74 pp** | 84.5 / **96.0** / 88.5 / **90.3** | **81.1%** | 80.4% | **+0.61 pp** |
| GroupDRO (Oracle) | **Có** | 89.34 ± 0.27 | **82.22 ± 0.00** | +18.52 pp | +3.70 pp | 86.3 / 93.2 / 86.3 / 91.6 | 87.8% | 86.3% | −0.84 pp |
| $\text{DFR}^{\text{Val}}$ (ERM-last) | Không* | **90.57 ± 0.32** | **82.59 ± 0.64** | +18.89 pp | +4.07 pp | 86.6 / 92.7 / 88.8 / 94.2 | 87.8% | 85.6% | −0.23 pp |
| $\text{DFR}^{\text{Val}}$ (ERM-best) | Không* | 90.29 ± 0.26 | **82.96 ± 1.28** | +19.26 pp | +4.44 pp | 86.7 / 92.5 / 87.9 / 94.1 | 87.8% | 87.0% | +0.16 pp |

*\*$\text{DFR}^{\text{Val}}$ dùng toàn bộ 1.920 ảnh Val cân bằng 32 nhóm để train lại lớp tuyến tính cuối.*

**Chi tiết từng seed của `Auto-ESS L1 (τ=0.35)`:**
- **Seed 1:** Best Ep `293` | Val WGA `80.00%` | Test Avg `89.79%` | Test WGA **`77.78%`** (`g7 car/forest [C]`) | `g26 = 83.33%`
- **Seed 2:** Best Ep `283` | Val WGA `80.00%` | Test Avg `89.62%` | Test WGA **`78.89%`** (`g26 bike/dwntwn [N]`) | `g26 = 78.89%`
- **Seed 3:** Best Ep `290` | Val WGA `81.67%` | Test Avg `90.03%` | Test WGA **`81.11%`** (`g4 car/constr [C]`) | `g26 = 81.11%`

![Heatmap 4x8 của Auto-ESS Level 1 trên Matrix C-Hard](../results/auto_ess_l1/matrix_c_hard/auto_ess_l1_matrix_c_hard_4x8_heatmaps.png)

---

## 3. Phân tích Chẩn đoán: Tại sao vẫn hụt `−2.96 pp` so với GroupDRO?

Ba bằng chứng trực tiếp từ `val.csv` và **Confusion Matrix** của `Auto-ESS L1 (τ=0.35)` cho thấy rõ điểm nghẽn hiện tại:

### Bằng chứng 1 — **Không hề có suy giảm cuối kỳ (Loại bỏ Biến thể 2A — ESS Annealing!)**
- Quỹ đạo `Val WGA` ở các mốc epoch `100 → 200 → 299`:
  - Seed 1: `48.3% → 66.7% → 78.3%` (`best_ep = 293`)
  - Seed 2: `55.0% → 70.0% → 76.7%` (`best_ep = 283`)
  - Seed 3: `58.3% → 75.0% → 81.7%` (`best_ep = 290`)
- Gap `[A]−[C]` vẫn **dương nhẹ (`+0.61 pp`)**, và 3 nhóm tệ nhất vẫn là nhóm `[C]`/`[N]`:
  `g7 (car/forest [C]) = 80.4%`, `g4 (car/constr [C]) = 81.1%`, `g26 (bike/dwntwn [N]) = 81.1%`.
- **Kết luận chẩn đoán:** Mô hình **không bị đảo ngược lệch về cuối** trên Matrix C-Hard $\rightarrow$ **Biến thể 2A (ESS Annealing nới $\tau \to 0.85$ về cuối) sẽ làm yếu thêm `[C]`/`[N]` và KHÔNG phải thuốc đúng bệnh!**

### Bằng chứng 2 — **Mất cân bằng Lớn giữa Các Lớp trong Confusion Matrix (`Motorcycle` áp đảo `96.0%`!)**
Ma trận nhầm lẫn trung bình 3 seeds của `Auto-ESS L1 (τ=0.35)` (mỗi hàng có đúng `720` ảnh Test):

| Thực tế \ Dự đoán | `Car` | **`Motorcycle`** | `Truck` | `Bicycle` | Recall (%) | So với GroupDRO |
|---|---:|---:|---:|---:|---:|---:|
| **`Car`** | 608.3 | **31.7** | **71.7** | 8.3 | **84.5%** | `−1.8 pp` |
| **`Motorcycle`** | 7.0 | **691.3** | 5.3 | 16.3 | **96.0%** | **`+2.8 pp`** *(quá cao!)* |
| **`Truck`** | 66.7 | 10.0 | 637.0 | 6.3 | 88.5% | `+2.2 pp` |
| **`Bicycle`** | 1.7 | **64.7** | 3.7 | 650.0 | 90.3% | `−1.3 pp` |

> **Phát hiện mấu chốt cho Brainstorming:**
> Lớp **`Motorcycle`** quá dễ nhận diện nên đạt recall **`96.0%`** và **"hút" tới `96.4` mẫu dương tính giả** từ hai lớp yếu nhất (`31.7` từ `Car` + `64.7` từ `Bicycle`)! Trong khi đó `Auto-ESS L1` hiện đang:
> 1. Ép **tổng trọng số 4 lớp bằng nhau cứng `25% / 25% / 25% / 25%`** (không giảm tỷ trọng cho `Motorcycle` đã bão hòa ở 96% để dồn cho `Car` đang kẹt 84.5%).
> 2. Giữ nguyên **feature ImageNet tĩnh từ epoch 0**, hoàn toàn mù trước việc classifier đang nhầm `car/forest`, `car/constr` và `bike/dwntwn` sang `Motorcycle` và `Truck`!

### Bằng chứng 3 — **Nút thắt dữ liệu `10 ảnh/ô [C]` trên nhóm `Car`**
- Cả 3 nhóm `Car` yếu nhất đều là `car/forest [C]` (`80.4%`, 10 ảnh Train), `car/constr [C]` (`81.1%`, 10 ảnh Train), `car/dwntwn [A]` (`82.6%`) — vừa bị nhầm với `Truck` (71.7 mẫu), vừa bị `Motorcycle` hút (31.7 mẫu).

---

## 4. Khung Brainstorming Cấp độ 2: 4 Hướng Giải pháp Đánh Trúng Nút Thắt

Mục tiêu: Đẩy WGA từ **`79.26%`** vượt qua mốc **GroupDRO Oracle (`82.22%`)** mà **không dùng nhãn nhóm Train** (và tốt nhất bỏ luôn nhãn nhóm Val), giữ cơ chế toán học gọn, sạch để viết thành đóng góp chính cho bài báo.

### Hướng A — **Biến thể 2B: Closed-Loop Feature + Error-Guided OT (`EG-AutoPOTER`)** *(Mạnh nhất về mặt học thuật)*
- **Cơ chế:**
  1. Warmup $E_0$ epoch (vd. `100` epoch đầu dùng `Auto-ESS L1 (τ=0.35)`).
  2. Định kỳ mỗi $K$ epoch (vd. $K = 50$ hoặc 1 lần cập nhật tại ep 100 & ep 200):
     - Trích lại feature **đã thích nghi** $\phi_t(x)$ từ chính backbone đang train.
     - Xây phân phối đích $\nu_j^{(t)}$ trên Val **dựa vào lỗi mô hình** (không cần nhãn nhóm Val!): $\nu_j^{(t)} \propto \ell_t(x_j^{\text{val}}, y_j)^\gamma$ $\rightarrow$ tự động dồn khối lượng đích vào đúng các vùng đang bị nhầm (`car/forest`, `car/constr`, `bike/dwntwn`)!
     - Giải lại Sinkhorn OT trên $\phi_t(x)$ $\rightarrow$ khóa $\chi^2$-sphere từng lớp bằng `Auto-ESS (τ=0.35)` $\rightarrow$ làm mượt trọng số bằng EMA: $w^{(t)} = (1 - \beta) w^{(t-1)} + \beta w_{\text{OT}}^{(t)}$.
- **Tại sao đánh trúng bệnh:** Giải quyết cùng lúc **feature tĩnh**, **điểm mù `[N]`**, và **loại bỏ hoàn toàn yêu cầu nhãn nhóm trên cả Train lẫn Val** (vượt trần giả thiết của POTER gốc & DFR!).
- **Rủi ro cần bàn:** Nếu chỉ dùng loss Val có dễ nhạy với mẫu nhiễu/mờ (2.35% ảnh khó) không? Cách chặn: kẹp trần trọng số $\nu_j$ hoặc trộn $(1-\lambda)\,\text{Uniform} + \lambda\,\text{ErrorWeight}$.

### Hướng B — **Class-Dynamic Mass & Loss-Guided Margin (`Inter-Class Auto-ESS`)** *(Gọn nhất, đánh thẳng vào lỗi `Motorcycle 96% vs Car 84.5%`!)*
- **Cơ chế:**
  - `Auto-ESS L1` mới cân bằng **trong nội bộ từng lớp** (*intra-class* $\text{ESS}_y/n_y = \tau$), còn giữa các lớp (*inter-class*) vẫn gán cứng $P(y) = 1/4$ (và cùng 1 $\tau$).
  - Bổ sung cập nhật **trọng số lớp động** (không cần nhãn nhóm!) kiểu GroupDRO ở **cấp độ lớp $y$** (chỉ 4 số $q_1, \dots, q_4$!):
    $$q_y^{(t)} \propto q_y^{(t-1)} \exp\!\left(\eta_c \, \bar{\ell}_y^{\text{val}}(t)\right)$$
  - Lớp `Motorcycle` có loss thấp tự giảm tỷ trọng lấy mẫu (vd. `25% → 16%`), nhường ngân sách gradient sang `Car` (`25% → 33%`) và `Bicycle`/`Truck` — kết hợp trực tiếp với `Auto-ESS L1 (τ=0.35)` bên trong mỗi lớp!
- **Tại sao rất thú vị:** Chỉ thêm ~15 dòng code, **0 nhãn nhóm**, đánh thẳng vào phát hiện từ Confusion Matrix (`Motorcycle` nuốt 96.4 FP của `Car` & `Bike`), có thể ghép song song với Hướng A!

### Hướng C — **Auto-ESS + OT-Guided Same-Class Mixup (`AutoPOTER-Mix`)** *(Đánh vào nút thắt 10 ảnh `[C]`)*
- **Cơ chế:** Giữ `Auto-ESS L1 (τ=0.35)`, trong mỗi batch ghép cặp mẫu có trọng số OT cao ($w_i > \text{med}$) với mẫu **cùng lớp xe ($y_i = y_j$)** có trọng số OT thấp ($w_j < \text{med}$) và trộn bằng **Manifold Mixup** (trộn feature tầng giữa) hoặc **CutMix** giữ nguyên nhãn $y$.
- **Tại sao đánh trúng bệnh:** Nhân đa dạng 10 ảnh `car/forest [C]` & `car/constr [C]` lên hàng trăm biến thể nền thay vì lặp lại y nguyên 10 JPEG suốt 300 epochs.

### Hướng D — **Thí nghiệm Thăm dò Miễn phí (1 phút local): `Auto-ESS L1 Backbone + Debiased Head`**
- **Cơ chế:** Trước khi chạy thêm 5 tiếng Kaggle, ta có thể lấy ngay checkpoint `poter_auto_ess_t0p35_s1..3` (trong file `.zip` trên Desktop) chạy thử **DFR / Val-Loss Linear Probing** trong ~1 phút để trả lời 1 câu hỏi cực quan trọng:
  - *Backbone của `Auto-ESS L1 (τ=0.35)` đã đạt tiềm năng WGA `84–85%` (chỉ bị kẹt ở lớp linear cuối bị lệch về `Motorcycle`), hay chính backbone vẫn cần Cấp độ 2B để cải thiện biểu diễn?*

---

## 5. 5 Câu hỏi để Brainstorming ngay bây giờ

1. **Giữa 2 nguyên nhân chính — (i) feature OT tĩnh không thấy lỗi classifier (`Hướng A: 2B Closed-Loop`) vs. (ii) phân bổ tài nguyên cứng giữa 4 lớp (`Hướng B: Inter-Class Dynamic Mass`) — nên gộp cả A + B thành 1 module thống nhất (`Closed-Loop Auto-ESS`) hay tách riêng để làm bảng Ablation sạch (`L1` → `+ Inter-Class` → `+ Closed-Loop OT`)?**
2. **Về tính "không cần nhãn nhóm Val":** Nếu Hướng A dùng **Error-Guided Val Target** (chỉ cần nhãn lớp $y$ trên Val, **0 nhãn nhóm trên cả Train & Val**), đây sẽ là điểm bán hàng mạnh nhất để vượt mặt cả **POTER gốc** lẫn **$\text{DFR}^{\text{Val}}$** (vốn bắt buộc có nhãn 32 nhóm trên Val). Ta có nên lấy **Zero Group Labels (Train + Val)** làm tuyên ngôn chính của phương pháp mới không?
3. **Nên kiểm tra nhanh Hướng D (`Auto-ESS Backbone + Linear Head`) trước không?** Mất ~2 phút để biết chính xác trần biểu diễn hiện tại của `Auto-ESS L1` so với `ERM Backbone + DFR (82.96%)`!
4. **Hội tụ ở `lr = 1e-5`:** Quan sát thấy trên Matrix C-Hard (4.000 ảnh = ít bước cập nhật hơn 1.8× so với Moderate 7.200 ảnh), ở epoch 299 `Val WGA` vẫn đang đi lên (`best_ep = 283–298`). Ta có nên giữ cứng 300 epochs để so sánh 1-1 tuyệt đối với bảng Matrix C-Hard đã chạy không? *(Khuyến nghị: **CÓ** — giữ cứng 300 epochs, `lr=1e-5, wd=1.0` để mọi cải thiện đều 100% do module mới chứ không do tăng thời gian train!)*
5. **Mở rộng sang Waterbirds & Matrix C-Moderate:** Khi chọn xong thiết kế Cấp độ 2 và vượt mốc `82%+` trên Matrix C-Hard, bộ benchmark tối giản nhưng đủ nặng ký cho bài báo sẽ là **3 điểm test: Waterbirds (4g) + RoadVehicles Moderate (32g) + RoadVehicles Hard (32g)** — dùng **duy nhất 1 giá trị mặc định $\tau = 0.35$** cho cả 3!
