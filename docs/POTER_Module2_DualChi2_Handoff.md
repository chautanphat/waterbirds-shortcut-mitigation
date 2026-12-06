# Research Handoff: Kết quả Kiểm chứng Bước 1 (NO-GO với AFR) & Đề xuất Kiến trúc Thống nhất **Dual-$\chi^2$ POTER**

> **Kết luận ngắn sau Bước 1 (Phép thử local, 0 tốn Kaggle):**
> - **Audit #4 (GroupDRO `SD = 0.00` & DFR):** Đã xác minh **100% chuẩn xác**, không có lỗi tính toán.
> - **Phương án 2.1 (`Auto-ESS L1 + AFR Head`):** **NO-GO (Loại bỏ)** — vì `Plain ERM + AFR` đạt **`82.22 ± 1.11%`** WGA, **thắng rõ** `Auto-ESS L1 + AFR` (**`80.00 ± 2.22%`**, thua `−2.22 pp`).
> - **Hướng đề xuất đi tiếp (Phương án 2.2):** **`Dual-χ² POTER`** — ghép **Module 1 (Offline Input-Level $\chi^2$: `Auto-ESS`)** + **Module 2 (Online Loss-Level $\chi^2$: `Fast-DRO`, Levy et al., NeurIPS 2020)** trong cùng một khung hình học phân kỳ $\chi^2$, giữ gọn trong **1 giai đoạn huấn luyện Stage 2** và **không cần tập Val cân bằng để retrain head**.

---

## 1. Kết quả Kiểm toán & Phép thử Đối chứng Bước 1 (Matrix C-Hard, 3 Seeds)

### 1.1. Xác minh Audit #4 (Raw logs & SHA-256)
- **Full `metadata.csv` SHA-256 (khớp 100% mọi run):** `42e35ba2119d480f27ec3119db263d820a2aadb60fc01856bb0500d27242c216`.
- **GroupDRO `SD = 0.00` là hoàn toàn thật:** 3 seeds dừng ở 3 epoch khác nhau và nhóm tệ nhất khác nhau nhưng đều đúng `74/90 = 82.2222%`:
  - `s1`: Best Ep `248`, Test Avg `89.51%`, Worst = `g4 (car/construction_site)` (`74/90`)
  - `s2`: Best Ep `267`, Test Avg `89.48%`, Worst = `g16 (truck/highway)` (`74/90`)
  - `s3`: Best Ep `213`, Test Avg `89.03%`, Worst = `g4 (car/construction_site)` (`74/90`)
- **`DFR^Val` 3 seeds (`ddof = 1`):** `ERM-last = 82.59 ± 0.64%` (`[82.22, 82.22, 83.33]`), `ERM-best = 82.96 ± 1.28%` (`[82.22, 82.22, 84.44]`).

### 1.2. Đối chứng AFR (Qiu et al., ICML 2023) & Trần biểu diễn DFR (Zero Test Peeking)
Thực hiện đúng phương trình lồi AFR Stage-2 $\min_{\theta} \sum_i \mu_i(\gamma)\ell_{\text{CE}}(\theta^\top h_i, y_i) + \lambda\|\theta - \theta_1\|_2^2$ giải chính xác bằng L-BFGS, chọn $(\gamma, \lambda)$ trên nửa Val-tune (`960` ảnh) theo 2 chế độ: **0 nhãn nhóm (`GLF`: Worst-Class Acc)** và **Val-WGA** (cùng ngân sách Val `1.920` ảnh với DFR):

| Stage-1 Backbone | Stage-1 WGA | **+ AFR Global (0 grp lbl)** | **+ AFR Global (Val-WGA)** | **+ AFR Per-Class (0 grp lbl)** | **+ $\text{DFR}^{\text{Val}}$ Ceiling** | `Car` Rec (AFR) | `g26` (AFR) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`Plain ERM (best)`** | 63.70% | **`82.22 ± 1.11%`** `[83.3, 82.2, 81.1]` | 79.26 ± 2.57% | 81.48 ± 0.64% | 80.37% *(FP32: 82.96%)* | 86.6% | 86.7% |
| **`Plain ERM (last)`** | 60.74% | **`81.85 ± 1.70%`** `[82.2, 80.0, 83.3]` | 80.00 ± 1.92% | 81.11 ± 2.94% | 81.48% *(FP32: 82.59%)* | 86.7% | 86.7% |
| `Tuned POTER (α=0.30)` | 78.52% | 74.44 ± 5.77% | 77.41 ± 5.48% | 79.26 ± 2.31% | 81.11 ± 0.00% | 86.2% | 94.4% |
| **`Auto-ESS L1 (τ=0.35)`** | **79.26%** | **`80.00 ± 2.22%`** `[77.8, 80.0, 82.2]` | **`80.00 ± 2.22%`** | 79.63 ± 2.31% | 80.37 ± 1.28% | **87.1%** | **93.0%** |
| `Auto-ESS L1 (τ=0.43)` | 77.78% | 76.67 ± 5.88% | 80.37 ± 1.28% | 79.26 ± 2.31% | 80.37 ± 2.31% | 86.6% | 91.9% |

### 1.3. Chẩn đoán Cơ chế: Tại sao `Auto-ESS + AFR` lại thua `ERM + AFR`?
1. **Triệt tiêu tín hiệu lỗi của AFR:** AFR dựa vào độ tương phản sắc của $p_1(y \mid x)$ ở Stage 1 (`~0.99` trên `[A]` vs `~0.10` trên `[C]`/`[N]` ở Plain ERM) để tự tách nhóm thiểu số. Khi Stage 1 đã được `Auto-ESS` khử lệch một phần (`79.3%`), phân phối $p_1(y \mid x)$ trở nên phẳng hơn $\rightarrow$ trọng số $\exp(-\gamma p_1)$ không còn phân tách sạch nhóm thiểu số, dễ khuếch đại nhiễu.
2. **Trần biểu diễn của backbone tĩnh `ESS = 35%`:** Ngay cả khi gắn `DFR^Val` (dùng đủ 32 nhóm Val), backbone `Auto-ESS L1` cũng chỉ chạm **`80.37%`** (thấp hơn `ERM-last + DFR` `81.48–82.59%`). Lý do: lấy mẫu tĩnh suốt 300 epochs trên `ESS = 35%` (`1.400/4.000` ảnh hiệu dụng) làm giảm nhẹ độ đa dạng đặc trưng ở tầng biểu diễn, nên **hậu xử lý lớp tuyến tính (AFR/DFR) không thể bù lại** — ta **bắt buộc phải cải thiện trực tiếp trong quá trình huấn luyện Stage 2**.

---

## 2. Hướng Đề xuất đi tiếp: Kiến trúc **Dual-$\chi^2$ POTER** (`Auto-ESS` + `Fast-DRO`)

Thay vì chắp vá hậu xử lý (AFR), tôi đề xuất **thống nhất cả 2 module dưới cùng một khung lý thuyết phân kỳ $\chi^2$** (*Two-Level $\chi^2$-Controlled Reweighting*), gọn trong đúng **1 giai đoạn huấn luyện Stage 2**:

### 2.1. Vai trò Bổ trợ Giữa 2 Module (Cùng Hình học $\chi^2$)

| Thành phần | Tầng tác động | Công thức toán học | Nhiệm vụ cụ thể & Lý do cần nhau |
|---|---|---|---|
| **Module 1: `Auto-ESS`** *(đã chứng minh)* | **Offline — Input Sampling** *(theo từng lớp $y$)* | Giải 1D `brentq` tìm $T_y > 0$ sao cho: $\frac{\text{ESS}_y}{n_y} = \frac{1}{1 + D_{\chi^2}(\bar{w}_y \| u_y)} = \tau$ | Đưa đủ mẫu hiếm `[C]` (`3.5%` tập Train) vào mỗi mini-batch mà **không sập ESS** và **không bỏ đói lớp `Car`**. Nếu thiếu Module 1, phần lớn mini-batch không có đủ mẫu `[C]` để Module 2 khuếch đại. |
| **Module 2: `Fast-DRO`** *(Levy et al., NeurIPS 2020)* | **Online — Mini-batch Loss** *(toàn batch $B$)* | $\mathcal{L}_{\chi^2}(\theta) = \min_{\eta \in \mathbb{R}} \left\{ \eta + \sqrt{1+2\rho}\left(\frac{1}{B}\sum_{i=1}^B [\ell_i - \eta]_+^2\right)^{1/2} \right\}$ | **Tự động tắt gradient các mẫu quá dễ** (như `Motorcycle 96%`, khi $\ell_i < \eta \Rightarrow [\ell_i - \eta]_+ = 0$) và **dồn gradient động** vào đúng các mẫu đang có loss cao nhất trong batch (`car/forest`, `car/constr`, `bike/downtown [N]`) — mô phỏng `adv_probs` của GroupDRO với **0 nhãn nhóm**! |

### 2.2. Tại sao Thiết kế này Rất Gọn & Sắc cho Bài báo Rank B?
1. **Độ phức tạp mã nguồn tối thiểu (~15 dòng PyTorch):** Giải nghiệm $\eta^*$ cho bài toán đối ngẫu $\chi^2$-DRO (lồi 1D trên $B = 128$ số thực!) bằng chia đôi / sắp xếp chính xác trong **`< 0.2 ms` mỗi batch** (theo định lý bao Danskin, gradient theo $\theta$ chỉ cần giữ $\eta^*$ cố định khi gọi `.backward()`, hoàn toàn chuẩn xác như `daniellevy/fast-dro`).
2. **Câu chuyện toán học cực kỳ liền mạch:** Không phải "ghép cơ học 2 kỹ thuật rời rạc", mà là **kiểm soát $\chi^2$-divergence ở cả hai tầng** — *Offline Input $\chi^2$* (đảm bảo mẫu thiểu số xuất hiện đều trong batch) + *Online Loss $\chi^2$* (tự phân bổ lại sức học giữa các lớp và nhóm trung tính `[N]` đang khó).
3. **Không đụng tập Val trong lúc train:** Khác với `AFR` / `DFR` (phải hy sinh một tập Val cân bằng lớn để huấn luyện lại đầu ra), `Dual-χ² POTER` sửa **ngay trong Stage 2 trên tập Train**.

---

## 3. Kiểm toán Rủi ro Của `Dual-χ² POTER` (Cần Thẩm định Trước Khi Chạy!)

> Để tránh lặp lại cú vấp kiểu AFR, cần nhìn thẳng vào **3 rủi ro kỹ thuật & định vị** trước khi đốt 5 tiếng GPU Kaggle:

### Rủi ro 1 — **Hiệu ứng "Co ESS kép" (*Double-$\chi^2$ Over-Concentration*)**
- **Vấn đề:** Module 1 (`Auto-ESS`) đã co ESS đầu vào xuống $\tau = 0.35$ ($D_{\chi^2} = 1.857$). Nếu Module 2 (`Fast-DRO`) lại dùng bán kính $\rho$ quá lớn (vd. $\rho \ge 2.0$), `Fast-DRO` tiếp tục cắt bỏ 80% batch chỉ giữ top 20% mẫu loss cao nhất $\rightarrow$ **ESS tổ hợp tụt xuống $< 10\%$**, dễ overfit ngược vào 2.35% ảnh mờ/nhiễu của RoadVehicles!
- **Cách khống chế ngay từ thiết kế:**
  - Chọn **$\rho$ nhỏ và êm** ($\rho \in \{0.25, 0.50\}$, tương đương hệ số $\sqrt{1+2\rho} \in \{1.22, 1.41\}$ — chỉ dập bớt các mẫu quá dễ và khuếch đại nhẹ mẫu khó).
  - **Cân nhắc nới nhẹ $\tau$ khi ghép `Fast-DRO`:** Vì `Fast-DRO` đã tự gánh phần tăng áp lực lên mẫu khó ở tầng loss, ghép **`Auto-ESS (τ=0.43 hoặc 0.50)` + `Fast-DRO (ρ=0.50)`** có thể giữ độ đa dạng backbone tốt hơn hẳn `τ=0.35`, tránh sụt trần biểu diễn như ở Bước 1!

### Rủi ro 2 — **Định vị cạnh tranh trực diện với `Plain ERM + AFR` (`82.22%`)**
- **Câu hỏi phản biện chắc chắn sẽ gặp:** *"Trên Matrix C-Hard, `Plain ERM + AFR` đạt `82.22%` chỉ với 0 nhãn nhóm Train & Val, tại sao tôi cần `Dual-χ² POTER`?"*
- **3 mũi phản hồi cần kiểm chứng sớm:**
  1. **Mục tiêu điểm số trên Hard:** `Dual-χ² POTER` cần tiến sát hoặc vượt mốc `82%+` mà **không dùng 1.920 ảnh Val để train lại model**.
  2. **So sánh trên Matrix C-Moderate (53.5%):** Trên Moderate, ta đã biết `DFR^Val` (`78.89–80.74%`) **thua đậm** `POTER α=0.30` (`84.44%`). Cần **test nhanh `Plain ERM + AFR` trên Moderate (mất 2 phút local!)** để kiểm chứng liệu AFR cũng yếu trên Moderate giống DFR không — nếu đúng, đó là điểm nhấn cực mạnh cho bài báo!
  3. **Kịch bản Val mất cân bằng (Realistic Unbalanced Val):** `AFR` và `DFR` trên Matrix C-Hard chỉ đạt `82.2%` vì ta cho nó retrain trên **tập Val cân bằng 1.920 ảnh (60 ảnh/nhóm $\times$ 32 nhóm)**. Nếu Val ngoài thực tế cũng bị lệch tương quan như Train, `AFR` sẽ mất lợi thế hoàn toàn, còn `Dual-χ² POTER` chỉ cần bộ tham chiếu nhỏ.

### Rủi ro 3 — **Phương án Dự phòng nếu `Fast-DRO` nhạy nhiễu**
- Nếu `Fast-DRO` cấp mẫu (*sample-level*) bị hút vào 2.35% ảnh mờ/xe bị che khuất trên RoadVehicles, ta có ngay biến thể **cấp lớp (*Inter-Class Dynamic Mass* $q_y(t)$)**: chỉ cập nhật động 4 trọng số lớp $q_1 \dots q_4$ theo loss trung bình lớp (kháng nhiễu từng ảnh tuyệt đối, đánh thẳng vào lỗi `Motorcycle 96%` vs `Car 84.5%`).

---

## 4. Kế hoạch Kiểm chứng Gọn (Đề xuất Trình tự Thực thi)

1. **Bước 0 (Tùy chọn, 2 phút trên máy local — 0 tốn Kaggle):**
   - Chạy thử `Plain ERM + AFR` trên **Matrix C-Moderate** (từ 3 checkpoint ERM có sẵn trong `results/erm_roadvehicles/`) để biết chính xác AFR mạnh hay yếu ở chế độ tương quan vừa (`53.5%`).
2. **Bước 1 — Chạy 1 phiên Kaggle T4 ×2 duy nhất (~4,5–5,0 giờ, tổng 6 runs = 3 seeds × 2 nhánh):**
   - **Nhánh A (3 seeds):** **`Dual-χ² POTER`** (`Auto-ESS τ = 0.43` + `Fast-DRO ρ = 0.50`, hoặc `τ = 0.35 + ρ = 0.25` — chọn sau khi chốt bên dưới).
   - **Nhánh B (3 seeds — Ablation bắt buộc):** **`Fast-DRO (ρ = 0.50)` đơn lẻ trên Uniform ERM** (không có `Auto-ESS`) — để chứng minh 2 chiều trong Bảng Ablation:
     - `Plain ERM`: `63.70%`
     - `Vanilla POTER (α=0.10)`: `62.22%`
     - `+ Module 1 (Auto-ESS L1)` đơn lẻ: `79.26%`
     - `+ Module 2 (Fast-DRO)` đơn lẻ: *(Nhánh B)*
     - **`+ Module 1 + Module 2 (Dual-χ² POTER)`**: *(Nhánh A — kỳ vọng `81.5–83%+`!)*
3. **Bước 2 — Đóng băng siêu tham số & Xác nhận trên Matrix C-Moderate + Waterbirds** (chỉ làm sau khi Nhánh A pass rõ trên C-Hard!).

---

## 5. 3 Điểm Chốt trước khi Mình Code & Build Notebook

1. **Chốt cặp tham số `(τ, ρ)` cho Nhánh A (`Dual-χ² POTER`):**
   - *Lựa chọn 1 (Khuyên dùng — chống co ESS kép):* **`τ = 0.43` + `Fast-DRO ρ = 0.50`** (để `Auto-ESS` giữ độ đa dạng backbone cao hơn 43%, nhường phần khuếch đại mẫu khó cho `Fast-DRO`).
   - *Lựa chọn 2 (Bảo thủ quanh mốc 79.26%):* **`τ = 0.35` + `Fast-DRO ρ = 0.25`** (giữ nguyên $\tau = 0.35$ đã thắng ở L1, thêm `Fast-DRO` thật nhẹ $\rho = 0.25$).
2. **Chốt Nhánh B chạy song song trong cùng phiên Kaggle:**
   - *Lựa chọn 1 (Chuẩn Ablation Rank B):* **`Fast-DRO (ρ = 0.50)` đơn lẻ** (chứng minh không có `Auto-ESS` thì `Fast-DRO` không đủ sức kéo nhóm 3.5%).
   - *Lựa chọn 2 (So sánh 2 ứng viên Module 2):* **`Auto-ESS (τ = 0.35) + Inter-Class Dynamic Mass`** (so trực tiếp *sample-level Fast-DRO* vs *class-level Dynamic Mass*).
3. **Có chạy luôn Bước 0 (2 phút local test `ERM + AFR` trên Matrix C-Moderate)** để nắm chắc điểm yếu của AFR trước khi chốt hướng không?
