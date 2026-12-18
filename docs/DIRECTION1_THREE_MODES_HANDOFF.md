# Handoff Ý tưởng & Triển khai — Hướng 1: Khung Chẩn đoán 3 Chế độ Thất bại cho OT Cân bằng Lớp Đa lớp

> **Ngày lập:** 09/12/2026  
> **Bản thảo mục tiêu:** `paper_ot_diagnostics/main.tex` — *Diagnosing Class-Balanced Optimal Transport Reweighting: Concentration, Coverage, and Temperature Selection*  
> **Mục tiêu nộp:** Hội nghị **CORE B** cạnh tranh cao (**14–15 trang LNCS** tính cả tài liệu tham khảo + bản đọc kèm `extended.pdf`)  
> **Trạng thái hiện tại:** **GO (0-GPU Scoped Submission Ready)** — đã hợp nhất **252 runs**, kiểm định **10/10 unit tests**, biên dịch sạch **`main.pdf` (15 trang)** & **`extended.pdf` (23 trang)**, đóng gói sạch **Overleaf ZIP** & **Anonymous Artifact ZIP** (`0` rò rỉ ẩn danh).

---

## 1. Ý tưởng cốt lõi & Chuyển đổi định vị (Framing)

### Nguồn gốc ý tưởng
Xuất phát từ việc quan sát **POTER** (dùng tập validation reference $\mathcal{D}_{\mathrm{ref}}$ để tính trọng số OT trên bài toán nhị phân $2\times 2$), mở rộng sang bài toán đa lớp nhiều ngữ cảnh $K\times M$ (xây testbed có kiểm soát **RoadVehicles $4\times 8$** kèm kiểm chứng ảnh thật **NICO++95 / NICO++ B2 $6\times 6$**), phát hiện POTER sập nặng khi sang đa lớp và tìm ra cơ chế hiệu chỉnh độ tập trung trọng số.

### Tại sao đóng khung thành **Hướng 1 (3 Chế độ Thất bại)** thay vì "Tạo Benchmark mới + Optimize POTER"?
Cùng một kho thực nghiệm (>250 runs), nhưng thay đổi định vị giúp né trọn **4 cái bẫy phản biện chí mạng**:
1. **Né bẫy "tự đẻ benchmark để tự thắng":** RoadVehicles $4\times 8$ đóng vai trò *testbed kiểm soát có source provenance* song hành cùng **ảnh thật NICO++ B2**, không phải bài Dataset Track đòi Human Audit / bản quyền tái phát hành ảnh gốc.
2. **Né bẫy bài Method "ghép A + B" & tử huyệt Label Noise:** Không bán Auto-ESS + Fast-DRO như thuật toán SOTA mới $\Rightarrow$ không bị bắt lỗi thua AFR (`67.3%`) hay Tuned $\alpha$ (`81.5%`) và không bị bắt buộc chạy thêm thí nghiệm label noise của POTER gốc.
3. **Né bẫy "toán cổ điển":** Thay vì tuyên bố phát minh định lý mới từ phân rã Kish/stratified ESS cổ điển, dùng nó cùng giải tích lồi & thống kê hữu hạn mẫu làm **khung chẩn đoán thống nhất** giải thích **3 hiện tượng thực nghiệm phản trực giác**.
4. **Biến kết quả âm/hòa thành điểm cộng khoa học:** Car-rare có seed âm, NICO++ parent âm (`-0.67` pp), độ phủ tăng nhưng WGA giảm, `17` nhóm tăng / `15` nhóm giảm, hay `Local T=1` thắng ở RV nhưng sập ở B2 đều trở thành **bằng chứng trực tiếp** khẳng định luận điểm của bài.

---

## 2. Khung Lý thuyết Hoàn chỉnh cho 3 Chế độ Thất bại

Ba chế độ thất bại tương ứng 1-1 với **3 quyết định vận hành** trong cùng một pipeline OT cân bằng lớp:
1. **Đặt mục tiêu độ tập trung bao nhiêu?** $\rightarrow$ Chế độ 1 (*Concentration*)
2. **Xác suất thực sự dồn vào ảnh/nguồn/nhóm nào?** $\rightarrow$ Chế độ 2 (*Exposure & Coverage*)
3. **Chọn hoặc chuyển giao nhiệt độ $T$ từ validation có đáng tin không?** $\rightarrow$ Chế độ 3 (*Selection & Transfer*)

---

### Chế độ 1: Sập độ tập trung hai phía (*Quá sắc vs. Quá phẳng*) & Phân tích $C_{\mathrm{ref}}$
* **Trạng thái trong bài:** **Đã chứng minh & đã tích hợp đầy đủ** trong `sections/04_math_analysis.tex` và `sections/08_appendix.tex` (`tab:app_rcc_p0`).
* **Cơ chế toán học:**
  * Phân rã ESS phân tầng chính xác dưới khối lượng lớp cố định $q_y = \sum_{i: y_i=y} p_i$:
    $$\frac{1}{E} = \sum_{y=1}^{K} \frac{q_y^2}{n_y e_y}, \qquad E \le E_{\max} \triangleq \left(\sum_{y=1}^{K} \frac{q_y^2}{n_y}\right)^{-1}, \qquad \frac{E}{E_{\max}} = \left(\sum_{y=1}^{K} \frac{a_y}{e_y}\right)^{-1}$$
    với $a_y = \frac{q_y^2/n_y}{\sum_j q_j^2/n_j}$. Dưới cân bằng lớp $q_y = 1/K$, trần khả thi thu gọn về $E_{\max}/N = \mathrm{HM}(n)/\mathrm{AM}(n) \le 1$.
  * **Lỗi hai phía:**
    - *Quá sắc:* Giữ nguyên $\alpha=0.10$ của POTER từ $2\times 2$ sang $K\times M$ ép trọng số dồn vào nhúm ảnh cực nhỏ (chỉ lộ `809/4,000` ảnh trên RV Hard; WGA tụt ngang/dưới ERM).
    - *Quá phẳng:* Đòi global ESS danh nghĩa `43%` của $N$ khi $E_{\max}/N = 58.5\%$ (RV $8\times$) hoặc $53.3\%$ (NICO++ B2) thực chất là đòi `73.5%–80.6%` trần, làm phẳng mọi lớp về `70.5%–81.9%` within-class ESS và xóa nhòa tín hiệu OT.
  * **Giới hạn bất biến của $E/E_{\max}$ & Chỉ số tham chiếu $C_{\mathrm{ref}}$ (RCC):**
    - Vì $a_y \propto q_y^2/n_y$, nhân bản đồng đều các mẫu trong một lớp (giữ nguyên $q_y, e_y$) vẫn làm thay đổi $E/E_{\max}$ (ví dụ $n=(4,4)\to(4,8)$ với $e=(1,1/2)$ đổi $E/E_{\max}$ từ $2/3 \to 3/4$; phản ví dụ 2 lớp $e=(0.2, 0.8)$ làm $E/E_{\max}$ dao động gần $3\times$: `0.216 → 0.320 → 0.615`).
    - Định nghĩa nồng độ tương đối theo phân phối tham chiếu $p_{0,i} = q_{y_i}/n_{y_i}$ qua Pearson $\chi^2$:
      $$C_{\mathrm{ref}}(p) \triangleq \frac{1}{1 + D_{\chi^2}(p \parallel p_0)} = \left(\sum_{y=1}^{K} \frac{q_y}{e_y}\right)^{-1} \le 1$$
      đạt dấu bằng khi và chỉ khi $p=p_0$, bất biến tuyệt đối dưới nhân bản đồng đều theo lớp ($|\Delta T| = 0.00000$), và trùng với $E/E_{\max}$ khi $q_y/n_y$ không đổi hoặc mọi $e_y$ bằng nhau.
  * **Kết luận Gate 2 (CPU P0 Audit):** Trên 3 tập điểm OT thật đã chuẩn hóa median–MAD (`NICO++ B2`, `RV 8× truck-rare`, `RV 8× car-rare`), bộ giải `RCC` ($C_{\mathrm{ref}}=\tau$) gần trùng tuyệt đối với `Global Matched` ($E/E_{\max}=\tau$): **TV = `0.44%`, `0.22%`, `1.19%`** ở $\tau=0.43$ ($r \ge 0.9995$; tối đa `≤ 2.55%` trên toàn dải $\tau \in [0.10, 0.70]$), vì chuẩn hóa median–MAD đã giữ $\mathrm{SD}(e_y) \approx 3.3\text{--}5.0$\,pp. Chỉ khi phân tán điểm giữa các lớp dị chất, `RCC` mới tách mạnh khỏi `Matched` (`6.2%–7.8%` khi scale 1 lớp trên dữ liệu thật; `10.6%–18.0%` trên sweep $8\times\text{--}16\times$). Do đó **giữ `RCC` làm chẩn đoán CPU trước huấn luyện, không tốn GPU train bản gần trùng**.

---

### Chế độ 2: Nghịch lý độ phủ nguồn & Đánh đổi nhóm (*Exposure / Coverage Paradox*)
* **Trạng thái hiện tại:** Thực nghiệm đã tích hợp đầy đủ trong `sections/06_source_audit.tex`. **Phần chứng minh toán học (3 Mệnh đề 2A–2C dưới đây) đã chốt xong — sẵn sàng chèn gọn vào `06_source_audit.tex` + viết unit tests nếu muốn nâng độ chặt lý thuyết.**
* **Bộ 3 Mệnh đề chứng minh:**
  1. **Mệnh đề 2A (Bất khả định danh nhóm — *Permutation Non-Identifiability*):** $E(p)$, $E/E_{\max}$, $C_{\mathrm{ref}}(p)$ và $U(p;N) = \sum_{i=1}^N [1-(1-p_i)^N]$ đều bất biến dưới mọi phép hoán vị trọng số trong từng lớp $y$. Do đó cùng một giá trị tập trung/độ phủ có thể che giấu các mức khối lượng nhóm nghịch pha $q_{S_y}$ hoàn toàn trái ngược; đồng thời biên Cauchy–Schwarz $|r(S_y)-\pi_{S_y}| \le \sqrt{(1/e_y-1)\pi_{S_y}(1-\pi_{S_y})}$ ép độ làm giàu nhóm nghịch pha về $0$ khi $e_y \to 1$.
  2. **Mệnh đề 2B (Nghịch lý độ phủ — *Schur-Concavity vs. Monotone Score Drift*):**
     - Hàm $g(x) = 1 - (1-x)^N$ có $g''(x) = -N(N-1)(1-x)^{N-2} < 0$ ($N \ge 2$) $\Rightarrow$ $U(p;N) = \sum_i g(p_i)$ là **hàm Schur-lõm ngặt** (*strictly Schur-concave*), nên mọi thao tác làm phẳng phân phối (tăng $T$) **luôn làm tăng ngặt $U(p;N)$**, đạt cực đại tại phân phối đều $p_i=1/N$.
     - Đồng thời, trong họ mũ không cắt $r_{y,i}(T) \propto \exp(-f_{0,i}^{(y)}/T)$,
       $$\frac{d}{dT}\,\mathbb{E}_{r_y(T)}\!\left[f_0^{(y)}\right] = \frac{1}{T^2}\,\mathrm{Var}_{r_y(T)}\!\left(f_0^{(y)}\right) \ge 0,$$
       tức tăng $T$ **đẩy xác suất ra khỏi vùng điểm OT thấp** (nơi tập trung nhóm nghịch pha) về vùng đa số.
     - $\Rightarrow$ Xung đột giữa tính Schur-lõm của $U$ và điều kiện làm giàu nhóm nghịch pha là **nguyên nhân toán học trực tiếp** giải thích vì sao `Global Nominal` có độ phủ kỳ vọng *cao hơn* (`1,027` vs `918` trên truck-rare; `2,682` vs `2,289` trên B2) nhưng WGA lại *thấp hơn* (`-7.41` pp và `-4.67` pp).
  3. **Mệnh đề 2C (Cận cấu trúc hai tầng — *Structural Scarcity Bound*):**
     $$U_{g,\mathrm{src}}(p;M) \le \min\!\big(S_g,\, U_g(p;M),\, M q_g\big) \le \min(S_g, n_g),$$
     suy trực tiếp từ $1-(1-x)^M \le \min(1, Mx)$ và tính dưới cộng $1-(1-\sum_j p_j)^M \le \sum_j [1-(1-p_j)^M]$. Bất đẳng thức này phân tách rạch ròi **bỏ đói do sampler** (`car/downtown`: $n_g=190$ bị ép còn $U_g=14.0$) khỏi **khan hiếm cấu trúc dữ liệu** ($n_g=2 \Rightarrow$ mọi sampler bị chặn cứng $\le 2$).

---

### Chế độ 3: Thất bại chuyển giao & Bẫy chọn $T$ trên tập validation nhỏ (*Selection & Transfer Failure*)
* **Trạng thái hiện tại:** Thực nghiệm E2 đã tích hợp đầy đủ trong `sections/05_results.tex`. **Phần chứng minh toán học (2 Mệnh đề 3A–3B dưới đây) đã chốt xong — sẵn sàng chèn gọn vào `05_results.tex` + viết unit tests.**
* **Bộ 2 Mệnh đề chứng minh:**
  1. **Mệnh đề 3A (Phụ thuộc CGF dưới chuyển giao $T$ cố định):** Với hàm sinh tích lũy thực nghiệm $\psi_y(\lambda) = \log\!\left(\frac{1}{n_y}\sum_{i\in\mathcal{D}_y} e^{\lambda f_{0,i}^{(y)}}\right)$,
     $$e_y(T) = \exp\!\big(2\psi_y(-1/T) - \psi_y(-2/T)\big).$$
     Hai phân phối có **cùng median và cùng MAD** vẫn có thể có hình dạng đuôi trái khác hẳn nhau $\Rightarrow$ một nhiệt độ $T$ cố định **không bảo toàn** $e_y(T)$ hay $E/E_{\max}$ khi chuyển phân bổ (thực nghiệm: $T=1$ cho `16.08%` trần trên RV truck-rare nhưng đổi sang `20.57%` trên B2 và tụt WGA còn `56.67%`, seed 3 sập `50%`).
  2. **Mệnh đề 3B (Lượng tử hóa & Cận tỷ số tín hiệu/nhiễu của Val-WGA hữu hạn mẫu):** Với $m$ ảnh validation mỗi nhóm trên $G$ nhóm ($m=10, G=36$ ở B2; $m=30, G=32$ ở RV):
     - $\widehat{\mathrm{WGA}}_{\mathrm{val}} = \min_g (k_g/m)$ bị lượng tử hóa theo bước nhảy $\Delta = 1/m$ (`10.0` pp trên B2; `3.33` pp trên RV).
     - Theo Jensen, $\mathbb{E}[\min_g \widehat{p}_g] \le \min_g p_g$ (thiên lệch âm tăng theo $G$).
     - Độ lệch chuẩn nhị thức một nhóm $\sigma_g = \sqrt{p_g(1-p_g)/m}$ tại $m=10, p_g=0.60$ là **$\sigma_g \approx 15.49$\,pp** — lớn gần **$4\times$** chênh lệch thật `4.00` pp giữa `Matched` (`61.33%`) và `Local T=3.36` (`57.33%`) trên B2 (để $\sigma_g \le 4$\,pp cần $m \ge 150$ ảnh/nhóm). Đây là lý do định lượng giải thích việc cả 3 seeds đều hòa ở `60%` val WGA (`5–20` epoch đồng hạng) và chọn nhầm điểm biên quá phẳng `T=3.36`.

---

## 3. Tổng hợp Số liệu Thực nghiệm Đã Kiểm chứng (Unified Ledger: 252 Runs)

| Phân bổ / Thiết lập | Arm đối chứng (cố định Fast-DRO $\rho=0.50$ trừ khi ghi CE) | $E/E_{\max}$ (%) | Test WGA (%) | Worst-4 (%) | Avg (%) | Ghi chú chẩn đoán |
|---|---|---:|---:|---:|---:|---|
| **RV 8× truck-rare** *(disjoint 960/420, 3 seeds)* | Global Nominal ($\tau=0.43$) | 73.5 | 60.37 ± 1.70 | 65.83 ± 0.28 | 83.26 | Phủ `1,027` ảnh, conflict mass `6.94%` |
| | **Global Matched ($E/E_{\max}=43\%$)** | 43.0 | **67.78 ± 4.01** | **71.57 ± 1.53** | 85.30 | **+7.41 pp WGA** (`+3.33, +10.00, +8.89`), phủ `918` ảnh, conflict `10.18%` |
| | Local search $T=1$ (9 fits, endpoint) | 16.1 | 71.11 | -- | 85.66 | Thắng Matched `+3.33` pp tại nguồn, nhưng là điểm biên trái |
| **RV 8× car-rare** *(disjoint 960/420, 3 seeds)* | Global Nominal / Global Matched | 73.5 / 43.0 | 55.19 / 58.89 | 63.70 / 66.30 | 83.44 / 81.64 | **+3.70 pp WGA** (`+7.78, -2.22, +5.56`), Avg `-1.79` pp (báo trung thực) |
| **NICO++ B2 (ảnh thật, 12×)** *(360/360/1,800, 3 seeds)* | Global Nominal ($\tau=0.43$) | 80.6 | 56.67 ± 3.06 | 63.33 ± 1.44 | 84.65 | Phủ `2,682` ảnh, conflict mass `20.44%` |
| | **Global Matched ($E/E_{\max}=43\%$)** | 43.0 | **61.33 ± 1.15** | **66.67 ± 1.61** | 84.72 | **+4.67 pp WGA** (`+2, +6, +6`), Worst-4 `+3.33` pp CI `[2.62, 4.05]`, phủ `2,289` ảnh, conflict `24.46%` |
| | Per-Class ($\tau=0.43$) | 43.0 | 59.33 | 64.67 | 84.81 | Khác nhẹ `Matched` dù cùng aggregate ESS |
| | Transferred $T=1$ (từ RV) | 20.6 | 56.67 | 61.67 | 81.74 | Gãy transfer: seed 3 rơi `50%`, Avg `-2.98` pp |
| | Local search $T=3.36$ (9 fits, endpoint) | 82.2 | 57.33 | 63.33 | 84.48 | Hòa val `60%` với Matched ở 3/3 seeds, thua test **-4.00 pp ở 3/3 seeds** |
| **NICO++95 parent (ảnh thật, 3.87×)** | Fixed-$\alpha$ CE $\to$ Per-Class CE | -- | 32.67 $\to$ 51.33 | -- | 76.22 $\to$ 82.56 | **+18.67 pp dưới CE thuần** |
| | Global Nominal / Matched (+DRO) | 50.9* / 43.0* | 60.00 / 59.33 | 65.83 / 65.67 | 85.93 / 85.81 | Đối chứng lệch nhẹ âm `-0.67` pp (báo trung thực) |
| **RV Hard (CE-only, 32 nhóm)** | Fixed-$\alpha=0.10$ CE $\to$ Per-Class CE | -- | 62.22 $\to$ 77.78 | 69.17 $\to$ 80.56 | -- | **+15.56 pp dưới CE thuần**; phủ `809 → 1,995` ảnh (32/32 nhóm tăng) nhưng **17 nhóm tăng / 15 nhóm giảm** |
| **CPU P0 RCC ($C_{\mathrm{ref}}=0.43$)** | RCC vs Global Matched (B2 / truck / car) | 45.4 / 42.0 / 42.6 | *(CPU P0)* | *(CPU P0)* | *(CPU P0)* | **TV = `1.19%` / `0.44%` / `0.22%`** ($r \ge 0.9995$); dị chất $8\times\text{--}16\times$: **TV = `10.6%–18.0%`** |

---

## 4. Kho Tài sản Đã Sẵn sàng trong Repo

| Hạng mục | Đường dẫn chính xác | Trạng thái |
|---|---|---|
| **Bản chính nộp hội nghị (15 trang LNCS)** | `paper_ot_diagnostics/main.pdf` (`main.tex`) | Đã compile sạch, 0 lỗi, 0 missing refs/cites |
| **Bản mở rộng kèm Appendix (23 trang)** | `paper_ot_diagnostics/extended.pdf` (`extended.tex`) | Đã compile sạch, 0 tràn bảng |
| **Gói Overleaf nộp bài** | `paper_ot_diagnostics_coreb_overleaf.zip` | 21 files (~205 KB), 0 lỗi ẩn danh |
| **Gói Artifact ẩn danh nộp kèm** | `revision_ot_diagnostics/anonymous_artifact_package.zip` | 274 files (~2.93 MB), 0 rò rỉ ẩn danh |
| **Code Sampler (gồm RCC / $C_{\mathrm{ref}}$)** | `baselines/poter/ot_reweight.py` | Giữ nguyên 100% hàm cũ + thêm `compute_rcc_weights` |
| **Unit Tests (Gate 1 + P0 Math)** | `revision_ot_diagnostics/tests/test_p0_math_and_sampler.py`<br>`revision_ot_diagnostics/tests/test_rcc_gate1.py` | **10/10 PASSED** |
| **Unified Ledger & Audit tự động** | `revision_ot_diagnostics/build_unified_ledger.py`<br>`revision_ot_diagnostics/evidence/unified_run_ledger.csv`<br>`revision_ot_diagnostics/evidence/unified_claim_audit.json` | 252 runs, 0 sai lệch số liệu |
| **P0 RCC Audit Script & Dữ liệu** | `revision_ot_diagnostics/run_p0_rcc_gate2_audit.py`<br>`revision_ot_diagnostics/evidence/p0_rcc_*.csv/.json` | Đã kiểm chứng trên 3 tập thật + 4 sweep dị chất |
| **Script đóng gói nộp bài** | `revision_ot_diagnostics/build_submission_packages.py` | Tự kiểm tra ẩn danh toàn diện trước khi xuất ZIP |
| **Checklist nghiệm thu** | `revision_ot_diagnostics/STOP_GO_CHECKLIST.md` | Trạng thái **GO** |
| **Dự phòng Rebuttal (chỉ chạy nếu reviewer hỏi)** | `revision_ot_diagnostics/build_e4_ce_notebook.py` | Notebook Kaggle 6 runs CE-only truck-rare (~2.7h 2×T4) |

---

## 5. Việc cần làm tiếp theo (Nếu muốn nâng thêm 1 bậc trước hạn nộp — 0 giờ GPU)

Bản hiện tại **đã đủ điều kiện nộp ngay**. Tuy nhiên, nếu có thêm **~30–45 phút CPU (0 giờ GPU)**, một nâng cấp rất đáng giá để hoàn thiện đối xứng toán học cho cả 3 chế độ là:

1. **Chèn gọn các Mệnh đề 2A–2C vào `paper_ot_diagnostics/sections/06_source_audit.tex`** (khoảng 10–12 dòng: tính Schur-lõm ngặt của $U(p;N)$, đạo hàm $\frac{d}{dT}\mathbb{E}_{r_y(T)}[f_0] = \mathrm{Var}(f_0)/T^2 \ge 0$, và bất đẳng thức cận nguồn $U_{g,\mathrm{src}} \le \min(S_g, U_g, M q_g)$).
2. **Chèn gọn các Mệnh đề 3A–3B vào `paper_ot_diagnostics/sections/05_results.tex`** (khoảng 8–10 dòng: biểu thức CGF của $e_y(T)$ và tính toán định lượng $\sigma_g = \sqrt{p_g(1-p_g)/m} \approx 15.49$\,pp tại $m=10, p=0.60$ so với chênh lệch `4.00` pp trên B2).
3. **Bổ sung unit tests cho Mệnh đề 2A–2C & 3A–3B** (ví dụ `revision_ot_diagnostics/tests/test_modes23_theory.py`), kiểm tra `pytest` 100% PASS.
4. **Biên dịch lại `main.pdf` & `extended.pdf`** (đảm bảo `main.pdf` giữ đúng **15 trang LNCS**, không bị nhảy lên trang 16!) và chạy lại `build_unified_ledger.py` + `build_submission_packages.py` để đồng bộ cả 2 file ZIP.

---

## 6. Nguyên tắc kỷ luật nghiên cứu (Bắt buộc tuân thủ trong mọi bản sửa / Rebuttal)

* **KHÔNG** chọn hyperparameter bằng test accuracy và **KHÔNG** giấu các kết quả âm/hòa (`car-rare` seed âm, `NICO++ parent -0.67 pp`, `Local T=1` thắng trên RV).
* **KHÔNG** thổi phồng các đồng nhất thức cổ điển (Kish ESS, Pearson $\chi^2$, Schur-concavity, Binomial SE) thành "phát minh lý thuyết thống kê mới" — trình bày trung thực như công cụ chẩn đoán vận hành.
* **KHÔNG** khẳng định ESS hay độ phủ đảm bảo tối ưu WGA, và **KHÔNG** quy toàn bộ lợi ích của cặp OT + Fast-DRO cho riêng ESS.
* **KHÔNG** tuyên bố "tái dựng đầy đủ RoadVehicles từ ảnh gốc" — luôn giữ nguyên khai báo rõ ràng rằng 12.000 hash JPEG và split 960/420 đã xác minh, còn replay từ ảnh gốc/matte ban đầu vẫn mở do thiếu asset lịch sử.
* **KHÔNG** đốt thêm GPU trước khi nộp trừ khi reviewer yêu cầu cụ thể ở vòng Rebuttal (khi đó dùng sẵn `build_e4_ce_notebook.py` cho đối chứng $2\times 2$ CE vs Fast-DRO).
