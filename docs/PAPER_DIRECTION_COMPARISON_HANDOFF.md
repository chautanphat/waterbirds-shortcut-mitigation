# Handoff Đánh giá & Chọn Hướng Bài báo — So sánh đầy đủ 4 Hướng (Cập nhật kết quả Sweep `8×`)

> **Ngày lập:** 07/12/2026  
> **Phạm vi so sánh:** Toàn bộ **4 bản thảo** hiện có trong repo:
> 1. **Hướng 1 — `paper_ot_diagnostics`:** Chẩn đoán sập tập trung trọng số OT đa lớp + công thức hiệu chỉnh hai tầng $\chi^2$ (`paper_ot_diagnostics/main.tex`).
> 2. **Hướng 2 — `paper_sampling_diagnostics`:** Kiểm toán & Can thiệp độ phơi nhiễm nhóm/nguồn của weighted sampler (`paper_sampling_diagnostics/main.tex`).
> 3. **Hướng 3 — `paper_dual_chi2_poter` *(bài ban đầu)*:** Bài đề xuất phương pháp tối ưu POTER — **Dual-$\chi^2$ POTER** (`paper_dual_chi2_poter/main.tex`).
> 4. **Hướng 4 — `paper_roadvehicles`:** Bài Benchmark/Dataset RoadVehicles kèm kế hoạch 24–36 lượt topology (`paper_roadvehicles/main.tex`, `revision_roadvehicles/ROADVEHICLES_BENCHMARK_24_RUN_HANDOFF.md`).
>
> **Dữ liệu mới vừa bổ sung:** Toàn bộ **18 lượt chạy `8×` imbalance** (`Desktop/R1-Imbalance-8x-backup.zip`, hoàn tất 22:59 ngày 07/12/2026, 6 phương pháp × 3 paired seeds, $N=2{,}000$, phân bổ lớp $125/375/500/1{,}000$).

---

## 0. Tóm tắt điều hành (Executive Summary)

1. **Kết quả `8×` vừa chạy xong là cú hích quan trọng cho cả `paper_ot_diagnostics` lẫn bài gốc `paper_dual_chi2_poter`:**
   - Trước `8×` (ở $1\times/2\times/4\times$), `Per-Class Auto-ESS` chưa vượt được `Global Auto-ESS` nên cả bài Method gốc (`paper_dual_chi2_poter`) lẫn RQ3 của `paper_ot_diagnostics` đều bị hụt hơi.
   - **Tại `8×`, hiệu ứng sập do trung bình điều hòa (harmonic-mean over-flattening collapse) đã xảy ra đúng như công thức dự đoán:**
     - `Global Nominal` ($\tau=0.43$) bị ép làm phẳng mọi lớp lên **$71.7\%\text{--}77.1\%$ within-class ESS** ($\chi^2 \approx 0.30\text{--}0.39$) và **tụt $-6.30$\,pp WGA ($p=0.0136$)** cùng **$-1.54$\,pp Avg ($p=0.0137$)** so với `Per-Class Auto-ESS` (`58.15%` vs `64.44%`).
     - `Per-Class Auto-ESS` (`Dual-χ²`) tự động hạ global ESS về đúng giá trị lý thuyết **$503.41/2{,}000 = 25.17\%$**, đạt đỉnh **`64.44 ± 1.11%`** WGA (dẫn no-OT Class-Balanced Fast-DRO **`+32.22`\,pp**, $p=0.0074$; dẫn Tuned $\alpha=0.30$ **`+3.33`\,pp** với SD giảm hơn một nửa `1.11%` vs `2.94%`; trong khi ERM sập về **`0.00%`**).
     - `Global Matched` (dùng ngưỡng global ESS đã hiệu chỉnh theo trung bình điều hòa $25.17\%$) hồi phục lên **`64.07 ± 2.57%`** (vượt `Global Nominal` **`+5.93`\,pp**, $p=0.0472$, ngang `Per-Class`, $p=0.742$).

2. **Nhận định thẳng thắn về 4 hướng để mọi người dễ chốt:**
   - **Cùng một kho dữ liệu mạnh (NICO++95 + Waterbirds + RoadVehicles + Sweep $1\times\text{--}8\times$), đóng khung thành `paper_ot_diagnostics` (Hướng 1) dễ đậu hơn, ít bị bắt bẻ hơn và tốn ít công hơn hẳn so với giữ nguyên khung Method `paper_dual_chi2_poter` (Hướng 3).** Vì ở bài Method, reviewer sẽ chấm gắt *tính mới thuật toán* (ghép Auto-ESS + Fast-DRO đã có sẵn), đòi vượt AFR/Tuned $\alpha$, đòi thêm 2–3 benchmark ngoài (UrbanCars/MetaShift) và đòi test **label noise** (vốn là thế mạnh của POTER gốc nhưng lại là điểm yếu tiềm tàng của Fast-DRO).
   - **Nếu muốn bài có ý tưởng tổng quát & sắc nhất (thoát khỏi phạm vi POTER):** Chọn **Hướng 2 (`paper_sampling_diagnostics`)** nhưng **bắt buộc** đầu tư ~22–32h GPU cho **2 thí nghiệm can thiệp nhân quả** + mở rộng sang 1 weighted sampler ngoài OT.
   - **Nếu muốn giữ bài tối ưu POTER gốc (`paper_dual_chi2_poter`, Hướng 3):** Nhờ có `8×`, bài này đã *sống lại đáng kể*, nhưng để thật sự đủ sức qua vòng review của một bài Method (CORE B/A), cần nâng cấp thuật toán (ví dụ thêm nhánh *robust/noise-aware* hoặc *absolute-ESS floor* thay vì chỉ ghép 2 module cũ) + kiểm chứng prospective trên **thêm 1–2 benchmark ngoài** (UrbanCars/MetaShift) + **label noise stress test** (~30–45h GPU).
   - **Hướng 4 (`paper_roadvehicles`, Benchmark):** Nặng công nhất (~21–52h GPU + 16–26h công chấm tay & pháp lý). **Không nên** chạy 24–36 lượt topology ở $A_b^*=56.8\%$ trước khi giải quyết 3 cửa tử: Human Audit 320 ảnh, FG/BG probes, và quyền phát hành dữ liệu công khai.

---

## 1. Dữ liệu `8×` mới nhất: Con số đã kiểm chứng & Tác động tới cả 4 bài

### 1.1. Bảng tổng hợp đầy đủ Sweep Mất cân bằng ($N=2{,}000$ cố định, 3 paired seeds, Mean $\pm$ SD, %)

| Phương pháp ($\rho=0.50$ nếu có DRO) | $1\times$ (`500/500/500/500`) WGA | $2\times$ (`333/444/556/667`) WGA | $4\times$ (`220/360/540/880`) WGA | **$8\times$ (`125/375/500/1000`) WGA** | **$8\times$ Avg** | **$8\times$ Worst Group** |
|---|---:|---:|---:|---:|---:|---|
| Plain ERM | $38.52 \pm 5.48$ | $38.89 \pm 2.94$ | $5.19 \pm 2.80$ | **$0.00 \pm 0.00$** | $59.94 \pm 0.18$ | `g0` (`car/hwy`, Car Rec $0.0\%$) |
| Class-Balanced + Fast-DRO (no OT) | $40.74 \pm 2.31$ | $43.70 \pm 3.90$ | $44.44 \pm 3.33$ | **$32.22 \pm 3.85$** | $79.44 \pm 0.14$ | `g26` (`bike/dwntwn`) |
| Tuned POTER ($\alpha=0.30$) + Fast-DRO | $68.15 \pm 0.64$ | $69.26 \pm 2.57$ | $\mathbf{62.59 \pm 2.57}$ | **$61.11 \pm 2.94$** | $84.77 \pm 0.47$ | `g4` (`car/constr`) |
| Global Auto-ESS **Nominal** ($\tau=0.43$) + DRO | $68.15 \pm 0.64$ | $\mathbf{70.37 \pm 0.64}$ | $61.11 \pm 3.33$ | **$58.15 \pm 0.64$** | $83.81 \pm 0.25$ | `g4` (s1,s3) / `g26` (s2) |
| Global Auto-ESS **Matched** (HM-corr. $25.17\%$) + DRO | *(trùng nom.)* | $69.26 \pm 1.28$ | $62.22 \pm 1.92$ | **$64.07 \pm 2.57$** | $\mathbf{85.49 \pm 0.56}$ | `g4` (`car/constr`) |
| **Per-Class Auto-ESS ($\tau=0.43$) + DRO (`Dual-χ²`)** | $\mathbf{70.37 \pm 1.70}$ | $68.89 \pm 1.11$ | $60.37 \pm 1.28$ | **$\mathbf{64.44 \pm 1.11}$** | $85.35 \pm 0.56$ | `g4` (`car/constr`) |

**Kiểm định ghép cặp tại `8×` (cùng manifest, cùng 3 seeds):**
- `Per-Class` vs `CB + Fast-DRO (no OT)`: **WGA $+32.22$\,pp** ($[+26.67, +34.44, +35.56]$, $p = 0.0074$); **Avg $+5.90$\,pp** ($p = 0.0017$).
- `Per-Class` vs `Global Nominal` ($\tau=0.43$): **WGA $+6.30$\,pp** ($[+5.56, +5.56, +7.78]$, $p = 0.0136$); **Avg $+1.54$\,pp** ($p = 0.0137$).
- `Global Matched` ($25.17\%$) vs `Global Nominal` ($43\%$): **WGA $+5.93$\,pp** ($[+3.33, +6.67, +7.78]$, $p = 0.0472$); **Avg $+1.68$\,pp** ($p = 0.0115$).
- `Per-Class` vs `Tuned α=0.30`: **WGA $+3.33$\,pp** ($[+5.56, +2.22, +2.22]$, $p = 0.0955$, SD cắt hơn một nửa: $1.11\%$ vs $2.94\%$).
- `Per-Class` vs `Global Matched`: **WGA $+0.37$\,pp** ($[+2.22, -1.11, 0.00]$, $p = 0.7418$).

### 1.2. Cơ chế toán học được xác nhận & Lưu ý trung thực
- **Định luật ghép cặp trung bình điều hòa:** Dưới lấy mẫu cân bằng lớp $1/K$ với kích thước lớp $n_y$, khi mỗi lớp có relative ESS bằng $\tau$, global ESS bị kéo xuống đúng bằng:
  $$\frac{\mathrm{ESS}_{\text{global}}}{N} = \frac{\tau K^2}{N \sum_{y=1}^K n_y^{-1}} = \tau \cdot \frac{\mathrm{HM}(n)}{\mathrm{AM}(n)}$$
  Tại `8×` ($n=[125,375,500,1000]$), $\mathrm{HM}/\mathrm{AM} = 0.5854 \Rightarrow \mathrm{ESS}_{\text{global}} = 503.41$ (**$25.17\%$**, khớp tuyệt đối với log thực `503.41 / 25.17%`).
- **Sập do làm phẳng quá mức (Over-flattening collapse):** Khi `Global Nominal` cố ép global ESS lên $43\%$ ($860/2000$), nhiệt độ chung vọt từ `1.53` lên `2.645`, làm **within-class ESS cả 4 lớp phình lên $71.7\%\text{--}77.1\%$** ($\chi^2 \approx 0.30\text{--}0.39$) $\rightarrow$ xóa nhòa tín hiệu OT đẩy nhóm thiểu số $\rightarrow$ mất $-6.30$\,pp WGA.
- **Lưu ý trung thực:** Không so trực tiếp `64.44%` của `8×` với `60.37%` của `4×` như thể `8×` dễ hơn, vì mỗi mức $1\times/2\times/4\times/8\times$ là một manifest bốc mẫu riêng (ô `g4` chỉ có 2 ảnh bốc ngẫu nhiên khác nhau). Mọi kết luận hợp lệ đều là **so sánh ghép cặp trong cùng manifest**.

### 1.3. `8×` cứu/nâng từng bài ở mức nào?
- **Hướng 1 (`paper_ot_diagnostics`) — TÁC ĐỘNG CỰC LỚN:** Biến RQ3 thành **phát hiện hai chế độ (phase transition)** cực sắc: lệch vừa ($\le 4\times$) thì Global thường đủ; lệch nặng ($8\times$) thì Global ngây thơ sập over-flattening ($-6.30$\,pp, $p=0.0136$), còn Per-Class hoặc Harmonic-Corrected Global miễn nhiễm hoàn toàn.
- **Hướng 2 (`paper_sampling_diagnostics`) — TỐT (biên hai phía):** Ở `8×`, `Global Nominal` cho ô `g4` (`n=2`) độ phủ kỳ vọng *cao hơn* (`1.941` vs `1.851` ảnh) và ESS lớp `car` cao hơn (`91.8` vs `53.8`), **nhưng WGA lại tụt $-6.30$\,pp** $\rightarrow$ chứng minh độ phơi nhiễm có **biên hai phía** (quá cô đặc $\alpha=0.10$ bỏ đói nhóm; quá phẳng `Global_Nom` $8\times$ làm mất tương phản debiasing).
- **Hướng 3 (`paper_dual_chi2_poter`, bài gốc) — CỨU MỘT PHẦN QUAN TRỌNG NHƯNG CHƯA ĐỦ:** Lần đầu tiên `Dual-χ²` có một chế độ thực nghiệm mà Per-Class thắng rõ `Global Nominal` ($+6.30$\,pp, $p=0.0136$) và thắng đều `Tuned α=0.30` ($+3.33$\,pp, 3/3 seeds, SD giảm một nửa). *Tuy nhiên*, `Global Matched` ($64.07\%$) vẫn hòa `Per-Class` ($64.44\%$), và các điểm yếu đặc trưng của bài Method (novelty ghép 2 module cũ, chưa thắng Tuned $\alpha$ trên Hard, chưa test label noise & benchmark ngoài thứ 2) vẫn còn nguyên.
- **Hướng 4 (`paper_roadvehicles`, Benchmark) — TÁC ĐỘNG VỪA PHẢI:** Thêm 1 cột đẹp cho bảng sweep (ERM sập `0.00%`), nhưng không gỡ được 3 cửa tử của bài benchmark (Human Audit, FG/BG probes, license phát hành).

---

## 2. Bảng so sánh toàn diện cả 4 hướng Paper

| Tiêu chí đánh giá | Hướng 1: `paper_ot_diagnostics` *(Chẩn đoán OT + Hiệu chỉnh $\chi^2$)* | Hướng 2: `paper_sampling_diagnostics` *(Kiểm toán & Can thiệp độ phơi nhiễm)* | Hướng 3: `paper_dual_chi2_poter` *(Bài gốc — Tối ưu POTER / Method)* | Hướng 4: `paper_roadvehicles` *(Benchmark / Dataset)* |
|---|---|---|---|---|
| **Bản chất bài báo** | Empirical Diagnosis + Simple Fix & Practical Guidelines. | Mechanism Audit + Causal Intervention về Weighted Sampling. | **Method Paper** đề xuất thuật toán mới (`Dual-χ² POTER`). | **Dataset & Benchmark Paper** (`RoadVehicles`). |
| **Câu chuyện cốt lõi (Hook)** | POTER ($\alpha=0.10$) sập khi sang đa lớp ($90.9\% \to 62.2\%$ RV Hard, $32.7\%$ NICO++95). Chẩn đoán **2 lỗi đối lập** (over-concentration & harmonic-mean over-flattening tại $8\times$) + công thức hiệu chỉnh gọn kéo $+10.4\text{--}32.2$\,pp. | *"190 ảnh trong train nhưng sampler chỉ cho model thấy 14 ảnh/epoch."* Tách biệt thiếu phơi nhiễm do sampler, trade-off 17 tăng / 15 giảm sau WGA, giới hạn khan hiếm cấu trúc (2 ảnh) & biên làm phẳng quá mức ($8\times$). | Đề xuất **Dual-$\chi^2$ POTER** ghép Per-Class Auto-ESS (M1) + Exact FP64 Fast-DRO (M2) + quy tắc $\tau_{\text{pred}}$ để biến POTER thành bộ học vững đa lớp (không cần group label train, không cần dò $\alpha$, ổn định tới lệch lớp $8\times$). | Giới thiệu bộ testbed $4\times 8$ RoadVehicles (12.000 ảnh ghép, 32 ô, provenance mức nguồn, test cố định) để đo độ phơi nhiễm và ảnh hưởng cấu trúc nền (topology). |
| **Số liệu verified đã có** | **Dày nhất:** >225 runs verified (kèm `8×`), 4 thiết lập gồm **NICO++95**, Waterbirds, RV Mod/Hard, sweep $1\times\text{--}8\times$, factorial controls, GroupDRO/DFR/AFR. | 105+ file dự đoán kiểm lại, 44.800 xác suất tái dựng, bảng unique cutouts/FG/BG sources, bootstrap theo source ID, NICO++95 & sweep $1\times\text{--}8\times$. | Dùng chung >225 runs verified với Hướng 1 + unit test solver FP64 (<$10^{-6}$ error) + kiểm chứng runtime $<1\%$ overhead trên T4. | 12.000 ảnh + provenance sạch (0 trùng nguồn giữa split), bảng Mod/Hard, sweep $1\times\text{--}8\times$, biểu đồ 32 ô, thiết kế split Val-Ref/Val-Select, zip 320 ảnh mù chưa chấm. |
| **Điểm mạnh nhất trước Reviewer** | Kết quả trên ảnh thật NICO++95 cực ấn tượng ($+27.3$\,pp) + định luật `8×` khớp toán tuyệt đối + văn phong trung thực biến kết quả âm/hòa thành bài học đắt giá. | **Ý tưởng độc, sắc, tổng quát nhất** — không đóng khung vào riêng POTER; lột trần mặt trái của chỉ số WGA. | Kỹ thuật triển khai sạch, gọn ($<6$\,ms CPU + $<1\%$ GPU overhead), cải thiện $+18\text{--}32$\,pp so với POTER/CB-DRO, có thắng thực sự ở `8×` ($64.44\%$, SD thấp nhất). | Tài nguyên tái dùng lâu dài cho cộng đồng nếu hoàn thiện đủ chuẩn benchmark. |
| **Phản biện chí mạng HIỆN TẠI** | 1) Bám 1 họ phương pháp (OT/POTER).<br>2) Val-Ref/Val-Select còn trùng trên RV.<br>3) Chỉ có 1 backbone (ResNet-50); Moderate Tuned $\alpha$ thiếu s1 FP16; sweep mới chỉ chọn `car` hiếm. | 1) **Mới là phân tích hậu nghiệm** ($\rho_s=0.61$ chưa phải nhân quả).<br>2) Mới chỉ đo trên **1 thuật toán (POTER)** và **1 backbone**.<br>3) Chưa có xác suất theo ảnh của NICO++95. | 1) **Novelty mỏng ("A + B paper"):** Auto-ESS (Del Moral 2012) + Fast-DRO (Levy 2020) đều có sẵn.<br>2) **Chưa thắng tuyệt đối:** thua Tuned $\alpha$+DRO trên Hard ($80.37\%$ vs $81.48\%$), hòa Global Matched tại `8×` ($64.44\%$ vs $64.07\%$), thua AFR trên NICO++95 ($60.0\%$ vs $67.3\%$).<br>3) **Lỗ hổng Label Noise:** POTER gốc nổi tiếng chịu nhiễu nhãn, còn Fast-DRO có thể khuếch đại nhãn nhiễu (chưa test!).<br>4) $\tau_{\text{pred}}$ mới test prospective đúng 1 tập (NICO++95). | 1) **Chưa có Human Audit** (320 ảnh chưa chấm).<br>2) **Chưa có FG-only/BG-only probes** (rủi ro artifact ghép ảnh).<br>3) **Chưa chốt license phát hành & tái dựng ngoài repo**.<br>4) 24 lượt topology ở $A_b^*=56.8\%$ chưa tách được MI ($0.590$ vs $0.429$) & histogram. |
| **Venue phù hợp nhất** | **CORE B / CORE A** (ICIAP, ECML-PKDD, ACML, WACV, BMVC, TMLR). | Nếu có can thiệp nhân quả + thêm sampler: **CORE A / A\*** (ICML/NeurIPS/ICLR/ECCV/TMLR). | **CORE B** (ICIAP, ACML, ICPR) nếu bổ sung gọn; muốn lên **CORE A** phải nâng novelty + test label noise + thêm 2 benchmark ngoài. | **Datasets & Benchmarks Track** *(chỉ khi xong Audit + Probes + Public Release)*. |
| **Điểm giả lập HIỆN TẠI** | **6.5 – 7.0 / 10** *(đã có `8×`)* | **6.0 / 10** *(mới hậu nghiệm)* | **5.5 – 6.0 / 10** *(khá hơn trước nhờ `8×`, nhưng vẫn bị soi novelty & label noise)* | **5.5 / 10** *(thiếu 3 trụ cột benchmark)* |
| **Điểm trần sau Maximize** | **7.5 – 8.0 / 10** *(chắc cửa nhất ở CORE B/A)* | **7.5 – 8.5 / 10** *(trần cao nhất nếu can thiệp đẹp)* | **6.8 – 7.5 / 10** *(vẫn khó vượt trần novelty ở venue top nếu không đổi lõi thuật toán)* | **7.0 – 8.0 / 10** *(nhưng nặng công nhất)* |
| **Rủi ro ra kết quả "xịt"** | **THẤP** | **TRUNG BÌNH** | **TRUNG BÌNH – CAO** *(Fast-DRO dễ thua POTER gốc khi test label noise; UrbanCars/MetaShift có thể hòa Global)* | **CAO** *(topology nhạt + rủi ro bản quyền/audit)* |

---

## 3. Việc CẦN LÀM để Maximize Sức mạnh & Bóc tách Công sức cho từng Bài

> **Quy ước thời gian chạy thực tế trên Kaggle 2×T4** (2 job song song, tối đa 12h/phiên):
> - RoadVehicles $N=2{,}000$ (300 ep, FP16): ~1.0h/run $\Rightarrow$ **~0.5h wall-clock/run** trên 2×T4.
> - RoadVehicles Hard $N=4{,}000$ (300 ep, FP16): ~1.8h/run $\Rightarrow$ **~0.9h wall-clock/run**.
> - RoadVehicles Moderate $N=7{,}200$ (300 ep, FP16): ~3.2h/run $\Rightarrow$ **~1.6h wall-clock/run**.
> - NICO++95 $N=9{,}717$ (100 ep, FP16): ~2.0h/run $\Rightarrow$ **~1.0h wall-clock/run**.
> - UrbanCars ($N=8{,}000$) / MetaShift ($N\approx 2{,}500$): ~0.8–1.2h wall-clock/run.

---

### 3.1. Hướng 1: `paper_ot_diagnostics` *(Chẩn đoán OT + Hiệu chỉnh $\chi^2$ + Tích hợp `8×` & Source Audit)*

**Chiến lược Maximize:** Hợp nhất kết quả `8×` + phần *Source Occupancy & 17 tăng / 15 giảm* từ `paper_sampling_diagnostics` vào một bài Diagnosis & Empirical Analysis kín kẽ; vá dứt điểm 2 vết xước kỹ thuật nhỏ (s1 FP16 Moderate + disjoint Ref/Select trên Hard); nâng trần bằng backbone #2 trên NICO++95.

| Mức độ | Hạng mục cần làm | Số runs | Giờ 2×T4 (wall-clock) | Công code / viết | Tác dụng |
|---|---|---:|---:|---|---|
| **Bắt buộc #1** | Nạp & kiểm chứng toàn bộ **18 runs `8×`** (đã xong), cập nhật bảng/hình $1\times\text{--}8\times$ + định luật trung bình điều hòa. | 0 *(đã xong)* | **0h** | 4–6h | Chốt hạ RQ3 ($p=0.0136$ & $p=0.0472$). |
| **Bắt buộc #2** | Gộp mục *Source Occupancy ($U_g, U_{\text{src}}$)* & *17 tăng / 15 giảm* từ `paper_sampling_diagnostics` vào Diagnosis. | 0 *(đã xong)* | **0h** | 4–6h | Tăng chiều sâu chẩn đoán, tránh trùng lặp bản thảo. |
| **Bắt buộc #3** | Vá sạch kỹ thuật: (a) chạy bù **1 seed FP16** cho `Moderate Tuned α=0.30` (s1); (b) kiểm chứng **disjoint Val-Ref/Val-Select** (`proposed_validation_split.csv`, 960/420) trên Hard cho 4 arm chính (`ERM`, `POTER α=0.10`, `Global+DRO`, `PerClass+DRO` × 3 seeds = 12 runs). | **13 runs** | **~12.5h** *(1.5 phiên)* | 3–4h | Bịt kín 2 lỗ hổng kỹ thuật dễ bị soi nhất. |
| **Nâng trần #4** | **Backbone #2 trên ảnh thật NICO++95** (ConvNeXt-Tiny hoặc ViT-B/16, 4 arm × 3 seeds = 12 runs). | **12 runs** | **~12–14h** *(1.5 phiên)* | 3–4h | Xóa hoàn toàn phản biện *"chỉ đúng trên ResNet-50"*. |
| **Nâng trần #5** | **Xoay lớp thiểu số tại `8×`** (đổi từ `car` sang `truck`/`moto`, 3 arm × 3 seeds = 9 runs). | **9 runs** | **~4.5h** *(0.5 phiên)* | 2h | Chứng minh over-flattening không phụ thuộc lớp `car`. |

* **Tổng công sức Hướng 1:**
  - **Bản nộp đẹp CORE B/A (#1–#3):** **~12.5h 2×T4 (1.5 phiên)** + 12–16h code/viết + **0h thủ công/pháp lý** (**3–5 ngày**).
  - **Bản max trần CORE A (#1–#5):** **~29–31h 2×T4 (3–3.5 phiên)** + ~20h code/viết (**7–10 ngày**).

---

### 3.2. Hướng 2: `paper_sampling_diagnostics` *(Kiểm toán & Can thiệp Nhân quả Weighted Sampling)*

**Chiến lược Maximize:** Nâng bài từ *observational audit* lên *causal intervention* và chứng minh hiện tượng này tồn tại rộng hơn phạm vi POTER.

| Mức độ | Hạng mục cần làm | Số runs | Giờ 2×T4 (wall-clock) | Công code / viết | Tác dụng |
|---|---|---:|---:|---|---|
| **Bắt buộc #1** | **Can thiệp nhân quả 1 — Fixed-$q_g$ Within-Cell Coverage:** Trên Hard (disjoint split), khóa chặt tổng mass $q_g$ từng nhóm, chỉ đổi phân phối trọng số *trong nhóm* tạo 2–3 mức $U_g$ khác nhau, 2 manifest độc lập × 3 seeds (= 12–18 runs). | **12–18 runs** | **~11–16h** *(1.5–2 phiên)* | 8–10h *(thiết kế rất kỹ)* | Chứng minh nhân quả tách *group mass* khỏi *unique source exposure*. |
| **Bắt buộc #2** | **Can thiệp nhân quả 2 — Thêm nguồn mới vs. Lặp lại nguồn cũ:** Ở chế độ `4×`/`8×` (ô 2 ảnh), so sánh giữ 2 ảnh vs thêm 8 ảnh từ **8 nguồn xe mới** vs thêm 8 ảnh ghép từ **chính 2 nguồn cũ** ở cùng $q_g$ (3 nhánh × 3 seeds = 9 runs). | **9 runs** | **~4.5h** *(0.5 phiên)* | 4–6h | Đóng đinh ranh giới *sampling fix* vs *data acquisition*. |
| **Bắt buộc #3** | **Mở rộng ngoài POTER + NICO++95 per-image:** Lưu vector xác suất từng ảnh trên NICO++95; đo $R_g, U_g$ cho **1–2 weighted sampler ngoài OT** (JTT đã tune đúng `lr/T` hoặc loss-reweighted ERM) trên Hard & NICO++95 (6–12 runs). | **6–12 runs** | **~6–11h** *(1 phiên)* | 6–8h | Thoát khỏi cái bóng POTER $\rightarrow$ bài tổng quát cho toàn ngành. |
| **Bắt buộc #4** | Bổ sung phân tích **biên hai phía từ `8×`** (`Global_Nom` phủ cao hơn trên `g4` nhưng WGA tụt $-6.30$\,pp). | 0 *(đã xong)* | **0h** | 3–4h | Ngăn kết luận phiến diện *"cứ tăng coverage là tăng WGA"*. |
| **Nâng trần #5** | Lặp Can thiệp #1 trên **backbone #2** (ConvNeXt-Tiny / ViT-B/16, 6–12 runs). | **6–12 runs** | **~6–12h** *(1 phiên)* | 3–4h | Đủ tầm săn venue top-tier (CORE A/A*). |

* **Tổng công sức Hướng 2:**
  - **Bản mạnh (#1–#4):** **~22–32h 2×T4 (2.5–3.5 phiên)** + 21–28h thiết kế/code/viết + **0h thủ công/pháp lý** (**10–14 ngày**).
  - **Bản max trần (#1–#5):** **~28–44h 2×T4 (3.5–4.5 phiên)** + ~30h code/viết.

---

### 3.3. Hướng 3: `paper_dual_chi2_poter` *(Bài gốc — Method Paper tối ưu POTER)*

**Đánh giá trung thực trước khi đầu tư:** Đây là bài **khó bảo vệ nhất ở vòng phản biện nếu giữ nguyên thuật toán hiện tại**, vì tiêu chuẩn chấm một *Method Paper* gắt hơn *Diagnostic Paper* rất nhiều: reviewer đòi **(i) tính mới thuật toán rõ ràng** (không chỉ ghép M1+M2 có sẵn), **(ii) lý do thuyết phục tại sao cần Dual-$\chi^2$ thay vì Global Matched hay Tuned $\alpha$**, **(iii) tổng quát hóa đa benchmark ngoài + đa kiến trúc**, và **(iv) kiểm tra nhãn nhiễu (label noise)** — điểm bán hàng cốt lõi của POTER gốc!

| Mức độ | Hạng mục cần làm để cứu & Maximize bài Method | Số runs | Giờ 2×T4 (wall-clock) | Công code / viết | Tác dụng & Rủi ro |
|---|---|---:|---:|---|---|
| **Bắt buộc #1** | Nạp **`8×`** để chứng minh Per-Class tự động chống sập over-flattening ($+6.30$\,pp vs Global Nominal, $+3.33$\,pp & giảm 1/2 SD vs Tuned $\alpha$) + xoay lớp thiểu số tại `8×` (9 runs) + vá 1 seed FP16 Moderate + 12 runs disjoint split Hard. | **22 runs** | **~17h** *(2 phiên)* | 6–8h | Cung cấp chế độ thắng rõ cho Per-Class và vá sạch lỗi giao thức. |
| **Bắt buộc #2 (Cửa tử của bài Method)** | **Thêm ít nhất 1–2 benchmark ngoài chuẩn** (ví dụ **UrbanCars** 8 nhóm đa-shortcut hoặc **MetaShift** + **CelebA**) với disjoint Val-Ref/Val-Select để chứng minh quy tắc prospective $\tau_{\text{pred}}$ hoạt động tổng quát ngoài NICO++95 (5 arm × 3 seeds = 15 runs/dataset). | **15–30 runs** | **~14–26h** *(2–3 phiên)* | 8–10h | Không có thêm benchmark ngoài, reviewer sẽ đánh bác quy tắc $\tau_{\text{pred}}$ là *"overfit 1 tập NICO++95"*. **Rủi ro:** chưa chắc Per-Class thắng Global trên UrbanCars/MetaShift. |
| **Bắt buộc #3 (Cửa tử POTER)** | **Label-Noise Stress Test (10%–20% nhiễu nhãn)** trên Waterbirds/RV Hard (so `POTER gốc`, `Auto-ESS Only`, `Dual-χ²` vs bản **Noise-Robust Dual-$\chi^2$**, ví dụ cắt đuôi / Huberized hoặc capped Fast-DRO, 9–12 runs). | **9–12 runs** | **~8–11h** *(1 phiên)* | 8–12h *(cần thiết kế/vá thuật toán nếu Fast-DRO sập dưới nhiễu)* | POTER gốc (NeurIPS 2026) là *"spurious correlations **and label noise**"*. Nếu bài tối ưu POTER làm hỏng khả năng chịu nhiễu nhãn của POTER mà không có cơ chế xử lý, reviewer sẽ đánh reject ngay. |
| **Nâng trần #4 (Tăng Novelty)** | **Nâng cấp lõi thuật toán** vượt mức "ghép M1+M2": ví dụ (a) **Adaptive Absolute-ESS Floor** (tự động bảo vệ lớp thiểu số không bị hạ $\mathrm{ESS}_y$ quá sâu ở `4×`/`8×` — giải quyết đúng giới hạn mà chính bản thảo đã phát hiện), hoặc (b) **Noise-Aware / Truncated $\chi^2$-DRO** chịu được cả nhiễu nhãn. | **9–15 runs** | **~6–12h** *(1 phiên)* | 10–15h *(toán + code + ablation)* | **Chìa khóa duy nhất** để thoát mác *"A + B incremental engineering"* nếu nhắm hội nghị từ CORE A trở lên. |
| **Nâng trần #5** | **Backbone #2** (ConvNeXt-Tiny / ViT-B/16) trên NICO++95 (12 runs). | **12 runs** | **~12–14h** *(1.5 phiên)* | 3–4h | Chuẩn bắt buộc cho Method paper hiện đại. |

* **Tổng công sức Hướng 3:**
  - **Bản nộp CORE B (#1 + #2 [1 tập ngoài] + #3):** **~39–44h 2×T4 (4–5 phiên)** + **22–30h code/viết** (**2–3 tuần**), vẫn chịu rủi ro bị chê novelty mỏng hoặc Fast-DRO yếu dưới label noise.
  - **Bản max trần CORE A (#1–#5, có nâng cấp thuật toán):** **~57–75h 2×T4 (6–8 phiên)** + **35–50h nghiên cứu/code/viết** (**3–5 tuần**).

---

### 3.4. Hướng 4: `paper_roadvehicles` *(Bài Benchmark / Dataset RoadVehicles)*

**Chiến lược Maximize:** Giải quyết triệt để 3 tiêu chuẩn sống còn của bài Dataset/Benchmark (**Human Audit + FG/BG Probes + Pháp lý/Phát hành công khai**) và mở rộng bảng benchmark đa phương pháp/đa kiến trúc **trước khi** quyết định có chạy 24–36 lượt topology hay không.

| Mức độ | Hạng mục cần làm | Số runs | Giờ 2×T4 (wall-clock) | Công code / thủ công ngoài GPU | Tác dụng & Rủi ro |
|---|---|---:|---:|---|---|
| **Bắt buộc #1 (Cửa tử #1)** | **Human Audit mù 2 người độc lập trên 320 ảnh** (`human_audit_images.zip`): tính tỷ lệ đồng thuận, Cohen's $\kappa$, tỷ lệ lỗi nhãn/lỗi ghép halo. | 0 | **0h** | **8–12h chấm tay** (2 người × 320 ảnh) | Bắt buộc chứng minh độ sạch của ảnh ghép. |
| **Bắt buộc #2 (Cửa tử #2)** | **Probes chống Artifact (Full vs. FG-only vs. BG-only):** Đo xem mô hình có học viền cắt/tỷ lệ/mặt nạ ghép ảnh không (6–9 runs). | **6–9 runs** | **~5–8h** *(1 phiên)* | 5–6h | Bắt buộc chứng minh shortcut đến từ ngữ cảnh chứ không phải lỗi paste ảnh. |
| **Bắt buộc #3 (Cửa tử #3)** | **Pháp lý phát hành & Tái dựng độc lập:** Rà soát license OpenImages V4 & Places365, host công khai kèm DOI/Datasheet, test dựng lại trên máy sạch ngoài repo. | 0 | **0h** | **8–14h** *(pháp lý + đóng gói + test)* | Không phát hành công khai được = gần như chắc chắn reject ở Benchmark track. |
| **Bắt buộc #4** | **Mở rộng Bảng Benchmark:** Thêm 3–4 họ phương pháp chuẩn ngoài POTER (JTT đã tune, LfF/Mixup, DFR, AFR lưu CSV) + **1 kiến trúc thứ 2** (ViT/ConvNeXt) × 3 seeds (18–24 runs). | **18–24 runs** | **~16–22h** *(2–2.5 phiên)* | 6–8h | Xóa cảm giác *"benchmark làm riêng cho POTER"*. |
| **Hạng mục #5 (Handoff cũ)** | **Đối chứng Topology (24–36 lượt):** Chạy trên cặp A/B ($N=2{,}000, A_b^*=56.8\%$). *Cảnh báo:* MI ($0.590$ vs $0.429$) & histogram chưa khóa, ceiling $56.8\%$ mềm $\rightarrow$ ROI thấp nhất; chỉ nên chạy sau khi qua #1–#3 (hoặc phải thiết kế lại ma trận ở ceiling $\ge 70\%$). | **24–36 runs** | **~15–22h** *(2–2.5 phiên)* | 3–5h *(notebook đã sẵn)* | Dễ ra kết quả phẳng/nhiễu nếu chạy ngay. |

* **Tổng công sức Hướng 4:**
  - **Bản đạt chuẩn tối thiểu (#1–#4, chưa topology):** **~21–30h 2×T4 (3–3.5 phiên)** + **~27–40h code/chấm tay/pháp lý**.
  - **Bản đủ cả Topology (#1–#5):** **~36–52h 2×T4 (5–6 phiên)** + **~30–45h code/chấm tay/pháp lý** (**3–5 tuần**).

---

## 4. Bảng tổng hợp Công sức & Ma trận Ra quyết định (Để mọi người đánh giá)

### 4.1. So sánh trực diện Công sức — Rủi ro — Sức nặng cả 4 bài

| Chỉ số so sánh | Hướng 1: `paper_ot_diagnostics` *(gộp `8×` + Source Audit)* | Hướng 2: `paper_sampling_diagnostics` *(nâng cấp Nhân quả)* | Hướng 3: `paper_dual_chi2_poter` *(Bài gốc — Method)* | Hướng 4: `paper_roadvehicles` *(Benchmark)* |
|---|---:|---:|---:|---:|
| **GPU tối thiểu để nộp đẹp** *(2×T4)* | **~12.5h** *(1.5 phiên)* | **~22–32h** *(2.5–3.5 phiên)* | **~39–44h** *(4–5 phiên)* | **~21–30h** *(chưa topo)* / **36–52h** *(có topo)* |
| **GPU để đạt trần tối đa** *(2×T4)* | **~29–31h** *(3–3.5 phiên)* | **~28–44h** *(3.5–4.5 phiên)* | **~57–75h** *(6–8 phiên)* | **~36–52h** *(5–6 phiên)* |
| **Giờ thiết kế / code / viết** | **~12–20h** *(thấp nhất)* | **~21–30h** | **~22–50h** *(cao nếu sửa lõi thuật toán)* | **~15–20h** |
| **Công thủ công & pháp lý ngoài GPU** | **0h** | **0h** | **0h** | **16–26h** *(Audit + License + Hosting)* |
| **Thời gian dự kiến tới bản nộp** | **5 – 10 ngày** | **10 – 16 ngày** | **2 – 5 tuần** | **3 – 5 tuần** |
| **Rủi ro kết quả mới phản tác dụng** | **THẤP** | **TRUNG BÌNH** | **TRUNG BÌNH – CAO** | **CAO** |
| **Hiệu suất Điểm / Công sức (ROI)** | **CAO NHẤT** | **CAO** *(trần ý tưởng lớn nhất)* | **TRUNG BÌNH – THẤP** *(cùng dữ liệu Hướng 1 nhưng bị chấm gắt hơn gấp đôi)* | **THẤP TRONG NGẮN HẠN** *(cao nếu làm dài hạn)* |

---

### 4.2. Góc nhìn thẳng thắn: Tại sao nên tách bạch rõ **Hướng 1** vs **Hướng 3** (bài gốc)?

Hai bài này dùng **gần như chung 95% số liệu**, nhưng luật chơi phản biện khác hẳn nhau:
- Ở **Hướng 3 (`paper_dual_chi2_poter`)**, bạn đang đi bán một **phương pháp mới** để tối ưu POTER. Vì thế mọi chỗ *không thắng* (`80.37%` vs `81.48%` của Tuned $\alpha$ trên Hard; `60.0%` vs `67.3%` của AFR trên NICO++95; `64.44%` hòa `64.07%` của Global Matched tại `8×`) đều trở thành **điểm yếu để reviewer trừ điểm**, đồng thời bạn bắt buộc phải gánh thêm chứng minh *label noise* + *nhiều benchmark ngoài* + *độ mới thuật toán*.
- Ở **Hướng 1 (`paper_ot_diagnostics`)**, bạn bán một **nghiên cứu chẩn đoán cơ chế + công thức khắc phục gọn + ranh giới thực nghiệm trung thực**. Khi đó, **chính những điểm từng là điểm yếu ở bài Method lại biến thành phát hiện khoa học đáng giá** (định luật $\mathrm{HM}/\mathrm{AM}$ giải thích chính xác khi nào Global đủ và khi nào Global sập ở `8×`; phân tách chế độ giám sát giữa OT và AFR/DFR; bổ sung source occupancy cho thấy WGA tăng nhưng 15/32 nhóm giảm).

### 4.3. Khung biểu quyết nhanh cho Nhóm / Thầy

> **Nguyên tắc chống trùng lặp:** Cả 4 bài hiện dùng chung tập dự đoán Hard/Moderate, NICO++95 và sweep $1\times\text{--}8\times$. Nhóm cần chốt **1 hướng mũi nhọn duy nhất** để nộp trước; nếu sau này tách bài thứ 2 (ví dụ bài Benchmark `RoadVehicles`), phải dùng bộ thực nghiệm & kiểm định riêng biệt.

- **Vote Hướng 1 (`paper_ot_diagnostics` + `8×` + Source Occupancy):** Nếu ưu tiên **xác suất đậu cao nhất, ít rủi ro nhất, hoàn thiện nhanh nhất (5–10 ngày, ~12.5–30h GPU)** cho **CORE B / CORE A** (ICIAP, ECML-PKDD, ACML, WACV, TMLR).
- **Vote Hướng 2 (`paper_sampling_diagnostics` + Can thiệp Nhân quả):** Nếu ưu tiên **ý tưởng sắc & tổng quát nhất (vượt ra khỏi phạm vi POTER)**, sẵn sàng đầu tư **~25–35h GPU + 2 tuần** làm 2 thí nghiệm can thiệp nhân quả và mở rộng sang sampler ngoài OT.
- **Vote Hướng 3 (`paper_dual_chi2_poter` — giữ bài tối ưu POTER gốc):** Chỉ nên chọn nếu nhóm quyết tâm muốn xuất bản dưới danh nghĩa **Method paper** và sẵn sàng bỏ **~40–70h GPU + 3–5 tuần** để chạy thêm UrbanCars/MetaShift, xử lý bài toán **label noise** (bổ sung cơ chế chống nhiễu cho Fast-DRO), và nâng cấp thuật toán (ví dụ *Absolute-ESS floor*) cho đủ độ mới.
- **Vote Hướng 4 (`paper_roadvehicles` — Benchmark):** Chỉ nên chọn cho kế hoạch **dài hạn (3–5 tuần)** khi nhóm cam kết làm đủ **Human Audit 2 người + FG/BG probes + xử lý bản quyền phát hành công khai** trước khi chạy bất kỳ lượt topology nào.
