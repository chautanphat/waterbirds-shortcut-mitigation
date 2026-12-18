# OT Diagnostics — Kế hoạch E1–E5 và định hướng theo bằng chứng hiện tại

## Cập nhật điều hành ngày 08/12/2026 — ưu tiên hơn kế hoạch lịch sử bên dưới

### Đối chiếu handoff reviewer mới (`Downloads/paper_revision_handoff.md`)

**E4 hiện có chỉ bao phủ RV truck-rare:** `build_e4_ce_notebook.py` tạo 2 arm × 3 seeds = 6 runs CE-only, cùng split 960/420, 300 epochs, target Nominal 0.43 / Matched 0.2517073171. Output có WGA, Avg, Worst-4, sampling probabilities và tương tác CE/DRO. Đây là đúng nửa RoadVehicles của ưu tiên GPU #1 trong handoff mới.

**Phần còn thiếu để đáp ứng đủ ưu tiên #1:** E4-B2 gồm 6 runs CE-only trên NICO++ B2 (2 arm × seeds 1–3, 100 epochs; Nominal 0.43 / Matched 0.22933333333333333; giữ nguyên manifest, scores E1, cap 20, class mass 1/6, reference và selection). Chưa có notebook hoặc kết quả E4-B2 được xác minh trong lần sửa này. Không đổi cấu hình notebook RV đang dùng; chưa khởi chạy GPU.

**Điều kiện nghiệm thu E4:** so khớp xác suất theo `img_id` giữa CE và DRO trước khi diễn giải tương tác. Generator RV hiện dựng lại feature cache và ghi receipt/hash của phiên mới, nhưng chưa có assertion trực tiếp khớp vector xác suất với P1; vì vậy chưa thể chỉ dựa vào cùng target để khẳng định “chỉ thay loss”. Bảng cuối phải có CE delta, DRO delta và difference-in-differences theo seed, kèm Worst-4/Avg; nếu xác suất khác thì phải ghi rõ hoặc sửa parity trước khi chạy.

**E4 không xử lý:** độ nhạy target (E3), thêm seed (E5), validation quantization, bootstrap, backbone thứ hai, hay tái dựng ảnh từ nguồn gốc. E5 cũ là seeds 4–6 trên C/C+; handoff mới là seeds 4–5 trên C/C+/B2. Hai thiết kế đều 12 runs nhưng khác phạm vi; không gộp hoặc tự thay thế. Thêm seed không bảo đảm CI hẹp 50% hay loại được 0.

**Các sửa đổi đã thực hiện theo handoff:** ẩn danh nguồn LaTeX và running header; đổi nhãn lab trong bài thành tên allocation; đưa hình cơ chế lên phần toán; thêm bảng chính 4 allocation và bảng NICO++ supervision gọn; dựng lại 31 dòng seed từ CSV thành ba bảng; bổ sung Worst-4/Worst-8, paired t-CI và 10.000 bootstrap ảnh; đếm validation ties; thêm practitioner protocol có giới hạn bằng chứng; xác minh POTER trên https://arxiv.org/abs/2610.01028 (tác giả/năm/arXiv đúng, Comments ghi Accepted at NeurIPS 2026).

**Artifact mới:** `handoff_cpu_revision.py` → `evidence/handoff_main_results.csv`, `handoff_lower_tail.csv`, `handoff_validation_ties.csv`; `handoff_score_sweep.py` → `handoff_b2_score_sweep.csv` và hình B2; `rebuild_nico_b2_manifest.py` tái tạo đúng 7.920 dòng B2 với SHA-256 `45cf4b65...` từ parent CSV. Bản thảo giữ các diễn giải nhân quả, overfit do ties và ngưỡng validation ≤10 ở mức chưa được chứng minh.

**Chưa đóng Workstream C2/D:** mới tìm được frozen OT score cache B2 trong các artifact kết quả đã kiểm kê, nên sweep 0.10–0.70 hiện chỉ có B2; không suy ra các đường cong sampler còn lại từ công thức. Script RoadVehicles hiện có xác minh/khôi phục JPEG từ archive, chưa chứng minh tái dựng byte-identical từ Open Images/Places365 nguyên thủy. Vì thế không xóa giới hạn reconstruction/license, không ghi đã phát hành anonymous repository, và không commit/publish lên dịch vụ ngoài chỉ dựa vào yêu cầu trong tài liệu reviewer. Gói local có thể được review trước khi phát hành.

**Bài chính:** `paper_ot_diagnostics/main.tex`, tên hiện tại **Attainable Effective Sample Size in Class-Balanced Optimal Transport Reweighting**. Giữ một bài chẩn đoán định lượng về cách diễn giải ESS dưới class balancing. Đóng góp gồm thang đo tập trung `E/E_max`, can thiệp đổi mẫu số trong cùng sampler, và đối chiếu chuyển mục tiêu ESS với chuyển/tune temperature. Đẳng thức phân rã ESS là kiến thức có sẵn; kết quả mới nằm ở việc áp dụng và kiểm chứng trong các thiết lập OT đã khóa.

### Plan nào đang có hiệu lực?

- `docs/ADVISOR_PLAN_HANDOFF_CORE_B.md` và `docs/PAPER_DIRECTION_COMPARISON_HANDOFF.md` là lịch sử lựa chọn hướng. Không dùng danh sách thí nghiệm còn thiếu trong các tài liệu đó làm trạng thái hiện tại.
- `CONTRACT.md` tiếp tục quy định tính toàn vẹn dữ liệu, nguồn giám sát và phân biệt legacy overlap với clean disjoint. P1 đã có kết quả; không chạy lại P1 chỉ vì danh sách cũ ghi chưa xong.
- Kế hoạch E1–E5 ở tài liệu này là khung phản biện mới nhất. Giao thức **đã thực thi** của A/E1/E2 phải đọc từ `KAGGLE_A_E1_E2_RUN_HANDOFF.md` và các file protocol/selection trong `extracted/`. Ví dụ, A thực tế dùng `T={1,2,4}`, thay cho lưới gợi ý `{0.90,1.60,2.80}` bên dưới.

### Bằng chứng đã có và giới hạn diễn giải

| Hạng mục | Bằng chứng trong repo | Kết luận được phép viết |
|---|---|---|
| P1 Block C / C+ | `evidence/p1_verified_summary.csv`, `evidence/conditional_uncertainty.csv` | Matched − Nominal lần lượt `+7.41` / `+3.70` điểm WGA; C+ có một seed âm và giảm Avg. |
| E1 — ảnh thật B2, 12× | `extracted/nico_b2_e1/paired_contrasts.csv`, `b2_protocol.json` | Matched − Nominal `[+2,+6,+6]`, trung bình `+4.67` điểm. Là bằng chứng trên một phân bổ ảnh thật cố định, cùng test với parent; chưa cô lập tác động của imbalance giữa hai phân bổ. |
| E2 — A, truck-rare | `extracted/blockc_temp9/summaries/selected_temperature.json`, `selected_test_results.csv` | Validation chọn `T=1`; WGA `71.11%`, hơn Matched `3.33` điểm. Ghi đầy đủ kết quả này trong bài. |
| E2 — B2 transfer và local tune | `extracted/nico_b2_e2/b2_selection.json`, `paired_contrasts.csv` | Local validation chọn `T=3.3636`; Matched hơn local `4.00` điểm và hơn transferred `4.67` điểm trung bình. Hai grid đều chọn endpoint; chưa đánh giá tối ưu của cả họ temperature. |
| Ba mức target trên frozen scores B2 | `evidence/b2_target_feasibility.csv` | Kiểm chứng đạt target/khả thi ở `0.30,0.43,0.50`; **không phải E3 về độ nhạy WGA sau training**. |
| Bất định có điều kiện | `evidence/conditional_uncertainty.csv` | Khoảng paired-seed 95% của Matched − Nominal trên B2 là `[-1.07,10.40]` điểm; bootstrap ảnh của Matched − local là `[-0.67,8.67]`. Không suy từ ba chênh lệch bằng nhau sang hết bất định. |

### Luận điểm trung tâm và bố cục bài hiện tại

**Luận điểm:** Với class masses cố định, `E/E_max` cho một cách diễn giải chung về độ tập trung trong lớp. Giữ mức tập trung đó khi chuyển phân bổ có kết quả WGA phụ thuộc thiết lập. ESS và occupancy không xác định đủ ảnh nào cần được tăng trọng số để tối ưu WGA.

1. **Introduction / abstract:** đặt câu hỏi về mẫu số ESS; trình bày cả kết quả dương, âm và đối thủ tune thắng. Không lấy việc ghép Auto-ESS + Fast-DRO làm novelty chính.
2. **Toán:** đưa phân rã ESS, trần khả thi và dạng harmonic vào vai trò nền tảng diễn giải. Phân biệt trần đại số với khoảng đạt được của mapping có clipping.
3. **Results:** dùng tương phản cùng manifest, cùng scores và loss làm bằng chứng chính. Trình bày clean C/C+ → temperature search → B2 E1/E2 → parent/protocol context. Để sweep legacy, baseline gộp và bảng seed dài ở phụ lục.
4. **Source audit:** giữ là chẩn đoán phụ. Coverage cao hơn đi cùng WGA thấp hơn là giới hạn của chỉ số; chưa có can thiệp tách group mass khỏi coverage để suy ra trung gian nhân quả.
5. **Limitations:** công khai ba seeds, chung test giữa các allocation, grid endpoint, τ=0.43 từ development, Fast-DRO cố định và một backbone. Tách feasibility offline khỏi accuracy sensitivity.

### Việc tiếp theo — phần chưa có kết quả được kiểm chứng trong repo

| Ưu tiên | Việc | Trạng thái và quy tắc |
|---|---|---|
| 1 | **E4: CE-only**, 6 runs Nominal/Matched trên clean Block C | Đã có generator `build_e4_ce_notebook.py`; chưa thấy kết quả E4. Kiểm tra parity của xác suất với P1 rồi dùng bảng 2×2 CE/DRO. Nếu tác dụng chỉ có với DRO, thu hẹp claim theo loss. |
| 2 | **E3: τ sensitivity**, 12 runs mới ở `0.25,0.50` | Chưa có kết quả training. Giữ lưới đã khóa; tính cả Avg và paired deltas. Không dùng feasibility B2 để đánh dấu hoàn tất. |
| 3 | **E5: seeds 4–6**, 12 runs Nominal/Matched trên C/C+ | Chưa có kết quả. Giữ nguyên manifest và ba seed cũ; báo đủ sáu cặp khi có. |
| Song hành, CPU | Hợp nhất ledger mới và tái lập các bảng chính | `run_registry.csv` hiện vẫn có 225 dòng. A/E1/E2 có artifact riêng; chưa ghi thành 252 hoặc 282 verified runs khi chưa ingest và audit. Không tính test predictions cho ứng viên chỉ chạy validation. |
| Trước bản nộp | Layout, tài liệu tham khảo, ẩn danh, provenance | Theo `STOP_GO_CHECKLIST.md` cập nhật; chưa đánh dấu submission-ready. |

**Ngân sách E3–E5 còn lại theo plan:** 30 runs mới, không tính lại 27 candidate fits của A/E1/E2 đã có. Không mở thêm benchmark, topology, backbone hay thuật toán mới trước khi xử lý các câu hỏi trên. Nhiệm vụ chỉnh hướng bản thảo không tự động khởi chạy GPU.

**Không suy ra xác suất được nhận bài từ việc hoàn thành checklist.** Các mức điểm và dự báo Accept ở phần lịch sử dưới đây là giả định lập kế hoạch, không phải kết quả review hay cam kết chất lượng của phiên bản hiện tại.

---

## Bản kế hoạch gốc E1–E5 (giữ để truy vết; trạng thái được cập nhật ở trên)

> **Ngày lập:** 08/12/2026  
> **Bản thảo hiện tại:** `paper_ot_diagnostics/main.pdf` (15 trang, *Too Sharp, Too Flat: Calibrating Effective Sample Size in Class-Balanced Optimal Transport Reweighting*)  
> **Đánh giá hiện tại:** **4/10 (Weak Reject)** theo review tại `OT_DIAGNOSTICS_CORE_B_REVISION_HANDOFF.md`  
> **Mục tiêu:** Loại trừ toàn bộ 5 giả thuyết phản biện thực nghiệm còn mở (**R1, R2, R3, R4, R6**) bằng ngân sách GPU tối thiểu, khóa giao thức trước khi chạy, trung thực với cả kết quả âm/hỗn hợp.  
> **Độ tin cậy dữ liệu:** Toàn bộ đường dẫn file, bảng số ảnh 6×6 của `NICO++95`, nhiệt độ Block C và thời gian chạy thực tế dưới đây đã được **kiểm chứng trực tiếp từ mã nguồn và log thật trong repo**.

---

## 0. Chẩn đoán nhanh: Đã xong gì & Còn thiếu gì để vượt mốc `4/10`

Bản `paper_ot_diagnostics/main.pdf` (15 trang) hiện tại **đã làm rất tốt phần viết, toán và chẩn đoán cơ chế phụ**:
- Đã có **Eq. (6)** ($E/E_{\max} = (\sum_y a_y / e_y)^{-1}$) giải thích chính xác trung bình điều hòa có trọng số.
- Đã có **Fig. 4 (`revision_ot_diagnostics/audit_conflict_mass.py`)** chứng minh chỉnh mục tiêu ESS tăng tổng xác suất bốc nhóm bias-conflicting từ **`6.94% → 10.18%`** (truck-rare) và **`7.11% → 10.60%`** (car-rare) dù số ảnh độc lập/epoch giảm.
- Đã giải quyết xong **R5** (conflict mass enrichment), **R9** (bỏ ngưỡng cứng `ESS_y/M < 18`), **R10** (công khai độ nhạy chọn checkpoint ở 30 ảnh/nhóm).

**Lý do bài vẫn bị giữ ở `4/10`:** Còn đúng **5 lỗ hổng thực nghiệm** (chính trang 13 của `main.pdf` hiện đang ghi *"remain open"*):

| Mã | Mức độ | Trạng thái hiện tại | Phản biện của Reviewer | Thí nghiệm khóa sổ |
|---|---|---|---|---|
| **R1** | **Chí mạng** | **CHƯA XONG** | *Too Flat* (`8×`) mới chỉ thấy trên ảnh ghép RoadVehicles; trên ảnh thật NICO++95 ($3.87\times$), `Matched − Nominal = −0.67` pp. | **E1:** Thử nghiệm mất cân bằng nặng (`12×`, $E_{\max}/N \approx 53\text{--}54\%$) trên **ảnh thật NICO++95**. |
| **R2** | **Chí mạng** | **CHƯA XONG** | `Global Matched` bản chất chỉ là chọn một nhiệt độ $T$ nhỏ hơn trong *cùng họ sampler*; chưa có đối thủ **validation-tuned $T$** công bằng. | **E2:** Validation-tuned temperature $T$ (cùng $q_y=1/K, c_{\max}=20$, khóa lưới trước khi chạy) trên **Block C** và **E1**. |
| **R3** | **Cao** | **CHƯA XONG** | Toàn bộ `8×` mới chỉ thử đúng mốc **`τ = 0.43`** $\rightarrow$ nghi ăn may theo mốc. | **E3:** Kiểm tra độ nhạy **`τ ∈ {0.25, 0.43, 0.50}`** trên Clean Block C. |
| **R6** | **Cao** | **CHƯA XONG** | Toàn bộ `8×` đều chạy kèm **Fast-DRO (`ρ=0.50`)** $\rightarrow$ chưa biết hiệu ứng có còn khi chạy **CE-only (`ρ=0`)** không. | **E4:** Bảng $2\times 2$ **CE-only (`ρ=0`)** vs Fast-DRO trên Clean Block C. |
| **R4** | **Cao** | **CHƯA XONG** | Chỉ có **3 seeds** (`p=0.0695` Block C; `p=0.3463` Block C+ với 1 seed âm). | **E5:** Bổ sung **seeds 4–6** cho `Nominal` & `Matched` trên Clean Block C và C+ (**6 paired seeds**). |
| **R5, R9, R10** | Cao / TB | **ĐÃ XONG** | Conflict mass enrichment (Fig. 4), bỏ `ESS_y/M < 18`, báo cáo trung thực seed-2 Block C+. | Giữ nguyên trong bản thảo. |
| **R7, R8** | TB / Cao | **KHOANH VÙNG** | R7: phạm vi case study OT/POTER (tùy chọn E6 kNN sau); R8: công khai giới hạn license & cung cấp script tái dựng metadata. | Bổ sung lệnh tái lập đầy đủ ở Phụ lục. |

---

## 1. Tài sản Repo đã kiểm chứng (Phase 0 Preflight — 0 giờ GPU)

- **Sổ cái hiện có:** `revision_ot_diagnostics/evidence/run_registry.csv` (`225` runs hoàn chỉnh, `max_abs_diff = 0.000044` pp, `0` lỗi).
- **Split sạch RoadVehicles:** `revision_roadvehicles/proposed_validation_split.csv` (`960` Val-Select / `420` Val-Ref, `0` trùng lặp trên cả 4 khóa nguồn FG/BG/instance/hash).
- **Manifest sạch đã khóa (Block C & C+):** `revision_ot_diagnostics/evidence/p1_manifest_lock.json`:
  - `block_c_8x_truck_rare` (`worker_sha = f7ca4dd7...`, `n = [500, 375, 125, 1000]`, `E_max/N = 58.5366%`):
    - `C1_global_nom_dro`: `shared_T = 2.78144`, `global_ess = 43.00%`, WGA = `60.37 ± 1.70%`
    - `C2_global_match_dro`: `shared_T = 1.71862`, `global_ess = 25.17%`, WGA = `67.78 ± 4.01%` (`+7.41` pp)
    - `C3_perclass_dual`: `mean_T = 1.69121`, `global_ess = 25.17%`, WGA = `67.78 ± 4.01%` (`+7.41` pp)
  - `block_cplus_8x_car_rare` (`worker_sha = d63d3a02...`, `n = [125, 375, 500, 1000]`): `Matched − Nominal = +3.70` pp (Best-Val) / `+4.44` pp (Last-Ep300).
- **Manifest ảnh thật `NICO++95` đã kiểm chứng trong repo:** `results/dual_chi2/external_nicopp95_baselines/nicopp95_facts_split_manifest.csv` (`9,717` train / `360` Val-Ref / `360` Val-Select / `1,800` Test — **tách rời sẵn 100%**):

```text
6x6 NICO++95 Train Counts (Gốc: N=9,717, tỷ lệ tự nhiên 3.87x, HM/AM = 84.51%, BG = 95.16%)
             0:rock  1:grass  2:dim  3:outdoor  4:water  5:autumn   TOTAL
0:mammals      3170       16      8         11       13        14    3232
1:birds          32     1580      8         11       13        14    1658
2:plants         32       16    750         11       13        14     836
3:airways        32       16      8       1078       13        14    1161
4:waterways      32       16      8         11     1309        14    1390
5:landways       32       16      8         11       13      1360    1440
```

- **Tốc độ chạy thực tế đo từ log Kaggle 2×T4:**
  - RoadVehicles $N=2{,}000$ (300 ep, FP16): **~50–58 phút/run** $\Rightarrow$ **~27–29 phút wall-clock/run** khi chạy song song 2 GPU.
  - NICO++95 $N=9{,}717$ (100 ep, FP16): **~63 phút/run** $\Rightarrow$ khi rút còn **$N=5{,}000\text{--}5{,}400$** chỉ còn **~33–36 phút/run** (**~17–18 phút wall-clock/run** trên 2×T4!).

---

## 2. Thiết kế Khóa cứng cho 5 Thí nghiệm (E1–E5)

> **Quy tắc bắt buộc (Zero Test Peeking):** Mọi manifest, lưới siêu tham số và tiêu chí chọn đều khóa cứng trước khi chạy. Tuyệt đối không đổi manifest/seed/target sau khi nhìn Test WGA. Lưu đủ `test_predictions.csv`, `test_eval.json`, `val.csv`, `config.json`, và `sampling_probabilities.csv` cho mọi run.

### E1 (CRITICAL — Giải quyết R1): Thử nghiệm Mất cân bằng Nặng trên Ảnh thật `NICO++95`

Vì `NICO++95` gốc mới chỉ lệch $3.87\times$ ($\mathrm{HM}/\mathrm{AM} = 84.51\%$), `Nominal τ=0.43` mới đẩy $E/E_{\max} = 50.9\%$ — **chưa đủ để rơi vào vùng làm phẳng quá mức**. Từ bảng dung lượng 6×6 thật ở trên, hai phương án manifest ảnh thật hoàn toàn khả thi (100% nằm gọn trong dung lượng pool, giữ nguyên `360` Val-Ref / `360` Val-Select / `1,800` Test):

| Phương án E1 (chốt **1 phương án** trước khi chạy) | Phân bổ 6 lớp `[mam, bird, plant, air, water, land]` | $N$ | Tỷ lệ | `min_cell` | BG Ceiling | $E_{\max}/N$ | `Nom 0.43 → e_y` | `Matched target` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Phương án 1 (Khuyến nghị #1): `B2_keepC_12x_N5400`** *(giữ nguyên 100% các ô nghịch pha 8–32 ảnh, chỉ rút ô thuận pha trên đường chéo $\Rightarrow$ **0 bị khan hiếm $n_g=2$!**)* | `[2400, 1200, 200, 400, 400, 800]` | `5,400` | `12.0×` | **`8`** | `91.30%` | **`53.33%`** | **`80.6%`** *(ép phẳng rất mạnh!)* | **`22.93%`** |
| **Phương án 2: `A2_prop95_12x_N5000`** *(co tỷ lệ cả ô nghịch pha để giữ nguyên shortcut ~95.9% kiểu FACTS)* | `[2160, 1080, 180, 540, 320, 720]` | `5,000` | `12.0×` | `2` | `95.86%` | **`54.09%`** | **`79.5%`** | **`23.26%`** |

*Tại sao khuyến nghị **`B2_keepC_12x_N5400`**?* Vì nó loại bỏ hoàn toàn nhiễu khan hiếm 2 ảnh (`min_cell = 8` ở cả 36 ô), vẫn giữ shortcut nền rất mạnh (`91.30%`), và đẩy `Nominal τ=0.43` lên mức `E/E_max = 80.6%` trên **100% ảnh chụp tự nhiên**!

- **Các nhánh chạy (9 runs lõi, ~2.8–3.2h trên 2×T4):** Cùng ResNet-50, 100 epochs, SGD `lr=1e-5, wd=1.0, bs=128`, FP16, `q_y=1/6`, `cmax=20`, FP64 Fast-DRO `ρ=0.50`, cùng Val-Ref `300` ảnh conflicting / Val-Select `360` ảnh:
  - `EXT-N`: Global Nominal (`τ = 0.43`) + Fast-DRO × `s1–s3`
  - `EXT-M`: Global Matched (`τ_glob = 0.43 * E_max/N` = `0.22933` cho B2 hoặc `0.23259` cho A2) + Fast-DRO × `s1–s3`
  - `EXT-P`: Per-Class (`τ_y = 0.43`) + Fast-DRO × `s1–s3`
- **Tương phản chính:** `EXT-M − EXT-N` (paired Test WGA theo từng seed, best-val checkpoint).

---

### E2 (CRITICAL — Giải quyết R2): Đối thủ Validation-Tuned Temperature $T$ Công bằng

- **Mục tiêu:** Trả lời sòng phẳng *"hiệu chỉnh ESS thêm giá trị gì so với dò trực tiếp nhiệt độ $T$ trên Val-Select trong cùng họ sampler?"* (cùng OT scores, cùng $q_y=1/K$, cùng `cmax=20`, cùng FP64 Fast-DRO `ρ=0.50`).
- **Lưới ứng viên khóa sẵn (log-spaced 3 điểm phủ đủ vùng Sắc – Vừa – Phẳng, chọn trước từ `shared_T` thực tế):**
  - **Trên Clean Block C (`truck` rare, `shared_T` hiện có: `Match=1.72`, `Nom=2.78`):** Khóa lưới 3 ứng viên **`T ∈ {0.90, 1.60, 2.80}`** (hoặc `T ∈ {0.85, 1.55, 2.80}` — 3 điểm cách đều theo thang log, **không đặt đúng khớp `1.7186`** để mô phỏng lưới dò thực tế không biết trước đáp án!). × 3 seeds = **9 runs (~4.2h trên 2×T4)**.
  - **Trên E1 (`NICO++95 12×`):** Tính trước phạm vi nhiệt độ khả thi offline trên cache E1 (Phase 0.5) rồi khóa lưới log-spaced 3 điểm **`T ∈ {T_sharp, T_mid, T_flat}`** × 3 seeds = **9 runs (~2.8h trên 2×T4)**.
- **Quy tắc chọn công bằng (Zero Test Peeking):** Chọn **1 nhiệt độ thắng duy nhất** theo **mean Val-Select WGA** qua 3 seeds (ghi nhận đầy đủ cả lựa chọn per-seed để báo độ nhạy), sau đó mới đọc Test WGA của đúng ứng viên được chọn. Báo rõ **ngân sách tính toán (3× số run)** so với `Matched` (1× số run, 0 dò lưới).

---

### E3 (HIGH — Giải quyết R3): Kiểm tra Độ nhạy theo Mục tiêu $\tau$ trên Clean Block C

- **Mục tiêu:** Chứng minh hiện tượng *Too Flat* và hiệu quả hiệu chỉnh **không ăn may riêng tại `τ = 0.43`**.
- **Lưới khóa sẵn trên Clean Block C ($E_{\max}/N = 58.5366\%$ — mọi mốc đều khả thi):**

| Base $\tau$ | Nhánh Nominal (`E/N`) | Implied $E/E_{\max}$ | Nhánh Matched (`τ * 0.585366`) | Số run mới |
|---:|---:|---:|---:|---:|
| `0.25` | `0.25000` *(gần trùng `0.43`-Matched `0.25171`)* | `42.7%` | `0.14634` | **6** (`s1–s3`) |
| `0.43` | `0.43000` *(tái dùng `C1`)* | `73.5%` | `0.25171` *(tái dùng `C2`)* | **0** *(đã có)* |
| `0.50` | `0.50000` *(làm phẳng cực mạnh!)* | **`85.4%`** | `0.29268` | **6** (`s1–s3`) |

- **Tổng E3:** **12 runs mới (~5.5h trên 2×T4)**. Vẽ 2 đồ thị bổ sung nhau: (a) Base $\tau$ vs Test WGA (paired seeds), và (b) Achieved normalized ESS $E/E_{\max}$ vs Test WGA.

---

### E4 (HIGH — Giải quyết R6): Đối chứng Cross-Entropy Thuần (`ρ = 0`) trên Clean Block C

- **Mục tiêu:** Tách biệt hiệu ứng hiệu chỉnh ESS khỏi `Fast-DRO (ρ=0.50)`.
- **Thiết lập:** Dùng **đúng cùng xác suất tĩnh $p_i$** của `C1_global_nom` (`43.00%`) và `C2_global_match` (`25.17%`), chỉ đặt **`--fast-dro-rho 0.0`** (Cross-Entropy thuần) × 3 seeds = **6 runs (~2.8h trên 2×T4)** *(tùy chọn +3 runs `PerClass CE` nếu dư thời gian)*.
- **Đầu ra:** Bảng $2\times 2$ `{Nominal, Matched} × {CE, Fast-DRO}` kèm tương phản tương tác `(Matched_DRO − Nominal_DRO) − (Matched_CE − Nominal_CE)`.

---

### E5 (HIGH — Giải quyết R4): Bổ sung Seeds `4, 5, 6` trên Clean Block C & Block C+

- **Mục tiêu:** Nâng cỡ mẫu ghép cặp từ `n=3` lên **`n=6` paired seeds** trên cả hai manifest sạch chính (`Block C` & `Block C+`), siết khoảng bất định và kiểm tra độ ổn định của kết quả seed-2 trên Block C+.
- **Thiết lập:** Chạy thêm seeds **`4, 5, 6`** cho 2 arm chính (`Global Nominal` và `Global Matched`) trên Block C (6 runs) và Block C+ (6 runs) = **12 runs (~5.5h trên 2×T4)**. *(Tùy chọn +6 runs cho `Per-Class` nếu muốn đủ cả 3 arm ở 6 seeds.)*

---

## 3. Kế hoạch Chạy Gọn trong 4 Phiên Kaggle 2×T4 (~21–24 giờ tổng wall-clock)

Chia thành **2 Đợt (Waves)** với cổng dừng rõ ràng để tối ưu chi phí:

| Đợt | Notebook / Phiên Kaggle 2×T4 | Nội dung | Số runs | Wall-clock thực tế | Giải quyết phản biện |
|---|---|---|---:|---:|---|
| **Wave 1 (Quyết định sống còn)** | **Phiên 1:** `OTDiag_Rev_S1_NICO12x_E1_E2.ipynb` | **E1** (`NICO++95 12×`, `EXT-N/M/P` × 3s = 9) + **E2 on E1** (lưới 3 $T$ × 3s = 9) | **18** | **~5.5–6.0h** | **R1 (Chí mạng) + R2 (Chí mạng trên ảnh thật)** |
| **Wave 1 (Quyết định sống còn)** | **Phiên 2:** `OTDiag_Rev_S2_BlockC_E4_E2.ipynb` | **E4** (`Block C CE-only`, `Nom/Match` × 3s = 6) + **E2 on Block C** (`T ∈ {0.90, 1.60, 2.80}` × 3s = 9) | **15** | **~7.0–7.5h** | **R6 (Cao) + R2 (Chí mạng trên Block C)** |
| *STOP & CHECK* | *Kiểm tra kết quả Wave 1 trước khi chạy Wave 2* | — | *33* | *~13h* | *Đánh giá Gate B: E1 có chuyển giao lên ảnh thật không? E4 CE có dương không?* |
| **Wave 2 (Khóa chặt Accept)** | **Phiên 3:** `OTDiag_Rev_S3_BlockC_E3_Sensitivity.ipynb` | **E3** (`Block C τ=0.25 & τ=0.50`, `Nom/Match` × 3s = 12) | **12** | **~5.5–6.0h** | **R3 (Cao — loại trừ ăn may ở `τ=0.43`)** |
| **Wave 2 (Khóa chặt Accept)** | **Phiên 4:** `OTDiag_Rev_S4_BlockC_Cplus_E5_Seeds456.ipynb` | **E5** (`Seeds 4, 5, 6` cho `Nom/Match` trên Block C & Block C+ = 12) | **12** | **~5.5–6.0h** | **R4 (Cao — nâng lên 6 paired seeds sạch)** |
| **Tổng cộng** | **4 phiên độc lập (có auto-resume 10.5h)** | **E1 + E2 + E3 + E4 + E5 đầy đủ** | **57** | **~24–25.5h** | **Khóa sạch 5/5 lỗ hổng thực nghiệm còn lại!** |

*(Ghi chú: Phiên 1 và Phiên 2 hoàn toàn độc lập, có thể bấm chạy **song song cùng lúc** trên Kaggle 2×T4 — chỉ mất đúng **1 buổi (~7h)** là đã có câu trả lời cho R1, R2 và R6!)*

---

## 4. Quy tắc Diễn giải Kết quả & Chỉnh sửa Bản thảo (Không tô hồng số liệu)

| Kịch bản kết quả sau Wave 1–2 | Cách diễn giải & vị thế bản thảo chuẩn xác |
|---|---|
| **Kịch bản lý tưởng:** E1 ảnh thật dương rõ, E2 cho thấy Matched ngang ngửa Tuned $T$ với chi phí tune $1/3$, E3 dương ở cả `0.50`, E4 dương ở CE-only, E5 giữ vững trên 6 seeds. | Bài đạt chuẩn **Accept chắc tay tại CORE B** (thậm chí cân nhắc CORE A gọn). Nhấn mạnh *transferable, zero-grid concentration normalization* đã chứng minh trên cả ảnh ghép lẫn ảnh thật. |
| **Kịch bản trung tính (rất khả dĩ):** E1 ảnh thật dương hoặc khiêm tốn; E2 Tuned $T$ ngang/nhỉnh nhẹ Matched; E4 chỉ mạnh khi đi kèm Fast-DRO. | **Vẫn hoàn toàn đăng được CORE B!** Định vị rõ: harmonic matching không mở rộng lớp giả thuyết so với dò $T$ tốt nhất, nhưng loại bỏ lưới dò tốn 3× chi phí; nêu rõ tương tác với Fast-DRO nếu CE-only yếu. |
| **Kịch bản âm trên E1:** Trên `NICO++95 12×`, ESS hiệu chỉnh đúng về mặt toán (`80.6% → 43%`) nhưng WGA không đổi hoặc giảm. | **Báo cáo trung thực 100%, cấm đổi split tìm số đẹp!** Thu hẹp luận điểm WGA thành phụ thuộc cấu trúc bài toán/nhóm; nhấn mạnh đóng góp là chẩn đoán toán học & phân tích *khi nào* chỉnh mật độ tập trung chuyển hóa thành WGA và *khi nào không*. |

### Các hạng mục trau chuốt kỹ thuật cho `paper_ot_diagnostics/main.pdf` sau khi có E1–E5
1. **Đưa E1, E2, E3, E4, E5 vào Mục 5** (kèm 2 hình mới: `Fig 5: E1 Real-Photo 12× & E2 Tuning Trade-off` và `Fig 6: E3 Sensitivity E/E_max vs WGA & E4 2×2 CE/DRO`).
2. **Sửa hiển thị Table 2–4:** Giảm số cột thừa hoặc tách gọn để bỏ `\resizebox` quá nhỏ, chữ trong bảng dễ đọc ngay ở khổ LNCS.
3. **Ẩn danh double-blind trước khi nộp:** Che tên tác giả, trường, email (`nptrong2530@...`) và tên repo cá nhân; đẩy bảng seed mở rộng sang Supplementary nếu vượt giới hạn trang hội nghị.
4. **Cập nhật sổ cái cuối cùng:** Gộp toàn bộ `57` run mới vào `revision_ot_diagnostics/evidence/run_registry.csv` (`225 + 57 = 282` verified runs) kèm file `REVISION_DECISION.md`.

---

## 5. Bước đầu tiên để thực thi ngay
1. **Chốt lựa chọn E1:** Xác nhận dùng **`B2_keepC_12x_N5400`** (`min_cell=8`, `BG=91.3%`, `E_max/N=53.33%`, khuyến nghị #1) hay **`A2_prop95_12x_N5000`** (`min_cell=2`, `BG=95.86%`, `E_max/N=54.09%`).
2. Build và runtime-verify ngay **2 notebook Wave 1** (`Phiên 1: E1 + E2 trên NICO++95 12×` và `Phiên 2: E4 + E2 trên Block C`) để bấm chạy song song trong ~7 giờ.
