# Hướng 1 — Báo cáo ba mục CPU

## 1. Bằng chứng và phạm vi đóng góp

Ledger có 252 run ID duy nhất, gồm 243 lượt đánh giá test và 9 lượt chỉ đánh giá validation. Hồ sơ baseline lưu SHA-256 của bản chính, bản mở rộng, hai ZIP, ledger và khóa split. Audit A nối 18 lượt train với sáu vector xác suất lịch sử, cộng hai vector RCC từ đối chứng CPU. Mỗi vector được hoán vị 1.000 lần trong lớp. Cả 12 test đều pass, gồm hai kiểm tra mới cho trường hợp cùng ESS nhưng khác khối lượng nhóm và nhóm có xác suất cực nhỏ hoặc bằng 0. [Baseline và SHA-256](baseline_manifest.json) · [Bảng luận điểm và bằng chứng](CLAIM_EVIDENCE_MATRIX.csv) · [Nhật ký test](test_log.txt)

Khi chuyển Nominal sang Matched, phần tập trung *bên trong nhóm* chiếm 72,1% mức tăng trên truck-rare và 91,2% trên B2, theo phân rã của (1/C_{mathrm{ref}}-1). Theo trọng số của (E/E_{max}), hai tỷ lệ lần lượt là 60,2% và 86,7%. Trong 1.000 phép hoán vị mỗi vector, không phép nào đạt tổng khối lượng nhóm xung đột cao bằng cách gán OT đã lưu. Đóng góp thực nghiệm nằm ở việc tách mức tập trung khỏi vị trí gán trọng số. Kết quả accuracy của can thiệp hoán vị vẫn bỏ ngỏ. [Bảng Audit A và hoán vị](../audit_a_permutation/report_table.csv) · [Kiểm tra đồng nhất thức](MATH_NOTES.md) · [Đối chiếu tiền lệ](RELATED_WORK_GAP.md)

## 2. Sweep sampler có clipping

Trên mỗi phân bổ, dùng 83 mốc nhiệt độ trong khoảng (10^{-3}) đến (10^2), gồm các nhiệt độ đã train trong lưới lịch sử. Chạy 13 mục tiêu cho mỗi quy tắc Nominal, Matched, Per-class và RCC với cap 20. Trong 104 lượt giải, 96 đạt mục tiêu theo sai số (10^{-5}) của đại lượng được kiểm soát. Tám yêu cầu vượt đầu trên của solver đều là Nominal 0,60–0,90. Trần (E_{max}/N) tương ứng là 58,54% và 53,33%.

Trên cả hai lưới, (E/E_{max}) và số ảnh khác nhau kỳ vọng tăng hoặc giữ nguyên theo nhiệt độ trong sai số kiểm tra (10^{-9}). Khối lượng nhóm xung đột có đoạn tăng lẫn đoạn giảm. Vì vậy, một hướng thay đổi nhất quán của ESS chưa đủ để suy ra hướng thay đổi của khối lượng nhóm. Trên B2, (T=1) đưa **29,30%** xác suất đến nhóm xung đột, còn (T=3{,}36) đưa **20,27%**, trong khi số ảnh khác nhau kỳ vọng tăng từ **1.766 lên 2.696** trong 5.400 lượt rút.

Điểm B2 đọc từ cache gốc. Điểm truck-rare khôi phục từ xác suất Nominal chưa chạm cap. Sai khác TV sau khi dựng lại Matched và Per-class dưới (4	imes10^{-13}). Với (T=1), TV là (4{,}59	imes10^{-7}), phù hợp với giới hạn độ chính xác khi nhiệt độ nguồn đã được lưu làm tròn. Số nguồn nền và ảnh xe kỳ vọng có cho truck-rare. Manifest B2 chỉ hỗ trợ độ phủ theo ảnh. Mọi điểm trên đường là phép đo sampler tại score đã cố định. [Hình sweep](temperature_path.png) · [Bảng khả thi](target_feasibility.csv) · [Kết quả theo ô](temperature_group_metrics.csv)

## 3. Tính lại quyết định từ log validation

Tái lập 24 log gồm 18 lượt dò nhiệt độ và sáu lượt Matched. Khôi phục số ảnh đúng từ các cột accuracy từng nhóm. Trong mỗi lượt, chọn checkpoint theo WGA, accuracy trung bình rồi epoch sớm hơn. Trong mỗi lưới, chọn nhiệt độ theo tổng số đúng của nhóm tệ nhất qua ba seed, tổng số ảnh đúng rồi nhiệt độ nhỏ hơn. Cả hai thứ hạng và hai nhiệt độ chọn đều khớp với artifact gốc. Đối chiếu test dùng các lượt đã đánh giá lưu trong ledger.

| Phân bổ | Nhiệt độ chọn | Val WGA, local / Matched | Test WGA, local / Matched | Kết quả |
|---|---:|---:|---:|---|
| Truck-rare | (1), biên dưới | 60,00% / 55,56% | 71,11% / 67,78% | Local hơn 3,33 điểm |
| NICO++ B2 | (3{,}36), biên trên | 60,00% / 60,00% | 57,33% / 61,33% | Matched hơn 4,00 điểm |
| NICO++ B2, chuyển (T=1) từ truck-rare | (1) | 50,00% / 60,00% | 56,67% / 61,33% | Matched hơn 4,67 điểm |

Trên B2, Matched và ứng viên thắng local hòa ở WGA 60% tại mỗi seed. Số epoch đạt WGA tối đa lần lượt là **5/13/1** và **9/20/10**. Tiêu chí accuracy trung bình chọn được một epoch ở mỗi seed cho cả hai cấu hình. Bước nhảy accuracy mỗi nhóm là 10 điểm trên B2 và 3,33 trên truck-rare. Kho lưu trữ được rà chỉ có log tổng hợp theo epoch cho các lưới, nên phần độ ổn định khi resample từng ảnh vẫn thiếu đầu vào. Các bảng mô tả lựa chọn trong lưới đã chạy và giữ ô test trống đối với ứng viên chỉ có validation. [Bảng chọn nhiệt độ](temperature_selection.csv) · [Checkpoint và số epoch hòa](validation_replay.csv)

**Lệnh chạy lại từ gốc repo**

```powershell
.\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider revision_ot_diagnostics/tests
.\.venv\Scripts\python.exe revision_ot_diagnostics/run_audit_a_permutation.py
.\.venv\Scripts\python.exe revision_ot_diagnostics/run_direction1_cpu_followup.py
```
