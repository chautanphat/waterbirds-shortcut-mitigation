# RCC P0 trên CPU: truck-rare và NICO++ B2

**Quyết định: chưa mở lượt GPU cho RCC trên hai phân bổ hiện tại.** So với đối chứng gần nhất là Global Matched, RCC không vượt ngưỡng sàng lọc ở bất kỳ target nào trong sweep với điểm OT gốc của B2 và điểm OT khôi phục của truck-rare. Giữ RCC làm đối chứng chẩn đoán.

## Đầu vào và kiểm tra khớp

- **NICO++ B2:** 5.400 ảnh train, sáu lớp. Dùng đúng cache và manifest E1 đã khóa hash trong protocol.
- **RoadVehicles truck-rare:** 2.000 ảnh train, bốn lớp. Khôi phục điểm tương đối từ xác suất Nominal bằng $-T_{\mathrm{Nom}}\log p(i\mid y)$. Trọng số trong lớp lớn nhất sau chuẩn hóa về trung bình 1 là 5,72, dưới cap 20. Nếu đã có phần tử bị clip ở 20 thì chuẩn hóa lại trong lớp sẽ cho ít nhất một trọng số từ 20 trở lên. Do đó có thể đảo softmax bằng log, với hằng số cộng theo lớp và đơn vị scale chung. $T_{\mathrm{Nom}}$ lưu làm tròn, nên nhiệt độ truck-rare ở đây là xấp xỉ.
- Đối chiếu ID, group và xác suất của cả ba baseline Nominal, Matched, Per-Class trên ba seed mỗi benchmark. Cả 18 vector khớp với phân phối dựng lại, với total variation lớn nhất $2.08\times10^{-11}$.
- Giữ $q_y=1/K$, cap 20 và đúng hàm tạo trọng số của baseline. RCC chỉ đổi mục tiêu nhiệt độ sang $C_{\mathrm{ref}}=(\sum_y q_y/e_y)^{-1}$.

## Kết quả chính ở target 0,43

TV là tỷ lệ tối thiểu của tổng xác suất phải chuyển giữa ảnh hoặc nhóm để biến một phân phối thành phân phối kia. Dấu của thay đổi conflict mass và độ phủ là **RCC trừ baseline**. Độ phủ kỳ vọng dùng số draw mỗi epoch bằng số ảnh train.

| Phân bổ | RCC so với | TV theo ảnh | TV theo nhóm | Thay đổi mass nhóm xung đột | Thay đổi số ảnh khác nhau kỳ vọng |
|---|---|---:|---:|---:|---:|
| Truck-rare | Global Matched | 0,44% | 0,21% | +0,13 điểm % | −4,0 / 2.000 draw |
| Truck-rare | Per-Class | 1,31% | 0,58% | −0,09 điểm % | +3,7 / 2.000 draw |
| NICO++ B2 | Global Matched | 1,19% | 0,33% | −0,29 điểm % | +29,2 / 5.400 draw |
| NICO++ B2 | Per-Class | 2,53% | 0,50% | −0,08 điểm % | −6,7 / 5.400 draw |

RCC đạt $C_{\mathrm{ref}}=43\%$ trên cả hai tập. Trên truck-rare, $T$ đổi từ khoảng 1,7186 của Matched xuống 1,6972 và $E/E_{\max}$ là 42,03%. Trên B2, $T$ đổi từ 1,6000 lên 1,6532 và $E/E_{\max}$ là 45,39%. Đặt lại target Global Matched ở hai mức $E/E_{\max}$ này tái tạo phân phối RCC với TV dưới $10^{-9}$. Hai hiệu chỉnh dùng cùng một họ sampler một nhiệt độ. Điểm khác biệt cần tìm là lợi ích của **quy tắc đặt target hoặc transfer**.

## Sweep và điều kiện khác biệt

- Chạy 14 target mỗi tập, gồm 0,10–0,70 theo bước 0,05 và mốc 0,43. RCC đạt 28/28 target với sai số lớn nhất $8.81\times10^{-13}$. Không quan sát bước giảm $C_{\mathrm{ref}}$ lớn hơn $10^{-10}$ trên lưới 401 điểm $T$. Ca tổng hợp kiểm tra clipping có tác động và fallback khi mọi điểm bằng nhau. Đây là kiểm tra số trên mapping đã dùng.
- Trên sweep gốc, TV theo ảnh giữa RCC và Matched tối đa **1,46% truck-rare / 2,55% B2**, và TV theo nhóm tối đa **0,76% / 0,78%**. Các chênh lệch với Per-Class có lúc lớn hơn, tới **3,06% / 5,94%** TV theo ảnh ở các target khác. Ở target 0,60, Nominal bất khả thi trên cả hai phân bổ do trần $E_{\max}/N$ lần lượt là 58,54% và 53,33%.
- **Nhân bản theo lớp:** nhân bản riêng từng lớp 2× và 4× rồi gộp xác suất các bản sao về ID ban đầu. RCC và Per-Class giữ TV dưới $5\times10^{-16}$. Global Matched thay đổi tối đa 0,21% TV trên truck-rare và 0,50% trên B2 khi giải lại ở cùng target 0,43. Kiểm tra này giữ phân phối điểm điều kiện theo lớp.
- **Thay độ phân tán điểm:** nhân độ phân tán điểm của lớp nhỏ nhất hoặc lớn nhất với 0,5 hoặc 2, giữ số ảnh. Sau khi hiệu chỉnh lại ở 0,43, TV RCC–Matched có thể tới **6,24% trên truck-rare và 7,77% trên B2**. Đây là phép thử tổng hợp và gợi ý điều kiện để tìm một phân bổ thực có khác biệt lớn hơn.

Ngưỡng sàng lọc đã nêu trước khi xem kết quả là **5% TV theo ảnh, hoặc 1 điểm phần trăm TV theo nhóm hay chênh lệch tổng conflict mass**. RCC không vượt ngưỡng nào so với Matched trên sweep gốc của cả hai tập. Ngưỡng này phục vụ quyết định chi phí. Thử nghiệm chỉ đo phân phối và chưa đo WGA.

## Tái chạy và dữ liệu

Từ thư mục gốc repo, chạy **.venv/Scripts/python.exe revision_ot_diagnostics/run_rcc_p0.py**. Script xuất sampler_metrics.csv, rcc_comparisons.csv, archive_parity.csv, replication.csv, score_perturbations.csv, probabilities_primary_targets.csv và provenance.json cùng thư mục báo cáo. Các file xác suất theo img_id bao phủ 0,30, 0,43, 0,60.
