# Handoff nghiên cứu RoadVehicles × POTER

**Câu hỏi chốt:** Với cùng ngân sách gán nhãn tham chiếu, khi POTER dành quá ít lượt học cho một nhóm xe–bối cảnh, hiệu chỉnh độ tập trung của trọng số giúp được đến đâu? Khi nào việc đưa bối cảnh đó vào tập tham chiếu còn tạo thêm khác biệt?

**Mạch bài:** POTER chấm điểm ảnh train theo tập tham chiếu (ref) → RoadVehicles mở rộng phép đánh giá trực quan từ 2×2 lên 4×8 → đo ảnh hưởng của điểm OT và cách chuyển điểm thành xác suất lấy mẫu → dùng độ chính xác trên các nhóm liên quan để kiểm tra hệ quả. RoadVehicles là công cụ nghiên cứu chính. NICO++ cung cấp đối chứng ngoài trên ảnh thật cho phần hiệu chỉnh đã chạy.

**Việc giao ngay:** chạy pilot thay thành phần ref trên RoadVehicles truck-rare, bắt đầu bằng tính điểm OT và xác suất lấy mẫu. Các danh sách ảnh đã khóa. Hiện chưa có kết quả OT hoặc accuracy của pilot. Bản thảo hiện hành báo các kết quả với ref cố định. Handoff này cập nhật thứ tự công việc so với kế hoạch cũ: có thể bắt đầu pilot ngay; chấm ảnh chỉ quyết định cách diễn giải phân tích hình cắt.

## 1. Bằng chứng mang sang bài mới

| Dữ liệu đã có | Kết quả | Dùng để lập luận |
|---|---|---|
| RoadVehicles Hard, phân tích lịch sử dùng cross-entropy | 190 ảnh car/downtown chiếm 19% ảnh car nhưng POTER mặc định chỉ dành 2,35% lượt rút trong lớp cho ô này. Per-Class đưa số ảnh khác nhau kỳ vọng mỗi epoch từ 14,0 lên 85,3. | Đếm ảnh trong kho và đo số ảnh sampler đưa vào quá trình học là hai phép đo khác nhau. |
| Hard, ref và validation chọn checkpoint tách theo nguồn | WGA trung bình ba seed: mặc định 57,04%, ERM 63,33%, Global ESS + Fast-DRO 79,63%, Per-Class ESS + Fast-DRO 80,37%. | Cấu hình huấn luyện có thể sửa đáng kể kết quả mặc định. Chênh lệch từ 57 lên 80 gồm cả thay sampler và loss. |
| Cùng điểm OT, cùng Fast-DRO, đổi từ ESS danh nghĩa sang ESS theo trần khả đạt | WGA tăng 7,41 điểm trên truck-rare, tăng 4,67 điểm trên NICO++ B2 và giảm 0,67 điểm trên NICO++ parent. | Đã có bằng chứng trực tiếp về tác động của quy tắc hiệu chỉnh; dấu và độ lớn phụ thuộc phân bổ. |

Điểm còn mở là **thành phần ref**. Các đối chứng trên chủ yếu thay cách dùng điểm từ một ref đã định. Muốn kết luận rằng thiếu bối cảnh trong ref ảnh hưởng đến nhóm đó, phải thay ref ở cùng ngân sách. [Phân tích lịch sử](../paper_roadvehicles/main.tex) · [Kết quả Hard theo giao thức tách ref](../revision_ot_diagnostics/evidence/p1_paired_contrasts.json) · [Bảng đối chứng hiệu chỉnh](../revision_ot_diagnostics/evidence/handoff_main_results.csv)

## 2. Pilot CPU — thay ref trước, đo sampler trước khi train

**Đầu vào.** Dùng block `block_c_8x_truck_rare`, 2.000 ảnh train, 420 ảnh trong pool ref, 960 ảnh chọn checkpoint và cùng tập test 2.880 ảnh. File ID có 15 vòng, mỗi vòng gồm ba ref, mỗi ref 140 ảnh với ngân sách từng lớp cố định ở 30 car, 30 motorcycle, 30 truck và 50 bicycle.

| Ref | Thành phần trong mỗi vòng | Vai trò |
|---|---|---|
| `broad` | 10 ảnh ở mỗi ô trong 14 ô xung đột | Mốc phủ đủ bối cảnh |
| `restricted` | Bỏ một ô mỗi lớp, phân bổ lại ngân sách vào 10 ô còn lại | Can thiệp chính |
| `broad_redraw` | Vẫn đủ 14 ô, dùng 140 ID khác với ref rộng của cùng vòng | Đo dao động khi đổi ảnh nhưng giữ độ phủ |

1. Đọc [danh sách ID](../paper_rv_reference_diagnostics/reference_pilot_ids.csv) và [manifest lock](../revision_ot_diagnostics/evidence/p1_manifest_lock.json). Tái dùng hoặc dựng bộ feature train/ref bằng [runner hiện có](../revision_ot_diagnostics/ot_diagnostics_p1_runner.py). Ghép feature theo `img_id`; mỗi lần đổi ref phải giải lại [OT theo lớp](../baselines/poter/ot_reweight.py). Có thể dựng lại danh sách bằng [script pilot](../paper_rv_reference_diagnostics/prepare_reference_pilot.py).
2. Với mỗi ref, giữ nguyên feature train, quy tắc chuẩn hóa score, cap 20, khối lượng mỗi lớp 1/4 và loss dùng ở giai đoạn huấn luyện. Giải nhiệt độ Global Matched cho ESS bằng 43% trần khả đạt. Lưu nhiệt độ, ESS đạt được và xác suất từng ảnh train. Tính thêm xác suất với nhiệt độ cố định **T = 1**, giá trị đã thắng trên validation của truck-rare trong [thí nghiệm trước](../revision_ot_diagnostics/extracted/blockc_temp9/summaries/selected_temperature.json).
3. Với mỗi vòng, lấy đúng **bốn ô bị bỏ** và đo tổng xác suất rút ảnh train thuộc bốn ô đó ở cả ba ref. Lưu khối lượng từng ô để thấy nếu các thay đổi trái dấu triệt tiêu nhau. Đầu ra tối thiểu là bảng theo vòng, ref, chính sách nhiệt độ, bốn ID nhóm, khối lượng từng nhóm và ESS.

**Quyết định GPU đã định trước.** Ở nhánh Matched, tính cho từng vòng hai trị tuyệt đối: chênh tổng khối lượng rộng–hẹp và chênh rộng–rộng đổi ảnh. Chạy tiếp nếu trung vị chênh rộng–hẹp **đạt ít nhất 1 điểm phần trăm và lớn hơn trung vị chênh rộng–rộng đổi ảnh**. Đây là ngưỡng chi ngân sách. Ref hẹp chia sẻ một phần ID với ref rộng, còn ref rộng đổi ảnh dùng ID khác; các vòng cũng dùng lại cùng pool. Báo các chênh lệch có dấu và phân bố theo vòng, không diễn giải 15 vòng như 15 bộ dữ liệu độc lập.

## 3. Nếu qua ngưỡng, chạy đúng một phép so sánh 2×2

Chọn vòng có chênh rộng–hẹp gần trung vị nhất; nếu hòa, lấy vòng có ID nhỏ hơn. Khóa bốn ID nhóm, tất cả xác suất lấy mẫu và tiêu chí chọn checkpoint trước khi train. Giữ nguyên Fast-DRO ở ρ = 0,50, backbone, augmentation, số bước và split giữa bốn nhánh.

| Ref | T = 1 cố định | Global Matched, 43% trần ESS |
|---|---|---|
| Rộng | A | B |
| Hẹp | C | D |

Ba seed ghép cặp cho mỗi nhánh, tổng **12 lượt**. Cấu hình có 140 ảnh ref cần được train đúng theo ref mới. Chỉ số chính là accuracy trung bình đều trên **bốn ô bị bỏ khỏi ref hẹp**, đánh giá trên cùng ảnh test tại checkpoint đã chọn bằng validation. Báo từng seed, từng ô, WGA và accuracy toàn tập.

- **B − D** đo lợi ích của ref rộng khi hai sampler đã khớp mức tập trung.
- **A − C** đo lợi ích của ref rộng ở một nhiệt độ cố định.
- **(A − C) − (B − D)** đo mức hiệu chỉnh thu hẹp chênh lệch rộng–hẹp. Giá trị dương là chênh lệch nhỏ đi; cần đọc kèm bốn accuracy gốc để phân biệt nhánh hẹp được cải thiện với nhánh rộng bị giảm.

## 4. Khi nào chốt bài?

- **Pilot dưới ngưỡng:** kết thúc nhánh này sau bước CPU. Báo độ nhạy của sampler với thành phần ref trên phân bổ đã thử. Phần accuracy của bài dựa trên các so sánh ref cố định đã hoàn tất.
- **Qua ngưỡng và B tốt hơn D nhất quán:** trên phân bổ đã kiểm tra, việc phủ bối cảnh trong ref còn tạo lợi ích ngay cả sau khi khớp ESS. Báo độ lớn, biến động theo seed và cái giá trên các nhóm khác.
- **Chênh rộng–hẹp giảm khi hiệu chỉnh:** nếu accuracy của D tăng so với C, báo mức cải thiện và phần chênh còn lại. Nếu kết quả đảo theo seed hoặc gần nhau nhưng bất định lớn, ghi nhận kết quả chưa phân định. Ba seed trên một vòng được chọn chỉ hỗ trợ kết luận có điều kiện.

**Sản phẩm cuối vòng:** một bảng pilot 15 vòng, một quyết định GPU có thể tái lập và, nếu qua ngưỡng, một bảng accuracy 2×2. Cập nhật [bản thảo](../paper_rv_reference_diagnostics/main.tex) theo đúng kết quả. Phân tích [391 hình cắt](../revision_roadvehicles/paired_foreground_context.py) là bằng chứng bổ trợ về phản ứng theo bối cảnh. Giữ giới hạn về chất lượng nhãn cho tới khi có kết quả chấm mù.
