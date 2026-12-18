# Tiến độ nghiên cứu · POTER ranking audit

Cập nhật 15/12/2026. Bản thảo hiện tại là [Who Gets the Weight? P3](../../paper_ot_rank_p3/main.pdf), 21 trang, 180 lượt huấn luyện gồm 10 lần chạy lại đối chứng B. Mục 9 và Bảng 10 báo cáo thí nghiệm hệ số loss. [Mã nguồn Overleaf](../../paper_ot_rank_p3/Who_Gets_the_Weight_P3_Overleaf.zip) và [gói phân tích](../../paper_ot_rank_p3/Who_Gets_the_Weight_P3_Analysis.zip) đi kèm. Giữ riêng [bản P2](../../paper_ot_rank_p2/main.pdf) và [bản P1](../../paper_ot_rank_p1/main.pdf).

| Hạng mục | Trạng thái | Bằng chứng hoặc điều còn thiếu |
|---|---|---|
| Baseline | Đã quan sát | 100 lượt cũ, 4 cấu hình, 16 trang |
| P0 kiểm tra B | Đạt trên dữ liệu lịch sử | 10/10 đối chứng, xem B_controls.csv |
| P0 tổng thể | Đã hoàn tất kiểm toán, có bảo lưu | [Báo cáo](baseline_audit.md), [ma trận tài liệu](related_work_matrix.md), p0_evidence và P0_SHA256SUMS.txt |
| P1 thiết kế | Đã chọn nhánh 30 | Chạy lại toàn bộ B. 358 selection, 1.792 test. D008–D010 |
| P1 thực nghiệm | 30/30 | Hai ZIP gốc, 3.000 epoch validation, 60 bộ dự đoán và sáu bảng đã tái tạo trong [gói phân tích](../../paper_ot_rank_p1/Who_Gets_the_Weight_P1_Analysis.zip). Bản ZIP chứa mã băm checkpoint. File trọng số nằm ngoài ZIP. |
| P1 kết luận | Ủng hộ R dưới CE | [Diễn giải](interpretation.md), Mục 7, Bảng 7. G dưới CE và tương tác trên R còn bất định. |
| P2 Waterbirds | 30/30 lượt chính thức | [Protocol](p2_waterbirds/P2_protocol.json), [ma trận](p2_waterbirds/matrix.csv), [chẩn đoán](p2_waterbirds/diagnostics.json), [kit](p2_waterbirds/Waterbirds_P2_Kit.zip), [kết quả test](p2_waterbirds/Waterbirds_P2_joint_results.zip). |
| P3 NICO++ B2 | Đủ 20/20 lượt | Đã kiểm tra cả bốn ZIP và [kết quả gộp](p3_b2/four_parts/NICO_P3x4_joint_results.zip). [Bộ notebook](p3_b2/four_parts/NICO_P3x4_Kit.zip), [hướng dẫn](p3_b2/four_parts/README_VI.md) và [protocol](p3_b2/four_parts/protocol.json). |
| P4 | Chờ | Chưa cam kết GPU. |

## P3 · Kết quả ngày 15/12/2026

Thí nghiệm thăm dò trên NICO++ B2, 5.400 ảnh train, 358 ảnh chọn checkpoint, 1.792 ảnh test, 36 nhóm. Đã xác minh 2.000 epoch validation, 100 bộ dự đoán và 30 phép so sánh. CE và FastDRO lấy cùng chuỗi mẫu cho từng cặp seed và cách gán. Giữ đủ 20 lượt. Loại 19 bước AMP bị bỏ qua trong 86.000 bước khỏi thống kê hệ số. Mười lượt B tái tạo đúng dự đoán P1 ở checkpoint đã chọn và epoch cuối nên không gộp như bằng chứng độc lập.

Tại epoch 100, Q5 gồm 1.081 ảnh xếp cao nhất theo OT trong nhóm. Khi đảo thứ tự F, FastDRO tăng tỷ trọng hệ số loss của Q5 từ 3,80% lên 4,51% trên cùng lượt lấy mẫu. Khi xáo trộn B, tỷ trọng giảm từ 20,77% xuống 19,73%. Cả 5 seed cùng dấu cho từng hiệu ứng. Chênh lệch U_F − U_B đạt +1,76 điểm phần trăm, khoảng tin cậy t ghép cặp 95% [1,30, 2,22].

| Mốc | R = B−F dưới CE | R dưới FastDRO | R FastDRO trừ R CE và khoảng 95% |
|---|---:|---:|---:|
| Epoch 100 | 13,82 | 9,97 | −3,85 [−11,02, +3,32] |
| Chọn bằng validation | 12,20 | 9,15 | −3,04 [−11,62, +5,53] |

R đo chênh lệch WGA test theo điểm phần trăm. Ở epoch 100, R giảm ở 3 seed, hòa ở 1 và tăng ở 1. FastDRO bù một phần ở mức hệ số loss. Chưa đủ bằng chứng cho kết luận bù ổn định về WGA hoặc quan hệ nhân quả. P3 không chạy A nên không ước lượng lại G = A−B.

## P2 · Kết quả test ngày 15/12/2026

Kiểm định chính đạt tiêu chí đã khóa. Dưới CE, B−F trung bình là **+10,05 điểm WGA** trên 5.794 ảnh test, dương cả 5 seed, khoảng tin cậy t ghép cặp 95% [8,21, 11,88]. Bootstrap 10.000 lần theo ảnh trong từng nhóm, giữ cố định các mô hình, cho khoảng 95% [9,17, 11,11]. Hai khoảng đo hai nguồn bất định riêng.

| Loss | A gốc (%) | B xáo trộn (%) | F đảo (%) | B−F (điểm) | A−B (điểm) |
|---|---:|---:|---:|---:|---:|
| CE | 71,83 | 61,18 | 51,14 | 10,05 | 10,65 |
| FastDRO | 79,51 | 72,18 | 66,43 | 5,75 | 7,34 |

WGA là trung bình của 5 giá trị nhỏ nhất theo nhóm, mỗi seed dùng checkpoint đã chọn trên validation. Các chênh lệch được tính trước khi làm tròn. Các kết quả sau mang tính thăm dò. Dưới CE, A−B có khoảng 95% [7,57, 13,72]. So với CE, FastDRO thay đổi B−F −4,30 điểm [−7,16, −1,44] và A−B −3,31 điểm [−7,99, 1,36]. Với checkpoint cuối, B−F dưới CE đạt +9,64 điểm [7,16, 12,12]. Chỉ so sánh mô tả giữa các bộ dữ liệu.

Đã chạy `python worker.py merge 1` trên hai ZIP gốc ở Desktop, kiểm tra cả hai khóa, 3.000 epoch validation và tính lại các chỉ số từ 60 bộ dự đoán test. Một bước AMP bị bỏ qua trong FastDRO_F_41005 tại epoch chỉ số 63 (đếm từ 0). Giữ đủ 30 lượt theo kế hoạch. Xem D013 trong DECISIONS.csv.
