# P3 · NICO++ B2 · Bộ 4 notebook cho 20 lượt

Mục tiêu là kiểm tra liệu Fast-DRO có tăng hệ số loss cho những ảnh ban đầu đứng cao trong thứ hạng OT khi đảo thứ hạng hay không. Giữ nguyên 20 tổ hợp, 5 seed, 100 epoch, checkpoint, tập dữ liệu và các vector sampling của P3. Bản này chỉ chia lại việc chạy, dùng tên tệp và khóa riêng. Tránh chạy thêm bộ 2 phần hoặc gắn output của hai phiên bản vào nhau.

## Chạy trên Kaggle

1. Import mỗi notebook NICO_P3x4_Part1 đến Part4 vào một phiên riêng. Mỗi notebook tự chứa mã và vector sampling. Không cần gắn cả gói ZIP.
2. Gắn NICO++ Track 1 gốc như P1. Chọn 2 GPU T4, bật Internet để tải ResNet-50 V1 hoặc gắn thêm resnet50-0676ba61.pth gốc. Cần ít nhất 4,5 GB dung lượng làm việc trống mỗi phiên và dung lượng riêng nếu phải giải nén ảnh.
3. Để MERGE_ONLY = False và bấm Run All. Sau hai thông báo Smoke OK và Locked cho 5 lượt, mỗi GPU hiện danh sách công việc. ETA trong log chỉ tính lượt hiện tại. Nếu phiên bị ngắt, gắn lại toàn bộ output P3x4_partN đã lưu của đúng phần, cùng ảnh, rồi chạy lại. Khôi phục từ checkpoint gần nhất mỗi 10 epoch.
4. Tải NICO_P3x4_part1_results.zip đến NICO_P3x4_part4_results.zip. Giữ tên gốc. Nếu muốn tự gộp, dùng bản sao CPU của một notebook trong bộ này, gắn cả bốn ZIP và bật MERGE_ONLY = True. Không cần ảnh. Tải NICO_P3x4_joint_results.zip sau khi Run All.

## Thời gian dự kiến

P1 mất trung bình 39,76 phút mỗi lượt. GPU chạy 3 lượt cần khoảng 119 phút huấn luyện. Cộng phần chuẩn bị, ghi hệ số và dự đoán ở 5 checkpoint, dự trù 2–2,5 giờ cho một phiên. Thời gian thực tế có thể dài hơn. Nếu quota cho phép, 4 phiên song song cần 8 T4. Với 2 phiên cùng lúc cần 2 đợt, khoảng 4–5 giờ. Chạy tuần tự cần khoảng 8–10 giờ. Chưa tính thời gian chờ cấp GPU và gộp kết quả.

## Phân bổ lượt chạy

| Phần | GPU 0 | GPU 1 |
|---|---|---|
| 1 | CE_B_41001 → FastDRO_F_41001 → CE_B_41005 | FastDRO_B_41001 → CE_F_41001 |
| 2 | CE_F_41002 → FastDRO_B_41002 → FastDRO_B_41005 | FastDRO_F_41002 → CE_B_41002 |
| 3 | CE_B_41003 → FastDRO_F_41003 → CE_F_41005 | FastDRO_B_41003 → CE_F_41003 |
| 4 | CE_F_41004 → FastDRO_B_41004 → FastDRO_F_41005 | FastDRO_F_41004 → CE_B_41004 |

## Cách đọc kết quả

- contrasts.csv có các hàng e025, e050, e075, e100 và selected. Các mốc là số epoch đã chạy xong. selected dùng WGA validation, rồi micro accuracy, rồi epoch sớm nhất. Không chọn mốc theo test.
- U_F là tổng hệ số loss của nhóm Q5 trừ mức chia đều trong chính batch đã lấy, chia cho số bước hợp lệ, nhân 100. Q5 gồm các ảnh có quantile thứ hạng gốc từ 0,8 trong từng nhóm. U_F và U_F_minus_B dương ở e100 phù hợp với giả thuyết bù hệ số trong F. Kiểm tra thêm I_R = (B−F) FastDRO − (B−F) CE. I_R âm nghĩa là mức giảm WGA khi đảo nhỏ hơn dưới Fast-DRO. Cần xem cả 5 seed và khoảng tin cậy, không suy ra quan hệ nhân quả.
- per_fit.csv, by_group_quintile.csv và các bảng *_images.csv.gz chứa thống kê tích lũy. D đếm số lần ảnh xuất hiện trong các bước hợp lệ, C là tổng hệ số, M là trung bình hệ số nhân kích thước batch. M để trống khi ảnh chưa được lấy ở bước hợp lệ.
- Trong ZIP từng phần, trace.npz lưu mảng idx, loss, v theo epoch và thứ tự rút, cùng skip theo bước. idx là vị trí trong protocol/assignments.npz, tra ids, g, quantile và xác suất F hoặc B theo seed. Mỗi epoch có 42 batch 128 và một batch 24. v là đạo hàm của loss batch theo loss từng ảnh, đã loại hệ số AMP. Mỗi lần rút lặp lại được tính riêng. Bỏ bước AMP skip khỏi phân tích hệ số, giữ log thô.
- verify.py là bài kiểm thử CPU bằng dữ liệu mô phỏng. Không dùng đầu ra kiểm thử làm số liệu paper. Gói không kèm ảnh hoặc trọng số pretrained.
