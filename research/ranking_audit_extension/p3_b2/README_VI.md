# P3 · Fast-DRO có bù cho các ảnh ít được lấy mẫu?

Đây là thí nghiệm thăm dò trên NICO++ B2 với thứ hạng POTER gốc. Cả hai phần dùng chung bộ ảnh, kiến trúc và protocol. B xáo trộn xác suất trong từng nhóm, F đảo thứ tự. Mỗi phần chứa cả CE và Fast-DRO. Một phần có B cho các seed lẻ và F cho các seed chẵn, phần kia chạy các nhánh còn lại. Phải ghép hai phần để so sánh cùng seed. Không cộng 20 lượt này vào mẫu lịch sử để tính khoảng tin cậy.

## Chạy trên Kaggle

1. Import mỗi file .ipynb vào một phiên riêng. Chỉ cần import notebook tương ứng, mã nguồn và xác suất đã được nhúng.
2. Add Input bộ NICO++ Track 1 gốc giống P1. Có thể gắn thư mục ảnh hoặc ZIP Track 1 còn nguyên đường dẫn, ví dụ rock/bear/rock_000063.jpg. Không dùng ZIP kết quả P1 thay dữ liệu ảnh.
3. Chọn GPU T4 ×2 và bật Internet để tải ResNet-50 ImageNet V1. Khi tắt Internet cần gắn thêm resnet50-0676ba61.pth đúng phiên bản. Dành tối thiểu 7 GB dung lượng làm việc trống mỗi phiên, chưa tính phần giải nén ảnh nếu cần.
4. Để MERGE_ONLY = False và Run All. Kiểm tra Smoke OK cho hai loss và Locked cho 10 lượt trước khi để chạy lâu. Mỗi GPU xử lý 5 lượt, mỗi lượt 100 epoch. Thời gian P1 trung bình 39,76 phút/lượt trên T4. Năm lượt nối tiếp mất khoảng 3 giờ 19 phút thuần train theo tốc độ cũ. Dự trù 4–5 giờ mỗi phiên có thêm kiểm tra, ghi log và đánh giá. Đây là ước tính, chưa đo trên T4 với P3.
5. Lưu NICO_P3_part1_results.zip và NICO_P3_part2_results.zip. Giữ thư mục output đầy đủ P3_part1 hoặc P3_part2 nếu cần khôi phục. Nếu bị ngắt, gắn lại output có run_lock.json và các thư mục job trong đúng cấu trúc cùng ảnh Track 1. Chạy lại phần tương ứng. Nếu Kaggle chưa lưu checkpoint thì không thể phục hồi phần tiến độ chưa lưu.
6. Khi có đủ hai ZIP, tạo phiên CPU với một notebook bất kỳ. Chỉ gắn hai file ZIP còn nguyên tên, đổi MERGE_ONLY = True. Run All để lấy NICO_P3_joint_results.zip. Có thể gộp cục bộ từ thư mục mã, đặt P3_INPUT và P3_WORK vào thư mục đầu vào và đầu ra riêng rồi chạy python worker.py merge 1. Giữ Python assertions bật.

## Đọc kết quả

- contrasts.csv có các hàng e025, e050, e075, e100 và selected. Các mốc là số epoch đã chạy xong. selected dùng WGA validation, rồi micro accuracy, rồi epoch sớm nhất. Không chọn mốc theo test.
- U_F là tổng hệ số loss của nhóm Q5 trừ mức chia đều trong chính batch đã lấy, chia cho số bước hợp lệ, nhân 100. Q5 gồm các ảnh có quantile thứ hạng gốc từ 0,8 trong từng nhóm. U_F và U_F_minus_B dương ở e100 phù hợp với giả thuyết bù hệ số trong F. Kiểm tra thêm I_R = (B−F) FastDRO − (B−F) CE. I_R âm nghĩa là mức giảm WGA khi đảo nhỏ hơn dưới Fast-DRO. Cần xem cả 5 seed và khoảng tin cậy, không suy ra quan hệ nhân quả.
- per_fit.csv, by_group_quintile.csv và các bảng *_images.csv.gz chứa thống kê tích lũy. D đếm số lần ảnh xuất hiện trong các bước hợp lệ, C là tổng hệ số, M là trung bình hệ số nhân kích thước batch. M để trống khi ảnh chưa được lấy ở bước hợp lệ.
- Trong ZIP từng phần, trace.npz lưu mảng idx, loss, v theo epoch và thứ tự rút, cùng skip theo bước. idx là vị trí trong protocol/assignments.npz, tra ids, g, quantile và xác suất F hoặc B theo seed. Mỗi epoch có 42 batch 128 và một batch 24. v là đạo hàm của loss batch theo loss từng ảnh, đã loại hệ số AMP. Mỗi lần rút lặp lại được tính riêng. Bỏ bước AMP skip khỏi phân tích hệ số, giữ log thô.
- verify.py là bài kiểm thử CPU bằng dữ liệu mô phỏng. Không dùng đầu ra kiểm thử làm số liệu paper. Gói không kèm ảnh hoặc trọng số pretrained.
