# P1 v2 · NICO++ B2 · 30 lượt

## Chạy Kaggle

1. Tạo hai phiên bằng NICO_P1v2_Part1_2xT4.ipynb và NICO_P1v2_Part2_2xT4.ipynb. Chọn GPU T4 ×2 **cho từng phiên**. Hai phiên song song cần tổng cộng bốn T4. Nếu chỉ được một phiên, chạy lần lượt. Không chỉnh PART.
2. Mỗi phiên gắn NICO++ Track 1 gốc như B2 bằng Add Input. Có thể dùng cây ảnh đã giải nén hoặc ZIP chứa đầy đủ ảnh gốc. Bật Internet để lấy trọng số ImageNet V1 hoặc gắn riêng resnet50-0676ba61.pth. Không cần tải riêng feature hay kết quả B cũ.
3. Giữ MERGE_ONLY = False và Run All. Hai phiên tự kiểm tra 7.920 tệp theo hash tổng của byte tệp xếp theo ID. Đối chiếu 36 nhóm, 30 khóa, SHA-256, ESS, chiều và trọng số. Nếu ảnh bị nén lại hoặc thiếu, dừng và gắn lại đúng Track 1. Không bỏ qua kiểm tra. Từng phiên thử CE, Fast-DRO, lưu và đọc lại trạng thái rồi tạo run_lock.json.
4. Mỗi phiên chạy 8 lượt trên GPU thứ nhất, 7 lượt trên GPU thứ hai. Với mức cũ khoảng 41 phút/lượt, dự trù 5 giờ 30 phút cộng thời gian chuẩn bị, đánh giá và ghi. Chênh lệch runtime có thể lớn. Mỗi phần yêu cầu ít nhất 5 GB trống lúc bắt đầu. Cứ 10 epoch lưu model, optimizer, scaler, lịch sử, best. Phiên gián đoạn có thể tiếp tục từ output đã lưu kèm thư mục P1v2_part1 hoặc P1v2_part2 và ảnh gốc. ZIP kết quả nhỏ không chứa checkpoint. Nếu Kaggle không giữ output phiên bị ngắt sẽ cần chạy lại.
5. Giữ bản đầy đủ của output gồm các checkpoint. Tải hai file NICO_P1v2_part1_results.zip và NICO_P1v2_part2_results.zip. Dự đoán nằm riêng trong holdout.npz, chưa xuất chỉ số test. Chỉ mở sau khi có đủ hai phần.
6. Tạo bản sao một trong hai notebook trên CPU. Đính kèm chính hai ZIP bằng Add Input, giữ tên, đổi MERGE_ONLY = True rồi Run All. Không cần Track 1 ở bước này. Tải NICO_P1v2_joint_results.zip. Có thể gửi lại cả hai ZIP phần để kiểm toán.

## Thay đổi đã khóa trước khi train

Đã thấy kết quả OT và phân tích trùng ảnh P0. Chưa thấy WGA kNN. Bản v1 và ma trận chia việc gốc được bảo toàn. Chi tiết trong protocol.json, matrix.csv, release.json. Dùng đúng danh sách v1 với cột if_B_rerun. Không chọn theo test.

- Giữ 5.400 train và 300 reference role C, loại khỏi selection hai ID 12089, 12126 và khỏi test tám ID 47, 369, 396, 905, 969, 1075, 1733, 1798. Giữ những bản lặp chỉ trong một tập để thay đổi tối thiểu. Không dùng hai ảnh role A trùng train trong pool reference. Tập sử dụng không có bản sao chính xác xuyên tập trên nguồn cục bộ. Không bảo đảm loại ảnh gần trùng.
- 358 ảnh selection, 1.792 test. Dùng mẫu số thật từng nhóm, overall theo ảnh. WGA trước, overall sau, cuối cùng là epoch sớm nhất. Lưu dự đoán validation từng epoch. Chọn checkpoint riêng từng lượt. Chấm thêm epoch 99 cho phân tích phụ.
- Vì ngưỡng chọn epoch thay đổi, chạy lại cả 10 B. Vẫn dùng đúng hoán vị gốc mỗi seed. Hai nhánh kNN giữ từng dãy xác suất trong nhóm như A gốc. Thứ tự ưu tiên dựa trên âm trung bình 5 khoảng cách Euclid bình phương đến reference cùng lớp. Trích đặc trưng mới bằng CPU float32 với quy tắc tiền xử lý của B2, khoảng cách float64. Hai notebook cùng dùng vector đã tạo, không tự trích feature lần hai.
- Worker mới dùng lại phép biến đổi, model, chuẩn hóa và loss từ B2. Tạo RNG theo seed và epoch, hai worker nạp dữ liệu không duy trì qua epoch. Mỗi GPU xử lý một model độc lập. Các thay đổi này và selection mới giới hạn so sánh trực tiếp với OT cũ ở mức mô tả.
- Primary là B_shared − F_alt dưới CE. Báo trung bình, từng seed, khoảng t ghép cặp và bootstrap 10.000 lần theo ảnh riêng. Các kết quả khác là thăm dò. Không tuyên bố kNN vượt OT từ 30 lượt này.

## Bằng chứng trước phiên GPU

Tệp feature cục bộ gồm 5.700 × 2.048 float32. Chỉ đọc ảnh train và reference khi lấy feature. Kiểm tra hash ảnh toàn bộ là bước kiểm tra dữ liệu riêng. Spearman trung bình giữa ưu tiên kNN và p OT là 0,7106 theo 36 nhóm. Đây là tương quan của thứ hạng, chưa phải WGA. Cả 252 đối chiếu theo nhóm cho A_alt, F_alt và năm B đều khớp chính xác.

verify.py đã giải mã hai notebook, so byte với bundle, so thứ tự ID, kiểm tra tie, một bước cập nhật ResNet-50 CPU cho mỗi loss, thử lưu và đọc trạng thái bằng model nhỏ, từ chối thiếu phần và thử gộp 30 lượt giả với bootstrap. Chưa xác minh AMP, tốc độ, tiếp tục sau gián đoạn hay dữ liệu gắn thật trên Kaggle. Kết quả giả không được dùng trong paper.

