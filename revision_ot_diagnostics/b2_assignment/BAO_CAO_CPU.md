# POTER trên NICO++ B2 · Báo cáo trước huấn luyện

**Câu hỏi nghiên cứu.** Khi giữ nguyên tập trọng số lấy mẫu trong mỗi lớp, cách POTER gán trọng số cho từng ảnh có giúp mô hình nhận diện tốt hơn ở nhóm có độ chính xác thấp nhất?

**Thiết kế.** A dùng cách gán của Global Matched. B xáo trọng số trong từng nhóm lớp–bối cảnh. C xáo trọng số trong từng lớp. Mỗi seed có một phép xáo được ấn định trước, giữ suốt 100 epoch. B2 có 5.400 ảnh train, 360 ảnh validation để chọn checkpoint và 1.800 ảnh test cân bằng trên 36 nhóm.

| Đại lượng đã kiểm tra trên CPU | A · gốc | B · trong nhóm | C · trong lớp |
|---|---:|---:|---:|
| ESS tuyệt đối | 1.238,40 | 1.238,40 | 1.238,40 |
| ESS so với trần khả thi | 43,00% | 43,00% | 43,00% |
| Số ảnh phân biệt kỳ vọng mỗi epoch | 2.289,43 | 2.289,43 | 2.289,43 |
| Xác suất lấy mẫu nhóm xung đột theo seed (%) | 24,46 cả ba | 24,46 cả ba | 16,75 / 18,48 / 17,63 |
| Tổng biến thiên ở cấp nhóm so với A (điểm phần trăm) | 0 | 0 đến sai số số học | 8,36 / 7,75 / 7,38 |
| WGA test theo seed (%) | 62 / 60 / 62 | Chờ huấn luyện | Chờ huấn luyện |

**Điều đã chứng minh.** Với B, hơn 99% ảnh đổi giá trị trọng số nhưng từng nhóm giữ nguyên xác suất được lấy mẫu và số ảnh phân biệt kỳ vọng. Với C, xác suất lấy mẫu nhóm xung đột giảm từ 24,46% xuống trung bình 17,62%. Mọi nhánh có cùng mức tập trung. So sánh A–C sẽ đo hệ quả tổng thể của việc đổi cách gán. A–B sẽ đo hệ quả của việc đổi ảnh được ưu tiên bên trong cùng một nhóm.

**Đối chứng lịch sử.** Ba lượt A có cùng vector trọng số. Kiểm tra lại 100 epoch validation của từng seed khôi phục các epoch 97, 92, 98 (đánh số từ 0). Ghép dự đoán theo ID ảnh test thu được WGA trung bình 61,33%, Worst-4 66,67%, overall 84,72%. Worker gốc khớp hash E1. Notebook mới dùng mã và các thành phần huấn luyện đóng trong notebook E1, thêm phép hoán vị ngay sau bước tạo trọng số cuối. Đã kiểm tra bộ lấy mẫu thực của PyTorch trên CPU cho A và sáu vector B/C. A đủ điều kiện làm đối chứng lịch sử trong giao thức này. Kiểm tra CPU chưa xác minh môi trường GPU và các luồng ngẫu nhiên tương lai giống hệt phiên E1.

**Ngân sách.** Ba lượt A đã chạy lần lượt 36,21 / 36,37 / 37,10 phút. Theo tốc độ đó, sáu lượt mới cần khoảng 3 giờ 40 phút huấn luyện tuần tự hoặc 1 giờ 50 phút với hai T4 chạy song song. Thời gian chờ GPU, tải dữ liệu, khởi tạo phiên và đánh giá cuối cần tính thêm. Với ba seed, báo riêng từng chênh lệch WGA ghép cặp và mức trung bình.

**Chạy trên Kaggle.** Import [notebook sáu lượt](../../notebooks/OTDiag_B2_ABC_6runs.ipynb), gắn ảnh NICO++ Track-1 hoặc `track_1.zip`, chọn GPU, rồi Run All. Notebook đã chứa manifest, OT scores, trọng số, hoán vị, mã và dự đoán của A. Cho phép Internet nếu cần tải trọng số ImageNet. Đầu ra là `/kaggle/working/NICO_B2_ABC_results.zip`. Để tiếp tục sau khi phiên ngắt, gắn output đã lưu chứa `B2_ABC_resume` cùng input ảnh. [Giao thức](contract.md) · [Số liệu từng vector](../evidence/b2_assignment/cpu_allocation.csv) · [Kết quả A từng seed](../evidence/b2_assignment/historical_A.csv)
