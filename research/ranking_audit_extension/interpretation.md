# P1 kNN · NICO++ B2 · 15/12/2026

Kết quả tính từ dự đoán ở checkpoint tốt nhất theo validation của 30 lượt. Hai ZIP gốc nằm trong knn/inputs của gói phân tích bản P1. Chạy knn/replay.py tái tạo sáu bảng. Cả 30 lượt đều có 100 epoch, không có lượt resume, tổng 30 bước AMP bị bỏ qua trong 129.000 bước. Có 29/30 lượt hòa WGA tối đa theo epoch. Chọn theo WGA rồi micro rồi epoch sớm nhất.

B−F dưới CE là +11,63 điểm WGA, khoảng t theo seed [4,72, 18,55], bootstrap ảnh [2,87, 16,72]. Năm chênh lệch lần lượt là 10,20, 5,10, 18,37, 16,33 và 8,16. Epoch 99 cho +12,63. Kết quả ủng hộ reversal penalty trên kNN khi giữ dãy xác suất OT theo nhóm ở B2.

G dưới CE là +1,20 [−3,51, 5,91]. Từ B sang A, landways/water tăng 8,57 điểm nhưng airways/autumn giảm 12 điểm và đạt cực tiểu ở 5/5 lượt A kể cả hòa. Fast-DRO cho R bằng +7,93 và G bằng +7,65. Tương tác trên R là −3,71 [−12,37, 4,96]. Tương tác trên G là +6,45 [3,09, 9,81], khoảng theo ảnh [−2,28, 15,00]. Các so sánh phụ mang tính thăm dò.

Hai scorer dùng chung backbone, reference và dãy trọng số trong nhóm. Tương quan Spearman trung bình là 0,711. Phân hoạch và RNG thay đổi so với OT lịch sử. Quyết định tiếp theo là kiểm tra OT trên Waterbirds theo protocol P2 riêng. P3 chờ sau P2.
