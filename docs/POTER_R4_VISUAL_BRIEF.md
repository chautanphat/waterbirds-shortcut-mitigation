# POTER R4 · Brief dựng hình

**Việc cần làm.** Dựng một hình giải thích gồm ba khung: **RoadVehicles tạo nhóm thế nào → A/B/C đổi gì → kết quả trên hai bộ**. Dùng `POTER_R4.pdf` trang 8–9 để đọc thiết kế và kết quả. Lấy số theo seed từ `abc_run_metrics.csv`.

## 1. Câu chuyện bắt đầu từ tập Ref

POTER dùng một tập ảnh tham chiếu **Ref** để chấm điểm từng ảnh train qua optimal transport (OT) trong cùng lớp. Điểm được chuyển thành xác suất lấy mẫu. Dự án hỏi điều gì xảy ra khi mỗi lớp có nhiều bối cảnh. **Composite** là ảnh ghép một chiếc xe đã tách nền với một cảnh khác. RoadVehicles dùng cách này để kiểm soát **4 loại xe × 8 bối cảnh**. Mỗi cặp lớp–bối cảnh là một nhóm. NICO++ B2 kiểm tra cùng câu hỏi trên **ảnh thật**.

## 2. Cách đọc các công thức

- **ESS** là thước đo mức tập trung của xác suất lấy mẫu. Với xác suất $p_i$ của từng ảnh, $\mathrm{ESS}=1/\sum_i p_i^2$. ESS bằng số ảnh nếu lấy đều toàn tập. Khi mỗi lớp nhận cùng tổng xác suất nhưng có số ảnh khác nhau, trần ESS có thể thấp hơn số ảnh toàn tập. A/B/C cùng dùng **43% của trần ESS** trên mỗi bộ.
- **Số ảnh phân biệt kỳ vọng** trong $N$ lượt lấy có hoàn lại là $\sum_i[1-(1-p_i)^N]$. ESS và độ phủ là hai đại lượng riêng. Cả hai giữ nguyên khi chỉ đổi chỗ các giá trị $p_i$.
- **Cái có sẵn** là OT/Sinkhorn, ESS và công thức xác suất ở trên. POTER gốc dùng Ref để gán trọng số từng ảnh và đã quan sát trọng số khác nhau trong cùng nhóm. R4 áp dụng trần ESS và phân rã độ tập trung vào bài toán đa lớp. **Đóng góp thực nghiệm của R4** là giữ nguyên tập trọng số, đổi ảnh nhận chúng, rồi đo kết quả sau huấn luyện. Phạm vi bằng chứng là hai thiết lập đã thử, ba cặp seed mỗi bộ và A là đối chứng lịch sử.

## 3. Hình A/B/C và kết quả cần giữ

| Nhánh | Vẽ như thế nào |
|---|---|
| **A · Global Matched lịch sử** | Giữ nguyên trọng số trên từng ảnh. |
| **B · Xáo trong nhóm** | Di chuyển các trọng số giữa ảnh trong cùng ô lớp–bối cảnh. Mỗi nhóm giữ nguyên tập trọng số và tổng xác suất. |
| **C · Xáo trong lớp** | Cho trọng số chuyển qua các ô bối cảnh thuộc cùng lớp. |

WGA là độ chính xác của nhóm thấp nhất của từng mô hình, sau đó lấy trung bình qua các seed. **A–C** cao hơn **25,93 pp trên truck-rare** và **12,00 pp trên B2**. **A–B** cao hơn **14,44 pp** và **7,33 pp**, dù B giữ nguyên tổng xác suất của từng nhóm. Vẽ điểm từng seed kèm trung bình. Nếu hiện khoảng bất định, giữ đúng khoảng trong Hình 2 của paper. Đơn vị **%** dành cho WGA, **pp** dành cho chênh lệch.
