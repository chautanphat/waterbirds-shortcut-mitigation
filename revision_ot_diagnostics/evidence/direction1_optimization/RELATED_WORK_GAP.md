# Phạm vi đóng góp của Hướng 1

| Tiền lệ | Nội dung đã có | Phần kiểm tra được trong repo |
|---|---|---|
| Jo và cộng sự, POTER | Ref từ validation, OT theo lớp, chuẩn hóa median–MAD, cân bằng khối lượng lớp và lựa chọn độ sắc cùng cap bằng validation WGA. Phần 5.4.3 đã phân tích trọng số theo nhóm. Phụ lục có ablation kích thước và nhiễu nhãn ref. | Dùng cùng vector trọng số trên hai phân bổ đa lớp để định lượng phần tập trung giữa/trong nhóm, rồi kiểm tra vị trí gán trọng số bằng hoán vị nội lớp. |
| Martino, Elvira và Louzada | ESS nghịch đảo tổng bình phương trọng số và cách hiểu qua khoảng cách so với phân phối đều. | Dùng trần có điều kiện theo khối lượng lớp để giải thích ý nghĩa vận hành của một target danh nghĩa trên các inventory khác nhau. |
| Csiszár và Shields | Tính chất của f-divergence dưới phân hoạch. | Áp dụng khai triển Pearson vào phân phối lấy mẫu đã lưu, với hai cách cho trọng số lớp. |
| Idrissi và cộng sự, Yang và cộng sự | Vai trò của cân bằng dữ liệu, thông tin nhóm và tiêu chí chọn mô hình trong subpopulation shift. | Tính lại lựa chọn nhiệt độ và checkpoint từ số ảnh đúng, rồi ghi nhận độ phân giải, hòa và sự đảo hạng giữa hai lưới lịch sử. |

Nguồn sơ cấp. [POTER, phần 5.4.3 và phụ lục E/F/G](https://arxiv.org/html/2610.01028v1) · [Martino et al.](https://arxiv.org/abs/1602.03572) · [Csiszár–Shields, §4](https://www.renyi.hu/~csiszar/Publications/Information_Theory_and_Statistics%3A_A_Tutorial.pdf) · [Idrissi et al.](https://proceedings.mlr.press/v177/idrissi22a.html) · [Yang et al.](https://proceedings.mlr.press/v202/yang23s.html)

**Luận điểm dùng được.** Một mục tiêu ESS mô tả mức tập trung, còn ma trận nhóm và đối chứng hoán vị cho biết trọng số thực sự đặt lên ảnh nào. Trên hai phân bổ đã kiểm tra, phần lớn mức tập trung tăng thêm dưới Matched nằm bên trong nhóm, đồng thời cách gán OT dành thêm lượt cho nhóm xung đột. Bảng chọn nhiệt độ cho thấy cùng một quy tắc hiệu chỉnh và một phép dò validation có thể đổi thứ hạng giữa hai phân bổ.

Kết quả này là đóng góp thực nghiệm trong phạm vi các phân bổ, score và giao thức đã kiểm tra. Phép hoán vị đo cơ chế phân bổ xác suất có điều kiện theo vector, còn ảnh hưởng của can thiệp hoán vị lên accuracy là câu hỏi riêng. Các nguồn trên xác lập tiền lệ gần. Phạm vi rà soát hiện tại chưa đủ để tuyên bố ưu tiên tuyệt đối.
