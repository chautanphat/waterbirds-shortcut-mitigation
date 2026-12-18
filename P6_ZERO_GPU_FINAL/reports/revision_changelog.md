# Khuyến nghị cho tác giả

**Nên dùng P6 làm bản làm việc tiếp theo và dừng huấn luyện cho Paper 1.** P5A được giữ nguyên. P6 sử dụng dự đoán, xác suất lấy mẫu, đặc trưng và siêu dữ liệu đã lưu. Không chạy GPU hay huấn luyện thêm.

## Ba thay đổi đáng giữ

1. Mục 3 xác định những gì suy ra được từ hai thứ tự gốc và đảo. Cận chặt áp dụng khi chỉ biết miền giá trị và hai đầu mút. Kết quả không giả định mọi hàm đáp ứng đều do mạng học được.
2. Mục 5 đưa kiểm tra nhiều hoán vị vào bằng chứng chính. Chênh lệch trên Waterbirds giúp diễn giải vì sao thứ tự có ích trong một thiết lập nhưng chưa chắc có ích trong thiết lập khác. Các hoán vị mới dùng lại hai đầu mút và năm seed.
3. Phần Airways trình bày đầy đủ các lớp, bối cảnh, đích dự đoán nhầm và kiểm tra chỉ dùng bốn hoán vị mới. Các phép đo về đặc trưng và ảnh trùng ở phụ lục vì chưa nhận diện được nguyên nhân.

## Giới hạn khi nộp

Đóng góp phù hợp với hướng đánh giá thực nghiệm. Không gọi đây là thuật toán huấn luyện hay cách tự chọn ranking tốt nhất. Chưa có baseline huấn luyện bằng phân phối đều trong nhóm. Năm seed, hai bộ dữ liệu chính và một biến thể POTER vẫn giới hạn độ khái quát. Phần phân tích lớp có tính hồi cứu. Chưa thể dùng kết quả này để cam kết điểm Accept. Bản LNCS 16 trang và phụ lục độc lập cần đối chiếu quy định cụ thể của hội nghị đã chọn.

Hướng dẫn thực hành nằm ở Mục 7. Chọn trước mức cải thiện đáng quan tâm trên validation và giữ kết luận mở nếu khoảng ước lượng còn rộng. Không dùng phân tích test để chọn ranking hay điều chỉnh siêu tham số.
