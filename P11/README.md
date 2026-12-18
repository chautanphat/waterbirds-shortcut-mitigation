# P11 · Waterbirds và NICO++

## Kết quả hiện có

P11 là bản tạm ngày 18/12/2026. P10 được giữ nguyên. Thí nghiệm Waterbirds theo cấu hình POTER công bố có 12/15 lượt hoàn chỉnh. Từ dự đoán từng ảnh của 81001–81004, WGA(A) − WGA(B) trung bình là +6,30 điểm phần trăm, khoảng tin cậy t 95% [4,36, 8,24] tại checkpoint được chọn trên validation. Ở epoch 300 mức chênh là +5,17 điểm. Đây là phân tích tạm đã xem trước kết quả. Đối chiếu tại audit/ABF/paired.csv và summary.csv. Thí nghiệm Waterbirds cân bằng ở ρ = 0,43 đã đủ 5 seed và dùng bộ trọng số riêng.

## Chạy trên Kaggle

Chọn T4 ×2, Internet On. Mỗi notebook đã nhúng mã nguồn, danh sách trọng số và kết quả cũ tương thích. Các tệp dữ liệu ảnh và checkpoint cần gắn riêng như dưới đây. Chế độ check dùng CPU để kiểm tra đầu vào thí nghiệm và trạng thái đã có. Chỉ dùng checkpoint do nhóm tạo.

1. **P0**. Import P11_P0_Waterbirds_Resume_81005_2xT4.ipynb. Gắn P8_WB_resume.zip trên Desktop (566.308.026 byte) hoặc bản mới hơn. Run All. A tiếp tục từ 140, B từ 68 và F bắt đầu nếu chưa có. Nếu đã có P8_WB_results.zip thì gắn file này và đặt MODE = "merge" trên CPU. Khi đủ 15 lượt, tải P11_WB_ABF_results.zip và Who_Gets_the_Weight_P11_5seeds_Overleaf.zip. Biên dịch và xem lại bản 5 seed trước khi sử dụng.
2. **P1 chính**. Import P11_P1_Waterbirds_K_5seeds_2xT4.ipynb và gắn P11_WB_ABF_results.zip. Giữ PART = 0. Sau phiên 10 giờ lưu Output. Gắn Output đó vào phiên mới và Run All. Khi thiếu kết quả, dùng P11_WB_resume.zip hoặc thư mục P8_state. Nếu chạy nhiều phần độc lập, gắn tất cả các Output và chọn MODE = "merge". Trong P11_WB_ABFK_results.zip, xem ABFK/table_selected.csv, ABFK/table_selected.tex và ABFK/table_epoch300.csv. Chỉ chèn bảng vào bài khi đủ 5 cặp. Bản Overleaf tự sinh chỉ cập nhật phần A/B/F.
3. **P1 NICO++ tùy chọn**. Import P11_P1_NICO_K_5seeds_2xT4.ipynb. Gắn bộ NICO++ Track 1 như lần chạy LAVA. Sau gián đoạn, gắn Output chứa NICO_MATCH_runs. Lấy NICO_MATCH_results.zip. Kiểm tra tables/paired.csv và tables/summary.csv. Dữ liệu cũ ở §8.2 khác danh sách trọng số của P4A và cả 5 hoán vị B. Notebook chỉ chạy K mới theo P4A.

## Ước lượng thời gian

12 lượt Waterbirds cũ mất 4,50–4,81 giờ tính theo tổng thời gian epoch mỗi lượt, trung vị khoảng 4,74 giờ. Với 2 GPU, P0 chạy F song song với B rồi A, nhánh lâu nhất còn 392 epoch. Dự trù 6,5–7 giờ. P1 có 5 lượt K chia 3 và 2, tương ứng khoảng 14–15 giờ thực. NICO++ có 15 lượt P4A cũ mất 36–39 phút mỗi lượt. Chạy thêm 5 K mất khoảng 2–2,5 giờ. Thời gian có thể tăng nếu tải ảnh chậm hoặc phiên bị ngắt.

Kế hoạch phân tích nằm trong PLAN.md. Chưa có kết quả huấn luyện K mới. Kiểm tra cục bộ đã xác nhận checkpoint, danh sách trọng số, chọn epoch, tính thống kê và tạo bảng. Chưa chạy huấn luyện đầu cuối trên GPU Kaggle.
