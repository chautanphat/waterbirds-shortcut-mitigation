# Danh sách kiểm tra theo thứ tự

Mỗi dấu hoàn thành cần trỏ tới tệp hoặc log. Dùng STATUS.md cho trạng thái hiện tại. Không tự đánh dấu hoàn thành khi mới có thiết kế.

## Trước notebook

- [x] Lưu thiết kế P1 kNN k=5, seed, metric chính, dự phòng 20/30.
- [x] Kiểm tra cả 10 B cũ và đối chiếu WGA từ dự đoán từng ảnh.
- [x] Kiểm tra ma trận 30 khóa duy nhất, 2 phần cân bằng.
- [x] Đối chiếu bài gốc và nghiên cứu liên quan, xem related_work_matrix.md.
- [x] Tổng hợp kiểm toán 100 lượt, tái tạo 5 bảng và 4 hình, kiểm tra ảnh, code và giới hạn trong baseline_audit.md và p0_evidence.
- [x] Chốt bản bổ sung về split, chọn epoch, B, mẫu số và cách so với OT. Xem D008–D009 và p1_clean/protocol.json.
- [x] Tạo feature train/ref, lưu nguồn và hash tại p1_clean/features_manifest.json.
- [x] Kiểm tra A_alt, B_shared, F_alt theo nhóm, chiều rank, tie, TV và ESS. Xem p1_clean/rank_replication_manifest.json và assignment_invariants.csv.

## Trước train

- [x] Kiểm tra tie giả, ảnh trùng thật, seed, thứ tự ID, hai loss CPU và gộp giả trong p1_clean/verify.py cùng kiểm tra P0.
- [x] Chọn nhánh 30, không dùng checkpoint B lịch sử. Xem D008.
- [x] Xác minh lại hash ảnh trên máy chạy thật và không còn trùng xuyên tập được sử dụng.
- [x] Ghi run_lock.json với hash protocol, input, danh sách việc, notebooks và quyết định reuse.
- [x] Kiểm tra nguồn mỗi notebook dưới 1 MB và đủ dung lượng lưu. Smoke test, resume, bảo vệ test.
- [x] Xác minh mỗi notebook đọc cùng manifest, cùng hash feature và assignment.

## Trước test

- [x] Thu đủ 30 log và khóa checkpoint, đối chiếu qua knn/replay.py. ZIP không kèm trọng số .pt.
- [x] Tính lại epoch tốt nhất từ validation. Kiểm tra hash, runtime và trạng thái training.
- [x] Ghi lỗi, lần chạy lại, thời lượng và mọi sai lệch. Đóng băng danh sách checkpoint.

## Trước kết luận

- [x] Đối chiếu từng ảnh, WGA, Worst-4, overall, R/G/I, contrast trực tiếp, khoảng theo seed và bootstrap.
- [x] Báo trường hợp trái kỳ vọng, các kiểm tra phụ và giới hạn của B lịch sử.
- [x] Ghi interpretation.md. Chốt phạm vi tuyên bố và quyết định P2/P3 trước khi viết.
- [ ] Trước nộp, kiểm tra F01–F15, tái tạo số liệu, build PDF sạch ≤ 19 trang, kiểm tra ẩn danh.

