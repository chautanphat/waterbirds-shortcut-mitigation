# Dò nguyên nhân chênh lệch A–B ở P1

P1 với cross-entropy có **A–B = −4,80 điểm WGA** trên B2. P0 với Fast-DRO có **A–B = +6,40** trên đúng cùng năm seed và vector A/B. Khi đổi Fast-DRO sang CE, A–B giảm **11,20 điểm WGA**, khoảng t ghép cặp 95% từ −20,43 đến −1,97. Giao thức giữ sampler OT trong cả hai loss. Kết quả đo lợi thế của cách gán gốc khi so với hoán vị trong nhóm. [Audit P0/P1](../p0_p1_comparison/AUDIT_P0_P1_B2.md) · [Audit P1](AUDIT_P1_B2_CE.md)

## Lớp airways là nơi cần xem trước

| Kết quả test | CE A | CE B | CE A–B | Fast-DRO P0 A–B |
|---|---:|---:|---:|---:|
| Trung bình sáu bối cảnh của airways | 61,93 | 76,33 | −14,40 | −2,33 |
| airways/autumn | 48,00 | 64,00 | −16,00 | −3,20 |
| airways/water | 52,00 | 56,40 | −4,40 | +4,40 |
| landways/water | 58,40 | 52,00 | +6,40 | +6,00 |

Ở CE, accuracy của A thấp hơn B trong cả sáu nhóm airways khi lấy trung bình qua seed. Nhóm thấp nhất của A thuộc airways ở cả năm lượt. Nhóm landways/water nằm trong tập thấp nhất của B ở cả năm lượt. A vẫn hơn B ở landways/water, nhưng điểm sàn của A nằm ở nhóm khác.

A và B dùng cùng xác suất lấy mẫu trong từng nhóm. Ví dụ airways/water có 13 ảnh train và nhận khoảng 0,83% tổng xác suất lấy mẫu, còn airways/autumn có 14 ảnh và nhận khoảng 0,76%. B thay ảnh nhận trọng số bên trong mỗi nhóm. Chênh lệch cũng xuất hiện ở airways/outdoor, nhóm có 317 ảnh train, với A–B bằng −10,80 điểm.

Kiểm tra validation tại cùng epoch cho thấy chênh lệch airways đã có trước khi chọn checkpoint. Trong epoch 41–60, trung bình qua năm seed và sáu nhóm là **57,13% cho A và 76,72% cho B**. Trong epoch 81–100, hai giá trị là **67,92% và 79,35%**. Cả năm cặp đều có A thấp hơn B ở hai cửa sổ này. Đây là phân tích theo nhóm sau khi quan sát kết quả P1.

Gộp 1.500 lượt dự đoán ảnh airways cho mỗi nhánh qua năm seed, A phân nhầm sang waterways hoặc landways **469 lần** và B **285 lần**. Chênh lệch 184 lần giải thích phần lớn chênh lệch 216 lượt dự đoán sai giữa A và B trên lớp này. Đây là dự đoán lặp trên cùng ảnh qua các seed.

### Kiểm tra độ nhạy của nhóm quyết định WGA

Tính lại WGA từ cùng các dự đoán đã lưu sau khi loại tạm sáu nhóm airways khỏi phép lấy minimum. Đây là phân tích post hoc để định vị sự đổi chiều. WGA chính vẫn tính đủ 36 nhóm.

| Tập nhóm dùng để chẩn đoán | A–B Fast-DRO | A–B CE | CE − Fast-DRO |
|---|---:|---:|---:|
| Đủ 36 nhóm | +6,40 | −4,80 | −11,20 |
| 30 nhóm ngoài airways | +6,00 | +6,40 | +0,40 |
| Riêng landways/water | +6,00 | +6,40 | +0,40 |

Khi bỏ airways khỏi phép lấy minimum, landways/water chính là nhóm quyết định kết quả trong cả bốn ô loss × arm và cả năm seed. Điều này định vị sự đổi chiều quan sát được ở sự suy giảm của A trên airways dưới CE. Phân tích này sử dụng kết quả test của mô hình đã train, vì vậy phần trọng số loss thực tế trong minibatch vẫn cần đo riêng. [Metric theo nhóm và seed](../p0_p1_comparison/group_metrics.csv)

### Tác động của Fast-DRO lên từng nhánh

Chênh lệch bên dưới là Fast-DRO trừ CE, tính riêng trong từng nhánh trên cùng năm seed.

| Metric | Nhánh A | Nhánh B | A trừ B của hai mức thay đổi |
|---|---:|---:|---:|
| WGA test | +12,40 | +1,20 | +11,20 |
| Accuracy test trung bình sáu nhóm airways | +15,53 | +3,47 | +12,07 |

Tất cả năm cặp đều cho mức tăng accuracy airways ở A lớn hơn B. Trên validation, chênh lệch giữa hai mức tăng là **+12,72 điểm trong epoch 21–40** và **+14,32 điểm trong epoch 41–60**, cùng chiều ở cả năm seed trong mỗi cửa sổ. Mức chênh xuất hiện giữa quá trình train và trước khi chọn checkpoint. [Validation theo cửa sổ epoch](../p0_p1_comparison/airways_validation.csv)

## Fast-DRO có thể tác động ở đâu?

Sampler chọn ảnh vào minibatch. CE lấy trung bình loss của các ảnh đã được rút. Fast-DRO đặt trọng số cập nhật lớn hơn lên ảnh có loss cao trong batch và có thể đặt trọng số 0 cho ảnh loss thấp. Solver dùng loss theo ảnh. Trong log đợt Fast-DRO trước, ESS của trọng số loss ở mức **50% batch**, tương đương ESS 64 cho batch đầy 128 ảnh. Tỷ lệ ảnh nhận trọng số loss dương trung bình khoảng **81,1% ở A và 80,0% ở B**. Hai số này mô tả độ tập trung chung của loss và chưa xác định nhóm nào nhận thêm trọng số. [Mã solver](../../../extracted/nico_b2_abc/bundle/scripts/fast_matrix_c_hard_worker.py#L238)

## Đo trực tiếp trọng số loss

1. Dùng checkpoint A và B và cùng tập minibatch train đã khóa. Trên mỗi batch, lấy trọng số loss theo ảnh từ gradient của loss Fast-DRO theo loss của từng ảnh. So tổng trọng số của một nhóm với tỷ lệ số ảnh của nhóm trong batch. Kiểm tra riêng airways và các lớp mà airways thường bị nhầm sang.
2. Kết quả ở checkpoint cố định mô tả tác động tại thời điểm đó. Để kiểm tra cơ chế trong suốt huấn luyện, cần log trọng số loss và số lượt được rút theo nhóm ở các epoch đã định. ZIP hiện có chỉ lưu độ tập trung loss cấp batch đã tổng hợp theo epoch. Chưa thấy checkpoint P0/P1 trong thư mục Desktop đã kiểm tra.

[Notebook replay](../../../../notebooks/OTDiag_B2_FastDRO_loss_probe.ipynb) mặc định đọc 10 checkpoint CE từ output resume P1. Với T4 ×2, notebook chia 5 checkpoint cho mỗi GPU và in thời gian từng lượt. Nó duyệt một lần toàn bộ ảnh train qua mỗi mô hình, rồi đo trọng số loss bằng solver Fast-DRO gốc trên 128 batch cố định. Panel common ghép cùng ảnh giữa A và B. Panel native dùng hai sampler tương ứng và ghép cùng thành phần nhóm. Kết quả chính cần đọc là phần trọng số loss vượt tỷ lệ ảnh được rút của airways dưới A trừ B, theo seed. Có thể gắn thêm checkpoint P0 để lặp phép đo trên các mô hình đã train với Fast-DRO.

## Đối chứng OT cho W1

So thứ hạng OT với thứ hạng cosine đến centroid tham chiếu cùng lớp. Gán cùng tập trọng số đã khóa trong từng nhóm theo thứ hạng cosine và giữ Fast-DRO. Đối chiếu với A của P0 cùng seed để xem một scorer đơn giản có tái hiện được lợi ích của thứ hạng OT hay không. Đây là kiểm tra thứ hạng tại cùng phân bổ trọng số. Một so sánh sampler cosine hoàn toàn độc lập còn cần phương án tự xác định trọng số và ngân sách hiệu chỉnh tương ứng. [Giao thức P2](../../../../docs/CORE_B_EXPERIMENT_EXECUTION_HANDOFF.md#4-p2--xếp-hạng-cosine-trong-từng-nhóm)
