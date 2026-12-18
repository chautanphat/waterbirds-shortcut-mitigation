# Handoff chạy thí nghiệm cho paper R5

**Arm A hiện tại không có lỗi cần sửa.** Đối chiếu mã và cấu hình của đợt B2 cho thấy A và B/C dùng cùng manifest và cùng thiết lập train. Worker B/C lấy từ worker A và chỉ thêm bước áp dụng trọng số hoán vị và ghi nhãn nhánh trước khi lấy mẫu. A được train ở phiên trước, và hồ sơ hiện có chưa đủ để xác nhận hai phiên dùng môi trường phần mềm giống hệt nhau. Kết quả A/B/C hiện tại vẫn dùng được và giữ nguyên trong R5. [Mã dựng worker B2](../revision_ot_diagnostics/b2_assignment/prepare.py#L32)

**Kế hoạch đã chốt trên NICO++ B2 là P0 chạy A/B/C với Fast-DRO và P1 chạy A/B với cross-entropy thường.** P0 có **15 lượt** và P1 có **10 lượt**. Cả hai dùng 5 seed mới `41001–41005` và cùng vector A/B theo từng seed. P0 kiểm chứng cả đối chiếu trong lớp A–C và đối chiếu trong nhóm A–B. P1 kiểm tra riêng A–B khi bỏ Fast-DRO. Handoff này là kế hoạch, chưa chạy GPU.

R5 đặt A–C làm đối chiếu chính. A là Global Matched, B xáo trọng số trong từng nhóm lớp–bối cảnh, C xáo trong từng lớp. A–C đạt +25,93 điểm WGA trên truck-rare và +12,00 trên B2. Với ba cặp cũ trên B2, A–B đạt +7,33 điểm WGA, khoảng t ghép cặp 95% từ −0,26 đến +14,92 điểm. P0 giữ **A–C làm đối chiếu chính**, đặt **A–B làm đối chiếu phụ** và **B–C làm đối chiếu thăm dò**. P1 đặt **A–B làm đối chiếu chính** với cross-entropy. [Paper R5, §6](../paper_ot_diagnostics/main.pdf) · [Kết quả đối chiếu ghép cặp của đợt cũ](../revision_ot_diagnostics/evidence/abc_retraining/abc_paired_summary.csv)

## 1. Thứ tự chạy và ngân sách hai T4

| Ưu tiên | Thí nghiệm | Lượt train mới | Ước lượng huấn luyện trên T4 ×2 | Câu hỏi được kiểm tra |
|---|---|---:|---:|---|
| **0** | Kiểm tra vector trên CPU, thử train → validation → lưu và khôi phục checkpoint | 0 lượt chính thức | Chừa **20–40 phút** cho phiên thử GPU và kiểm tra input. Thời gian chuẩn bị mã tính riêng. | Runner dùng đúng split, vector, loss và quy tắc chọn checkpoint |
| **P0 · đã chốt** | B2, A/B/C với Fast-DRO, 5 seed mới ghép theo seed | **15** | **5–6 giờ** | A–C có lặp lại ở cùng ESS không? A–B có lặp lại khi giữ thêm tập trọng số trong từng nhóm không? |
| **P1 · đã chốt** | B2, A/B với cross-entropy (CE), đúng 5 seed và vector của P0 | **10** | **3 giờ 10–3 giờ 50 phút**, lấy mốc P0, đo lại khi chạy CE | Hiệu ứng A–B có xuất hiện khi bỏ Fast-DRO không? |
| **P2** | B2, xếp trọng số theo cosine trong từng nhóm, ghép với 5 A Fast-DRO từ P0 | **5** | **1 giờ 50–2 giờ 20 phút**, cộng trích đặc trưng | Thứ hạng theo OT có lợi hơn một cách xếp đơn giản dùng cùng ảnh tham chiếu không? |
| **P3 · mở rộng** | Truck-rare, A/B với Fast-DRO, 5 cặp mới | **10** | **4 giờ 15–4 giờ 45 phút** | Hiệu ứng A–B có lặp lại trên thiết kế lớp–bối cảnh 4×8 không? |

B2 cũ mất **36–46 phút/lượt**, truck-rare **50–57 phút/lượt**. Một lượt chiếm một GPU. Hai T4 chạy hai tiến trình độc lập với cùng batch size và FP16 AMP. P0 chia **8 và 7 lượt** cho hai GPU. Cộng thêm thời gian khởi tạo, nạp ảnh, chấm test và xuất dữ liệu khi đặt lịch. Tốc độ CE và chi phí trích đặc trưng cosine chưa được đo trong giao thức mới. [Log thời gian từng lượt](../revision_ot_diagnostics/evidence/abc_retraining/abc_run_metrics.csv)

- **Chạy P0 trước, P1 ở phiên riêng.** Tổng P0 + P1 là **8 giờ 10–9 giờ 50 phút huấn luyện** trên hai T4, cộng thời gian thử runner, nạp ảnh, chấm test và đóng gói. P0 có thể vượt cửa sổ 6 giờ nếu tính cả các bước này. Nếu Kaggle dừng giữa chừng, lưu thư mục resume và chạy tiếp đúng lịch đã khóa.
- **Khóa 25 lượt và các đối chiếu trước khi xem test.** Mỗi seed có ba lượt Fast-DRO và hai lượt CE. Dùng cùng vector A/B ở cả hai notebook. Ghi phiên bản GPU runtime theo lượt. Nếu runtime khác giữa hai phiên, báo đối chiếu riêng theo loss và ghi giới hạn khi quy chênh lệch giữa hai phiên cho loss.
- **P2 và P3 là mở rộng sau P0/P1.** Nếu làm thêm P2 với A của P0, tổng P0–P2 là **30 lượt mới trên B2**, khoảng **10 giờ–12 giờ 10 phút huấn luyện**. P3 là 10 lượt riêng.

## 2. P0 · B2, A/B/C trong cùng giao thức

**A** dùng xác suất Global Matched gốc đã chuẩn hóa và clip, gắn theo `img_id`. **B** hoán vị đều chính tập xác suất đó trong từng nhóm lớp–bối cảnh. **C** hoán vị đều trong từng lớp nên có thể đổi xác suất của các nhóm trong lớp. Mỗi hoán vị được giữ nguyên qua 100 epoch. Cả ba nhánh dùng cùng đường đọc vector, khởi tạo từ đầu bằng cùng chính sách pretrained và cùng seed trong mỗi bộ A/B/C.

**Giao thức B2.** Giữ 5.400 ảnh train, pool ref 360 ảnh trong đó 300 ảnh xung đột dùng tạo điểm OT, 360 ảnh chọn checkpoint và 1.800 ảnh test thuộc 36 nhóm. Dùng ResNet-50 ImageNet-1K V1, 100 epoch, 5.400 lượt lấy mẫu có hoàn lại mỗi epoch, batch 128, SGD, learning rate `1e-5`, momentum `0.9`, weight decay `1`, FP16 AMP, Fast-DRO `rho=0.50`. Giữ tiền xử lý và augmentation của worker đã lưu. Chọn checkpoint theo validation WGA, sau đó validation overall, rồi epoch sớm nhất. ESS giữ ở khoảng **43% trần khả thi**.

**Lịch seed.** Khóa `41001, 41002, 41003, 41004, 41005`. Mỗi seed tạo một lượt cho từng nhánh A, B và C. B giữ nguyên luồng `SeedSequence([20261210, seed])` của P1. C dùng luồng riêng `SeedSequence([20261210, seed, 2])`. Cả hai dùng PCG64, duyệt các nhóm hoặc lớp theo ID và duyệt ảnh theo thứ tự manifest đã khóa. Lưu vector và SHA-256. Hai GPU dùng hai hàng đợi, thứ tự nhánh luân phiên theo seed. Ghi môi trường từng lượt.

**Điều kiện qua kiểm tra CPU và chạy thử:**

1. Khớp ảnh theo `img_id` duy nhất, nhãn, nhóm, split và thứ tự nạp vào worker. Xác suất hữu hạn, không âm, tổng bằng 1 trong dung sai số học.
2. Xác minh A/B/C giữ tập giá trị và tổng xác suất theo lớp, ESS và số ảnh phân biệt kỳ vọng toàn bộ. Xác minh thêm B giữ tập giá trị, tổng xác suất và số ảnh phân biệt kỳ vọng theo nhóm. Với C, ghi mức thay đổi phân bổ theo nhóm. Số ảnh kỳ vọng sau `N` lượt rút là `sum_i [1 - (1 - p_i)^N]`. Dùng float64 và kiểm tra lại vector thực mà worker xuất.
3. Báo tỷ lệ ảnh thực sự đổi trọng số. Các xác suất trùng nhau có thể khiến một số ảnh giữ nguyên trọng số. Giữ mọi hoán vị hợp lệ đã khóa. Ảnh thực sự được rút mỗi epoch và số nguồn ảnh được thấy vẫn có thể thay đổi.
4. Chạy thử train/validation, kiểm tra lưu và khôi phục checkpoint. Khóa hash manifest, vector, mã, trọng số khởi tạo, phiên bản PyTorch/torchvision/CUDA, config và lịch seed. Nếu hỏng do hạ tầng, giữ log và chạy lại đúng hạng mục với cùng seed.

**Phân tích.** WGA là accuracy của nhóm thấp nhất. Worst-4 lấy trung bình accuracy của bốn nhóm thấp nhất. Tính hai chỉ số này và overall accuracy trên test cho từng mô hình được chọn bằng validation. Chỉ chấm test sau khi hoàn tất 15 lượt. Với A–C, A–B và B–C, báo chênh lệch theo seed, trung bình, độ lệch chuẩn, trung vị và khoảng t ghép cặp 95%. Đơn vị lặp là seed. Worst-4, overall và accuracy theo nhóm là kết quả phụ. B–C đồng thời đổi nhiều đại lượng theo nhóm. Nếu bootstrap ảnh test, ghi rõ đây là bất định do số ảnh test hữu hạn, với các mô hình đã fit giữ cố định.

**Kết luận rút được.** A–C dương nhất quán hỗ trợ vai trò của cách gán trọng số trong lớp ở cùng ESS. A–B dương nhất quán với độ bất định phù hợp hỗ trợ vai trò của việc chọn ảnh bên trong nhóm. Báo đủ mọi chiều kết quả. Năm bộ mới dùng lại test B2 và đo chung biến động của huấn luyện và hoán vị. Dùng số liệu mới đã audit làm bảng B2 trong bài chính, kể cả khi hiệu ứng yếu hơn. Giữ bảng cũ trong phụ lục hoặc artifact để đối chiếu, với số seed và đợt chạy ghi riêng.

## 3. P1 · A/B với cross-entropy

Dùng đúng vector A/B và 5 seed `41001–41005` đã định trước. Giữ sampler, dữ liệu, augmentation và quy tắc checkpoint. Đặt `--fast-dro-rho 0` trong worker B2 để dùng trung bình cross-entropy của minibatch, rồi xác minh config và đường loss. **Train mới cả A lẫn B với CE**. A Fast-DRO của P0 dùng khi đối chiếu hiệu ứng giữa hai loại loss.

Tính `Δ_FastDRO = WGA(A_FastDRO) − WGA(B_FastDRO)` và `Δ_CE = WGA(A_CE) − WGA(B_CE)` cho từng seed. Báo cả hai dãy và `Δ_CE − Δ_FastDRO` theo seed. Hiệu ứng dương đủ rõ ở CE là bằng chứng bổ sung rằng hiện tượng xuất hiện khi bỏ Fast-DRO trên B2. Nếu CE yếu, đổi chiều hoặc còn bất định, báo theo đúng độ lớn và khoảng bất định của hiệu ứng. Với năm cặp, đây là kiểm tra độ bền mang tính thăm dò.

P1 chỉ cần A và B cho câu hỏi về hiệu ứng bên trong nhóm. C thuộc một câu hỏi bổ sung về A–C khi bỏ Fast-DRO. Nếu cần trả lời câu đó, phải thêm 5 lượt C với CE và so ghép đúng seed.

## 4. P2 · Xếp hạng cosine trong từng nhóm

Dùng đặc trưng ảnh train và đúng 300 ảnh tham chiếu xung đột B2. Với từng lớp, chuẩn hóa L2 từng vector tham chiếu, lấy trung bình rồi chuẩn hóa L2 centroid. Điểm của ảnh train là cosine giữa vector ảnh chuẩn hóa và centroid của lớp. Trong từng nhóm, lấy các xác suất gốc đã sắp giảm dần và gán cho ảnh theo điểm cosine giảm dần. Phá hòa bằng `img_id`. Khóa vector cosine trước khi train. Công bố việc dùng nhãn nhóm để thiết kế đối chứng.

Giữ Fast-DRO. Train 5 lượt cosine ghép với 5 A Fast-DRO của P0 theo cùng seed và cấu hình. Chỉ dùng lại A khi ghép được điều kiện huấn luyện. Nếu cần chạy A mới, tổng P2 tăng lên **10 lượt**, khoảng **3 giờ 10–3 giờ 50 phút** huấn luyện. Kiểm tra bất biến như P0, tỷ lệ ảnh đổi trọng số và độ tương đồng thứ hạng. Gói B2 ABC đã kiểm tra có điểm OT theo ảnh và trọng số. Tìm cache đặc trưng gốc hoặc trích lại theo quy trình E1, ghi hash và thời gian riêng. [Worker trích đặc trưng của B2](../revision_ot_diagnostics/extracted/nico_b2_abc/bundle/scripts/fast_nicopp_facts_worker.py)

Nếu A hơn cosine, bài có bằng chứng bổ sung cho ích lợi của thứ hạng OT so với **đối chứng cosine đã định nghĩa**. Nếu cosine ngang hoặc hơn A, P0 vẫn có thể cho thấy cách gán trọng số quan trọng. Phép thử này so hai thứ hạng khi giữ nguyên tập giá trị mỗi nhóm. So sánh toàn bộ pipeline OT và cosine cần giao thức khác.

## 5. P3 · Lặp trên RoadVehicles truck-rare

Dùng đúng vector A Global Matched truck-rare và tạo B bằng hoán vị trong từng nhóm. Chạy 5 cặp seed mới với Fast-DRO, 300 epoch và 2.000 lượt rút mỗi epoch. Train lại từ vector đã lưu chỉ cần gói **5.840 JPEG** đã khóa cho train, validation và test. Nếu có ngân sách 10 cặp, chốt trước khi chạy. Mười cặp truck-rare cần khoảng **8 giờ 20–9 giờ 30 phút** trên hai T4.

P3 kiểm tra độ nhất quán giữa B2 và RoadVehicles. Báo hiệu ứng riêng từng bộ. R5 đã có A/B/C truck-rare, vì thế hoàn thành P0 trên B2 trước. [Giao thức và gói ảnh truck-rare](POTER_DIRECTION1_ABC_EXPERIMENT_HANDOFF.md#4-roadvehicles-truck-rare-đã-hoàn-tất)

## 6. Chuẩn bị Kaggle và bàn giao kết quả

| Notebook | Accelerator | ZIP kết quả |
|---|---|---|
| [P0 · A/B/C Fast-DRO](../notebooks/OTDiag_B2_P0_FastDRO_2xT4.ipynb) | GPU T4 ×2 | `NICO_B2_P0_ABC_FastDRO_results.zip` |
| [P1 · Cross-entropy](../notebooks/OTDiag_B2_P1_CE_2xT4.ipynb) | GPU T4 ×2 | `NICO_B2_P1_CE_results.zip` |

1. **Dùng lại input ảnh đã chạy đúng.** Với B2, gắn `Track1` vào đúng phiên hoặc dùng gói ảnh B2 đã khóa. Cell đầu phải tìm đủ **7.920 đường dẫn**. ZIP kết quả lịch sử cung cấp vector và dự đoán. Gắn gói ảnh riêng cho huấn luyện. Đến P3, dùng gói 5.840 JPEG của truck-rare.
2. **Import và Run All trong hai notebook riêng.** Chọn GPU T4 ×2 ở cả hai notebook, bật Internet nếu cần tải trọng số ImageNet. Mỗi notebook nhúng cùng manifest và đúng vector A/B khóa sẵn. P0 nhúng thêm C. P1 chạy độc lập với output của P0. Khi phiên gián đoạn, gắn lại output có thư mục `B2_P0_ABC_FastDRO_resume` hoặc `B2_P1_CE_resume` tương ứng, cùng input ảnh. Dùng phiên bản notebook P0 đã cập nhật với 15 lượt.
3. **Lưu đầu ra đủ để audit.** Mỗi lượt lưu dataset, nhánh, loss, seed, mã và hash config, môi trường GPU, vector thực dùng, log epoch, checkpoint được chọn và dự đoán theo ảnh test. Audit CPU tính lại WGA, Worst-4, overall và nhóm từ dự đoán. Đối chiếu đủ cặp seed và vector.
4. **Cập nhật paper sau khi có kết quả.** Dùng A–C và A–B của đợt P0 đã audit để cập nhật bảng chính của B2. Giữ bản B2 cũ trong phụ lục hoặc artifact. Truck-rare vẫn lấy từ đợt hiện có. Báo P1 riêng theo đúng kết quả chạy với CE. Đưa dữ liệu chi tiết từng nhóm, manifest, log và nguồn gốc dữ liệu vào phụ lục hoặc artifact.

[Driver P0/P1](../revision_ot_diagnostics/b2_replication/replication.py) · [Mã dựng hai notebook](../revision_ot_diagnostics/b2_replication/build_notebooks.py) · [Notebook B2 lịch sử](../notebooks/OTDiag_B2_ABC_6runs.ipynb) · [ZIP kết quả B2 lịch sử](../revision_ot_diagnostics/incoming_zips/NICO_B2_ABC_results.zip) · [ZIP ảnh B2 đã khóa](../revision_ot_diagnostics/evidence/b2_assignment/NICO_B2_7920_images.zip)
