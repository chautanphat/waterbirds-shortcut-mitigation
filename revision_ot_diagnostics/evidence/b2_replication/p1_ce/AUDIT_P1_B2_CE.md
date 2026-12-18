# Audit P1 trên NICO++ B2 với cross-entropy

**Đúng scope P1 và đủ kết quả để báo cáo.** Cả mười mô hình hoàn tất 100 epoch. Kiểm tra mã, config và trace xác nhận loss là cross-entropy trung bình với Fast-DRO tắt. A dùng xác suất Global Matched gốc. B dùng đúng tập xác suất đó, hoán vị trong từng nhóm lớp–bối cảnh. Hai nhánh dùng cùng 5 seed mới và một môi trường được ghi nhận trên hai Tesla T4.

**Kết quả chính.** A có WGA trung bình 47,20%, B đạt 52,00%. Chênh lệch A–B là **−4,80 điểm phần trăm**, khoảng t ghép cặp 95% **[−11,03; +1,43]**. B thắng bốn seed và hòa một về WGA. Kết quả nghiêng về B trong đợt CE này. Khoảng bất định vẫn bao gồm 0.

## Từng cặp seed

Đơn vị trong bảng là phần trăm cho từng nhánh và điểm phần trăm cho chênh lệch. Epoch được đếm từ 1 đến 100. Trong ZIP gốc cột `best_epoch` đếm từ 0.

| Seed | Checkpoint A/B | WGA A | WGA B | ΔWGA | Worst-4 A/B | ΔWorst-4 | Overall A/B | ΔOverall |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 41001 | 98 / 99 | 44,0 | 52,0 | −8,0 | 53,0 / 57,5 | −4,5 | 80,72 / 80,83 | −0,11 |
| 41002 | 97 / 100 | 52,0 | 52,0 | 0,0 | 56,0 / 56,5 | −0,5 | 80,61 / 80,72 | −0,11 |
| 41003 | 100 / 92 | 54,0 | 56,0 | −2,0 | 56,5 / 57,0 | −0,5 | 82,11 / 80,39 | +1,72 |
| 41004 | 97 / 95 | 48,0 | 50,0 | −2,0 | 52,5 / 58,0 | −5,5 | 80,67 / 80,61 | +0,06 |
| 41005 | 47 / 88 | 38,0 | 50,0 | −12,0 | 47,5 / 58,0 | −10,5 | 76,61 / 81,28 | −4,67 |
| **Trung bình** | | **47,20** | **52,00** | **−4,80** | **53,10 / 57,40** | **−4,30** | **80,14 / 80,77** | **−0,62** |

| Chỉ số | Trung bình A–B | Độ lệch chuẩn theo cặp | Trung vị | Khoảng t ghép cặp 95% |
|---|---:|---:|---:|---:|
| Test WGA | −4,80 | 5,02 | −2,00 | [−11,03; +1,43] |
| Test Worst-4 | −4,30 | 4,15 | −4,50 | [−9,45; +0,85] |
| Test overall | −0,62 | 2,39 | −0,11 | [−3,59; +2,34] |

Seed 41005 có chênh lệch WGA lớn nhất. A train đủ 100 epoch. Epoch 47 thắng theo luật chọn checkpoint vì đạt **50% validation WGA**, so với **40%** ở epoch 100. Khi lần lượt bỏ từng cặp để kiểm tra độ nhạy, trung bình ΔWGA dao động từ **−6,00 đến −3,00**. Bỏ riêng seed 41005 cho **−3,00 điểm**. Kết quả chính dùng đủ năm cặp.

## Kiểm tra phạm vi

| Hạng mục | Kết quả kiểm tra |
|---|---|
| ZIP và notebook | ZIP qua CRC. Mọi hash trong bundle khớp. Payload khớp từng byte với notebook P1 đã bàn giao. |
| Nhánh và seed | Đủ A/B cho seed 41001–41005. Có 10 bộ log, checkpoint receipt và dự đoán. Vector khóa của A/B khớp từng phần tử với vector trong notebook P0 dự kiến. |
| Dataset và split | Manifest chuẩn có 7.920 ảnh gồm 5.400 train, pool ref 360, validation chọn checkpoint 360 và test 1.800. Test có 36 nhóm, 50 ảnh mỗi nhóm. |
| Loss và môi trường | `fast_dro_rho=0.0` ở driver và environment, `null` ở config mỗi lượt. Worker đi vào nhánh `per_sample.mean()`. Cả 1.000 dòng trace có tỷ lệ loss hoạt động 1,0 và batch ESS của loss 100%. Sampler trọng số POTER vẫn được dùng. Môi trường các lượt khớp và A/B luân phiên giữa hai Tesla T4. |
| Huấn luyện và checkpoint | Khớp ResNet-50 ImageNet-1K V1, FP16 AMP, batch 128, SGD với learning rate 1e-5, momentum 0,9, weight decay 1,0. Đã tính lại thứ hạng checkpoint của cả 10 lượt từ 100 epoch validation mỗi lượt. |
| Vector và đối chứng | Vector thực xuất khớp theo `img_id`. Tái tạo đúng 5 hoán vị của B từ RNG đã khóa. A/B giữ cùng tập xác suất và mass trong từng nhóm, cùng expected coverage theo nhóm. ESS tuyệt đối **1.238,40**, bằng **43,00%** trần khả thi. Kỳ vọng **2.289,43 ảnh phân biệt/epoch**. Mass nhóm xung đột **24,46%** ở cả hai. B đổi trọng số của **99,15–99,43%** ảnh train so với A, theo vector khóa. |
| Metric | Tính lại WGA, Worst-4 và overall từ 18.000 dự đoán. Tất cả khớp báo cáo từng lượt, bảng ghép cặp và khoảng bất định trong ZIP. |

Audit dựa trên bundle, log, config, xác suất và dự đoán đã xuất. ZIP này lưu receipt và kết quả chấm của checkpoint, còn file trọng số checkpoint nằm ở output resume nếu cần chấm độc lập lại từ mô hình.

## Nhóm nào quyết định WGA?

Nhóm thấp nhất của A nằm trong lớp `airways` ở cả 5 seed, gồm `airways/autumn` trong 3 seed và `airways/water` trong 2 seed. Với B, `landways/water` nằm trong tập nhóm thấp nhất ở cả 5 seed, gồm 2 trường hợp đồng hạng. Nhìn qua trung bình của 36 nhóm, A hơn B ở 20 nhóm, thấp hơn ở 15 nhóm và hòa ở 1 nhóm. Các nhóm giảm mạnh nhất tập trung ở lớp `airways`.

| Nhóm | Accuracy trung bình A | Accuracy trung bình B | A–B |
|---|---:|---:|---:|
| airways/dim | 72,4 | 94,8 | −22,4 |
| airways/grass | 60,0 | 76,8 | −16,8 |
| airways/rock | 55,2 | 71,2 | −16,0 |
| airways/autumn | 48,0 | 64,0 | −16,0 |
| landways/water | 58,4 | 52,0 | +6,4 |
| birds/dim | 73,2 | 62,0 | +11,2 |

Các chênh lệch theo nhóm là mô tả trên test cố định. Chúng cho thấy WGA chủ yếu phản ánh nhóm thấp nhất của mỗi mô hình, trong khi overall có thể thay đổi ít.

## Diễn giải cho paper

- P1 **chưa tái hiện lợi thế WGA của A** khi dùng CE. B có điểm ước lượng cao hơn ở WGA và Worst-4, với khoảng bất định còn rộng. Hai nhánh vẫn có cùng ESS và phân bổ trọng số theo nhóm. Vì vậy, đây là kết quả về việc gán trọng số trong nhóm dưới CE, với chiều bất lợi cho A trong các lượt đã thấy.
- Đợt Fast-DRO trước trên B2 có A–B **+7,33 điểm WGA** qua seed 1–3. P1 có **−4,80 điểm** qua seed 41001–41005. Hai đợt khác seed và phép hoán vị. Muốn đánh giá thay đổi do loss, dùng A/B từ P0 với đúng năm seed và vector này, rồi báo `Δ_CE − Δ_FastDRO` theo từng seed. P1 tự thân chưa xác định được tương tác với Fast-DRO.
- Scope của P1 là **A–B dưới CE trên B2**. A–C và truck-rare thuộc các đối chiếu riêng. Báo P1 như kiểm tra độ bền với năm cặp.

[Chỉ số từng lượt](run_metrics.csv) · [Chênh lệch từng seed](paired_deltas.csv) · [Khoảng bất định](paired_summary.csv) · [Trung bình 36 nhóm](group_means.csv) · [Chi tiết từng nhóm theo seed](group_metrics_by_seed.csv)

ZIP đầu vào `NICO_B2_P1_CE_results.zip` có SHA-256 `06ee5790490b65790d09e9884f60353ee3218d7740b03b637519de0bc830574a`.
