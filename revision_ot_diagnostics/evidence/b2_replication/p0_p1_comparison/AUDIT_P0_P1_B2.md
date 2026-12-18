# Audit P0 Fast-DRO và P1 cross-entropy trên NICO++ B2

**Kết luận:** P0 làm paper mạnh lên. A–C tái hiện với **+11,60 điểm WGA**, so với **+12,00** ở đợt B2 cũ. A–B với Fast-DRO dương ở cả năm seed mới. Khi chuyển sang CE, lợi thế A–B giảm ở cả năm cặp cùng seed và cùng vector A/B.

## Đủ 15 lượt P0 và đúng giao thức

- Đủ A/B/C × seed 41001–41005, mỗi lượt 100 epoch. Đã tính lại checkpoint chọn theo validation cho đủ 15 lượt và WGA, Worst-4, overall từ **27.000 dự đoán test P0**. So sánh thêm **18.000 dự đoán P1**. Hai bảng dùng cùng test 1.800 ảnh và 36 nhóm.
- Gói P0 khớp từng byte với payload notebook. Hai đợt dùng cùng manifest, worker, vector A/B và config train ngoài loss. Logs ghi cùng phiên bản PyTorch, torchvision, CUDA, cuDNN, pretrained hash và loại GPU. P0 dùng Fast-DRO `rho=0.50`. P1 dùng mean CE. Hai đợt được chạy trong các phiên riêng.
- Tái tạo đúng 5 hoán vị B theo nhóm và 5 hoán vị C theo lớp. Mọi vector thực xuất khớp theo ảnh. A/B/C giữ cùng tập trọng số trong lớp và ESS **1.238,40**, tương đương **43,00% trần khả thi**. Số ảnh phân biệt kỳ vọng là **2.289,43/epoch**. B còn giữ cả xác suất và độ phủ kỳ vọng trong từng nhóm.
- Audit xác minh từ bundle, config, log và dự đoán. File checkpoint mô hình thuộc output resume để có thể chấm lại trực tiếp.

## Test WGA từng seed

Các cột A, B, C là phần trăm. Chênh lệch tính bằng điểm phần trăm. Cột cuối là A–B dưới CE trừ A–B dưới Fast-DRO.

| Seed | P0 A | P0 B | P0 C | P0 A–C | P0 A–B | P1 A–B | CE − Fast-DRO |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 41001 | 60 | 58 | 56 | +4 | +2 | −8 | −10 |
| 41002 | 62 | 56 | 52 | +10 | +6 | 0 | −6 |
| 41003 | 56 | 48 | 40 | +16 | +8 | −2 | −10 |
| 41004 | 60 | 56 | 48 | +12 | +4 | −2 | −6 |
| 41005 | 60 | 48 | 44 | +16 | +12 | −12 | −24 |
| **Trung bình** | **59,60** | **53,20** | **48,00** | **+11,60** | **+6,40** | **−4,80** | **−11,20** |

| Đối chiếu | ΔWGA | Khoảng t ghép cặp 95% | ΔWorst-4 | ΔOverall |
|---|---:|---|---:|---:|
| P0 A–C · chính | +11,60 | +5,42 đến +17,78 | +8,20 | +1,51 |
| P0 A–B · phụ | +6,40 | +1,62 đến +11,18 | +4,90 | +0,96 |
| P0 B–C · thăm dò | +5,20 | +1,87 đến +8,53 | +3,30 | +0,56 |
| P1 A–B | −4,80 | −11,03 đến +1,43 | −4,30 | −0,62 |
| (A–B) CE − (A–B) Fast-DRO | −11,20 | −20,43 đến −1,98 | −9,20 | −1,58 |

Đơn vị lặp là seed. Khoảng t mô tả độ bất định giữa năm cặp trên test cố định. Khi lần lượt bỏ một seed, trung bình chênh lệch giữa hai loss về WGA vẫn âm, từ −12,50 đến −8,00 điểm. Kết quả chính dùng đủ năm cặp.

## Lớp airways đổi điểm sàn

| Loss | Trung bình sáu nhóm airways của A | Của B | A–B |
|---|---:|---:|---:|
| Fast-DRO | 77,47% | 79,80% | −2,33 điểm |
| CE | 61,93% | 76,33% | −14,40 điểm |

Dưới CE, nhóm thấp nhất của A thuộc airways ở cả năm seed. Dưới Fast-DRO, nhóm thấp nhất của A là landways/water ở cả năm seed. Ở landways/water, A hơn B **6,00 điểm với Fast-DRO** và **6,40 điểm với CE**. Sự thu hẹp chênh lệch ở airways đi cùng việc đổi nhóm kéo WGA của A xuống. Đây là phân tích theo nhóm sau khi quan sát P1. Để quy cơ chế cho trọng số loss ở cấp ảnh cần đo thêm từ checkpoint và minibatch.

## Tác động lên paper

1. **Kết quả chính mạnh lên.** A–C dương 5/5 và gần mức đợt cũ qua seed mới. Giữ nguyên tập trọng số và ESS vẫn để ngỏ ảnh nào nhận trọng số, và phép đổi đó làm WGA thay đổi trong thiết lập này.
2. **Đối chứng chặt hơn A–B rõ hơn.** Với Fast-DRO, A hơn B ở 5/5 seed dù hai nhánh giữ nguyên cả tập trọng số theo nhóm. P1 cho thấy phạm vi của lợi thế này dưới một loss khác. Chênh lệch ghép theo seed giữa hai loss nhất quán về chiều.
3. **Claim nên gắn với B2 và giao thức đã chạy.** Phép thử giữ $E/E_{\max}$ cố định nên trực tiếp hỗ trợ kết luận về giới hạn thông tin của ESS. So sánh $E/E_{\max}$ với $E/N$ để chọn sampler là một câu hỏi thực nghiệm riêng. Mô hình, test và các mức loss đã chọn giới hạn phạm vi suy rộng.

[Lượt train](run_metrics.csv) · [Chênh lệch ghép cặp](paired_effects.csv) · [Khoảng bất định](paired_summary.csv) · [Metric theo nhóm](group_metrics.csv) · [Validation airways](airways_validation.csv) · [Môi trường](training_environments.json)

SHA-256 của ZIP P0 trên Desktop là `16b548e377610321169e7e0f369164e0d08c3a6a11c0635cb2204e96547b7ac2`.
