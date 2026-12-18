# Bàn giao thí nghiệm A/B/C của POTER Hướng 1

**NICO++ B2 và RoadVehicles truck-rare đã hoàn tất.** Audit đọc trực tiếp hai ZIP, xác minh cả 18 lượt gồm sáu lượt A lịch sử và 12 lượt B/C mới, rồi dựng bảng và hình cho bản R4. Bản R4 đặt kết quả A/B/C trong bài chính và bảng chi tiết từng nhóm trong bản mở rộng.

## 1. Câu hỏi nghiên cứu

Ở cùng mức tập trung của trọng số lấy mẫu, **việc gán trọng số lớn cho ảnh nào có ảnh hưởng đến độ chính xác của nhóm yếu nhất không?** POTER là trường hợp nghiên cứu. RoadVehicles truck-rare và NICO++ B2 kiểm tra cùng câu hỏi trên hai thiết lập lớp–bối cảnh.

Mạch bài đi từ trần ESS khả thi khi cân bằng lớp, qua kiểm tra phân bổ trọng số, đến hệ quả sau huấn luyện. Phép kiểm tra mới xáo **chính tập trọng số đã tính**, giữ nguyên mức tập trung rồi đo kết quả học. Audit A trước đó đo xác suất lấy mẫu và số ảnh kỳ vọng từ các vector đã lưu. A/B/C bổ sung kết quả của mô hình được huấn luyện với các cách gán khác nhau. Phần chọn nhiệt độ cung cấp bối cảnh bổ trợ từ các lưới đã chạy. [Mạch bài Hướng 1](DIRECTION1_PAPER_FLOW.md) · [Bản chính R4](../paper_ot_diagnostics/main.pdf)

## 2. Thiết kế đã khóa

| Nhánh | Cách tạo vector lấy mẫu | Đại lượng được giữ cố định |
|---|---|---|
| **A** | Global Matched của POTER, dùng ba lượt huấn luyện lịch sử trên mỗi bộ | Cách gán trọng số gốc từ điểm OT |
| **B** | Hoán vị các trọng số cuối giữa ảnh trong từng nhóm lớp–bối cảnh | Tập trọng số, tổng xác suất và số ảnh phân biệt kỳ vọng của từng nhóm |
| **C** | Hoán vị các trọng số cuối giữa ảnh trong từng lớp | Tập trọng số và tổng xác suất của từng lớp. Xác suất của từng nhóm bối cảnh có thể đổi |

Mọi nhánh dùng cùng manifest, cân bằng tổng xác suất giữa các lớp, cùng phân phối giá trị trọng số và **ESS đạt khoảng 43% trần khả thi** trên từng bộ. Trong một epoch có $N$ lượt lấy mẫu có hoàn lại. Khi giữ tập xác suất $p_i$, ESS $1/\sum_i p_i^2$ và số ảnh phân biệt kỳ vọng $\sum_i [1-(1-p_i)^N]$ giữ nguyên đến sai số số học. Các ảnh thực sự được lấy trong một epoch và độ đa dạng theo nguồn ảnh có thể thay đổi.

- Seed huấn luyện là **1, 2, 3**. Mỗi cặp nhánh–seed dùng một hoán vị cố định trong suốt quá trình huấn luyện. Bộ sinh số là NumPy PCG64, duyệt từng nhóm của B hoặc từng lớp của C theo thứ tự ID. B2 dùng `SeedSequence([20261209, arm_number, seed])`, truck-rare dùng `SeedSequence([2026120902, arm_number, seed])`, với số nhánh `1` cho B và `2` cho C. Dùng vector trong notebook hoặc ZIP bàn giao để giữ đúng hoán vị.
- Giữ cấu hình huấn luyện đã khóa. Cấu hình gồm ResNet-50 ImageNet-1K V1, batch 128, SGD, learning rate $10^{-5}$, momentum 0,9, weight decay 1, FP16 AMP, Fast-DRO với bán kính 0,5 và cùng tiền xử lý/augmentation của baseline lịch sử. B2 dùng **100 epoch, 5.400 lượt lấy mẫu/epoch**, truck-rare dùng **300 epoch, 2.000 lượt lấy mẫu/epoch**.
- Chọn checkpoint theo **validation WGA cao nhất**, sau đó overall validation cao nhất, rồi epoch sớm nhất. Báo WGA của từng mô hình trên test cân bằng, sau đó lấy trung bình qua seed. Worst-4 là trung bình bốn nhóm thấp nhất của từng mô hình.
- **A–C là đối chiếu chính.** A–B kiểm tra thay đổi ảnh được ưu tiên bên trong từng nhóm. B–C là đối chiếu bổ sung giữa hai cách xáo. B–C đồng thời thay đổi xác suất nhóm, tập trọng số mỗi nhóm và số ảnh kỳ vọng mỗi nhóm.

[Giao thức B2](../revision_ot_diagnostics/b2_assignment/contract.md) · [Giao thức truck-rare](../revision_ot_diagnostics/evidence/truck_assignment/contract.json)

## 3. NICO++ B2 đã hoàn tất

B2 có **5.400 ảnh train, 360 ảnh ref, 360 ảnh validation để chọn checkpoint và 1.800 ảnh test**, với 36 nhóm test, mỗi nhóm 50 ảnh. Pipeline E1 dùng 300 ảnh xung đột trong pool ref để tạo điểm OT. Sáu lượt B/C đều đủ 100 epoch. Bản kết quả chứa cả ba lượt A lịch sử và dự đoán test từng ảnh của đủ chín lượt.

| Nhánh | Test WGA từng seed (%) | WGA TB (%) | Worst-4 TB (%) | Overall TB (%) | Xác suất lấy mẫu nhóm xung đột (%) |
|---|---|---:|---:|---:|---:|
| A | 62 / 60 / 62 | 61,33 | 66,67 | 84,72 | 24,46 |
| B | 58 / 52 / 52 | 54,00 | 61,50 | 84,00 | 24,46 |
| C | 46 / 50 / 52 | 49,33 | 57,00 | 82,63 | 17,62 TB |

| Đối chiếu | ΔWGA từng seed (điểm %) | ΔWGA TB | ΔWorst-4 TB | ΔOverall TB |
|---|---|---:|---:|---:|
| **A–C** | **+16 / +10 / +10** | **+12,00** | **+9,67** | +2,09 |
| **A–B** | **+4 / +8 / +10** | **+7,33** | **+5,17** | +0,72 |
| B–C | +12 / +2 / 0 | +4,67 | +4,50 | +1,37 |

C có xác suất lấy mẫu nhóm xung đột **16,75 / 18,48 / 17,63%**. A, B và C cùng kỳ vọng khoảng **2.289,43 ảnh phân biệt/epoch**. Nhóm `landways/water` đứng cuối ở cả sáu lượt B/C và hai lượt A đầu. Ở seed 3 của A, nhóm đứng cuối là `airways/water`. Worst-4 cùng chiều với WGA ở cả ba cặp A–C và A–B.

**Kết luận dùng được cho bản thảo.** Trên B2, trong giao thức đã khóa, hoán vị trọng số trong lớp làm giảm WGA 12,00 điểm trung bình. Hoán vị trong nhóm làm giảm 7,33 điểm dù giữ nguyên cả tập trọng số và xác suất lấy mẫu của mỗi nhóm. Kết quả A–B cho thấy phần ESS và các thống kê nhóm bỏ sót có liên quan đến kết quả học ở mức ảnh. Ghi rõ A là đối chứng lịch sử. Ba cặp seed kết hợp biến động của huấn luyện và hoán vị. Khoảng t ghép cặp 95% mang tính mô tả cho ΔWGA là **3,39 đến 20,61** điểm với A–C, **−0,26 đến 14,92** với A–B và **−11,30 đến 20,64** với B–C. Báo các giá trị theo seed cùng giới hạn này. So sánh xác suất nhóm và chính xác nhóm riêng lẻ chỉ là phân tích bổ trợ.

**Kiểm tra đã thực hiện.** ZIP qua CRC và xác minh hash của bundle. Tính lại chín bộ dự đoán theo `img_id`, kiểm tra nhãn và nhóm theo manifest, rồi đối chiếu WGA, Worst-4, overall, checkpoint được chọn và chênh lệch ghép cặp. Sáu vector do worker xuất khớp sáu vector hoán vị đã khóa. Phiên đầu đã train đủ sáu lượt và lỗi ở bước đánh giá vì bundle thiếu `evaluate_checkpoints`. ZIP hiện tại là kết quả đã khôi phục, có đủ dự đoán và bảng đánh giá. Dùng ZIP này làm đầu vào phân tích B2.

[ZIP NICO++ B2 đã kiểm chứng](../revision_ot_diagnostics/incoming_zips/NICO_B2_ABC_results.zip) · [Notebook B2 đã sửa](../notebooks/OTDiag_B2_ABC_6runs.ipynb) · [Notebook chấm lại checkpoint](../notebooks/OTDiag_B2_ABC_recover_results.ipynb)

## 4. RoadVehicles truck-rare đã hoàn tất

Manifest đã khóa gồm **2.000 ảnh train, 960 ảnh validation và 2.880 ảnh test**, với 32 nhóm test, mỗi nhóm 90 ảnh. A dùng ba lượt Matched từ Block C có validation và OT reference tách nguồn. Pool ref gồm **420 ảnh** và đã góp phần tạo vector A gốc. Notebook B/C nhận vector cuối trực tiếp, nên gói đầu vào chỉ cần **5.840 ảnh** train, validation và test. Bảng sau là mốc đối chiếu lúc nhận kết quả.

| Đại lượng | Giá trị đã kiểm chứng |
|---|---|
| A test WGA theo seed 1/2/3 | 63,33 / 68,89 / 71,11%, trung bình 67,78% |
| A Worst-4 theo seed 1/2/3 | 70,56 / 70,83 / 73,33% |
| ESS và số ảnh phân biệt kỳ vọng | Khoảng 43,00% trần ESS và 917,95 ảnh/epoch ở cả ba nhánh |
| Xác suất lấy mẫu nhóm xung đột | A và B 10,18%. C theo seed 3,49 / 3,29 / 3,50% |
| B test WGA theo seed 1/2/3 | 58,89 / 52,22 / 48,89%, trung bình 53,33% |
| C test WGA theo seed 1/2/3 | 45,56 / 37,78 / 42,22%, trung bình 41,85% |
| A–C | +25,93 điểm WGA, +17,22 điểm Worst-4 |
| A–B | +14,44 điểm WGA, +11,02 điểm Worst-4 |
| B–C | +11,48 điểm WGA, +6,20 điểm Worst-4 |

Cả ba cặp seed trên truck-rare cùng chiều cho A–C và A–B, như trên B2. Khoảng t mô tả 95% cho WGA truck-rare lần lượt là 8,18 đến 43,67 điểm cho A–C và −8,15 đến 37,04 cho A–B. A vẫn là đối chứng lịch sử trên cả hai bộ.

[ZIP truck-rare đã kiểm chứng](../revision_ot_diagnostics/incoming_zips/TruckRare_ABC_results.zip) · [Tóm tắt các cặp seed trên hai bộ](../revision_ot_diagnostics/evidence/abc_retraining/abc_paired_summary.csv)

### Chạy lại truck-rare khi cần

1. Lưu thư mục `TruckRare_ABC` có `protocol.sha256` nếu cần tiếp tục từ một phiên còn dở.
2. Nếu còn phải chạy, mở notebook truck-rare, gắn riêng dataset riêng tư chứa ZIP ảnh truck-rare bằng **Add Input**. Cell đầu phải in `Truck-rare input OK: 5840 images` hoặc thông báo xác minh ZIP gốc. Gói `sources/road_vehicles_4x8_poter` từng gắn chỉ chứa mã nguồn và log quét được 0 JPEG. Phiên Kaggle đã lưu phải nhìn thấy gói ảnh dưới `/kaggle/input`.
3. Chọn **T4 ×2** và **Run All**. Bật Internet nếu runtime cần tải trọng số ImageNet. Notebook dùng A lịch sử và chạy B/C với ba seed mỗi nhánh. Dự trù huấn luyện **khoảng 2 giờ 37 phút trên hai T4** dựa trên 49,91–56,54 phút/lượt ở A lịch sử, cộng thời gian kiểm tra ảnh, khởi tạo và xuất kết quả.
4. Lấy `/kaggle/working/TruckRare_ABC_results.zip`. Runner ghi từng lượt hoàn tất trong `TruckRare_ABC` để dùng lại khi gắn output cũ vào phiên mới. Lượt đang dở chạy lại từ đầu. Ghi thời gian và môi trường từ phiên thực tế.

[Notebook truck-rare](../notebooks/OTDiag_TruckRare_ABC_6runs.ipynb) · [ZIP ảnh truck-rare, 119 MB](../revision_ot_diagnostics/evidence/truck_assignment/TruckRare_5840_images.zip) · [Kết quả A từng seed](../revision_ot_diagnostics/evidence/truck_assignment/historical_A.csv) · [Đối chiếu vector CPU](../revision_ot_diagnostics/evidence/truck_assignment/cpu_allocation.csv)

## 5. Kiểm chứng ZIP kết quả và làm bảng

1. Kiểm tra ZIP và giữ nguyên bản nhận được. Chạy `python -m zipfile -t <duong-dan-zip>` và `Get-FileHash -Algorithm SHA256 -LiteralPath <duong-dan-zip>` trên Windows. Trong ZIP B2, kết quả A ở `bundle/historical/A_s{seed}/` và B/C ở `runs/{arm}_s{seed}/`. Trong ZIP truck-rare, A ở `bundle/historical/` và các thư mục B/C ở gốc ZIP. Kiểm tra các tên trong bundle theo `bundle/bundle_hashes.json`.
2. Kiểm tra config, log `val.csv` và dự đoán `test_predictions.csv` của từng lượt. Sáu lượt B/C phải có `test_eval.json` và `sampling_probabilities.csv`. Trên B2, đối chiếu thêm `validation_complete.json` của từng lượt và `validation.csv` cho B/C. Xác nhận đủ epoch và kiểm tra lại checkpoint thắng từ log validation, dùng quy tắc ở mục 2.
3. Ghép dự đoán với test manifest bằng `img_id`, kiểm tra ID duy nhất, nhãn và nhóm, rồi tính đúng/sai từ `y_true` và `y_pred`. Tính chính xác từng nhóm trước khi tính WGA và Worst-4. Với mỗi seed, trừ số liệu cùng seed theo thứ tự A−C, A−B, B−C. Đối chiếu với `test_results.csv`, `paired_results.csv` và `paired_summary.csv`. Kiểm tra danh tính nhóm thấp nhất, bao gồm trường hợp hòa.
4. Ghép xác suất theo `img_id` với train manifest. Xác nhận sáu vector thực khớp `bundle/assignments.npz` và các vector đóng gói, tổng theo lớp giữ nguyên, B giữ nguyên tập trọng số trong mỗi nhóm, ESS và số ảnh phân biệt kỳ vọng khớp số liệu CPU. Ghi chênh lệch xác suất nhóm xung đột và group TV của vector thực dùng.
5. Xuất một bảng kết quả theo bộ và nhánh, một bảng hoặc hình chênh lệch từng seed, và bảng kiểm tra chi tiết theo nhóm ở phụ lục. Giữ B2 và truck-rare theo từng bộ, kể cả khi chiều hiệu ứng khác nhau. Với ba seed, báo độ lớn, từng cặp và độ bất định mô tả.

**Tệp bàn giao và mã chạy**

| Tệp | Vị trí hoặc mục đích |
|---|---|
| Kết quả B2 | `revision_ot_diagnostics/incoming_zips/NICO_B2_ABC_results.zip` |
| Ảnh B2 khi cần chạy lại | [NICO_B2_7920_images.zip](../revision_ot_diagnostics/evidence/b2_assignment/NICO_B2_7920_images.zip) hoặc input Kaggle `Track1` đã chạy thành công |
| Bộ tạo notebook và CPU checks | [B2 prepare.py](../revision_ot_diagnostics/b2_assignment/prepare.py) · [Truck-rare prepare_truck.py](../revision_ot_diagnostics/truck_assignment/prepare_truck.py) |
| Driver huấn luyện và đánh giá | [B2 run.py](../revision_ot_diagnostics/b2_assignment/run.py) · [Truck-rare run_truck.py](../revision_ot_diagnostics/truck_assignment/run_truck.py) |
| Kết quả truck-rare | `revision_ot_diagnostics/incoming_zips/TruckRare_ABC_results.zip` |

SHA-256 để đối chiếu file khi chuyển giao:

```text
5e47906cdfb43b21fdf0a353f329481ee75be035050655dd3727f21bf4826769  NICO_B2_ABC_results.zip
ce35e8cdb94603d311dfa51d90584391719ab20afe183c4a7a4d6b25ab10246b  NICO_B2_7920_images.zip
9fde10df7d6c2aa7a7d703301be6e03825ca9ba4bd17cb8cd9e947263a1e4ee6  TruckRare_5840_images.zip
1be7b831019ff08a9a93d4602decafafa44bd9e4b4dfa277e3d1c210bbc7f99d  TruckRare_ABC_results.zip
```

## 6. Cập nhật paper và tiêu chí hoàn thành

- **Abstract và Introduction.** Nêu ESS đo mức tập trung, sau đó đặt câu hỏi về ảnh nhận trọng số. Định vị đóng góp ở phép đối chứng giữ nguyên tập trọng số và huấn luyện lại với các cách gán. Related Work ghi nhận phân tích trọng số theo nhóm và trong nhóm đã có trong POTER gốc.
- **Setup và Results.** Thêm định nghĩa A/B/C, đối chứng lịch sử, quy tắc checkpoint và phạm vi từng bộ. Đặt kiểm tra phân bổ liền với bảng kết quả học. Giữ B2 A–C là phép so sánh chính, A–B là phân tích bổ sung. Khi có truck-rare, báo riêng hiệu ứng của bộ đó và kết luận về mức nhất quán giữa hai bộ dựa trên dữ liệu.
- **Discussion và phụ lục.** Ghi ba seed, Fast-DRO cố định, khác biệt tiềm tàng giữa môi trường huấn luyện lịch sử và phiên mới, và giới hạn suy luận về nguồn ảnh. B–C gộp nhiều thay đổi trong phân bổ. Giữ các kết quả âm và phân tích nhiệt độ ở đúng phạm vi từng lưới. Ghi rõ gói RoadVehicles xác minh ảnh đông cứng và split đã dùng, còn dựng lại toàn bộ ảnh từ nguồn lịch sử cần thêm dữ liệu nguồn.
- **Đóng gói.** Thêm cả kết quả, log, hash, dự đoán và mã dựng bảng vào artifact. Kiểm tra ZIP sạch, compile và đọc lại cả bản chính lẫn bản mở rộng. Kiểm tra nhãn trục Hình 11, hai mẫu số ESS của Hình 3, và chú thích ba seed của Bảng 8.

Bản R4 đã tích hợp kết quả trên cả hai bộ. Để lặp lại việc kiểm chứng, giải nén artifact CPU và chạy `python revision_ot_diagnostics/reproduce_direction1.py`. Pipeline tái tính hai bảng A/B/C, bảng phụ lục theo nhóm và hình đối chiếu từ hai ZIP kết quả.

[Nguồn LaTeX bản chính](../paper_ot_diagnostics/main.tex) · [Nguồn LaTeX bản mở rộng](../paper_ot_diagnostics/extended.tex) · [ZIP Overleaf R4](../paper_ot_diagnostics_direction1_r4_overleaf.zip) · [Artifact CPU R4](../revision_ot_diagnostics/anonymous_artifact_direction1_r4.zip)
