# P0 · Kiểm toán baseline của Who Gets the Weight?

**14/12/2026 · POTER R6 · rank-audit-v1 · Hoàn thành kiểm toán, chưa đủ điều kiện train P1**

Bằng chứng mạnh nhất là chênh lệch khi đảo thứ hạng dưới CE. B−F dương trên cả hai bộ dữ liệu và cả 10 cặp seed. Lợi ích của thứ hạng gốc so với xáo trộn thay đổi theo cấu hình. Ở NICO++ CE, A−B âm. Vì vậy bài có thể bảo vệ việc tách hai câu hỏi này. Chưa có căn cứ để nói OT luôn tốt hơn xáo trộn, hoặc Fast-DRO luôn sửa được hậu quả của việc đảo thứ hạng.

**Hai phát hiện phải mang sang bước tiếp theo**

1. NICO++ B2 có ảnh giống hệt nhau nằm ở các tập khác nhau dù ID và đường dẫn riêng biệt. Khi bỏ 8 ảnh test trùng train, kết luận về chiều của các chênh lệch chính vẫn giữ nguyên. Hai ảnh chọn checkpoint trùng train còn ảnh hưởng chưa biết. Cần xử lý trước khi chốt P1.
2. Bộ giải Sinkhorn trong lần tái tạo Spawrious dừng do chạm trần ở cả 4 lớp. Phân phối do cách giải ổn định hơn tạo ra có TV 0,01906 so với A cũ. Nên mô tả chính xác đây là thứ hạng của cách triển khai POTER đang xét. Chưa kiểm tra ảnh hưởng của thay bộ giải lên WGA.

Không thay baseline, không sửa bản thảo 16 trang hoặc protocol P1, không chạy thêm training. Các phân tích độ nhạy trong mục 3 và 5 được thực hiện sau khi thấy kết quả lịch sử. Chúng không phải kiểm định xác nhận độc lập.

## 1. Phạm vi tái lập và nguồn

| Hạng mục | Kết quả | Tệp trong p0_evidence |
|---|---|---|
| Toàn vẹn nguồn | 7 ZIP, CRC và 136 mục trong danh sách hash nội bộ khớp, đối chiếu mã protocol với metadata từng gói | sources.csv, code_hashes.csv |
| 100 lượt của bài | 2 dữ liệu × 2 loss × 5 nhánh × 5 seed. 40 lượt A/B đã có, 60 lượt F/Neg/Pos bổ sung | runs.csv |
| Đầu vào | Khớp khóa, thứ tự, lớp, nhóm và tập theo từng pipeline. Riêng nội dung ảnh xem mục 3 | splits.csv, nico_image_checks.json, score_replay.json |
| Phân phối | Tái tạo T và A từ score, kiểm tra từng hoán vị và bất biến theo nhóm, 260 tổ hợp nhóm × seed | temperature.csv, group_invariants.csv, tv.csv, sampler.csv |
| Validation | 10.000 dòng epoch. Chọn đúng 100/100 epoch theo tiêu chí đã công bố | runs.csv, bảng đối chiếu trong companion |
| Dự đoán | Đối chiếu 170.000 dòng test và 40.000 dòng audit Spawrious với dữ liệu phân tích. Nhiều model dùng chung ảnh | by_seed.csv, groups.csv |
| Tái tạo bài | Chạy lại trong thư mục sạch. Cả 6 CSV và 4 hình PDF trùng từng byte. Đối chiếu nguồn Overleaf và 175 giá trị của 5 bảng theo độ chính xác khi in | replay.csv, tex_cells.csv, 4 PDF |
| Đối chiếu tài liệu | Phân biệt hoán vị trong nhóm với kNN, pruning, curriculum và đổi loss. Giới hạn tuyên bố mới | [related_work_matrix.md](related_work_matrix.md) |

### Nguồn theo từng cấu hình

Các mã dưới đây là 12 ký tự đầu SHA-256 của ZIP. [sources.csv](p0_evidence/sources.csv) ghi đủ 64 ký tự, kích thước và mã protocol. Cột kết quả mới gồm cả bản sao đầu ra A/B. Chỉ đếm mỗi lượt một lần.

| Cấu hình | A/B gốc | Gói đường cong |
|---|---|---|
| Spawrious CE | 72caa4b9d320 | bbc35a9b40b5 |
| Spawrious Fast-DRO | 72caa4b9d320 | 8e07bb44b6b7 |
| NICO++ B2 CE | 06ee5790490b | e073cfa1b125 |
| NICO++ B2 Fast-DRO | 16b548e37761 | 17f4285ced46 |

Spawrious dùng chung gói AB cho hai loss. NICO dùng hai gói lịch sử mang tên P1_CE và P0_ABC_FastDRO. Các tên này có trước kế hoạch hiện tại. Không tính nhánh C của gói cũ vào 100 lượt. Log của những lượt hoàn tất ghi tổng cộng khoảng 46,06 giờ, cộng theo lượt chạy. Con số này không đo thời gian đồng hồ khi chạy song song hoặc tổng chi phí GPU. Spawrious ghi 0 bước bị bỏ qua. **Số lần train lỗi và chạy lại chưa xác định** vì không có sổ ghi đầy đủ mọi lần thử.

Bảy ZIP không có file .pt hay .pth. Đối chiếu dừng ở dự đoán đã lưu của checkpoint được chọn. Không thể suy luận lại từ model, chấm test cho epoch khác, kiểm tra gradient, hay chứng thực toàn bộ lịch sử truy cập test. Không đồng nhất kiểm tra script và hash với tái huấn luyện độc lập.

## 2. Phân hoạch và truy nguồn

| Dữ liệu | Train | Ảnh train xung đột | Reference dùng | Chọn epoch | Audit riêng | Test |
|---|---:|---:|---:|---:|---:|---:|
| Spawrious, 16 nhóm | 2.000 | 240 | 240 | 160 | 800 | 1.600 |
| NICO++ B2, 36 nhóm | 5.400 | 470 | 300 trong 360 | 360 | — | 1.800 |

Mỗi nhóm có 10 ảnh chọn epoch trong bản gốc. Một nhóm là một cặp lớp × bối cảnh. Mỗi lớp dùng 60 ảnh reference trên Spawrious và 50 trên NICO. Chỉ role C được đưa vào tính OT.

- Spawrious AB/CE dùng manifest chuẩn bắt đầu bằng fcef3c0c48ca. Bản Fast-DRO có hash 4d162c1da4f4 khác vì thiếu rgb_sha256. So từng trường chung và thứ tự đều khớp. Tất cả 4.800 ảnh đối chiếu đúng hash tệp và RGB. Mỗi loại hash có 4.800 giá trị khác nhau.
- NICO++ dùng b2_manifest.csv bắt đầu bằng 45cf4b65d45e. Mã này khớp cache điểm. Manifest runtime được dựng lại với đường dẫn tới ảnh tại máy chạy nên hash toàn tệp có thể khác. Khi chuyển máy phải đối chiếu cả ID, đường dẫn tương đối, y, nhóm, role, split, thứ tự và hash nội dung. Không thay manifest chuẩn bằng manifest runtime. Xem [splits.csv](p0_evidence/splits.csv) để lấy hash đầy đủ của manifest và dãy ID từng tập.
- Đã tìm đủ 7.920 đường dẫn NICO++ trên bản Track 1 cục bộ. Các ZIP kết quả không có hash ảnh gốc tại Kaggle để chứng thực từng byte lịch sử. Phát hiện dưới đây áp dụng cho bản ảnh hiện có ghép theo đúng manifest.

## 3. Ảnh trùng NICO++ và kiểm tra độ nhạy

Hai cách tính SHA-256 trên byte tệp và trên kích thước kèm pixel RGB cho cùng phân hoạch trùng. Có 7.861 nội dung phân biệt trong 7.920 đường dẫn. **12 nội dung xuất hiện ở nhiều tập, liên quan 25 dòng** gồm 13 train, 8 test, 2 val_select và 2 val_ref. Cả 12 đều có mặt trong train. Các bản sao xuyên tập cùng nhóm và lớp. Đây là trùng chính xác, chưa tìm ảnh gần trùng.

| Tập | img_id ngoài train có nội dung trùng train | Hệ quả |
|---|---|---|
| test | 47, 369, 396, 905, 969, 1075, 1733, 1798 | Có thể chấm lại trên dự đoán đã lưu |
| val_select | 12089 và 12126 | airways/outdoor và waterways/rock. Không có dự đoán validation từng ảnh ở mọi epoch để chọn lại chính xác |
| val_ref | 11592 và 11868 | Cả hai thuộc role A. Không ảnh nào nằm trong 300 reference role C dùng tính điểm |

[Danh sách đối chiếu](p0_evidence/nico_cross_split.csv) cho phép truy từ mỗi ID sang bản sao. Câu mô tả tập tách biệt trong bản thảo cần giới hạn ở ID/đường dẫn và bổ sung kiểm tra nội dung ảnh.

### Chấm lại 50 model NICO++ với checkpoint giữ nguyên

Loại toàn bộ ảnh test khớp bất kỳ tập khác, sau đó kiểm tra thêm phương án chỉ giữ ID nhỏ nhất trong mỗi cụm trùng còn lại của test. Tính lại accuracy theo mẫu số thật từng nhóm, lấy min riêng từng model rồi ghép theo seed. Vẫn đủ 36 nhóm, nhỏ nhất 48 ảnh. Đơn vị là điểm phần trăm WGA.

| Chênh lệch | Gốc 1.800 | Bỏ trùng xuyên tập 1.792 | Thêm lọc nội bộ 1.788 | Khoảng 95% theo seed ở 1.792 |
|---|---:|---:|---:|---|
| R = B−F, CE | +17,20 | +16,25 | +16,25 | [11,24, 21,27] |
| R, Fast-DRO | +7,20 | +7,11 | +7,11 | [2,91, 11,31] |
| I = R Fast-DRO − R CE | −10,00 | −9,14 | −9,14 | [−18,07, −0,21] |
| G = A−B, CE | −4,80 | −4,42 | −4,42 | [−10,84, 2,00] |
| G, Fast-DRO | +6,40 | +5,95 | +5,95 | [0,60, 11,30] |

Cận trên của I tiến sát 0. Không suy rằng độ nhạy nhỏ trên test bảo đảm việc chọn epoch cũng không đổi. Xem [kết quả từng lượt](p0_evidence/nico_test_overlap_fits.csv) và [toàn bộ chênh lệch](p0_evidence/nico_test_overlap.csv), gồm Worst-4 và overall. Không dùng kết quả chấm lại để chọn model, seed hoặc đổi cách tính score.

## 4. Code, nhiệt độ và biến thể so với POTER

Đối chiếu bản upstream có trong Git, commit a4a46ffe3d08c7453b67bb19c394baa7b7a58e0a. Đây là mốc so sánh mã nguồn. Không có lịch sử build chứng minh mọi kernel gốc đi ra từ commit này. Sau khi bỏ docstring và vị trí import torch, cây cú pháp của compute_ot_potentials giống nhau ở upstream, bản đóng gói B2 và baselines/poter/ot_reweight.py. Ba tệp toàn phần có hash khác nhau, xem [score_replay.json](p0_evidence/score_replay.json).

| Thành phần | Cách triển khai cần báo cáo |
|---|---|
| Tạo feature | ResNet-50 ImageNet-1K V1 cố định, lớp áp chót, RGB và chuẩn hóa ImageNet. B2 giải mã về 256 × 256, crop giữa 224 khi đánh giá. Pipeline CPU Spawrious dùng ảnh đã chuẩn bị, ToTensor và chuẩn hóa trực tiếp |
| Chi phí | Theo lớp, khoảng cách Euclid bình phương với reference xung đột cùng lớp. Hai biên đều. ε bằng 0,03 lần trung bình ma trận chi phí của lớp |
| Chiều và chuẩn hóa | Lấy thế nguồn, trừ trung vị và chia MAD từng lớp, dịch min toàn cục về 0. Điểm f càng nhỏ thì trọng số càng cao. A giữ thứ tự của xác suất, F đảo thứ tự trong nhóm |
| So với upstream | Ví dụ Waterbirds upstream dùng f_power 0,1 nhân trung vị điểm đã dịch để lấy nhiệt độ, phân đều mass lớp trước clip chung và chuẩn hóa, lịch 300 epoch. R6 chọn T theo ESS, clip trong lớp rồi đặt lại mass lớp và train 100 epoch. Không trình bày R6 như bản sao nguyên cấu hình Waterbirds |
| Chuyển thành xác suất R6 | Trong lớp c, tính exp(−(f−min_c f)/T), chia trung bình lớp, cap 20, chuẩn hóa lại trong lớp. Mỗi lớp có mass 1/K. Chuẩn hóa tổng bằng 1. Dịch min trong lớp triệt tiêu khi chuẩn hóa trong số học chính xác |
| Tìm T | Emax = 1 / Σ_c [(1/K)²/n_c]. ESS = 1 / Σ_i p_i². Brent trong [0,001, 100], xtol 10⁻⁶, mục tiêu ESS/Emax = 0,43. Cả hai có đổi dấu ở biên |
| Huấn luyện | ResNet-50 V1 với head mới, SGD, lr 10⁻⁵, momentum 0,9, weight decay 1, batch 128, AMP FP16. RandomResizedCrop 224, diện tích 0,7–1, lật ngang 0,5. CE và Fast-DRO χ² dùng quy ước nửa χ², ρ = 0,5 cho DRO. Nhãn nhóm dùng dựng phép hoán vị và chọn model, không đi vào loss |
| Lấy mẫu | WeightedRandomSampler có hoàn lại, N lượt rút mỗi epoch. N bằng 2.000 hoặc 5.400. Coverage là số ảnh phân biệt kỳ vọng Σ_i [1−(1−p_i)^N], không phải log số ảnh đã thấy |
| RNG | Các seed 41001–41005. B dùng NumPy default_rng với SeedSequence([20261210, seed]), lần lượt theo ID nhóm, dùng chung giữa hai loss. B2 đặt seed cho Python, NumPy, PyTorch CPU và CUDA. Spawrious tách luồng theo SeedSequence([seed, epoch, stream]), 1 cho lấy mẫu và 2 cho loader. Ghép theo seed không bảo đảm mọi augmentation trùng nhau |

| Bộ dữ liệu | T | Emax | ESS | Sai số tuyệt đối ESS/Emax | Coverage | Số vượt cap trước clip | Sai số p lớn nhất từ điểm đã lưu |
|---|---:|---:|---:|---:|---:|---:|---:|
| Spawrious | 2,534463 | 1.170,732 | 503,415 | 1,33 × 10⁻⁹ | 1.000,833 | 0 | 0 |
| NICO++ B2 | 1,600043 | 2.880 | 1.238,400 | 6,48 × 10⁻¹¹ | 2.289,426 | 1 | 1,30 × 10⁻¹⁸ |

Tái tạo A ở bảng trên bắt đầu từ điểm đã lưu. Sai số nghiệm ESS nhỏ chỉ kiểm tra phép hiệu chỉnh nhiệt độ. Nó không đo chất lượng nghiệm OT.

## 5. Chẩn đoán số học Sinkhorn

Bản gốc tính float32 trong miền scaling. Đặt K = exp(−C/ε), cập nhật u = a/(Kv + 10⁻¹²), v = b/(Kᵀu + 10⁻¹²). Mỗi 20 vòng tính từ chỉ số 0, điều kiện dừng kiểm tra max |u mới − u cũ| < 10⁻⁶. Code kiểm tra trực tiếp u dù mô tả nhắc log. Trần là 300 vòng. Đo riêng chuẩn L1 của sai số biên hàng và cột trên diag(u) K diag(v).

**Spawrious.** Chỉ 2.000 ảnh train và 240 ảnh reference được dùng trích feature. Một lần tái tạo CPU đầu khớp hoàn toàn điểm lưu. Lần chạy cuối có lưu chẩn đoán cho sai số lớn nhất 9,98 × 10⁻⁵ và Spearman toàn cục 0,9999999985. Vì có dao động nhỏ qua hai lần chạy, không tuyên bố tái tạo từ ảnh đúng từng bit. Hash feature và pretrained trong score_replay.json mô tả lần cuối.

| Lớp | Số vòng cũ | Tổng mass | L1 hàng | L1 cột | Vòng log-domain | L1 lớn nhất sau giải lại |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 300 | 0,978816 | 0,023755 | 0,021184 | 160 | 3,42 × 10⁻¹¹ |
| 1 | 300 | 0,984040 | 0,018689 | 0,015961 | 240 | 5,35 × 10⁻¹¹ |
| 2 | 300 | 0,995941 | 0,020555 | 0,004059 | 190 | 4,27 × 10⁻¹¹ |
| 3 | 300 | 0,999785 | 0,021740 | 0,000215 | 250 | 5,06 × 10⁻¹¹ |

Không lớp nào đạt điều kiện dừng trước trần trong lần tái tạo. Để đo độ nhạy, giữ cùng C tính từ float32 và ε, đổi sang cập nhật logsumexp float64, kiểm tra hai sai số biên mỗi 10 vòng đến khi cả hai < 10⁻¹⁰. Chuẩn hóa lại score và tìm lại T với cùng đích ESS. So với A lịch sử, ESS mới 503,415, TV 0,01906 và Spearman trung bình không trọng số của 16 nhóm là 0,98932. Thấp nhất là nhóm 3, bulldog/beach, 7 ảnh, ρ = 0,89286. Xem [từng lớp](p0_evidence/spaw_sinkhorn_replay.csv) và [từng nhóm](p0_evidence/spaw_group_sensitivity.csv). Đây là thay đổi đồng thời miền tính, độ chính xác và điều kiện dừng. Không gán chênh lệch cho riêng một yếu tố. Phân phối mới chưa được dùng để train.

**NICO++.** Cache b2_ot_scores.npz lưu điểm f_star, ID, y và mã manifest. Thiếu feature gốc trên GPU cùng trace hội tụ. Đã kiểm tra đường đi từ điểm lưu tới phân phối. Chưa xác minh nghiệm Sinkhorn gốc. Không ngoại suy kết quả số học từ Spawrious. Khi dựng lại feature cần lưu residual và so với điểm cũ, giữ riêng mã băm của lần tái tạo.

## 6. Đối chứng, khoảng cách và kết quả

Các nhánh đều là hoán vị chính xác cùng dãy xác suất trong từng nhóm. Khi sắp lại xác suất, 260/260 trường hợp nhóm × seed khớp, và cùng vector giữa hai loss. Vì vậy mass, ESS, entropy và coverage kỳ vọng được giữ. B là một xáo trộn theo seed. Pos và Neg dùng thứ hạng pha trộn, tìm bằng 25 bước chia đôi để hướng tới tương quan khoảng +0,5 và −0,5. F đảo trật tự với sắp xếp ổn định. Spearman tính hạng trung bình khi hòa. NICO có 44 phần tử dư khi đếm xác suất phân biệt theo lớp, Spawrious có 0. Điều đó không có nghĩa 44 nhóm bị hòa.

TV(P,Q) = ½ Σ_i |p_i−q_i|. Bảng ghi theo seed, dùng chung cho CE và Fast-DRO.

| Seed | Spaw B,A | Spaw B,F | B2 B,A | B2 B,F |
|---|---:|---:|---:|---:|
| 41001 | 0,26766 | 0,27511 | 0,46049 | 0,48237 |
| 41002 | 0,27561 | 0,28066 | 0,46933 | 0,47587 |
| 41003 | 0,26456 | 0,27845 | 0,47026 | 0,47850 |
| 41004 | 0,28021 | 0,26333 | 0,47012 | 0,47828 |
| 41005 | 0,27357 | 0,27555 | 0,47204 | 0,47763 |
| Trung bình | 0,27232 | 0,27462 | 0,46845 | 0,47853 |

B cách hai đầu khá gần nhau theo TV, nhưng khoảng cách không bằng nhau. Thay thứ hạng cũng đổi xác suất từng ảnh. Không xem Spearman là nguyên nhân duy nhất, không coi các mức của đường cong là những lần lặp độc lập.

### Chọn checkpoint

Chọn WGA validation cao nhất, sau đó average cao nhất, sau cùng chọn epoch sớm nhất từ chỉ số 0. Tính lại từ log nhóm và so với R6_checkpoint_audit_100_fits.csv. Có 93/100 lượt cùng đạt WGA tối đa ở nhiều epoch, trung vị 26 epoch, 78 lượt đạt tối đa ít nhất 10 lần và 48 lượt hòa cả WGA lẫn average. Cả 100 chọn đúng. Khi chọn đúng quy tắc vẫn có thể nhạy với 10 ảnh mỗi nhóm. Không suy ra hiệu quả ở epoch khác từ validation.

### Đối chiếu 5 bảng, 4 hình và các con số trong văn bản

Từng bảng khớp lần lượt 20, 21, 60, 24 và 50 giá trị, gồm kiểm tra in đậm ở bảng 3. Kiểm tra phép phân rã ở phương trình 9 theo từng seed. Trên NICO CE, mức tăng ở nhóm tệ cũ là 6,4 điểm, khoảng cách tới cực tiểu mới là 11,2, suy ra WGA thay đổi −4,8. Năm khoảng cách là 18, 8, 2, 12 và 16. Hình và CSV được so từng byte với thư mục bài. Dữ liệu đầy đủ tại [contrasts.csv](p0_evidence/contrasts.csv).

| WGA, điểm phần trăm | Spawrious, trung bình [95%] | NICO++ B2, trung bình [95%] |
|---|---|---|
| R CE | +9,0 [3,11, 14,89] | +17,2 [12,69, 21,71] |
| R Fast-DRO | +3,2 [−2,97, 9,37] | +7,2 [3,04, 11,36] |
| I | −5,8 [−7,42, −4,18] | −10,0 [−18,42, −1,58] |
| G CE | +6,0 [3,68, 8,32] | −4,8 [−11,03, 1,43] |
| G Fast-DRO | +5,6 [−0,26, 11,46] | +6,4 [1,62, 11,18] |

Khoảng t ghép cặp trên 5 seed từng cấu hình, 4 bậc tự do. Từng WGA là cực tiểu trước khi lấy trung bình. Cả 10 chênh lệch I âm, nhưng dữ liệu và seed có dùng chung. Pos hơn Neg ở 20/20 trường hợp, chỉ 6/20 đường cong tăng nghiêm ngặt. Không tuyên bố quan hệ đơn điệu.

Lấy lại mẫu 10.000 lần theo ảnh trong từng nhóm, ghép cùng chỉ số qua các model cố định, cho khoảng I ở Spawrious [−9,2, −1,8] và NICO [−15,2, +0,4]. Khoảng thứ hai chứa 0. Hai loại khoảng đo hai nguồn bất định khác nhau, không gộp thành một kiểm định. Trên audit Spawrious, I = −4,8 [−9,95, +0,35]. Không khẳng định tương tác ổn định trên mọi tập hay giải thích cơ chế Fast-DRO từ WGA.

## 7. Quyết định sau P0

**Đủ hồ sơ để đóng P0. Tạm dừng trước train P1.** Ràng buộc v1 giữ nguyên. Chưa chọn nhánh 20 hay 30. Không đổi cohort âm thầm trong protocol đã chốt.

| Rủi ro | Mức và việc cần làm |
|---|---|
| Trùng train với selection và test B2 | Chặn train. Xác nhận lại hash trên ảnh thực dùng. Ghi phiên bản bổ sung trước train, công bố tiêu chí độc lập với WGA. Khuyến nghị giữ train và 300 reference C, loại hai ID trùng khỏi selection và tám ID khỏi test. Kiểm tra 358 và 1.792 ảnh còn đủ nhóm, tính mẫu số theo nhóm thật, quy định rõ average, bootstrap và cách xử lý trùng nội bộ. Lưu manifest, danh sách loại và hash mới |
| Khả năng dùng lại B | Nếu đổi selection, 10 B cũ không còn đối chứng tương đương khi không thể chọn lại checkpoint. Với phương án trên, cần **30 lượt mới** gồm đủ B. Chỉ dùng 20 nếu chứng minh điều kiện tương đương theo kế hoạch và xử lý xong rủi ro phân hoạch. Không chọn nhánh bằng kết quả test |
| So sánh trực tiếp kNN với OT | Khi selection đổi, 30 lượt chỉ cung cấp so sánh sạch giữa A_alt, B và F_alt. R_alt−R_OT và G_alt−G_OT so với số cũ bị lẫn khác biệt chọn epoch. Hạ thành so sánh mô tả, hoặc lập kế hoạch riêng train thêm A/F OT cùng split nếu cần suy luận trực tiếp. Không tự tăng ngân sách |
| Sinkhorn và feature | Ghi rõ xấp xỉ số, tái tạo feature train/ref B2 trước khi khóa, lưu kiểm tra biên và hash. Không tự thay xác suất đã dùng. Không kết luận về OT hội tụ hay WGA của bộ giải khác |
| Novelty | Dùng [ma trận tài liệu](related_work_matrix.md). Điểm cần chứng minh là thay thứ hạng trong khi cố định dãy xác suất trong từng nhóm, với R và G riêng. Việc chỉ thêm kNN không đủ để xác lập tính mới |
| Sức mạnh bằng chứng | Năm seed, một shuffle mỗi seed, cùng backbone, hai phân hoạch tự dựng. Tương tác phụ thuộc mẫu test, chưa có log cơ chế. Giữ giới hạn trên trong bản sửa. P2–P4 vẫn chờ |

**Chưa làm** gồm cache và vector kNN, notebook, smoke test, run_lock, training, sửa paper hoặc gửi bài. Việc hoàn thành P0 không tự nâng mức đánh giá phản biện.

## 8. Cách kiểm tra lại

Từ thư mục gốc POTER dùng môi trường dự án, không bật tối ưu hóa bỏ assert. Nếu cần chạy riêng mà giữ nguyên bằng chứng, đặt P0_OUTPUT tới một thư mục mới dùng chung cho cả chuỗi lệnh. Bản tổng hợp chỉ đóng gói đầu ra, mã và gói phân tích nhỏ. Cần checkout POTER, các ZIP lịch sử và dữ liệu ảnh để tái tạo đầy đủ.

```powershell
$dir = "research/ranking_audit_extension"
$env:P0_OUTPUT = Join-Path $env:TEMP ("POTER-P0-" + [guid]::NewGuid())
foreach ($name in "check_baseline.py","audit_p0.py","check_exhibits.py","check_nico_images.py","check_overlap.py","check_scores.py") {
    & .\.venv\Scripts\python.exe -X utf8 "$dir/$name"
    if ($LASTEXITCODE -ne 0) { throw $name }
}
```

- Bốn ZIP tại revision_ot_diagnostics/incoming_zips gồm Spawrious AB, B2 P1 CE, B2 P0 ABC Fast-DRO và B2 Reverse CE. Ba gói Reverse còn lại được đọc từ Downloads hoặc P0_RESULTS_DIR. Tên đủ và hash tại sources.csv. Đòi hỏi bản paper_ot_rank và revision_ot_diagnostics của dự án. SHA256SUMS.txt lưu khóa cũ, P0_SHA256SUMS.txt lưu bản chụp bổ sung.
- check_nico_images.py đọc track_1.zip ở thư mục cha của POTER. check_overlap.py chạy sau bước này và audit_p0.py. check_scores.py cần mốc Git đã ghi, cache ResNet-50, ảnh cục bộ tmp/spawrious_cpu_images và dữ liệu revision_ot_diagnostics/evidence/spawrious_cpu. Các bước ảnh chạy CPU. File runtime.json và score_replay.json ghi môi trường. Hash của lần chạy là bằng chứng phiên bản, có thể khác khi đổi thư viện, CPU hoặc trình tạo PDF.
- Có thể kiểm tra độc lập phần thống kê bằng cách giải nén companion/Who_Gets_the_Weight_Analysis.zip vào một thư mục mới rồi chạy analysis/recompute.py và analysis/figures.py theo hướng dẫn của gói. So với replay.csv. Thao tác này không kiểm tra được nội dung ảnh hay nguồn gốc điểm OT.

