# Handoff POTER R6 · Who Gets the Weight?

**Mốc bàn giao 14/12/2026. P0 đã hoàn thành. Bản paper qua P0 dài 18 trang. P1 v2 đã có hai notebook và đang chờ kết quả thực nghiệm.** Tại mốc này chưa có ZIP kết quả P1 v2 trong các thư mục đầu vào đã kiểm tra. Nếu người dùng vừa chạy xong, bắt đầu bằng việc tìm hoặc nhận hai ZIP phần mới nhất.

> Cho người tiếp quản. Đọc handoff và dùng protocol v2 trong gói notebook. Nếu đã có đủ hai ZIP kết quả, xác minh và gộp rồi báo cáo B−F dưới CE trước. Nếu đang chạy, giữ nguyên khóa lượt và tiếp tục đúng phần. Sau khi có số, quyết định phạm vi claim rồi mới sửa tiếp paper. Mục tiêu là một bài thực nghiệm đủ chặt để gửi hội nghị CORE B, với tối đa 19 trang kể cả references.

## 1. Bài nghiên cứu đang trả lời gì?

R6 tách tác động của **ảnh nào nhận trọng số nào** khỏi việc thay đổi lượng xác suất dành cho một nhóm. Nhóm là cặp **lớp × bối cảnh**. Trong từng nhóm, giữ nguyên toàn bộ danh sách xác suất, kể cả các giá trị lặp. Hoán vị danh sách này giữ group mass, ESS, entropy và expected coverage. Model lấy mẫu có hoàn lại. Chỉ mối liên hệ giữa xác suất và ID ảnh thay đổi.

| Nhánh | R6 lịch sử với OT | P1 v2 với thứ hạng kNN |
|---|---|---|
| A | Xác suất POTER đã lưu, giữ phân bổ gốc | A_alt gán xác suất lớn cho ảnh có ưu tiên kNN cao |
| B | Xáo trộn xác suất trong nhóm theo seed | B_shared dùng hoán vị B đã lưu theo seed, train lại model |
| F | Đảo thứ tự xác suất OT trong nhóm | F_alt gán xác suất lớn cho ảnh có ưu tiên kNN thấp |
| Pos và Neg | Hoán vị trung gian với Spearman mục tiêu khoảng +0,5 và −0,5 | P1 chỉ gồm A_alt/B_shared/F_alt |

Mỗi model có WGA bằng accuracy thấp nhất trong các nhóm test. Lấy cực tiểu từng model rồi mới ghép seed và tính trung bình. Các hiệu số đo bằng **điểm phần trăm WGA**.

- **R = B−F**. Đảo thứ hạng thiệt bao nhiêu so với xáo trộn.
- **G = A−B**. Giữ nguyên thứ hạng có lợi bao nhiêu so với xáo trộn.
- **I = R_FastDRO−R_CE**. I âm cho thấy penalty do đảo nhỏ hơn khi dùng Fast-DRO. Một mình I chưa giải thích vì sao.
- **A−F = R+G**. So hai đầu có thể che thay đổi ngược chiều của R và G.

Câu chuyện chính là một ranking có thể gây thiệt hại lớn khi đảo, trong khi giữ nguyên ranking ấy có ít lợi ích hoặc làm giảm WGA. Ví dụ NICO++ dưới CE có B 52,0%, A 47,2%, F 34,8%. A cải thiện nhóm landways/water vốn yếu nhất ở B, rồi một nhóm khác trở thành điểm nghẽn. Bài gốc POTER đã có ablation kNN trên Waterbirds. Đóng góp đang bảo vệ là dùng chính xác cùng dãy xác suất **trong từng nhóm** và dùng một B chung để tách R khỏi G. Xem ma trận tài liệu trước khi viết novelty.

## 2. Bằng chứng đã có từ R6 và P0

Bốn cấu hình gồm Spawrious/NICO++ B2 × CE/Fast-DRO. Mỗi cấu hình có năm nhánh, năm seed. Tổng 100 lượt lịch sử. Bảng dưới là kết quả trên phân hoạch ban đầu, với khoảng t ghép cặp 95% theo năm seed cho R và I.

| Đối sánh | Spawrious | NICO++ B2 |
|---|---:|---:|
| R dưới CE | +9,0 [3,11, 14,89] | +17,2 [12,69, 21,71] |
| R dưới Fast-DRO | +3,2 [−2,97, 9,37] | +7,2 [3,04, 11,36] |
| I | −5,8 [−7,42, −4,18] | −10,0 [−18,42, −1,58] |
| G dưới CE | +6,0 | −4,8 |
| G dưới Fast-DRO | +5,6 | +6,4 |

- **Điểm mạnh và giới hạn.** R dưới CE dương ở cả 10 cặp seed. I âm ở cả 10 cặp trên test cố định. Bootstrap ảnh với model cố định cho I ở Spawrious [−9,2, −1,8], NICO++ [−15,2, +0,4]. I trên tập audit Spawrious cũng có khoảng theo seed chứa 0. Cách lấy mẫu theo seed và theo ảnh phản ánh hai nguồn bất định riêng. Giữ nguyên mọi kết quả trái kỳ vọng.
- **Tái lập.** Kiểm tra 7 ZIP nguồn, 136 mục theo hash, 100/100 lượt chọn checkpoint đúng quy tắc, 175 giá trị từ 5 bảng. Tạo lại 4 hình PDF và 6 CSV khớp từng byte. Có 93/100 lượt hòa WGA tối đa qua nhiều epoch. Kho lưu kết quả cũ thiếu checkpoint và dự đoán validation từng ảnh theo epoch. Phần tái lập dùng dự đoán đã lưu.
- **Ảnh trùng B2.** Trên Track 1 cục bộ, 12 nội dung ảnh giống hệt nhau xuất hiện ở nhiều split. Có 8 ảnh test và 2 ảnh selection trùng train. Hai ảnh trùng train trong pool reference đều thuộc role A và nằm ngoài 300 ảnh reference role C thực dùng. Sau khi bỏ 8 ảnh test trùng, giữ model và epoch cũ, NICO++ có R_CE +16,25, R_FastDRO +7,11 và I −9,14 [−18,07, −0,21]. Cận trên của I sát 0. Chấm lại test chưa xác định ảnh hưởng của việc đổi selection.
- **Sinkhorn.** Bản scaling float32 chạm trần 300 vòng trên cả 4 lớp Spawrious trong lần tái dựng CPU. Khi giữ chi phí và ESS, biến thể log-domain cho TV 0,0191 với A cũ, Spearman trung bình nhóm 0,989 và thấp nhất 0,893. Với NICO++, lần tái trích CPU FP32 cho cả 6 lớp chạm trần. TV giữa nghiệm log-domain và lần chạy scaling trên cùng feature CPU là 0,0068. Thiếu trace hội tụ cùng feature gốc của GPU NICO++. Đây là chẩn đoán xác suất. Tác động đến WGA khi đổi solver còn chưa đo.
- **Bản paper.** Thư mục paper_ot_rank giữ bản 16 trang. Thư mục paper_ot_rank_p0 chứa bản 18 trang với sửa Abstract, Introduction, Related Work, checkpoint, Table 6 về ảnh trùng và mục số học Sinkhorn. Các bảng/hình cũ vẫn có thể đối chiếu với audit. Bản 18 trang báo kết quả lịch sử và phân tích P0, trước khi có kết quả train kNN.

## 3. P1 v2 đã chuẩn bị và khóa

**P1 hỏi liệu kết quả về đảo thứ hạng có lặp lại với một scorer khác khi giữ cùng dãy xác suất OT.** Thí nghiệm vẫn dùng NICO++ B2 và cùng backbone. Kết quả sẽ có phạm vi ở can thiệp lên thứ hạng trong thiết kế này. Hiệu quả của sampler kNN dùng xác suất riêng và khái quát qua benchmark là hai câu hỏi khác.

- **Phân hoạch.** Train 5.400 ảnh, 36 nhóm, pool reference 360 với 300 role C thực dùng. Selection còn 358, test còn 1.792. Bỏ selection ID 12089 và 12126. Bỏ test ID 47, 369, 396, 905, 969, 1075, 1733, 1798. Giữ các ảnh lặp nội bộ mỗi split. Tính accuracy theo mẫu số thật từng nhóm và overall theo số ảnh. Ảnh test nhỏ nhất một nhóm còn 48.
- **Feature và score.** Dùng 5.400 ảnh train + 300 reference cùng lớp để tạo 5.700 embedding áp chót của ResNet-50 ImageNet V1 đóng băng. Tái trích CPU FP32 một lần. kNN dùng âm trung bình khoảng cách Euclid bình phương đến 5 reference gần nhất cùng lớp, tính FP64. Sắp theo score rồi img_id khi hòa. Bất biến trọng số 252/252 đối chiếu theo nhóm, ESS 1.238,4. Hai phần dùng đúng cùng vector.
- **Spearman 0,7106.** Đây là trung bình giữa thứ hạng kNN và thứ hạng xác suất OT theo 36 nhóm, khoảng theo nhóm từ 0,2273 đến 0,9563. Hai scorer có liên hệ và vẫn xếp ảnh khác nhau. WGA cần đến kết quả train.
- **Ma trận.** 3 nhánh × 2 loss × 5 seed 41001–41005 = **30 lượt mới**. Chạy lại 10 B do tập chọn checkpoint mới. B vẫn dùng đúng hoán vị lịch sử theo từng seed ở cả hai loss. Đổi selection và cách đặt RNG theo epoch khiến đối sánh trực tiếp giữa P1 với WGA OT lịch sử chỉ mang tính mô tả.
- **Huấn luyện.** ResNet-50 V1 fine-tune, 100 epoch đánh số 0–99, batch 128, SGD, lr 10⁻⁵, momentum 0,9, weight decay 1, AMP FP16. CE và Fast-DRO χ² với ρ = 0,5. Mỗi epoch lấy 5.400 mẫu có hoàn lại. Chọn checkpoint theo WGA validation cao nhất, rồi overall cao nhất, rồi epoch sớm nhất. Epoch 99 phục vụ phân tích độ nhạy.
- **Đã thử.** Hai notebook đều 249.742 byte, dùng chung bundle đã kiểm hash. Đã thử một bước CE và Fast-DRO trên ResNet-50 CPU, đọc lưu trạng thái với model nhỏ, và gộp 30 lượt giả gồm bootstrap 10.000 lần. Chờ smoke test trên T4, đối chiếu ảnh gắn thật và kết quả GPU. Kết quả mô phỏng chỉ dùng kiểm tra code.
- **Phiên bản.** Kế hoạch gốc rank-audit-v1 là hồ sơ trước P0. Khi chạy P1, nguồn chuẩn là rank-audit-v2-B2-clean trong p1_clean/protocol.json và p1_clean/matrix.csv. Hai notebook cũ có tên NICO_B2_R6_Reverse_CE_Part1/2 là thí nghiệm OT lịch sử.

## 4. Chạy hoặc tiếp tục đúng phần trên Kaggle

1. Mở NICO_P1v2_Kit.zip lấy NICO_P1v2_Part1_2xT4.ipynb và NICO_P1v2_Part2_2xT4.ipynb. Mỗi phiên chọn **GPU T4 ×2**, gắn NICO++ **Track 1 gốc** qua Add Input và bật Internet để tải ResNet-50 V1. Nếu tắt Internet, gắn thêm trọng số gốc resnet50-0676ba61.pth. Vector được nhúng sẵn trong notebook.
2. Giữ MERGE_ONLY = False và bấm Run All. Chạy đồng thời cần hai phiên và tổng cộng bốn T4. Có thể chạy nối tiếp nếu quota hạn chế. Mỗi phần 15 lượt chia hai GPU thành 8 và 7 lượt, ước tính khoảng 5,5 giờ cộng chuẩn bị và ghi theo tốc độ lịch sử. Dựa vào log thực tế khi báo tiến độ. Notebook kiểm hash ảnh và thử CE/Fast-DRO trước khi ghi run_lock.json.
3. Mỗi 10 epoch lưu trạng thái. Giữ output đầy đủ gồm thư mục P1v2_part1 hoặc P1v2_part2. Khi gián đoạn, gắn output đã lưu của đúng phần cùng Track 1 để tiếp tục. Các ZIP kết quả nhỏ chỉ có dự đoán, log và mã băm. Resume cần thư mục checkpoint. Nếu hash ảnh sai, kiểm nguồn Track 1, tên ảnh, bản ảnh bị nén lại và runtime trước khi sửa. Ghi mọi thay đổi vào DECISIONS.csv.
4. Lấy **NICO_P1v2_part1_results.zip** và **NICO_P1v2_part2_results.zip**. Gộp bằng một bản sao notebook trên CPU, Add Input hai ZIP, giữ nguyên tên, đặt MERGE_ONLY = True. Không cần ảnh cho merge. Có thể gộp tại máy local với worker.py nếu đã có hai ZIP. Mở chỉ số test sau khi đã khóa checkpoint đủ 30 lượt. Nếu mới có một phần, báo tiến độ từ log và validation.
5. Đầu ra cần lấy là **NICO_P1v2_joint_results.zip**. Giữ cả hai ZIP phần và checkpoint nếu có. Tệp joint chứa contrasts.csv, metrics_per_seed.csv, group_metrics.csv, bootstrap_summary.csv, checkpoint_audit.csv, test_order.csv, predictions.npz và joint_lock.json.

Ví dụ PowerShell ở thư mục POTER nếu hai ZIP phần nằm ở Downloads. Thay P1_INPUT theo đường dẫn bạn thực sự có.

```powershell
$env:P1_INPUT = Join-Path $env:USERPROFILE 'Downloads'
$env:P1_WORK = Join-Path (Get-Location).Path 'tmp/P1v2_result'
New-Item -ItemType Directory -Force -Path $env:P1_WORK | Out-Null
& .\.venv\Scripts\python.exe -X utf8 research/ranking_audit_extension/p1_clean/worker.py merge 1
```

## 5. Đọc kết quả và quyết định phạm vi claim

1. Xác minh hai result ZIP cùng bundle và hash ảnh, 15 khóa tách biệt mỗi phần, đủ 30 khóa loss × nhánh × seed, đúng 1.792 ID test và 36 nhóm. So log validation với checkpoint đã khóa và kiểm cả kết quả epoch 99 khi diễn giải độ nhạy. Nếu file joint không có hai ZIP nguồn, chỉ báo mức có thể kiểm chứng từ joint.
2. Trong contrasts.csv tìm **stage=best, metric=wga, contrast=R_CE, primary=True**. Báo đủ 5 chênh lệch theo seed, mean, khoảng t ghép cặp 95% và số dương/hòa/âm. Đọc bootstrap_summary.csv để báo khoảng riêng theo 10.000 lần lấy mẫu lại ảnh có phân tầng theo nhóm.
3. Nếu khoảng theo seed nằm trên 0, P1 ủng hộ reversal penalty trên thứ hạng kNN tại B2. Nếu chứa 0, ghi chưa phân định và kèm độ lớn cùng khoảng ảnh. Nếu nằm dưới 0, báo kết quả ngược dự đoán. Báo riêng khả năng bootstrap ảnh chứa 0. Một tín hiệu dương của R chưa nói G dương. Trình bày G_CE, G_FastDRO, R_FastDRO, I_R, Worst-4, overall, nhóm yếu nhất và ảnh hưởng epoch 99 như kết quả phụ.
4. Khi cập nhật paper, ghi phân hoạch và checkpoint đúng phiên bản. Đối chiếu OT lịch sử ở mức mô tả. Muốn so trực tiếp R_kNN−R_OT hoặc G_kNN−G_OT cần OT A/F trên cùng selection, test và worker. Việc đó cần một phép thử riêng đã xác định trước. Giữ giới hạn 19 trang tính cả tài liệu tham khảo. Kiểm bản PDF sạch và ship mã, CSV, hình đi cùng.
5. Sau P1, dự định P2 dùng Waterbirds với train/test chính thức để hỏi khái quát qua benchmark, khoảng 30 lượt, protocol riêng. P3 là phép đo cơ chế Fast-DRO nếu thu được batch/gradient/log cần thiết. P4 chỉ mở phép thử độ nhạy có câu hỏi riêng, chẳng hạn nhiều shuffle/ESS/radius/backbone. Chưa có kết quả P2–P4 của kế hoạch này. Tránh lấy các thử nghiệm LAVA hoặc R7 trong repo làm số của P1.

## 6. Nơi lấy file

Thư mục dự án trên máy người dùng là C:\Users\ADMIN\OneDrive - KonTum01\Desktop\POTER. Đường dẫn trong bảng tính từ thư mục đó. Nếu người tiếp quản thiếu quyền vào máy, dùng bản ZIP bàn giao. Repo có các file đang ở workspace cục bộ. Kiểm tra hiện trạng với git status trước khi sửa hoặc giả định chúng đã có trên remote.

| File hoặc thư mục | Nội dung |
|---|---|
| notebooks/NICO_P1v2_Part1_2xT4.ipynb và Part2 tương ứng | Hai notebook upload Kaggle |
| research/ranking_audit_extension/p1_clean/ | Protocol v2, README, matrix.csv, release.json, bundle.json, extract.py, assign.py, worker.py, merge.py, verify.py, features.npy, các bảng rank và số học |
| research/ranking_audit_extension/ | STATUS.md, CHECKLIST.md, DECISIONS.csv, kế hoạch v1, báo cáo audit, ma trận tài liệu và p0_evidence |
| paper_ot_rank_p0/ | main.pdf, main.tex, references.bib, hình và hai ZIP source/analysis của bản 18 trang |
| paper_ot_rank/ | Bản 16 trang và mảng dự đoán lịch sử. SHA256SUMS.txt trong thư mục kiểm toán khóa mã băm bản gốc |
| revision_ot_diagnostics/incoming_zips/ và thư mục Downloads | Bảy ZIP R6 nguồn, tên đầy đủ và hash trong p0_evidence/sources.csv |
| ../track_1.zip | Track 1 gốc tại thư mục cha của POTER trong lần audit, cần cùng ảnh để qua hash |

Bản ZIP bàn giao có handoff này, kit P1, audit P0, PDF 18 trang, source Overleaf và gói phân tích. Ảnh gốc, feature cache 46,7 MB, pretrained checkpoint và checkpoint training nằm ngoài gói. Notebook dùng trực tiếp vector đã tạo, nên không cần file feature cache để train. Chỉ tái trích khi thực sự cần kiểm tra nguồn hoặc tái lập.
