# Who Gets the Weight? — Kế hoạch nghiên cứu v1

**Chốt ngày 14/12/2026, giờ Việt Nam · POTER · Bản thảo tối đa 19 trang, tính cả tài liệu tham khảo.**

Mục tiêu là kiểm tra xem phép đánh giá thứ hạng có giúp người nghiên cứu quyết định nên giữ cách gán trọng số hiện tại hay không. Ta tách hai câu hỏi. Giữ thứ hạng gốc có tốt hơn xáo trộn không? Đảo ngược thứ hạng có gây hại so với xáo trộn không?

**Trạng thái ban đầu** — Chưa chạy kNN. Đã chốt thiết kế P1 và kiểm tra đối chứng lịch sử. Việc gần nhất là hoàn tất P0 và tạo vector kNN trước khi train. Theo dõi tiến độ trong STATUS.md. Giữ nguyên main.pdf và 100 lượt train đã có.

## 1. Lộ trình và giới hạn nguồn lực

| Bước | Vấn đề cần giải quyết | Kết quả bàn giao | Lượt train mới |
|---|---|---|---:|
| P0 | Độ tin cậy, novelty, tái lập (F02, F05, F06, F08, F12–14) | Kiểm toán baseline, đối chiếu prior work, mã và dữ liệu có phiên bản | 0 |
| P1 | Hiệu ứng có phụ thuộc thứ hạng OT? (F01, F02, F06, F15) | NICO++ B2, thay thứ hạng bằng kNN, giữ nguyên các giá trị xác suất | 20 hoặc 30 |
| P2 | Có lặp lại trên benchmark chuẩn? (F03, F07, F08) | Waterbirds với phân hoạch train/test chính thức và quy trình riêng được chốt trước | 30 |
| P3 | Fast-DRO thay đổi gì sau khi lấy mẫu? (F04, F05) | Theo dõi trọng số loss của B/F gốc và checkpoint cố định | 0 nếu đủ log, nếu thiếu thì 20 |
| P4 | Độ nhạy với shuffle, ESS, radius, backbone (F09–11) | Các kiểm tra riêng nếu câu hỏi khoa học còn cần | Chưa đưa vào ngân sách |
| Viết | Giới hạn kết luận theo bằng chứng | Bản thảo, bảng đối chiếu reviewer, gói tái lập | 0 |

**Ngân sách đề xuất** — Chặng thực nghiệm đầu tiên chỉ gồm P1. P1 + P2 cần 50–60 lượt mới. Nếu thêm P3 đầy đủ thì tối đa 70–80 lượt mới, chưa tính smoke test hoặc chạy lại do lỗi kỹ thuật. Không tự mở thêm P4, đổi backbone, điều chỉnh ESS động hoặc dò nhiều k để tìm kết quả thuận lợi.

**Cách dùng kế hoạch** — Mỗi phiên làm việc đọc STATUS.md, kế hoạch này và P1_protocol.json. Chọn việc chưa xong đầu tiên có đủ đầu vào. Ghi đầu ra, kiểm tra và sai lệch vào nhật ký. Trạng thái hoàn thành dựa trên dữ liệu và file kiểm chứng, không dựa trên dấu của hiệu ứng.

## 2. Bằng chứng đã biết và phạm vi tuyên bố

Đơn vị của WGA là %, của các chênh lệch là điểm phần trăm. Lấy nhóm kém nhất trong từng model trước khi tính trung bình qua seed.

| Dữ liệu | Loss | F | Neg | B | Pos | A | R = B−F | G = A−B |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Spawrious | CE | 55,8 | 59,4 | 64,8 | 69,0 | 70,8 | 9,0 | 6,0 |
| Spawrious | Fast-DRO | 66,2 | 66,4 | 69,4 | 71,6 | 75,0 | 3,2 | 5,6 |
| NICO++ B2 | CE | 34,8 | 44,0 | 52,0 | 54,0 | 47,2 | 17,2 | −4,8 |
| NICO++ B2 | Fast-DRO | 46,0 | 46,8 | 53,2 | 58,8 | 59,6 | 7,2 | 6,4 |

- I = R(Fast-DRO) − R(CE). Trên tập test cố định, I lần lượt là −5,8 và −10,0. Khoảng theo seed lần lượt là [−7,42, −4,18] và [−18,42, −1,58]. Bootstrap theo ảnh NICO++ cho [−15,2, 0,4]. Khoảng theo seed trên tập audit Spawrious là [−9,95, 0,35].
- Giữ kết quả G âm trên NICO++ CE cùng khoảng [−11,03, 1,43]. Trình bày R và G riêng vì A−F = G+R. Không coi G âm là bằng chứng chắc chắn rằng xáo trộn tốt hơn A.
- 100 lượt cũ là bằng chứng đã quan sát. P1 dùng lại split đã biết kết quả và có thể dùng cả B cũ. Đây là thiết kế định trước cho các nhánh mới trong dự án. Không đăng ký hồi tố, không gọi P1 là bộ test độc lập.
- Chỉ có 6/20 đường cong từng seed tăng nghiêm ngặt. Pos thắng Neg 20/20 cặp có phụ thuộc. Mọi phân tích độ nhạy bổ sung trên dữ liệu cũ được gắn nhãn hậu nghiệm.

## 3. P0 — Kiểm tra trước khi tiêu GPU

### 3.1. Kiểm tra số liệu và code

1. Giữ nguyên bản thảo và tệp phân tích tại paper_ot_rank. Từ thư mục gốc POTER chạy lệnh bên dưới. Script kiểm tra SHA-256, ma trận việc, ID, phân hoạch, vector B, log 100 epoch, quy tắc chọn checkpoint, dự đoán từng ảnh và WGA của 10 B. Khi tệp đầu vào thay đổi, tìm nguyên nhân trước khi cập nhật phiên bản.

```powershell
.\.venv\Scripts\python.exe research\ranking_audit_extension\check_baseline.py
```

2. Trên bản sao sạch, chạy lại analysis/recompute.py và figures.py của gói cũ. Đối chiếu Tables 1–5, Figures 1–4, các contrast, bootstrap và Eq. 9. Lưu hash của đầu ra và kiểm tra bằng tay các số liệu ghi trực tiếp trong TeX. Gói analysis không chứa model checkpoint hoặc ảnh gốc.
3. Lập baseline_audit.md với nguồn và hash của cả bốn bộ kết quả, lịch sử 40 lượt A/B và 60 lượt bổ sung, số lượt train lỗi nếu có, điểm chưa xác minh. Đánh dấu riêng các hash manifest chuẩn và đường dẫn runtime. Ghi revision upstream nếu có thể truy nguồn, ghi rõ biến thể class-balanced, tiền xử lý, cap, chiều score, sai số nghiệm ESS, điều kiện dừng Sinkhorn, RNG và sai khác so với POTER. Nếu thiếu trace hội tụ gốc thì báo thiếu. Phép tính lại chỉ chứng minh được lần tái tạo.
4. Kiểm chứng sampling có hoàn lại, N draws/epoch. Ghi TV(B,A) và TV(B,F) trên từng seed. Trung bình Spawrious 0,2723 và 0,2746, NICO++ 0,4684 và 0,4785. Khoảng cách gần nhau hỗ trợ kiểm tra đối xứng. Chưa cô lập được hiệu ứng Spearman khỏi toàn bộ thay đổi phân phối.
5. Dùng bảng R6_checkpoint_audit_100_fits.csv. Có 93/100 lượt cùng đạt WGA tối đa ở nhiều epoch, trung vị 26 epoch, 48/100 hòa cả WGA và average. Cả 100 chọn đúng quy tắc. Không suy WGA test ở epoch khác từ log validation. Ghi nhận chỉ những checkpoint và dự đoán thật sự còn lưu.

### 3.2. Kiểm tra novelty

Tạo related_work_matrix.md. Với từng bài ghi nguồn chính, can thiệp, đại lượng cố định, cách dùng nhãn nhóm, metric, điểm giao và khác biệt. Ưu tiên POTER và đối chứng nearest-neighbor của bài gốc, OpenDataVal, Data Banzhaf, data pruning, nghiên cứu về resampling so với loss reweighting, group robustness và các nghiên cứu dùng shuffle/reversal trong nhóm. Xác minh tình trạng xuất bản và số trang từ nguồn chính. Ghi cả kết quả gần trùng. Không tuyên bố “đầu tiên” nếu chưa chứng minh được.

**Kết thúc P0** khi có báo cáo tái lập, bản so sánh tài liệu và danh sách rủi ro. Nếu có sai lệch ảnh, nhóm, seed, loss hoặc cách tính metric, xử lý trước training. Thiếu checkpoint cũ chỉ hạn chế phân tích bổ sung. Thiếu log cơ chế không cản trở phép đánh giá ở cấp pipeline.

## 4. P1 — NICO++ B2 với thứ hạng kNN

### 4.1. Một giả thuyết chính

- Chính, cố định trước các kết quả mới — R_alt,CE = WGA(B_shared,CE) − WGA(F_alt,CE) > 0. Đây là phép thử xem đảo thứ hạng kNN có gây hại so với xáo trộn trong cùng nhóm hay không.
- Phụ — I_alt < 0, R_alt,Fast-DRO, G_alt,CE, G_alt,Fast-DRO. Không yêu cầu G dương. Fast-DRO vẫn là thành phần chính của pipeline, CE là đối chứng.
- So sánh nguồn ranking bằng chênh lệch trực tiếp trong cùng seed. Nếu dùng chung model B thì R_alt−R_OT = F_OT−F_alt và G_alt−G_OT = A_alt−A_OT. Nếu train lại B, dùng đủ các hạng B tương ứng, báo chênh lệch B mới và cũ. Không rút gọn khi hai model B khác nhau.
- P1 chỉ thay nguồn thứ hạng. Các giá trị xác suất vẫn đến từ POTER. Chưa thể tuyên bố tái tạo một phương pháp weighting độc lập hay tất cả thuật toán cùng hành xử.

### 4.2. Tạo và khóa đầu vào

1. Dùng đúng 7.920 ảnh B2. Train 5.400, pool reference 360 với 300 ảnh role C (50/lớp), chọn checkpoint 360, test 1.800 (50/nhóm). Kiểm tra ID ảnh, đường dẫn, nhãn lớp, context và split. Không truy cập ảnh test để dựng score.
2. Tìm cache đặc trưng gốc. File b2_ot_scores.npz chứa điểm OT, không thay thế embedding. Nếu thiếu, tái trích xuất bằng hàm extract_nicopp_feature_cache trong worker B2 đã lưu. Giữ ResNet-50 ImageNet-1K V1 đóng băng, lớp áp chót, quy tắc resize, normalize và thứ tự ID như nguồn. Tạo cache đúng một lần dùng chung cho hai phần. Ghi dtype, shape, môi trường và hash. Nếu không có cache cũ để đối chiếu, công khai đây là đặc trưng tái trích xuất.
3. Trên feature đã lưu, tính khoảng cách Euclid bình phương bằng float64, không chuẩn hóa thêm. Với mỗi ảnh train lấy 5 ảnh reference gần nhất cùng lớp. Priority bằng âm trung bình 5 khoảng cách. Không thay k, hướng hay metric sau khi xem kết quả.
4. Mỗi nhóm sắp ID tăng dần theo (priority, img_id). Gán dãy p gốc tăng dần cho A_alt và giảm dần cho F_alt. B_shared dùng đúng hoán vị B đã lưu của seed, không xáo lần hai. Cả ba giữ nguyên qua epoch và dùng chung giữa hai loss. Không clip, làm tròn hoặc chuẩn hóa lại sau hoán vị.
5. Lưu trước training các tệp features_manifest.json, rank_replication_manifest.json, assignments.npz, rank_agreement.csv, assignment_invariants.csv và hash của chúng. Mỗi nhóm phải có cùng multiset chính xác ở độ chính xác gốc. Kiểm tra tổng xác suất, group mass, ESS toàn bộ và có điều kiện, entropy, coverage, số tie, midrank Spearman, TV với A/B/F gốc và histogram. Đối chiếu tổng ESS = 1.238,4 trong sai số tính toán, ESS/Emax = 0,43.
6. Nếu thứ hạng gần trùng POTER, ghi rõ tính phân biệt thấp, giữ phép thử đã chốt. Nếu vector trùng hoàn toàn, xác minh bằng hash và tránh đếm lại một model như bằng chứng độc lập. Không tự thay score. Thiếu reference, sai ID, sai multiset, NaN hoặc sai hướng đều là lỗi kỹ thuật cần sửa trước khi chạy.

### 4.3. Chọn nhánh 20 hay 30 lượt

**Kiểm tra lịch sử đã đạt** — B_controls.csv có 10 hàng với vector chính xác khớp NPZ theo seed ở cả hai loss. Chênh lệch CSV xác suất tối đa dưới 4 × 10⁻¹⁸. Test prediction khớp trên từng ảnh. Thời lượng trung vị cũ là 41,05 phút cho CE và 41,32 phút cho Fast-DRO trên T4.

**Còn phải kiểm tra trước khi train** — So worker mới với code gốc, tham số optimizer, augmentation, seed, pretrained hash, manifest, sampler, luật chọn checkpoint, runtime và khả năng đọc lại dữ liệu. Kiểm tra B bằng thử ngắn không xem test. Hash file ZIP khác nhau giữa CE và Fast-DRO là bình thường. Phải kiểm tra trực tiếp các vector và ID.

| Quyết định trước training | A_alt | F_alt | B_shared | Tổng mới |
|---|---:|---:|---:|---:|
| Cùng dữ liệu, vector, cấu hình và có thể tái tạo B trong môi trường tương thích | 10 | 10 | Dùng 10 cũ | 20 |
| Không bảo đảm so sánh với B lịch sử, nhưng đã dựng được B hợp lệ cho môi trường mới | 10 | 10 | Train lại tất cả 10 | 30 |

Ghi quyết định và bằng chứng vào run_lock.json trước khi train. Nếu vẫn sai dữ liệu, trọng số hoặc code, dừng sửa lỗi. Chạy lại B không khắc phục được dữ liệu sai. Không chọn giữa B cũ và B mới dựa vào WGA. Khi train lại B, dùng B mới cho toàn bộ phân tích P1 chính.
### 4.4. Triển khai trên Kaggle

- Cấu hình chuẩn nằm ở P1_protocol.json. Mỗi nhánh chạy 5 seed 41001–41005 với CE và Fast-DRO ρ = 0,5. SGD, lr 10⁻⁵, momentum 0,9, weight decay 1,0, batch 128, AMP FP16, 100 epoch. Không thay thông số chung giữa các nhánh.
- Dùng P1_matrix.csv làm danh sách duy nhất. Dự kiến hai notebook độc lập, mỗi notebook hai T4 và một worker mỗi GPU. Mỗi phần 10 lượt mới nếu tái sử dụng B, hoặc 15 nếu chạy lại B. Có thể chạy nối tiếp nếu thiếu quota. Giữ source dưới 1 MB mỗi notebook bằng cách đính kèm input lớn riêng. Gói input phải có hash chung cho cả hai phần.
- Từ log B lịch sử, 20 lượt khoảng 13,7 GPU-giờ, 30 lượt khoảng 20,6 GPU-giờ. Hai phiên 2×T4 đồng thời cần khoảng 5 hoặc 8 đợt, tương ứng khoảng 3 giờ 26 hoặc 5 giờ 30, chưa tính tải dữ liệu, tạo feature, test, lưu và chờ GPU. Một phiên 2×T4 chạy hai phần nối tiếp mất khoảng gấp đôi. Đây là ước lượng, không phải hạn chót.
- Chạy thử một seed trên batch nhỏ cho từng đường code. Kiểm tra đúng nhãn, loss, vector, RNG, một bước cập nhật hữu hạn, resume và output. Không tính smoke test vào 20/30. Sau thử khởi tạo lại hoàn toàn.
- Chọn checkpoint theo thứ tự val_WGA cao nhất, val_avg cao nhất, epoch sớm nhất. Epoch đánh số 0–99. Lưu log từng epoch, số lần hòa, best checkpoint và checkpoint cuối. Xác nhận dung lượng trước khi chạy. Ưu tiên giữ bản chọn và bản cuối, tránh mất checkpoint khi phiên Kaggle kết thúc.
- Mỗi lượt có khóa (dataset, ranking, loss, arm, seed). Ghi hash input, config, code, vector, GPU, phiên bản thư viện, thời lượng, resume và lỗi. Nếu run lỗi, chạy lại đúng khóa hoặc resume từ trạng thái đã xác minh, không đổi seed. Nếu hết tài nguyên, ghi thiếu và hoãn kết luận đầy đủ.
- Khóa checkpoint và danh sách đủ cả hai phần trước khi mở kết quả test mới. Lập riêng bước đánh giá sau training, giữ dự đoán theo ID và nhóm. Nếu phải lưu dự đoán tự động do giới hạn phiên, tách đầu ra test khỏi log và không mở đến khi khóa đủ hai phần. Không thay đổi quy tắc chọn bằng dữ liệu test. Chưa được dùng kết quả cố định epoch 100 của B cũ nếu thiếu checkpoint tương ứng.

### 4.5. Phân tích đã định trước

1. Xác nhận đủ 30 ô phân tích, đúng nguồn cũ/mới, 1.800 ảnh test duy nhất mỗi ô, cùng nhãn và thứ tự chuẩn. Tính lại accuracy từng nhóm, WGA, Worst-4, overall. Ghi tất cả nhóm đồng hạng thấp nhất.
2. Tính từng chênh lệch trong từng seed, báo đủ 5 giá trị, mean, SD, số dương/hòa/âm và khoảng Student hai phía 95% với 4 bậc tự do. Không gộp các nhánh dùng chung B như quan sát độc lập.
3. Bootstrap 10.000 lần với seed 20261214, lấy mẫu có hoàn lại trong từng nhóm, giữ số ảnh mỗi nhóm, cùng chỉ số cho mọi model. Tính lại WGA từng model trước khi tính contrast. Báo khoảng percentile 2,5–97,5% riêng. Khoảng theo seed cố định tập test, khoảng theo ảnh cố định model. Không gộp chúng thành một khoảng.
4. Báo các chỉ số phụ dưới nhãn exploratory. Phân tích đổi nhóm yếu nhất, bỏ từng lớp khỏi đánh giá và mức nhạy với checkpoint khi đủ dữ liệu. Không đổi primary sau khi xem các kết quả này.
5. Lưu metrics_per_seed.csv, group_metrics.csv, contrasts.csv, bootstrap_summary.csv, checkpoint_audit.csv, hình, interpretation.md và danh sách sai lệch. Tạo lại kết quả từ gói sạch trước khi đưa vào paper.

| Kết quả chính R_alt,CE | Kết luận cho phép |
|---|---|
| Khoảng theo seed nằm trên 0 | Ủng hộ reversal penalty với ranking kNN trên split cố định. Ghi riêng nếu bootstrap theo ảnh còn chứa 0 |
| Khoảng chứa 0 kể cả khi mean dương | Chưa đủ chính xác để xác nhận chiều. Báo magnitude và cả hai nguồn bất định |
| Khoảng nằm dưới 0 | Kết quả ngược dự đoán. Báo như giới hạn của hiện tượng và kiểm tra code theo cùng tiêu chuẩn |
| Thiếu seed hoặc sai quy trình nghiêm trọng | Báo phần đã hoàn tất, không kết luận như thí nghiệm đủ 5 cặp |

I_alt âm là bằng chứng phụ về giảm reversal penalty. Nếu R_alt dương nhưng I_alt không rõ, chỉ mở rộng kết luận về R. Không yêu cầu kNN thắng POTER. Kết quả âm không phải lý do mở thêm một lượt dò tham số. Hoàn thành P1 theo chất lượng thực thi, không theo mức WGA.

## 5. P2 — Kiểm tra trên Waterbirds

Sau P1, ưu tiên P2 ở cả ba kịch bản kết quả nếu dữ liệu, giấy phép và GPU cho phép. Chốt P2_protocol.json riêng trước khi xem kết quả mới.

- Xác minh phiên bản Waterbirds, hash, train/test chính thức, 4 nhóm và số ảnh từng nhóm. Dùng POTER gốc của thí nghiệm này cho A, B và F trong nhóm. Không thay đổi tỷ lệ train để tạo hiệu ứng.
- Chia validation thành reference và selection rời nhau theo quy tắc ghi trước. Không lấy reference từ test. Công khai thay đổi so với đánh giá tiêu chuẩn và nhu cầu nhãn nhóm. Nếu không đủ ảnh, ghi rõ trước khi quyết định điều chỉnh.
- Khởi đầu với ESS/Emax 0,43 và ρ 0,5. Kiểm tra khả thi bằng score thuần túy. Nếu mục tiêu không đạt, chưa train cho đến khi đã ghi quy tắc thay thế dựa trên tính khả thi và lý do. Không dùng accuracy để chọn.
- Mặc định 3 nhánh × 2 loss × 5 seed = 30. Nếu chỉ có ngân sách 15, chốt CE-only trước khi xem test. Khi đó chỉ kiểm tra R và G, không có I. Ghi WGA, macro-group và overall theo số ảnh thực. Worst-4 bằng macro-group khi có bốn nhóm.
- Lưu checkpoint cuối và checkpoint theo validation để so sánh trên cùng model. Khóa trước loss, seed, primary R_CE và mọi kiểm tra phụ. Báo đầy đủ dù kết quả bất lợi. Không gọi đây là so sánh SOTA nếu khác ngân sách nhãn hoặc protocol.

## 6. P3 — Cơ chế và ảnh hưởng của checkpoint

Chỉ triển khai nếu muốn giải thích cơ chế hoặc kiểm tra độ nhạy với selection. Ưu tiên tích hợp logging trong các lượt mới khi không làm đổi training. Kết quả kNN không thay thế log POTER.

- Rà soát log theo từng lần xuất hiện ảnh. Nếu thiếu, chạy riêng POTER B/F trên B2 × 2 loss × 5 seed = 20 lượt. Không trộn các lần chạy này vào 100 lượt để tăng kích thước mẫu. Định trước các mốc sau 25, 50, 75, 100 epoch và checkpoint đã chọn.
- Ghi ID, epoch, step, kích thước batch b, quantile rank gốc trong nhóm, p, loss trước cập nhật và hệ số v của từng lần xuất hiện. Với CE, v = 1/b. Kiểm tra tổng hệ số bằng 1 và ràng buộc χ² với Fast-DRO. Tính cả lần lấy lặp. Ghi riêng bước optimizer bỏ qua.
- Theo ảnh, tính D là số lần được lấy, C là tổng v, M là trung bình b×v khi D > 0. Ghi riêng ảnh chưa được lấy. Chuẩn hóa C theo số bước hợp lệ. Báo theo nhóm, quantile và giai đoạn train. Đây là hệ số loss, chưa phải độ lớn gradient hay ảnh hưởng nhân quả.
- So sánh I tại checkpoint đã chọn và các mốc cố định. Không báo riêng mốc có test tốt nhất. Nếu hệ số không ủng hộ cơ chế bù đắp, giữ giải thích ở cấp pipeline, nêu giả thuyết thay thế.

## 7. P4 — Kiểm tra thêm có điều kiện

| Thứ tự | Thiết kế | Chi phí và phạm vi |
|---|---|---|
| 1 | Kiểm tra lựa chọn checkpoint | Dùng lại log và prediction có thật trước, không chọn epoch theo test |
| 2 | 3 permutation độc lập × 5 seed khởi tạo trên một dataset/loss | 15 lượt B, chốt permutation độc lập với training seed |
| 3 | ESS/Emax 0,25 và 0,65 nếu khả thi, A/B/F × 5 seed | 30 lượt CE, thêm 30 nếu có Fast-DRO |
| 4 | Radius khác hoặc backbone khác | Chốt protocol riêng. Giữ nguyên scorer khi đổi classifier để tách yếu tố |

Chỉ mở một bước nếu nó trả lời một vấn đề cụ thể còn tồn tại. Không dùng P4 để thay thế kết quả P1/P2 không thuận lợi. Phương án sampler kNN với xác suất riêng thuộc nghiên cứu riêng, dự kiến 30 lượt bổ sung.

## 8. Điều kiện viết và nộp

- Sau P1, cập nhật bảng claim–evidence và quyết định phạm vi dựa vào kết quả. Ưu tiên hoàn tất P2 trước bản nộp nếu mục tiêu là khái quát qua benchmark. Nếu không thể chạy P2, giữ giới hạn custom splits và ghi lý do.
- Mở bài bằng quyết định thực tế khi dùng A/B/F. Giữ ví dụ 13 ảnh, tách R và G, công khai các dấu trái chiều và đổi nhóm yếu nhất. Thêm bảng so sánh nghiên cứu gần nhất và forest plot nếu có bằng chứng mới. Không biến phép bất biến đơn giản thành tuyên bố đóng góp lý thuyết lớn.
- Nếu P1 chỉ dùng matched multiset, giới hạn tuyên bố ở nguồn ranking. Nếu P1 và P2 đều chưa củng cố khái quát hóa, giữ tiêu đề và phạm vi OT. Chỉ nêu cơ chế như giả thuyết nếu không có đo lường trực tiếp.
- Hoàn tất khi có file đối chiếu F01–F15, code tạo split và vector, cấu hình và hướng dẫn train, kết quả từng seed, bảng nhóm, mã phân tích độc lập và kiểm tra lại PDF từ ZIP sạch. Bản nộp ẩn danh tối đa 19 trang kể cả references. Không phát hành ảnh hoặc checkpoint khi chưa đủ quyền.
- Không dùng mốc “Accept” làm điều kiện dừng. Ghi những vấn đề còn mở và bằng chứng nào có thể thay đổi kết luận.

## 9. Quản lý thay đổi

Bản v1 là cam kết nội bộ có dấu kiểm SHA-256, không phải đăng ký công khai. SHA256SUMS.txt ghi hash các tệp đã chốt và các đầu vào lịch sử tại thời điểm lập kế hoạch. Không chỉnh v1 để khớp kết quả. Thay đổi thiết kế phải tạo phiên bản mới, ghi ngày, lý do, dữ liệu đã xem và ảnh hưởng tới kết luận. Giữ kết quả cũ. Khi lỗi kỹ thuật làm một phần dữ liệu không hợp lệ, ghi lại phạm vi ảnh hưởng và áp cùng quy tắc xử lý cho mọi nhánh.

STATUS.md và DECISIONS.csv là nhật ký sống. Mọi lần chạy phải trỏ đến đúng phiên bản protocol. Đọc CHECKLIST.md trước khi tạo notebook, trước khi train và trước khi mở test.

