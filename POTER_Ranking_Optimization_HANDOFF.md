# POTER | Từ kiểm định thứ tự ưu tiên đến tối ưu cách gán trọng số

**Handoff nghiên cứu · 19/12/2026 · Cơ sở là P11 Interim ngày 18/12/2026**

**Quyết định đề xuất.** Giữ P11 làm bản dự phòng và thử một thuật toán gán lại trọng số trên NICO++ trước khi quyết định gộp bài. Ưu tiên một bài về độ chính xác của nhóm yếu nhất (group robustness) cho mục tiêu CORE B. Chỉ đầu tư nghiên cứu trực tiếp cơ chế shortcut khi có phép đo độc lập. Chưa có kết quả cho thuật toán đề xuất và chưa xác lập tính mới so với toàn bộ literature.

**Câu hỏi cần người đọc phản biện.** Nếu chỉ được đổi ảnh nhận trọng số cao trong từng nhóm, tín hiệu nào có thể giúp mô hình học tốt hơn so với cả POTER, xáo ngẫu nhiên và một quy tắc 5-NN đơn giản? Liệu mức cải thiện có đủ bù chi phí tính điểm và lượng thông tin bổ sung?

## 1. Vì sao tiếp tục từ P11?

Trong Waterbirds, phông nền có thể dự đoán nhãn khá tốt trên tập train. Tăng tần suất xuất hiện của nhóm chim cạn trên nước giúp thay đổi phân bổ giữa các nhóm. Sau khi đã cố định tổng xác suất của nhóm đó, vẫn còn một quyết định khác. Trong số các ảnh chim cạn trên nước, ảnh nào đáng được lặp lại nhiều hơn?

P11 kiểm định quyết định thứ hai. Hướng mới đề xuất cách đưa ra quyết định đó. Vì vậy có thể dùng cùng một lập luận cho cả bài. Shortcut learning là động cơ. Chỉ tiêu chính là **worst-group accuracy (WGA)**, tức độ chính xác thấp nhất trên các nhóm. WGA tăng chưa chứng minh mô hình ít dựa vào phông nền hơn.

### Kết quả đã có

Mỗi nhóm được xác định bởi lớp và context. A giữ thứ tự POTER, B xáo đều độc lập trong từng nhóm một lần rồi giữ cố định, F đảo thứ tự. Mỗi phương án được huấn luyện lại. Với mỗi mô hình, tính WGA trước khi lấy trung bình qua seed.

| ResNet-50, CE, ESS tương đối 0,43 | A − F | R = B − F | G = A − B | Khoảng 95% của G |
|---|---:|---:|---:|---:|
| NICO++ B2 | +10,77 | +12,97 | −2,20 | [−8,39 đến +3,99] |
| Spawrious | +12,40 | +7,00 | +5,40 | [+2,05 đến +8,75] |
| Waterbirds cân bằng lớp | +20,70 | +10,05 | +10,65 | [+7,57 đến +13,72] |

Đơn vị là điểm phần trăm. P11, bảng kết quả chính, 5 seed ghép cặp, một B mỗi seed, checkpoint chọn trên validation. Các chênh lệch tính trước khi làm tròn.

- NICO++ và Spawrious có khoảng cách A − F gần nhau nhưng bằng chứng về G khác nhau. Đó là lý do cần đối chứng B. Đẳng thức A − F = R + G tự nó không phải đóng góp chính.
- Trên NICO++, lấy trung bình 5 B trong mỗi seed cho G = −2,19, khoảng 95% [−9,01 đến +4,63]. Vẫn chỉ có 5 khối seed. Chưa thể kết luận random tốt hơn A hay chắc chắn còn nhiều dư địa tối ưu.
- Đổi module tính điểm sang LAVA trên NICO++ cho G = +1,22, khoảng 95% [−2,68 đến +5,13]. Đây là kiểm tra với nguồn điểm thứ hai. Chưa đủ để suy rộng cho mọi phương pháp OT.
- Waterbirds theo cấu hình POTER công bố là thí nghiệm riêng. Bản lưu P11 có 4/5 seed hoàn chỉnh, G = +6,30 ở checkpoint đã chọn và +5,17 ở epoch 300. Không trộn với hàng Waterbirds cân bằng lớp.

## 2. Việc cần hoàn thành trước khi mở rộng

| Bước | Việc cần làm | Đầu ra cần kiểm tra |
|---|---|---|
| P0 | Hoàn tất seed Waterbirds 81005, gộp với 81001–81004 | Đủ 15 lượt A/B/F, tái tính WGA từ dự đoán, cập nhật bản 5 seed riêng |
| P1 Waterbirds | Giữ nguyên kế hoạch K đã viết trong PLAN.md | 5 cặp A − K là so sánh chính, báo thêm K − B, A − B và epoch 300 |
| P1 NICO++ | Ưu tiên chạy K tương thích với P4A để làm đối chứng rẻ cho pilot | 5 seed 41001–41005, 100 epoch, cùng danh sách xác suất và quy tắc checkpoint |

**K** ưu tiên ảnh có khoảng cách Euclid bình phương trung bình nhỏ nhất đến 5 ảnh tham chiếu xung đột gần nhất cùng lớp. Gán trọng số lớn nhất cho ảnh ưu tiên nhất trong từng nhóm. Giữ k = 5. Tệp kiểm tra xác suất K chưa phải kết quả huấn luyện K. Không lấy kết quả kNN từ bộ trọng số cũ rồi trừ trực tiếp cho P4A.

Trước khi chạy, tìm đầu ra Kaggle mới và kiểm tra mã băm, seed, split, thứ tự ID, checkpoint. Nếu đã đủ đầu ra tương thích thì chỉ cần gộp. Giữ P11 và kế hoạch P1 nguyên trạng, lưu phần mới ở nhánh hoặc thư mục riêng.

## 3. Thuật toán thử nghiệm M

**Giả thuyết.** Một ảnh có thể giống reference nhưng đóng góp ít cho việc sửa lỗi hiện tại. Thử ưu tiên ảnh có gradient cùng hướng với gradient giảm lỗi trên các nhóm tham chiếu đang có loss cao. Cách này có thể thất bại nếu mô hình dùng để tính điểm không dự báo được quá trình học của ResNet-50.

### 3.1. Dữ liệu được phép dùng

- NICO++ B2 có 5.400 bản ghi train, 300 ảnh reference xung đột, 358 bản ghi chọn checkpoint và 1.792 bản ghi test. Dùng cùng 300 reference như A và K, không thêm nhãn từ tập chọn checkpoint. Kiểm tra nhóm nào thực sự có mặt trong reference.
- Reference chỉ bao phủ một phần các nhóm. Mục tiêu trên reference là đại lượng thay thế. Không gọi nó là WGA trên toàn bộ 36 nhóm. Nếu dùng nhãn context để tính điểm, ghi rõ lượng giám sát này và chạy đối chứng dùng cùng thông tin khi mở rộng.
- Giữ test ngoài quá trình chọn công thức, nhiệt độ và checkpoint. NICO++ đã được xem trong P11 nên pilot mang tính thăm dò. Muốn xác nhận độc lập cần một split hoặc bộ dữ liệu mới chưa dùng khi phát triển M.

### 3.2. Phiên bản tối thiểu để tái lập

Các lựa chọn dưới đây là **đề xuất khởi điểm**, cần ghi vào cấu hình trước khi chạy.

1. Trích đặc trưng bằng ResNet-50 đóng băng giống P4A. Xác minh ID và tiền xử lý trước khi tái dùng cache. Fit một đầu phân loại tuyến tính trên train, CE trung bình, không dùng ảnh test. Có thể dùng logistic regression với L2, C = 1, solver LBFGS, tối đa 1.000 vòng, kiểm tra hội tụ. Giữ cố định một đầu phân loại cho mọi seed.
2. Tính CE trung bình L_h của từng nhóm reference có dữ liệu. Đặt mục tiêu J = log(mean_h exp(L_h)), dùng log-sum-exp ổn định số. Mỗi nhóm được tính một lần, nhóm có loss cao có ảnh hưởng lớn hơn. Chỉ lấy gradient theo tham số đầu phân loại.
3. Với ảnh train i, tính s_i = ⟨∇ℓ_i, ∇J⟩. Có thể tính theo batch bằng tích vector, không phải huấn luyện lại model cho từng ảnh. Kiểm tra dấu và thang đo trên một batch nhỏ.
4. Trong từng nhóm train, sắp ảnh giảm dần theo s_i rồi gán danh sách xác suất của A theo thứ tự giảm dần. Phá hòa theo ID ổn định. Lưu bảng ID, nhóm, p_A, s_i, p_M và mã băm. Cố định M trước khi train.
5. Bỏ đầu phân loại dùng để tính điểm. Huấn luyện lại mô hình theo đúng P4A, gồm khởi tạo, augmentation, sampler, batch size, optimizer và checkpoint. Chỉ đổi vector xác suất.

**Trực giác.** Nếu ảnh i đang nhận 60% với điểm 0,1 và ảnh j nhận 10% với điểm 0,8, đổi hai trọng số tăng mục tiêu tuyến tính thêm (0,6 − 0,1) × (0,8 − 0,1) = 0,35. Đây là đơn vị của hàm thay thế, không phải 35 điểm WGA.

### 3.3. Phần toán cần chứng minh và giới hạn

Gọi q là hoán vị trong nhóm của p. Với một bước gradient theo kỳ vọng, đặt θ′ = θ − η∑ᵢ qᵢ∇ℓᵢ. Khai triển bậc nhất cho J(θ′) ≈ J(θ) − η∑ᵢ qᵢsᵢ. Theo bất đẳng thức sắp xếp, ghép trọng số lớn với sᵢ lớn trong từng nhóm tối đa hóa tổng này. Chi phí riêng bước sắp xếp là O(∑g n_g log n_g). Cần đo thêm chi phí trích đặc trưng, fit đầu phân loại và tính điểm.

P11 chỉ ra rằng với lấy mẫu độc lập có hoàn lại và xác suất cố định, các hoán vị trong nhóm đặc trưng chính xác cho việc bảo toàn đường cong độ phủ kỳ vọng của từng nhóm ở mọi số lượt rút. Vì vậy M giữ khối lượng nhóm, ESS và độ phủ kỳ vọng. Tập ảnh cụ thể xuất hiện trong từng epoch vẫn có thể khác. Không cập nhật ranking theo minibatch trong pilot này.

**Giới hạn.** Nghiệm trên chỉ tối ưu xấp xỉ một bước của đầu tuyến tính. Nó không bảo đảm WGA sau 100 epoch, không tìm được permutation tối ưu toàn cục cho mô hình sâu, và không chứng minh đã loại bỏ shortcut.

## 4. Thiết kế pilot và ngân sách

**Trước khi dùng GPU.** Kiểm tra tổng xác suất bằng 1, không âm, không thiếu ID. So sánh trực tiếp từng danh sách xác suất đã sort theo nhóm với A. Tính lại ESS = 1/∑pᵢ² và độ phủ C_g(k) = ∑ᵢ∈g [1 − (1 − pᵢ)ᵏ]. Mốc NICO++ P4A là ESS 1.238,40 và độ phủ tổng khoảng 2.280,06 ảnh mỗi epoch. Đo thêm TV(A,M) = ½∑|p_A − p_M|, TV(K,M) và tỷ lệ trùng top 20%. TV đo mức thay đổi, không cần bằng 0. Nếu M trùng hẳn A hoặc K, bỏ lượt huấn luyện trùng.

**Kiểm tra rẻ.** Trên mô hình tuyến tính, kiểm tra tổng ∑qᵢsᵢ của M không thấp hơn A/B/F/K. Thử một bước gradient nhỏ để phát hiện lỗi dấu. Kết quả tốt trên đúng hàm dùng tạo M chỉ xác minh triển khai. Không dùng nó làm bằng chứng M cải thiện WGA.

**So sánh quyết định đầu tư.** Chạy đủ 5 seed ghép cặp M trên NICO++ với ResNet-50 CE. Đặt M − A là tương phản chính. M − K kiểm tra giá trị so với quy tắc đơn giản. M − B kiểm tra giá trị so với xáo. Nếu dùng 5 B mỗi seed, lấy trung bình WGA của từng model B trong seed trước khi ghép. F chỉ làm mốc đảo thứ tự. Giữ nguyên so sánh chính A − K đã chốt cho P1.

| Công việc | Số lượt mới tối đa theo kế hoạch | Thời gian ước tính trên Kaggle 2 T4 |
|---|---:|---|
| P0 Waterbirds từ checkpoint đã lưu | 3 lượt tiếp tục hoặc khởi chạy | 6,5–7 giờ nếu đúng trạng thái README |
| P1 Waterbirds K | 5 | 14–15 giờ nếu chạy một phiên 2 GPU có resume |
| P1 NICO++ K | 5 | 2–2,5 giờ |
| Pilot NICO++ M | 5 | Khoảng 2–2,5 giờ cho huấn luyện nếu tốc độ như K, cộng chuẩn bị điểm |

Mốc thời gian lấy theo P11/README.md và ngoại suy cho M, chưa đo runtime của M. Nếu đang chạy Waterbirds ở phiên khác thì không cần chờ để chuẩn bị M. Nếu chỉ có một phiên trống và muốn kiểm tra ý tưởng mới sớm, ưu tiên cặp NICO++ K và M sau khi bảo toàn các lượt đang chạy. Không cộng giờ của những lượt đã hoàn tất.

### Bảng kết quả cần điền

| Seed | WGA A | WGA B trung bình | WGA K | WGA M | M − A | M − K | M − B |
|---|---:|---:|---:|---:|---:|---:|---:|
| 41001 | — | — | — | — | — | — | — |
| 41002 | — | — | — | — | — | — | — |
| 41003 | — | — | — | — | — | — | — |
| 41004 | — | — | — | — | — | — | — |
| 41005 | — | — | — | — | — | — | — |

Với mỗi chênh lệch d, báo trung bình và khoảng t ghép cặp 95% bằng d̄ ± 2,776 × SD(d)/√5. Chỉ có 5 seed nên công bố đủ các cặp và giả định về phân phối chênh lệch. Báo cả accuracy trung bình, accuracy từng nhóm, nhóm nào tệ nhất, checkpoint được chọn, epoch cuối và chi phí tăng thêm. Không chọn chỉ số có lợi nhất sau khi xem kết quả.

## 5. Khi nào gộp thành một bài?

**Ngưỡng quản lý GPU gợi ý**, chưa phải quy tắc thống kê hay tiêu chuẩn CORE B. Trước khi chạy, chốt mức tăng có ý nghĩa thực tế. Ví dụ chọn 2 điểm WGA so với A cho pilot. Dùng validation để quyết định phát triển, chỉ mở test sau khi đã khóa cấu hình. Nếu dùng chính validation để chọn cả checkpoint và hướng đi, ghi rõ đây là sàng lọc thăm dò.

| Quan sát ở pilot | Hành động đề xuất |
|---|---|
| M − A trung bình ≥ 2 điểm, thắng A ít nhất 4/5 seed, M cao hơn cả K và B trung bình | Mở rộng trước sang Waterbirds, nơi A vốn mạnh, rồi Spawrious nếu còn ngân sách. Chưa kết luận thắng chắc khi khoảng tin cậy rộng. |
| M hơn A nhưng tương đương về điểm quan sát hoặc thấp hơn K | Ưu tiên K vì rẻ. Kiểm tra tính mới của so sánh cùng bộ trọng số. Chưa có lý do thêm thuật toán phức tạp. |
| M hơn A nhưng thua B | Kiểm tra liệu lợi ích đến từ phá ranking cũ. Chưa có bằng chứng M ưu tiên đúng ảnh tốt hơn xáo. |
| M chỉ tốt trên một seed hoặc làm giảm mạnh accuracy của nhóm khác | Xem lại độ ổn định, thang gradient và mức bao phủ reference. Không tìm permutation tốt nhất trên test. |
| M thất bại hoặc ngân sách hết | Giữ P11 hướng kiểm định, bổ sung K và báo cả kết quả âm có liên quan. Không kéo dài lịch nộp chỉ để có method. |

**Nếu mở rộng.** So sánh với xếp hạng theo loss, gradient norm và gradient trung bình trên reference để kiểm tra phần ưu tiên nhóm yếu đóng góp gì. Với Waterbirds gốc, 599 reference nằm trong validation. Nếu thay split để tách chúng, chạy lại các đối chứng cùng split. Nếu giữ giao thức cũ, công khai sự chồng lấp và không mô tả validation là độc lập. Chốt trước một kiểm tra ở dữ liệu chưa dùng để phát triển M.

**Gộp bài** khi M có hiệu quả lặp lại, giải thích được phần cải thiện so với quy tắc rẻ và có điểm mới ngoài việc ghép gradient với sorting. Khi đó định lý xác định tập nghiệm, A/B/F kiểm định nhu cầu, M chọn một nghiệm và thí nghiệm xác minh giá trị. **Tách bài** nếu hướng thứ hai phát triển thành câu hỏi độc lập, chẳng hạn đo trực tiếp độ nhạy khi thay nền mà vẫn giữ nguyên vật thể. Trường hợp đó cần đánh giá riêng WGA và độ nhạy với nền, kiểm soát nhiễu do ghép ảnh.

## 6. Rủi ro novelty và câu hỏi gửi người phản biện

Đã có nghiên cứu dùng gradient validation để gán trọng số, tìm dữ liệu bằng độ tương đồng gradient và lấy mẫu theo thứ hạng. Bất đẳng thức sắp xếp cũng là kết quả cổ điển. Điểm cần kiểm tra là giá trị của việc tối ưu trong **tập các cách gán bảo toàn độ phủ theo nhóm**, đặc biệt khi so với cùng tín hiệu nhưng cho phép thay đổi cả giá trị trọng số. Chưa có cơ sở tuyên bố phương pháp đầu tiên.

1. Ràng buộc bảo toàn độ phủ có lợi ích huấn luyện nào đo được ngoài việc giúp so sánh công bằng? Có nên thêm đối chứng dùng cùng score nhưng chuẩn hóa softmax tự do?
2. Đâu là baseline gần nhất đã tối ưu một hoán vị của bộ trọng số cố định trong từng nhóm? Phần nào của đề xuất còn mới sau đối chiếu đó?
3. Làm sao kiểm tra việc M khai thác thông tin nhóm bổ sung thay vì chất lượng ranking? K và M có nhận cùng lượng thông tin không?
4. Nếu M chỉ cải thiện NICO++ nhưng giảm trên Waterbirds, bằng chứng nào đủ để xác định khi nên dùng M mà không nhìn test?
5. Nếu bỏ M, kết quả K nào thực sự làm thay đổi khuyến nghị của P11?

### Tài liệu và tệp bàn giao

- [Learning to Reweight Examples for Robust Deep Learning](https://proceedings.mlr.press/v80/ren18a.html) — đối chiếu cách dùng gradient validation.
- [LESS](https://arxiv.org/abs/2402.04333) — đối chiếu cách chọn dữ liệu theo ảnh hưởng, khác bối cảnh huấn luyện.
- [Optimal Transport Reweighting for Robust Learning under Spurious Correlations and Label Noise](https://arxiv.org/abs/2610.01028) — đối chiếu POTER và các baseline gốc.

Các đường dẫn sau tính từ thư mục POTER trên Desktop.

| Mục đích | Đường dẫn |
|---|---|
| Bản thảo và số liệu | P11/Who_Gets_the_Weight_P11_Interim.pdf và P11/LNCS/main.tex |
| Kế hoạch K đã chốt và hướng dẫn chạy | P11/PLAN.md và P11/README.md |
| Waterbirds đã kiểm toán | P11/audit/ABF/summary.csv và P11/audit/ABF/paired.csv |
| Kiểm tra bộ trọng số K | P11/audit/NICO_compatibility.json và P11/audit/Waterbirds_K.json |
| P0 | P11/P11_P0_Waterbirds_Resume_81005_2xT4.ipynb |
| P1 NICO++ | P11/P11_P1_NICO_K_5seeds_2xT4.ipynb |
| P1 Waterbirds | P11/P11_P1_Waterbirds_K_5seeds_2xT4.ipynb hoặc hai notebook P11_P1_Part1 và Part2 theo README |
| Mã tham khảo để tạo M | research/ranking_audit_extension/p11_followup/nico.py và freeze_k.py |

**Bước tiếp theo cho người nhận.** Đọc PLAN.md, kiểm tra các kết quả mới hơn bản bàn giao rồi phản biện 5 câu hỏi trên. Nếu tiếp tục, lập cấu hình M riêng và kiểm thử bằng CPU trước khi chạy GPU. Tài liệu này chưa triển khai M hay khởi chạy thêm thí nghiệm.
