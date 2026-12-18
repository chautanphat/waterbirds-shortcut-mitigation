# Hướng 1: kế hoạch hoàn thiện bài theo ba chẩn đoán

Giữ `paper_ot_diagnostics` làm bản thảo chính. Đóng góp là một nghiên cứu chẩn đoán cho OT đa lớp, nối ba quyết định trong cùng quy trình: đặt mức tập trung, kiểm tra xác suất dồn vào đâu và chọn nhiệt độ từ validation. Global Matched là baseline hiệu chỉnh đã có kết quả. RCC thuộc P0 trên CPU.

## 1. Bản thảo và ngân sách trang

`paper_ot_diagnostics/main.tex` là bản 14–15 trang, tính cả tài liệu tham khảo. `extended.tex` là bản đọc kèm, chứa bảng seed, protocol và kiểm toán bổ sung. Kiểm tra lại quy định về trang và supplement sau khi chọn venue cụ thể.

| Phần | Câu hỏi và bằng chứng cần giữ | Chi tiết để trong bản kèm |
|---|---|---|
| Mở bài, related work, setup | Xác định ba câu hỏi. Mô tả nguồn giám sát, val-reference và val-selection, hai giai đoạn sampling/loss và exact class masses. | Giả mã solver, cấu hình đối chứng lịch sử. |
| Chẩn đoán 1, concentration | Trần ESS, Global Nominal và Matched, phản ví dụ nhân bản một lớp, bảng bốn phân bổ. Giữ car-rare có seed âm và NICO++ parent âm. | Sweep rộng, cấp độ target không dùng để huấn luyện và bảng theo seed. |
| Chẩn đoán 2, coverage và exposure | Bằng chứng quá sắc trên Hard có nhãn protocol lịch sử. Đặt đối chiếu truck-rare và B2 cùng nhau, dùng occupancy kỳ vọng, khối lượng nhóm xung đột và WGA/Worst-4. | Bảng chi tiết 32 nhóm và provenance. |
| Chẩn đoán 3, selection và transfer | Bảng $T$, concentration đạt được, WGA/Avg và số lượt fit. Giữ cả hai kết quả trái chiều, tie và endpoint. | Mọi cấu hình grid, checkpoint và dự đoán theo seed. |
| Diễn giải và giới hạn | Nêu Fast-DRO là điều kiện của các đối chiếu chính. Nêu rõ số seed, split dùng chung, giới hạn nguồn RoadVehicles và phạm vi của một cặp transfer. | Nhật ký nghiệm thu artifact và các phân tích nhạy cảm. |

Kiểm tra nghiệm thu bản PDF chính: 14–15 trang trong dàn trang LNCS hiện dùng, đủ ba chẩn đoán, đủ đối chứng âm, tham chiếu trỏ đúng, bảng/hình đọc được và các tuyên bố chính có dữ liệu đối chiếu. Khi thêm kết quả E4, thay đoạn mô tả thí nghiệm còn mở bằng bảng hoặc đoạn kết quả gọn và kiểm tra lại số trang.

## 2. P0 trên CPU cho RCC

**Đã chạy trên truck-rare và B2.** Tại 0,43, RCC–Matched có TV theo ảnh 0,44% và 1,19%. Cả hai sweep gốc đều không đạt ngưỡng khác biệt so với Matched. Giữ RCC ở mức đối chứng CPU. Xem [báo cáo, phép thử nhân bản và thay độ phân tán điểm](evidence/rcc_p0/REPORT.md).

1. **Khóa đầu vào.** Dùng `extracted/nico_b2_e1/b2_ot_scores.npz` và manifest B2. Xác định đúng score cache của truck-rare Block C bằng provenance, hash và thứ tự `img_id`. Nếu thiếu cache lịch sử, ghi rõ nguồn điểm dùng cho lần kiểm tra và mức khớp với xác suất lưu sẵn. Giữ class masses, cap và hàm score-to-weight như các baseline. Mở rộng `handoff_score_sweep.py` hoặc tái dùng solver trong `baselines/poter/ot_reweight.py`.
2. **Kiểm tra toán.** Với $p_{0i}=q_y/n_y$, kiểm tra $1+D_{\chi^2}(p\|p_0)=\sum_y q_y/e_y$, cận $C_{\mathrm{ref}}\le 1$ với dấu bằng khi mọi lớp đều, và tính bất biến khi nhân bản đều trong mỗi lớp rồi chia xác suất. Xác nhận hai bộ trọng số tổng hợp trùng khi $q_y\propto n_y$. Khi mọi $e_y=\tau$, cả hai chỉ số bằng $\tau$, dù nghiệm chung $T$ có thể cho xác suất khác nghiệm Per-Class. Dùng phản ví dụ trong bài: $n=(4,4)\to(4,8)$, $q=(1/2,1/2)$, $e=(1,1/2)$ làm $E/E_{\max}$ đổi từ $2/3$ lên $3/4$ còn $C_{\mathrm{ref}}=2/3$.
3. **Kiểm tra solver thật.** So Nominal, Matched, Per-Class và RCC tại $\tau=0.30,0.43,0.60$, kèm sweep dùng chung. Với mỗi arm, phân biệt bất khả thi theo đại số với bất khả thi do scores, clipping hoặc giới hạn $T$. Kiểm tra tính đơn điệu của hàm đã clipping trên lưới log-$T$, có ca điểm trùng và cap bão hòa. Nếu cần, quét tìm các khoảng đổi dấu rồi giải từng khoảng, ghi quy tắc chọn nghiệm và sai số. Khi fallback, xuất $T$, target yêu cầu, target đạt được và lý do.
4. **Tách hai phép kiểm tra.** Phép nhân bản có kiểm soát giữ điểm/xác suất điều kiện theo lớp để kiểm chứng bất biến. Phép lấy mẫu lại hoặc thay phân phối điểm kiểm tra độ nhạy khi $e_y$ cũng thay đổi. Đo $E/N$, $E/E_{\max}$, $C_{\mathrm{ref}}$, min/max và độ phân tán $e_y$, conflict mass và enrichment, occupancy, nhiệt độ, feasibility và residual. Với bản sao, gộp theo ID gốc trước khi so xác suất hoặc độ phủ nguồn và ghi rõ số draw dùng cho occupancy.
5. **Đọc kết quả trước khi mở GPU cho RCC.** Báo khoảng cách total variation $\frac12\sum_i|p_i-p'_i|$, thay đổi mass theo nhóm và occupancy so với Matched/Per-Class. Định trước tiêu chí khác biệt có ý nghĩa theo số lượt draw và nhóm bị ảnh hưởng. Nếu khác biệt chỉ ở các tình huống nhân tạo hoặc rất nhỏ trên cả hai benchmark, giữ RCC trong báo cáo P0. Nếu có khác biệt thực tế ổn định, mới lập thí nghiệm huấn luyện có giả thuyết rõ về lợi ích và budget đã khóa.

Đầu ra P0: script chạy lại được, kiểm tra các trường hợp toán/solver, CSV chỉ số theo allocation/arm/target, xác suất căn theo `img_id` và một bản đọc kết quả ngắn. P0 kiểm tra chỉ số và sampler. WGA và chi phí tune cần bằng chứng huấn luyện riêng.

## 3. E4, kiểm tra Fast-DRO

Ưu tiên thực nghiệm GPU của bản chẩn đoán là hoàn thành đối chứng loss trên truck-rare và B2. E4 có thể tiến hành độc lập với quyết định giữ RCC. Notebook truck-rare hiện có hai arm Nominal/Matched, ba seed. B2 cần đối chứng tương đương.

1. Lấy xác suất đã lưu từ từng arm Fast-DRO theo seed. Khóa hash của manifest, scores và vector theo `img_id`. Preflight kiểm ID thiếu/trùng, thứ tự sau join, class masses và sai khác xác suất. Đọc lại trực tiếp vector gốc nếu có. Nếu serialization thay đổi, báo độ chính xác và kiểm sai số trước khi chạy. Khi không thể khớp, cần tái tạo cặp CE/DRO từ cùng vector đã chốt để có factorial hợp lệ.
2. Giữ backbone, optimizer, epoch, augmentation, quy tắc checkpoint và seed như đối chứng. Với vector xác suất trùng và các lượt DRO dùng lại được, chạy **6 CE fits truck-rare và 6 CE fits B2**. Ghép seed CE với DRO cho mỗi sampler. Xác minh loss CE sử dụng trung bình batch và Fast-DRO dùng radius 0.50.
3. Báo WGA, Worst-4, Worst-8 và Avg theo từng seed. Tính Matched − Nominal trong CE, Matched − Nominal trong DRO, và hiệu của hai chênh lệch. Diễn giải dấu, độ lớn và bất định. Ba seed thăm dò chưa đủ để kết luận hai loss tương đương.
4. Nếu hai loss cho xu hướng khác nhau, giới hạn claim theo loss và phân bổ. Nếu xu hướng phù hợp, tăng các nhánh chính lên ít nhất năm seed ghép cặp trước khi tăng mức khẳng định. Chi phí tăng seed phụ thuộc arm cuối cùng và provenance của các run tái sử dụng.

## 4. Kiểm tra selection, hoàn thiện và tái lập

- Trước khi mở kết quả test mới, khóa quy tắc chọn checkpoint, tiêu chí chọn $T$, số candidate fits và cách mở rộng hai đầu grid. Baseline cũ dùng ba nhiệt độ, đều chọn endpoint. Ghi rõ khi tham số được chọn ở nguồn và mang sang đích. Validation đích dùng để chọn checkpoint trong các arm transfer. Tính chi phí từ cả nguồn lẫn đích khi so ngân sách transfer.
- Giữ thử nghiệm độ nhạy target (E3) và thêm seed (E5) là các mục riêng của kế hoạch cũ. Feasibility CPU chưa thay thế kết quả sau huấn luyện. Chốt tập arm, allocation và budget trước khi chạy thêm.
- Hợp nhất ledger theo manifest/score/probability hash, seed, loss, checkpoint, số fit và file test. Tái tạo bảng chính và số liệu ghi trong prose từ ledger. Tách protocol legacy khỏi các split xác nhận. Giữ các kết quả âm và mixed.
- Chuẩn bị artifact ẩn danh cho toàn bài: code, tests, manifest/provenance, frozen scores, xác suất, cấu hình, validation traces, predictions và script dựng bảng/hình. Bằng chứng RoadVehicles hiện gồm 12.000 hash JPEG khớp và khôi phục validation 960/420. Khả năng dựng từ ảnh gốc vẫn mở. Xác minh quyền truy cập và ẩn danh trước khi công bố artifact.

## 5. Novelty và tiêu chí đánh giá

Đổi cấu trúc giúp làm rõ **đóng góp chẩn đoán và thực nghiệm**. Bài nối các phép kiểm thường được đọc riêng với ba quyết định cụ thể và đưa ra phản ví dụ thực nghiệm cho việc dùng độ phủ làm đại diện WGA. Counterexample nhân bản làm rõ giới hạn còn lại của $E/E_{\max}$. Trần ESS, đồng nhất thức Pearson và phép tổng hợp harmonic vẫn là toán đã biết. Bản 14–15 trang có luận điểm mạch lạc hơn, còn sức mạnh của bằng chứng hiện tại vẫn bị giới hạn bởi ba seed, một cặp transfer và E4 chưa hoàn thành.

Bằng chứng nâng đóng góp lên một bước là ứng dụng khung này để phát hiện hoặc tránh một quyết định sai trên một phân bổ chưa dùng để hình thành nhận định, với tiêu chí khóa trước và đối chứng theo loss. RCC có thể bổ sung một kiểm tra hữu ích nếu P0 cho thấy khác biệt rõ ràng, và ích lợi về transfer hay giảm công tune cần được đo riêng. Cả hai hướng đều dựa trên đóng góp ứng dụng và kiểm chứng thực nghiệm.
